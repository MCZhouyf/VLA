"""Track position experiments and guard the handoff to the queued compass run."""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


HARD_ERRORS = re.compile(r"Traceback \(most recent call last\)|CUDA out of memory|"
                         r"No space left on device|GLFW error", re.IGNORECASE)


def read_text(path):
    try:
        return path.read_text()
    except FileNotFoundError:
        return ""


def atomic_write(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value)
    temporary.replace(path)


def rows_for(cohort):
    final = cohort / "episodes.csv"
    tables = [final] if final.is_file() else sorted(cohort.glob("attempt-*/episodes.csv"))
    entries = {}
    for table in tables:
        for row in csv.DictReader(read_text(table).splitlines()):
            # Ignore a partial line while the evaluator is appending it.
            if None not in row.values() and row.get("success") in ("True", "False"):
                entries[row["seed"]] = (row, table.parent)
    return entries, tables


def cohort_snapshot(cohort, mode, baseline):
    rows, tables = rows_for(cohort)
    failures = []
    bad_measurements = []
    for seed, (row, folder) in rows.items():
        metric = folder / f"d{row['d']}-seed{seed}-{mode}.json"
        if folder == cohort:
            metric = Path(row.get("source", str(folder))) / metric.name
        try:
            measurement = json.loads(read_text(metric))
        except json.JSONDecodeError:
            measurement = {}
        if mode == "odometry" and (measurement.get("heading_source") != "game_compass" or
                                   not math.isclose(measurement.get("yaw_rmse", math.inf), 0, abs_tol=.001)):
            bad_measurements.append(seed)
        if cohort.parent.parent.name == "drift-0-0" and measurement.get("endpoint_horizontal_error") != 0:
            bad_measurements.append(seed)
        if row["success"] == "True":
            continue
        correct_slot = row.get("predicted_slot") == row.get("goal_slot")
        if any(int(row.get(key, 0)) for key in ("deaths", "pose_jumps")):
            diagnosis = "check_simulator_and_pose_trace"
        elif mode == "drift" and seed in baseline and baseline[seed][0]["success"] == "True":
            diagnosis = "drift_route_tracking" if correct_slot else "drift_goal_selection"
        elif mode == "odometry":
            diagnosis = "inspect_heading_source_and_translation_residual"
        else:
            diagnosis = "compare_zero_drift_seed_and_scoring"
        failures.append(dict(seed=seed, reason=row["end_reason"], diagnosis=diagnosis,
                             correct_slot=correct_slot, min_dist=float(row["min_dist"]),
                             measured_error=measurement))
    return dict(n=len(rows), successes=len(rows)-len(failures), failures=failures,
                goal_correct=sum(r.get("predicted_slot")==r.get("goal_slot") for r, _ in rows.values()),
                end_reasons=dict(Counter(r["end_reason"] for r, _ in rows.values())),
                last_result=max((table.stat().st_mtime for table in tables), default=None),
                bad_measurements=bad_measurements)


def run_snapshot(run, mode):
    progress = read_text(run / "progress").strip()
    status = read_text(run / "gpu.status").strip()
    pid = read_text(run / "gpu.pid").strip()
    process_alive = pid.isdigit() and str(run) in read_text(Path(f"/proc/{pid}/cmdline"))
    cohorts = {}
    failures = []
    for cohort in sorted((run / "eval").glob("*/*/visual")):
        distance = int(cohort.parent.name)
        evidence, _ = rows_for(run / f"eval/drift-0-0/{distance}/visual") if mode == "drift" else ({}, [])
        name = str(cohort.relative_to(run / "eval"))
        result = cohorts[name] = cohort_snapshot(cohort, mode, evidence)
        if result["bad_measurements"]:
            failures.append(f"{name} inconsistent pose measurements for {result['bad_measurements']}")
        paths = sorted(cohort.glob("attempt-*.log"), key=lambda path: path.stat().st_mtime)
        if paths and result["n"] < 30:
            with paths[-1].open("rb") as stream:
                stream.seek(max(0, paths[-1].stat().st_size - 16000))
                if match := HARD_ERRORS.search(stream.read().decode(errors="replace")):
                    failures.append(f"{paths[-1].relative_to(run)} {match.group(0)}")
            last_activity = max(result["last_result"] or 0, paths[-1].stat().st_mtime)
            if time.time() - last_activity > (1800 if distance <= 30 else 3600):
                failures.append(f"{name} review stalled evaluator")
    if status and status != "0":
        failures.append(f"gpu.status={status}")
    if not process_alive and not status and progress:
        failures.append("recorded GPU supervisor PID is missing")
    return dict(progress=progress, exit_status=status, launcher_alive=process_alive,
                completed=sum(cohort["n"] for cohort in cohorts.values()),
                cohorts=cohorts, execution_alerts=failures)


def watch(drift, compass, output, interval):
    output.mkdir(parents=True, exist_ok=True)
    previous = None
    while True:
        state = dict(drift=run_snapshot(drift, "drift"), compass=run_snapshot(compass, "odometry"))
        try:
            gpu = subprocess.run(["nvidia-smi", "--id=6,7", "--query-gpu=index,memory.used,utilization.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15,
                                 check=True).stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            gpu = []
        snapshot = dict(time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                        gpu=gpu, **state)
        atomic_write(output / "latest.json", json.dumps(snapshot, indent=2) + "\n")
        if previous != state:
            with (output / "changes.jsonl").open("a") as stream:
                stream.write(json.dumps(snapshot) + "\n")
            previous = state
        if all(item["exit_status"] == "0" for item in state.values()):
            return
        time.sleep(interval)


def drift_guard(drift):
    status = read_text(drift / "gpu.status").strip()
    if not status:
        return "waiting-for-reduced-drift"
    if status != "0":
        return f"review-required-drift-exit-{status}"
    try:
        plan = json.loads(read_text(drift / "drift-schedule.json"))
        rows = json.loads(read_text(drift / "drift-results.json"))
        expected = {(d, *level) for d in plan["distances"] for level in plan["levels"]}
        observed = {(row["distance"], row["position_increment_sigma"], row["yaw_increment_sigma"])
                    for row in rows if row["n"] == 30 and 0 <= row["successes"] <= 30}
        if plan["episodes"] == 240 and len(rows) == len(expected) == 8 and observed == expected:
            return "ready"
    except (KeyError, TypeError, ValueError):
        pass
    return "review-required-drift-coverage"


def gate(drift, compass, command):
    progress = compass / "progress"
    while (state := drift_guard(drift)) != "ready":
        if read_text(progress).strip() != state:
            atomic_write(progress, state + "\n")
        time.sleep(30)
    os.execvp(command[0], command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drift", type=Path)
    parser.add_argument("compass", type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    observer = sub.add_parser("watch")
    observer.add_argument("output", type=Path)
    observer.add_argument("--interval", type=int, default=60)
    launcher = sub.add_parser("gate")
    launcher.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "watch":
        if args.interval < 1:
            parser.error("--interval must be positive")
        watch(args.drift, args.compass, args.output, args.interval)
    elif not args.command:
        parser.error("gate requires the existing compass launch command")
    else:
        gate(args.drift, args.compass, args.command)

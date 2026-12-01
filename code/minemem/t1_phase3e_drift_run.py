"""Evaluate accumulated error with the final learned-goal grid planner."""

import argparse
import csv
import hashlib
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from t1_phase3e_confirmation_run import run_job, save_or_verify, score, verify
from t1_phase3e_drift import LEVELS


DISTANCES = (30,10,60,100)
ICML_DISTANCES = (30,100)


def summary(distance, sigmas, rows):
    measurements = []
    for row in rows:
        path = Path(row["source"])/f"d{distance}-seed{row['seed']}-drift.json"
        measurements.append(dict(seed=int(row["seed"]),success=row["success"]=="True",**json.loads(path.read_text())))
    return dict(distance=distance,position_increment_sigma=sigmas[0],yaw_increment_sigma=sigmas[1],
                median_endpoint_horizontal_error=statistics.median(r["endpoint_horizontal_error"] for r in measurements),
                median_endpoint_yaw_error=statistics.median(r["endpoint_yaw_error"] for r in measurements),
                mean_endpoint_horizontal_error=statistics.mean(r["endpoint_horizontal_error"] for r in measurements),
                mean_endpoint_yaw_error=statistics.mean(r["endpoint_yaw_error"] for r in measurements),
                **score(rows),measurements=measurements)


def work(args):
    run = args.run
    verify(run)
    plan = json.loads((run/"seed-plan.json").read_text())
    if "scene_revision" in plan or len(plan["cases"])!=120:
        raise ValueError("Use the four original v3 confirmation distances")
    digest = (run/"pointer-digest.sha256").read_text().split()[0]
    if hashlib.sha256(args.pointer_weights.read_bytes()).hexdigest()!=digest:
        raise ValueError("The baseline learned goal checkpoint has changed")
    by_distance = {d:[row["seed"] for row in plan["cases"] if row["distance"]==d] for d in args.distances}
    if len(by_distance)!=len(args.distances) or any(len(set(seeds))!=30 or len(seeds)!=30
                                                    for seeds in by_distance.values()):
        raise ValueError("Each selected distance must have 30 distinct registered scenarios")
    schedule = [(d,level) for d in args.distances for level in LEVELS]
    save_or_verify(run/"drift-schedule.json",dict(distances=list(args.distances),levels=[list(level) for level in LEVELS],
                                                 episodes=sum(len(by_distance[d]) for d,_ in schedule)))
    common = ["--training-run",str(args.controller),"--room-weights",str(args.offline/"room-head.pt"),
              "--drift-pointer-weights",str(args.pointer_weights),"--fixtures",str(run/"frozen/fixtures.json"),
              "--batch","3","--oracle-gate",str(args.oracle_gate),"--offline-gate",str(args.offline/"offline_gate.json"),
              "--metrics",str(run/"gpu-eligibility.json")]

    def lane(gpu, jobs):
        groups = []
        for distance,level in jobs:
            label = f"drift-{level[0]:g}-{level[1]:g}"
            rows = run_job(run,f"{label}/{distance}/visual",gpu,by_distance[distance],common,distance,
                           ground_repair=distance==60,pose_drift=level,recovery_harness=run/"harness")
            result = summary(distance,level,rows)
            save_or_verify(run/f"{label}-d{distance}.json",result)
            groups.append(result)
        return groups

    with ThreadPoolExecutor(max_workers=2) as threads:
        jobs = [threads.submit(lane,gpu,schedule[i::2]) for i,gpu in enumerate((6,7))]
        records = [row for job in jobs for row in job.result()]
    rows = sorted(records,key=lambda row:(row["distance"],row["position_increment_sigma"]))
    save_or_verify(run/"drift-results.json",rows)
    fields = ("distance","position_increment_sigma","yaw_increment_sigma","successes","n",
              "median_endpoint_horizontal_error","median_endpoint_yaw_error",
              "mean_endpoint_horizontal_error","mean_endpoint_yaw_error","wilson95")
    with (run/"drift-results.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    verify(run)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run","controller","offline","oracle-gate","pointer-weights"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--distances",type=int,nargs="+",choices=DISTANCES,default=ICML_DISTANCES)
    work(parser.parse_args())

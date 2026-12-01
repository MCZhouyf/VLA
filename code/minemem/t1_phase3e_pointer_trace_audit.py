"""Reconstruct Plan L waypoint selections from frozen pose and prompt logs."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

from t1_phase3e_closed_audit import waypoint
from t1_phase3e_grid_plan import GridRoute, cell
from t1_waypoint import relative_waypoint


def load(folder, row):
    prefix = folder / Path(row["source"]).name / f"d30-seed{row['seed']}"
    config = json.loads(prefix.with_suffix(".json").read_text())
    with gzip.open(f"{prefix}-return.csv.gz", "rt") as stream:
        states = [tuple(float(record[key]) for key in ("x", "z", "yaw")) for record in csv.DictReader(stream)]
    with gzip.open(f"{prefix}-outbound.csv.gz", "rt") as stream:
        outbound = [tuple(float(record[key]) for key in ("x", "z", "yaw")) for record in csv.DictReader(stream)][:-1]
    actions = [json.loads(line) for line in Path(f"{prefix}-actions.jsonl").read_text().splitlines()]
    if len(states) != len(actions) + 1 or len(actions) != int(row["steps"]):
        raise ValueError(f"Frame mismatch for {prefix}")
    return config, states, outbound, actions


def recover_waypoints(states, actions, candidates):
    """Retain every coordinate sequence compatible with reach, timeout and prompts."""
    previous = {}
    alternatives = []
    for step, (pose, action) in enumerate(zip(states[:-1], actions, strict=True)):
        angle, distance = waypoint(action["instruction"])
        guard = action.get("control_override") == "route_heading_guard"
        geometry = [relative_waypoint(pose, point) for point in candidates]
        matching = [i for i, (a, d) in enumerate(geometry)
                    if round(a / 10) % 36 == round(angle / 10) % 36 and round(d) == distance
                    and guard == (abs(a) > 15 and d > .05)]
        current = defaultdict(list)
        if step == 0:
            for i in matching:
                current[(i, 19)] = []
        else:
            expired = []
            for key in previous:
                i, left = key
                if left == 0 or geometry[i][1] <= 1.5:
                    expired.append(key)
                elif i in matching:
                    current[(i, left - 1)].append(key)
            if expired:
                for i in matching:
                    current[(i, 19)].extend(expired)
        if not current:
            return None, step
        alternatives.append(current)
        previous = current
    feasible = set(previous)
    unique = []
    for states_at_step in reversed(alternatives):
        unique.append(feasible)
        feasible = {parent for node in feasible for parent in states_at_step[node]}
    return list(reversed(unique)), None


def intersects(start, end, walls, ground, radius):
    for x0, y0, z0, x1, y1, z1 in walls:
        if not (ground + 1.8 > y0 and ground < y1 + 1):
            continue
        enter, leave = 0., 1.
        for a, b, low, high in zip(start, end, (x0 - radius, z0 - radius),
                                   (x1 + 1 + radius, z1 + 1 + radius), strict=True):
            if a == b:
                if not low < a < high:
                    enter = leave
                    break
                continue
            near, far = sorted(((low - a) / (b - a), (high - a) / (b - a)))
            enter, leave = max(enter, near), min(leave, far)
        if enter < leave:
            return True
    return False


def episode(folder, arm, row):
    config, poses, outbound, actions = load(folder, row)
    points = [p[:2] for p in outbound]
    goal = min(points, key=lambda p: math.dist(p, config["landmark"]))
    route = GridRoute(outbound, goal=goal)
    ground = config["return_pose"]["y"]
    stats = dict(row)
    stats["arm"] = arm
    stats["blocked_translation"] = sum(
        any(a["buttons"].get(key) for key in ("forward", "back", "left", "right"))
        and math.dist(p[:2], q[:2]) < .02
        for (p, q), a in zip(pairwise(poses), actions, strict=True)
    )
    stats["last_200_net"] = math.dist(poses[-1][:2], poses[max(0, len(poses)-201)][:2])
    stats["last_200_traveled"] = sum(math.dist(a[:2], b[:2]) for a,b in pairwise(poses[-201:]))
    stats["far_increases"] = sum(math.dist(q[:2],config["landmark"])-math.dist(p[:2],config["landmark"]) > .10
                                 for p,q in pairwise(poses))
    if arm != "learned":
        return stats
    visits = defaultdict(list)
    for point in points:
        visits[cell(point)].append(point)
    candidates = [min(samples, key=lambda p: math.dist(p, (key[0] + .5, key[1] + .5)))
                  for key, samples in visits.items()]
    possible, fail_step = recover_waypoints(poses, actions, candidates)
    if possible is None:
        stats["reconstruction_failed_at"] = fail_step
        return stats
    counters = Counter()
    for i, states in enumerate(possible):
        if len(states) != 1:
            counters["ambiguous_step"] += 1
            continue
        candidate, left = next(iter(states))
        if left != 19:
            continue
        start, end = poses[i][:2], candidates[candidate]
        if i and len(possible[i-1]) == 1:
            previous, still_left = next(iter(possible[i-1]))
            if previous == candidate:
                counters["duplicate_selection"] += 1
            if still_left == 0 and math.dist(start, candidates[previous]) > 1.5:
                counters["timeout_reselection"] += 1
        counters["resolved_selections"] += 1
        tests = {
            "target_within_1_5": math.dist(start, end) <= 1.5,
            "target_farther_than_6_5": math.dist(start, end) > 6.5,
            "wall_crossing": intersects(start, end, config["walls"], ground, 0),
            "wall_or_near_wall_crossing": intersects(start, end, config["walls"], ground, .29),
            "away_on_graph": route.distance.get(cell(end), math.inf) > route.distance.get(cell(start), math.inf) + 1.,
        }
        for key, yes in tests.items():
            if yes:
                counters[key] += 1
    stats.update(counters)
    return stats


def main(run, output=None):
    all_rows = []
    for arm in ("learned", "grid"):
        folder = run / "eval/L" / arm
        with (folder / "episodes.csv").open() as stream:
            records = [episode(folder,arm,row) for row in csv.DictReader(stream)]
        all_rows.extend(records)
        for status in ("True", "False"):
            subset = [r for r in records if r["success"] == status]
            if not subset:
                continue
            print(arm,status,len(subset))
            for field in ("steps","min_dist","final_dist","horizontal_path","turn_in_place_steps",
                          "heading_guard_steps","waypoint_jumps_tail200","blocked_translation",
                          "last_200_net","last_200_traveled","far_increases"):
                population = [float(r[field]) for r in subset]
                print(field, "median",round(median(population),3),"range",round(min(population),3),round(max(population),3))
            print("near within 4/5/8/12", [sum(float(r["min_dist"]) < threshold for r in subset) for threshold in (4,5,8,12)])
            if arm != "learned":
                continue
            print("fully reconstructed",sum("reconstruction_failed_at" not in r for r in subset))
            for field in ("resolved_selections","ambiguous_step","duplicate_selection","timeout_reselection",
                          "target_within_1_5","target_farther_than_6_5","wall_crossing","wall_or_near_wall_crossing",
                          "away_on_graph"):
                counts = [r.get(field,0) for r in subset]
                print(field,sum(counts),sum(c>0 for c in counts))
            for r in subset:
                print(r["seed"],r["min_dist"],r["final_dist"],r["heading_guard_steps"],r["waypoint_jumps_tail200"],
                      r.get("resolved_selections"),r.get("wall_crossing"),r.get("away_on_graph"),r.get("reconstruction_failed_at"))
    if output:
        columns = tuple(dict.fromkeys(key for row in all_rows for key in row))
        with output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.run, args.output)

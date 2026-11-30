"""Decompose action-integration error from synchronized action and pose traces."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from t1_phase3e_odometry import ActionIntegrator, motion_direction


def read_rows(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path,"rt",newline="") as stream:
        return list(csv.DictReader(stream))


def paired_traces(root, cohort):
    for group in sorted((root/"eval").glob("*/*/visual")):
        aggregate = group/"episodes.csv"
        if not aggregate.is_file():
            continue
        for row in read_rows(aggregate):
            folder = group/Path(row["source"]).name
            yield cohort,int(row["d"]),int(row["seed"]),folder


def wall_near_motion(position, predicted, walls):
    x,y,z = position[:3]
    for x0,y0,z0,x1,y1,z1 in walls:
        if y>=y1+1 or y+1.8<=y0:
            continue
        for fraction in (0.,.5,1.):
            px,pz = x+fraction*predicted[0],z+fraction*predicted[1]
            if x0-.30<=px<=x1+1.30 and z0-.30<=pz<=z1+1.30:
                return True
    return False


def step_cause(before, after, predicted, action, boxes):
    dx = np.array((after[0]-before[0],after[2]-before[2]))
    ay = float(action["yaw"])
    yaw_error = abs((after[3]-before[3]-ay+180)%360-180)
    buttons = action["buttons"]
    stride = any(buttons.get(key,0) for key in ("forward","back","left","right"))
    vertical = after[1]-before[1]
    if yaw_error>.5:
        return "camera_yaw_mismatch",yaw_error
    if buttons.get("jump",0) or vertical>.04:
        return "jump_or_rise",yaw_error
    if vertical<-.04:
        return "descent",yaw_error
    if stride and np.linalg.norm(dx)<.02 and np.linalg.norm(predicted)>.05:
        label = "blocked_near_wall" if wall_near_motion(before,predicted,boxes) else "blocked_elsewhere"
        return label,yaw_error
    if stride and np.linalg.norm(dx-predicted)>.05 and wall_near_motion(before,predicted,boxes):
        return "partial_motion_near_wall",yaw_error
    if stride:
        return ("moving_turn" if abs(ay)>.1 else "straight_motion"),yaw_error
    return ("turn_in_place" if abs(ay)>.1 else "stationary"),yaw_error


def episode(folder, distance, seed, calibration):
    tag = f"d{distance}-seed{seed}"
    config = json.loads((folder/f"{tag}.json").read_text())
    trace = read_rows(folder/f"{tag}-return.csv.gz")
    actions = list(map(json.loads,(folder/f"{tag}-actions.jsonl").read_text().splitlines()))
    if len(trace)!=len(actions)+1:
        raise ValueError(f"Unaligned trace, expected one post-action pose per command for {tag}")
    if any(row["death"]=="True" or row["pose_jump"]=="True" for row in trace):
        raise ValueError(f"{tag} contains an interrupted trajectory")
    poses = np.array([[float(r[key]) for key in ("x","y","z","yaw")] for r in trace])
    integrator = ActionIntegrator(calibration["drag"],calibration["acceleration"])
    integrator.yaw = poses[0,3]
    with_true_heading = np.zeros(2)
    buckets = defaultdict(lambda:dict(steps=0,abs_error=0.,squared_error=0.,vector=np.zeros(2),
                                       heading_vector=np.zeros(2),max_yaw_error=0.))
    drift, yaw_events = [], []
    for step,(before,after,action) in enumerate(zip(poses[:-1],poses[1:],actions,strict=True),1):
        previous = integrator.position.copy()
        integrator.step(action["yaw"],action["buttons"])
        predicted = integrator.position-previous
        actual = after[[0,2]]-before[[0,2]]
        residual = predicted-actual
        with_true_heading = (calibration["drag"]*with_true_heading
                             + calibration["acceleration"]*motion_direction(after[3],action["buttons"]))
        cause,yaw = step_cause(before,after,predicted,action,config["walls"])
        if cause=="camera_yaw_mismatch":
            restored = abs((after[3]-config["return_pose"]["yaw"]+180)%360-180)<.01
            yaw_events.append(dict(step=step,commanded_yaw=action["yaw"],observed_yaw_before=before[3],
                                   observed_yaw_after=after[3],yaw_residual=yaw,back_at_return_yaw=bool(restored)))
        values = buckets[cause]
        values["steps"] += 1
        values["abs_error"] += np.linalg.norm(residual)
        values["squared_error"] += np.dot(residual,residual)
        values["vector"] += residual
        values["heading_vector"] += predicted-with_true_heading
        values["max_yaw_error"] = max(values["max_yaw_error"],yaw)
        drift.append(integrator.position-(after[[0,2]]-poses[0,[0,2]]))
    final = drift[-1]
    endpoint = float(np.linalg.norm(final))
    direction = final/max(endpoint,1e-12)
    rmse = math.sqrt(np.square(drift).sum(axis=1).mean())
    summary = {}
    for cause,values in buckets.items():
        summary[cause] = {key:float(value) for key,value in values.items() if key not in ("vector","heading_vector")}
        summary[cause].update(final_error_contribution=float(values["vector"]@direction),
                              heading_contribution=float(values["heading_vector"]@direction),
                              motion_contribution=float((values["vector"]-values["heading_vector"])@direction))
    if not math.isclose(sum(row["final_error_contribution"] for row in summary.values()),endpoint,abs_tol=1e-6):
        raise ValueError("Per-cause endpoint projections do not sum to the total final error")
    return dict(seed=seed,distance=distance,horizontal_rmse=rmse,final_error=endpoint,
                yaw_mismatches=yaw_events,by_cause=summary)


def summarize(records):
    tables = []
    grouped = defaultdict(list)
    for row in records:
        grouped[row["cohort"],row["distance"]].append(row)
    for (cohort,distance),episodes in sorted(grouped.items()):
        for cause in sorted({key for row in episodes for key in row["by_cause"]}):
            items = [row["by_cause"][cause] for row in episodes if cause in row["by_cause"]]
            n = int(sum(row["steps"] for row in items))
            signed = sum(row["final_error_contribution"] for row in items)/len(episodes)
            tables.append(dict(cohort=cohort,distance=distance,cause=cause,episodes=len(episodes),steps=n,
                mean_step_error=sum(row["abs_error"] for row in items)/n,
                step_error_rmse=math.sqrt(sum(row["squared_error"] for row in items)/n),
                mean_signed_final_contribution=signed,
                mean_heading_contribution=sum(row["heading_contribution"] for row in items)/len(episodes),
                mean_motion_contribution=sum(row["motion_contribution"] for row in items)/len(episodes),
                max_yaw_error=max(row["max_yaw_error"] for row in items)))
    return tables


def diagnose(args):
    calibration = json.loads(args.calibration.read_text())
    archived = [("calibration_holdout",30,seed,args.offline) for seed in calibration["test_seeds"]]
    controls = list(paired_traces(args.confirmation,"true_pose_closed_loop"))
    integrated = list(paired_traces(args.odometry,"action_only_closed_loop"))
    if (len(archived),len(controls),len(integrated))!=(15,120,120):
        raise ValueError("Expected 15 archived holdouts, 120 paired controls, and 120 action-only trials")
    records = []
    for cohort,distance,seed,folder in [*archived,*controls,*integrated]:
        record = dict(cohort=cohort,**episode(folder,distance,seed,calibration))
        if cohort=="action_only_closed_loop":
            live = json.loads((folder/f"d{distance}-seed{seed}-odometry.json").read_text())
            record["live_horizontal_rmse"] = live["horizontal_rmse"]
            record["rmse_difference_from_live"] = record["horizontal_rmse"]-live["horizontal_rmse"]
        records.append(record)
    rows = summarize(records)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"odometry-errors.json").write_text(json.dumps(records,indent=2)+"\n")
    with (args.output/"odometry-error-breakdown.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calibration","offline","confirmation","odometry","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    diagnose(parser.parse_args())

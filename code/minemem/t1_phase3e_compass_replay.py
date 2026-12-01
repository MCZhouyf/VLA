"""Replay archived action-only trials with and without measured heading."""

import argparse
import csv
import gzip
import json
import math
import statistics
from pathlib import Path

from t1_phase3e_odometry import ActionIntegrator


def replay(base, output):
    calibration = json.loads((base/"harness/odometry-calibration.json").read_text())
    summaries, records = {}, []
    for distance in (10,30,60,100):
        group = base/f"eval/odometry/{distance}/visual"
        with (group/"episodes.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows)!=30 or len({r["seed"] for r in rows})!=30:
            raise ValueError(f"Expected 30 distinct archived trials at {distance} blocks")
        relevant = []
        for row in rows:
            folder = group/Path(row["source"]).name
            tag = f"d{distance}-seed{row['seed']}"
            with gzip.open(folder/f"{tag}-return.csv.gz","rt") as stream:
                states = [tuple(float(s[key]) for key in ("x","z","yaw")) for s in csv.DictReader(stream)]
            actions = list(map(json.loads,(folder/f"{tag}-actions.jsonl").read_text().splitlines()))
            x0,z0,yaw0 = states[0]
            record = dict(distance=distance,seed=int(row["seed"]),frames=len(actions))
            for name in ("commands","compass"):
                model = ActionIntegrator(calibration["drag"],calibration["acceleration"])
                model.yaw = yaw0
                errors = []
                for (x,z,yaw),action in zip(states[1:],actions,strict=True):
                    dx,dz,_ = model.step(action["yaw"],action["buttons"],measured_yaw=yaw if name=="compass" else None)
                    errors.append(math.hypot(dx+x0-x,dz+z0-z))
                record[f"{name}_rmse"] = math.sqrt(statistics.mean(d*d for d in errors))
                record[f"{name}_endpoint_error"] = errors[-1]
            relevant.append(record)
        records.extend(relevant)
        summaries[str(distance)] = {key:statistics.median(r[key] for r in relevant)
                                   for key in relevant[0] if key.endswith(("rmse","error"))}
    output.mkdir(parents=True,exist_ok=True)
    (output/"compass-trace-replay.json").write_text(json.dumps(
        dict(scope="offline replay of original action-only closed-loop actions",by_distance=summaries),indent=2)+"\n")
    with (output/"compass-trace-replay.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    replay(args.baseline,args.output)

"""Seal the development gates and consume the frozen twin cohort once."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from t1_phase3e_icml_heads import GROUPS, Head, collate, evaluate, examples_for


SEEDS = (20261201, 20261202, 20261203)
RATIOS = (1., .01, .05, .20, .50)
SEAL = "formal-evaluation-seal.json"
CLAIM = "formal-evaluation-started.json"
SOURCE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_counts(first, second):
    return (first["count"],first["n"]) == (second["count"],second["n"])


def write_exclusive(path, payload):
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def cohort(run):
    plan = read_json(run / "plan.json")["cases"]
    cases = read_json(run / "holdout-index.json")["archives"]
    identity = lambda row: (row["seed"], row["world"], row["gold"])
    require(len(plan)==len(cases)==60 and {identity(row) for row in plan}=={identity(row) for row in cases}
            and len({row["world"] for row in cases})==60
            and all(row["split"]=="test" and row["paired"] and row["paired_poses_equal"] for row in cases),
            "The held-out archives must match all sixty preregistered twin scenes")
    audit = read_json(run / "junction-state-audit.json")
    require(len(audit)==60 and {(row["seed"],row["world"]) for row in audit}==
            {(row["seed"],row["world"]) for row in cases} and all(len(set(row["states"]))==3 for row in audit),
            "Require three audited states for every frozen scene")
    return {row["seed"]: row for row in audit}


def bindings(run):
    names = ["plan.json", "plan.sha256", "holdout-index.json", "junction-state-audit.json",
             "development-augmented-data/examples.pt", "development-augmented-data/data-audit.json",
             "prefit-checkpoints.sha256", *(f"prefit-{seed}/metrics.json" for seed in SEEDS)]
    sources = ["t1_phase3e_icml_once.py", "t1_phase3e_icml_heads.py", "t1_phase3e_icml_data.py",
               "t1_phase3e_grid_plan.py", "t1_phase3e_pair_features.py"]
    if (run/"common-follower-audit.json").is_file():
        names.extend(("common-follower-audit.json","common-follower.pt"))
        sources.append("t1_phase3e_icml_calibrate.py")
    return dict(run={name:digest(run/name) for name in names},
                source={name:digest(SOURCE/name) for name in sources})


def checkpoints(run):
    manifest = (run / "prefit-checkpoints.sha256").read_text().splitlines()
    expected = {f"prefit-{seed}/{seed}-{ratio:g}-{group}.pt"
                for seed in SEEDS for ratio in RATIOS for group in GROUPS}
    require(len(manifest)==len(expected) and {line.split()[1] for line in manifest}==expected,
            "The checkpoint manifest must cover exactly 60 registered conditions")
    subprocess.run(["sha256sum","--check","--quiet","prefit-checkpoints.sha256"],cwd=run,check=True)


def development_gates(run):
    path = run / "development-augmented-data/examples.pt"
    audit = read_json(path.parent / "data-audit.json")
    require(audit["fresh_test"] is False and audit["development_pair_augmentation"] is True
            and audit["goal_geometry"]=="relative_direction_and_distance_to_committed_graph_lookahead",
            "The upper bounds must run on the older paired development dataset")
    rows = torch.load(path,map_location="cpu",weights_only=True)
    training = [row for row in rows if row["split"]=="train"]
    validation = [row for row in rows if row["split"]=="validation" and row["dependent"]]
    first = training[0]
    results = {}
    shared = None
    if (run/"common-follower-audit.json").is_file():
        calibration = read_json(run/"common-follower-audit.json")
        checkpoint = run/"common-follower.pt"
        require(digest(checkpoint)==calibration["follower_sha256"]
                and calibration["formal_holdout_used"] is False
                and all(metric["rate"]>=.98 for metric in calibration["after"].values()),
                "The shared follower must pass calibration and validation before the freeze")
        shared = torch.load(checkpoint,map_location="cpu",weights_only=True)
    with torch.inference_mode():
        for seed in SEEDS:
            metrics = read_json(run / f"prefit-{seed}/metrics.json")
            require(set(metrics)=={f"{seed}/{ratio:g}/{group}" for ratio in RATIOS for group in GROUPS},
                    f"Wrong development conditions for seed {seed}")
            sampled = examples_for(training,"E1",1.,400*32,seed)
            require(all(row["dependent"] for row in sampled) and
                    metrics[f"{seed}/1/E1"]["samples"]=={"train/junction":12800},
                    "E1 at 100% must have trained solely on junction actions")
            seen = list({(row["seed"],row["state_index"],row["room"]):row for row in sampled}.values())
            for ratio,group in [(1.,"E1"),*((ratio,"E4") for ratio in RATIOS)]:
                model = Head(first["memory"].shape[1],len(first["current"]),len(first["prior"]))
                model.load_state_dict(torch.load(run/f"prefit-{seed}/{seed}-{ratio:g}-{group}.pt",map_location="cpu",
                                                 weights_only=True))
                key = f"{seed}/{ratio:g}/{group}"
                if group=="E1":
                    trained,_ = evaluate(model,seen,group,"train",probes=False)
                    held,_ = evaluate(model,validation,group,"validation",probes=False)
                    train = trained["junction"]["action_accuracy"]
                    val = held["junction"]["action_accuracy"]
                    require(train["rate"]>=.85 and same_counts(val,metrics[key]["metrics"]["validation"]["junction"]["action_accuracy"]),
                            f"E1 upper bound failed at {key}")
                    results[key] = dict(train=train,validation=val,sampled_junction_actions=len(sampled))
                else:
                    if shared is not None:
                        state = model.state_dict()
                        require(set(shared)=={name for name in state if name.startswith("follower.")}
                                and all(torch.equal(state[name],value) for name,value in shared.items()),
                                f"E4 used a different follower at {key}")
                    held,_ = evaluate(model,validation,group,"validation",probes=False)
                    oracle = held["junction"]["oracle_action_accuracy"]
                    batch = collate(validation[:2])
                    standard = model(batch,group)
                    swapped = model(dict(batch,room=1-batch["room"],cell_slot=1-batch["cell_slot"]),group)
                    selected = standard["goal"].argmax(-1)
                    direct = model.follow(batch["relative_cells"][torch.arange(len(selected)),selected])
                    require(model.follower[0].in_features==3 and oracle["rate"]>=.98
                            and same_counts(oracle,metrics[key]["metrics"]["validation"]["junction"]["oracle_action_accuracy"])
                            and torch.equal(standard["action"],direct)
                            and torch.equal(swapped["action"],standard["action"]),
                            f"E4 geometric follower or oracle check failed at {key}")
                    results[key] = dict(oracle=oracle,inputs=["relative_angle", "sin_relative_angle", "log_distance"],
                                        room_label_swap_preserved_action=True)
    return results


def verify_seal(run):
    evidence = read_json(run/SEAL)
    require(evidence["bindings"]==bindings(run), "The sealed data, metrics, or source code changed")
    checkpoints(run)
    return evidence


def seal(run):
    require(not (run/CLAIM).exists() and not any(run.glob("ratio-*/predictions.jsonl"))
            and not (run/"ratio-metrics.json").exists(), "The formal cohort already has an evaluation attempt")
    cohort(run)
    subprocess.run(["sha256sum","--check","--quiet","plan.sha256"],cwd=run,check=True)
    if (run/SEAL).is_file():
        verify_seal(run)
        return
    checkpoints(run)
    audited = development_gates(run)
    write_exclusive(run/SEAL,dict(created_at=timestamp(),bindings=bindings(run),development_gates=audited,
                                  test_pairs=60,states_per_pair=3,fits=60))


def timestamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def score(run):
    require(not (run/CLAIM).exists() and not any((run/f"ratio-{seed}").exists() for seed in SEEDS),
            "The formal cohort already has an evaluation attempt")
    evidence = verify_seal(run)
    scenes = cohort(run)
    fresh = run / "fresh-data/examples.pt"
    audit = read_json(fresh.parent/"data-audit.json")
    require(audit["fresh_test"] and audit["test_scene_pairs"]==60
            and audit["sha256"]["fresh_holdout"]==evidence["bindings"]["run"]["holdout-index.json"],
            "The scoring data must be built from the sealed holdout index")
    rows = torch.load(fresh,map_location="cpu",weights_only=True)
    states = [(row["seed"],row["world"],row["state_index"],row["room"]) for row in rows
              if row["split"]=="test" and row["dependent"]]
    expected = {(seed,scene["world"],state,arm) for seed,scene in scenes.items()
                for state in scene["states"] for arm in (0,1)}
    require(len(states)==len(expected)==360 and set(states)==expected, "Unexpected formal twin states")
    del rows
    write_exclusive(run/CLAIM,dict(started_at=timestamp(),seal_sha256=digest(run/SEAL),
                    examples_sha256=digest(fresh),twin_junction_records=len(states)))
    jobs = []
    for seed in SEEDS:
        with (run/f"ratio-{seed}.log").open("x") as log:
            jobs.append(subprocess.Popen([sys.executable,"-B","-u",str(SOURCE/"t1_phase3e_icml_heads.py"),
                "--data",str(fresh),"--output",str(run/f"ratio-{seed}"),"--ratios",*map(str,RATIOS),
                "--seeds",str(seed),"--checkpoints",str(run/f"prefit-{seed}")],stdout=log,stderr=subprocess.STDOUT))
    require(all(status==0 for status in [job.wait() for job in jobs]), "Review the single scoring attempt")
    combined = {}
    for seed in SEEDS:
        combined.update(read_json(run/f"ratio-{seed}/metrics.json"))
    require(len(combined)==60, "The single scoring run must contain all 60 fits")
    write_exclusive(run/"ratio-metrics.json",combined)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","score"))
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"seal":seal,"score":score}[args.mode](args.run)

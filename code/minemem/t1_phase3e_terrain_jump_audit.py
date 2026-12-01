"""Audit training-sample coverage and matched terrain rollouts."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from t1_waypoint import teacher_waypoints, waypoint_labels


JUMP_TOKEN = "<|reserved_special_token_206|>"
JUMP_TOKEN_ID = 151863
TERRAINS = ("elevation", "steps", "water", "trees")


def training_audit(run):
    config = json.loads((run/"controller/training_config.json").read_text())
    fitted = json.loads((run/"controller/summary.json").read_text())
    staged = json.loads((run/"archive-stage.log").read_text())
    index = (run/"index/dataset.jsonl").read_bytes()
    if hashlib.sha256(index).hexdigest() != config["dataset_sha256"] or config["dataset_sha256"] != staged["dataset_sha256"]:
        raise ValueError("The audited index must match both training and staged archives")
    if config["epochs"] != 1 or any(config.get(key) for key in ("balance_sources", "paired_replay", "interleave_visible")):
        raise ValueError("Expected the one-epoch unbalanced terrain training schedule")
    rows = [r for r in map(json.loads, index.splitlines()) if r["split"] == "train" and r["selected_labels"] > 0]
    random.Random(config["seed"]).shuffle(rows)
    remaining = fitted["supervised_examples"]
    counts = defaultdict(Counter)
    for row in rows:
        start, stop = row["outbound_frames"], row["selected_frames"]
        indices = list(range(start, stop))
        random.Random(config["seed"] + row["scene_seed"]).shuffle(indices)
        used = set(indices[:remaining])
        remaining -= len(used)
        with ZipFile(Path(staged["path"])/Path(row["path"]).name) as archive:
            episode = json.loads(archive.read("episode.json"))
            frame_crc = [archive.getinfo(f"{i:05d}.jpg").CRC for i in range(stop)]
        poses = episode["pose"]
        labels = episode["action"]
        prompts = [waypoint_labels(pose, point) for pose, point in
                   zip(poses[start:], teacher_waypoints(episode), strict=True)]
        signatures = [(tuple(frame_crc[i-2:i+1]), prompts[i-start]) for i in range(start, stop)]
        without_jump = {signatures[i-start] for i in indices if JUMP_TOKEN not in labels[i]}
        group = counts[row["terrain"]]
        group.update(available_actions=len(indices), trained_actions=len(used), trained_episodes=bool(used))
        for i in indices:
            if JUMP_TOKEN not in labels[i]:
                continue
            exact_visual = signatures[i-start] in without_jump
            similar_pose = any(
                JUMP_TOKEN not in labels[j] and prompts[j-start] == prompts[i-start]
                and math.dist(poses[i][:2], poses[j][:2]) < .02
                and abs((poses[i][2]-poses[j][2]+180) % 360-180) < .2
                for j in range(max(start, i-6), i)
            )
            group.update(available_jump=1, available_jump_with_identical_image_crc_and_prompt=exact_visual,
                         available_jump_preceded_by_nonjump_with_similar_pose_and_prompt=similar_pose,
                         trained_jump=i in used,
                         trained_jump_with_identical_image_crc_and_prompt=i in used and exact_visual,
                         trained_jump_preceded_by_nonjump_with_similar_pose_and_prompt=i in used and similar_pose)
    if remaining:
        raise ValueError("Unable to reconstruct all optimized samples")
    totals = Counter()
    for group in counts.values():
        totals.update(group)
    return dict(index_sha256=config["dataset_sha256"], seed=config["seed"], updates=fitted["updates"],
                criterion=dict(prior_frames=6, horizontal_delta_under=.02, yaw_delta_under_degrees=.2),
                totals=dict(totals), by_terrain={k:dict(v) for k,v in counts.items()})


def read_scores(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def paired_audit(baseline, repair):
    fields = ("seed", "world_seed", "terrain", "goal_slot", "return_limit")
    before = {row["seed"]: row for row in read_scores(baseline/"evaluation-7b.csv")}
    paired = {}
    for path in sorted((repair/"eval/post-repair").glob("gpu-*/attempt-*/episodes.csv")):
        for row in read_scores(path):
            if row.get("success") not in ("True", "False") or any(row.get(key) is None for key in fields):
                continue
            seed = row["seed"]
            reference = before[seed]
            if seed in paired or any(reference[key] != row[key] for key in fields):
                raise ValueError(f"Duplicate or mismatched repaired trial {seed}")
            counts = Counter()
            with (path.parent/f"d30-seed{seed}-actions.jsonl").open() as stream:
                for line in stream:
                    action = json.loads(line)
                    raw_jump = JUMP_TOKEN in action["raw_text"] or JUMP_TOKEN_ID in action["raw_token_ids"]
                    proposed = action.get("proposed_environment", action)["buttons"].get("jump", 0)
                    executed = action["buttons"].get("jump", 0)
                    counts.update(action_rows=1, raw_jump_token=raw_jump,
                                  proposed_jump=bool(proposed), executed_jump=bool(executed),
                                  overwritten_jump=bool(proposed and not executed))
            if counts["action_rows"] != int(row["steps"]) or counts["executed_jump"] != int(row["jump_commands"]):
                raise ValueError(f"Action log and score disagree for {seed}")
            pair = {key: row[key] for key in fields}
            for key in ("success", "steps", "blocked_steps", "end_reason", "min_dist", "jump_commands"):
                pair[f"before_{key}"], pair[f"after_{key}"] = reference[key], row[key]
            pair.update(counts)
            paired[seed] = pair
    summary = {}
    for terrain in TERRAINS[:3]:
        group = [row for row in paired.values() if row["terrain"] == terrain]
        planned = sum(row["terrain"] == terrain for row in before.values())
        summary[terrain] = dict(planned=planned, paired=len(group),
                                baseline_successes=sum(row["before_success"] == "True" for row in group),
                                repaired_successes=sum(row["after_success"] == "True" for row in group),
                                raw_jump_token=sum(row["raw_jump_token"] for row in group),
                                proposed_jump=sum(row["proposed_jump"] for row in group),
                                executed_jump=sum(row["executed_jump"] for row in group),
                                overwritten_jump=sum(row["overwritten_jump"] for row in group),
                                repaired_steps=sum(row["action_rows"] for row in group),
                                repaired_end=dict(Counter(row["after_end_reason"] for row in group)))
    return [paired[seed] for seed in sorted(paired)], summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("training", "paired"):
        command = commands.add_parser(mode)
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if mode == "paired":
            command.add_argument("--baseline", type=Path, required=True)
            command.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "training":
        summary = training_audit(args.run)
    else:
        pairs, summary = paired_audit(args.baseline, args.run)
        if not pairs:
            raise ValueError("No completed repaired trials to audit")
        with args.pairs.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(pairs)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()

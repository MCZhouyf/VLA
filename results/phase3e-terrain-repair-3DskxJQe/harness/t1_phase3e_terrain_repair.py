"""Collect terrain obstacle corrections and pair the repaired controller with its baseline."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import check_output, run
from zipfile import ZipFile

from phase1_metrics import wilson
from t1_collect import DART_PROBABILITY, write_episode
from t1_data_index import read_episodes
from t1_dual_enclosure import configure_rendering
from t1_phase3e import PROTOCOL, frozen_gold_slots
from t1_phase3e_confirmation_cpu import existing_seeds, save
from t1_phase3e_confirmation_run import run_job
from t1_phase3e_terrain import TerrainArena, terrain_layout
from t1_safety import StepTrace


OBSTACLE_LAYERS = ("elevation", "steps", "water")


def register(args):
    inventory = check_output(["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True).strip()
    worlds, scenes, sources = existing_seeds(args.checkout)
    original = json.loads(args.evaluation_plan.read_text())["cases"]
    worlds.update(row["world_seed"] for row in original)
    scenes.update(row["seed"] for row in original)
    key = hashlib.sha256(args.evaluation_plan.read_bytes()).hexdigest()
    rng = random.Random(f"T1 terrain obstacle correction {inventory} {key}")
    cases = []
    for layer in OBSTACLE_LAYERS:
        for role, count in (("teacher", 12), ("dart", 12), ("validation", 6)):
            while True:
                seeds = rng.sample(range(1_810_000_000, 1_811_000_000), count)
                if scenes.intersection(seeds):
                    continue
                try:
                    slots = frozen_gold_slots(seeds)
                except ValueError:
                    continue
                break
            for seed, slot in zip(seeds, slots, strict=True):
                world = rng.randrange(89_000_000, 90_000_000)
                while world in worlds:
                    world = rng.randrange(89_000_000, 90_000_000)
                cases.append(dict(seed=seed, world_seed=world, distance=30, goal_slot=slot, terrain=layer,
                                  role=role, layout=terrain_layout(seed, layer)))
                worlds.add(world)
                scenes.add(seed)
    args.output.mkdir()
    save(args.output/"seed-plan.json", dict(inventory_commit=inventory, parent_seed_plan_sha256=key, cases=cases))
    save(args.output/"seed-audit.json", dict(world_overlap=0, scene_overlap=0, sources=sources,
         counts={f"{layer}/{role}": sum(r["terrain"]==layer and r["role"]==role for r in cases)
                 for layer in OBSTACLE_LAYERS for role in ("teacher", "dart", "validation")}))


class ObstacleCaptureArena(TerrainArena):
    jump_labels = 0
    water_protection = None

    def executed_return_action(self, correction):
        if self.perturb_return and self.water_protection is not None:
            origin, intervals = self.water_protection
            pose = self.info["player_pos"]
            depth = sum((pose[axis] - center) * direction
                        for axis, center, direction in zip(("x", "z"), origin, self.direction, strict=True))
            if any(lo <= depth <= hi for lo, hi in intervals):
                self.noise_remaining = 0
                return correction
        return super().executed_return_action(correction)

    def teacher_step(self, yaw_delta=0.0, forward=False, jump=False, record=False):
        super().teacher_step(yaw_delta, forward, jump, record)
        if not record and self.capture is not None and jump:
            self.jump_labels += 1


def collect_case(row, output):
    arena = ObstacleCaptureArena(row["world_seed"], row["terrain"], effects=True)
    try:
        scene = arena.setup(row["seed"], 30, row["goal_slot"])
        if json.loads(json.dumps(scene["terrain"])) != row["layout"]:
            raise ValueError(f"Unexpected terrain geometry for {row['seed']}")
        arena.capture = deque(maxlen=2)
        try:
            arena.outward(scene, StepTrace(None))
            history = list(arena.capture)
        finally:
            arena.capture = None
        dart = row["role"] == "dart"
        if dart:
            scene["dart"] = dict(probability=DART_PROBABILITY, duration=[1, 3])
            if row["terrain"] == "water":
                # A stop or turn in the pool can interrupt the teacher's water exit.
                intervals = [(depth-2, depth+5) for depth in scene["terrain"]["pool_depths"]]
                x, _, z = scene["arena_origin"]
                arena.water_protection = ((x+.5, z+.5), intervals)
                scene["dart"]["protected_pool_depths"] = intervals
        returns = arena.collect_route(scene, dart)
        scene["teacher_jump_labels"] = arena.jump_labels
        split = "validation" if row["role"] == "validation" else "train"
        result = write_episode(output, scene, history, returns, split, 30)
        return dict(result, terrain=row["terrain"], role=row["role"], teacher_jump_labels=arena.jump_labels)
    finally:
        arena.sim.close()


def collect(args):
    configure_rendering(args.output)
    plan = json.loads(args.plan.read_text())["cases"]
    completed = {json.loads(line)["scene_seed"] for root in args.previous
                 for path in root.glob("worker-*/episodes.jsonl") for line in path.read_text().splitlines()}
    cases = [row for row in plan if row["seed"] not in completed]
    failed = 0
    with (args.output/"episodes.jsonl").open("x") as output:
        for row in cases[args.worker::args.workers]:
            try:
                result = collect_case(row, args.output)
            except RuntimeError as error:
                failed += 1
                print(f"{row['seed']} {row['terrain']} {row['role']} retryable: {error}", flush=True)
                continue
            output.write(json.dumps(result)+"\n")
            output.flush()
            print(f"{row['seed']} {row['terrain']} {row['role']} {result['return_frames']} return frames, "
                  f"{result['teacher_jump_labels']} jump labels", flush=True)
    if failed:
        raise SystemExit(1)


def build_index(args):
    from jarvisvla.inference.action_mapping import map_control_token

    attempted = read_episodes(args.attempts, protocol=PROTOCOL)
    by_seed = {row["scene_seed"]: row for row in attempted}
    plan = {row["seed"]: row for row in json.loads(args.plan.read_text())["cases"]}
    if by_seed.keys() - plan.keys():
        raise ValueError("The collection contains an unregistered correction trajectory")
    counts, labels, jumps = Counter(), Counter(), Counter()
    jump_token = map_control_token(1, 7, "qwen2_vl")
    for seed, row in by_seed.items():
        expected = plan[seed]
        if any(row[key]!=expected[key] for key in ("world_seed", "role", "terrain")):
            raise ValueError(f"Unexpected correction trajectory {seed}")
        key = f"{row['terrain']}/{row['role']}"
        with ZipFile(row["path"]) as archive:
            encoded = json.loads(archive.read("episode.json"))["action"][row["outbound_frames"]:]
        if sum(jump_token in label for label in encoded) != row["teacher_jump_labels"]:
            raise ValueError(f"Encoded jump labels disagree with teacher actions for {seed}")
        counts[key] += 1
        labels[key] += row["return_frames"]
        jumps[key] += row["teacher_jump_labels"]
    required = {f"{row['terrain']}/{row['role']}" for row in plan.values()}
    if any(not jumps[group] for group in required):
        raise ValueError(f"Missing supervised jump examples in {dict(jumps)}")
    args.output.mkdir()
    index = args.output/"dataset.jsonl"
    with index.open("x") as stream:
        for row in sorted(attempted, key=lambda row: row["scene_seed"]):
            stream.write(json.dumps(dict(row, selected_frames=row["frames"], selected_labels=row["return_frames"]))+"\n")
    save(args.output/"summary.json", dict(trajectories=counts, return_frames=labels, teacher_jump_labels=jumps,
         missing_after_retry=sorted(plan.keys()-by_seed.keys()),
         index_sha256=hashlib.sha256(index.read_bytes()).hexdigest()))


def read_scores(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(args):
    run(["sha256sum", "--check", "--quiet", "harness.sha256"], cwd=args.run, check=True)
    parent_plan = args.baseline/"seed-plan.json"
    registration = json.loads((args.run/"seed-plan.json").read_text())
    if hashlib.sha256(parent_plan.read_bytes()).hexdigest()!=registration["parent_seed_plan_sha256"]:
        raise ValueError("The paired baseline must use the originally registered terrain seeds")
    decisions = json.loads((args.baseline/"terrain-results.json").read_text())
    layers = {layer for layer in OBSTACLE_LAYERS if decisions[layer]["decision"]=="collect-teacher-and-finetune"}
    if not layers:
        raise ValueError("No obstacle layer met the preregistered short-finetuning condition")
    before = [row for row in read_scores(args.baseline/"evaluation-7b.csv") if row["terrain"] in layers]
    options = ["--training-run", str(args.controller), "--plan", str(parent_plan),
               "--fixtures", str(args.baseline/"evaluation-fixtures.json"), "--cohort", "evaluation", "--batch", "3"]
    seeds = [int(row["seed"]) for row in before]
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as workers:
        futures = [workers.submit(run_job, args.run, f"post-repair/gpu-{gpu}", gpu, seeds[i::len(args.gpus)], options,
                                  recovery_harness=args.run/"harness", harness_mode="terrain")
                   for i, gpu in enumerate(args.gpus)]
        rows = [row for future in futures for row in future.result()]

    def identity(row):
        return tuple(row[key] for key in ("seed", "world_seed", "terrain", "return_limit", "goal_slot"))

    after = {identity(row): row for row in rows}
    if after.keys() != {identity(row) for row in before} or len(rows)!=len(after):
        raise ValueError("The before and after measurements do not match")
    results, paired_rows = {}, []
    for layer in sorted(layers):
        pairs = [(row, after[identity(row)]) for row in before if row["terrain"]==layer]
        if len(pairs)!=30:
            raise ValueError(f"Expected the 30 registered evaluation scenes for {layer}")
        old, new = (sum(pair[i]["success"]=="True" for pair in pairs) for i in range(2))
        transitions = Counter(f"{a['success']}_to_{b['success']}" for a,b in pairs)
        results[layer] = dict(before=old, after=new, n=len(pairs), wilson_after=wilson(new,len(pairs)),
                              successes_gained=new-old, paired_transitions=transitions,
                              executed_jumps=sum(int(b["jump_commands"]) for _,b in pairs),
                              end_reasons=Counter(b["end_reason"] for _,b in pairs))
        for a,b in pairs:
            record = {key: a[key] for key in ("terrain","seed","world_seed","goal_slot","return_limit")}
            for key in ("success","steps","jump_commands","blocked_steps","min_dist","end_reason"):
                record[f"before_{key}"], record[f"after_{key}"] = a[key], b[key]
            paired_rows.append(record)
    with (args.run/"post-repair-episodes.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.run/"post-repair-pairs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)
    save(args.run/"post-repair-results.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("register")
    for name in ("checkout", "evaluation-plan", "output"):
        new.add_argument(f"--{name}", type=Path, required=True)
    capture = commands.add_parser("collect")
    for name in ("plan", "output"):
        capture.add_argument(f"--{name}", type=Path, required=True)
    capture.add_argument("--worker", type=int, required=True)
    capture.add_argument("--workers", type=int, required=True)
    capture.add_argument("--previous", type=Path, nargs="*", default=())
    index = commands.add_parser("index")
    index.add_argument("--attempts", type=Path, nargs="+", required=True)
    index.add_argument("--plan", type=Path, required=True)
    index.add_argument("--output", type=Path, required=True)
    paired = commands.add_parser("evaluate")
    for name in ("run", "baseline", "controller"):
        paired.add_argument(f"--{name}", type=Path, required=True)
    paired.add_argument("--gpus", type=int, nargs="+", choices=(6, 7), default=(6, 7))
    args = parser.parse_args()
    {"register": register, "collect": collect, "index": build_index, "evaluate": evaluate}[args.command](args)


if __name__=="__main__":
    main()

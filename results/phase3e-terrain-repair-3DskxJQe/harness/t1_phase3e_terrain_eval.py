"""Qualify new T1 terrain and compare matched oracle-waypoint controllers."""

import argparse
import csv
import json
import math
import random
from collections import Counter
from copy import copy
from itertools import pairwise
from pathlib import Path

from phase1_metrics import wilson
from t1_phase3e_confirmation_cpu import FROZEN, existing_seeds, save
from t1_phase3e_grid_plan import heading_turn
from t1_phase3e_terrain import LAYERS, TerrainArena, terrain_layout
from t1_pose_replay import return_by_pose
from t1_respawn import record_config
from t1_safety import StepTrace
from t1_v4 import SUCCESS_RADIUS
from t1_waypoint import RouteLookahead, WaypointTurnStabilizer, project, waypoint_instruction, waypoint_labels


EXTRA = ("terrain","arm","goal_slot","blocked_steps","jump_commands","mean_waypoint_distance",
         "mean_route_deviation","max_route_deviation","heading_guard_steps","stabilizer_steps")


def plan(checkout, output):
    from subprocess import check_output

    inventory = check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()
    old_worlds,old_scenes,sources = existing_seeds(checkout)
    from t1_phase3e import frozen_gold_slots

    rng = random.Random(f"T1 natural terrain 2026-11-30 {inventory}")
    used_worlds,used_scenes = set(old_worlds),set(old_scenes)
    cases = []
    for layer in LAYERS:
        for cohort,n in (("pilot",2),("evaluation",30)):
            while True:
                scenarios = rng.sample(range(1_800_000_000,1_801_000_000),n)
                if set(scenarios)&used_scenes:
                    continue
                try:
                    slots = frozen_gold_slots(scenarios)
                except ValueError:
                    continue
                break
            used_scenes.update(scenarios)
            for seed,slot in zip(scenarios,slots,strict=True):
                world = rng.randrange(88_000_000,89_000_000)
                while world in used_worlds:
                    world = rng.randrange(88_000_000,89_000_000)
                used_worlds.add(world)
                cases.append(dict(seed=seed,world_seed=world,distance=30,goal_slot=slot,terrain=layer,cohort=cohort,
                                  layout=terrain_layout(seed,layer)))
    output.mkdir()
    save(output/"seed-plan.json",dict(frozen_commit=FROZEN,inventory_commit=inventory,cases=cases))
    save(output/"seed-audit.json",dict(old_worlds=len(old_worlds),old_scenarios=len(old_scenes),
         world_overlap=len({r["world_seed"] for r in cases}&old_worlds),
         scene_overlap=len({r["seed"] for r in cases}&old_scenes),sources=sources))


class TerrainWaypoints:
    def __init__(self, config):
        start = config["return_pose"]
        self.route = RouteLookahead((start["x"],start["z"]),config["teacher_targets"])
        self.near = []
        self.deviations = []
        self.turn = None

    def __call__(self, info):
        current = tuple(float(info["player_pos"][key]) for key in ("x","z","yaw"))
        position = current[:2]
        target = self.route.target(current)
        self.near.append(math.dist(position,target))
        self.deviations.append(min(math.dist(position,project(position,a,b)[1])
                                   for a,b in pairwise(self.route.points)))
        self.turn = heading_turn(current,target)
        return waypoint_instruction(*waypoint_labels(current,target))

    def corrective_yaw(self):
        return self.turn


def blocked_and_jumps(trace):
    if len(trace.rows)!=len(trace.controls)+1:
        raise ValueError("Movement traces must contain the initial pose and one pose per executed action")
    consecutive = blocked = jumps = 0
    for previous,current,step in zip(trace.rows[:-1],trace.rows[1:],trace.controls,strict=True):
        buttons = step["buttons"]
        requested = any(buttons.get(key,0) for key in ("forward","back","left","right"))
        dxz = math.dist((previous[1],previous[3]),(current[1],current[3]))
        stationary = requested and dxz<.02 and abs(current[2]-previous[2])<.04
        if not stationary:
            blocked += consecutive if consecutive>=5 else 0
        consecutive = consecutive+1 if stationary else 0
        jumps += bool(buttons.get("jump",0))
    return blocked+(consecutive if consecutive>=5 else 0),jumps


def compare_fixture(actual, expected):
    for key in ("terrain","walls","candidate_positions","return_pose","teacher_targets","respawn_point"):
        if json.loads(json.dumps(actual[key]))!=expected[key]:
            raise RuntimeError(f"Terrain fixture mismatch in {key}")


def episode(args, row, expected, controller, emit):
    from t1_phase3e_confirmation_gpu import capture_outbound, drive_script
    from t1_phase3e_eval import movement_summary
    from t1_trained_eval import ControlTrace, rollout

    seed,world,layer = (row[name] for name in ("seed","world_seed","terrain"))
    arena = TerrainArena(world,layer,effects=True)
    tag = f"d30-seed{seed}"
    try:
        config = arena.setup(seed,30,row["goal_slot"])
        if json.loads(json.dumps(config["terrain"]))!=row["layout"]:
            raise ValueError(f"Unregistered terrain geometry for {seed}")
        if expected:
            compare_fixture(config,expected)
        outbound = capture_outbound(arena,config,args.output/f"{tag}-outbound.csv.gz")
        if args.arm=="script":
            arena.landmark,arena.distractor=config["landmark"],config["distractor"]
            checked = return_by_pose(arena,config,config["teacher_targets"],StepTrace(args.output/f"{tag}-teacher.csv.gz"),
                                     terminal_tolerance=SUCCESS_RADIUS)
            config.update(teacher_success=checked[0],teacher_steps=checked[1],teacher_end=checked[-1])
            if checked[0]:
                config["return_limit"] = 2*checked[1]+200
        else:
            config["return_limit"] = expected["return_limit"]
        record_config(args.output,tag,config)
        arena.landmark,arena.distractor=config["landmark"],config["distractor"]
        oracle = TerrainWaypoints(config)
        trace = ControlTrace(args.output/f"{tag}-return.csv.gz",args.output/f"{tag}-actions.jsonl")
        limit = config["return_limit"]
        trial = rollout(arena,controller,config,outbound[-controller.policy.history:],oracle,limit,trace,
                        stabilize_turns=WaypointTurnStabilizer(),heading_correction=oracle.corrective_yaw)
        if args.arm=="script":
            outcome = drive_script(trial,arena,trace)
        else:
            outcome = yield from trial
        blocked,jumps = blocked_and_jumps(trace)
        overrides = Counter(step.get("control_override") for step in trace.controls)
        emit((30,seed,world,*outcome,limit,*movement_summary(trace),layer,args.arm,row["goal_slot"],blocked,jumps,
              sum(oracle.near)/max(1,len(oracle.near)),sum(oracle.deviations)/max(1,len(oracle.deviations)),
              max(oracle.deviations,default=0),
              overrides["route_heading_guard"],overrides["waypoint_turn_stabilizer"]))
    finally:
        arena.sim.close()


def run(args):
    from t1_dual_enclosure import configure_rendering
    from t1_phase3e_confirmation_gpu import ScriptController
    from t1_phase3e_eval import FIELDS
    from t1_trained_eval import Controller, drive_rollouts

    plan = json.loads(args.plan.read_text())
    cases = [row for row in plan["cases"] if row["cohort"]==args.cohort]
    if args.seeds is not None:
        wanted = set(args.seeds)
        selected = [row for row in cases if row["seed"] in wanted]
        if len(selected)!=len(wanted):
            raise ValueError("Request only registered terrain scenarios")
        cases = selected
    cases = cases[args.worker::args.workers]
    if args.previous:
        completed = {int(row["seed"]) for path in args.previous.glob("worker-*/episodes.csv")
                     for row in read_csv(path)}
        cases = [row for row in cases if row["seed"] not in completed]
    if args.arm=="7b":
        fixtures = json.loads(args.fixtures.read_text())["fixtures"]
        controller = Controller(args.checkpoint,args.training_run)
    else:
        fixtures = {}
        controller = ScriptController()
    configure_rendering(args.output)
    with (args.output/"episodes.csv").open("x",newline="") as stream:
        scores = csv.writer(stream)
        scores.writerow((*FIELDS,*EXTRA))

        def emit(row):
            scores.writerow(row)
            stream.flush()

        for index in range(0,len(cases),args.batch):
            batch = cases[index:index+args.batch]
            drive_rollouts([episode(args,row,fixtures.get(str(row["seed"])),copy(controller),emit)
                            for row in batch],lambda *_:None)
            print(f"done={min(index+args.batch,len(cases))}/{len(cases)}",flush=True)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def prepare_fixtures(plan_path, cohort, attempts, output):
    plan = json.loads(plan_path.read_text())
    expected = {str(row["seed"]):row for row in plan["cases"] if row["cohort"]==cohort}
    fixtures, scores = {}, []
    for attempt in attempts:
        for path in sorted(attempt.glob("worker-*/episodes.csv")):
            for reading in read_csv(path):
                seed = reading["seed"]
                item = expected[seed]
                if seed in fixtures or int(reading["world_seed"])!=item["world_seed"]:
                    raise ValueError(f"Unexpected terrain replay identity {seed}")
                fixture = json.loads((path.parent/f"d30-seed{seed}.json").read_text())
                fixtures[seed] = fixture
                scores.append(reading)
    missing = sorted(set(expected)-fixtures.keys())
    failed = sorted(seed for seed,scene in fixtures.items() if not scene["teacher_success"])
    save(output,dict(cohort=cohort,fixtures=fixtures,missing=missing,teacher_failed=failed,
                     registered=len(expected),passed=not missing and not failed))
    with output.with_name(f"{cohort}-script.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(scores[0]) if scores else ["seed"])
        writer.writeheader()
        writer.writerows(scores)
    print(f"{cohort} complete={len(fixtures)}/{len(expected)} teacher_failures={failed} missing={missing}",flush=True)
    return not missing and not failed


def summarize(terrain, script, gpu, output):
    summaries = {}
    for layer in terrain:
        group = {}
        for arm,path in (("script",script),("7b",gpu)):
            rows = [r for r in read_csv(path) if r["terrain"]==layer]
            group[arm] = rows
        a,b = group["script"],group["7b"]
        if len(a)!=30 or len(b)!=30 or len({r["seed"] for r in a})!=30 or len({r["seed"] for r in b})!=30:
            raise ValueError(f"Incomplete terrain {layer}")
        if {(r["seed"],r["world_seed"],r["return_limit"]) for r in a} != {
                (r["seed"],r["world_seed"],r["return_limit"]) for r in b}:
            raise ValueError(f"Unmatched seed or budget in {layer}")
        def score(rows):
            wins = sum(r["success"]=="True" for r in rows)
            return dict(successes=wins,n=len(rows),wilson95=wilson(wins,len(rows)),
                termination=dict(Counter(r["end_reason"] for r in rows)),
                blocked_steps=sum(int(r["blocked_steps"]) for r in rows),
                jump_commands=sum(int(r["jump_commands"]) for r in rows),
                mean_route_deviation=sum(float(r["mean_route_deviation"]) for r in rows)/len(rows),
                max_route_deviation=max(float(r["max_route_deviation"]) for r in rows),
                mean_waypoint_distance=sum(float(r["mean_waypoint_distance"]) for r in rows)/len(rows))
        script_score,vla_score = score(a),score(b)
        script_wins,vla_wins = script_score["successes"],vla_score["successes"]
        if script_wins<=20 and vla_wins>=25:
            branch = "compare-learned-target"
        elif min(script_wins,vla_wins)>=25:
            branch = "combine-terrain"
        elif max(script_wins,vla_wins)<=20:
            branch = "collect-teacher-and-finetune"
        else:
            branch = "inconclusive"
        summaries[layer] = dict(script=script_score,vla=vla_score,decision=branch)
    save(output,summaries)


def cli(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    preregister = commands.add_parser("plan")
    preregister.add_argument("checkout",type=Path)
    preregister.add_argument("output",type=Path)
    play = commands.add_parser("run")
    for name in ("output","checkpoint","training-run","fixtures","plan","previous"):
        play.add_argument(f"--{name}",type=Path,required=name in ("output","plan"))
    play.add_argument("--arm",choices=("script","7b"),required=True)
    play.add_argument("--cohort",choices=("pilot","evaluation"),required=True)
    play.add_argument("--worker",type=int,default=0)
    play.add_argument("--workers",type=int,default=1)
    play.add_argument("--batch",type=int,default=1)
    play.add_argument("--seeds",type=int,nargs="+")
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--plan",type=Path,required=True)
    freeze.add_argument("--cohort",choices=("pilot","evaluation"),required=True)
    freeze.add_argument("--attempts",type=Path,nargs="+",required=True)
    freeze.add_argument("--output",type=Path,required=True)
    summarize_parser = commands.add_parser("summarize")
    for name in ("script","gpu","output"):
        summarize_parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args(arguments)
    if args.command=="plan":
        plan(args.checkout,args.output)
    elif args.command=="run":
        run(args)
    elif args.command=="freeze":
        raise SystemExit(0 if prepare_fixtures(args.plan,args.cohort,args.attempts,args.output) else 1)
    else:
        summarize(LAYERS,args.script,args.gpu,args.output)


if __name__=="__main__":
    cli()

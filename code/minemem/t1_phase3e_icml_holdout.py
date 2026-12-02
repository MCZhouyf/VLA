"""Register sixty new paired junction scenarios before model evaluation."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from t1_phase3e import frozen_gold_slots


def inventory(value, scenes, worlds):
    if isinstance(value, list):
        for item in value:
            inventory(item,scenes,worlds)
    elif isinstance(value, dict):
        for key in ("scene_seed","scenario_seed","seed"):
            if isinstance(value.get(key),int):
                scenes.add(value[key])
        for key in ("world_seed","world"):
            if isinstance(value.get(key),int):
                worlds.add(value[key])
        for item in value.values():
            if isinstance(item,(dict,list)):
                inventory(item,scenes,worlds)


def register(args):
    scenes,worlds = set(),set()
    inputs = {}
    for path in args.excluded:
        raw = path.read_bytes()
        items = [json.loads(line) for line in raw.splitlines() if line] if path.suffix==".jsonl" else json.loads(raw)
        inventory(items,scenes,worlds)
        inputs[path.name+":"+hashlib.sha256(raw).hexdigest()[:12]] = hashlib.sha256(raw).hexdigest()
    rng = random.Random(args.rng_seed)
    available = [seed for seed in range(args.scenario_base,args.scenario_base+100000) if seed not in scenes]
    tiles = [world for world in range(args.world_base,args.world_base+200) if world not in worlds][:60]
    if len(tiles)!=60:
        raise ValueError("Sixty unused world seeds are required")
    for _ in range(100):
        seeds = rng.sample(available,60)
        try:
            gold = frozen_gold_slots(seeds)
        except ValueError:
            continue
        break
    else:
        raise ValueError("Could not balance the fresh frozen scenarios")
    cases = [dict(seed=seed,world=world,distance=30,gold=slot,split="test",ordinal=i,junction_dense=True)
             for i,(seed,world,slot) in enumerate(zip(seeds,tiles,gold,strict=True))]
    plan = dict(design="icml-junction-twins-v2",rng_seed=args.rng_seed,excluded_worlds=len(worlds),
                excluded_scenes=len(scenes),excluded_inventories=inputs,cases=cases)
    args.output.write_text(json.dumps(plan,indent=2)+"\n")
    print(f"Registered {len(cases)} fresh twins. Gold assignments {gold.count(0)}/{gold.count(1)}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--excluded",type=Path,nargs="+",required=True)
    parser.add_argument("--rng-seed",type=int,default=2026120101)
    parser.add_argument("--scenario-base",type=int,default=2138800000)
    parser.add_argument("--world-base",type=int,default=21490000)
    register(parser.parse_args())

"""Build the frozen-feature shared-corridor and occluded-junction action benchmark."""

import argparse
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

import torch

from t1_dual_enclosure import ray_intersects
from t1_phase3e_grid_plan import CommittedGridRoute, cell
from t1_phase3e_no_anchor import metadata
from t1_phase3e_pair_probe import RoomReadout, TAIL, load_cache
from t1_waypoint import relative_waypoint


ACTION_NAMES = ("forward", "left", "right")
HEIGHT = 1.62


def angular_action(angle):
    return 0 if abs(angle) <= 8 else 1 if angle < 0 else 2


def turn_action(pose, target):
    return angular_action(relative_waypoint(pose,target)[0])


def branch_targets(scene):
    return [route[1] for route in scene["candidate_routes"]]


def is_hidden(pose, y, scene):
    eye = (pose[0], y+HEIGHT, pose[1])
    for x,z in scene["candidate_positions"]:
        targets = product((math.floor(x)+.05, x, math.floor(x)+.95),
                          (y+.05, y+1.5, y+2.95),
                          (math.floor(z)+.05, z, math.floor(z)+.95))
        if not all(any(ray_intersects(eye, target, wall) for wall in scene["occlusion_boxes"])
                   for target in targets):
            return False
    return True


def junctions(indices, poses, cue_end, scene):
    y = scene["arena_origin"][1]
    corridor = scene["corridor"]
    left, right = branch_targets(scene)
    return [i for i in range(2, len(indices))
            if indices[i-2]>cue_end and math.dist(poses[i][:2],corridor)<=1.
            and turn_action(poses[i],left)!=turn_action(poses[i],right)
            and all(is_hidden(p,y,scene) for p in poses[i-2:i+1])]


def prior_actions(poses):
    votes = []
    for a,b in zip(poses,poses[1:]):
        angle = (b[2]-a[2]+180)%360-180
        if math.dist(a[:2],b[:2]) > .04:
            votes.append(0)
        else:
            votes.append(1 if angle < -.5 else 2 if angle > .5 else 3)
    return votes


def visited_memory(poses, appearance):
    groups = {}
    for index,pose in enumerate(poses):
        groups.setdefault(cell(pose),[]).append(index)
    representative = []
    vectors = []
    for (x,z),indices in groups.items():
        representative.append(poses[min(indices,key=lambda i: math.dist(poses[i][:2],(x+.5,z+.5)))])
        views = appearance[indices]
        vectors.append(torch.cat((views.mean(0),views.amax(0))))
    return representative,torch.stack(vectors)


@lru_cache(maxsize=32)
def relative_features(current, positions, path):
    waypoints = [CommittedGridRoute(path,goal=point).target(current) for point in positions]
    return torch.tensor([relative_waypoint(current,point) for point in waypoints],dtype=torch.float32)


def make_case(meta, visual, history_pose, window, window_pose, room, scene, *, dependent, index, visited_path):
    current = window_pose[-1]
    positions,visual = visited_memory(history_pose,visual)
    reference = torch.as_tensor(history_pose, dtype=torch.float32)
    visits = torch.as_tensor(positions,dtype=torch.float32)
    state = torch.as_tensor(current, dtype=torch.float32)
    axis = reference[-1,:2]-reference[0,:2]
    axis = axis / axis.norm().clamp_min(.01)
    right = torch.stack((axis[1],-axis[0]))
    rotation = torch.stack((right,axis),dim=-1)
    delta = (visits[:,:2]-state[:2])@rotation / 32
    yaw = torch.deg2rad(visits[:,2])
    heading = torch.stack((-yaw.sin(),yaw.cos()),dim=-1)@rotation
    geometry = torch.cat((delta,heading,torch.linspace(0,1,len(visits))[:,None]),dim=-1)
    front = torch.deg2rad(state[2])
    current_heading = torch.stack((-front.sin(),front.cos()))@rotation
    current_position = (state[:2]-reference[0,:2])@rotation / 32
    target = branch_targets(scene)[room] if dependent else scene["corridor"]
    destination = scene["candidate_positions"][room]
    direction, _ = relative_waypoint(current,destination)
    oracle_cell = min(range(len(positions)),key=lambda i:math.dist(positions[i][:2],destination))
    relative = relative_features(tuple(current),tuple(tuple(p[:2]) for p in positions),
                                 tuple(tuple(p[:2]) for p in visited_path))
    return dict(**meta, room=room, dependent=dependent, state_index=int(index), memory=visual,
                geometry=geometry, relative_cells=relative, goal_cell=oracle_cell,
                cell_slot=torch.tensor([min(range(2),key=lambda slot:math.dist(p[:2],scene["candidate_positions"][slot]))
                                        for p in positions]),
                current=torch.cat((window.flatten(),current_heading,current_position)),
                prior=torch.nn.functional.one_hot(torch.tensor(prior_actions(window_pose)),4).flatten().float(),
                target_direction=round(direction/45)%8, action=turn_action(current,target))


def train_cases(row, record, opening, encoder):
    meta = record["meta"]
    scene = meta["scene"]
    start = meta["outbound_frames"]
    indices = record["history"]
    pose = [meta["pose"][i] for i in indices]
    frame_ids = {frame:i for i,frame in enumerate(record["frame_indices"])}
    features = encoder.embed(record["grid"]).cpu()
    history = features[[frame_ids[i] for i in indices]]
    common = dict(split="train",seed=row["scene_seed"],world=row["world_seed"],distance=row["group"],role=row["role"])
    room = scene["goal_slot"]
    for j in junctions(indices,pose,max(scene["room_frame_indices"]),scene):
        yield make_case(common,history[:j-2],pose[:j-2],history[j-2:j+1],pose[j-2:j+1],room,scene,
                        dependent=True,index=indices[j],visited_path=meta["pose"][:indices[j]+1])
    if opening["poses"] != meta["pose"][start:start+4]:
        raise ValueError(f"Opening poses differ between frozen caches for {row['scene_seed']}")
    opening_views = encoder.embed(opening["shared"]).cpu()
    for i in range(4):
        tail = TAIL+i
        yield make_case(common,history,pose,opening_views[tail-2:tail+1],
                        meta["pose"][start+i-2:start+i+1],room,scene,dependent=False,index=start+i,
                        visited_path=meta["pose"][:start])


def evaluation_junctions(meta, dense):
    layout = meta["layout"]
    frames = meta["history_indices"]
    positions = list(range(len(frames))) if dense else [i for i,frame in enumerate(frames) if frame%8==0]
    indices = [frames[i] for i in positions]
    poses = [[p[0],p[2],p[3]] for p in meta["camera_poses"]]
    outbound = [[p[0],p[2],p[3]] for p in meta["canonical_outbound_pose"]]
    history_pose = [poses[i] for i in positions]
    cue = max(frames[i] for i in meta["near_indices"])
    junction = junctions(indices,history_pose,cue,layout)
    if not junction:
        raise ValueError(f"No occluded junction in held-out scenario {meta['row']['seed']}")
    closest = min(junction,key=lambda i: math.dist(history_pose[i][:2],layout["corridor"]))
    states = [closest]
    if dense:
        before = [i for i in junction if indices[i]<=indices[closest]-2]
        after = [i for i in junction if indices[i]>=indices[closest]+2]
        if not before or not after:
            raise ValueError(f"Junction has no distinct approach and departure for {meta['row']['seed']}")
        states = [max(before),closest,min(after)]
    return states,indices,positions,poses,outbound,history_pose


def evaluation_cases(row, record, encoder):
    meta = metadata(row["path"])
    layout = meta["layout"]
    states,indices,positions,poses,outbound,history_pose = evaluation_junctions(meta,row.get("junction_dense",False))
    shared_slot = str(meta["shared_window_slot"])
    shared_all = encoder.embed(record["arms"][shared_slot]["history"][positions]).cpu()
    shared_prefix = encoder.embed(record["shared"]).cpu()
    shared_poses = poses[-len(shared_prefix):]
    uniform = [i for i,frame in enumerate(indices) if frame%8==0]
    sample = {key:row[key] for key in ("split","seed","world","distance")}
    sample["role"] = row["split"]
    for slot, data in record["arms"].items():
        h = encoder.embed(data["history"][positions]).cpu()
        for j in states:
            prefix = [i for i in uniform if i<j-2]
            yield make_case(sample,h[prefix],[history_pose[i] for i in prefix],shared_all[j-2:j+1],history_pose[j-2:j+1],
                            int(slot),layout,dependent=True,index=indices[j],visited_path=outbound[:indices[j]+1])
        for i in range(4):
            tail = TAIL+i
            yield make_case(sample,h[uniform],[history_pose[j] for j in uniform],shared_prefix[tail-2:tail+1],shared_poses[tail-2:tail+1],
                            int(slot),layout,dependent=False,index=i,visited_path=outbound)


def audit_cases(cases):
    for key in ("seed", "world"):
        splits = [{r[key] for r in cases if r["split"]==name} for name in ("train","validation","test")]
        if any(left & right for i,left in enumerate(splits) for right in splits[i+1:]):
            raise ValueError(f"Overlapping {key} across data splits")
    pairs = {}
    for r in cases:
        if r["split"]=="test":
            key = (r["seed"],r["dependent"],r["state_index"])
            entry = pairs.setdefault(key,{})
            if r["room"] in entry:
                raise ValueError(f"Repeated twin arm for {key}")
            entry[r["room"]] = r
    for items in pairs.values():
        if set(items)!={0,1}:
            raise ValueError("Every test state needs both material assignments")
        a,b = items[0],items[1]
        if not torch.equal(a["current"],b["current"]) or not torch.equal(a["prior"],b["prior"]):
            raise ValueError("Material exchange changed the current input to the policy")
        if (a["action"]!=b["action"])!=a["dependent"]:
            raise ValueError("Counterfactual action differs at the wrong state")
        if not torch.equal(a["relative_cells"],b["relative_cells"]):
            raise ValueError("Material exchange changed memory locations")
    return Counter(f"{r['split']}/{r['role']}/{r['distance']}/{'junction' if r['dependent'] else 'corridor'}"
                   for r in cases)


@torch.inference_mode()
def prepare(args):
    weights = torch.load(args.room_weights, map_location="cpu", weights_only=True)
    encoder = RoomReadout(weights["specification"])
    encoder.load_state_dict(weights["room_state"])
    encoder.eval()
    digests = {key:hashlib.sha256(path.read_bytes()).hexdigest()
               for key in ("train_plan","holdout","room_weights","fresh_holdout") if (path := getattr(args,key))}
    if args.base_examples:
        metadata_path = args.base_examples.parent/"data-audit.json"
        existing = json.loads(metadata_path.read_text())
        if any(existing["sha256"][key]!=digests[key] for key in ("train_plan","holdout","room_weights")):
            raise ValueError("The base examples were built from different frozen inputs")
        cases = [item for item in torch.load(args.base_examples,weights_only=True,map_location="cpu")
                 if item["split"]!="test"]
    else:
        plan = json.loads(args.train_plan.read_text())
        cases = []
        for row in plan["episodes"]:
            if row["role"] in ("train","dart") and row["group"] in (30,60,100):
                record = load_cache(args.train_cache,row["scene_seed"])
                if record["row"]!=row:
                    raise ValueError(f"Training cache identity differs for {row['scene_seed']}")
                opening = load_cache(args.holdout_cache,row["scene_seed"])
                if (opening["world"],opening["split"],opening["seed"]) != (row["world_seed"],"train",row["scene_seed"]):
                    raise ValueError(f"Opening cache identity differs for {row['scene_seed']}")
                cases.extend(train_cases(row,record,opening,encoder))
    heldout = json.loads(args.holdout.read_text())["archives"]
    if args.augment_development:
        diagnostic = [r for r in heldout if r["split"]=="test" and r["distance"]==30]
        reserved = {r["world"] for r in diagnostic if r["ordinal"]%3==0}
        heldout = [r for r in heldout if r["split"]=="test" and
                   (r["distance"]==30 or (r["distance"] in (60,100) and r["world"] not in reserved))]
    if args.fresh_holdout:
        fresh = json.loads(args.fresh_holdout.read_text())["archives"]
        if len(fresh)<60 or any(row["split"]!="test" or not row["paired"] for row in fresh):
            raise ValueError("Supply at least sixty new paired test scenes")
        excluded_seeds = {r["seed"] for r in heldout}
        excluded_worlds = {r["world"] for r in heldout}
        if any(r["seed"] in excluded_seeds or r["world"] in excluded_worlds for r in fresh):
            raise ValueError("New test scenes overlap the development holdouts")
        heldout = fresh if args.base_examples else [r for r in heldout if r["split"]!="test"]+fresh
    for row in heldout:
        if row["distance"]!=30 and not args.augment_development:
            continue
        cache = args.fresh_cache if row.get("junction_dense") else args.holdout_cache
        record = load_cache(cache,row["seed"])
        if any(record[key]!=row[key] for key in ("split","seed","world","distance")):
            raise ValueError(f"Holdout cache identity differs for {row['seed']}")
        examples = list(evaluation_cases(row,record,encoder))
        if args.augment_development and row["world"] not in reserved:
            for item in examples:
                item.update(split="train",role="train")
        cases.extend(examples)
    counts = audit_cases(cases)
    if args.fresh_holdout:
        coverage = Counter(row["seed"] for row in cases if row["split"]=="test" and row["dependent"])
        if set(coverage)!={row["seed"] for row in fresh} or any(count!=6 for count in coverage.values()):
            raise ValueError("Every fresh scene needs two arms at all three occluded junction states")
    oracle_geometry = {}
    for split in ("train","validation","test"):
        branch = [r for r in cases if r["split"]==split and r["dependent"]]
        oracle_geometry[split] = dict(n=len(branch),matches=sum(angular_action(float(r["relative_cells"][r["goal_cell"],0]))
                                                              ==r["action"] for r in branch))
    args.output.mkdir()
    checkpoint = args.output/"examples.pt"
    torch.save(cases,checkpoint)
    (args.output/"data-audit.json").write_text(json.dumps(dict(counts=counts,sha256=digests,
        action_classes=ACTION_NAMES,junction_radius=1.,dependent_state="outbound revisit at hidden junction",
        goal_geometry="relative_direction_and_distance_to_committed_graph_lookahead",oracle_geometry=oracle_geometry,
        fresh_test=bool(args.fresh_holdout),development_pair_augmentation=bool(args.augment_development or
                   (args.base_examples and existing.get("development_pair_augmentation"))),
        test_scene_pairs=len({r["seed"] for r in cases if r["split"]=="test"}),
        identical_current_features_for_twins=True),indent=2)+"\n")
    print(dict(counts),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train-plan","train-cache","holdout","holdout-cache","room-weights","output"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    parser.add_argument("--fresh-holdout",type=Path)
    parser.add_argument("--fresh-cache",type=Path)
    parser.add_argument("--base-examples",type=Path)
    parser.add_argument("--augment-development",action="store_true")
    parser.add_argument("--threads",type=int,default=4)
    args = parser.parse_args()
    if bool(args.fresh_holdout)!=bool(args.fresh_cache):
        parser.error("Supply both the new held-out index and its frozen-feature cache")
    if args.augment_development and (not args.base_examples or args.fresh_holdout):
        parser.error("Development augmentation requires base examples and excludes the new test set")
    if args.base_examples and not (args.fresh_holdout or args.augment_development):
        parser.error("Base examples require a new test set or development augmentation")
    torch.set_num_threads(args.threads)
    prepare(args)

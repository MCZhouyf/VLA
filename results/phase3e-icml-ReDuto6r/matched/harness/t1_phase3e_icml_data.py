"""Build the frozen-feature shared-corridor and occluded-junction action benchmark."""

import argparse
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

import torch

from t1_dual_enclosure import ray_intersects
from t1_phase3e_no_anchor import metadata
from t1_phase3e_pair_probe import RoomReadout, TAIL, load_cache
from t1_waypoint import relative_waypoint


ACTION_NAMES = ("forward", "left", "right")
HEIGHT = 1.62


def turn_action(pose, target):
    angle, _ = relative_waypoint(pose, target)
    return 0 if abs(angle) <= 8 else 1 if angle < 0 else 2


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


def make_case(meta, visual, history_pose, window, window_pose, room, scene, *, dependent, index):
    current = window_pose[-1]
    reference = torch.as_tensor(history_pose, dtype=torch.float32)
    state = torch.as_tensor(current, dtype=torch.float32)
    axis = reference[-1,:2]-reference[0,:2]
    axis = axis / axis.norm().clamp_min(.01)
    right = torch.stack((axis[1],-axis[0]))
    rotation = torch.stack((right,axis),dim=-1)
    delta = (reference[:,:2]-state[:2])@rotation / 32
    yaw = torch.deg2rad(reference[:,2])
    heading = torch.stack((-yaw.sin(),yaw.cos()),dim=-1)@rotation
    geometry = torch.cat((delta,heading,torch.linspace(0,1,len(reference))[:,None]),dim=-1)
    front = torch.deg2rad(state[2])
    current_heading = torch.stack((-front.sin(),front.cos()))@rotation
    current_position = (state[:2]-reference[0,:2])@rotation / 32
    target = branch_targets(scene)[room] if dependent else scene["corridor"]
    direction, _ = relative_waypoint(current, scene["candidate_positions"][room])
    return dict(**meta, room=room, dependent=dependent, state_index=int(index), memory=visual,
                geometry=geometry, current=torch.cat((window.flatten(),current_heading,current_position)),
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
                        dependent=True,index=indices[j])
    if opening["poses"] != meta["pose"][start:start+4]:
        raise ValueError(f"Opening poses differ between frozen caches for {row['scene_seed']}")
    opening_views = encoder.embed(opening["shared"]).cpu()
    for i in range(4):
        tail = TAIL+i
        yield make_case(common,history,pose,opening_views[tail-2:tail+1],
                        meta["pose"][start+i-2:start+i+1],room,scene,dependent=False,index=start+i)


def evaluation_cases(row, record, encoder):
    meta = metadata(row["path"])
    layout = meta["layout"]
    frames = meta["history_indices"]
    positions = [i for i,frame in enumerate(frames) if frame%8==0]
    indices = [frames[i] for i in positions]
    poses = [[p[0],p[2],p[3]] for p in meta["camera_poses"]]
    history_pose = [poses[i] for i in positions]
    cue = max(frames[i] for i in meta["near_indices"])
    junction = junctions(indices,history_pose,cue,layout)
    if not junction:
        raise ValueError(f"No occluded junction in held-out scenario {row['seed']}")
    j = min(junction,key=lambda i: math.dist(history_pose[i][:2],layout["corridor"]))
    shared_slot = str(meta["shared_window_slot"])
    shared_branch = encoder.embed(record["arms"][shared_slot]["history"][positions[j-2:j+1]]).cpu()
    shared_prefix = encoder.embed(record["shared"]).cpu()
    shared_poses = poses[-len(shared_prefix):]
    sample = {key:row[key] for key in ("split","seed","world","distance")}
    sample["role"] = row["split"]
    for slot, data in record["arms"].items():
        h = encoder.embed(data["history"][positions]).cpu()
        yield make_case(sample,h[:j-2],history_pose[:j-2],shared_branch,history_pose[j-2:j+1],int(slot),layout,
                        dependent=True,index=indices[j])
        for i in range(4):
            tail = TAIL+i
            yield make_case(sample,h,history_pose,shared_prefix[tail-2:tail+1],shared_poses[tail-2:tail+1],
                            int(slot),layout,dependent=False,index=i)


def audit_cases(cases):
    for key in ("seed", "world"):
        splits = [{r[key] for r in cases if r["split"]==name} for name in ("train","validation","test")]
        if any(left & right for i,left in enumerate(splits) for right in splits[i+1:]):
            raise ValueError(f"Overlapping {key} across data splits")
    pairs = {}
    for r in cases:
        if r["split"]=="test":
            pairs.setdefault((r["seed"],r["dependent"],r["state_index"]),{})[r["room"]]=r
    for items in pairs.values():
        a,b = items[0],items[1]
        if not torch.equal(a["current"],b["current"]) or not torch.equal(a["prior"],b["prior"]):
            raise ValueError("Material exchange changed the current input to the policy")
        if (a["action"]!=b["action"])!=a["dependent"]:
            raise ValueError("Counterfactual action differs at the wrong state")
    return Counter(f"{r['split']}/{r['role']}/{r['distance']}/{'junction' if r['dependent'] else 'corridor'}"
                   for r in cases)


@torch.inference_mode()
def prepare(args):
    weights = torch.load(args.room_weights, map_location="cpu", weights_only=True)
    encoder = RoomReadout(weights["specification"])
    encoder.load_state_dict(weights["room_state"])
    encoder.eval()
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
    for row in json.loads(args.holdout.read_text())["archives"]:
        if row["distance"]!=30:
            continue
        record = load_cache(args.holdout_cache,row["seed"])
        if any(record[key]!=row[key] for key in ("split","seed","world","distance")):
            raise ValueError(f"Holdout cache identity differs for {row['seed']}")
        cases.extend(evaluation_cases(row,record,encoder))
    counts = audit_cases(cases)
    args.output.mkdir()
    checkpoint = args.output/"examples.pt"
    torch.save(cases,checkpoint)
    digests = {key:hashlib.sha256(getattr(args,key).read_bytes()).hexdigest()
               for key in ("train_plan","holdout","room_weights")}
    (args.output/"data-audit.json").write_text(json.dumps(dict(counts=counts,sha256=digests,
        action_classes=ACTION_NAMES,junction_radius=1.,dependent_state="outbound revisit at hidden junction",
        identical_current_features_for_twins=True),indent=2)+"\n")
    print(dict(counts),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train-plan","train-cache","holdout","holdout-cache","room-weights","output"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    prepare(args)

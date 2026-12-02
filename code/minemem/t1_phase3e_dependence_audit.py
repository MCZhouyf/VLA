"""Count paired teacher action disagreements on the original T1 v3 return states."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from t1_phase3e_icml_data import angular_action, is_hidden
from t1_waypoint import relative_waypoint


TOKEN = re.compile(r"<\|reserved_special_token_(\d+)\|>")
RADII = (1.0,2.0,3.0)


def recorded_action(value):
    tokens = list(map(int,TOKEN.findall(value)))
    if len(tokens)<4 or tokens[0]!=178 or tokens[-1]!=179 or not 230<=tokens[-2]<=250:
        raise ValueError("Expected the archived 21-bin JARVIS action format")
    if 191 in tokens[1:-3]:
        return 0
    if tokens[-2]==240:
        return 3
    return 1 if tokens[-2]<240 else 2


class TeacherRoute:
    def __init__(self, points):
        self.points = points
        self.index = 0

    def action(self, pose):
        while self.index < len(self.points):
            target = self.points[self.index]
            angle,distance = relative_waypoint(pose,target)
            final = self.index == len(self.points)-1
            if distance > (3 if final else .4):
                return angular_action(angle),angle
            self.index += 1
        return 3,0.0


def episode(row):
    with ZipFile(row["path"]) as archive:
        meta = json.loads(archive.read("episode.json"))
    scene = meta["scene"]
    if (scene["scenario_seed"],scene["world_seed"],meta["group"])!=(row["scene_seed"],row["world_seed"],row["group"]):
        raise ValueError(f"Mismatched training archive for {row['scene_seed']}")
    start = meta["outbound_frames"]
    stop = start+row["selected_labels"]
    poses = meta["pose"][start:stop]
    labels = [recorded_action(action) for action in meta["action"][start:stop]]
    if len(poses)!=len(labels) or len(poses)!=row["selected_labels"]:
        raise ValueError(f"Missing selected return labels for {row['scene_seed']}")
    counts = Counter(return_states=len(poses))
    if row["group"]=="visible":
        return dict(role=row["role"],distance=row["group"],seed=row["scene_seed"],**counts)
    gold = scene["goal_slot"]
    routes = [TeacherRoute([*route,scene["candidate_positions"][slot]])
              for slot,route in enumerate(scene["candidate_routes"])]
    for pose,actual in zip(poses,labels,strict=True):
        pair = [route.action(pose)[0] for route in routes]
        counts["teacher_replay_matches"] += int(pair[gold]==actual)
        if pair[0]==pair[1]:
            continue
        counts["all_pose_action_changes"] += 1
        if pair[gold]!=actual or any(value==3 for value in pair):
            continue
        if math.dist(pose[:2],scene["corridor"])>RADII[-1] or routes[0].index!=1 or routes[1].index!=1:
            continue
        if is_hidden(pose,scene["arena_origin"][1],scene):
            for radius in RADII:
                if math.dist(pose[:2],scene["corridor"])<=radius:
                    counts[f"hidden_junction_{radius:g}m"] += 1
    return dict(role=row["role"],distance=row["group"],seed=row["scene_seed"],**counts)


def audit(index, output):
    contents = index.read_bytes()
    rows = [json.loads(line) for line in contents.splitlines() if line]
    training = [row for row in rows if row["role"] in ("train","dart")]
    with ThreadPoolExecutor(max_workers=12) as pool:
        observed = list(pool.map(episode,training))
    fields = ("role","distance","seed","return_states","teacher_replay_matches","all_pose_action_changes",
              *(f"hidden_junction_{radius:g}m" for radius in RADII))
    summaries = []
    for role in ("train","dart"):
        for group in (10,30,60,100,"t1_only","visible","training_mixture"):
            subset = [r for r in observed if r["role"]==role and
                      (r["distance"]==group or group=="t1_only" and r["distance"]!="visible" or group=="training_mixture")]
            counts = {key:sum(row.get(key,0) for row in subset) for key in fields[3:]}
            summaries.append(dict(role=role,group=group,episodes=len(subset),**counts))
    output.mkdir(exist_ok=True)
    with (output/"return-dependence-episodes.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,restval=0,lineterminator="\n")
        writer.writeheader()
        writer.writerows(observed)
    payload = dict(index_sha256=hashlib.sha256(contents).hexdigest(),
                   action_categories=["forward","left","right","stopped"],
                   primary_radius_blocks=1,includes_visible_only_in_training_mixture=True,
                   summaries=summaries)
    (output/"return-dependence.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    audit(args.index,args.output)

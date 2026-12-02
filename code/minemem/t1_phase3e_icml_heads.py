"""Train controlled action/goal supervision heads and test memory interventions."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from phase1_metrics import wilson


GROUPS = ("E1", "E2", "E3", "E4")
PROBES = ("shuffle_visual", "zero_visual", "rotate_pose_90", "remove_memory")


class Head(nn.Module):
    def __init__(self, visual_size, current_size, prior_size):
        super().__init__()
        self.cell = nn.Sequential(nn.Linear(visual_size+5,64),nn.LayerNorm(64),nn.GELU())
        self.attention = nn.Linear(64,2)
        self.room = nn.Linear(64,1)
        self.goal = nn.Linear(64,1)
        self.direction = nn.Sequential(nn.Linear(128+4,64),nn.GELU(),nn.Linear(64,8))
        self.action = nn.Sequential(nn.Linear(128+current_size+prior_size,96),nn.LayerNorm(96),
                                    nn.GELU(),nn.Linear(96,3))
        self.follower = nn.Sequential(nn.Linear(3,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,3))

    def follow(self, angle_distance):
        angle,distance = angle_distance.unbind(dim=-1)
        features = torch.stack((angle/180,torch.deg2rad(angle).sin(),distance.log1p()/4),dim=-1)
        return self.follower(features)

    def action_logits(self,current,prior,memory,room):
        return self.action(torch.cat((current,prior,memory),dim=-1))

    def forward(self, batch, group, probe=None):
        grid,geom,mask = (batch[key] for key in ("memory","geometry","mask"))
        if probe=="shuffle_visual":
            grid = grid.gather(1,batch["permutation"][...,None].expand_as(grid))
        if probe=="zero_visual":
            grid = torch.zeros_like(grid)
        if probe=="rotate_pose_90":
            dx,dz,hx,hz,time = geom.unbind(dim=-1)
            geom = torch.stack((-dz,dx,-hz,hx,time),dim=-1)
        values = self.cell(torch.cat((grid,geom),dim=-1))
        lateral = geom[...,0] * 16
        side_bias = F.logsigmoid(torch.stack((-lateral,lateral),dim=-1))
        keys = (self.attention(values)+side_bias).masked_fill(~mask[...,None],-torch.inf)
        side_memory = keys.softmax(dim=1).transpose(1,2)@values
        if probe=="remove_memory":
            side_memory = torch.zeros_like(side_memory)
        memory = side_memory.flatten(1)
        current, prior = batch["current"],batch["prior"]
        room = self.room(side_memory).squeeze(-1)
        direction = self.direction(torch.cat((memory,current[:,-4:]),dim=-1))
        if group!="E4":
            action = self.action_logits(current,prior,memory,room)
            return dict(action=action,room=room,target_direction=direction)

        goal_logits = self.goal(values).squeeze(-1).masked_fill(~mask,-torch.inf)
        if probe=="remove_memory":
            goal_logits = torch.zeros_like(goal_logits).masked_fill(~mask,-torch.inf)
        index = torch.arange(len(goal_logits))
        predicted = goal_logits.argmax(dim=-1)
        oracle = batch["goal_cell"]
        relative = batch["relative_cells"][index,oracle if self.training else predicted]
        if probe=="rotate_pose_90":
            angle,distance = relative.unbind(dim=-1)
            relative = torch.stack(((angle+270).remainder(360)-180,distance),dim=-1)
        if probe=="remove_memory":
            relative = torch.zeros_like(relative)
        return dict(action=self.follow(relative),room=room,target_direction=direction,goal=goal_logits,
                    predicted_slot=batch["cell_slot"][index,predicted],
                    predicted_angle=relative[:,0],
                    oracle_action=self.follow(batch["relative_cells"][index,oracle]))


def collate(rows):
    batch = {key:torch.stack([r[key] for r in rows]) for key in ("current","prior")}
    for key in ("action","room","target_direction","goal_cell"):
        batch[key] = torch.as_tensor([r[key] for r in rows],dtype=torch.long)
    for key in ("memory","geometry","relative_cells","cell_slot"):
        batch[key] = pad_sequence([r[key] for r in rows],batch_first=True)
    lengths = [len(r["memory"]) for r in rows]
    width = max(lengths)
    batch["mask"] = torch.arange(width)[None,:] < torch.tensor(lengths)[:,None]
    batch["permutation"] = torch.stack([
        torch.cat((torch.randperm(length,generator=torch.Generator().manual_seed(row["seed"])),
                   torch.arange(length,width))) for row,length in zip(rows,lengths,strict=True)])
    return batch


def examples_for(rows, group, ratio, count, seed):
    rng = random.Random(seed)
    subsets = defaultdict(list)
    for row in rows:
        subsets[row["dependent"],row["role"]].append(row)
    dependent_count = round(ratio*count)
    selected = []
    for dependent,n in ((True,dependent_count),(False,count-dependent_count)):
        n_dart = n//2 if group=="E3" else 0
        for role,k in (("dart",n_dart),("train",n-n_dart)):
            if k:
                if not subsets[dependent,role]:
                    raise ValueError(f"No examples for dependency={dependent}, role={role}")
                selected.extend(rng.choices(subsets[dependent,role],k=k))
    rng.shuffle(selected)
    return selected


def interval(numerator,denominator):
    return dict(count=numerator,n=denominator,
                rate=numerator/denominator if denominator else None,
                wilson95=wilson(numerator,denominator) if denominator else None)


@torch.inference_mode()
def evaluate(model, rows, group, split, *, probes=True):
    model.eval()
    predictions = []
    for start in range(0,len(rows),32):
        examples = rows[start:start+32]
        batch = collate(examples)
        standard = model(batch,group)
        original = standard["action"].softmax(dim=-1)
        counterfactual = {}
        for probe in PROBES if probes else ():
            distribution = model(batch,group,probe)["action"].softmax(dim=-1)
            counterfactual[probe] = (distribution.argmax(dim=-1),.5*(distribution-original).abs().sum(dim=-1))
        for i,r in enumerate(examples):
            row = {key:r[key] for key in ("seed","world","room","dependent","state_index","action","target_direction")}
            row.update(split=split,predicted_action=int(standard["action"][i].argmax()))
            if group=="E4":
                row.update(oracle_action=int(standard["oracle_action"][i].argmax()),
                           oracle_angle_deg=float(batch["relative_cells"][i,batch["goal_cell"][i],0]),
                           predicted_cell=int(standard["goal"][i].argmax()),goal_cell=r["goal_cell"],
                           predicted_room=int(standard["predicted_slot"][i]),
                           predicted_direction=round(float(standard["predicted_angle"][i])/45)%8)
            else:
                row.update(predicted_room=int(standard["room"][i].argmax()),
                           predicted_direction=int(standard["target_direction"][i].argmax()))
            row["probes"] = {probe:dict(action=int(labels[i]),total_variation=float(tv[i]))
                             for probe,(labels,tv) in counterfactual.items()}
            predictions.append(row)
    metrics = {}
    for key,kind in (("junction",True),("corridor",False)):
        part = [r for r in predictions if r["dependent"]==kind]
        same_state = defaultdict(dict)
        for r in part:
            same_state[r["seed"],r["state_index"]][r["room"]] = r
        pairs = [(pair[0],pair[1]) for pair in same_state.values() if len(pair)==2]
        count = len(part)
        metrics[key] = dict(
            action_accuracy=interval(sum(r["predicted_action"]==r["action"] for r in part),count),
            candidate_accuracy=interval(sum(r["predicted_room"]==r["room"] for r in part),count),
            direction_accuracy=interval(sum(r["predicted_direction"]==r["target_direction"] for r in part),count),
            action_twin_flip=interval(sum(a["predicted_action"]!=b["predicted_action"] for a,b in pairs),len(pairs)),
            both_twin_actions_correct=interval(sum(a["predicted_action"]==a["action"] and b["predicted_action"]==b["action"]
                                                   for a,b in pairs),len(pairs)),
            goal_twin_flip=interval(sum(a["predicted_room"]!=b["predicted_room"] for a,b in pairs),len(pairs)),
            probes={probe:dict(argmax_changed=interval(sum(r["probes"][probe]["action"]!=r["predicted_action"] for r in part),count),
                              mean_total_variation=sum(r["probes"][probe]["total_variation"] for r in part)/max(1,count))
                    for probe in PROBES if probes})
        if group=="E4":
            wins = sum(r["oracle_action"]==r["action"] for r in part)
            metrics[key].update(oracle_action_accuracy=interval(wins,count),
                                oracle_both_correct=interval(sum(a["oracle_action"]==a["action"] and
                                                                 b["oracle_action"]==b["action"] for a,b in pairs),len(pairs)),
                                oracle_twin_flip=interval(sum(a["oracle_action"]!=b["oracle_action"] for a,b in pairs),len(pairs)))
        per_scene = defaultdict(list)
        for a,b in pairs:
            per_scene[a["seed"]].append((a,b))
        consistent = sum(all(a["predicted_action"]==a["action"] and b["predicted_action"]==b["action"] for a,b in items)
                         for items in per_scene.values())
        metrics[key]["scenes_both_actions_correct_at_all_states"] = interval(consistent,len(per_scene))
    return metrics,predictions


def fit(args):
    rows = torch.load(args.data,map_location="cpu",weights_only=True)
    train = [r for r in rows if r["split"]=="train"]
    dev = {mode:[r for r in rows if r["split"]==mode] for mode in ("validation","test")}
    if not train or any(not part for part in dev.values()):
        raise ValueError("Expected independent training, validation and twin test data")
    first = train[0]
    args.output.mkdir()
    results = {}
    with (args.output/"predictions.jsonl").open("x") as predictions:
        for seed in args.seeds:
            for ratio in args.ratios:
                for group in args.groups:
                    torch.manual_seed(seed)
                    model = Head(first["memory"].shape[1],len(first["current"]),len(first["prior"]))
                    sample = examples_for(train,group,ratio,args.updates*args.batch,seed)
                    filename = f"{seed}-{ratio:g}-{group}.pt"
                    if args.checkpoints:
                        checkpoint = torch.load(args.checkpoints/filename,map_location="cpu",weights_only=True)
                        model.load_state_dict(checkpoint)
                    else:
                        optim = torch.optim.AdamW(model.parameters(),lr=.001)
                        for start in range(0,len(sample),args.batch):
                            batch = collate(sample[start:start+args.batch])
                            if group=="E3":
                                batch["prior"] *= (torch.rand(len(batch["prior"]),1)>=.5)
                            output = model(batch,group)
                            loss = F.cross_entropy(output["action"],batch["action"])
                            if group=="E4":
                                loss = loss+F.cross_entropy(output["goal"],batch["goal_cell"])
                            elif group!="E1":
                                loss = loss+F.cross_entropy(output["room"],batch["room"])+F.cross_entropy(
                                    output["target_direction"],batch["target_direction"])
                            optim.zero_grad(set_to_none=True)
                            loss.backward()
                            optim.step()
                    label = f"{seed}/{ratio:g}/{group}"
                    results[label] = dict(samples=Counter(f"{r['role']}/{'junction' if r['dependent'] else 'corridor'}"
                                                           for r in sample),metrics={})
                    seen = {(r["seed"],r["state_index"],r["room"]):r for r in sample if r["dependent"]}
                    train_metrics,_ = evaluate(model,list(seen.values()),group,"train",probes=False)
                    results[label]["metrics"]["train"] = train_metrics
                    for split,part in dev.items():
                        metrics,items = evaluate(model,part,group,split)
                        results[label]["metrics"][split] = metrics
                        predictions.writelines(json.dumps(dict(condition=label,**row))+"\n" for row in items)
                    if not args.checkpoints:
                        torch.save(model.state_dict(),args.output/filename)
                    (args.output/"metrics.json").write_text(json.dumps(results,indent=2)+"\n")
                    j = results[label]["metrics"]["test"]["junction"]
                    print(label,j["action_accuracy"],j["action_twin_flip"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--ratios",type=float,nargs="+",default=(.05,))
    parser.add_argument("--seeds",type=int,nargs="+",default=(20261201,))
    parser.add_argument("--groups",choices=GROUPS,nargs="+",default=GROUPS)
    parser.add_argument("--checkpoints",type=Path)
    parser.add_argument("--updates",type=int,default=400)
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--threads",type=int,default=4)
    args = parser.parse_args()
    if args.updates<1 or args.batch<1 or any(not 0<ratio<=1 for ratio in args.ratios):
        parser.error("Supply a positive training size and ratios in (0, 1]")
    torch.set_num_threads(args.threads)
    fit(args)

"""Calibrate one E4 waypoint follower on development data and reuse it across ratios."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from t1_phase3e_icml_heads import GROUPS, Head
from t1_phase3e_icml_once import RATIOS, SEEDS


def action(angles):
    return torch.where(angles.abs()<=8,0,torch.where(angles<0,1,2))


def examples(rows):
    points = torch.stack([row["relative_cells"][row["goal_cell"]] for row in rows])
    labels = torch.tensor([row["action"] for row in rows])
    return points,labels


@torch.inference_mode()
def score(model, inputs, labels):
    correct = int((model.follow(inputs).argmax(-1)==labels).sum())
    return dict(correct=correct,n=len(labels),rate=correct/len(labels))


def verify(model, validation):
    distances = torch.tensor([.45,1.35,2.65,4.25,6.05,6.35])
    grid = torch.cartesian_prod(torch.arange(-179.875,180,.25),distances)
    angles = grid[:,0].abs()
    moderate = grid[(15<=angles)&(angles<=25)]
    boundary = grid[(6<=angles)&(angles<=10)]
    return dict(old_validation=score(model,*validation),full_sweep=score(model,grid,action(grid[:,0])),
                turns_15_to_25=score(model,moderate,action(moderate[:,0])),
                near_8_degree_boundary=score(model,boundary,action(boundary[:,0])))


def calibrate(original, output):
    development = original/"development-augmented-data"
    audit = json.loads((development/"data-audit.json").read_text())
    if audit["fresh_test"] is not False or not audit["development_pair_augmentation"]:
        raise ValueError("Use the older paired development corpus only")
    subprocess.run(["sha256sum","--check","--quiet","prefit-checkpoints.sha256"],cwd=original,check=True)
    rows = torch.load(development/"examples.pt",map_location="cpu",weights_only=True)
    train = [row for row in rows if row["split"]=="train" and row["role"]=="train"]
    validation = examples([row for row in rows if row["split"]=="validation"])
    points,labels = examples(train)
    if not torch.equal(action(points[:,0]),labels):
        raise ValueError("Calibrating angles requires agreement with the established action labels")
    old_checkpoint = original/f"prefit-{SEEDS[0]}/{SEEDS[0]}-1-E4.pt"
    initial = torch.load(old_checkpoint,map_location="cpu",weights_only=True)
    first = train[0]
    model = Head(first["memory"].shape[1],len(first["current"]),len(first["prior"]))
    model.load_state_dict(initial)
    before = verify(model,validation)
    optimizer = torch.optim.AdamW(model.follower.parameters(),lr=.001)
    rng = torch.Generator().manual_seed(SEEDS[0])
    for _ in range(700):
        sampled = torch.randint(len(points),(128,),generator=rng)
        wide = torch.rand(64,generator=rng)*360-180
        moderate = torch.rand(96,generator=rng)*64-32
        boundary = (torch.rand(64,generator=rng)*8+4)*(1-2*torch.randint(0,2,(64,),generator=rng))
        angles = torch.cat((wide,moderate,boundary))
        distances = torch.rand(len(angles),generator=rng)*6.5+.2
        inputs = torch.cat((points[sampled],torch.stack((angles,distances),dim=1)))
        target = torch.cat((labels[sampled],action(angles)))
        optimizer.zero_grad(set_to_none=True)
        cross_entropy(model.follow(inputs),target).backward()
        optimizer.step()
    after = verify(model,validation)
    if any(result["rate"]<.98 for result in after.values()):
        raise ValueError(f"Shared follower failed the development gate: {after}")
    final = model.state_dict()
    follower = {key:value for key,value in final.items() if key.startswith("follower.")}
    if any(not torch.equal(initial[key],value) for key,value in final.items() if key not in follower):
        raise RuntimeError("Calibration changed weights outside the follower")
    torch.save(follower,output/"common-follower.pt")
    for seed in SEEDS:
        directory = output/f"prefit-{seed}"
        directory.mkdir()
        for ratio in RATIOS:
            for group in GROUPS:
                filename = f"{seed}-{ratio:g}-{group}.pt"
                source = original/directory.name/filename
                target = directory/filename
                if group=="E4":
                    checkpoint = torch.load(source,map_location="cpu",weights_only=True)
                    torch.save(dict(checkpoint,**follower),target)
                else:
                    shutil.copy2(source,target)
    result = dict(before=before,after=after,training_examples=len(train),calibration_seed=SEEDS[0],
                  shared_e4_checkpoints=15,unchanged_e1_e2_e3_checkpoints=45,formal_holdout_used=False,
                  follower_sha256=hashlib.sha256((output/"common-follower.pt").read_bytes()).hexdigest(),
                  original_follower_checkpoint_sha256=hashlib.sha256(old_checkpoint.read_bytes()).hexdigest())
    with (output/"common-follower-audit.json").open("x") as handle:
        json.dump(result,handle,indent=2)
        handle.write("\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    calibrate(args.original,args.output)

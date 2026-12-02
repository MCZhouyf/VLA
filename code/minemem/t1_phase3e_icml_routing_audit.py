"""Compare explicit target routing and matched follower supervision on development data."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from t1_phase3e_icml_heads import Head, collate, evaluate, examples_for


class RoutingHead(Head):
    def __init__(self,width,current,prior,*,routed,remove_bypass=False):
        super().__init__(width,current,prior)
        self.routed = routed
        self.remove_bypass = remove_bypass
        old = self.action[0]
        expanded = nn.Linear(old.in_features+2,old.out_features)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:,:old.in_features].copy_(old.weight)
            expanded.bias.copy_(old.bias)
        self.action[0] = expanded

    def action_logits(self,current,prior,memory,room):
        posterior = room.detach().softmax(dim=-1)
        if not self.routed:
            posterior = torch.zeros_like(posterior)
        if self.remove_bypass:
            memory = torch.zeros_like(memory)
        return self.action(torch.cat((current,prior,memory,posterior),dim=-1))


def train_e2(model,sample,batch_size):
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    for start in range(0,len(sample),batch_size):
        batch = collate(sample[start:start+batch_size])
        outputs = model(batch,"E2")
        loss = sum(F.cross_entropy(outputs[key],batch[label]) for key,label in
                   (("action","action"),("room","room"),("target_direction","target_direction")))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def run(args):
    audit = json.loads((args.data.parent/"data-audit.json").read_text())
    if audit["fresh_test"] is not False or not audit["development_pair_augmentation"]:
        raise ValueError("The routing audit requires the earlier development corpus")
    rows = torch.load(args.data,map_location="cpu",weights_only=True)
    training = [r for r in rows if r["split"]=="train"]
    development = {name:[r for r in rows if r["split"]==split]
                   for name,split in (("validation","validation"),("development_twins","test"))}
    first = training[0]
    dims = (first["memory"].shape[1],len(first["current"]),len(first["prior"]))
    if any(not rows for rows in development.values()):
        raise ValueError("The audit needs older validation scenes and older paired scenes")
    old_metrics = json.loads((args.original/f"prefit-{args.seed}/metrics.json").read_text())
    args.output.mkdir()
    findings = {}
    variants = ("E2-routed-bottleneck",) if args.bottleneck_only else ("E2-control","E2-routed","E4-matched")
    with (args.output/"predictions.jsonl").open("x") as log:
        for ratio in args.ratios:
            sample = examples_for(training,"E2",ratio,12800,args.seed)
            counts = Counter(f"{r['role']}/{'junction' if r['dependent'] else 'corridor'}" for r in sample)
            if dict(counts)!=old_metrics[f"{args.seed}/{ratio:g}/E4"]["samples"]:
                raise ValueError("Original E4 and E2-routed must receive matched action samples")
            seen = list({(r["seed"],r["state_index"],r["room"]):r for r in sample if r["dependent"]}.values())
            for variant in variants:
                torch.manual_seed(args.seed)
                if variant=="E4-matched":
                    model = Head(*dims)
                    checkpoint = args.original/f"prefit-{args.seed}/{args.seed}-{ratio:g}-E4.pt"
                    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
                    group = "E4"
                else:
                    model = RoutingHead(*dims,routed=variant!="E2-control",remove_bypass=variant=="E2-routed-bottleneck")
                    train_e2(model,sample,32)
                    group = "E2"
                label = f"{args.seed}/{ratio:g}/{variant}"
                observed,_ = evaluate(model,seen,group,"train",probes=False)
                metrics = {"train":observed}
                for split,part in development.items():
                    metrics[split],predictions = evaluate(model,part,group,split)
                    log.writelines(json.dumps(dict(condition=label,**r))+"\n" for r in predictions)
                findings[label] = dict(samples=dict(counts),metrics=metrics,
                                       original_real_action_checkpoint=variant=="E4-matched")
                (args.output/"metrics.json").write_text(json.dumps(findings,indent=2)+"\n")
                j = metrics["development_twins"]["junction"]
                print(label, j["action_accuracy"]["count"],j["action_twin_flip"]["count"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","original","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--seed",type=int,choices=(20261201,20261202,20261203),required=True)
    parser.add_argument("--ratios",type=float,nargs="+",default=(.01,.05,.20,.50,1.))
    parser.add_argument("--bottleneck-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args)

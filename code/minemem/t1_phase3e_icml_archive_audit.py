"""Recompute action-error and sample-count diagnostics from archived predictions."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


RATIOS = (.01,.05,.20,.50,1.)
GROUPS = ("E1","E2","E3","E4")
SEEDS = (20261201,20261202,20261203)
ACTION = ("forward","left","right")


def table(path,rows):
    with path.open("w",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(archive,output):
    frozen = {row["seed"]:row for row in json.loads((archive/"holdout-index.json").read_text())["archives"]}
    states = {row["seed"]:{frame:rank for rank,frame in enumerate(sorted(row["states"]),1)}
              for row in json.loads((archive/"junction-state-audit.json").read_text())}
    assert set(frozen)==set(states) and len(frozen)==60
    metrics = json.loads((archive/"ratio-metrics.json").read_text())
    assert set(metrics)=={f"{seed}/{ratio:g}/{group}" for seed in SEEDS for ratio in RATIOS for group in GROUPS}
    counts = defaultdict(Counter)
    angles = defaultdict(list)
    e4_rows = defaultdict(list)
    for seed in SEEDS:
        observed = set()
        with (archive/f"ratio-{seed}/predictions.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["split"]!="test" or not row["dependent"]:
                    continue
                condition,scene,frame,slot= (row[key] for key in ("condition","seed","state_index","room"))
                label = (condition,scene,frame,slot)
                assert label not in observed and scene in frozen
                observed.add(label)
                arm = "original" if slot==frozen[scene]["gold"] else "swapped"
                state = states[scene][frame]
                gold,pred = row["action"],row["predicted_action"]
                counts[condition,state,arm][gold,pred] += 1
                if condition.endswith("/E4"):
                    e4_rows[condition].append({key:value for key,value in row.items() if key!="condition"})
                if condition==f"{SEEDS[0]}/1/E4":
                    angles[state,arm,gold].append(float(row["oracle_angle_deg"]))
        assert len(observed)==20*360
    accuracy,confusions = [],[]
    for (condition,state,arm),matrix in sorted(counts.items()):
        seed,ratio,group = condition.split("/")
        score = dict(seed=int(seed),ratio=float(ratio),group=group,state=state,arm=arm)
        n = sum(matrix.values())
        assert n==60
        accuracy.append(dict(**score,n=n,correct=sum(v for (gold,pred),v in matrix.items() if gold==pred)))
        confusions.extend(dict(**score,label=ACTION[gold],prediction=ACTION[pred],n=count)
                          for (gold,pred),count in sorted(matrix.items()))
    geometry = [dict(state=state,arm=arm,label=ACTION[label],n=len(values),min_deg=min(values),
                     median_deg=statistics.median(values),max_deg=max(values),
                     one_degree_bins=json.dumps(dict(sorted(Counter(round(a) for a in values).items()))))
                for (state,arm,label),values in sorted(angles.items())]
    exposure = []
    for key,val in sorted(metrics.items()):
        seed,ratio,group = key.split("/")
        draws = val["samples"]
        learned = val["metrics"]["train"]["junction"]["action_accuracy"]
        test = val["metrics"]["test"]["junction"]
        exposure.append(dict(seed=int(seed),ratio=float(ratio),group=group,
                             junction_draws=sum(n for k,n in draws.items() if k.endswith("/junction")),
                             correction_draws=draws.get("dart/junction",0),all_draws=sum(draws.values()),
                             unique_junctions=learned["n"],train_correct=learned["count"],
                             target_decoded=test["candidate_accuracy"]["rate"] if group!="E1" else "",
                             action_accuracy=test["action_accuracy"]["rate"],flip=test["action_twin_flip"]["rate"],
                             both_correct=test["both_twin_actions_correct"]["rate"],
                             all_states_correct=test["scenes_both_actions_correct_at_all_states"]["rate"]))
    e4 = [v["metrics"]["test"] for key,v in metrics.items() if key.endswith("/E4")]
    invariance = {region:{key:len({json.dumps(row[region][key],sort_keys=True) for row in e4})
                          for key in e4[0][region]} for region in ("junction","corridor")}
    invariance["junction_probe_tv"] = {
        key:sorted({row["junction"]["probes"][key]["mean_total_variation"] for row in e4})
        for key in e4[0]["junction"]["probes"]}
    invariance["junction_prediction_sha256"] = {
        key:hashlib.sha256(json.dumps(sorted(items,key=lambda row:(row["seed"],row["state_index"],row["room"])),
                                      sort_keys=True).encode()).hexdigest() for key,items in e4_rows.items()}
    output.mkdir(exist_ok=True)
    table(output/"frozen-state-by-arm.csv",accuracy)
    table(output/"frozen-confusions.csv",confusions)
    table(output/"frozen-label-angles.csv",geometry)
    table(output/"supervision-exposure.csv",exposure)
    (output/"e4-output-invariance.json").write_text(json.dumps(invariance,indent=2)+"\n")
    return exposure


def figure(rows,output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(1,2,figsize=(9.5,4.05),layout="constrained",sharey=True)
    counts = [next(r["junction_draws"] for r in rows if r["ratio"]==p) for p in RATIOS]
    colors = ("#596273","#137D77","#A35822","#7F56A0")
    for panel,metric,title in zip(axes,("flip","both_correct"),
                                 ("Decoded target and twin action flip", "Both twin actions correct"),strict=True):
        for group,color in zip(GROUPS,colors,strict=True):
            strata = [[r[metric] for r in rows if r["ratio"]==p and r["group"]==group] for p in RATIOS]
            panel.plot(counts,[statistics.mean(s) for s in strata],label=f"{group} action" if metric=="flip" else group,
                       marker="o",color=color,linewidth=1.6,zorder=2)
            panel.fill_between(counts,[min(s) for s in strata],[max(s) for s in strata],color=color,alpha=.10,zorder=1)
        panel.set_title(title,fontsize=11)
        panel.set_xscale("log")
        panel.set_xticks(counts,[f"{n:,}" for n in counts])
        panel.set_xlabel("Memory-dependent training draws")
        panel.set_ylim(-.03,1.08)
        panel.grid(axis="y",alpha=.2)
        top = panel.secondary_xaxis("top")
        top.set_xticks(counts,[f"{p:.0%}" for p in RATIOS])
    color = "#222222"
    decoder = [[r["target_decoded"] for r in rows if r["ratio"]==p and r["group"] in ("E2","E3","E4")]
               for p in RATIOS]
    if any(len(set(stratum))>1 for stratum in decoder):
        for group,group_color in zip(GROUPS[1:],colors[1:],strict=True):
            rate = [statistics.mean(r["target_decoded"] for r in rows if r["ratio"]==p and r["group"]==group) for p in RATIOS]
            axes[0].plot(counts,rate,label=f"{group} decoded goal",linestyle="--",marker="x",color=group_color,zorder=3)
    else:
        axes[0].plot(counts,[part[0] for part in decoder],label="E2–E4 decoded goal",linestyle="--",marker="x",
                     color=color,zorder=3)
    axes[0].set_ylabel("Rate")
    axes[0].legend(loc="lower right",fontsize=8,frameon=False,ncol=2)
    axes[1].legend(loc="lower right",fontsize=8,frameon=False,ncol=2)
    fig.savefig(output/"decoded-target-and-action.pdf")
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    figure(summarize(args.archive,args.output),args.output)

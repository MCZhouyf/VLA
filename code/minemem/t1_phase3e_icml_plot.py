"""Plot the frozen-feature action and memory-dependence results."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


GROUPS = ("E1", "E2", "E3", "E4")
RATIOS = (.01,.05,.20,.50)


def plot(metrics, output):
    combined = defaultdict(list)
    for label, row in json.loads(metrics.read_text()).items():
        seed, ratio, group = label.split("/")
        j = row["metrics"]["test"]["junction"]
        combined[group,float(ratio)].append(dict(
            seed=int(seed),
            action_accuracy=j["action_accuracy"]["rate"],
            twin_flip=j["action_twin_flip"]["rate"],
            both_correct=j["both_twin_actions_correct"]["rate"],
            goal_accuracy=j["candidate_accuracy"]["rate"],
            **{probe+"_tv": value["mean_total_variation"] for probe,value in j["probes"].items()},
        ))
    summaries = []
    for group in GROUPS:
        for ratio in RATIOS:
            fits = combined[group,ratio]
            if len({row["seed"] for row in fits})<3 or len({row["seed"] for row in fits})!=len(fits):
                raise ValueError(f"Expected results from at least three independent fits for {group} at {ratio}")
            stats = dict(group=group, ratio=ratio, training_seeds=len(fits))
            for metric in fits[0].keys()-{"seed"}:
                series = [row[metric] for row in fits]
                stats.update({metric:statistics.mean(series), metric+"_min":min(series),metric+"_max":max(series)})
            summaries.append(stats)
    output.mkdir(parents=True,exist_ok=True)
    table = output/"memory-dependence-curve.csv"
    fields = ("group","ratio","training_seeds",*sorted(summaries[0].keys()-{"group","ratio","training_seeds"}))
    with table.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    fig,axes = plt.subplots(1,2,figsize=(8.5,3.5),layout="constrained")
    for ax,key,label in zip(axes,("shuffle_visual_tv","twin_flip"),
                           ("Action distribution change after shuffling","Twin action flip rate"),strict=True):
        for group,color in zip(GROUPS,("#596273","#137D77","#A35822","#7F56A0"),strict=True):
            rows = [row for row in summaries if row["group"]==group]
            x = [100*row["ratio"] for row in rows]
            ax.plot(x,[row[key] for row in rows],color=color,marker="o",label=group)
            ax.fill_between(x,[row[key+"_min"] for row in rows],[row[key+"_max"] for row in rows],
                            color=color,alpha=.12,linewidth=0)
        ax.set_xscale("log")
        ax.set_xticks([1,5,20,50],["1","5","20","50"])
        ax.set_xlabel("Memory-dependent training states (%)")
        ax.set_ylabel(label)
        ax.set_ylim(-.015,1.02)
        ax.grid(axis="y",alpha=.2)
    axes[-1].legend(loc="upper left",ncol=2,frameon=False)
    fig.savefig(output/"memory-dependence-curve.pdf")
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    plot(args.metrics,args.output)

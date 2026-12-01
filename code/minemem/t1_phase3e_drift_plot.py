"""Plot success against measured final translation and heading drift."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase1_metrics import wilson


def chart(results, output):
    groups = json.loads(results.read_text())
    distances = sorted({r["distance"] for r in groups})
    if not distances:
        raise ValueError("No completed drift groups to plot")
    figure,panels = plt.subplots(len(distances),2,sharey=True,squeeze=False,
                                figsize=(8.5,3.1*len(distances)+.4),layout="constrained")
    fields = ("median_endpoint_horizontal_error","median_endpoint_yaw_error")
    labels = ("Median endpoint translation error (blocks)","Median endpoint heading error (degrees)")
    metrics = (("room_correct","Correct enclosure","#147D75","s","--"),
               ("successes","Reached target","#A44B27","o","-"))
    for distance,axes in zip(distances,panels,strict=True):
        series = sorted((r for r in groups if r["distance"]==distance),key=lambda r:r["position_increment_sigma"])
        if len(series)!=4 or len({r["position_increment_sigma"] for r in series})!=4 or any(r["n"]!=30 for r in series):
            raise ValueError("Each plotted distance requires all four registered groups")
        for ax,field,label in zip(axes,fields,labels,strict=True):
            x = [r[field] for r in series]
            for key,name,color,marker,line in metrics:
                rate = [r[key]/r["n"] for r in series]
                bounds = [wilson(r[key],r["n"]) for r in series]
                span = [[value-low for value,(low,_) in zip(rate,bounds,strict=True)],
                        [high-value for value,(_,high) in zip(rate,bounds,strict=True)]]
                ax.errorbar(x,rate,yerr=span,color=color,marker=marker,linestyle=line,capsize=2,label=name)
            ax.set(xlabel=label,ylim=(0,1.06))
            ax.grid(alpha=.2)
        axes[0].set_ylabel(f"{distance} blocks\nFraction of trials")
    panels[0,1].legend(loc="lower left",frameon=False)
    figure.savefig(output)
    plt.close(figure)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    chart(args.results,args.output)

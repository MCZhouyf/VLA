"""Run the two GPU lanes for a qualified paired terrain cohort."""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from t1_phase3e_confirmation_run import run_job
from t1_phase3e_terrain import LAYERS
from t1_phase3e_terrain_eval import summarize


def launch(args):
    run = args.run
    cohort = args.cohort
    for manifest in ("harness.sha256","seed-plan.sha256"):
        subprocess.run(["sha256sum","--check","--quiet",manifest],cwd=run,check=True)
    subprocess.run(["sha256sum","--check","--quiet",str(run/"frozen-code.sha256")],
                   cwd=run/"frozen-source",check=True)
    fixtures = run/f"{cohort}-fixtures.json"
    admitted = json.loads(fixtures.read_text())
    if not admitted["passed"]:
        raise ValueError("The paired terrain cohort needs complete teacher qualification")
    seeds = [r["seed"] for r in json.loads((run/"seed-plan.json").read_text())["cases"] if r["cohort"]==cohort]
    if set(admitted["fixtures"])!={str(seed) for seed in seeds}:
        raise ValueError("Mismatch between qualified fixtures and the terrain registration")
    options = ["--training-run",str(args.controller),"--plan",str(run/"seed-plan.json"),
               "--fixtures",str(fixtures),"--cohort",cohort,"--batch","3"]
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(run_job,run,f"{cohort}/gpu-{gpu}",gpu,seeds[index::2],options,
                                  recovery_harness=run/"harness",harness_mode="terrain")
                   for index,gpu in enumerate((6,7))]
        outcomes = [row for future in futures for row in future.result()]
    with (run/f"{cohort}-7b.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(outcomes[0]))
        writer.writeheader()
        writer.writerows(outcomes)
    if cohort=="evaluation":
        summarize(LAYERS,run/"evaluation-script.csv",run/"evaluation-7b.csv",run/"terrain-results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--controller",type=Path,required=True)
    parser.add_argument("--cohort",choices=("pilot","evaluation"),required=True)
    launch(parser.parse_args())

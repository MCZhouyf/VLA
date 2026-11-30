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
    fixtures = args.fixtures or run/f"{cohort}-fixtures.json"
    admitted = json.loads(fixtures.read_text())
    if args.available_pilot and cohort!="pilot":
        raise ValueError("Partial qualification is only for the independent pilot")
    if not admitted["passed"] and not args.available_pilot:
        raise ValueError("The paired terrain cohort needs complete teacher qualification")
    cases = [r for r in json.loads((run/"seed-plan.json").read_text())["cases"] if r["cohort"]==cohort]
    qualified = {seed for seed,fixture in admitted["fixtures"].items() if fixture["teacher_success"]}
    if not args.available_pilot and qualified!={str(row["seed"]) for row in cases}:
        raise ValueError("Mismatch between qualified fixtures and the terrain registration")
    if args.available_pilot and {row["terrain"] for row in cases if str(row["seed"]) in qualified}!=set(LAYERS):
        raise ValueError("The independent pilot must exercise each terrain")
    options = ["--training-run",str(args.controller),"--plan",str(run/"seed-plan.json"),
               "--fixtures",str(fixtures),"--cohort",cohort,"--batch","3"]
    lanes = [[row["seed"] for row in cases[i::2] if str(row["seed"]) in qualified] for i in range(2)]
    group = "pilot-qualified" if args.available_pilot else cohort
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(run_job,run,f"{group}/gpu-{gpu}",gpu,lanes[index],options,
                                  recovery_harness=run/"harness",harness_mode="terrain")
                   for index,gpu in enumerate((6,7))]
        outcomes = [row for future in futures for row in future.result()]
    with (run/f"{group}-7b.csv").open("x",newline="") as stream:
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
    parser.add_argument("--available-pilot",action="store_true")
    parser.add_argument("--fixtures",type=Path)
    launch(parser.parse_args())

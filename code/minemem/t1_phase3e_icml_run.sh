#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
run="${1:?Supply the new junction run}"
stage="${2:?Supply the Stage B cache}"
swap="${3:?Supply the development twins}"
compass="${4:?Supply the active compass run}"
room="${5:?Supply the frozen visual projection}"
export WORK="$(dirname "$(dirname "$run")")" TZ=Asia/Shanghai
source "$project/env.sh"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$project/code/minemem:$WORK/code/JarvisVLA"
python="$WORK/envs/mcvla-phase3/bin/python"
code="$project/code/minemem"
trap 'rc=$?; printf "%s\n" "$rc" > "$run/study.status"' EXIT

wait_for_success() {
    local status_file="$1"
    while [[ ! -s $status_file ]]; do sleep 30; done
    if [[ $(cat "$status_file") != 0 ]]; then
        printf 'Review prerequisite %s before continuing\n' "$status_file" >&2
        return 1
    fi
}

printf 'waiting-for-collection-and-development-gates\n' > "$run/study.progress"
wait_for_success "$run/development-augmented.status"
"$python" -B - "$run" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
metrics = json.loads((run/'development-augmented-gates/metrics.json').read_text())
oracle = [item['metrics']['validation']['junction']['oracle_action_accuracy']['rate']
          for name,item in metrics.items() if name.endswith('/E4')]
action = [item['metrics']['train']['junction']['action_accuracy']['rate']
          for name,item in metrics.items() if name.endswith('/E1')]
assert len(oracle)==len(action)==3 and min(oracle)>=.98 and min(action)>=.85, (oracle,action)
PY

printf 'fitting-memory-dependence-on-cpu\n' > "$run/study.progress"
if [[ ! -s $run/prefit-checkpoints.sha256 ]]; then
    fits=()
    for seed in 20261201 20261202 20261203; do
        "$python" -B -u "$code/t1_phase3e_icml_heads.py" --data "$run/development-augmented-data/examples.pt" \
            --output "$run/prefit-$seed" --ratios 1 .01 .05 .20 .50 --seeds "$seed" \
            > "$run/prefit-$seed.log" 2>&1 & fits+=("$!")
    done
    status=0
    for pid in "${fits[@]}"; do wait "$pid" || status=1; done
    [[ $status == 0 ]]
    ( cd "$run" && sha256sum prefit-*/*.pt > prefit-checkpoints.sha256 )
fi
( cd "$run" && sha256sum --check --quiet prefit-checkpoints.sha256 )

printf 'waiting-for-frozen-collection\n' > "$run/study.progress"
wait_for_success "$run/collection.status"
"$python" -B - "$run" <<'PY'
import json
import sys
from pathlib import Path

from t1_phase3e_icml_data import evaluation_junctions
from t1_phase3e_no_anchor import metadata

run = Path(sys.argv[1])
records = []
for row in json.loads((run/'holdout-index.json').read_text())['archives']:
    states,frames,*_ = evaluation_junctions(metadata(row['path']),True)
    records.append(dict(seed=row['seed'],world=row['world'],states=[frames[i] for i in states]))
assert len(records)>=60 and all(len(set(row['states']))==3 for row in records)
(run/'junction-state-audit.json').write_text(json.dumps(records,indent=2)+'\n')
PY

printf 'waiting-for-compass-before-frozen-visual-encoding\n' > "$run/study.progress"
wait_for_success "$compass/gpu.status"
printf 'encoding-frozen-visual-features\n' > "$run/study.progress"
features() {
    local gpu="$1" shard="$2" status=75
    for _ in {1..10}; do
        status=0
        bash "$code/t1_exec.sh" waypoint-pair-features "$gpu" --holdout "$run/holdout-index.json" \
            --output "$run/test-features" --shard "$shard" || status=$?
        [[ $status == 75 ]] || return "$status"
        sleep 30
    done
    return "$status"
}
features 6 0 > "$run/feature-gpu6.log" 2>&1 & gpu6=$!
features 7 1 > "$run/feature-gpu7.log" 2>&1 & gpu7=$!
status=0
wait "$gpu6" || status=1
wait "$gpu7" || status=1
[[ $status == 0 ]]

printf 'building-frozen-test-cases\n' > "$run/study.progress"
"$python" -B -u "$code/t1_phase3e_icml_data.py" --train-plan "$stage/cache-plan.json" \
    --train-cache "$stage/cache" --holdout "$swap/holdout-index.json" --holdout-cache "$swap/features-2" \
    --room-weights "$room" --fresh-holdout "$run/holdout-index.json" --fresh-cache "$run/test-features" \
    --base-examples "$run/development-augmented-data/examples.pt" --output "$run/fresh-data" > "$run/fresh-build.log" 2>&1

printf 'scoring-frozen-checkpoints-on-cpu\n' > "$run/study.progress"
( cd "$run" && sha256sum --check --quiet prefit-checkpoints.sha256 )
fits=()
for seed in 20261201 20261202 20261203; do
    "$python" -B -u "$code/t1_phase3e_icml_heads.py" --data "$run/fresh-data/examples.pt" \
        --output "$run/ratio-$seed" --ratios 1 .01 .05 .20 .50 --seeds "$seed" --checkpoints "$run/prefit-$seed" \
        > "$run/ratio-$seed.log" 2>&1 & fits+=("$!")
done
status=0
for pid in "${fits[@]}"; do wait "$pid" || status=1; done
[[ $status == 0 ]]
"$python" -B - "$run" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
metrics = {}
for seed in (20261201,20261202,20261203):
    metrics.update(json.loads((run/f'ratio-{seed}/metrics.json').read_text()))
assert len(metrics)==60
(run/'ratio-metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
PY
printf 'ratio-study-complete\n' > "$run/study.progress"

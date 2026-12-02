#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
run="${1:?Supply the new frozen run}"
original="${2:?Supply the completed original formal run}"
shift 2
export WORK="$(dirname "$(dirname "$run")")" TZ=Asia/Shanghai
source "$project/env.sh"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$project/code/minemem:$WORK/code/JarvisVLA"
python="$WORK/envs/mcvla-phase3/bin/python"
code="$project/code/minemem"
trap 'rc=$?; printf "%s\n" "$rc" > "$run/calibration.status"' EXIT

printf 'calibrating-shared-follower-on-development-data\n' > "$run/study.progress"
ln -s "$original/development-augmented-data" "$run/development-augmented-data"
"$python" -B -u "$code/t1_phase3e_icml_calibrate.py" "$original" "$run" > "$run/calibration.log" 2>&1

printf 'verifying-calibrated-weights-on-development-data\n' > "$run/study.progress"
fits=()
for seed in 20261201 20261202 20261203; do
    "$python" -B -u "$code/t1_phase3e_icml_heads.py" --data "$run/development-augmented-data/examples.pt" \
        --output "$run/calibration-check-$seed" --ratios 1 .01 .05 .20 .50 --seeds "$seed" \
        --checkpoints "$run/prefit-$seed" --threads 2 > "$run/calibration-check-$seed.log" 2>&1 & fits+=("$!")
done
status=0
for pid in "${fits[@]}"; do wait "$pid" || status=1; done
[[ $status == 0 ]]

"$python" -B - "$run" <<'PY'
import json
from pathlib import Path
import shutil
import sys

run = Path(sys.argv[1])
upper = {}
for seed in (20261201,20261202,20261203):
    metrics = run/f'calibration-check-{seed}/metrics.json'
    values = json.loads(metrics.read_text())
    assert len(values)==20
    for ratio in ('1','0.01','0.05','0.2','0.5'):
        oracle = values[f'{seed}/{ratio}/E4']['metrics']['validation']['junction']['oracle_action_accuracy']
        assert oracle['rate']>=.98
    assert values[f'{seed}/1/E1']['samples']=={'train/junction':12800}
    for group in ('E1','E4'):
        key = f'{seed}/1/{group}'
        upper[key] = values[key]
    shutil.copy2(metrics,run/f'prefit-{seed}/metrics.json')
folder = run/'development-augmented-gates'
folder.mkdir()
(folder/'metrics.json').write_text(json.dumps(upper,indent=2)+'\n')
PY
( cd "$run" && sha256sum prefit-*/*.pt > prefit-checkpoints.sha256 )
printf '0\n' > "$run/development-augmented.status"
printf '0\n' > "$run/calibration.status"
trap - EXIT
exec bash "$code/t1_phase3e_icml_run.sh" "$run" "$@"

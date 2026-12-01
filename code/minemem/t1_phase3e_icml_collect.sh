#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
run="${1:?Supply the registered junction run}"
export WORK="$(dirname "$(dirname "$run")")" TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES=
source "$project/env.sh"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
export T1_LOCAL_DATABASE_ROOT="$(mktemp -d /dev/shm/minemem-t1-icml-XXXXXXXX)"
python="$WORK/envs/mcvla/bin/python"
trap 'rc=$?; printf "%s\n" "$rc" > "$run/collection.status"' EXIT
printf 'collecting-frozen-junction-twins\n' > "$run/progress"
attempts=()
repair=()
first=0
if [[ ${2:-} == --resume-ground ]]; then
    shopt -s nullglob
    for path in "$run"/holdouts-attempt-*; do
        [[ -d $path ]] || continue
        attempts+=("$path")
        idx=${path##*-}
        if ((idx>=first)); then first=$((idx+1)); fi
    done
    repair=(--ground-repair)
fi
workers=16
for (( attempt=first; attempt<first+3; attempt++ )); do
    needed="$("$python" -B - "$run/plan.json" "$workers" "${attempts[@]}" <<'PY'
import json
import sys
from pathlib import Path

plan, workers, *attempts = sys.argv[1:]
completed = {int(p.stem) for root in attempts for p in Path(root).glob('worker-*/*.zip')}
cases = json.loads(Path(plan).read_text())['cases']
print(*sorted({row['ordinal'] % int(workers) for row in cases if row['seed'] not in completed}))
PY
)"
    [[ -n $needed ]] || break
    output="$run/holdouts-attempt-$attempt"
    T1_CPU_SHARDS="$needed" T1_CPU_DISPLAY_BASE="$((8700+attempt*25))" T1_CPU_LAUNCH_INTERVAL=.8 \
        bash "$project/code/minemem/t1_cpu.sh" phase3e-pairs "$output" "$workers" \
        --plan "$run/plan.json" --distances 30 "${repair[@]}" --previous "${attempts[@]}" \
        > "$run/holdouts-attempt-$attempt.log" 2>&1 || true
    attempts+=("$output")
done
"$python" -B "$project/code/minemem/t1_phase3e_pairs.py" "$run/holdout-index.json" \
    --plan "$run/plan.json" --audit "${attempts[@]}"
printf 'junction-twins-verified\n' > "$run/progress"

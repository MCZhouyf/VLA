#!/usr/bin/env bash
set -euo pipefail
run="$1"
controller="$2"
cpu="$3"
source "$run/frozen-source/env.sh"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
export PYTHONPATH="$run/frozen-source/code/minemem:$WORK/code/JarvisVLA"
python="$WORK/envs/mcvla-phase3/bin/python"
entry="$run/harness/t1_phase3e_terrain_run.py"

printf 'terrain-gpu-pilot-and-cpu-evaluation\n' > "$run/progress"
T1_TERRAIN_WORKERS=1 bash "$run/harness/t1_phase3e_terrain_cpu.sh" "$run" pilot > "$run/cpu-pilot.log" 2>&1 &
pilot_cpu=$!
"$python" -B -u "$entry" --run "$run" --controller "$controller" --cohort pilot \
    --available-pilot --fixtures "$run/ground-recovery/qualified-pilot-fixtures.json" \
    > "$run/gpu-pilot.log" 2>&1
while kill -0 "$cpu" 2>/dev/null && ! test -s "$run/evaluation-fixtures.json"; do sleep 30; done
wait "$pilot_cpu" || printf 'The last independent pilot did not qualify\n'
test -s "$run/evaluation-fixtures.json"
printf 'terrain-gpu-evaluation\n' > "$run/progress"
"$python" -B -u "$entry" --run "$run" --controller "$controller" --cohort evaluation \
    > "$run/gpu-evaluation.log" 2>&1
printf 'complete\n' > "$run/progress"

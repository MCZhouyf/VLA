#!/usr/bin/env bash
set -euo pipefail
run="$1"
controller="$2"
source "$run/frozen-source/env.sh"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
export PYTHONPATH="$run/frozen-source/code/minemem:$WORK/code/JarvisVLA"
prefix="$WORK/envs/mcvla-phase3/bin/python"
printf 'terrain-cpu-pilot-and-cpu-evaluation\n' > "$run/progress"
T1_TERRAIN_WORKERS=16 bash "$run/harness/t1_phase3e_terrain_cpu.sh" "$run" evaluation >"$run/cpu-evaluation.log" 2>&1 &
cpu=$!
T1_TERRAIN_WORKERS=8 bash "$run/harness/t1_phase3e_terrain_cpu.sh" "$run" pilot >"$run/cpu-pilot.log" 2>&1
printf 'terrain-gpu-pilot-and-cpu-evaluation\n' > "$run/progress"
pilot=0
"$prefix" -B -u "$run/harness/t1_phase3e_terrain_run.py" --run "$run" --controller "$controller" --cohort pilot \
    >"$run/gpu-pilot.log" 2>&1 || pilot=$?
wait "$cpu"
test "$pilot" = 0
printf 'terrain-gpu-evaluation\n' > "$run/progress"
"$prefix" -B -u "$run/harness/t1_phase3e_terrain_run.py" --run "$run" --controller "$controller" --cohort evaluation \
    >"$run/gpu-evaluation.log" 2>&1
printf 'complete\n' > "$run/progress"

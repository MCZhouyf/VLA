#!/usr/bin/env bash
set -euo pipefail

mode="$1"
run="$2"
previous="$3"
shift 3
case "$mode" in
    drift) entry=t1_phase3e_drift_run.py ;;
    compass) entry=t1_phase3e_pose_sweep.py ;;
    *) printf 'Unknown position evaluation %s\n' "$mode" >&2; exit 2 ;;
esac
export WORK="$(cd "$run/../.." && pwd -P)"
source "$run/frozen-source/env.sh"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
export PYTHONPATH="$run/frozen-source/code/minemem:$WORK/code/JarvisVLA"
trap 'status=$?; printf "%s\n" "$status" > "$run/gpu.status.tmp"; mv "$run/gpu.status.tmp" "$run/gpu.status"' EXIT
if [[ $previous != - ]]; then
    printf 'waiting-for-reduced-drift\n' > "$run/progress"
    while [[ ! -s $previous/gpu.status ]]; do sleep 30; done
fi
printf '%s\n' "$mode" > "$run/progress"
"$WORK/envs/mcvla-phase3/bin/python" -B -u "$run/harness/$entry" --run "$run" "$@" > "$run/gpu.log" 2>&1
printf 'complete\n' > "$run/progress"

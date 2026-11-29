#!/usr/bin/env bash
set -euo pipefail
run="$1"
odom="$2"
shift 2
export WORK="$(realpath "$run/../..")" TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
export PYTHONPATH="$run/frozen-source/code/minemem:$WORK/code/JarvisVLA"
while ! test -s "$odom/gpu.status"; do sleep 30; done
(cd "$run" && sha256sum --check --quiet pointer-weights.sha256)
exec "$WORK/envs/mcvla-phase3/bin/python" -B -u "$run/eval-recovery/t1_phase3e_pointer_confirm.py" \
  --run "$run" --eval-harness "$run/eval-recovery" "$@"

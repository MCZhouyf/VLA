#!/usr/bin/env bash
set -euo pipefail

run="${1:?Supply the repair run directory}"
baseline="${2:?Supply the baseline run directory}"
initialization="${3:?Supply the Stage A controller directory}"
source "$run/frozen-source/env.sh"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
export PYTHONPATH="$run/frozen-source/code/minemem:$WORK/code/JarvisVLA"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
engine="$WORK/envs/mcvla-phase3/bin/python"
frozen="$run/frozen-source/code/minemem"
trap 'status=$?; printf "%s\n" "$status" > "$run/repair.status"' EXIT

printf 'waiting-for-obstacle-demonstrations\n' > "$run/repair.progress"
while [[ ! -s $run/capture.status ]]; do sleep 30; done
[[ $(cat "$run/capture.status") == 0 ]]
(cd "$run" && sha256sum --check --quiet harness.sha256 && sha256sum --check --quiet seed-plan.sha256)
cache="$(mktemp -d /tmp/minemem-terrain-repair-XXXXXXXX)"
"$engine" -B "$frozen/t1_stage_archives.py" --dataset "$run/index/dataset.jsonl" \
  --output "$cache" --manifest "$run/archive_sha256.jsonl" --workers 8 > "$run/archive-stage.log" 2>&1
validation_frames="$("$engine" -B - "$run/index/dataset.jsonl" <<'PY'
import json,sys
with open(sys.argv[1]) as stream:
    print(sum(row["selected_frames"] for row in map(json.loads,stream) if row["split"]=="validation"))
PY
)"

printf 'waiting-for-frozen-baseline\n' > "$run/repair.progress"
while [[ ! -s $baseline/gpu.status ]]; do sleep 30; done
[[ $(cat "$baseline/gpu.status") == 0 && -s $baseline/terrain-results.json ]]
printf 'training-gpu-6\n' > "$run/repair.progress"
(
    mkdir -p "$TMPDIR"
    exec 9>"$TMPDIR/phase1-vllm-gpu-6.lock"
    flock 9
    until "$WORK/envs/mcvla/bin/python" -B "$frozen/watch_phase0.py" --check-idle 6; do sleep 15; done
    CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)"
    [[ $CUDA_VISIBLE_DEVICES == GPU-* ]]
    export CUDA_VISIBLE_DEVICES
    bash "$frozen/t1_recover.sh" "$run/controller" "$engine" -B -u "$run/harness/t1_train.py" \
      --checkpoint "$WORK/models/JarvisVLA-Qwen2-VL-7B" --output "$run/controller" \
      --dataset "$run/index/dataset.jsonl" --archive-cache "$cache" --initialize-from "$initialization" \
      --variant no_memory --epochs 1 --accumulation 4 --train-microbatch-size 2 --validation-batch-size 4 \
      --learning-rate .00005 --cache-vision --history-dropout .5 --max-updates 1200 \
      --validate-every 250 --validation-frame-count "$validation_frames" --checkpoint-every 250
) > "$run/controller.log" 2>&1

printf 'evaluating-repaired-controller\n' > "$run/repair.progress"
"$engine" -B -u "$run/harness/t1_phase3e_terrain_repair.py" evaluate \
  --run "$run" --baseline "$baseline" --controller "$run/controller" --gpus 6 7 \
  > "$run/post-repair.log" 2>&1
printf 'complete\n' > "$run/repair.progress"

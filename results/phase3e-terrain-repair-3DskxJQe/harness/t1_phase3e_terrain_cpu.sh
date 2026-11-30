#!/usr/bin/env bash
set -euo pipefail

run="$1"
cohort="$2"
[[ $cohort == pilot || $cohort == evaluation || $cohort == repair ]]
source "$run/frozen-source/env.sh"
canonical="$MINESTUDIO_DIR"
prefix="$WORK/envs/mcvla"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
export JAVA_HOME="$prefix" PATH="$prefix/bin:$PATH"
export JAVA_TOOL_OPTIONS="-Duser.home='$WORK/runtime/java-home' -Djava.io.tmpdir='$TMPDIR' -XX:ActiveProcessorCount=2"
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$run/frozen-source/code/minemem:$WORK/code/JarvisVLA"
workers="${T1_TERRAIN_WORKERS:-16}"
[[ $workers =~ ^[1-9][0-9]?$ && $workers -le 24 ]]
mkdir -p "$TMPDIR" "$WORK/runtime/java-home"
(cd "$run" && sha256sum --check --quiet harness.sha256 && sha256sum --check --quiet seed-plan.sha256)
(cd "$run/frozen-source" && sha256sum --check --quiet "$run/frozen-code.sha256")

database_root="$(mktemp -d /dev/shm/minemem-t1-terrain-XXXXXXXX)"
engine="$WORK/envs/mcvla-phase3/bin/python"
entry="$run/harness/t1_phase3e_terrain_eval.py"
if [[ $cohort == repair ]]; then
    entry="$run/harness/t1_phase3e_terrain_repair.py"
fi
launch() {
    local attempt="$1"
    shift
    local rank worker database
    local children=() options=()
    if [[ $cohort == repair ]]; then
        options=(collect)
    else
        options=(run --arm script --cohort "$cohort")
    fi
    for ((rank=0; rank<workers; rank++)); do
        worker="$(printf '%s/worker-%03d' "$attempt" "$rank")"
        mkdir -p "$worker/minestudio"
        ln -s "$canonical/engine" "$worker/minestudio/engine"
        database="$(mktemp -d "$database_root/worker-XXXXXXXX")"
        ln -s "$database" "$worker/minestudio/$(hostname)_tmp"
        (
            export MINESTUDIO_DIR="$worker/minestudio" MESA_SHADER_CACHE_DIR="$worker"
            cd "$worker"
            exec xvfb-run -a -n "$((8600+rank))" -e "$worker/xvfb.log" "$engine" -B -u "$entry" "${options[@]}" \
                --output "$worker" --plan "$run/seed-plan.json" \
                --worker "$rank" --workers "$workers" "$@"
        ) >"$worker/worker.log" 2>&1 &
        children+=("$!")
        sleep .4
    done
    local failed=0
    for child in "${children[@]}"; do
        wait "$child" || failed=1
    done
    printf '%s\n' "$failed" > "$attempt/exit_status"
}

first="$run/$cohort-1"
if [[ ! -s "$first/exit_status" ]]; then
    launch "$first"
fi
attempts=("$first")
if [[ $(cat "$first/exit_status") != 0 ]]; then
    retry="$run/$cohort-2"
    if [[ $cohort == pilot ]]; then
        workers=1
    fi
    if [[ ! -s "$retry/exit_status" ]]; then
        launch "$retry" --previous "$first"
    fi
    attempts+=("$retry")
fi
if [[ $cohort == repair ]]; then
    if [[ ${#attempts[@]} == 2 && $(cat "$retry/exit_status") != 0 ]]; then
        recovery="$run/$cohort-3"
        if [[ ! -s "$recovery/exit_status" ]]; then
            launch "$recovery" --previous "${attempts[@]}"
        fi
        attempts+=("$recovery")
    fi
    "$engine" -B "$entry" index --plan "$run/seed-plan.json" --attempts "${attempts[@]}" --output "$run/index"
else
    "$engine" -B "$entry" freeze --plan "$run/seed-plan.json" --cohort "$cohort" --attempts "${attempts[@]}" \
        --output "$run/$cohort-fixtures.json"
fi

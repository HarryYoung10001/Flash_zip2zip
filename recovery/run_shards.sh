#!/bin/bash
# A worker owns its output directory and its GPU for each timed run.
# Usage: bash recovery/run_shards.sh DIRECTORY GPU main|prefix|shard [INDEX COUNT]
set -eu
out=$1
gpu=$2
suite=$3
index=${4:-0}
count=${5:-1}
ckpt=outputs/recovery/longrope/42/C
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$out"
trap 'echo $? > "$out/status"' EXIT

measure_arm() {
    local arm=$1
    local cmd=(.train/bin/python -m)
    case "$suite" in
        main) cmd+=(recovery.validation.bench "$arm" main --longrope-root "$ckpt"
                  --root "$run/results" --no-compact --refill-batches 1 --packed-impl dense) ;;
        prefix) cmd+=(recovery.bench_gsm64 "$arm" --output "$run/$arm")
                if [ "$round" = 0 ]; then cmd+=(--pilot); fi ;;
        shard) cmd+=(recovery.bench_shards "$arm" "$run/$arm" "$index" "$count") ;;
        *) return 1 ;;
    esac
    echo "$(date -u) GPU $gpu round $round $arm"
    .train/bin/python -m recovery.idle_gpu --gpus "$gpu" --wait 120 \
        --output "$run/watch-$arm" -- "${cmd[@]}"
}

orders=("R0 R2 E3" "R2 E3 R0" "E3 R0 R2")
start=1
if [ "$suite" = prefix ]; then start=0; fi
for ((round=${FIRST_ROUND:-$start}; round<=3; round++)); do
    run="$out/round-$round"
    order="R0 R2 E3"
    if [ "$round" != 0 ]; then order=${orders[round-1]}; fi
    for attempt in 1 2 3; do
        mkdir "$run"
        failed=0
        for arm in $order; do
            measure_arm "$arm" || { failed=$?; break; }
        done
        if [ "$failed" = 0 ]; then break; fi
        # A clean program exit with incomplete monitoring invalidates the entire round.
        if [ "$attempt" = 3 ] || [ "$failed" != 2 ] || ! grep -q '"returncode": 0' "$run/watch-$arm/monitor.json"; then
            exit "$failed"
        fi
        mv "$run" "$run-rejected-$attempt"
        sleep "$((10+gpu))"
    done
    if [ "$suite" = main ]; then
        for base in R0 R2; do
            .train/bin/python -m recovery.validation.efficiency \
                "$run/results/eval/E3/main" "$run/results/eval/$base/main" --json \
                > "$run/E3-vs-$base.json"
        done
    fi
done

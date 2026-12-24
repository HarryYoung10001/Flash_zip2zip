#!/usr/bin/env bash
# Run from the repository root. GPU 1 runs GSM64. Seven other GPUs each keep
# the same static batches across arms and rounds. Pass a new destination.
set -euo pipefail
root=${1:?Usage: bash recovery/run_decode_matrix.sh NEW_OUTPUT_DIRECTORY}
# --math-base-cap reruns all static tasks on eight GPUs. GSM64 is unaffected.
shards=7
flags=()
prefix_flags=()
report=recovery.decode_report
if [[ ${2:-} == --math-base-cap && $# == 2 ]]; then
    shards=8
    flags+=(--math-base-cap)
elif [[ ${2:-} == --ordered-skip && $# == 2 ]]; then
    flags+=(--ordered-skip --math-base-cap)
    prefix_flags+=(--ordered-skip)
    report=recovery.ordered_skip_report
elif (( $# != 1 )); then
    echo "Usage: $0 NEW_OUTPUT_DIRECTORY [--math-base-cap|--ordered-skip]" >&2
    exit 2
fi
mkdir "$root"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
if ! command -v "${CC:-cc}" >/dev/null; then export CC="$PWD/recovery/zig_cc.sh"; fi
python=.train/bin/python
"$python" -c 'import torch, triton; print(torch.__version__,triton.__version__)' > "$root/versions.txt"
git rev-parse HEAD >> "$root/versions.txt"
trap 'echo $? > "$root/status"' EXIT

decode_worker() (
    local gpu=$1 idx=$2 label=$3
    local worker="$root/$label" barrier="DECODE_AFTER_$gpu"
    local cmd=(--shard "$idx" --shards "$shards" "${flags[@]}")
    if [[ $label == prefix ]]; then cmd=(--prefix "${prefix_flags[@]}"); fi
    mkdir "$worker"
    trap 'echo $? > "$worker/status"' EXIT
    if [[ -n ${!barrier:-} ]]; then
        echo "GPU $gpu waits for ${!barrier}"
        until [[ -s ${!barrier} ]]; do sleep 10; done
    fi
    sleep "$((gpu * 5))"
    for round in 1 2 3; do
        local run="$worker/round-$round" watch="$worker/watch-$round"
        for attempt in 1 2 3; do
            echo "$(date -u) GPU $gpu $label round $round attempt $attempt"
            failed=0
            "$python" -m recovery.idle_gpu --gpus "$gpu" --wait 3600 --output "$watch" -- \
                "$python" -m recovery.decode_matrix "$run" --round "$round" "${cmd[@]}" || failed=$?
            if (( failed == 0 )); then break; fi
            # An invalid sampling interval invalidates the complete paired round.
            if (( failed != 2 || attempt == 3 )) || ! grep -q '"returncode": 0' "$watch/monitor.json"; then
                exit "$failed"
            fi
            mv "$run" "$run-rejected-$attempt"
            mv "$watch" "$watch-rejected-$attempt"
            sleep 10
        done
        echo 0 > "$worker/complete-$round"
    done
)

decode_summary() (
    local suite=$1
    shift
    local report_flags=()
    if (( shards == 8 )); then report_flags+=(--math-base-cap); fi
    for round in 1 2 3; do
        for label in "$@"; do
            until [[ -s "$root/$label/complete-$round" ]]; do
                if [[ -s "$root/$label/status" ]] && [[ $(cat "$root/$label/status") != 0 ]]; then
                    echo "Failed worker $label"
                    exit 1
                fi
                sleep 10
            done
        done
        CUDA_VISIBLE_DEVICES='' "$python" -m "$report" "$root" --rounds "$round" --suite "$suite" --shards "$shards" "${report_flags[@]}"
        echo "$(date -u) Validated $suite round $round"
    done
)

pids=()
if (( shards == 7 )); then
    decode_worker 1 0 prefix > "$root/prefix.log" 2>&1 &
    pids+=("$!")
    decode_summary prefix prefix > "$root/summary-prefix.log" 2>&1 &
    pids+=("$!")
fi
labels=()
for ((index=0; index<shards; index++)); do
    gpu=$(((index+2)%8))
    labels+=("shard-$index")
    decode_worker "$gpu" "$index" "shard-$index" > "$root/shard-$index.log" 2>&1 &
    pids+=("$!")
done
decode_summary main "${labels[@]}" > "$root/summary-main.log" 2>&1 &
pids+=("$!")
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"

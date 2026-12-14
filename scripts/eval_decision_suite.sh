#!/usr/bin/env bash
# Evaluate one checkpoint on Jeff's evaluation sets (data/jeff_swift/eval) and the validation set, without and with
# per-type temperatures fitted on val, sharded over the GPUs.
#
#   scripts/eval_decision_suite.sh --model /path/to/base --adapters checkpoints/<run>/v0-<date>/checkpoint-400 \
#       --out outputs/jeff_eval/<run>/checkpoint-400 [--template generic_decision_chat] [--gpus 8] [--batch-size 16]
#   scripts/eval_decision_suite.sh --model /path/to/base --out outputs/jeff_eval/<base>_zeroshot ...   # no adapter
#
# One container per GPU runs scripts/predict_decision_sets.py on its shard of every set (one model load), then
# scripts/score_decision_sets.py writes report.md and report.json. Environment: IMAGE, MOUNT (as in training),
# GPU_IDS (default 0..gpus-1), SETS (default val.jsonl, val_hard.jsonl and extra/*.jsonl when they exist, and every
# eval/*.jsonl; extra/ holds calibration sets such as decider_heldout_rest.jsonl), SKIP_SCORE=1 (only predict, for sets
# scored elsewhere, e.g. DecisionPivot).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=""; ADAPTERS=""; OUT=""; TEMPLATE=""; NGPU=8; BATCH=16
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL=$2; shift 2 ;; --adapters) ADAPTERS=$2; shift 2 ;; --out) OUT=$2; shift 2 ;;
        --template) TEMPLATE=$2; shift 2 ;; --gpus) NGPU=$2; shift 2 ;; --batch-size) BATCH=$2; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 1 ;;
    esac
done
[[ -n "$MODEL" && -n "$OUT" ]] || { sed -n '2,11p' "$0"; exit 1; }
IMAGE=${IMAGE:-decision-model:latest}
MOUNT=${MOUNT:-$(cd "$REPO/../.." && pwd)}   # must contain the repository and the models
MODEL=$(realpath "$MODEL"); [[ -n "$ADAPTERS" ]] && ADAPTERS=$(realpath "$ADAPTERS"); mkdir -p "$OUT/preds"; OUT=$(realpath "$OUT")
DATA=$REPO/data/jeff_swift
read -r -a SETS <<< "${SETS:-$DATA/val.jsonl $(ls "$DATA"/val_hard.jsonl "$DATA"/extra/*.jsonl 2>/dev/null | tr '\n' ' ') $(ls "$DATA"/eval/*.jsonl | tr '\n' ' ')}"
read -r -a GPUS <<< "${GPU_IDS:-$(seq -s ' ' 0 $((NGPU - 1)))}"
rm -f "$OUT"/preds/*.jsonl
# The adapter's head architecture (letter, jeff or pointer; scoring_head.json), which the model must be built with
HEAD=$( [[ -n "$ADAPTERS" ]] && grep -o '"head_type": *"[a-z0-9_]*"' "$ADAPTERS/scoring_head.json" 2>/dev/null | grep -o '[a-z0-9_]*"$' | tr -d '"' || true)
HEAD=${HEAD:-letter}

# the model and adapter may live outside MOUNT (e.g. a copy on local NVMe, which loads much faster than EFS)
VOLS=(-v "$MOUNT:$MOUNT")
for p in "$MODEL" ${ADAPTERS:+"$ADAPTERS"}; do [[ "$p" == "$MOUNT"* ]] || VOLS+=(-v "$p:$p"); done

PREFIX="suite_eval_$$"
cleanup() { docker ps -aq --filter "name=$PREFIX" | xargs -r docker rm -f >/dev/null; }
trap cleanup EXIT
echo "evaluate ${ADAPTERS:-$MODEL (zero-shot)} ($HEAD head) on ${#SETS[@]} sets, ${#GPUS[@]} GPUs -> $OUT"
ids=()
for ((i = 0; i < ${#GPUS[@]}; i++)); do
    ids+=("$(docker run -d --name "${PREFIX}_$i" --gpus "device=${GPUS[$i]}" --ipc=host "${VOLS[@]}" -w "$REPO" \
        -e USE_HF=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e SWIFT_DECISION_HEAD="$HEAD" "$IMAGE" bash -c "python -I scripts/predict_decision_sets.py --model $MODEL ${ADAPTERS:+--adapters $ADAPTERS} \
            ${TEMPLATE:+--template $TEMPLATE} --batch-size $BATCH --sets ${SETS[*]} --out-dir $OUT/preds \
            --shard $i --num-shards ${#GPUS[@]} > $OUT/preds/log_$i.txt 2>&1")")
done
failed=0
for ((i = 0; i < ${#ids[@]}; i++)); do
    code=$(docker wait "${ids[$i]}")
    [[ "$code" == 0 ]] || { echo "shard $i failed (exit $code); see $OUT/preds/log_$i.txt" >&2; failed=1; }
done
[[ $failed == 0 ]] || exit 1
[[ "${SKIP_SCORE:-0}" == 1 ]] && { echo "predictions in $OUT/preds (SKIP_SCORE=1)"; exit 0; }
docker run --rm "${VOLS[@]}" -w "$REPO" "$IMAGE" \
    python -I scripts/score_decision_sets.py --pred-dir "$OUT/preds" ${ADAPTERS:+--checkpoint "$ADAPTERS"} --out "$OUT"

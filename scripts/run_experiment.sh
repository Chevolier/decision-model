#!/usr/bin/env bash
# One experiment end to end: train a decision model with scripts/train_swift_decision.sh, then evaluate the trained
# checkpoint and the zero-shot base model (same prompt and readout) on OpenDecisions and on decider's held-out tasks.
#
#   scripts/run_experiment.sh /path/to/Qwen3.5-2B qwen35_2b_decision_lora32 [more swift sft arguments]
#   PER_DEVICE=4 scripts/run_experiment.sh /path/to/gemma-4-31B-it gemma4_31b_decision_lora32
#
# Writes output/<name>/ (the run, via the launcher), outputs/opendecisions/<name>{,_zeroshot}/ (score.txt, score.json,
# breakdown.txt), outputs/decider_heldout/<name>{,_zeroshot}.{jsonl,log} and outputs/experiments/<name>.txt (the
# summary). Set SKIP_TRAIN=1 to evaluate an existing run, HELDOUT_BATCH (default 4) for swift infer's batch size, and
# TEMPLATE (e.g. generic_decision_chat) to train and evaluate with another ms-swift decision template.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=$(realpath "$1"); NAME=$2; shift 2
MOUNT=${MOUNT:-/home/ec2-user/SageMaker/efs}
IMAGE=${IMAGE:-strands-decider-train:latest}
cd "$REPO"
mkdir -p outputs/experiments outputs/decider_heldout
SUMMARY=outputs/experiments/$NAME.txt

TEMPLATE=${TEMPLATE:-}
[[ -n "${SKIP_TRAIN:-}" ]] || scripts/train_swift_decision.sh "$MODEL" "output/$NAME" ${TEMPLATE:+--template "$TEMPLATE"} "$@"
CK=$(grep -oE "last_model_checkpoint: \S+" "output/$NAME/train.log" | tail -1 | awk '{print $2}')
[[ -d "$CK" ]] || { echo "no checkpoint found in output/$NAME/train.log" >&2; exit 1; }
echo "checkpoint $CK"

scripts/eval_opendecisions.sh --model "$MODEL" --adapters "$CK" --out "outputs/opendecisions/$NAME" --predictor swift \
    ${TEMPLATE:+--swift-template "$TEMPLATE"}
scripts/eval_opendecisions.sh --model "$MODEL" --out "outputs/opendecisions/${NAME}_zeroshot" --predictor swift \
    ${TEMPLATE:+--swift-template "$TEMPLATE"}

heldout() {                                    # $1 tag, $2 GPU, $3 adapters argument (may be empty)
    docker run --rm --gpus "\"device=$2\"" -v "$MOUNT:$MOUNT" -w "$REPO" -e USE_HF=1 "$IMAGE" \
        swift infer --model "$MODEL" --model_type generic_decision $3 ${TEMPLATE:+--template "$TEMPLATE"} \
            --external_plugins scripts/swift_decider_plugin.py --val_dataset decider_heldout --metric acc \
            --max_batch_size "${HELDOUT_BATCH:-4}" --result_path "$REPO/outputs/decider_heldout/$1.jsonl" \
        > "outputs/decider_heldout/$1.log" 2>&1
}
heldout "$NAME" 0 "--adapters $CK" & a=$!
heldout "${NAME}_zeroshot" 1 "" & b=$!
wait $a; wait $b

{
    echo "experiment $NAME"; echo "model $MODEL"; echo "template ${TEMPLATE:-generic_decision}"; echo "checkpoint $CK"
    grep -E "temperature_calibration (done|CV)|base \(pre-training" "output/$NAME/train.log" | sed 's/.*temperature_calibration/temperature_calibration/'
    grep -oE "\{'train_runtime'[^}]*" "output/$NAME/train.log" | tail -1
    for t in "$NAME" "${NAME}_zeroshot"; do
        echo "== OpenDecisions $t"; cat "outputs/opendecisions/$t/score.txt"
        echo "== decider held-out $t: $(grep -oE "\{'acc': [0-9.]+\}" "outputs/decider_heldout/$t.log" | tail -1)"
    done
} | tee "$SUMMARY"

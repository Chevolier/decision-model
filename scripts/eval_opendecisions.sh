#!/usr/bin/env bash
# Evaluate a Hugging Face chat model on OpenDecisions with the letter readout, sharded over GPUs.
#
# Runs the dataset's own predict_letters.py (one container per GPU), merges the shards, then scores
# with score.py and prints a per-family accuracy / confidence breakdown.
#
#   scripts/eval_opendecisions.sh --model /path/to/Qwen3.5-9B --out outputs/opendecisions/qwen3_5_9b_quyet_v1
#   scripts/eval_opendecisions.sh --model ... --out ... --temperatures 1.3,1.4,1.6 --gpus 4
#   scripts/eval_opendecisions.sh --model ... --out ... --limit 40 --gpus 1     # smoke test
#   scripts/eval_opendecisions.sh --model ... --out ... --predictor letters     # as published (SemIf's prompt)
#   scripts/eval_opendecisions.sh --model /path/to/Quyet-1.0-Large --out ... --predictor quyet
#   scripts/eval_opendecisions.sh --model runs/qwen35_9b_lora32/model --out ... --predictor decider
#   scripts/eval_opendecisions.sh --model /path/to/Qwen3.5-9B --out ... --predictor decider --layout chat   # zero-shot
#   scripts/eval_opendecisions.sh --model /path/to/Qwen3.5-9B --adapters output/.../checkpoint-400 --out ... --predictor swift
#
# --predictor decision (default): scripts/predict_opendecisions.py, our prompt module (decision_model/prompt.py)
#   for any model; --prompt quyet-v1 (default), quyet-v2 or semif; --temperatures applied.
# --predictor letters: predict_letters.py, SemIf's prompt for every model, --temperatures applied.
# --predictor quyet: scripts/predict_quyet.py, the model's own prompt and fitted temperatures (how the
#   leaderboard scores Quyet); --prompt, --temperatures and --max-tokens do not apply.
# --predictor decider: scripts/predict_decider.py, decider's own runtime (decider/, chat or plain layout, isolated score
#   levels) with the model's decider_config.json; --layout overrides its layout; --temperatures overrides its temperatures.
# --predictor swift: scripts/predict_swift_decision.py, ms-swift's generic_decision model (letter readout over A..Z) with
#   the LoRA checkpoint given by --adapters (omit it for zero-shot); its fitted temperatures come from the checkpoint's
#   scoring_head.json. Runs in strands-decider-train:latest unless --image is given. --swift-template selects the
#   prompt template (e.g. generic_decision_chat, SemIf's chat prompt); it must match the one the model was trained with.
#
# The default image is docker/eval (verl plus a transformers that knows Gemma 4):
#   docker build -t strands-decider-eval:latest docker/eval
# Never fit --temperatures on OpenDecisions itself; fit them on separate data.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=""
OUT=""
TEMPS="1,1,1"
NGPU=8
DATA_DIR="$REPO/data/OpenDecisions"
IMAGE="strands-decider-eval:latest"
MAX_TOKENS=8192
LIMIT=""
PREDICTOR="decision"
PROMPT="quyet-v1"
LAYOUT=""
ADAPTERS=""
SWIFT_TEMPLATE=""
IMAGE_SET=""
TEMPS_SET=""

usage() { sed -n '2,34p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --temperatures) TEMPS=$2; TEMPS_SET=1; shift 2 ;;
        --gpus) NGPU=$2; shift 2 ;;
        --data-dir) DATA_DIR=$2; shift 2 ;;
        --image) IMAGE=$2; IMAGE_SET=1; shift 2 ;;
        --adapters) ADAPTERS=$2; shift 2 ;;
        --swift-template) SWIFT_TEMPLATE=$2; shift 2 ;;
        --max-tokens) MAX_TOKENS=$2; shift 2 ;;
        --limit) LIMIT=$2; shift 2 ;;
        --predictor) PREDICTOR=$2; shift 2 ;;
        --prompt) PROMPT=$2; shift 2 ;;
        --layout) LAYOUT=$2; shift 2 ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage 1 ;;
    esac
done
[[ -n "$MODEL" && -n "$OUT" ]] || usage 1
case "$PREDICTOR" in decision|letters|quyet|decider|swift) ;; *) echo "--predictor must be decision, letters, quyet, decider or swift" >&2; exit 1 ;; esac
[[ "$PREDICTOR" == swift && -z "$IMAGE_SET" ]] && IMAGE="strands-decider-train:latest"
[[ -n "$ADAPTERS" ]] && ADAPTERS=$(realpath "$ADAPTERS")

MODEL=$(realpath "$MODEL")
DATA_DIR=$(realpath "$DATA_DIR")
mkdir -p "$OUT/shards"
OUT=$(realpath "$OUT")
DATA="$DATA_DIR/opendecisions.jsonl"
[[ -f "$DATA" && -f "$DATA_DIR/predict_letters.py" && -f "$DATA_DIR/score.py" ]] \
    || { echo "OpenDecisions files not found in $DATA_DIR" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 \
    || { echo "image $IMAGE not found; build it with: docker build -t $IMAGE $REPO/docker/eval" >&2; exit 1; }

# Fresh shards: round-robin split so every shard sees a similar mix of families.
rm -f "$OUT"/shards/data_* "$OUT"/shards/pred_* "$OUT"/shards/log_* "$OUT/subset.jsonl"
if [[ -n "$LIMIT" ]]; then              # N evenly spaced items (the file is grouped by family); scored against those N only
    awk -v n="$LIMIT" -v N="$(wc -l < "$DATA")" 'BEGIN { last = -1 } { k = int((NR - 1) * n / N); if (k != last) { print; last = k } }' \
        "$DATA" > "$OUT/subset.jsonl"
    DATA="$OUT/subset.jsonl"
fi
split -n "r/$NGPU" -d -a 2 "$DATA" "$OUT/shards/data_"

PREFIX="od_eval_$$"
# No --rm: a finished container must still exist for `docker wait` to read its exit code.
cleanup() { docker ps -aq --filter "name=$PREFIX" | xargs -r docker rm -f >/dev/null; }
trap cleanup EXIT

if [[ "$PREDICTOR" == quyet ]]; then
    echo "model $MODEL, predictor quyet (its own prompt and temperatures), $NGPU GPUs, output $OUT"
elif [[ "$PREDICTOR" == swift ]]; then
    echo "model $MODEL, predictor swift, adapters ${ADAPTERS:-none (zero-shot)}, $NGPU GPUs, output $OUT"
elif [[ "$PREDICTOR" == decider ]]; then
    echo "model $MODEL, predictor decider, layout ${LAYOUT:-from decider_config.json}, $NGPU GPUs, output $OUT"
elif [[ "$PREDICTOR" == decision ]]; then
    echo "model $MODEL, predictor decision, prompt $PROMPT, temperatures $TEMPS, $NGPU GPUs, output $OUT"
else
    echo "model $MODEL, predictor letters, temperatures $TEMPS, $NGPU GPUs, output $OUT"
fi
predict_cmd() {
    local shard=$1
    if [[ "$PREDICTOR" == quyet ]]; then
        echo "python -I $REPO/scripts/predict_quyet.py --model $MODEL --data shards/data_$shard --out shards/pred_$shard.jsonl"
    elif [[ "$PREDICTOR" == swift ]]; then
        echo "python -I $REPO/scripts/predict_swift_decision.py --model $MODEL ${ADAPTERS:+--adapters $ADAPTERS}" \
             "--data shards/data_$shard --out shards/pred_$shard.jsonl ${SWIFT_TEMPLATE:+--template $SWIFT_TEMPLATE}"
    elif [[ "$PREDICTOR" == decider ]]; then
        echo "python -I $REPO/scripts/predict_decider.py --model $MODEL --data shards/data_$shard --out shards/pred_$shard.jsonl" \
             "${LAYOUT:+--layout $LAYOUT} ${TEMPS_SET:+--temperatures $TEMPS} --max-state-tokens $MAX_TOKENS"
    elif [[ "$PREDICTOR" == decision ]]; then
        echo "python -I $REPO/scripts/predict_opendecisions.py --model $MODEL --data shards/data_$shard --out shards/pred_$shard.jsonl" \
             "--prompt $PROMPT --temperatures $TEMPS --max-prompt-tokens $MAX_TOKENS"
    else
        echo "python -I $DATA_DIR/predict_letters.py --model $MODEL --data shards/data_$shard --out shards/pred_$shard.jsonl" \
             "--temperatures $TEMPS --max-tokens $MAX_TOKENS"
    fi
}
containers=()
for ((g = 0; g < NGPU; g++)); do
    shard=$(printf "%02d" "$g")
    containers+=("$(docker run -d --name "${PREFIX}_$shard" --gpus "device=$g" \
        ${ADAPTERS:+-v "$ADAPTERS:$ADAPTERS:ro"} -v "$MODEL:$MODEL:ro" -v "$DATA_DIR:$DATA_DIR:ro" -v "$REPO/scripts:$REPO/scripts:ro" -v "$REPO/decision_model:$REPO/decision_model:ro" -v "$REPO/decider:$REPO/decider:ro" -v "$OUT:$OUT" -w "$OUT" \
        "$IMAGE" bash -c "$(predict_cmd "$shard") > shards/log_$shard.txt 2>&1")")
done

failed=0
for ((g = 0; g < NGPU; g++)); do
    code=$(docker wait "${containers[$g]}")
    if [[ "$code" != 0 ]]; then
        echo "shard $g failed (exit $code); see $OUT/shards/log_$(printf "%02d" "$g").txt" >&2
        failed=1
    fi
done
[[ $failed == 0 ]] || exit 1

cat "$OUT"/shards/pred_*.jsonl > "$OUT/predictions.jsonl"
grep -h "^wrote" "$OUT"/shards/log_*.txt
echo "$(wc -l < "$OUT/predictions.jsonl") of $(wc -l < "$DATA") items predicted"

python3 -I "$DATA_DIR/score.py" "$OUT/predictions.jsonl" --data "$DATA" | tee "$OUT/score.txt"
python3 -I "$DATA_DIR/score.py" "$OUT/predictions.jsonl" --data "$DATA" --json > "$OUT/score.json"
python3 -I "$REPO/scripts/od_breakdown.py" "$OUT/predictions.jsonl" --data "$DATA" | tee "$OUT/breakdown.txt"

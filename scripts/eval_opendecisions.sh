#!/usr/bin/env bash
# Evaluate an ms-swift decision model (generic_decision, letter readout over A..Z) on OpenDecisions, sharded over GPUs.
#
#   scripts/eval_opendecisions.sh --model /path/to/Qwen3.5-9B --adapters output/<run>/v0-<date>/checkpoint-400 --out outputs/opendecisions/<name>
#   scripts/eval_opendecisions.sh --model /path/to/Qwen3.5-9B --out outputs/opendecisions/<name>_zeroshot     # no adapter
#   scripts/eval_opendecisions.sh --model ... --adapters ... --out ... --template generic_decision_chat         # chat prompt
#   scripts/eval_opendecisions.sh --model ... --out ... --limit 40 --gpus 1                                     # smoke test
#
# One container per GPU runs scripts/predict_swift_decision.py on one shard, with the same template, letter head,
# trained biases and fitted temperatures (scoring_head.json) as training. The shards are merged, scored with the
# dataset's official score.py (score.txt, score.json) and broken down by type, family and tier (breakdown.txt).
# --template must be the one the model was trained with (default generic_decision).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=""; OUT=""; ADAPTERS=""; TEMPLATE=""; LIMIT=""
NGPU=${NGPU:-8}
DATA_DIR="$REPO/data/OpenDecisions"
IMAGE=${IMAGE:-strands-decider:latest}

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL=$2; shift 2 ;;
        --adapters) ADAPTERS=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --template) TEMPLATE=$2; shift 2 ;;
        --gpus) NGPU=$2; shift 2 ;;
        --data-dir) DATA_DIR=$2; shift 2 ;;
        --image) IMAGE=$2; shift 2 ;;
        --limit) LIMIT=$2; shift 2 ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage 1 ;;
    esac
done
[[ -n "$MODEL" && -n "$OUT" ]] || usage 1

MODEL=$(realpath "$MODEL"); DATA_DIR=$(realpath "$DATA_DIR")
[[ -n "$ADAPTERS" ]] && ADAPTERS=$(realpath "$ADAPTERS")
mkdir -p "$OUT/shards"; OUT=$(realpath "$OUT")
DATA="$DATA_DIR/opendecisions.jsonl"
[[ -f "$DATA" && -f "$DATA_DIR/score.py" ]] || { echo "OpenDecisions not found in $DATA_DIR" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 \
    || { echo "image $IMAGE not found; build it with: docker build -f docker/Dockerfile -t $IMAGE ms-swift" >&2; exit 1; }

rm -f "$OUT"/shards/* "$OUT/subset.jsonl"
if [[ -n "$LIMIT" ]]; then              # N evenly spaced items (the file is grouped by family), scored against those N only
    awk -v n="$LIMIT" -v N="$(wc -l < "$DATA")" 'BEGIN { last = -1 } { k = int((NR - 1) * n / N); if (k != last) { print; last = k } }' \
        "$DATA" > "$OUT/subset.jsonl"
    DATA="$OUT/subset.jsonl"
fi
split -n "r/$NGPU" -d -a 2 "$DATA" "$OUT/shards/data_"     # round robin: every shard gets a similar mix of families

PREFIX="od_eval_$$"
cleanup() { docker ps -aq --filter "name=$PREFIX" | xargs -r docker rm -f >/dev/null; }   # no --rm: docker wait needs the exit code
trap cleanup EXIT
echo "model $MODEL, adapters ${ADAPTERS:-none (zero-shot)}, template ${TEMPLATE:-generic_decision}, $NGPU GPUs, output $OUT"

containers=()
for ((g = 0; g < NGPU; g++)); do
    shard=$(printf "%02d" "$g")
    containers+=("$(docker run -d --name "${PREFIX}_$shard" --gpus "device=$g" \
        -v "$MODEL:$MODEL:ro" ${ADAPTERS:+-v "$ADAPTERS:$ADAPTERS:ro"} -v "$DATA_DIR:$DATA_DIR:ro" -v "$REPO:$REPO:ro" \
        -v "$OUT:$OUT" -w "$OUT" -e USE_HF=1 "$IMAGE" \
        bash -c "python -I $REPO/scripts/predict_swift_decision.py --model $MODEL ${ADAPTERS:+--adapters $ADAPTERS} \
                 ${TEMPLATE:+--template $TEMPLATE} --data shards/data_$shard --out shards/pred_$shard.jsonl \
                 > shards/log_$shard.txt 2>&1")")
done
failed=0
for ((g = 0; g < NGPU; g++)); do
    code=$(docker wait "${containers[$g]}")
    [[ "$code" == 0 ]] || { echo "shard $g failed (exit $code); see $OUT/shards/log_$(printf "%02d" "$g").txt" >&2; failed=1; }
done
[[ $failed == 0 ]] || exit 1

cat "$OUT"/shards/pred_*.jsonl > "$OUT/predictions.jsonl"
echo "$(wc -l < "$OUT/predictions.jsonl") of $(wc -l < "$DATA") items predicted"
python3 -I "$DATA_DIR/score.py" "$OUT/predictions.jsonl" --data "$DATA" | tee "$OUT/score.txt"
python3 -I "$DATA_DIR/score.py" "$OUT/predictions.jsonl" --data "$DATA" --json > "$OUT/score.json"
python3 -I "$REPO/scripts/od_breakdown.py" "$OUT/predictions.jsonl" --data "$DATA" | tee "$OUT/breakdown.txt"

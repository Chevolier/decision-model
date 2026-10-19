#!/usr/bin/env bash
# Evaluate a Hugging Face chat model on OpenDecisions with the letter readout, sharded over GPUs.
#
# Runs the dataset's own predict_letters.py (one container per GPU), merges the shards, then scores
# with score.py and prints a per-family accuracy / confidence breakdown.
#
#   scripts/eval_opendecisions.sh --model /path/to/Qwen3.5-9B --out outputs/opendecisions/qwen3_5_9b_zeroshot
#   scripts/eval_opendecisions.sh --model ... --out ... --temperatures 1.3,1.4,1.6 --gpus 4
#
# Never fit --temperatures on OpenDecisions itself; fit them on separate data.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=""
OUT=""
TEMPS="1,1,1"
NGPU=8
DATA_DIR="$REPO/data/OpenDecisions"
IMAGE="verlai/verl:vllm018.dev1"
MAX_TOKENS=8192

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --temperatures) TEMPS=$2; shift 2 ;;
        --gpus) NGPU=$2; shift 2 ;;
        --data-dir) DATA_DIR=$2; shift 2 ;;
        --image) IMAGE=$2; shift 2 ;;
        --max-tokens) MAX_TOKENS=$2; shift 2 ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage 1 ;;
    esac
done
[[ -n "$MODEL" && -n "$OUT" ]] || usage 1

MODEL=$(realpath "$MODEL")
DATA_DIR=$(realpath "$DATA_DIR")
mkdir -p "$OUT/shards"
OUT=$(realpath "$OUT")
DATA="$DATA_DIR/opendecisions.jsonl"
[[ -f "$DATA" && -f "$DATA_DIR/predict_letters.py" && -f "$DATA_DIR/score.py" ]] \
    || { echo "OpenDecisions files not found in $DATA_DIR" >&2; exit 1; }

# Fresh shards: round-robin split so every shard sees a similar mix of families.
rm -f "$OUT"/shards/data_* "$OUT"/shards/pred_* "$OUT"/shards/log_*
split -n "r/$NGPU" -d -a 2 "$DATA" "$OUT/shards/data_"

PREFIX="od_eval_$$"
# No --rm: a finished container must still exist for `docker wait` to read its exit code.
cleanup() { docker ps -aq --filter "name=$PREFIX" | xargs -r docker rm -f >/dev/null; }
trap cleanup EXIT

echo "model $MODEL, temperatures $TEMPS, $NGPU GPUs, output $OUT"
containers=()
for ((g = 0; g < NGPU; g++)); do
    shard=$(printf "%02d" "$g")
    containers+=("$(docker run -d --name "${PREFIX}_$shard" --gpus "device=$g" \
        -v "$MODEL:$MODEL:ro" -v "$DATA_DIR:$DATA_DIR:ro" -v "$OUT:$OUT" -w "$OUT" "$IMAGE" \
        bash -c "python -I $DATA_DIR/predict_letters.py --model $MODEL --data shards/data_$shard \
                 --out shards/pred_$shard.jsonl --temperatures $TEMPS --max-tokens $MAX_TOKENS \
                 > shards/log_$shard.txt 2>&1")")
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

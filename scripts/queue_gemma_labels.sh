#!/usr/bin/env bash
# Round 6 (2026-11-03): Gemma-4-31B-it label ablations on Jeff 1.1's schedule, seed 0 (compare with
# jeff_gemma4_31b_j11_s0..2, trained on DecisionBank-260k's target_distribution):
#   1. hard labels only: every target one-hot at `label` (data/jeff_swift_hard) -- are soft targets useful?
#   2. original labels without Qwen3.8-27B's (data/jeff_swift_original) -- is Qwen's extra labelling useful?
# Build the data first: python3 scripts/make_label_variants.py --variant hard; ... --variant original.
# Each 1500 steps, evaluated at 1500, 400, 800 and 1200. About 6.4 h per run on 8x H200. Stages are retried.
#
#   (setsid nohup scripts/queue_gemma_labels.sh > logs/<date>/queue_gemma_labels.log 2>&1 < /dev/null &)
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
E=/home/ec2-user/SageMaker/efs
LOGS=logs/$(date +%F); mkdir -p "$LOGS"
ATTEMPTS=${ATTEMPTS:-3}
export IMAGE=${IMAGE:-strands-decider:heads}
GEMMA_REGEX='^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
say() { echo "QUEUE $(date -u +%FT%TZ) $*"; }

latest_checkpoint() { ls -d checkpoints/"$1"/v*-*/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2-; }
has_checkpoint() { ls -d checkpoints/"$1"/v*-*/checkpoint-"$2" >/dev/null 2>&1; }
missing_evals() { local s out=""; for s in $2; do [[ -f outputs/jeff_eval/$1/checkpoint-$s/report.json ]] || out+="$s "; done; echo "$out"; }

train_to() {   # $1 name, $2 model, $3 PER_DEVICE, $4 final step, rest: swift arguments
    local name=$1 model=$2 pd=$3 final=$4 attempt ck; shift 4
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        has_checkpoint "$name" "$final" && { say "$name: checkpoint-$final present"; return 0; }
        ck=$(latest_checkpoint "$name")
        say "$name: train to $final, attempt $attempt, PER_DEVICE=$pd${ck:+, resume from $ck}"
        PER_DEVICE=$pd RESUME=$ck EVAL_STEPS=" " scripts/run_jeff_experiment.sh "$model" "$name" "$@" \
            >> "$LOGS/queue_${name}_train.log" 2>&1
        has_checkpoint "$name" "$final" && { say "$name: training done"; return 0; }
        say "$name: training failed, see $LOGS/queue_${name}_train.log"
    done
    say "$name: training FAILED after $ATTEMPTS attempts"; return 1
}

evaluate() {   # $1 name, $2 model, $3 evaluation batch, $4 steps
    local name=$1 model=$2 batch=$3 steps=$4 attempt todo
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        todo=$(missing_evals "$name" "$steps")
        [[ -z "${todo// }" ]] && break
        say "$name: evaluate $todo, attempt $attempt"
        SKIP_TRAIN=1 EVAL_STEPS="$todo" EVAL_BATCH=$batch scripts/run_jeff_experiment.sh "$model" "$name" \
            >> "$LOGS/queue_${name}_eval.log" 2>&1
    done
    todo=$(missing_evals "$name" "$steps")
    [[ -z "${todo// }" ]] && { say "$name: evaluation of $steps done"; return 0; }
    say "$name: evaluation of $todo FAILED"; return 1
}

say "start"
G31=$E/Models/gemma-4-31B-it
J11=(--max_steps 1500 --warmup_steps 250 --lr_scheduler_kwargs '{"num_decay_steps": 100, "decay_type": "cosine"}'
     --learning_rate 2e-5 --target_regex "$GEMMA_REGEX" --group_by_length true --seed 0)
STEPS="1500 400 800 1200"
export SWIFT_DECISION_HEAD=letter
unset SWIFT_HEAD_LR
for variant in hard original; do
    export JEFF_SWIFT_DATA=$REPO/data/jeff_swift_$variant
    [[ -f $JEFF_SWIFT_DATA/train.jsonl ]] || { say "missing $JEFF_SWIFT_DATA/train.jsonl"; continue; }
    name=jeff_gemma4_31b_j11_${variant}labels
    train_to "$name" "$G31" 4 1500 "${J11[@]}" && evaluate "$name" "$G31" 4 "$STEPS"
done
say "done"

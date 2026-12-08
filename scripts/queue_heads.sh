#!/usr/bin/env bash
# Round 4, the head architecture comparison on Qwen3.5-9B: the 1500-step schedule and loss of jeff_qwen35_9b_chat_1500
# (our letter head), with
#   A. Jeff's residual head (SWIFT_DECISION_HEAD=jeff): letter logits + A (h - mu) / sigma + b, A and b from zero;
#   B. strands-decider's pointer head (SWIFT_DECISION_HEAD=pointer): query from the last token, keys from each option's
#      last token, randomly initialised, head learning rate 1e-3 (strands-decider's head_lr).
#   C. our letter head without its letter biases (SWIFT_DECISION_HEAD=letter_nobias: the 54 biases fixed at zero).
# Each evaluated at 400, 800, 1200 and 1500. Waits for round 3 (scripts/queue_rps_soup.sh) to finish first. Uses the
# image strands-decider:heads (ms-swift with these heads). Stages are retried (ATTEMPTS, default 3).
#
#   (setsid nohup scripts/queue_heads.sh > logs/<date>/queue_heads.log 2>&1 < /dev/null &)
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
E=/home/ec2-user/SageMaker/efs
LOGS=logs/$(date +%F); mkdir -p "$LOGS"
ATTEMPTS=${ATTEMPTS:-3}
export IMAGE=${IMAGE:-strands-decider:heads}
say() { echo "QUEUE $(date -u +%FT%TZ) $*"; }

latest_checkpoint() { ls -d checkpoints/"$1"/v*-*/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2-; }
has_checkpoint() { ls -d checkpoints/"$1"/v*-*/checkpoint-"$2" >/dev/null 2>&1; }
missing_evals() { local s out=""; for s in $2; do [[ -f outputs/jeff_eval/$1/checkpoint-$s/report.json ]] || out+="$s "; done; echo "$out"; }

train_to() {   # $1 name, $2 model, $3 PER_DEVICE, $4 final step, rest: swift arguments
    local name=$1 model=$2 pd=$3 final=$4 attempt ck; shift 4
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        has_checkpoint "$name" "$final" && { say "$name: checkpoint-$final present"; return 0; }
        ck=$(latest_checkpoint "$name")
        say "$name: train to $final, attempt $attempt, PER_DEVICE=$pd, head $SWIFT_DECISION_HEAD${ck:+, resume from $ck}"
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

say "start, waiting for round 3"
while pgrep -f '[q]ueue_rps_soup.sh' >/dev/null; do sleep 300; done
say "round 3 finished"

Q9=$E/Models/Qwen3.5-9B
S1500=(--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}' --group_by_length true)
export SWIFT_DECISION_HEAD=jeff
unset SWIFT_HEAD_LR
train_to jeff_qwen35_9b_chat_1500_jeffhead "$Q9" 8 1500 "${S1500[@]}" \
    && evaluate jeff_qwen35_9b_chat_1500_jeffhead "$Q9" 16 "1500 400 800 1200"

export SWIFT_DECISION_HEAD=pointer SWIFT_HEAD_LR=1e-3
train_to jeff_qwen35_9b_chat_1500_pointer "$Q9" 8 1500 "${S1500[@]}" \
    && evaluate jeff_qwen35_9b_chat_1500_pointer "$Q9" 16 "1500 400 800 1200"

export SWIFT_DECISION_HEAD=letter_nobias
unset SWIFT_HEAD_LR
train_to jeff_qwen35_9b_chat_1500_nobias "$Q9" 8 1500 "${S1500[@]}" \
    && evaluate jeff_qwen35_9b_chat_1500_nobias "$Q9" 16 "1500 400 800 1200"
say "done"

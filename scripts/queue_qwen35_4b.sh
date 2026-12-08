#!/usr/bin/env bash
# Qwen3.5-4B, 1500 steps on the recipe of jeff_qwen35_9b_chat_1500 / jeff_qwen35_2b_chat (letter head, distill_rps,
# LoRA r32 all-linear, lr 1e-4, warm-up to 940, cosine over the last 375, 192 questions per step, length-grouped),
# evaluated at 400, 800, 1200 and 1500 (with the decider calibration rows). Stages are retried (ATTEMPTS).
# The 16-slot variant (Jeff's slot count; wider questions answered in groups of 16 at evaluation):
#   SWIFT_DECISION_HEAD=letter16 NAME=jeff_qwen35_4b_chat_1500_letter16 IMAGE=strands-decider:heads16 scripts/queue_qwen35_4b.sh
# WAIT_FOR=<process pattern> waits until that process (e.g. another queue) has exited.
#
#   (setsid nohup scripts/queue_qwen35_4b.sh > logs/<date>/queue_qwen35_4b.log 2>&1 < /dev/null &)
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
E=/home/ec2-user/SageMaker/efs
LOGS=logs/$(date +%F); mkdir -p "$LOGS"
ATTEMPTS=${ATTEMPTS:-3}
export IMAGE=${IMAGE:-strands-decider:heads}
export SWIFT_DECISION_HEAD=${SWIFT_DECISION_HEAD:-letter}
NAME=${NAME:-jeff_qwen35_4b_chat_1500}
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

say "start, head $SWIFT_DECISION_HEAD"
while [[ -n "${WAIT_FOR:-}" ]] && pgrep -f "[${WAIT_FOR:0:1}]${WAIT_FOR:1}" >/dev/null; do sleep 120; done
S1500=(--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}' --group_by_length true)
train_to "$NAME" "$E/Models/Qwen3.5-4B" 8 1500 "${S1500[@]}" \
    && evaluate "$NAME" "$E/Models/Qwen3.5-4B" 16 "1500 400 800 1200"
say "done"

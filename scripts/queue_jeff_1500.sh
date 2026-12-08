#!/usr/bin/env bash
# The 1500-step queue on Jeff's data: Qwen3.5-2B from scratch (batch-size smoke test, zero-shot evaluation, training,
# evaluation at 400, 800, 1000 and 1500), then Qwen3.5-9B and Gemma-4-31B-it resumed from their checkpoint-800 to 1500
# (evaluation at 1000 and 1500). Every stage is retried (ATTEMPTS, default 3); training resumes from its latest
# checkpoint, evaluation reruns only checkpoints without a report.
#
#   (setsid nohup scripts/queue_jeff_1500.sh > logs/<date>/queue1500.log 2>&1 < /dev/null &)
#
# Schedule for all three: 1500 steps, warm-up to 940, constant to 1125, cosine to 0 at 1500 (the 400-step schedule
# stretched). The 800-step runs ended at learning rate 0, so their resumed runs re-warm: at step 800 the rate is back at
# 800/940 of the peak, and they finish on the same decay as the 2B. 1500 x 192 questions is 1.1 passes over the data.
# Status lines start with "QUEUE"; logs/<date>/queue_*.log hold each stage's output. QWEN2B_PD fixes the 2B batch.
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
E=/home/ec2-user/SageMaker/efs
LOGS=logs/$(date +%F); mkdir -p "$LOGS"
ATTEMPTS=${ATTEMPTS:-3}
GEMMA_REGEX='^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
S1500=(--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}')
say() { echo "QUEUE $(date -u +%FT%TZ) $*"; }

latest_checkpoint() {   # the highest-step checkpoint of a run, over every v*-* folder (resumes write new ones)
    ls -d checkpoints/"$1"/v*-*/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2-
}
has_checkpoint() { ls -d checkpoints/"$1"/v*-*/checkpoint-"$2" >/dev/null 2>&1; }
missing_evals() { local s out=""; for s in $2; do [[ -f outputs/jeff_eval/$1/checkpoint-$s/report.json ]] || out+="$s "; done; echo "$out"; }

train_to() {   # $1 name, $2 model, $3 PER_DEVICE, $4 final step, rest: swift arguments
    local name=$1 model=$2 pd=$3 final=$4 attempt ck; shift 4
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        has_checkpoint "$name" "$final" && { say "$name: checkpoint-$final present"; return 0; }
        ck=$(latest_checkpoint "$name")
        say "$name: train to $final, attempt $attempt, PER_DEVICE=$pd${ck:+, resume from $ck}"
        PER_DEVICE=$pd RESUME=$ck EVAL_STEPS=" " scripts/run_jeff_experiment.sh "$model" "$name" "$@" \
            >> "$LOGS/queue_${name}_train1500.log" 2>&1
        has_checkpoint "$name" "$final" && { say "$name: training done"; return 0; }
        say "$name: training failed, see $LOGS/queue_${name}_train1500.log"
    done
    say "$name: training FAILED after $ATTEMPTS attempts"; return 1
}

evaluate() {   # $1 name, $2 model, $3 evaluation batch, $4 steps, rest: swift arguments (for the run script)
    local name=$1 model=$2 batch=$3 steps=$4 attempt todo; shift 4
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        todo=$(missing_evals "$name" "$steps")
        [[ -z "${todo// }" ]] && { say "$name: evaluation of $steps done"; return 0; }
        say "$name: evaluate $todo, attempt $attempt"
        SKIP_TRAIN=1 EVAL_STEPS="$todo" EVAL_BATCH=$batch scripts/run_jeff_experiment.sh "$model" "$name" "$@" \
            >> "$LOGS/queue_${name}_eval1500.log" 2>&1
    done
    todo=$(missing_evals "$name" "$steps")
    [[ -z "${todo// }" ]] && { say "$name: evaluation of $steps done"; return 0; }
    say "$name: evaluation of $todo FAILED after $ATTEMPTS attempts"; return 1
}

zeroshot() {   # $1 name, $2 model, $3 evaluation batch: the untrained model, logged as step 0 of <name>-eval
    local name=$1 model=$2 batch=$3 out=outputs/jeff_eval/$1/zeroshot attempt
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        [[ -f $out/report.json ]] && break
        say "$name: zero-shot evaluation, attempt $attempt"
        scripts/eval_decision_suite.sh --model "$model" --template generic_decision_chat --out "$out" --batch-size "$batch" \
            >> "$LOGS/queue_${name}_zeroshot.log" 2>&1
    done
    [[ -f $out/report.json ]] || { say "$name: zero-shot evaluation FAILED"; return 1; }
    docker run --rm -v "$E:$E" -w "$REPO" -v "$HOME/.netrc:/root/.netrc:ro" strands-decider:latest \
        python -I scripts/log_eval_wandb.py --report "$out/report.json" --name "$name" --step 0 >> "$LOGS/queue_${name}_zeroshot.log" 2>&1
    say "$name: zero-shot done"
}

say "start"

# Qwen3.5-2B: batch size (length-grouped, as for the 9B), zero-shot, train, evaluate
Q2=$E/Models/Qwen3.5-2B
PD2=${QWEN2B_PD:-}
if [[ -z "$PD2" ]]; then
    say "qwen 2B smoke test"
    SPEED_STEPS=30 scripts/smoke_batch_size.sh qwen2b_gbl "$Q2" "${QWEN2B_CANDIDATES:-24 12 8}" --template generic_decision_chat \
        --group_by_length true > "$LOGS/queue_qwen2b_smoke.log" 2>&1
    PD2=$(grep -oE "BEST PER_DEVICE=[0-9]+" "$LOGS/queue_qwen2b_smoke.log" | grep -oE "[0-9]+$")
    say "qwen 2B smoke: $(tr '\n' ' ' < checkpoints/smoke/qwen2b_gbl/summary.txt)"
    [[ -n "$PD2" ]] || { PD2=8; say "qwen 2B smoke chose nothing; falling back to PER_DEVICE=8"; }
fi
say "qwen 2B: PER_DEVICE=$PD2 group_by_length=1"
zeroshot jeff_qwen35_2b_chat "$Q2" 16
train_to jeff_qwen35_2b_chat "$Q2" "$PD2" 1500 "${S1500[@]}" --group_by_length true \
    && evaluate jeff_qwen35_2b_chat "$Q2" 16 "400 800 1000 1500" "${S1500[@]}" --group_by_length true

# Qwen3.5-9B and Gemma-4-31B-it: resume from checkpoint-800 to 1500
train_to jeff_qwen35_9b_chat "$E/Models/Qwen3.5-9B" 8 1500 "${S1500[@]}" --group_by_length true \
    && evaluate jeff_qwen35_9b_chat "$E/Models/Qwen3.5-9B" 16 "1000 1500" "${S1500[@]}" --group_by_length true
G=(--learning_rate 2e-5 --target_regex "$GEMMA_REGEX" --group_by_length true)
train_to jeff_gemma4_31b_chat "$E/Models/gemma-4-31B-it" 4 1500 "${S1500[@]}" "${G[@]}" \
    && evaluate jeff_gemma4_31b_chat "$E/Models/gemma-4-31B-it" 4 "1000 1500" "${S1500[@]}" "${G[@]}"
say "done"

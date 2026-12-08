#!/usr/bin/env bash
# Round 3 on one 8-GPU host (checkpoints in checkpoints/<run>/, reports in outputs/jeff_eval/<run>/):
#   A. RPS ablation: Qwen3.5-9B, 1500 steps, cross-entropy only (--loss_type scoring), otherwise identical to
#      jeff_qwen35_9b_chat_1500 (same schedule, batch, seed); evaluated at 800, 1200 and 1500.
#   B. Gemma-4-31B-it on Jeff 1.1's schedule: 1500 steps, warm-up 250, constant, cosine decay over the last 100;
#      seeds 0, 1 and 2, each evaluated at 1500.
#   C. The soup of B's three step-1500 checkpoints (scripts/soup_lora.py), evaluated.
# Every evaluation includes the hard calibration set (data/jeff_swift/val_hard.jsonl), so reports carry the
# hard_temperature case. Stages are retried (ATTEMPTS, default 3); training resumes from its latest checkpoint.
#
#   (setsid nohup scripts/queue_rps_soup.sh > logs/<date>/queue_rps_soup.log 2>&1 < /dev/null &)
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
E=/home/ec2-user/SageMaker/efs
LOGS=logs/$(date +%F); mkdir -p "$LOGS"
ATTEMPTS=${ATTEMPTS:-3}
IMAGE=${IMAGE:-strands-decider:latest}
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

evaluate() {   # $1 name, $2 model, $3 evaluation batch, $4 steps, rest: swift arguments
    local name=$1 model=$2 batch=$3 steps=$4 attempt todo; shift 4
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        todo=$(missing_evals "$name" "$steps")
        [[ -z "${todo// }" ]] && break
        say "$name: evaluate $todo, attempt $attempt"
        SKIP_TRAIN=1 EVAL_STEPS="$todo" EVAL_BATCH=$batch scripts/run_jeff_experiment.sh "$model" "$name" "$@" \
            >> "$LOGS/queue_${name}_eval.log" 2>&1
    done
    todo=$(missing_evals "$name" "$steps")
    [[ -z "${todo// }" ]] && { say "$name: evaluation of $steps done"; return 0; }
    say "$name: evaluation of $todo FAILED"; return 1
}

say "start"
# A. RPS ablation (the 1500-step 9B schedule of jeff_qwen35_9b_chat_1500)
Q9=$E/Models/Qwen3.5-9B
S1500=(--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}' --group_by_length true)
train_to jeff_qwen35_9b_chat_1500_ce "$Q9" 8 1500 "${S1500[@]}" --loss_type scoring \
    && evaluate jeff_qwen35_9b_chat_1500_ce "$Q9" 16 "1500 800 1200" "${S1500[@]}" --loss_type scoring

# B. Gemma-4-31B-it, Jeff 1.1 schedule, three seeds
G31=$E/Models/gemma-4-31B-it
J11=(--max_steps 1500 --warmup_steps 250 --lr_scheduler_kwargs '{"num_decay_steps": 100, "decay_type": "cosine"}'
     --learning_rate 2e-5 --target_regex "$GEMMA_REGEX" --group_by_length true)
for seed in 0 1 2; do
    name=jeff_gemma4_31b_j11_s$seed
    train_to $name "$G31" 4 1500 "${J11[@]}" --seed $seed \
        && evaluate $name "$G31" 4 "1500" "${J11[@]}" --seed $seed
done

# C. Soup of the three step-1500 checkpoints
SOUP=jeff_gemma4_31b_j11_soup
CKS=(); for seed in 0 1 2; do CKS+=("$(ls -d checkpoints/jeff_gemma4_31b_j11_s$seed/v*-*/checkpoint-1500 2>/dev/null | tail -1)"); done
if [[ ${#CKS[@]} == 3 && -n "${CKS[0]}" && -n "${CKS[1]}" && -n "${CKS[2]}" ]]; then
    [[ -f checkpoints/$SOUP/soup-1500/adapter_model.safetensors ]] || docker run --rm -v "$E:$E" -w "$REPO" "$IMAGE" \
        python -I scripts/soup_lora.py --checkpoints "${CKS[@]}" --out checkpoints/$SOUP/soup-1500 >> "$LOGS/queue_soup.log" 2>&1
    for attempt in 1 2 3; do
        [[ -f outputs/jeff_eval/$SOUP/checkpoint-1500/report.json ]] && break
        say "$SOUP: evaluate, attempt $attempt"
        scripts/eval_decision_suite.sh --model "$G31" --adapters checkpoints/$SOUP/soup-1500 --template generic_decision_chat \
            --out outputs/jeff_eval/$SOUP/checkpoint-1500 --batch-size 4 >> "$LOGS/queue_soup.log" 2>&1
    done
    if [[ -f outputs/jeff_eval/$SOUP/checkpoint-1500/report.json ]]; then
        docker run --rm -v "$E:$E" -w "$REPO" -v "$HOME/.netrc:/root/.netrc:ro" "$IMAGE" python -I scripts/log_eval_wandb.py \
            --report outputs/jeff_eval/$SOUP/checkpoint-1500/report.json --name $SOUP --step 1500 >> "$LOGS/queue_soup.log" 2>&1
        say "$SOUP: evaluation done"
    else
        say "$SOUP: evaluation FAILED"
    fi
else
    say "soup skipped: missing seed checkpoints (${CKS[*]})"
fi
say "done"

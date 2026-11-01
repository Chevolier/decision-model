#!/usr/bin/env bash
# The rest of rounds 3 and 4, moved to the us-east-2 p5en (2026-10-31; its EFS holds copies of the inputs):
#   B. Gemma-4-31B-it on Jeff 1.1's schedule, seed 2 (seeds 0 and 1 trained on the us-west-2 p5en and copied here:
#      checkpoints/jeff_gemma4_31b_j11_s{0,1}/, each with a COPIED marker once complete);
#   C. the soup of the three step-1500 checkpoints (scripts/soup_lora.py), evaluated; waits for seed 1's copy;
#   then round 4, scripts/queue_heads.sh (the Jeff, pointer and bias-free letter heads on Qwen3.5-9B).
# Stages are retried (ATTEMPTS, default 3); training resumes from its latest checkpoint.
#
#   (setsid nohup scripts/queue_east.sh > logs/<date>/queue_east.log 2>&1 < /dev/null &)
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
     --learning_rate 2e-5 --target_regex "$GEMMA_REGEX" --group_by_length true)
train_to jeff_gemma4_31b_j11_s2 "$G31" 4 1500 "${J11[@]}" --seed 2 \
    && evaluate jeff_gemma4_31b_j11_s2 "$G31" 4 "1500"

# C. Soup of the three step-1500 checkpoints, once seed 1's copy is complete
SOUP=jeff_gemma4_31b_j11_soup
for ((i = 0; i < 72; i++)); do [[ -f checkpoints/jeff_gemma4_31b_j11_s1/COPIED ]] && break; (( i == 0 )) && say "waiting for seed 1's copy"; sleep 300; done
CKS=(); for seed in 0 1 2; do CKS+=("$(ls -d checkpoints/jeff_gemma4_31b_j11_s$seed/v*-*/checkpoint-1500 2>/dev/null | tail -1)"); done
if [[ -n "${CKS[0]}" && -n "${CKS[1]}" && -n "${CKS[2]}" ]]; then
    [[ -f checkpoints/$SOUP/soup-1500/adapter_model.safetensors ]] || docker run --rm -v "$E:$E" -w "$REPO" "$IMAGE" \
        python -I scripts/soup_lora.py --checkpoints "${CKS[@]}" --out checkpoints/$SOUP/soup-1500 >> "$LOGS/queue_soup.log" 2>&1
    for attempt in 1 2 3; do
        [[ -f outputs/jeff_eval/$SOUP/checkpoint-1500/report.json ]] && break
        say "$SOUP: evaluate, attempt $attempt"
        scripts/eval_decision_suite.sh --model "$G31" --adapters checkpoints/$SOUP/soup-1500 --template generic_decision_chat \
            --out outputs/jeff_eval/$SOUP/checkpoint-1500 --batch-size 4 >> "$LOGS/queue_soup.log" 2>&1
    done
    if [[ -f outputs/jeff_eval/$SOUP/checkpoint-1500/report.json ]]; then
        docker run --rm -v "$E:$E" -w "$REPO" -v "$HOME/.netrc:/root/.netrc:ro" -e WANDB_PROJECT=decider "$IMAGE" \
            python -I scripts/log_eval_wandb.py --report outputs/jeff_eval/$SOUP/checkpoint-1500/report.json \
            --name $SOUP --step 1500 >> "$LOGS/queue_soup.log" 2>&1
        say "$SOUP: evaluation done"
    else
        say "$SOUP: evaluation FAILED"
    fi
else
    say "soup skipped: missing seed checkpoints (${CKS[*]})"
fi

say "round 4: scripts/queue_heads.sh"
scripts/queue_heads.sh
say "done"

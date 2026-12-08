#!/usr/bin/env bash
# The Jeff-data queue on one 8-GPU host: a pipeline test, Qwen3.5-9B (train 800 steps, evaluate 400 and 800), the
# Gemma-4-31B-it batch-size smoke test, then Gemma-4-31B-it. Every stage is retried (ATTEMPTS, default 3): training
# resumes from its latest checkpoint, evaluation reruns only the checkpoints without a report.
#
#   setsid nohup scripts/queue_jeff.sh > logs/<date>/queue.log 2>&1 < /dev/null &
#
# Status lines start with "QUEUE"; logs/<date>/queue_*.log hold each stage's output. QWEN_PD / QWEN_GBL (1 for
# --group_by_length true) and GEMMA_PD / GEMMA_GBL fix the batch setup; otherwise the Gemma smoke test picks the fastest
# of plain batches (GEMMA_CANDIDATES) and length-grouped batches (GEMMA_GBL_CANDIDATES). QWEN_EVAL_BATCH (default 16)
# and GEMMA_EVAL_BATCH (default 4: 16 runs out of memory with the 31B on a 141 GB GPU) set the evaluation batch.
# PIPELINE_TEST=0 skips the pipeline test (on a restart after it passed); finished stages are always skipped.
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
E=/home/ec2-user/SageMaker/efs
LOGS=logs/$(date +%F); mkdir -p "$LOGS"
ATTEMPTS=${ATTEMPTS:-3}
GEMMA_REGEX='^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
say() { echo "QUEUE $(date -u +%FT%TZ) $*"; }

latest_checkpoint() {   # the highest-step checkpoint of a run, over every v*-* folder (resumes write new ones)
    ls -d checkpoints/"$1"/v*-*/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2-
}
missing_evals() { local s out=""; for s in 400 800; do [[ -f outputs/jeff_eval/$1/checkpoint-$s/report.json ]] || out+="$s "; done; echo "$out"; }

experiment() {   # $1 name, $2 model dir, $3 PER_DEVICE, $4 evaluation batch, rest: swift arguments
    local name=$1 model=$2 pd=$3 eval_batch=$4; shift 4
    local attempt ck final
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        final=$(ls -d checkpoints/"$name"/v*-*/checkpoint-800 2>/dev/null | tail -1)
        if [[ -z "$final" ]]; then
            ck=$(latest_checkpoint "$name")
            say "$name: train, attempt $attempt, PER_DEVICE=$pd${ck:+, resume from $ck}"
            PER_DEVICE=$pd RESUME=$ck EVAL_STEPS=" " scripts/run_jeff_experiment.sh "$model" "$name" "$@" \
                >> "$LOGS/queue_${name}_train.log" 2>&1
            final=$(ls -d checkpoints/"$name"/v*-*/checkpoint-800 2>/dev/null | tail -1)
            [[ -n "$final" ]] || { say "$name: training failed (exit $?), see $LOGS/queue_${name}_train.log"; continue; }
            say "$name: training done, $final"
        fi
        local todo; todo=$(missing_evals "$name")
        [[ -z "${todo// }" ]] && { say "$name: evaluation done"; return 0; }
        say "$name: evaluate checkpoints $todo, attempt $attempt"
        SKIP_TRAIN=1 EVAL_STEPS="$todo" EVAL_BATCH=$eval_batch scripts/run_jeff_experiment.sh "$model" "$name" "$@" >> "$LOGS/queue_${name}_eval.log" 2>&1
        todo=$(missing_evals "$name")
        [[ -z "${todo// }" ]] && { say "$name: evaluation done"; return 0; }
        say "$name: evaluation of $todo failed, see $LOGS/queue_${name}_eval.log"
    done
    say "$name: FAILED after $ATTEMPTS attempts"; return 1
}

pipeline_test() {   # 5 training steps, then the whole evaluation path on small subsets, W&B off
    local name=pipeline_test out=checkpoints/pipeline_test ck
    rm -rf "$out" outputs/jeff_eval/pipeline_test 2>/dev/null
    WANDB=0 PER_DEVICE=4 DECIDER_SWIFT_DATA=$REPO/data/probe_rand/jeff scripts/train_swift_decision.sh "$E/Models/Qwen3.5-9B" "$out" \
        --template generic_decision_chat --max_steps 5 --warmup_steps 1 \
        --lr_scheduler_kwargs '{"num_decay_steps": 1, "decay_type": "cosine"}' --eval_steps 5 --save_steps 5 \
        --save_only_model false > "$LOGS/queue_pipeline_test.log" 2>&1 || return 1
    ck=$(latest_checkpoint pipeline_test); [[ -n "$ck" ]] || return 1
    ls "$ck" | grep -q -E "optimizer|global_step" || { say "pipeline_test: no optimizer state in $ck"; return 1; }
    SETS="$(ls data/jeff_swift_smoke/*.jsonl | tr '\n' ' ')" scripts/eval_decision_suite.sh --model "$E/Models/Qwen3.5-9B" \
        --adapters "$ck" --template generic_decision_chat --out outputs/jeff_eval/pipeline_test/checkpoint-5 \
        >> "$LOGS/queue_pipeline_test.log" 2>&1 || return 1
    [[ -f outputs/jeff_eval/pipeline_test/checkpoint-5/report.json ]]
}

say "start"
for ((attempt = 1; attempt <= ATTEMPTS && ${PIPELINE_TEST:-1} != 0; attempt++)); do
    pipeline_test && { say "pipeline test passed"; break; }
    say "pipeline test failed, attempt $attempt, see $LOGS/queue_pipeline_test.log"
    [[ $attempt == "$ATTEMPTS" ]] && { say "STOP: the pipeline test does not pass"; exit 1; }
done

gbl_args() { [[ "${1:-0}" == 1 ]] && echo "--group_by_length true"; }
fastest() {   # summary files -> "PER_DEVICE GBL" of the fastest passing setting; a file under *_gbl/ is length-grouped
    local f
    for f in "$@"; do
        [[ -f "$f" ]] || continue
        grep -oE "PER_DEVICE=[0-9]+ .*-> pass; speed: exit 0, .* [0-9.]+ s/step" "$f" \
            | sed -E "s/PER_DEVICE=([0-9]+) .* ([0-9.]+) s\/step/\2 \1 $([[ $f == *_gbl/* ]] && echo 1 || echo 0)/"
    done | sort -n | head -1 | cut -d' ' -f2-
}

experiment jeff_qwen35_9b_chat "$E/Models/Qwen3.5-9B" "${QWEN_PD:-3}" "${QWEN_EVAL_BATCH:-16}" $(gbl_args "${QWEN_GBL:-0}")

GPD=${GEMMA_PD:-}; GGBL=${GEMMA_GBL:-0}
if [[ -z "$GPD" ]]; then
    say "gemma smoke test"
    G=(--template generic_decision_chat --learning_rate 2e-5 --target_regex "$GEMMA_REGEX")
    scripts/smoke_batch_size.sh gemma31b "$E/Models/gemma-4-31B-it" "${GEMMA_CANDIDATES:-4 3 2}" "${G[@]}" \
        > "$LOGS/queue_gemma_smoke.log" 2>&1
    SPEED_STEPS=30 scripts/smoke_batch_size.sh gemma31b_gbl "$E/Models/gemma-4-31B-it" "${GEMMA_GBL_CANDIDATES:-6 4}" "${G[@]}" \
        --group_by_length true >> "$LOGS/queue_gemma_smoke.log" 2>&1
    read -r GPD GGBL <<< "$(fastest checkpoints/smoke/gemma31b/summary.txt checkpoints/smoke/gemma31b_gbl/summary.txt)"
    say "gemma smoke: plain $(tr '\n' ' ' < checkpoints/smoke/gemma31b/summary.txt) | grouped $(tr '\n' ' ' < checkpoints/smoke/gemma31b_gbl/summary.txt)"
    [[ -n "$GPD" ]] || { GPD=2; GGBL=0; say "gemma smoke chose nothing; falling back to PER_DEVICE=2"; }
    say "gemma: PER_DEVICE=$GPD group_by_length=$GGBL"
fi
experiment jeff_gemma4_31b_chat "$E/Models/gemma-4-31B-it" "$GPD" "${GEMMA_EVAL_BATCH:-4}" --learning_rate 2e-5 --target_regex "$GEMMA_REGEX" $(gbl_args "$GGBL")
say "done"

#!/usr/bin/env bash
# Entry point of a SageMaker training job (sagemaker/Dockerfile): swift sft with the recipe of
# scripts/train_swift_decision.sh + scripts/run_jeff_experiment.sh (generic_decision_chat, LoRA r32, distill_rps,
# 192 questions per step, 800 steps, warm-up to 500, constant to 600, cosine to 0 at 800), data parallel over every
# GPU of the instance. Arguments are appended to swift sft and override the defaults (later arguments win).
#
# Input channels (sagemaker/submit_training_job.py):
#   /opt/ml/input/data/train   train.jsonl, val.jsonl (scripts/jeff_to_swift.py --train_only)
#   /opt/ml/input/data/model   the base model (a Hugging Face snapshot)
# Output:
#   /opt/ml/checkpoints/run    every checkpoint, synced to S3 while training (CheckpointConfig); a restarted job
#                              (spot interruption, retry) resumes from the newest one
#   /opt/ml/model              the last checkpoint (LoRA, scoring head, temperatures) and the logs -> model.tar.gz
# Environment: PER_DEVICE (questions per GPU, default 8), GLOBAL_BATCH (default 192), TEMPLATE (default
# generic_decision_chat), SWIFT_DECISION_HEAD, SWIFT_HEAD_LR, WANDB_API_KEY (+ WANDB_PROJECT, WANDB_NAME) for W&B.
set -euo pipefail

DATA=${SM_CHANNEL_TRAIN:-/opt/ml/input/data/train}
MODEL=${SM_CHANNEL_MODEL:-/opt/ml/input/data/model}
CKPT=/opt/ml/checkpoints/run
FINAL=${SM_MODEL_DIR:-/opt/ml/model}
PLUGIN=/opt/decision-model/scripts/swift_decider_plugin.py
NGPU=$(nvidia-smi -L | wc -l)
GLOBAL_BATCH=${GLOBAL_BATCH:-192}
PER_DEVICE=${PER_DEVICE:-8}
ACCUM=$(( (GLOBAL_BATCH + NGPU * PER_DEVICE - 1) / (NGPU * PER_DEVICE) ))
NPROC=$(nproc)
NUM_PROC=$(( NPROC / 2 < 16 ? NPROC / 2 : 16 ))

[[ -f "$DATA/train.jsonl" && -f "$DATA/val.jsonl" ]] || { echo "no train.jsonl/val.jsonl in $DATA" >&2; ls -la "$DATA" >&2; exit 1; }
[[ -f "$MODEL/config.json" ]] || { echo "no model in $MODEL" >&2; ls -la "$MODEL" >&2; exit 1; }
mkdir -p "$CKPT" "$FINAL"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "model $MODEL, data $DATA -> $CKPT; $NGPU GPUs x $PER_DEVICE questions x $ACCUM accumulation = $(( NGPU * PER_DEVICE * ACCUM )) questions/step"

RESUME=()
LAST=$(ls -d "$CKPT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
if [[ -n "$LAST" && -f "$LAST/trainer_state.json" ]]; then
    echo "resuming from $LAST"
    RESUME=(--resume_from_checkpoint "$LAST")
fi
REPORT=(--report_to tensorboard)
if [[ -n "${WANDB_API_KEY:-}" ]]; then
    REPORT=(--report_to tensorboard wandb)
    export WANDB_PROJECT=${WANDB_PROJECT:-decider} WANDB_NAME=${WANDB_NAME:-${TRAINING_JOB_NAME:-sagemaker}}
fi

export NPROC_PER_NODE=$NGPU DECIDER_SWIFT_DATA=$DATA USE_HF=1 HF_HOME=${HF_HOME:-/tmp/hf_home}
export SWIFT_DECISION_HEAD=${SWIFT_DECISION_HEAD:-letter}
set +e
swift sft \
    --model "$MODEL" --model_type generic_decision --task_type decision --template "${TEMPLATE:-generic_decision_chat}" \
    --external_plugins "$PLUGIN" \
    --dataset decider_train --val_dataset decider_val \
    --loss_type distill_rps \
    --tuner_type lora --lora_rank 32 --lora_alpha 64 --lora_dropout 0 --target_modules all-linear \
    --torch_dtype bfloat16 --gradient_checkpointing true \
    --per_device_train_batch_size "$PER_DEVICE" --per_device_eval_batch_size "$PER_DEVICE" \
    --gradient_accumulation_steps "$ACCUM" \
    --max_steps 800 --learning_rate 1e-4 --weight_decay 0 --max_grad_norm 1.0 \
    --lr_scheduler_type warmup_stable_decay --warmup_steps 500 \
    --lr_scheduler_kwargs '{"num_decay_steps": 200, "decay_type": "cosine"}' \
    --max_length 8192 --truncation_strategy delete \
    --eval_steps 100 --save_steps 100 --save_total_limit 100 --save_only_model false --logging_steps 10 \
    --dataset_num_proc "$NUM_PROC" --dataloader_num_workers 4 --seed 0 \
    "${REPORT[@]}" --output_dir "$CKPT" --add_version false "${RESUME[@]}" "$@" 2>&1 | tee -a "$CKPT/train.log"
STATUS=${PIPESTATUS[0]}
set -e

# The final model: the newest checkpoint without its optimizer state, plus the logs
LAST=$(ls -d "$CKPT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
if [[ -n "$LAST" ]]; then
    mkdir -p "$FINAL/$(basename "$LAST")"
    find "$LAST" -maxdepth 1 -type f ! -name 'optimizer.pt' ! -name 'scheduler.pt' ! -name 'rng_state*' \
        -exec cp {} "$FINAL/$(basename "$LAST")/" \;
fi
cp "$CKPT"/{train.log,logging.jsonl,args.json} "$FINAL/" 2>/dev/null || true
[[ -d "$CKPT/runs" ]] && cp -r "$CKPT/runs" "$FINAL/" || true
[[ $STATUS == 0 ]] || { echo "swift sft failed with exit code $STATUS" | tee /opt/ml/output/failure; exit "$STATUS"; }

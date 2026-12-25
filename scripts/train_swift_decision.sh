#!/usr/bin/env bash
# Train a decision model with ms-swift (generic_decision, letter readout over A..Z) on converted records, LoRA rank 32,
# data parallel over every GPU of this host, inside the image (docker/Dockerfile).
#
#   scripts/train_swift_decision.sh /path/to/Qwen3.5-9B checkpoints/qwen35_9b_decision_lora32 [more swift sft arguments]
#
# Defaults follow Jeff's recipe (Releasing the Inner Jev): 400 steps of about 190 questions, LoRA learning rate 1e-4
# (the paper's Qwen3.5-4B setting), warm-up to step 250, constant to 300, cosine to zero at 400. Later arguments
# override earlier ones, so e.g. `--max_steps 800` or `--per_device_train_batch_size 4` can be appended.
# Environment: NGPU (default all), IMAGE (default decision-model:latest), MOUNT (default two levels above the repository),
# DECIDER_SWIFT_DATA (default data/jeff_swift), PER_DEVICE (default 6), SWIFT_DECISION_HEAD (letter, the default;
# jeff: Jeff's residual head; pointer: strands-decider's pointer head) and SWIFT_HEAD_LR (the head's own learning rate).
# Weights & Biases: on when W&B credentials exist (WANDB_API_KEY, or api.wandb.ai in ~/.netrc); WANDB=0 turns it
# off. WANDB_PROJECT (default decider), WANDB_ENTITY (default: the key's default entity), WANDB_NAME (default: the
# output folder's name).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=$(realpath "$1"); OUT=$(realpath -m "$2"); shift 2
IMAGE=${IMAGE:-decision-model:latest}
MOUNT=${MOUNT:-$(cd "$REPO/../.." && pwd)}   # must contain the repository and the models
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
DATA=${DECIDER_SWIFT_DATA:-$REPO/data/jeff_swift}
GLOBAL_BATCH=192                                   # questions per optimizer step
PER_DEVICE=${PER_DEVICE:-6}
ACCUM=$(( (GLOBAL_BATCH + NGPU * PER_DEVICE - 1) / (NGPU * PER_DEVICE) ))
[[ -f "$DATA/train.jsonl" && -f "$DATA/val.jsonl" ]] || { echo "no converted data in $DATA (run scripts/jeff_to_swift.py)" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 \
    || { echo "image $IMAGE not found; build it with: scripts/fetch_ms_swift.sh && docker build -f docker/Dockerfile -t $IMAGE ms-swift" >&2; exit 1; }
mkdir -p "$OUT"
REPORT=(--report_to tensorboard); WANDB_ARGS=()
if [[ "${WANDB:-1}" != 0 ]] && { [[ -n "${WANDB_API_KEY:-}" ]] || grep -qs "machine api.wandb.ai" "$HOME/.netrc"; }; then
    REPORT=(--report_to tensorboard wandb)
    WANDB_ARGS=(-e WANDB_PROJECT="${WANDB_PROJECT:-decider}" -e WANDB_NAME="${WANDB_NAME:-$(basename "$OUT")}")
    [[ -n "${WANDB_ENTITY:-}" ]] && WANDB_ARGS+=(-e WANDB_ENTITY="$WANDB_ENTITY")
    [[ -n "${WANDB_API_KEY:-}" ]] && WANDB_ARGS+=(-e WANDB_API_KEY)
    [[ -f "$HOME/.netrc" ]] && WANDB_ARGS+=(-v "$HOME/.netrc:/root/.netrc:ro")
    echo "W&B: project ${WANDB_PROJECT:-decider}, run ${WANDB_NAME:-$(basename "$OUT")}"
fi
echo "model $MODEL -> $OUT; $NGPU GPUs x $PER_DEVICE questions x $ACCUM accumulation = $(( NGPU * PER_DEVICE * ACCUM )) questions/step"

docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$MOUNT:$MOUNT" -w "$REPO" -e NPROC_PER_NODE="$NGPU" -e DECIDER_SWIFT_DATA="$DATA" -e USE_HF=1 \
    -e SWIFT_DECISION_HEAD="${SWIFT_DECISION_HEAD:-letter}" ${SWIFT_HEAD_LR:+-e SWIFT_HEAD_LR="$SWIFT_HEAD_LR"} \
    -e HF_HOME="${HF_HOME:-$MOUNT/hf_cache}" "${WANDB_ARGS[@]}" "$IMAGE" \
    swift sft \
        --model "$MODEL" --model_type generic_decision --task_type decision \
        --external_plugins "$REPO/scripts/swift_decider_plugin.py" \
        --dataset decider_train --val_dataset decider_val \
        --loss_type distill_rps \
        --tuner_type lora --lora_rank 32 --lora_alpha 64 --lora_dropout 0 --target_modules all-linear \
        --torch_dtype bfloat16 --gradient_checkpointing true \
        --per_device_train_batch_size "$PER_DEVICE" --per_device_eval_batch_size "$PER_DEVICE" \
        --gradient_accumulation_steps "$ACCUM" \
        --max_steps 400 --learning_rate 1e-4 --weight_decay 0 --max_grad_norm 1.0 \
        --lr_scheduler_type warmup_stable_decay --warmup_steps 250 \
        --lr_scheduler_kwargs '{"num_decay_steps": 100, "decay_type": "cosine"}' \
        --max_length 8192 --truncation_strategy delete \
        --eval_steps 100 --save_steps 100 --save_total_limit 5 --logging_steps 10 \
        --dataset_num_proc 16 --dataloader_num_workers 4 --seed 0 \
        "${REPORT[@]}" --output_dir "$OUT" "$@" 2>&1 | tee -a "$OUT/train.log"

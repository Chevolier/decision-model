#!/usr/bin/env bash
# Train on Jeff's data (DecisionBank-260k, validation on the 3,884-row stand-in) and evaluate checkpoints on Jeff's
# evaluation sets, without and with per-type temperatures fitted on val.
#
#   PER_DEVICE=12 scripts/run_jeff_experiment.sh /path/to/Qwen3.5-9B jeff_qwen35_9b_chat [more swift sft arguments]
#
# Training: scripts/train_swift_decision.sh with data/jeff_swift, the chat template, 800 steps of 192 questions,
# warm-up to step 500, constant to 600, cosine to zero at 800 (the 400-step schedule stretched, as in Exp6). A
# checkpoint every 100 steps, all kept, each with its optimizer, scheduler and RNG state, so a run resumes with
# RESUME=checkpoints/<name>/v0-<date>/checkpoint-<n>. Evaluation: scripts/eval_decision_suite.sh on EVAL_STEPS (default
# "400 800") into outputs/jeff_eval/<name>/checkpoint-<n>/. SKIP_TRAIN=1 only evaluates. With W&B credentials in
# ~/.netrc, training logs to the run <name> and each evaluation to <name>-eval (scripts/log_eval_wandb.py).
# JEFF_SWIFT_DATA trains on another converted set (e.g. data/jeff_swift_hard from scripts/make_label_variants.py);
# evaluation always uses data/jeff_swift.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
MODEL=$(realpath "$1"); NAME=$2; shift 2
TEMPLATE=${TEMPLATE:-generic_decision_chat}
OUT=checkpoints/$NAME
if [[ -z "${SKIP_TRAIN:-}" ]]; then
    DECIDER_SWIFT_DATA=${JEFF_SWIFT_DATA:-$REPO/data/jeff_swift} scripts/train_swift_decision.sh "$MODEL" "$OUT" --template "$TEMPLATE" \
        --max_steps 800 --warmup_steps 500 --lr_scheduler_kwargs '{"num_decay_steps": 200, "decay_type": "cosine"}' \
        --eval_steps 100 --save_steps 100 --save_total_limit 100 --save_only_model false \
        ${RESUME:+--resume_from_checkpoint "$RESUME"} "$@"
fi
mkdir -p "outputs/jeff_eval/$NAME"
for step in ${EVAL_STEPS:-400 800}; do
    CK=$(ls -d "$OUT"/v*-*/checkpoint-"$step" 2>/dev/null | sort | tail -1)   # a resumed run may write a new v*-* folder
    [[ -d "$CK" ]] || { echo "no checkpoint-$step in $OUT" >&2; exit 1; }
    scripts/eval_decision_suite.sh --model "$MODEL" --adapters "$CK" --template "$TEMPLATE" \
        --out "outputs/jeff_eval/$NAME/checkpoint-$step" --batch-size "${EVAL_BATCH:-16}" \
        2>&1 | tee "outputs/jeff_eval/$NAME/checkpoint-$step.log"
    if [[ "${WANDB:-1}" != 0 && -f "$HOME/.netrc" ]] && grep -qs "machine api.wandb.ai" "$HOME/.netrc"; then
        docker run --rm -v "${MOUNT:-/home/ec2-user/SageMaker/efs}:${MOUNT:-/home/ec2-user/SageMaker/efs}" -w "$REPO" \
            -v "$HOME/.netrc:/root/.netrc:ro" -e WANDB_PROJECT="${WANDB_PROJECT:-decider}" \
            ${WANDB_ENTITY:+-e WANDB_ENTITY="$WANDB_ENTITY"} "${IMAGE:-strands-decider:latest}" \
            python -I scripts/log_eval_wandb.py --report "outputs/jeff_eval/$NAME/checkpoint-$step/report.json" \
                --name "$NAME" --step "$step" || echo "W&B logging of checkpoint-$step failed" >&2
    fi
done

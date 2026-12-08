# Training with the vendored ms-swift

This guide trains a Jev-style decision model (letter readout over up to 26 options, LoRA rank 32, data parallel over every GPU of one host) on decider's mixture, then evaluates it. Data preparation is in [data.md](data.md), evaluation in [evaluation.md](evaluation.md), and the prompt, readout and ms-swift changes in [model.md](model.md).

```
decider mixture ──► data/decider/swift/*.jsonl ──► swift sft (8 GPUs, LoRA r32) ──► checkpoint (LoRA + scoring head + temperatures)
                                                                                       └─► OpenDecisions / held-out tasks
```

## Environment

**Hardware.** One host with 8 NVIDIA GPUs of 80 GB or more (H100 / H200), the NVIDIA driver, Docker and the NVIDIA Container Toolkit. The data build ([data.md](data.md)) needs only a CPU and internet access.

**Paths.** The commands assume the shared EFS at `/home/ec2-user/SageMaker/efs`, with the repository at `$REPO=/home/ec2-user/SageMaker/efs/Projects/Strands-Decider` and the model at `/home/ec2-user/SageMaker/efs/Models/Qwen3.5-9B`. Change `MOUNT=...` for another root.

### Code

Both dependencies are vendored, so nothing needs to be cloned or patched:

- **`ms-swift/`** is upstream [modelscope/ms-swift](https://github.com/modelscope/ms-swift) at commit `5c7f3ae` with our decision-model changes applied ([model.md](model.md#what-was-changed-in-ms-swift)).
- **`decider/`** is [Mapika/decider](https://github.com/Mapika/decider) 1.10.0 (Apache-2.0), without its `media/` GIFs. It provides the data builders, the teacher data and the Jev mapping used by `decision_records/`.

### Docker image (recommended)

One image for training and evaluation: the verl image + transformers 5.17 + the vendored ms-swift + flash-linear-attention.

```bash
docker build -f docker/Dockerfile -t strands-decider:latest ms-swift    # rebuild after editing ms-swift
docker run --rm --gpus all strands-decider:latest python -c "import swift, transformers, fla; print(swift.__version__, transformers.__version__)"
```

### Or a conda environment

This is the environment used for the CPU smoke tests below.

```bash
conda create -y -p $MOUNT/envs/decider python=3.12
PY=$MOUNT/envs/decider/bin/python
$PY -m pip install torch torchvision                     # GPU build; CPU: --index-url https://download.pytorch.org/whl/cpu
$PY -m pip install "transformers==5.17.0" -e ./ms-swift datasets peft accelerate scikit-learn pytest
$PY -m pip install flash-linear-attention               # GPU only: fast Gated DeltaNet kernels for Qwen3.5
```

Without `flash-linear-attention`, transformers prints "`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation". That is correct but much slower. `causal_conv1d` is optional.

## Training (8 GPUs, LoRA r32)

```bash
scripts/train_swift_decision.sh /home/ec2-user/SageMaker/efs/Models/Qwen3.5-9B checkpoints/qwen35_9b_decision_lora32
```

The launcher runs `swift sft` in `strands-decider:latest`. ms-swift starts `torchrun` with `NPROC_PER_NODE` = the number of GPUs (DDP). The recipe follows *Releasing the Inner Jev*:

| Setting | Value |
|---|---|
| Model | `--model_type generic_decision --task_type decision` (letter readout, A–Z) |
| Data | `--dataset decider_train --val_dataset decider_val` (plugin `scripts/swift_decider_plugin.py`) |
| Loss | `--loss_type distill_rps`: cross-entropy over each question's options against its target distribution, + 0.5 × RPS on score questions |
| LoRA | rank 32, alpha 64, dropout 0, `--target_modules all-linear`. For Qwen3.5 this means q/k/v/o, gate/up/down and the Gated DeltaNet projections `in_proj_qkv/z/a/b`, `out_proj`; it does **not** include `lm_head`. The 54 letter biases train jointly |
| Batch | 6 questions × 8 GPUs × 4 accumulation = **192 questions per step** (`PER_DEVICE=3` doubles the accumulation for 80 GB GPUs) |
| Steps and schedule | `--max_steps 400`, lr 1e-4, `warmup_stable_decay`: warm-up to step 250, constant to 300, cosine to 0 at 400 |
| Length | `--max_length 8192 --truncation_strategy delete` |
| Precision | bf16 weights, gradient checkpointing |
| Evaluation and saving | validation every 100 steps; checkpoints every 100 steps (`--save_total_limit 5`) |
| Temperatures | ms-swift's `temperature_calibration` callback fits a global and a per-kind temperature on `decider_val` after training (2-fold cross-validated report) and writes them to `scoring_head.json`. The global, choice and yes/no temperatures minimise the Brier score; the score temperature minimises the ranked probability score (`SWIFT_CALIBRATION_SCORE_LOSS=rps`, the default; Exp1–Exp5 were trained before this default and refitted with `scripts/refit_temperature.py`) |

**Weights & Biases.** The launcher adds `--report_to wandb` when W&B credentials exist (`WANDB_API_KEY`, or an `api.wandb.ai` entry in `~/.netrc`, which is mounted read-only into the container). It logs to project `decider` (`WANDB_PROJECT`), run name = the output folder (`WANDB_NAME`), and the key's default entity unless `WANDB_ENTITY` is set. `WANDB=0` turns it off.

Any extra argument goes to `swift sft` and overrides the defaults, for example `--max_steps 800`, `--learning_rate 5e-5` or `--lora_rank 64`. `NGPU=4` uses 4 GPUs (the accumulation is recomputed to keep 192 questions per step).

**Outputs** (`checkpoints/qwen35_9b_decision_lora32/v0-<date>/`):
- `checkpoint-100` … `checkpoint-400`, each with:
  - `adapter_model.safetensors`, `adapter_config.json` (LoRA);
  - `scoring_head.safetensors` (the letter biases);
  - `scoring_head.json` (letter ids, ranges and the fitted temperatures, in the last checkpoint);
- `logging.jsonl` (loss, accuracy, lr, eval_loss, eval_acc), `args.json`, and `train.log` in the output folder.

The end of the log shows the calibration, for example (format from the CPU smoke test):

```
temperature_calibration: base metrics (pre-training, n=...): accuracy=..., ece=..., brier=..., nll=...
temperature_calibration done (loss=brier, head_T=...): noul: T=... ; choice: T=... ; score: T=...
temperature_calibration: base (pre-training) vs tuned (out-of-fold): accuracy a -> b, ece c -> d, ...
```

**Memory and time** (measured on 8× B200, 183 GB each, 400 steps × 192 questions):

| Model | Questions per GPU × accumulation | Time | Peak GPU memory |
|---|---|---:|---:|
| Qwen3.5-2B | 12 × 2 | 34 min | 155 GiB |
| Qwen3.5-9B | 12 × 2 | 1 h 23 min | about 166 GB |
| Gemma-4-31B-it | 4 × 6 | 3 h 10 min | 165 GiB |

These runs predate the last-token readout ([model.md](model.md#what-was-changed-in-ms-swift)). Their memory was dominated by full-vocabulary logits at every position (248k columns for Qwen3.5, 262k for Gemma 4) and every layer's hidden states, not by the weights (4–62 GB). The head now computes logits only at the readout positions, so larger `PER_DEVICE` values should fit; they have not been re-measured yet. On smaller GPUs lower `PER_DEVICE`; the launcher recomputes the accumulation to keep 192 questions per step.

### CPU smoke test

The same flags, scaled down, on Qwen3.5-0.8B:

```bash
DECIDER_SWIFT_DATA=/tmp/swift_smoke USE_HF=1 CUDA_VISIBLE_DEVICES="" swift sft \
  --model $MOUNT/Models/Qwen3.5-0.8B --model_type generic_decision --task_type decision \
  --external_plugins scripts/swift_decider_plugin.py --dataset decider_train#64 --val_dataset decider_val#48 \
  --loss_type distill_rps --tuner_type lora --lora_rank 32 --lora_alpha 64 --target_modules all-linear \
  --torch_dtype float32 --per_device_train_batch_size 4 --gradient_accumulation_steps 2 --max_steps 6 \
  --learning_rate 1e-4 --lr_scheduler_type warmup_stable_decay --warmup_steps 2 \
  --lr_scheduler_kwargs '{"num_decay_steps": 2, "decay_type": "cosine"}' --max_length 1024 \
  --eval_steps 6 --save_steps 6 --output_dir /tmp/swift_smoke/out
```

What it confirmed:
- The data loaded and fanned out to 2,334 question rows; the letter prompts rendered as shown above.
- The learning rate followed warm-up, hold and decay.
- Validation accuracy went from 0.19 to 0.65.
- The temperature fit ran, and `scoring_head.json` was written into the checkpoint.
- `swift infer --metric acc` and the OpenDecisions predictor loaded the checkpoint.

The smoke data came from decider's teacher-written questions, before the full mixture was ready.

## Everything in one command

`scripts/run_experiment.sh MODEL NAME [swift sft arguments]` trains with the launcher and then evaluates the trained checkpoint and the zero-shot base model on OpenDecisions and on decider's held-out tasks. It writes a summary to `outputs/experiments/NAME.txt`. For example:

```bash
PER_DEVICE=12 scripts/run_experiment.sh $MOUNT/Models/Qwen3.5-2B qwen35_2b_decision_lora32
PER_DEVICE=4 scripts/run_experiment.sh $MOUNT/Models/gemma-4-31B-it gemma4_31b_decision_lora32 \
    --target_regex "^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
```

Gemma 4 loads with its vision tower, so restrict LoRA to the language model with `--target_regex`. Otherwise `all-linear` would also adapt vision modules that never run on text. Add `TEMPLATE=generic_decision_chat` to train and evaluate with the chat-template prompt.

## Notes and limits

- **26 options at most** for every kind (A–Z). Wider label sets are subsampled in the training data, and requests with more than 26 options are refused at inference.
- **The prompt template is part of the model.** A model trained with `generic_decision` (bare) or `generic_decision_chat` must be evaluated with the same template (`--template`); see [model.md](model.md#prompt-templates).
- **Hard labels.** decider's labels are one-hot, except where its teachers wrote soft labels. To add soft targets (the four annotator-vote sets, teacher distillation), give a question `"gold"` as a full distribution over its options. `distill_rps` already treats targets as distributions.

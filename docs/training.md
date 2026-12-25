# Training on an 8-GPU host

Training and evaluation on one host with 8 NVIDIA GPUs (H100 / H200; measured on 8× H200 141 GB). The same recipe runs as a SageMaker training job: [sagemaker.md](sagemaker.md).

```
DecisionBank-260k ──jeff_to_swift.py──► data/jeff_swift/{train,val}.jsonl ──► swift sft (8 GPUs, LoRA r32)
    ──► checkpoint (LoRA + letter biases + temperatures) ──► eval_decision_suite.sh ──► report.md
```

## 1. Environment (once per host)

```bash
scripts/fetch_ms_swift.sh                                               # ms-swift 5c7f3ae + patches/ -> ms-swift/
docker build -f docker/Dockerfile -t decision-model:latest ms-swift      # rebuild after any change in ms-swift/
scripts/fetch_jeff_data.sh                                              # data/train, data/val, data/eval (1.9 GB)
python3 scripts/jeff_to_swift.py --out data/jeff_swift                  # ms-swift records: train, val, val_hard, eval/
```

- The image is the verl image plus transformers 5.17, flash-linear-attention and a copy of `ms-swift/`.
- Put OpenDecisions in `data/OpenDecisions/` (its `score.py` scores OpenDecisions and JevBench public).
- `MOUNT` is the directory the training container mounts; it must contain the repository and the base models (`$MOUNT/Models/`). It defaults to two levels above the repository.
- Weights & Biases is optional: an `api.wandb.ai` entry in `~/.netrc` turns it on (project `decider`), `WANDB=0` turns it off.

## 2. Train and evaluate

```bash
PER_DEVICE=8 EVAL_STEPS="400 800" scripts/run_jeff_experiment.sh $MOUNT/Models/Qwen3.5-9B jeff_qwen35_9b_chat --group_by_length true
```

`run_jeff_experiment.sh` trains with `scripts/train_swift_decision.sh`, then evaluates each step in `EVAL_STEPS` with `scripts/eval_decision_suite.sh` ([evaluation.md](evaluation.md)) into `outputs/jeff_eval/<name>/checkpoint-<n>/report.{md,json}`. Extra arguments go to `swift sft` and override the defaults.

| Variable | Meaning |
|---|---|
| `PER_DEVICE` | questions per GPU (Qwen3.5 2B/4B/9B: 8; Gemma-4-31B-it: 4); gradient accumulation keeps 192 per step |
| `EVAL_STEPS`, `EVAL_BATCH` | checkpoints to evaluate (default `400 800`), evaluation batch (default 16; 4 for Gemma-4-31B-it) |
| `SKIP_TRAIN=1`, `RESUME=<checkpoint>` | only evaluate; resume training from a checkpoint |
| `TEMPLATE` | prompt template, default `generic_decision_chat` ([model.md](model.md#prompt-templates)) |
| `SWIFT_DECISION_HEAD`, `SWIFT_HEAD_LR` | readout head and its own learning rate ([model.md](model.md#readout-heads)) |
| `IMAGE`, `NGPU`, `WANDB` | image tag, number of GPUs, W&B on/off |

### The recipe

| Setting | Value |
|---|---|
| Model | `--model_type generic_decision --task_type decision`: the letter readout over A–Z |
| Data | `--dataset decider_train --val_dataset decider_val` (registered by `scripts/swift_decider_plugin.py`), pointing at `data/jeff_swift` or at `JEFF_SWIFT_DATA` ([data.md](data.md)) |
| Loss | `distill_rps`: cross-entropy against each question's target distribution, + 0.5 × the ranked probability score on score questions ([evaluation.md](evaluation.md#training-loss)) |
| LoRA | rank 32, alpha 64, dropout 0, `all-linear` (not `lm_head`); the letter biases train jointly |
| Batch | 192 questions per step |
| Schedule | 800 steps, lr 1e-4, warm-up to 500, constant to 600, cosine to 0 at 800 |
| Length | `--max_length 8192 --truncation_strategy delete` |
| Precision | bf16, gradient checkpointing |
| Checkpoints | every 100 steps, all kept with optimizer state, in `checkpoints/<name>/v0-<date>/checkpoint-<n>` |
| Temperatures | after training, one per question type, fitted on val (Brier; RPS for score) and written into `scoring_head.json` ([evaluation.md](evaluation.md#temperature-cases)) |

### Gemma-4-31B-it (the runs behind the best results)

Gemma 4 loads with its vision tower, so LoRA is restricted to the language model. Jeff 1.1's schedule is 1500 steps, warm-up 250, constant, cosine over the last 100:

```bash
G31=$MOUNT/Models/gemma-4-31B-it
GEMMA_REGEX='^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
J11=(--max_steps 1500 --warmup_steps 250 --lr_scheduler_kwargs '{"num_decay_steps": 100, "decay_type": "cosine"}'
     --learning_rate 2e-5 --target_regex "$GEMMA_REGEX" --group_by_length true)

# the best checkpoint: cross-entropy only (no RPS term), evaluated at step 800
PER_DEVICE=4 EVAL_BATCH=4 EVAL_STEPS="400 800 1200 1500" \
    scripts/run_jeff_experiment.sh $G31 jeff_gemma4_31b_j11_ce "${J11[@]}" --loss_type scoring
# the main recipe (distill_rps), three seeds
for seed in 0 1 2; do
    PER_DEVICE=4 EVAL_BATCH=4 EVAL_STEPS=1500 scripts/run_jeff_experiment.sh $G31 jeff_gemma4_31b_j11_s$seed "${J11[@]}" --seed $seed
done
```

A run takes about 5.5 hours on 8× H200, evaluation included. `scripts/soup_lora.py` averages the LoRA updates of several runs exactly (it concatenates the adapters); the three-seed soup did not beat the best seed.

For Qwen3.5 (2B, 4B, 9B) the 1500-step schedule is `--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}'` at lr 1e-4.

## 3. Outputs, time and memory

Each checkpoint holds `adapter_model.safetensors` and `adapter_config.json` (LoRA), `scoring_head.safetensors` (the letter biases) and `scoring_head.json` (letter ids, head type and, in the last checkpoint, the fitted temperatures). The run folder also has `logging.jsonl`, `args.json` and `train.log`.

| Model | Questions per GPU | Time per step (8× H200) |
|---|---:|---:|
| Qwen3.5-2B | 8 | 2.5 s |
| Qwen3.5-9B | 8 | 4.1 s |
| Gemma-4-31B-it | 4 | 9.5 s |

Logits are computed only at the readout position (`logits_to_keep`), so the 262k-column vocabulary does not dominate memory; weights and activations do.

## Notes

- **The prompt template is part of the model** ([model.md](model.md#prompt-templates)).
- **26 options at most** (A–Z). Wider training questions are subsampled; wider evaluation questions are answered in groups ([evaluation.md](evaluation.md#the-evaluation-suite)).
- **Container output is owned by root.** Copy checkpoints between hosts with `sudo rsync`.
- **Do not edit a bash script while a run executes it** (`run_jeff_experiment.sh`, `train_swift_decision.sh`, `eval_decision_suite.sh`): bash reads scripts as it runs them. Python scripts are safe to edit.

# Experiments on Jeff's data: how to run them by hand

Every experiment of 2026-10-29 to 2026-10-31 trains on DecisionBank-260k ([jeff_data.md](jeff_data.md)) with the chat prompt `generic_decision_chat`, LoRA r32 and 192 questions per step, then evaluates checkpoints on Jeff's evaluation sets. The queue scripts (`scripts/queue_*.sh`, last section) only chain the commands below with retries; each experiment can be run on its own.

Paths below assume the repository at `$REPO` on a shared file system mounted at `MOUNT=/home/ec2-user/SageMaker/efs`, and the base models in `$MOUNT/Models/`. All commands run on one 8-GPU host (H200 141 GB measured).

## 1. Once per host

```bash
cd $REPO
docker build -f docker/Dockerfile -t strands-decider:latest ms-swift    # rebuild after any change in ms-swift/
scripts/fetch_jeff_data.sh                                              # data/train, data/val, data/eval (about 1.9 GB)
python3 scripts/make_hard_calibration.py --bank data/train/DecisionBank/data/DecisionBank-625k \
    --val data/val/DecisionBank-heldout/val.jsonl --out data/val/DecisionBank-hard   # optional: the 3,000-row hard set
python3 scripts/jeff_to_swift.py --out data/jeff_swift                  # ms-swift records: train, val, val_hard, eval/
python3 scripts/make_decider_calibration.py   # data/jeff_swift/extra/decider_heldout_rest.jsonl: calibration set for decider_temperature
```

- Put OpenDecisions in `data/OpenDecisions/` (its `score.py` scores OpenDecisions and JevBench public).
- W&B (optional): an `api.wandb.ai` entry in `~/.netrc` turns logging on (project `decider`; `WANDB=0` turns it off). Training logs to the run `<name>`, each evaluation to `<name>-eval` with the step on the x-axis.
- The image holds a copy of `ms-swift/`, so rebuild it after changing ms-swift. To keep a running queue on the old code, build under a new tag and pass `IMAGE=<tag>` to the new runs.

## 2. One experiment: train, then evaluate checkpoints

```bash
PER_DEVICE=8 EVAL_STEPS="400 800" scripts/run_jeff_experiment.sh $MOUNT/Models/Qwen3.5-9B jeff_qwen35_9b_chat
```

- **Training** (`scripts/train_swift_decision.sh`): 800 steps by default (warm-up to 500, constant to 600, cosine to 0 at 800), lr 1e-4, loss `distill_rps`. A checkpoint every 100 steps, all kept with optimizer, scheduler and RNG state, in `checkpoints/<name>/v0-<date>/checkpoint-<n>`. Extra arguments go to `swift sft` and override the defaults.
- **Evaluation** (`scripts/eval_decision_suite.sh`) of each step in `EVAL_STEPS` into `outputs/jeff_eval/<name>/checkpoint-<n>/report.{md,json}` (section 3).
- **Environment:**

| Variable | Meaning |
|---|---|
| `PER_DEVICE` | questions per GPU; the accumulation keeps 192 per step. Qwen3.5-2B/9B: 8; Gemma-4-31B-it: 4 (with `--group_by_length true`) |
| `EVAL_STEPS`, `EVAL_BATCH` | checkpoints to evaluate (default `400 800`) and the evaluation batch (default 16; use 4 for Gemma-4-31B-it) |
| `SKIP_TRAIN=1` | only evaluate |
| `RESUME=<checkpoint dir>` | resume training from that checkpoint |
| `TEMPLATE` | default `generic_decision_chat` |
| `SWIFT_DECISION_HEAD`, `SWIFT_HEAD_LR` | the readout head and its own learning rate (section 4.5) |
| `IMAGE`, `NGPU`, `WANDB` | image tag, number of GPUs, W&B on/off |

Batch sizes measured on 8× H200 with `--group_by_length true`: Qwen3.5-2B 8/GPU 2.5 s/step, Qwen3.5-9B 8/GPU 4.1 s/step, Gemma-4-31B-it 4/GPU 9.5 s/step. `scripts/smoke_batch_size.sh` measures them for a new model.

## 3. Evaluate any checkpoint

```bash
scripts/eval_decision_suite.sh --model $MOUNT/Models/Qwen3.5-9B --adapters checkpoints/<run>/v0-<date>/checkpoint-1500 \
    --template generic_decision_chat --out outputs/jeff_eval/<run>/checkpoint-1500 --batch-size 16
scripts/eval_decision_suite.sh --model $MOUNT/Models/Qwen3.5-9B --template generic_decision_chat \
    --out outputs/jeff_eval/<run>/zeroshot                              # no adapter: the zero-shot base model
```

One container per GPU predicts its shard of every set (`scripts/predict_decision_sets.py`): val, val_hard and `data/jeff_swift/extra/*.jsonl` when they exist, and every `data/jeff_swift/eval/*.jsonl`. `scripts/score_decision_sets.py` then writes the report. The head type is read from the adapter's `scoring_head.json`, so no head variable is needed here.

Each report scores every set under these temperature cases, all from the same saved predictions:

| Case | Temperatures |
|---|---|
| `no_temperature` | T = 1 |
| `val_temperature` | one T per question type fitted on the 3,884 val questions (Brier for choice and yes/no, RPS for score) |
| `hard_temperature` | `val_temperature` with the choice T refitted by NLL on val's 192 hard-tier choice questions. OpenDecisions scores choice calibration on its hard tier only, and the trained models are overconfident there |
| `hard_set_temperature` | the same refit on the 3,000-row `val_hard` set, when it was predicted; for comparison only, as it does not help (the trained models get about 95% of it right) |
| `decider_temperature` | the same refit on decider's unused held-out rows (`extra/decider_heldout_rest.jsonl`, 3,300 choice questions), when they were predicted. **The best case**: trained models are overconfident there as on OpenDecisions' hard tier (Gemma-4-31B-it seed 2: OpenDecisions 88.00 with `hard_temperature`, 88.67 with this) |

To rescore saved predictions after a scorer change, without the GPU:

```bash
d=outputs/jeff_eval/<run>/checkpoint-1500; cp $d/report.json $d/report.prev.json
docker run --rm -v $MOUNT:$MOUNT -w $REPO strands-decider:latest \
    python -I scripts/score_decision_sets.py --pred-dir $d/preds --served-from $d/report.prev.json --out $d
docker run --rm -v $MOUNT:$MOUNT -w $REPO -v $HOME/.netrc:/root/.netrc:ro strands-decider:latest \
    python -I scripts/log_eval_wandb.py --report $d/report.json --name <run> --step 1500     # step 0 = zero-shot
```

`scripts/calibration_experiments.py` compares choice-temperature variants (global, per option count, per input length, entropy- or confidence-dependent) fitted on several calibration pools, scored on OpenDecisions and JevBench (CPU, from saved predictions; pass `--extra-preds` for predictions of `extra/` sets made separately). `scripts/compare_temperature_fits.py` compares temperature objectives (Brier/RPS, NLL with T ≥ 1, global NLL) on saved predictions.

## 4. The experiments

The Gemma LoRA target and the 1500-step schedule used below:

```bash
Q9=$MOUNT/Models/Qwen3.5-9B; G31=$MOUNT/Models/gemma-4-31B-it
GEMMA_REGEX='^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
S1500=(--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}' --group_by_length true)
```

### 4.1 800 steps (Qwen3.5-9B, Gemma-4-31B-it)

```bash
PER_DEVICE=8 scripts/run_jeff_experiment.sh $Q9 jeff_qwen35_9b_chat --group_by_length true
PER_DEVICE=4 EVAL_BATCH=4 scripts/run_jeff_experiment.sh $G31 jeff_gemma4_31b_chat \
    --learning_rate 2e-5 --target_regex "$GEMMA_REGEX" --group_by_length true
```

### 4.2 1500 steps from scratch (Qwen3.5-2B, Qwen3.5-9B)

```bash
PER_DEVICE=8 EVAL_STEPS="400 800 1000 1200 1500" scripts/run_jeff_experiment.sh $MOUNT/Models/Qwen3.5-2B jeff_qwen35_2b_chat "${S1500[@]}"
PER_DEVICE=8 EVAL_STEPS="400 800 1000 1200 1500" scripts/run_jeff_experiment.sh $Q9 jeff_qwen35_9b_chat_1500 "${S1500[@]}"
```

Resuming a finished 800-step run to 1500 (`RESUME=checkpoints/<run>/v0-<date>/checkpoint-800` with `"${S1500[@]}"`) re-warms the learning rate. It also loads the step-800 checkpoint's fitted temperatures, so training continues with T ≠ 1. It did worse on JevBench than training 1500 steps from scratch; prefer the final schedule from the start.

### 4.3 RPS ablation (cross-entropy only)

The same as `jeff_qwen35_9b_chat_1500`, without the RPS term on score questions:

```bash
PER_DEVICE=8 EVAL_STEPS="800 1200 1500" scripts/run_jeff_experiment.sh $Q9 jeff_qwen35_9b_chat_1500_ce "${S1500[@]}" --loss_type scoring
```

### 4.4 Gemma-4-31B-it on Jeff 1.1's schedule, 3 seeds, soup

1500 steps, warm-up 250, constant, cosine over the last 100:

```bash
J11=(--max_steps 1500 --warmup_steps 250 --lr_scheduler_kwargs '{"num_decay_steps": 100, "decay_type": "cosine"}'
     --learning_rate 2e-5 --target_regex "$GEMMA_REGEX" --group_by_length true)
for seed in 0 1 2; do
    PER_DEVICE=4 EVAL_BATCH=4 EVAL_STEPS=1500 scripts/run_jeff_experiment.sh $G31 jeff_gemma4_31b_j11_s$seed "${J11[@]}" --seed $seed
done
docker run --rm -v $MOUNT:$MOUNT -w $REPO strands-decider:latest python -I scripts/soup_lora.py \
    --checkpoints checkpoints/jeff_gemma4_31b_j11_s{0,1,2}/v0-*/checkpoint-1500 --out checkpoints/jeff_gemma4_31b_j11_soup/soup-1500
scripts/eval_decision_suite.sh --model $G31 --adapters checkpoints/jeff_gemma4_31b_j11_soup/soup-1500 \
    --template generic_decision_chat --out outputs/jeff_eval/jeff_gemma4_31b_j11_soup/checkpoint-1500 --batch-size 4
```

- **About 5.5 h per seed** with evaluation. Seeds can run on different hosts; copy the step-1500 checkpoints to one place for the soup.
- **The soup concatenates the LoRA adapters** (rank 3 × 32, alpha × 3). Its update B·A is exactly the mean of the three seeds' updates. The letter biases are averaged; the temperatures are reset to 1, so use the report's `val_temperature` / `hard_temperature` cases.

### 4.5 Readout head comparison (Qwen3.5-9B)

The same run as `jeff_qwen35_9b_chat_1500` with another head ([model.md](model.md#readout-heads)):

```bash
SWIFT_DECISION_HEAD=jeff PER_DEVICE=8 EVAL_STEPS="400 800 1200 1500" \
    scripts/run_jeff_experiment.sh $Q9 jeff_qwen35_9b_chat_1500_jeffhead "${S1500[@]}"
SWIFT_DECISION_HEAD=pointer SWIFT_HEAD_LR=1e-3 PER_DEVICE=8 EVAL_STEPS="400 800 1200 1500" \
    scripts/run_jeff_experiment.sh $Q9 jeff_qwen35_9b_chat_1500_pointer "${S1500[@]}"
SWIFT_DECISION_HEAD=letter_nobias PER_DEVICE=8 EVAL_STEPS="400 800 1200 1500" \
    scripts/run_jeff_experiment.sh $Q9 jeff_qwen35_9b_chat_1500_nobias "${S1500[@]}"
```

About 2.5 h each with the four evaluations. Unit tests for the heads: `docker run --rm -v $PWD:$PWD -w $PWD -e PYTHONPATH=$PWD/tests strands-decider:latest python -m pytest -q tests`.

## 5. Results (OpenDecisions Capability, no T / val T / hard T)

| Run | Step | OpenDecisions | JevBench public (no T / val T) |
|---|---:|---|---|
| Qwen3.5-2B, 1500 steps | 1200 | 67.04 / 66.15 / 69.11 | 70.23 / 68.58 |
| Qwen3.5-4B, 1500 steps (decider T: 78.36) | 1500 | 76.19 / 77.28 / 77.39 | 76.85 / 77.14 |
| Qwen3.5-9B, 1500 steps from scratch | 1500 | 79.23 / 79.84 / 80.58 | 77.35 / 75.16 |
| Qwen3.5-9B, CE only (no RPS) | 1500 | 78.10 / 78.82 / 79.48 | 71.20 / 72.82 |
| Qwen3.5-9B, Jeff head | 1500 | 78.00 / 79.15 / 79.73 | 69.15 / 70.35 |
| Qwen3.5-9B, pointer head | 1500 | 78.75 / 79.55 / 80.25 | 75.87 / 73.83 |
| Qwen3.5-9B, letter head without biases | 1500 | 77.12 / 78.11 / 79.02 | 71.48 / 71.65 |
| Gemma-4-31B-it, 800 steps | 800 | 87.36 / 87.41 / 87.65 | 83.41 / 83.40 |
| Gemma-4-31B-it, Jeff 1.1 schedule, seeds 0 / 1 / 2 (hard T) | 1500 | 86.69 / 87.63 / 88.00 | 81.61 / 82.22 / 81.68 (no T) |
| Gemma-4-31B-it, seed 2, `decider_temperature` | 1500 | **88.67** | 82.36 |
| Gemma-4-31B-it, soup of the 3 seeds | 1500 | 87.13 / 87.30 / 87.79 | 81.38 / 81.00 |
| Gemma-4-31B-it ablations, seed 0 (`decider_temperature`): no bias / no RPS / Jeff head / pointer head | 1500 | 88.32 / 87.21 / 87.82 / 87.81 (baseline seeds 87.18–88.67) | 80.66 / 80.11 / 80.76 / 78.74 (no T) |

For reference: Jeff-1.1-Large 89.0, Jeff-1.0-Large 85.1, Jev 1.13 80.1. Run-to-run noise is about 1–2 OpenDecisions points: the three Gemma seeds spread 1.3, and the bias-free 9B run is within 1.7 of the baseline although its biases are the only change and stay below 0.006.

### 4.6 Qwen3.5-4B, and the 16-slot letter head

```bash
scripts/queue_qwen35_4b.sh                    # jeff_qwen35_4b_chat_1500: the 2B / 9B recipe on Qwen3.5-4B
SWIFT_DECISION_HEAD=letter16 NAME=jeff_qwen35_4b_chat_1500_letter16 IMAGE=strands-decider:heads16 scripts/queue_qwen35_4b.sh
```

The second run limits the letter head to A–P as Jeff's; no training, OpenDecisions or JevBench question has more than 16 options, so only decider's 17–26-option held-out tasks are answered in groups. Result: the two runs are bit-identical through step 1300, diverge around the epoch boundary (step 1,362), and end within noise (OpenDecisions with `decider_temperature` 78.36 with 26 slots, 77.90 with 16).

### 4.7 Released strands-decider models on every set

```bash
OUT=outputs/strands_decider_eval/strands-decider-2B-qwen3.5-v1-2610/all_sets
for g in 0 1 2 3 4 5 6 7; do   # one container per GPU; the strands-decider source (src/) on PYTHONPATH
    docker run -d --gpus device=$g -v $MOUNT:$MOUNT -w $REPO -e HF_HOME=$MOUNT/hf_cache -e PYTHONPATH=$MOUNT/Softwares/strands-decider/src \
        strands-decider:latest python scripts/predict_strands_decider_sets.py --checkpoint $MOUNT/Models/strands-decider-2B-qwen3.5-v1-2610 \
        --sets data/jeff_swift/val.jsonl data/jeff_swift/eval/*.jsonl --out-dir $OUT/preds --shard $g --num-shards 8
done   # then, once all have finished: score as served (their own temperature, so served T = 1 here)
echo '{"checkpoint": "strands-decider-2B (served)", "served_temperatures": {"noul": 1, "choice": 1, "score": 1}}' > $OUT/served.json
docker run --rm -v $MOUNT:$MOUNT -w $REPO strands-decider:latest python -I scripts/score_decision_sets.py --pred-dir $OUT/preds --served-from $OUT/served.json --out $OUT
```

## 6. Queues and multiple hosts

| Script | What it ran |
|---|---|
| `scripts/queue_jeff.sh` | batch-size smoke tests, a pipeline test, then the 800-step runs (4.1) |
| `scripts/queue_jeff_1500.sh` | the 1500-step runs and resumes (4.2) |
| `scripts/queue_rps_soup.sh` | the RPS ablation (4.3), the Gemma seeds and the soup (4.4) |
| `scripts/queue_heads.sh` | the head comparison (4.5), image `strands-decider:heads`; it waits for `queue_rps_soup.sh` to finish |
| `scripts/queue_qwen35_4b.sh` | Qwen3.5-4B, 1500 steps; with `SWIFT_DECISION_HEAD=letter16`, the 16-slot variant |
| `scripts/queue_gemma_ablations.sh` | Gemma-4-31B-it on Jeff 1.1's schedule, seed 0: no letter biases, no RPS, Jeff's head, pointer head (heads at head learning rate 1e-3) |
| `scripts/queue_east.sh` | the rest of rounds 3–4 moved to a second host: Gemma seed 2, the soup once seed 1 is copied (`checkpoints/jeff_gemma4_31b_j11_s1/COPIED`), then `queue_heads.sh` |

Each stage is retried (`ATTEMPTS`, default 3); training resumes from the run's latest checkpoint, and evaluations already reported are skipped. Launch a queue detached, so that an ssh session can end:

```bash
(setsid nohup scripts/queue_rps_soup.sh > logs/$(date +%F)/queue_rps_soup.log 2>&1 < /dev/null &)
grep '^QUEUE' logs/$(date +%F)/queue_rps_soup.log        # stage lines; the last one is "QUEUE <time> done"
```

Practical notes:
- **Do not edit a bash script that a running queue executes** (the queue itself, `run_jeff_experiment.sh`, `train_swift_decision.sh`, `eval_decision_suite.sh`). Bash reads scripts while running them, so the running copy breaks. Python scripts are safe to edit.
- **Files written by the containers are owned by root** and some are not world-readable. Copy checkpoints between hosts with `sudo rsync` on a host.
- **NVIDIA driver after an automatic update:** an unattended upgrade can install a new kernel without the DKMS driver module and a fabric manager newer than the driver; the GPUs then vanish after a reboot. Fix: `sudo apt-get install linux-headers-$(uname -r)` (DKMS rebuilds the module), install the fabric manager matching the driver version (`apt-get download nvidia-fabricmanager=<driver version>-1ubuntu1 && sudo dpkg -i ...`), `sudo apt-mark hold nvidia-fabricmanager`, then `sudo modprobe nvidia && sudo systemctl restart nvidia-fabricmanager`.
- **A second host with its own file system** needs the code and `data/` (rsync, excluding `checkpoints/`, `outputs/` and `wandb/`), the base models, the image (`docker build`) and `~/.netrc`.

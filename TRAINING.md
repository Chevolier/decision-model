# Training a Qwen3.5-9B decision model with ms-swift

This guide trains **Qwen3.5-9B** into a Jev-style decision model on **decider's training mixture**:
- LoRA rank 32 with data-parallel training on every GPU of one host;
- ms-swift's `decision` task (`--model_type generic_decision`);
- a **letter readout for up to 26 options (A–Z)**.

It then evaluates the model on decider's held-out tasks and on OpenDecisions.

```
decider mixture ──► data/decider/swift/*.jsonl ──► swift sft (8 GPUs, LoRA r32) ──► checkpoint (LoRA + scoring head + temperatures)
                                                                                       └─► OpenDecisions / held-out tasks
```

## How the model decides

Each question is one prompt (ms-swift's bare decision layout). **Every option is written behind a letter**, for all three question types.

```
[kind] score
[state] On Oct 24, 2023, Sensor A-99 in the Cooling Unit logged a pressure of 450 psi (limit: 400 psi). ...
[question] Rate the urgency of the situation based on the pressure reading and pending action.
[options]
A) 0: Reading is normal; no immediate action required.
B) 1: Reading is slightly high; monitor over 24 hours.
C) 2: Reading exceeds limit; requires immediate review.
D) 3: Critical failure imminent; immediate shutdown needed.
E) 4: Catastrophic event already occurred.
[decision]:
```

The model makes one forward pass. At the last token, the head takes the log-probabilities of the letter tokens `A`, `B`, …, one per option. Each kind has its own trainable bias block, and the result is divided by the fitted temperature:

$$p = \mathrm{softmax}_{\text{options}}\big((\log P(\text{letter}) + b_{\text{kind}}) / T_{\text{kind}}\big)$$

| Kind | Options | Order |
|---|---|---|
| `choice` | 2–26 | as given (shuffled once per question in the training data) |
| `noul` (yes/no) | 2 | false first, then true (`A) no …`, `B) yes …`) |
| `score` | 2–26 levels | lowest first (`A) 0: …`, `B) 1: …`) |

### What was changed in ms-swift

We use ms-swift at commit `5c7f3ae` plus **`patches/ms-swift-letter-readout.patch`** (5 files, +38/−17 lines). It affects only `generic_decision`; the JEV, Clef and OmniJev models are unchanged.

| File | Change |
|---|---|
| `swift/model/decision_head.py` | `JevVerbalizerHead.from_tokenizer` (used only by `generic_decision`) reads letters for every kind, A–Z. Before, choice read `A`–`P`, noul read `false`/`true` and score read `0`–`5` |
| `swift/template/templates/decision.py` | `GenericDecisionTemplate` letters the options of every kind, not only choice |
| `swift/dataset/preprocessor/decision.py` | `GenericDecisionPreprocessor` keeps a record's own noul and score option texts. The canonical `false/true` and `0..5` are only the defaults when a record has none |
| `swift/model/models/decision.py` | `GenericDecisionLoader` always loads the tokenizer. Qwen3.5 checkpoints ship a multimodal processor, which `get_template` cannot use |
| `docs/source_en/BestPractices/Decision.md` | describes the letter readout |

Everything else lives in this repository, outside ms-swift:

| File | Role |
|---|---|
| `scripts/build_decider_data.sh` | builds decider's mixture (download and convert its ~95 public datasets) |
| `scripts/decider_to_swift.py`, `decision_model/swift_records.py` | convert it into ms-swift decision records |
| `scripts/swift_decider_plugin.py` | `--external_plugins` file that registers `decider_train`, `decider_val`, `decider_heldout` and `opendecisions` |
| `scripts/train_swift_decision.sh` | launches `swift sft` on every GPU, inside the training image |
| `scripts/predict_swift_decision.py` | OpenDecisions predictions through ms-swift's own inference engine |
| `scripts/eval_opendecisions.sh --predictor swift` | sharded OpenDecisions evaluation and scoring |
| `docker/eval`, `docker/train` | the evaluation image, and the training image (evaluation image + patched ms-swift + flash-linear-attention) |

---

## 1. Environment

**Hardware.** One host with 8 NVIDIA GPUs of 80 GB or more (H100 / H200), the NVIDIA driver, Docker and the NVIDIA Container Toolkit. The data build in §2 needs only a CPU and internet access, and about 3 GB of disk for the outputs plus the Hugging Face cache.

**Paths.** The commands assume the shared EFS at `/home/ec2-user/SageMaker/efs`, with the repository at `$REPO=/home/ec2-user/SageMaker/efs/Projects/Strands-Decider` and the model at `/home/ec2-user/SageMaker/efs/Models/Qwen3.5-9B`. Change `MOUNT=...` for another root.

### 1.1 Code

```bash
cd $REPO
# ms-swift, pinned and patched
git clone https://github.com/modelscope/ms-swift.git ms-swift
(cd ms-swift && git checkout 5c7f3ae && git apply ../patches/ms-swift-letter-readout.patch)
# decider (data builders and its Jev mapping); skip if decider/ is already here (this checkout has decider-ai 1.10.0)
[ -d decider ] || git clone https://github.com/Mapika/decider.git decider
```

### 1.2 Docker images (recommended)

The training image builds on the evaluation image (verl + transformers 5.17).

```bash
docker build -t strands-decider-eval:latest docker/eval
docker build -f docker/train/Dockerfile -t strands-decider-train:latest ms-swift    # rebuild after editing ms-swift
docker run --rm --gpus all strands-decider-train:latest python -c "import swift, transformers, fla; print(swift.__version__, transformers.__version__)"
```

### 1.3 Or a conda environment

This is the environment used for the CPU smoke tests below.

```bash
conda create -y -p $MOUNT/envs/decider python=3.12
PY=$MOUNT/envs/decider/bin/python
$PY -m pip install torch torchvision                     # GPU build; CPU: --index-url https://download.pytorch.org/whl/cpu
$PY -m pip install "transformers==5.17.0" -e ./ms-swift datasets peft accelerate scikit-learn pytest
$PY -m pip install flash-linear-attention               # GPU only: fast Gated DeltaNet kernels for Qwen3.5
```

Without `flash-linear-attention`, transformers prints "`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation". That is correct but much slower. `causal_conv1d` is optional.

---

## 2. Data preparation (CPU)

### 2.1 Build decider's mixture

This takes about 20 minutes on 16 CPUs.

```bash
PY=$MOUNT/envs/decider/bin/python HF_HOME=$MOUNT/hf_cache scripts/build_decider_data.sh data/decider
```

It writes:
- `data/decider/tasks.pkl`: about 0.97M converted examples from about 100 registered tasks.
- `data/decider/mixture_full.pkl`: the full mixture, **1,543,567 examples**. On top of the plain examples it adds wide label sets, padded and described options, JSON states, single-question views, isolated score levels, decider's teacher-written questions, routing, shell commands and 90k rule-based decisions.
- `data/decider/probes.pkl`: decider's evaluation probes.

Two tasks fail on our build, and neither matters for training: `games` needs `gymnasium`, and decider-4b's mixture had no game rows either; `trec_fine` is an evaluation-only probe. `contrastive` is 0 because `teacher_data/contrastive_pairs.jsonl` isn't in decider's repository.

### 2.2 Convert it to ms-swift decision records

This takes about 40 seconds and 4 GB of RAM.

```bash
$PY scripts/decider_to_swift.py --mixture data/decider/mixture_full.pkl --out data/decider/swift
```

| File | Content (our build) |
|---|---|
| `train.jsonl` | 150,000 examples of the shuffled mixture: **192,680 questions** (choice 117,566 / noul 48,709 / score 26,405), with decider's 10% none-of-the-above augmentation |
| `val.jsonl` | 2,550 questions from the eval splits of in-task tasks. Used for the validation loss and the post-training temperature fit |
| `heldout.jsonl` | 840 questions from 28 held-out tasks (TREC, CB, PAWS, SciQ, BBC News, …), for testing |
| `stats.json` | counts per kind and dropped questions |

Conversion rules (`decision_model/swift_records.py`):
- **Kinds:** a no/yes or false/true pair becomes `noul`, reordered false first. Ascending `i: …` levels (decider's scale form) become `score`. Everything else is `choice`.
- **Choice options:** shuffled once per question. Lists over 26 are subsampled, always keeping the gold option and any abstain option.
- **Dropped:** questions without a gold answer, and scales over 26 levels.
- **One row per question.** Each record keeps all its questions, and ms-swift fans them out into one row each.

Prompt lengths with the Qwen3.5 tokenizer (2,000-row sample): median 126 tokens, mean 322, p90 605, p99 about 5,200, max about 9,900. 0.5% exceed 8,192 and are dropped (`--truncation_strategy delete`).

Use `--train_examples N` for a larger pool. 400 steps consume about 77k questions (§3).

### 2.3 Check the data (optional)

```bash
DECIDER_SWIFT_DATA=data/decider/swift $PY - <<'EOF'
import importlib.util
spec = importlib.util.spec_from_file_location("p", "scripts/swift_decider_plugin.py"); spec.loader.exec_module(importlib.util.module_from_spec(spec))
from swift.dataset import load_dataset
ds, _ = load_dataset(["decider_train#5"], num_proc=1, split_dataset_ratio=0)
for r in ds: print(r["kinds"], r["questions"], r["options"], r["target_probs"])
EOF
$PY -m pytest -q tests/test_swift_records.py
```

---

## 3. Training (8 GPUs, LoRA r32)

```bash
scripts/train_swift_decision.sh /home/ec2-user/SageMaker/efs/Models/Qwen3.5-9B output/qwen35_9b_decision_lora32
```

The launcher runs `swift sft` in `strands-decider-train:latest`. ms-swift starts `torchrun` with `NPROC_PER_NODE` = the number of GPUs (DDP). The recipe follows *Releasing the Inner Jev*:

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
| Temperatures | ms-swift's `temperature_calibration` callback fits a global and a per-kind temperature on `decider_val` after training (Brier objective, 2-fold cross-validated report) and writes them to `scoring_head.json` |

Any extra argument goes to `swift sft` and overrides the defaults, for example `--max_steps 800`, `--learning_rate 5e-5` or `--lora_rank 64`. `NGPU=4` uses 4 GPUs (the accumulation is recomputed to keep 192 questions per step).

**Outputs** (`output/qwen35_9b_decision_lora32/v0-<date>/`):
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

**Memory and time** (estimates, not yet measured on GPUs). The bf16 weights take about 18 GB. ms-swift's generic head also keeps full-vocabulary logits (248k columns) and every layer's hidden states for each row. That adds roughly 6 GB per 8k-token row, and most rows are a few hundred tokens. Batches of 6 fit on 80 GB GPUs in the typical case; use `PER_DEVICE=3` if a long-row batch runs out of memory. 400 steps cover about 77k questions and about 25M tokens, so expect well under an hour on 8 H100s.

### CPU smoke test (what was run here, with no GPU host available)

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

---

## 4. Evaluation

### 4.1 Validation and temperatures (during training)

`eval_loss` and `eval_acc` appear in `logging.jsonl` every 100 steps. The temperature-calibration lines at the end give accuracy, ECE, Brier and NLL on `decider_val` before and after training.

### 4.2 decider's held-out tasks

```bash
CK=output/qwen35_9b_decision_lora32/v0-<date>/checkpoint-400
docker run --rm --gpus '"device=0"' -v $MOUNT:$MOUNT -w $REPO -e USE_HF=1 strands-decider-train:latest \
  swift infer --model $MOUNT/Models/Qwen3.5-9B --model_type generic_decision --adapters $CK \
    --external_plugins scripts/swift_decider_plugin.py --val_dataset decider_heldout --metric acc \
    --max_batch_size 16 --result_path $CK/heldout_predictions.jsonl
```

Each result line has the per-option probabilities (`response: [{"index", "probs"}]`), and the log prints `{'acc': ...}`. For accuracy at the start, run the same command without `--adapters`.

### 4.3 OpenDecisions (the selection metric)

```bash
# trained model (8 GPUs, one shard each)
scripts/eval_opendecisions.sh --model $MOUNT/Models/Qwen3.5-9B --adapters $CK \
    --out outputs/opendecisions/qwen35_9b_swift_lora32 --predictor swift
# the same prompt and readout, zero-shot (no adapter), for comparison
scripts/eval_opendecisions.sh --model $MOUNT/Models/Qwen3.5-9B \
    --out outputs/opendecisions/qwen35_9b_swift_zeroshot --predictor swift
```

`scripts/predict_swift_decision.py` renders each item with decider's Jev mapping:
- choice options: `name: description`;
- noul options: `no: …` / `yes: …`, false first;
- score options: `i: description`.

It then runs ms-swift's `TransformersEngine`: the same template, head, trained biases and fitted temperatures as training. The script writes `predictions.jsonl`, `score.txt` / `score.json` (the official `score.py`: Capability, Intelligence, Calibration, TVD) and `breakdown.txt` (accuracy against confidence per type, family and tier).

Reference points on OpenDecisions (zero-shot, T = 1, from `README.md`): Qwen3.5-9B with the quyet-v1 prompt scores 60.6 and with the semif prompt 59.1. Quyet-1.0-Large scores 81.3, and Jeff-1.0-Large reports 85.1 on the OpenDecisions leaderboard. **OpenDecisions is used for model selection only; never train on it or fit temperatures on it.**

---

## 5. Notes and limits

- **26 options at most** for every kind (A–Z). Wider label sets are subsampled in the training data, and requests with more than 26 options are refused at inference.
- **The prompt is ms-swift's bare decision layout**, not the model's chat template and not the Quyet or decider layouts. A model trained here must be evaluated with `--predictor swift`, which uses the same template.
- **Hard labels.** decider's labels are one-hot, except where its teachers wrote soft labels. To add soft targets (the four annotator-vote sets, teacher distillation), give a question `"gold"` as a full distribution over its options. `distill_rps` already treats targets as distributions.
- **Memory.** The full-vocabulary logits in ms-swift's generic head are the main cost (§3). Computing the LM head only at the last position would save most of it, but that is a change to ms-swift we haven't made.
- **Evaluation needs the GPU images.** The GPU path (Docker images, 8-GPU launch, OpenDecisions sharding) has not been run yet: the GPU host went down before training. Everything else was checked on CPU as described in §3.

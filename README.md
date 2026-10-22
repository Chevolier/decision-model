# Strands-Decider

A Jev-style **decision model**, trained on Qwen3.5 and Gemma 4 backbones.

You give it a state (text, a JSON record or a conversation) and one or more typed questions. For each question it returns a calibrated probability for every option. It takes one forward pass and reads a single output token, so no text is ever generated.

## Repository layout

| Path | Content |
|---|---|
| `ms-swift/` | **Vendored [ms-swift](https://github.com/modelscope/ms-swift)** (upstream commit `5c7f3ae`, Apache-2.0) with our changes for decision models: a letter readout over A–Z for every question type in `generic_decision`, record option texts kept for yes/no and score, the tokenizer always used as the processor, and the `generic_decision_chat` template (SemIf's chat prompt). The changes are recorded against upstream in `patches/ms-swift-letter-readout.patch` |
| `scripts/` | data build and conversion, training launchers, predictors and evaluation (see [TRAINING.md](TRAINING.md)) |
| `decision_model/` | prompt module (quyet-v1/v2, semif) and decision-record conversion |
| `docker/` | `eval` (verl + transformers 5.17 + quyet) and `train` (eval + this `ms-swift/` + flash-linear-attention) images |
| `tests/` | unit tests for the prompt module and record conversion |
| `decider/` | not in git: a local copy of [decider](https://github.com/Mapika/decider), for its data builders |

## How it decides

1. Each question goes into a fixed prompt that lists the options as `A`, `B`, `C`, …. Models trained with ms-swift use either its bare decision layout or `generic_decision_chat` (the model's chat template, thinking off); see [TRAINING.md](TRAINING.md#prompt-templates). The evaluation-only prompts of other models are in [Prompt format](#prompt-format).
2. The model makes one prefill pass. Only the logits of the K option letters at the last position are read. In the ms-swift models: `p = softmax((log P(letter) + b_kind) / T_kind)` over the question's options, with a trained bias per letter slot.
3. Calibration comes from one temperature per question type, fitted after training on held-out data.

| Type | Options (ms-swift models) | Output |
|---|---|---|
| `choice` | 2–26 labels | label, confidence, probabilities |
| `score` | 2–26 ordered levels, lowest first | expected level, probabilities |
| `noul` (yes/no) | 2, false first | P(true) |

## Prompt format

Requests follow Jev's `/v1/systemone` shape: a state plus typed questions `{"type", "instructions", "criteria"}`. Each question is rendered in [Quyet](https://github.com/ncchinh/quyet)'s State / Question / Options prompt (`quyet-v1`, Apache-2.0, "Quyet by Chinh Nguyen"), which we train and evaluate on:

```
<system> You are a decision model. Read the state and the question, then choose exactly one option.
         Base the decision only on the state and the option descriptions. Reply with the option letter only.
<user>   State:
         <state: text, or JSON indented by 1>

         Question: <instructions>
         <type hint: "Choose the option that fits best." | "Choose the level that fits best (levels are ordered
          from lowest to highest)." | "Choose A if the statement is true for this state, B if it is not.">

         Options:
         A. <description, or the label if none>
         B. ...

         Answer with one letter.
<assistant> (thinking disabled) -> read the letter logits
```

- **Option order:** choice options appear in the request's order, score levels lowest first, and yes/no as A = true, B = false.
- **Long states:** conversations keep their most recent turns, and other states keep their beginning, within 6,000 state tokens and an 8,000-token prompt.
- **Other formats:** `decision_model/prompt.py` also has `quyet-v2` (Quyet-1.0-Large's shorter prompt) and `semif` (Jeff's and OpenDecisions' `predict_letters.py`).
- **Verification:** `scripts/check_prompt_parity.py` checks all three formats against the `quyet` package and `predict_letters.py` on every OpenDecisions item.

## Training approaches

Training uses the algorithms in our [verl](https://github.com/Chevolier/verl) fork:

- **S0 – SFT baseline:** cross-entropy with LoRA on soft and distilled targets. This follows *Releasing the Inner Jev* (arXiv 2610.17205).
- **S1 – ConfTuner-style proper scoring:** multiclass Brier, cross-entropy plus Brier, ordinal RPS, and expected utility with abstain, all over the option-restricted softmax.
- **S2 – RL (GRPO) with single-token rollouts:** utility and judge rewards, and exact-expectation gradients.
- **S3 – thinking-teacher distillation:** RL-train a thinking-mode teacher with a confidence reward, then distill it into the single-token readout.
- **S4 – recommended pipeline:** SFT, then proper scoring, then optional RL, then a temperature refit.

## Training with the vendored ms-swift

**Step-by-step guide: [TRAINING.md](TRAINING.md).** It covers the environment, data, training and evaluation, and uses `ms-swift/` from this repository. The training image installs that copy, and the conda path installs it in editable mode:

```bash
# environment: Docker images (recommended)
docker build -t strands-decider-eval:latest docker/eval
docker build -f docker/train/Dockerfile -t strands-decider-train:latest ms-swift     # rebuild after editing ms-swift/
# or a Python environment
pip install "transformers==5.17.0" -e ./ms-swift datasets peft accelerate

# data: decider's mixture -> ms-swift decision records
scripts/build_decider_data.sh data/decider
python scripts/decider_to_swift.py --mixture data/decider/mixture_full.pkl --out data/decider/swift

# train (all GPUs, DDP, LoRA r32) and evaluate trained + zero-shot on OpenDecisions and decider's held-out tasks
PER_DEVICE=12 scripts/run_experiment.sh /path/to/Qwen3.5-9B qwen35_9b_decision_lora32
TEMPLATE=generic_decision_chat PER_DEVICE=4 scripts/run_experiment.sh /path/to/gemma-4-31B-it gemma4_31b_chat \
    --learning_rate 2e-5 --target_regex "^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
```

| Experiment (decider data, LoRA r32, 400 steps × 192 questions) | OpenDecisions Capability (zero-shot → trained) | decider held-out accuracy |
|---|---:|---:|
| Exp2: Qwen3.5-2B, bare template | 35.7 → **54.0** | 0.762 |
| Exp1: Qwen3.5-9B, bare template | 60.3 → **67.7** | 0.839 |
| Exp3: Gemma-4-31B-it, bare template | 32.5 → **74.8** | 0.804 |
| Exp4: Gemma-4-31B-it, `generic_decision_chat`, lr 2e-5 | running | |

## Data

- **Training:** public task mixtures rebuilt with [decider](https://github.com/Mapika/decider), soft-label sets (Civil Comments, Measuring Hate Speech, STS-B, ChaosNLI), and synthetic business decisions with teacher labels.
- **Validation:** [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions), used for model selection only and never for training.
- **Test:** the held-out public decision sets, knowledge MCQ, and [JevBench](https://benchmarkheaven.com/jev-models).

## Metrics

### OpenDecisions: Capability, Intelligence, Calibration

These come from the dataset's official `score.py`, which reimplements JevBench v1.6. Each item has a type (choice, yes/no, score) and a difficulty tier (easy, standard, judge, hard).

**Capability = (Intelligence + Calibration) / 2.**

**Intelligence** is chance-corrected accuracy, from 0 (chance) to 100 (perfect):

| Type | Prediction | Competence per tier |
|---|---|---|
| choice | the most likely option (ties: the smallest label) | 100 · (accuracy − c) / (1 − c), where c is the mean of 1/K over the tier's items |
| yes/no | "yes" if P(yes) ≥ 0.5 | 100 · (accuracy − 0.5) / 0.5 |
| score | the expected level E = Σ ℓ·p(ℓ) | 100 · (1 − mean nMAE / mean nMAE of the mid-scale guess), where nMAE = \|E − gold\| / (K − 1) and the mid-scale guess is (K − 1)/2 |

The tiers are weighted easy 0.1, standard 0.2, judge 0.3, hard 0.4. Each type's value is clipped at 0. Intelligence is the mean over the three types, clipped to [0, 100].

**Calibration** is based on ECE (10 equal-width bins of confidence; ECE is the bin-weighted average of \|mean confidence − accuracy\|). Each ECE becomes a score, 100 · (1 − ECE / 0.5), clipped at 0:

| Type | What is calibrated |
|---|---|
| choice | the top answer's probability against whether it was right, **on hard-tier items only** |
| yes/no | P(yes) against the outcome |
| score | the mean of (a) the ECE score of the top level's probability and (b) 100 · (1 − mean nRPS), where nRPS is the ranked probability score below |

Calibration is the mean over the three types. A model that is always right with confidence 1.0 gets 100. ECE = 0.05 gives 90, and ECE ≥ 0.5 gives 0.

**TVD** is reported but is not part of Capability. On the 129 calibration items the state fixes the true option distribution exactly, and TVD = ½ Σ \|p − target\| (0 = exact, 1 = disjoint).

**Differences from the official JevBench board:**
- On JevBench, a yes/no answer with 0.2 < P(yes) < 0.8 counts as an abstention (wrong); OpenDecisions uses the 0.5 threshold.
- JevBench blends public and sealed items and penalises a large public-to-sealed gap.
- JevBench ranks only systems under its cost and latency caps (2× Jev's).

### decider validation and held-out tasks

- **Accuracy:** the share of questions whose most likely option is the gold one.
- **ECE:** the same 10-bin ECE of the top answer's probability, over all questions.
- **Brier and NLL:** ms-swift's temperature-calibration log reports these on the validation set, with 2-fold cross-validated temperatures.

### Training loss: `distill_rps`

`--loss_type distill_rps` is ms-swift's `DistillRPSLoss` (`ms-swift/swift/loss/decision.py`). For each question, p is the model's distribution over the question's own options and t is the target (one-hot from the label, or a soft distribution):

```
loss = mean over questions of  CE(t, p)  +  0.5 · mean over questions of  RPS(t, p) · [question is a score question]

CE(t, p)  = − Σ_k t_k · log p_k                              (= KL(t ‖ p) + H(t): soft-target cross-entropy)
RPS(t, p) = Σ_{ℓ=0}^{K−2} (P_ℓ − T_ℓ)² / (K − 1)            P_ℓ = p_0 + … + p_ℓ, T_ℓ = t_0 + … + t_ℓ (cumulative)
```

- **CE** is the main, strictly proper term. Its only minimum is p = t (see the Notion analysis "Comparison of SFT and RL on this task").
- **RPS** compares *cumulative* distributions, so it cares how far the probability is from the right level, not only how much is on it. Example: a 0–4 scale with gold level 3, and 0.2 on level 3 in both cases:
  - 0.8 on the neighbouring level 2 gives RPS 0.16;
  - 0.8 on the far level 0 gives RPS 0.48;
  - both have the same CE (1.609).

  RPS is also strictly proper. Its normalised form is the nRPS in OpenDecisions' score calibration.
- Related ms-swift losses: `scoring` (CE only), `ce_rps` (CE + 0.5 · RPS without the 1/(K − 1) normalisation) and `smooth_brier` (label smoothing + Brier).
- After training, ms-swift fits a global temperature and a per-type temperature on the validation set by minimising Brier. That changes the probabilities but never the top answer.

## Evaluation

Download [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions) to `data/OpenDecisions/`. Build the evaluation image once; it is the verl image plus a transformers that knows Gemma 4:

```bash
docker build -t strands-decider-eval:latest docker/eval
```

Then run:

```bash
scripts/eval_opendecisions.sh --model /path/to/Qwen3.5-9B --out outputs/opendecisions/qwen3_5_9b_zeroshot
scripts/eval_opendecisions.sh --model /path/to/Quyet-1.0-Large --out outputs/opendecisions/quyet_large_native --predictor quyet
```

- **What the script does:** it runs one Docker container per GPU, each predicting one shard of the items, then merges the results.
- **Predictors:**
  - `--predictor decision` (the default) runs `scripts/predict_opendecisions.py` with our prompt module for any model. `--prompt` selects `quyet-v1` (the default), `quyet-v2` or `semif`, at the temperatures given by `--temperatures`.
  - `--predictor letters` runs the dataset's `predict_letters.py`. It uses SemIf's prompt for every model, at the temperatures given by `--temperatures`.
  - `--predictor quyet` runs `scripts/predict_quyet.py`. It uses the model's own prompt and fitted temperatures through the `quyet` package. This is how the OpenDecisions leaderboard scores Quyet models.
- **Outputs:** it writes `predictions.jsonl`, `score.txt` and `score.json` (from the official `score.py`), and `breakdown.txt` (`scripts/od_breakdown.py`). The breakdown compares accuracy with mean confidence per question type, family and tier.
- **Options:**
  - `--temperatures choice,yesno,score` sets per-type temperatures. Fit them on separate data, never on OpenDecisions.
  - `--gpus N` sets the number of GPUs.
  - `--limit N` scores N evenly spaced items, for a smoke test.

| Model | Capability | Intelligence | Calibration | TVD |
|---|---:|---:|---:|---:|
| Qwen3.5-9B, zero-shot, `semif` (T = 1, transformers 5.3) | 59.7 | 51.9 | 67.4 | 0.251 |
| Qwen3.5-9B, zero-shot, `semif` (T = 1, transformers 5.17) | 59.1 | 51.6 | 66.6 | 0.250 |
| Qwen3.5-9B, zero-shot, `quyet-v1` (T = 1) | 60.6 | 48.3 | 72.9 | 0.262 |
| Qwen3.5-9B, zero-shot, `quyet-v2` (T = 1) | 49.1 | 33.5 | 64.6 | 0.366 |
| Quyet-1.0-Large, `--predictor quyet` (its own prompt and temperatures) | 81.3 | 76.4 | 86.2 | 0.190 |
| Quyet-1.0-Large, `--predictor decision --prompt quyet-v2` with its temperatures | 81.5 | 76.9 | 86.1 | 0.189 |
| Quyet-1.0-Large, `--predictor letters` (`semif`, T = 1) | 79.6 | 77.7 | 81.5 | 0.231 |

## References

- Geuter, Cheng, Alvarez-Melis. *Releasing the Inner Jev: A Simple Recipe for Open Decision Models.* [arXiv 2610.17205](https://arxiv.org/abs/2610.17205)
- Quyet 1.0: [quyet.ai](https://quyet.ai), [ncchinh/quyet](https://github.com/ncchinh/quyet)
- ConfTuner: arXiv 2508.18847
- RLCR: arXiv 2507.16806

## Status

Exp1–3 done (see the table above); Exp4 (Gemma-4-31B-it with the chat template) is running. Plan, analysis and experiment notes are in Notion.


Evaluate a model on OpenDecision

```bash
bash  scripts/eval_opendecisions.sh --model /home/ec2-user/SageMaker/efs/Models/Quyet-1.0-Large --out outputs/opendecisions/Quyet-1.0-Large_zeroshot

```
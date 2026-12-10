# Evaluation

## The evaluation suite

```bash
scripts/eval_decision_suite.sh --model $MOUNT/Models/gemma-4-31B-it \
    --adapters checkpoints/jeff_gemma4_31b_j11_ce/v0-<date>/checkpoint-800 --template generic_decision_chat \
    --out outputs/jeff_eval/jeff_gemma4_31b_j11_ce/checkpoint-800 --batch-size 4
scripts/eval_decision_suite.sh --model $MOUNT/Models/gemma-4-31B-it --template generic_decision_chat \
    --out outputs/jeff_eval/gemma4_31b/zeroshot                         # no adapter: the base model
```

- One container per GPU predicts its shard of every set (`scripts/predict_decision_sets.py`): `val`, `val_hard` and `extra/*` when they exist, and every `data/jeff_swift/eval/*.jsonl` ([data.md](data.md#evaluation-sets)). `SETS="a.jsonl b.jsonl"` restricts the run to some sets.
- `scripts/score_decision_sets.py` then writes `report.md` and `report.json`. The head type is read from the adapter's `scoring_head.json`.
- Choice questions with more options than the head has letters (26, or 16 for `letter16`) are answered in groups plus a final question over the group winners.
- A batch that runs out of GPU memory is redone one question at a time. A question that does not fit even alone is left unanswered and counted in the log.
- `SKIP_SCORE=1` only predicts (for sets scored elsewhere, such as DecisionPivot). `GPU_IDS="0 1 2"` chooses the GPUs.
- **On 80 GB GPUs**, copy the base model and the checkpoint to local NVMe first: eight processes loading 62 GB each from a network file system take hours. The launcher mounts model paths outside `MOUNT` automatically.

### Temperature cases

Every report scores every set under five temperature cases, all from the same saved predictions. A temperature never changes the top answer, only the probabilities.

| Case | Temperatures |
|---|---|
| `no_temperature` | T = 1 |
| `val_temperature` | one T per question type, fitted on the 3,884 val questions (Brier; RPS for score) |
| `hard_temperature` | `val_temperature` with the choice T refitted by NLL on val's 192 hard-tier choice questions: the trained models are overconfident on hard choice questions, which OpenDecisions' choice calibration scores |
| `hard_set_temperature` | the same refit on `val_hard` (for comparison only) |
| `decider_temperature` | the same refit on `extra/decider_heldout_rest` ([data.md](data.md#calibration-set)): **the reported case**. The trained models are overconfident on these rows as on OpenDecisions' hard tier |

To rescore saved predictions without a GPU: `python -I scripts/score_decision_sets.py --pred-dir <out>/preds --checkpoint <checkpoint> --out <out>`.

## Metrics

**OpenDecisions and JevBench public** use OpenDecisions' official `score.py` (a reimplementation of JevBench v1.6). Each item has a type (choice, yes/no, score) and a difficulty tier (easy, standard, judge, hard; weighted 0.1, 0.2, 0.3, 0.4).

- **Capability** = (Intelligence + Calibration) / 2.
- **Intelligence** is chance-corrected accuracy, 0 = chance, 100 = perfect. Choice takes the most likely option; yes/no answers "yes" at P(yes) ≥ 0.5; score takes the expected level and compares its error with the mid-scale guess. It is averaged over the three types.
- **Calibration** is 100 · (1 − ECE / 0.5) per type, with 10-bin ECE. Choice is calibrated on hard-tier items only; score also includes the normalised ranked probability score (nRPS).
- JevBench's own board differs: it counts 0.2 < P(yes) < 0.8 as an abstention, blends in sealed items and caps cost and latency.

**Other sets**: accuracy, top-label ECE (10 bins), NLL and Brier.

### Training loss

`--loss_type distill_rps` (`ms-swift/swift/loss/decision.py`): for each question, with p the model's distribution over the question's options and t the target,

```
loss = mean CE(t, p) + 0.5 · mean RPS(t, p) over score questions
CE(t, p)  = − Σ_k t_k log p_k
RPS(t, p) = Σ_{ℓ=0}^{K−2} (P_ℓ − T_ℓ)² / (K − 1),   P, T the cumulative distributions
```

RPS compares cumulative distributions, so it penalises probability far from the right level more than probability on a neighbouring level. `--loss_type scoring` is cross-entropy only.

## DecisionPivot

[DecisionPivot v1.1](https://huggingface.co/datasets/startlux-models/DecisionPivot) has 48 tasks (41,904 items, one question each):

- **Core track:** 13 generated families with contrast groups (the same case with one planted difference that flips the answer).
- **Reference track:** 35 public test sets.

Its own `score.py` reports accuracy, **pair accuracy** (every member of a contrast group right) and **auto_at_5** (the share of items that can be decided automatically at ≤ 5% error), among others. The items are for evaluation only: never put them into training data.

```bash
hf download startlux-models/DecisionPivot --repo-type dataset --local-dir data/eval/DecisionPivot
python3 scripts/decisionpivot.py sets --bench data/eval/DecisionPivot --out data/eval/decisionpivot_sets
SETS="$(ls data/eval/decisionpivot_sets/*.jsonl | tr '\n' ' ')" SKIP_SCORE=1 scripts/eval_decision_suite.sh \
    --model <base> --adapters <checkpoint> --template generic_decision_chat --batch-size 4 --out outputs/decisionpivot/<name>
python3 scripts/decisionpivot.py runs --preds outputs/decisionpivot/<name>/preds --out outputs/decisionpivot/<name>/run
python3 data/eval/DecisionPivot/score.py <name>=outputs/decisionpivot/<name>/run --out outputs/decisionpivot/<name>/score
```

The probabilities are the checkpoint's own (trained bias and stored temperatures); nothing is fitted to the benchmark. A task counts only when at least 99% of its items have an answer.

## Results

### Best checkpoint: Gemma-4-31B-it, Jeff 1.1 schedule, cross-entropy only, step 800

This checkpoint stores T = 1, so its own probabilities are the `no_temperature` case. `decider_temperature` keeps yes/no and score at their val fits (0.99, 1.00) and sets the choice temperature to 1.28 (fitted on 3,300 choice questions of `extra/decider_heldout_rest`); a temperature never changes the top answer, so Intelligence barely moves.

| Benchmark | Metric | Own probabilities (T = 1) | `decider_temperature` | `hard_temperature` |
|---|---|---:|---:|---:|
| OpenDecisions, 8× H200 (1 November 2026) | Capability (Intelligence / Calibration) | 87.68 (82.35 / 93.01) | **88.86** (82.35 / 95.37) | 88.18 (82.35 / 94.01) |
| JevBench public, 8× H200 | Capability (Intelligence / Calibration) | 83.78 (79.71 / 87.86) | **83.52** (79.71 / 87.34) | 85.31 (79.71 / 90.91) |
| OpenDecisions, 8× H100 rerun (10 December 2026) | Capability (Intelligence / Calibration) | 87.49 (82.44 / 92.54) | 88.45 (82.43 / 94.46) | 87.90 (82.43 / 93.37) |
| JevBench public, 8× H100 rerun | Capability (Intelligence / Calibration) | 83.69 (78.56 / 88.83) | 82.61 (78.56 / 86.65) | 84.08 (78.56 / 89.59) |

The two evaluations differ by numerical noise between GPUs (the predictions are recomputed; on JevBench's 231 items a few borderline answers flip). The README reports the H200 evaluation.

For reference on OpenDecisions: Jeff-1.1-Large 89.0, StartLux-Decision v1.1 27B 88.5, Jeff-1.0-Large 85.1, Jev 1.13 80.1.

**DecisionPivot v1.1** (8× H100, 10 December 2026; the checkpoint's own probabilities, nothing fitted; `scripts/decisionpivot.py headline`):

| Track | Ours | Perplexity Decider v1.1 (27B) | StartLux-Decision v1.1 27B (released) | JEV-27B |
|---|---:|---:|---:|---:|
| Core (13 families): accuracy / pair accuracy / level-3 pair accuracy / auto_at_5 | **72.4** / 46.1 / 24.7 / 42.5 | 83.4 / 70.1 / 57.4 / 72.3 | 71.7 / 46.3 / 27.0 / 41.8 | 70.3 / 44.2 / 27.0 / 34.8 |
| Core: acc_at_090 (share) / calibration error | 92.3 (43.5) / 10.2 | 92.9 (77.1) / 9.3 | 90.1 (48.6) / 11.6 | 88.9 (47.4) / 13.0 |
| Reference (mean of 7 layers) | **56.8** (34 of 35 tasks) | 57.1 | 57.5 | 54.4 |

- Reference layers: A 37.3, B 83.8, C 62.1, D 73.0, E 46.9, F 22.5, G 72.0 (95% interval of the total 55.6–58.1). The hosted Jev 1.13 scores 55.2.
- `browsesafe` (reference, layer B) is not scored: 13 of its 1,000 pages did not fit in 80 GB of GPU memory even alone, and the benchmark counts a task only when 99% of its items have an answer. Every other task is complete.
- On the reference track the one-pass 27B–31B systems are within 3 points of each other; on the core track Perplexity Decider v1.1 is 11 points ahead in accuracy and 24 in pair accuracy.

### All runs (OpenDecisions Capability: no T / val T / hard T; JevBench public: no T / val T)

Measured on 8× H200.

| Run | Step | OpenDecisions | JevBench public |
|---|---:|---|---|
| Qwen3.5-2B, 1500 steps | 1200 | 67.04 / 66.15 / 69.11 | 70.23 / 68.58 |
| Qwen3.5-4B, 1500 steps | 1500 | 76.19 / 77.28 / 77.39 | 76.85 / 77.14 |
| Qwen3.5-9B, 1500 steps | 1500 | 79.23 / 79.84 / 80.58 | 77.35 / 75.16 |
| Qwen3.5-9B, cross-entropy only | 1500 | 78.10 / 78.82 / 79.48 | 71.20 / 72.82 |
| Qwen3.5-9B, Jeff head / pointer head / no letter biases | 1500 | 78.00 / 78.75 / 77.12 (no T) | 69.15 / 75.87 / 71.48 (no T) |
| Gemma-4-31B-it, 800 steps | 800 | 87.36 / 87.41 / 87.65 | 83.41 / 83.40 |
| Gemma-4-31B-it, Jeff 1.1 schedule, seeds 0 / 1 / 2 | 1500 | 86.69 / 87.63 / 88.00 (hard T); seed 2 with decider T 88.67 | 81.61 / 82.22 / 81.68 (no T) |
| Gemma-4-31B-it, soup of the 3 seeds | 1500 | 87.13 / 87.30 / 87.79 | 81.38 / 81.00 |
| **Gemma-4-31B-it, Jeff 1.1 schedule, cross-entropy only** | **800** | **87.68 / 87.35 / 88.18; decider T 88.86** | **83.78 / 84.22** |

Ablations (RPS term, readout heads, letter biases, seeds) all land within 1–2 OpenDecisions points, which is about the run-to-run noise: the three Gemma seeds alone spread 1.3 points.

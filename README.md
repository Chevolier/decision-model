# Strands-Decider

A Jev-style **decision model** built on **Qwen3.5-9B**.

You give it a state (text, a JSON record or a conversation) and one or more typed questions. For each question it returns a calibrated probability for every option. It takes one forward pass and reads a single output token, so no text is ever generated.

## How it decides

1. Each question goes into a fixed prompt that lists the options as `A`, `B`, `C`, …. The model's chat template is used with thinking disabled.
2. The model makes one prefill pass. Only the logits of the K option letters at the last position are read: `p = softmax(z[A..K] / T_type)`.
3. Calibration comes from one temperature per question type, fitted on held-out data with T ≥ 1.

| Type | Options | Output |
|---|---|---|
| `choice` | 2–16 labels | label, confidence, probabilities |
| `score` | 2–16 ordered levels | expected level, probabilities |
| `noul` (yes/no) | A = true, B = false | P(true) |

## Training approaches

Training uses the algorithms in our [verl](https://github.com/Chevolier/verl) fork:

- **S0 – SFT baseline:** cross-entropy with LoRA on soft and distilled targets. This follows *Releasing the Inner Jev* (arXiv 2610.17205).
- **S1 – ConfTuner-style proper scoring:** multiclass Brier, cross-entropy plus Brier, ordinal RPS, and expected utility with abstain, all over the option-restricted softmax.
- **S2 – RL (GRPO) with single-token rollouts:** utility and judge rewards, and exact-expectation gradients.
- **S3 – thinking-teacher distillation:** RL-train a thinking-mode teacher with a confidence reward, then distill it into the single-token readout.
- **S4 – recommended pipeline:** SFT, then proper scoring, then optional RL, then a temperature refit.

## Data

- **Training:** public task mixtures rebuilt with [decider](https://github.com/Mapika/decider), soft-label sets (Civil Comments, Measuring Hate Speech, STS-B, ChaosNLI), and synthetic business decisions with teacher labels.
- **Validation:** [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions), used for model selection only and never for training.
- **Test:** the held-out public decision sets, knowledge MCQ, and [JevBench](https://benchmarkheaven.com/jev-models).

## Metrics

- Capability = (Intelligence + Calibration) / 2.
- Also reported: ECE, Brier, NLL, RPS and AUROC.

## Evaluation

Download [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions) to `data/OpenDecisions/`. Then run:

```bash
scripts/eval_opendecisions.sh --model /path/to/Qwen3.5-9B --out outputs/opendecisions/qwen3_5_9b_zeroshot
```

- **What the script does:** it runs the dataset's `predict_letters.py` with one Docker container per GPU (image `verlai/verl:vllm018.dev1`), then merges the results.
- **Outputs:** it writes `predictions.jsonl`, `score.txt` and `score.json` (from the official `score.py`), and `breakdown.txt` (`scripts/od_breakdown.py`). The breakdown compares accuracy with mean confidence per question type, family and tier.
- **Options:** `--temperatures choice,yesno,score` sets per-type temperatures. Fit them on separate data, never on OpenDecisions. `--gpus N` sets the number of GPUs.

| Model | Capability | Intelligence | Calibration | TVD |
|---|---:|---:|---:|---:|
| Qwen3.5-9B, zero-shot (T = 1) | 59.7 | 51.9 | 67.4 | 0.251 |

## References

- Geuter, Cheng, Alvarez-Melis. *Releasing the Inner Jev: A Simple Recipe for Open Decision Models.* [arXiv 2610.17205](https://arxiv.org/abs/2610.17205)
- Quyet 1.0: [quyet.ai](https://quyet.ai), [ncchinh/quyet](https://github.com/ncchinh/quyet)
- ConfTuner: arXiv 2508.18847
- RLCR: arXiv 2507.16806

## Status

Planning stage. See the project plan in Notion.

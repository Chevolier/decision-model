# Decision Model

A Jev-style **decision model**. You give it a state (text, a JSON record or a conversation) and a typed question (choice, yes/no or score). It returns a calibrated probability for every option from **one forward pass and one output token**, so no text is ever generated.

Models are trained with a vendored, modified [ms-swift](https://github.com/modelscope/ms-swift) (`ms-swift/`, decision task `generic_decision`), with LoRA and data parallel over all GPUs. The current recipe trains on Jeff's DecisionBank-260k ([docs/jeff_data.md](docs/jeff_data.md)) and evaluates on [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions), JevBench public, Jeff's held-out decision sets and knowledge sets. Earlier runs used [decider](https://github.com/Mapika/decider)'s training mixture.

## How it decides

Every option is written behind a letter (A–Z, at most 26), for all three question types. At the last prompt token the model's letter logits give the answer:

```
p(option) = softmax over the question's options of (log P(letter) + b_kind,slot) / T_kind
```

- `b` is a trained bias per letter slot. It barely moves in training, and removing it changes nothing beyond run-to-run noise.
- `T` is one temperature per question type, fitted after training on held-out data.
- Yes/no lists false first; score levels are listed lowest first.

Two prompt templates are available:
- `generic_decision`: a bare layout, `[kind] … [state] … [question] … [options] A) … [decision]:`;
- `generic_decision_chat`: SemIf's prompt inside the model's chat template, with thinking off.

Jeff's residual head and strands-decider's pointer head are available as alternatives (`SWIFT_DECISION_HEAD`). Details: [docs/model.md](docs/model.md).

## Results

### On Jeff's data (DecisionBank-260k, `generic_decision_chat`, 8× H200)

OpenDecisions Capability with per-type temperatures fitted on val, and with the choice temperature refitted on val's hard-tier questions (hard T):

| Model | Steps | OpenDecisions, val T / hard T | JevBench public (no T) |
|---|---:|---|---:|
| Qwen3.5-2B | 1200 | 66.15 / 69.11 | 70.23 |
| Qwen3.5-4B | 1500 | 77.28 / 77.39; 78.36 with the decider-fitted choice T | 76.85 |
| Qwen3.5-9B | 1500 | 79.84 / 80.58 | 77.35 |
| Gemma-4-31B-it | 800 | 87.41 / 87.65 | 83.41 |
| Gemma-4-31B-it, Jeff 1.1 schedule, best of 3 seeds | 1500 | 87.56 / 88.00; **88.67** with the choice T fitted on decider's unused held-out rows | 81.68 |
| Gemma-4-31B-it, soup of the 3 seeds | 1500 | 87.30 / 87.79 | 81.38 |

For reference: Jeff-1.1-Large 89.0, Jeff-1.0-Large 85.1, Jev 1.13 80.1. Ablations on Qwen3.5-9B (RPS loss term; letter, Jeff and pointer heads; no letter biases) all land within 1–2 points, about the run-to-run noise. Commands and every result: [docs/jeff_experiments.md](docs/jeff_experiments.md).

### On decider's data

All runs: decider data (192,680 question rows), LoRA r32, 192 questions × 400 steps unless stated, 8× B200.

| Experiment | OpenDecisions Capability, zero-shot → trained | Intelligence / Calibration (trained) | decider held-out accuracy (trained) |
|---|---:|---:|---:|
| Qwen3.5-2B, bare template | 35.7 → **54.0** | 38.9 / 69.1 | 0.762 |
| Qwen3.5-9B, bare template | 60.3 → **67.7** | 53.2 / 82.2 | 0.839 |
| Gemma-4-31B-it, bare template | 32.5 → **74.8** | 62.9 / 86.7 | 0.804 |
| Gemma-4-31B-it, `generic_decision_chat`, lr 2e-5 | 72.7 → **81.2** | 73.0 / 89.4 | **0.849** |
| Qwen3.5-9B, `generic_decision_chat` | 59.8 → **67.0** | 54.4 / 79.6 | 0.833 |
| Gemma-4-31B-it, `generic_decision_chat`, lr 2e-5, 800 steps | paused at step 100 (spot instance reclaimed) | | |

With the score temperature refitted by RPS (now the training default; [docs/evaluation.md](docs/evaluation.md#refitting-temperatures-after-training)), trained Capability is 82.1 for Exp4 (Gemma chat), 67.9 for the 9B bare and 67.2 for the 9B chat.

For reference: Jeff-1.0-Large (Gemma 4 31B) scores 85.1 and Jev 1.13 scores 80.1 (OpenDecisions leaderboard, 2026-10-15).

## Quick start

On Jeff's data (details in [docs/jeff_experiments.md](docs/jeff_experiments.md)):

```bash
docker build -f docker/Dockerfile -t strands-decider:latest ms-swift
scripts/fetch_jeff_data.sh && python3 scripts/jeff_to_swift.py --out data/jeff_swift
PER_DEVICE=8 EVAL_STEPS="400 800" scripts/run_jeff_experiment.sh /path/to/Qwen3.5-9B jeff_qwen35_9b_chat --group_by_length true
```

Reports are written to `outputs/jeff_eval/<name>/checkpoint-<n>/report.md`.

On decider's data:

```bash
# 1. environment: one Docker image for training and evaluation (it installs ./ms-swift)
docker build -f docker/Dockerfile -t strands-decider:latest ms-swift
#    or: pip install "transformers==5.17.0" -e ./ms-swift datasets peft accelerate

# 2. data: decider's mixture (built with the vendored decider/) -> ms-swift decision records (CPU, about 20 min)
scripts/build_decider_data.sh data/decider
python scripts/decider_to_swift.py --mixture data/decider/mixture_full.pkl --out data/decider/swift

# 3. train on all GPUs, then evaluate trained and zero-shot on OpenDecisions and decider's held-out tasks
PER_DEVICE=12 scripts/run_experiment.sh /path/to/Qwen3.5-9B qwen35_9b_decision_lora32
TEMPLATE=generic_decision_chat PER_DEVICE=4 scripts/run_experiment.sh /path/to/gemma-4-31B-it gemma4_31b_chat \
    --learning_rate 2e-5 --target_regex "^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
```

- Put OpenDecisions in `data/OpenDecisions/`.
- Training logs to Weights & Biases (project `decider`) when W&B credentials are present.
- Results are written to `outputs/experiments/<name>.txt`.

## Serving on AWS Trainium2

Gemma-4-31B-it serves as a decision model on one `trn2.3xlarge` (one Trainium2 chip, TP=4) with vLLM Neuron. Each decision is one prefill and one token: the server returns the next-token log-probabilities and the client applies the letter head. Zero-shot OpenDecisions Capability is **72.9** on Trainium2, against 72.7 on GPU. One decision of a typical size (up to 512 tokens) takes 166–260 ms, and one instance handles about 3.6 OpenDecisions questions/s. Setup, accuracy checks, benchmarks and limits: [docs/trn2_deployment.md](docs/trn2_deployment.md).

```bash
sudo /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/pip install --no-deps -e neuron/gemma4
neuron/serve_gemma4_decision.sh ~/models/gemma-4-31B-it
/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/python neuron/decision_client.py --model ~/models/gemma-4-31B-it --out outputs/neuron/od_zeroshot
```

## Metrics and loss

- **Capability** = (Intelligence + Calibration) / 2, from OpenDecisions' official `score.py`.
- **Intelligence** is chance-corrected accuracy per question type, weighted by difficulty tier.
- **Calibration** is 100 · (1 − ECE / 0.5) per type. Choice uses hard-tier items only; score also includes RPS.
- **Training loss** `distill_rps`: soft-target cross-entropy over each question's options, plus 0.5 × the ranked probability score on score questions.

Definitions and formulas: [docs/metrics.md](docs/metrics.md).

## Repository layout

| Path | Content |
|---|---|
| `ms-swift/` | Vendored ms-swift (upstream commit `5c7f3ae`, Apache-2.0) with our decision-model changes ([docs/model.md](docs/model.md#what-was-changed-in-ms-swift)) |
| `decider/` | Vendored [decider](https://github.com/Mapika/decider) 1.10.0 (Apache-2.0): data builders, teacher data and the Jev mapping |
| `scripts/build_decider_data.sh`, `scripts/decider_to_swift.py` | build decider's mixture and convert it into ms-swift decision records |
| `scripts/swift_decider_plugin.py` | registers the datasets `decider_train`, `decider_val`, `decider_heldout` and `opendecisions` for `swift` |
| `scripts/train_swift_decision.sh`, `scripts/run_experiment.sh` | training launcher, and train + evaluate end to end |
| `scripts/predict_swift_decision.py`, `scripts/eval_opendecisions.sh`, `scripts/od_breakdown.py` | OpenDecisions prediction, sharded evaluation and breakdown |
| `scripts/fetch_jeff_data.sh`, `scripts/make_jeff_val.py`, `scripts/sample_eval_sets.py`, `scripts/make_hard_calibration.py`, `scripts/make_decider_calibration.py`, `scripts/jeff_to_swift.py` | Jeff's data: download, stand-in validation set, evaluation samples, calibration sets (DecisionBank hard tier; decider's unused held-out rows), conversion |
| `scripts/run_jeff_experiment.sh`, `scripts/eval_decision_suite.sh`, `scripts/predict_decision_sets.py`, `scripts/score_decision_sets.py`, `scripts/log_eval_wandb.py` | train + evaluate on Jeff's data; the evaluation suite, its scorer (four temperature cases) and W&B logging |
| `scripts/soup_lora.py`, `scripts/compare_temperature_fits.py`, `scripts/calibration_experiments.py` | exact LoRA soup of several runs; temperature-objective comparison; choice-temperature variants and calibration pools |
| `scripts/predict_strands_decider.py`, `scripts/predict_strands_decider_sets.py` | released strands-decider models, served by their own engine, on OpenDecisions-format items / on every evaluation set |
| `scripts/build_deck.py` | the summary slide deck (python-pptx, from the AWS template) |
| `scripts/queue_*.sh`, `scripts/smoke_batch_size.sh` | the experiment queues (with retries) and the batch-size smoke test |
| `scripts/refit_temperature.py` | refit a trained checkpoint's temperatures from its `decider_val` predictions, e.g. with RPS for score questions |
| `decision_records/` | converts decider examples and OpenDecisions items into ms-swift decision records |
| `sagemaker/` | SageMaker image, training entry, inference server, job submission, endpoint deployment and test ([docs/sagemaker_handoff.md](docs/sagemaker_handoff.md)) |
| `docker/Dockerfile` | the image (verl + transformers 5.17 + `ms-swift/` + flash-linear-attention) |
| `neuron/` | serving on AWS Trainium2 with vLLM Neuron: the vendored Gemma 4 contrib model, server script, decision client, benchmark, HF comparison, LoRA merge and measured results ([docs/trn2_deployment.md](docs/trn2_deployment.md)) |
| `tests/` | unit tests |
| `docs/` | detailed documentation (below) |
| `data/`, `checkpoints/`, `outputs/` | not in git: data, training checkpoints and evaluation results |

## Documentation

- [docs/jeff_experiments.md](docs/jeff_experiments.md): running the experiments on Jeff's data by hand (800/1500 steps, RPS ablation, seeds and soup, readout heads), evaluation, temperature cases, queues, results.
- [docs/jeff_data.md](docs/jeff_data.md): Jeff's training, validation and evaluation data, and how ours differs from the paper's.
- [docs/training.md](docs/training.md): environment, training recipe and options, W&B, outputs, measured time and memory, notes and limits.
- [docs/data.md](docs/data.md): building and converting decider's data, conversion rules, per-dataset counts.
- [docs/evaluation.md](docs/evaluation.md): validation, held-out tasks, OpenDecisions evaluation and its options.
- [docs/model.md](docs/model.md): prompt templates, letter readout, and the changes made to ms-swift.
- [docs/trn2_deployment.md](docs/trn2_deployment.md): serving Gemma-4-31B-it on a trn2.3xlarge with vLLM Neuron: setup, accuracy against GPU and HF, latency and throughput.
- [docs/sagemaker_handoff.md](docs/sagemaker_handoff.md): training as SageMaker training jobs, deploying a checkpoint as a SageMaker endpoint, request format and testing (in Chinese).
- [docs/metrics.md](docs/metrics.md): Capability, Intelligence, Calibration, TVD and the `distill_rps` loss.

## References

- Geuter, Cheng, Alvarez-Melis. *Releasing the Inner Jev: A Simple Recipe for Open Decision Models.* [arXiv 2610.17205](https://arxiv.org/abs/2610.17205)
- [ms-swift](https://github.com/modelscope/ms-swift) · [decider](https://github.com/Mapika/decider) · [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions)

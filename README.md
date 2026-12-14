# Decision Model

A Jev-style **decision model**: given a state (text, a JSON record or a conversation) and a typed question (one of N options, yes/no, or a level on a scale), it returns a calibrated probability for every option. It takes **one forward pass and one output token**: each option is written behind a letter, and the letter logits, plus a trained bias and divided by a fitted temperature, give the probabilities.

We fine-tune Gemma-4-31B-it and Qwen3.5 2B/4B/9B with LoRA on Jeff's DecisionBank-260k, using a vendored, modified [ms-swift](https://github.com/modelscope/ms-swift), as a SageMaker training job. The model serves with vLLM from a SageMaker endpoint or, for Gemma-4-31B-it, from AWS Trainium2 with vLLM Neuron.

## Best results

Gemma-4-31B-it + LoRA r32, Jeff 1.1 schedule, cross-entropy loss, step 800 (`jeff_gemma4_31b_j11_ce/checkpoint-800`), `generic_decision_chat` prompt:

| Benchmark | Metric | With temperature fitting | Without (T = 1) | For reference |
|---|---|---:|---:|---|
| [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions) (2,352 items) | Capability (Intelligence / Calibration) | **88.9** (82.4 / 95.4) | 87.7 (82.4 / 93.0) | Jeff-1.1-Large 89.0, StartLux-Decision v1.1 27B 88.5, Jeff-1.0-Large 85.1, Jev 1.13 80.1 |
| JevBench public (231 items) | Capability (Intelligence / Calibration) | **83.5** (79.7 / 87.3) | 83.8 (79.7 / 87.9) | |
| [DecisionPivot](https://huggingface.co/datasets/startlux-models/DecisionPivot) v1.1, core track (13 families) | accuracy / pair accuracy / auto_at_5 | | **72.4** / 46.1 / 42.5 | Perplexity Decider v1.1 (27B) 83.4 / 70.1 / 72.3; StartLux-Decision v1.1 27B 71.7 / 46.3 / 41.8 |
| DecisionPivot v1.1, reference track | total (mean of 7 layers) | | **56.8** (34 of 35 tasks) | StartLux-Decision v1.1 27B 57.5, Perplexity Decider v1.1 57.1, Jev 1.13 55.2 |

OpenDecisions and JevBench: 8× H200, 1 November 2026. DecisionPivot: 8× H100, 10 December 2026, its own `score.py`, without `browsesafe`. Run-to-run noise is about 1–2 OpenDecisions points.

**Temperature fitting.** One temperature T per question type scales the confidence, never the top answer. It is fitted on held-out data ([docs/data.md](docs/data.md#calibration-set)): yes/no 0.99, score 1.00, choice 1.28. The step-800 checkpoint stores T = 1, so set `"temperatures": {"noul": 0.99, "choice": 1.28, "score": 1.0}` in its `scoring_head.json` before deploying it. All runs, ablations and the H100 rerun: [docs/evaluation.md](docs/evaluation.md).

## Training on SageMaker

Upload the data and base model to S3, build the training (ms-swift) and serving (vLLM) images, and submit a job.

```bash
export SAGEMAKER_ROLE_ARN=<SageMaker execution role ARN>      # {account} and {region} are filled in by the scripts
B=s3://sagemaker-us-east-1-<account>/decision-model
scripts/fetch_jeff_data.sh train                               # DecisionBank (1.8 GB)
python3 -I scripts/make_jeff_val.py --bank data/train/DecisionBank/data/DecisionBank-625k --out data/val/DecisionBank-heldout
python3 scripts/jeff_to_swift.py --out data/jeff_swift --train_only
aws s3 cp --recursive data/jeff_swift $B/data/jeff_swift/
aws s3 sync ~/models/Qwen3.5-2B $B/models/Qwen3.5-2B/          # base models (4.3 GB and 62 GB)
aws s3 sync ~/models/gemma-4-31B-it $B/models/gemma-4-31B-it/
REGIONS=us-east-1 DOCKER="sudo docker" sagemaker/build_and_push.sh v4
# -> ECR decision-model-sagemaker:v4 (training) and decision-model-sagemaker-serve:v4 (serving)
```

Qwen3.5-2B with the default recipe (800 steps, learning rate 1e-4, cross-entropy + 0.5 × RPS):

```bash
python sagemaker/submit_training_job.py --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v4" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/Qwen3.5-2B/" \
    --data-s3  "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p4d.24xlarge:8,us-east-1/ml.g6e.12xlarge:8 --race --wait \
    --job-name decision-qwen35-2b -- --group_by_length true
```

Gemma-4-31B-it with the recipe behind the best results (cross-entropy only, LoRA on the language model):

```bash
python sagemaker/submit_training_job.py --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v4" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/gemma-4-31B-it/" \
    --data-s3  "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p5.48xlarge:4,us-east-1/ml.p4de.24xlarge:4 --race --wait --job-name decision-gemma4-31b \
    -- --group_by_length true --max_steps 1500 --warmup_steps 250 \
    --lr_scheduler_kwargs '{"num_decay_steps": 100, "decay_type": "cosine"}' --learning_rate 2e-5 --loss_type scoring \
    --target_regex '^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
```

- `--race` submits to all listed instance types at once; the first to get capacity runs. `:8` / `:4` is questions per GPU (192 per step). Arguments after `--` go to `swift sft`.
- Checkpoints sync to `$B/jobs/<job>/checkpoints/run/checkpoint-<step>/` every 100 steps; a spot-interrupted job resumes from the latest one.
- Gemma-4-31B-it has not run as a SageMaker job yet; the 31B results come from an 8× H200 host with the same image (`scripts/run_jeff_experiment.sh`).
- Quotas, monitoring, overrides and the Qwen3.5-2B reference run: [docs/sagemaker.md](docs/sagemaker.md). The recipe: [docs/training.md](docs/training.md).

## Inference on SageMaker

The endpoint runs one vLLM server per GPU behind `sagemaker/serve.py`, which renders the prompt and applies the letter head. `deploy_endpoint.py` returns once the endpoint is InService. The base or merged model must be in the endpoint's region.

Qwen3.5-2B: give the base model and the checkpoint; the server merges the LoRA at start-up.

```bash
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-2 \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --checkpoint-s3 $B/jobs/<job>/checkpoints/run/checkpoint-800/ \
    --base-model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/Qwen3.5-2B/" \
    --instance-type ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge
```

Gemma-4-31B-it: merge the LoRA once (62 GB), upload the merged model and pass the fitted temperatures:

```bash
python3 neuron/merge_lora.py --base ~/models/gemma-4-31B-it --adapter <checkpoint-800> --out ~/models/gemma4-31b-decision
aws s3 sync ~/models/gemma4-31b-decision $B/models/gemma4-31b-decision/
python sagemaker/deploy_endpoint.py --name decision-gemma4-31b --region us-east-1 \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --merged-model-s3 $B/models/gemma4-31b-decision/ --instance-type ml.p5.48xlarge \
    --temperatures '{"noul": 0.99, "choice": 1.28, "score": 1.0}'
```

Watch the start-up (a healthy one prints `merged`, `vLLM replica(s)` and `ready`), test, call and delete:

```bash
EP=decision-qwen35-2b; R=us-east-2         # Gemma-4-31B-it: EP=decision-gemma4-31b; R=us-east-1
aws logs tail /aws/sagemaker/Endpoints/$EP --region $R --follow | grep --line-buffered "\[serve\]\|rror"
python sagemaker/test_endpoint.py --endpoint $EP --region $R \
    --val-file data/jeff_swift/val.jsonl --n 512        # examples, error handling, accuracy, latency: ALL CHECKS PASSED
aws sagemaker-runtime invoke-endpoint --region $R --endpoint-name $EP \
    --content-type application/json --cli-binary-format raw-in-base64-out \
    --body '{"id": "t1", "state": "Text 1: How do I reset my password?\nText 2: How can I change my password?",
             "question": {"type": "noul", "instructions": "Are these two questions asking the same thing?"}}' /dev/stdout
python sagemaker/deploy_endpoint.py --name $EP --region $R --delete     # endpoints bill by the hour; S3 files stay
```

From Python:

```python
import boto3, json
rt = boto3.client("sagemaker-runtime", region_name="us-east-2")   # Gemma-4-31B-it: us-east-1
body = {"instances": [
    {"id": "q1", "state": "Review: The food was cold and the waiter ignored us for 40 minutes.",
     "question": {"type": "score", "instructions": "How positive is this review?",
                  "criteria": ["very negative", "negative", "neutral", "positive", "very positive"]}},
    {"id": "q2", "state": "Which part of a plant produces food?",
     "questions": [{"kind": "choice", "question": "Which option is correct?", "options": ["stem", "leaf", "flower", "root"]}]}]}
r = rt.invoke_endpoint(EndpointName="decision-qwen35-2b", ContentType="application/json",   # or decision-gemma4-31b
                       Body=json.dumps(body))
for p in json.loads(r["Body"].read())["predictions"]:
    print(p["id"], p["answer"], dict(zip(p["keys"], [round(x, 3) for x in p["probs"]])))
```

Request and response (one item, a list, or `{"instances": [...]}`; a malformed request gets HTTP 400):

```json
{"instances": [{"id": "t1", "state": {"ticket": "My card was charged twice for the same order #4411.", "customer_tier": "gold"},
                "question": {"type": "choice", "instructions": "Which team should handle this ticket?",
                             "criteria": {"billing": "payments, refunds, charges", "shipping": "delivery and tracking",
                                          "technical": "app or website problems"}}}]}

{"predictions": [{"id": "t1", "kind": "choice", "keys": ["billing", "shipping", "technical"],
                  "probs": [0.995, 0.001, 0.004], "answer": "billing"}]}
```

The response above is from the Qwen3.5-2B endpoint (ml.g6e.xlarge, us-east-2, 11 December 2026): 91–95 ms for one question per request. Gemma-4-31B-it has not been deployed as an endpoint yet; at 25 questions/s per H100, an ml.p5.48xlarge with 8 replicas would answer about 200 per second. Options, capacity and limits: [docs/sagemaker.md](docs/sagemaker.md#inference).

## Inference on AWS Trainium2

Gemma-4-31B-it runs with vLLM Neuron on one `trn2.3xlarge` chip (TP=4) or over two chips (`NEURON_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TP=8`). Merge the LoRA first.

```bash
VENV=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0
sudo $VENV/bin/pip install --no-deps --no-build-isolation -e neuron/gemma4
$VENV/bin/python neuron/merge_lora.py --base ~/models/gemma-4-31B-it --adapter <checkpoint> --out ~/models/gemma4-31b-decision
neuron/serve_gemma4_decision.sh ~/models/gemma4-31b-decision
$VENV/bin/python neuron/decision_client.py --model ~/models/gemma4-31b-decision \
    --head ~/models/gemma4-31b-decision/scoring_head.json --out outputs/neuron/od
```

`neuron/gemma4` packs up to 8 prompts into one prefill step. Zero-shot OpenDecisions Capability is 72.9 on one or two chips, against 72.7 on GPU. Setup, accuracy and benchmarks: [docs/trn2_deployment.md](docs/trn2_deployment.md).

## Speed and cost per chip

The merged Gemma-4-31B-it in BF16, one model per chip (plus one Trainium2 server over two chips), same client on every chip.

| Chip (instance) | Engine | Latency at 512 tokens | OpenDecisions questions/s (sustained) | Prompt tokens/s, saturated | USD per 1M decisions (sustained) |
|---|---|---:|---:|---:|---:|
| H100 (p5.48xlarge, one GPU) | vLLM 0.32.0 | 57 ms | 25.3 | 10,578 | $76 on demand |
| H200 (p5en.48xlarge, one GPU) | vLLM 0.32.0 | 56 ms | 25.8 | 10,283 | $85 on demand |
| RTX Pro 6000 (g7e.4xlarge) | vLLM 0.32.0 | 103 ms | 13.8 | 5,789 | $81 on demand |
| Trainium2, 1 chip (trn2.3xlarge) | vLLM Neuron 0.32.0.1.3.0 | 134 ms | 9.8 (8.1) | 4,462 | $63 ($77), Capacity Block |
| Trainium2, 2 chips (one server, TP=8) | vLLM Neuron 0.32.0.1.3.0 | 82 ms | 18.3 (15.6) | 8,371 | $68 ($80), Capacity Block |

A decision is compute-bound, so H100 and H200 are equally fast; 8 servers on a p5en.48xlarge answer 205.7 questions/s. Two Trainium2 chips are 1.33 times as fast as an RTX Pro 6000 (1.13 times sustained), and Trainium2 costs about as much per decision as the GPUs. The GPUs were measured in short runs only. Method and details: [docs/speed.md](docs/speed.md).

![Speed per chip](results/benchmark/chips.png)

## Documentation

| Document | Content |
|---|---|
| [docs/training.md](docs/training.md) | training recipe, Gemma-4-31B-it settings, time and memory |
| [docs/data.md](docs/data.md) | training, validation and evaluation data |
| [docs/evaluation.md](docs/evaluation.md) | evaluation suite, metrics, temperature cases, all results |
| [docs/model.md](docs/model.md) | prompt templates, letter readout, ms-swift changes |
| [docs/sagemaker.md](docs/sagemaker.md) | SageMaker training jobs and endpoints (handoff notes in Chinese: [docs/sagemaker_handoff.md](docs/sagemaker_handoff.md)) |
| [docs/trn2_deployment.md](docs/trn2_deployment.md) | Trainium2 with vLLM Neuron: setup, accuracy, performance |
| [docs/speed.md](docs/speed.md) | speed and cost per chip: benchmarks, stress test, prices |

## Repository layout

| Path | Content |
|---|---|
| `ms-swift/` | vendored ms-swift (upstream `5c7f3ae`, Apache-2.0) with the decision-model changes |
| `scripts/` | data preparation, training launcher, evaluation and scoring |
| `sagemaker/` | SageMaker image, training entry, inference server, submit, deploy, test |
| `neuron/` | Trainium2 serving, benchmarks (also used on GPUs), LoRA merge |
| `results/benchmark/` | speed measurements per chip, the figure and tables |
| `decision_records/` | Jev requests to decision records, with [decider](https://github.com/Mapika/decider)'s prompt mapping (`jev_mapping.py`, Apache-2.0) |
| `docker/` | training and evaluation image |
| `tests/` | unit tests |

## References

- Geuter, Cheng, Alvarez-Melis. *Releasing the Inner Jev: A Simple Recipe for Open Decision Models.* [arXiv 2610.17205](https://arxiv.org/abs/2610.17205)
- [ms-swift](https://github.com/modelscope/ms-swift) · [decider](https://github.com/Mapika/decider) · [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions) · [DecisionPivot](https://huggingface.co/datasets/startlux-models/DecisionPivot)

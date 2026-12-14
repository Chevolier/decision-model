# Decision Model

A Jev-style **decision model**: given a state (text, a JSON record or a conversation) and a typed question (one of N options, yes/no, or a level on a scale), it returns a calibrated probability for every option. The answer comes from **one forward pass and one output token**: each option is written behind a letter, and the model's letter logits at the last prompt token, plus a trained bias and divided by a fitted temperature, give the option probabilities.

We fine-tune open chat models (Gemma-4-31B-it, Qwen3.5 2B/4B/9B) with LoRA on Jeff's DecisionBank-260k, using a vendored, modified [ms-swift](https://github.com/modelscope/ms-swift). Training runs as an Amazon SageMaker training job. The trained model serves with vLLM from a SageMaker real-time endpoint or, for Gemma-4-31B-it, from AWS Trainium2 with vLLM Neuron.

## Best results

Gemma-4-31B-it + LoRA r32, Jeff 1.1 schedule, cross-entropy loss, step 800 (`jeff_gemma4_31b_j11_ce/checkpoint-800`), with the `generic_decision_chat` prompt:

| Benchmark | Metric | With temperature fitting | Without (T = 1) | For reference |
|---|---|---:|---:|---|
| [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions) (2,352 items) | Capability (Intelligence / Calibration) | **88.9** (82.4 / 95.4) | 87.7 (82.4 / 93.0) | Jeff-1.1-Large 89.0, StartLux-Decision v1.1 27B 88.5, Jeff-1.0-Large 85.1, Jev 1.13 80.1 |
| JevBench public (231 items) | Capability (Intelligence / Calibration) | **83.5** (79.7 / 87.3) | 83.8 (79.7 / 87.9) | |
| [DecisionPivot](https://huggingface.co/datasets/startlux-models/DecisionPivot) v1.1, core track (13 families) | accuracy / pair accuracy / auto_at_5 | | **72.4** / 46.1 / 42.5 | Perplexity Decider v1.1 (27B) 83.4 / 70.1 / 72.3; StartLux-Decision v1.1 27B 71.7 / 46.3 / 41.8 |
| DecisionPivot v1.1, reference track | total (mean of 7 layers) | | **56.8** (34 of 35 tasks) | StartLux-Decision v1.1 27B 57.5, Perplexity Decider v1.1 57.1, Jev 1.13 55.2 |

OpenDecisions and JevBench: 8× H200, 1 November 2026 (a rerun on 8× H100 gave 88.5 / 87.5 and 82.6 / 83.7, numerical noise between GPUs). DecisionPivot: 8× H100, 10 December 2026, with the benchmark's own `score.py`; its reference total leaves out `browsesafe`, where 13 of 1,000 pages were too long to fit in 80 GB of GPU memory. Run-to-run noise is about 1–2 OpenDecisions points.

**Temperature fitting.** A temperature T divides the letter logits of one question type before the softmax: it changes how confident the probabilities are, never the top answer. After training, one T per type is fitted on held-out data, never on a benchmark: yes/no (0.99) and score (1.00) on the 3,884 validation questions, and choice (1.28) by NLL on 3,300 choice questions from decider's held-out tasks ([docs/data.md](docs/data.md#calibration-set)). The trained model is overconfident on hard choice questions, which OpenDecisions' choice calibration scores, so the higher choice T raises OpenDecisions Calibration from 93.0 to 95.4; on JevBench public it lowers Calibration slightly (87.9 to 87.3). DecisionPivot is scored without temperature fitting. The servers read the temperatures from the checkpoint's `scoring_head.json`; the best checkpoint (step 800) stores T = 1, so set `"temperatures": {"noul": 0.99, "choice": 1.28, "score": 1.0}` there before deploying it. All runs, ablations and temperature cases: [docs/evaluation.md](docs/evaluation.md).

## Training on SageMaker

Training jobs and endpoints use two images: the training image (ms-swift) and the serving image (vLLM). Put the data and the base model in S3, build and push the images, and submit a job. With `--race` the job is submitted to several instance types and regions at once; the first one that gets capacity runs and the others are stopped.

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

Gemma-4-31B-it with the recipe behind the best results (the Jeff 1.1 schedule, cross-entropy only; the results use step 800), LoRA restricted to the language model (Gemma 4 loads its vision tower too):

```bash
python sagemaker/submit_training_job.py --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v4" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/gemma-4-31B-it/" \
    --data-s3  "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p5.48xlarge:4,us-east-1/ml.p4de.24xlarge:4 --race --wait --job-name decision-gemma4-31b \
    -- --group_by_length true --max_steps 1500 --warmup_steps 250 \
    --lr_scheduler_kwargs '{"num_decay_steps": 100, "decay_type": "cosine"}' --learning_rate 2e-5 --loss_type scoring \
    --target_regex '^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
```

- `:8` / `:4` in `--instance-type` is the number of questions per GPU; gradient accumulation keeps 192 questions per step. Arguments after `--` go to `swift sft`.
- Checkpoints sync to `$B/jobs/<job>/checkpoints/run/checkpoint-<step>/` every 100 steps. After a spot interruption the job resumes from the latest one.
- Qwen3.5-2B ran as this job on 11 December 2026: ml.p4d.24xlarge (8× A100 40 GB) got capacity in 8.5 minutes (p5 and p4de were refused for quota), and 800 steps took 45 minutes (2,801 billable seconds). Val accuracy went from 0.744 at step 100 to 0.836 at step 800.
- The 31B results were trained with the Gemma recipe on an 8× H200 GPU host with the repository's training image (`scripts/run_jeff_experiment.sh`, about 9.5 s per step); Gemma-4-31B-it has not been run as a SageMaker job yet.
- Instance quotas, monitoring, recipe overrides and outputs: [docs/sagemaker.md](docs/sagemaker.md). The recipe in detail: [docs/training.md](docs/training.md).

## Inference on SageMaker

The endpoint serves the model with **vLLM**: one vLLM server per GPU (a full model on each GPU) behind a small front end (`sagemaker/serve.py`) that answers SageMaker's `/ping` and `/invocations`. A decision is one prefill and one output token; the front end renders the prompt, asks vLLM for the next-token log-probabilities and applies the trained letter head, the same code path as the benchmarks in [docs/speed.md](docs/speed.md).

**1. Deploy.** `deploy_endpoint.py` returns once the endpoint is InService (about 9 minutes for Qwen3.5-2B) and tries the next `--instance-type` when one has no capacity or quota. The base or merged model must be in the endpoint's region.

Qwen3.5-2B: give the base model and the checkpoint; the server merges the LoRA into the base weights at start-up.

```bash
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-2 \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --checkpoint-s3 $B/jobs/<job>/checkpoints/run/checkpoint-800/ \
    --base-model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/Qwen3.5-2B/" \
    --instance-type ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge
```

Gemma-4-31B-it: merge the LoRA once (62 GB of weights), upload the merged model and serve one replica per GPU; `--temperatures` sets the fitted temperatures (the step-800 checkpoint stores T = 1):

```bash
python3 neuron/merge_lora.py --base ~/models/gemma-4-31B-it --adapter <checkpoint-800> --out ~/models/gemma4-31b-decision
aws s3 sync ~/models/gemma4-31b-decision $B/models/gemma4-31b-decision/
python sagemaker/deploy_endpoint.py --name decision-gemma4-31b --region us-east-1 \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --merged-model-s3 $B/models/gemma4-31b-decision/ --instance-type ml.p5.48xlarge \
    --temperatures '{"noul": 0.99, "choice": 1.28, "score": 1.0}'
```

**2. Watch the start-up, test, call and delete.** The log group appears when the container starts, about 5 minutes after creation. A healthy start prints `merged`, `vLLM replica(s)` and `ready`; after `start-up failed` the error is in the lines above, and SageMaker keeps restarting the container for up to 20 minutes before it fails the endpoint, so read the log rather than wait.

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

**Request and response** (one item, a list, or `{"instances": [...]}`; a malformed request gets HTTP 400, a `ModelError` through SageMaker):

```json
{"instances": [{"id": "t1", "state": {"ticket": "My card was charged twice for the same order #4411.", "customer_tier": "gold"},
                "question": {"type": "choice", "instructions": "Which team should handle this ticket?",
                             "criteria": {"billing": "payments, refunds, charges", "shipping": "delivery and tracking",
                                          "technical": "app or website problems"}}}]}

{"predictions": [{"id": "t1", "kind": "choice", "keys": ["billing", "shipping", "technical"],
                  "probs": [0.995, 0.001, 0.004], "answer": "billing"}]}
```

- Qwen3.5-2B ran as this endpoint on 11 December 2026 (ml.g6e.xlarge, one L40S, us-east-2): InService 9 minutes after it was created, val accuracy 0.836 on 1,024 questions (the training job: 0.836), 91–95 ms for one question per request, and 49–57 questions/s with 16 questions per request (5–6 times the previous TransformersEngine server) and 64 with 128. The response above is from that endpoint.
- The base model (or merged model) must be in the endpoint's region; the checkpoint can be anywhere. Endpoint capacity is only known after creation: in us-east-1 no ml.g6e.xlarge or ml.g5.xlarge was available that day, so deploy in another region (us-east-2 had capacity at once). The host image defaults to one with NVIDIA driver 580, which the CUDA 13 vLLM image needs (`--ami-version`).
- Gemma-4-31B-it has not been deployed as an endpoint yet. The same vLLM server on one H100 takes 57 ms per decision at 512 prompt tokens and answers 25 OpenDecisions questions/s, so an ml.p5.48xlarge with 8 replicas would answer about 200 per second ([docs/speed.md](docs/speed.md)).
- Request format, server options and limits: [docs/sagemaker.md](docs/sagemaker.md#inference).

## Inference on AWS Trainium2

Gemma-4-31B-it runs as a decision model on one `trn2.3xlarge` (one Trainium2 chip, TP=4) with vLLM Neuron, or as one server over two chips (`NEURON_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TP=8`). The server returns the next-token log-probabilities and the client applies the letter head; a trained LoRA checkpoint is merged into the base weights first.

```bash
VENV=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0
sudo $VENV/bin/pip install --no-deps --no-build-isolation -e neuron/gemma4
$VENV/bin/python neuron/merge_lora.py --base ~/models/gemma-4-31B-it --adapter <checkpoint> --out ~/models/gemma4-31b-decision
neuron/serve_gemma4_decision.sh ~/models/gemma4-31b-decision
$VENV/bin/python neuron/decision_client.py --model ~/models/gemma4-31b-decision \
    --head ~/models/gemma4-31b-decision/scoring_head.json --out outputs/neuron/od
```

With the base model (zero-shot), OpenDecisions Capability is 72.9 on one Trainium2 chip and on two, against 72.7 on GPU. On one chip a decision takes 78 ms at 128 prompt tokens, 134 ms at 512 and 407 ms at 2,048, and the chip answers about 9.8 OpenDecisions questions per second in short runs and 8.1 sustained over 5 minutes; two chips take 62, 82 and 238 ms and answer 18.3 per second (15.6 sustained). The Gemma 4 model in `neuron/gemma4` packs up to 8 prompts into one prefill step (vLLM Neuron runs one) and runs the packed step's attention with the nkilib flash attention kernel. The LoRA merge reproduces the trained checkpoint: the merged ce/checkpoint-800 served by vLLM on a GPU scores 87.7 on OpenDecisions at T = 1, the same as the unmerged evaluation. Setup, accuracy checks and benchmarks: [docs/trn2_deployment.md](docs/trn2_deployment.md).

## Speed and cost per chip

The merged Gemma-4-31B-it decision model, one full model per chip (and one Trainium2 run over two chips), all BF16, every chip measured with the same client: `/v1/completions` with the prompt as token ids and one output token.

| Chip (instance) | Engine | Latency at 512 tokens | OpenDecisions questions/s (sustained) | Prompt tokens/s, saturated | USD per 1M decisions (sustained) |
|---|---|---:|---:|---:|---:|
| H100 (p5.48xlarge, one GPU) | vLLM 0.32.0 | 57 ms | 25.3 | 10,578 | $76 on demand |
| H200 (p5en.48xlarge, one GPU) | vLLM 0.32.0 | 56 ms | 25.8 | 10,283 | $85 on demand |
| RTX Pro 6000 (g7e.4xlarge) | vLLM 0.32.0 | 103 ms | 13.8 | 5,789 | $81 on demand |
| Trainium2, 1 chip (trn2.3xlarge) | vLLM Neuron 0.32.0.1.3.0 | 134 ms | 9.8 (8.1) | 4,462 | $63 ($77), Capacity Block |
| Trainium2, 2 chips (one server, TP=8) | vLLM Neuron 0.32.0.1.3.0 | 82 ms | 18.3 (15.6) | 8,371 | $68 ($80), Capacity Block |

- A decision is one prefill, so it is compute-bound: the H100 and H200 are equally fast. Each GPU saturates at 8–16 requests in flight, and beyond that latency only grows.
- One server per GPU scales linearly: 8 servers on a p5en.48xlarge answer 205.7 OpenDecisions questions/s, about 740,000 decisions per hour.
- Two Trainium2 chips in one server are 1.33 times as fast as an RTX Pro 6000 on OpenDecisions prompts (1.13 times sustained) and reach 72% of an H100 (62% sustained); one chip reaches 72% of an RTX Pro 6000 (59% sustained). Per decision Trainium2 costs about as much as the GPUs. Under sustained load the chip's power management settles 10–20% below the short-run speed; the GPUs were measured in short runs only. Packing prompts into one prefill step, an NKI attention kernel and a compiler-friendly MLP took one chip from 5.2 to 9.8 questions/s (3.6 with the contrib model as shipped, [docs/trn2_deployment.md](docs/trn2_deployment.md#performance)).
- Method, latency against prompt length, the stress test up to 128 concurrent requests, and prices: [docs/speed.md](docs/speed.md).

![Speed per chip](results/benchmark/chips.png)

## Documentation

| Document | Content |
|---|---|
| [docs/training.md](docs/training.md) | the training recipe, the Gemma-4-31B-it settings behind the results, outputs, time and memory |
| [docs/data.md](docs/data.md) | training, validation and evaluation data, and how they are built |
| [docs/evaluation.md](docs/evaluation.md) | the evaluation suite, metrics, temperature cases, DecisionPivot, and every result |
| [docs/model.md](docs/model.md) | prompt templates, the letter readout and other heads, and what was changed in ms-swift |
| [docs/sagemaker.md](docs/sagemaker.md) | SageMaker training jobs and endpoints; full handoff notes in Chinese: [docs/sagemaker_handoff.md](docs/sagemaker_handoff.md) |
| [docs/trn2_deployment.md](docs/trn2_deployment.md) | serving on Trainium2 with vLLM Neuron: setup, accuracy, latency and throughput |
| [docs/speed.md](docs/speed.md) | speed and cost per chip (H100, H200, RTX Pro 6000, Trainium2 on one and two chips): serving with vLLM, benchmarks, stress test, prices |

## Repository layout

| Path | Content |
|---|---|
| `ms-swift/` | vendored ms-swift (upstream `5c7f3ae`, Apache-2.0) with the decision-model changes |
| `scripts/` | data preparation, the training launcher, evaluation and scoring |
| `sagemaker/` | the SageMaker image, training entry point, inference server, job submission, deployment and test |
| `neuron/` | Trainium2 serving: the Gemma 4 model for vLLM Neuron, server script, client, benchmark and stress test (also used on GPUs), LoRA merge, measured results |
| `results/benchmark/` | speed measurements per chip (`bench.json`, `stress.json`), the comparison figure and tables |
| `decision_records/` | conversion of Jev requests into ms-swift decision records, with [decider](https://github.com/Mapika/decider)'s Jev prompt mapping (`jev_mapping.py`, Apache-2.0) |
| `docker/` | the training and evaluation image |
| `tests/` | unit tests |

## References

- Geuter, Cheng, Alvarez-Melis. *Releasing the Inner Jev: A Simple Recipe for Open Decision Models.* [arXiv 2610.17205](https://arxiv.org/abs/2610.17205)
- [ms-swift](https://github.com/modelscope/ms-swift) · [decider](https://github.com/Mapika/decider) · [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions) · [DecisionPivot](https://huggingface.co/datasets/startlux-models/DecisionPivot)

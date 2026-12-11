# SageMaker: training jobs and endpoints

The decision model trains as a SageMaker **training job** and serves from a SageMaker **real-time endpoint**, with one image for both. Every command below was run end to end with Qwen3.5-2B on 9 and 10 December 2026. The full handoff notes, including the resources that exist today and a measured endpoint log, are in Chinese: [sagemaker_handoff.md](sagemaker_handoff.md).

| File | Role |
|---|---|
| `sagemaker/Dockerfile` | `decision-model:latest` ([docker/Dockerfile](../docker/Dockerfile)) plus the dataset plugin, record conversion, training entry and server |
| `sagemaker/build_and_push.sh` | builds the image and pushes it to ECR in each region, in the manifest format endpoints accept |
| `sagemaker/submit_training_job.py` | submits a training job; `--race` submits to several instance types and regions and keeps the first that starts |
| `sagemaker/train_entry.sh` | the job's entry point: maps the input channels, runs `swift sft`, resumes from the latest checkpoint, exports the model |
| `sagemaker/deploy_endpoint.py` | creates, updates in place, or deletes an endpoint |
| `sagemaker/serve.py` | the inference server (FastAPI: `GET /ping`, `POST /invocations`, port 8080) |
| `sagemaker/test_endpoint.py` | tests an endpoint or a local container: examples, error handling, accuracy and latency on val |

## Setup

You need the AWS CLI with access to SageMaker, S3 and ECR; Python with `boto3` and the `hf` CLI; Docker; and `skopeo` (used by `build_and_push.sh`).

```bash
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export SAGEMAKER_ROLE_ARN=<a role with AmazonSageMakerFullAccess>    # read by submit_training_job.py and deploy_endpoint.py
R=us-east-1; B=s3://sagemaker-$R-$ACCOUNT/decision-model

# data and base model, once per region (SageMaker only reads from its own region)
scripts/fetch_jeff_data.sh train
python3 -I scripts/make_jeff_val.py --bank data/train/DecisionBank/data/DecisionBank-625k --out data/val/DecisionBank-heldout
python3 scripts/jeff_to_swift.py --out data/jeff_swift --train_only        # train 261,561 rows, val 3,884
aws s3 cp --recursive data/jeff_swift $B/data/jeff_swift/
hf download Qwen/Qwen3.5-2B --local-dir ~/models/Qwen3.5-2B && aws s3 sync --exclude ".cache/*" ~/models/Qwen3.5-2B $B/models/Qwen3.5-2B/

# image: rebuild after changing ms-swift/, sagemaker/, scripts/ or decision_records/
DOCKER="sudo docker" sagemaker/build_and_push.sh v3                       # SKIP_BASE=1 reuses decision-model:latest
```

The image is about 45 GB. `build_and_push.sh` pushes `<tag>-oci` first and rewrites it as `<tag>` in the Docker v2 manifest format: training jobs accept either, but endpoints only accept v2. Always use the tag without `-oci`.

## Training

```bash
python sagemaker/submit_training_job.py \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v3" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/Qwen3.5-2B/" \
    --data-s3  "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p5.48xlarge:16,us-east-1/ml.p4de.24xlarge:16,us-east-2/ml.g6e.12xlarge:8 \
    --race --job-name decision-qwen35-2b -- --group_by_length true
```

- `--instance-type` takes `[region/]type[:questions per GPU]`. Without `--race`, the types are tried in order (with `--wait`). `--spot` uses managed spot; an interrupted job resumes from the latest checkpoint.
- The recipe is the same as on a GPU host ([training.md](training.md#the-recipe)): `generic_decision_chat`, LoRA r32, `distill_rps`, lr 1e-4, 192 questions per step, 800 steps, a checkpoint every 100 steps, temperatures fitted on val at the end. Arguments after `--` go to `swift sft`:

| To | Add after `--` |
|---|---|
| train 1500 steps | `--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}'` |
| smoke-test in minutes | `--max_steps 20 --warmup_steps 10 --lr_scheduler_kwargs '{"num_decay_steps": 5, "decay_type": "cosine"}' --eval_steps 10 --save_steps 10` |
| train Gemma-4-31B-it | `--learning_rate 2e-5 --target_regex '^model\.language_model\.layers\.\d+\.(self_attn\.(q\|k\|v\|o)_proj\|mlp\.(gate\|up\|down)_proj)$'` at 4 questions per GPU on 80 GB GPUs (not yet run on SageMaker) |
| use another template | `--env TEMPLATE=generic_decision` (the server reads the template from the checkpoint) |

- **Quotas.** The Service Quotas console is not reliable: `CreateTrainingJob` rejected instance types the console showed quota for. Submitting is the only reliable test, and a rejected submission costs nothing. Being accepted does not mean capacity: in our race, p4de started within 4 minutes and the other types waited over 20. Reliable H100/H200 capacity needs a quota increase or a training plan.
- **Monitoring.** `aws logs tail /aws/sagemaker/TrainingJobs --region $R --log-stream-name-prefix <job> --follow`. The first step takes about 160 s (kernel compilation).
- **Outputs** in `$B/jobs/<job>/`: `checkpoints/run/checkpoint-<n>/` (LoRA, letter biases, `scoring_head.json`, optimizer state; synced during training) and `output/model.tar.gz` (the last checkpoint and logs).
- **Reference run:** Qwen3.5-2B on 8× A100 80 GB (ml.p4de.24xlarge), 800 steps in 39 minutes; val accuracy 0.646 before training and 0.834 after.
- The job does not run the benchmarks. Evaluate a checkpoint on a GPU host with `scripts/eval_decision_suite.sh` ([evaluation.md](evaluation.md)).

## Inference

```bash
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-1 \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v3" \
    --checkpoint-s3 $B/jobs/<job>/checkpoints/run/checkpoint-800/ --base-model-s3 $B/models/Qwen3.5-2B/ \
    --instance-type ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge
python sagemaker/test_endpoint.py --endpoint decision-qwen35-2b --region us-east-1 --val-file data/jeff_swift/val.jsonl --n 512
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-1 --delete     # endpoints bill by the hour
```

`deploy_endpoint.py` assembles `base/` and `adapter/` under `$B/endpoints/<name>/<timestamp>/`, creates the model and endpoint config, and creates the endpoint or updates it in place (no downtime). On a capacity error it tries the next instance type. Creating an endpoint takes 8–25 minutes, mostly pulling the image.

**Request** (`POST /invocations`, `application/json`): one item, a list, or `{"instances": [...]}`. Each item is a Jev / OpenDecisions question, or a decision record ([data.md](data.md#record-format)):

```json
{"instances": [
  {"id": "t1", "state": {"ticket": "My card was charged twice for order #4411."},
   "question": {"type": "choice", "instructions": "Which team should handle this ticket?",
                "criteria": {"billing": "payments, refunds, charges", "shipping": "delivery and tracking", "technical": "app or website problems"}}},
  {"id": "t2", "state": "Text 1: How do I reset my password?\nText 2: What are the steps to change my password?",
   "question": {"type": "noul", "instructions": "Are these two questions asking the same thing?"}},
  {"id": "t3", "state": "Review: The food was cold and the waiter ignored us for 40 minutes.",
   "question": {"type": "score", "instructions": "How positive is this review?",
                "criteria": ["very negative", "negative", "neutral", "positive", "very positive"]}}]}
```

**Response:** one prediction per question. `keys` names the options (choice labels, `false`/`true`, or level indices), `probs` are the calibrated probabilities, and `answer` is the most likely key. A malformed request returns HTTP 400 with `{"error": ...}`.

```json
{"predictions": [
  {"id": "t1", "kind": "choice", "keys": ["billing", "shipping", "technical"], "probs": [0.993, 0.001, 0.006], "answer": "billing"},
  {"id": "t2", "kind": "noul", "keys": ["false", "true"], "probs": [0.467, 0.533], "answer": "true"},
  {"id": "t3", "kind": "score", "keys": ["0", "1", "2", "3", "4"], "probs": [0.239, 0.688, 0.072, 0.001, 0.0], "answer": "1"}]}
```

- The server loads the base model and LoRA with ms-swift's `TransformersEngine`, reads the template from `args.json` and the head from `scoring_head.json`, and warms up before `/ping` turns healthy. It answers with the same code as the offline evaluation (`scripts/predict_decision_sets.py`).
- One batch runs on the GPU at a time. `MAX_BATCH_SIZE` (default 16; 2 for Gemma-4-31B-it on 80 GB, below) sets the questions per forward pass, `MAX_INSTANCES` (default 256) the questions per request.
- **Measured** (Qwen3.5-2B, checkpoint-800, one ml.g6e.xlarge): single question 95 ms median; batches of 16 at 1.4 s median, about 9 questions/s; val accuracy on 512 questions 0.820, the same as offline.

### Speed of Gemma-4-31B-it on H100

Measured on the GPU host (p5, 8× H100 80 GB), not on an endpoint, with the server's engine and code path: `scripts/bench_decision_gpu.py` (ms-swift `TransformersEngine`, bf16, LoRA not merged, the trained head; every timing includes the prompt encoding), checkpoint `jeff_gemma4_31b_j11_ce/checkpoint-800`. The measurements are those of the Trainium2 benchmark ([trn2_deployment.md](trn2_deployment.md#performance)), with the batch size in place of the concurrency. Full numbers: [sagemaker/results/bench_h100_ce800.json](../sagemaker/results/bench_h100_ce800.json).

```bash
python -I scripts/bench_decision_gpu.py --model <gemma-4-31B-it> --adapters <checkpoint> --template generic_decision_chat \
    --out outputs/bench/h100       # inside decision-model:latest, one GPU
```

**Latency of one decision against prompt length** (one question at a time, p50 of 5):

| Prompt tokens | 128 | 256 | 512 | 1024 | 2048 | 4000 |
|---|---:|---:|---:|---:|---:|---:|
| One H100 | 165 ms | 165 ms | 167 ms | 262 ms | 536 ms | 1116 ms |
| One Trainium2 chip (trn2.3xlarge, default buckets), for comparison | 166 ms | 194 ms | 260 ms | 393 ms | 699 ms | 1392 ms |

**Throughput on OpenDecisions prompts** (200 questions per batch size, in arrival order; prompts average about 425 tokens):

| Batch size | Questions/s | Prompt tokens/s | Latency p50 / p99 (a question waits for its batch) | Peak memory |
|---:|---:|---:|---:|---:|
| 1 | 5.48 | 2,357 | 168 / 315 ms | 63.8 GB |
| 2 | **6.47** | 2,693 | 271 / 661 ms | 63.8 GB |
| 4 | 5.85 | 2,467 | 743 / 1,132 ms | 64.8 GB |
| 8 | 5.57 | 2,346 | 1,363 / 2,232 ms | 70.7 GB |
| 16 | out of memory | | | |

- **Up to about 500 tokens a decision costs a fixed ~165 ms**; beyond that the H100 prefills about 3,600–3,900 tokens/s.
- **Batching barely helps**: a batch is padded to its longest prompt, and OpenDecisions prompts vary widely in length (up to 1,730 tokens). Batch 2 is best; batch 16 does not fit in 80 GB with these prompts, so serve the 31B model with `MAX_BATCH_SIZE` 2 (`deploy_endpoint.py --max-batch-size 2`; the default, 16, is meant for small models).
- **A whole p5 instance** (8 replicas, one per GPU, measured at the same time): 43.3 questions/s at batch 1 and 52.4 at batch 2, about 189,000 OpenDecisions-sized questions per hour. Each GPU ran as fast as alone.
- Against one Trainium2 chip (3.6 questions/s, about 13,000 per hour; zero-shot weights, which cost the same as merged LoRA weights), one H100 is 1.8× faster, and 1.0–1.6× faster per decision depending on the prompt length.
- **vLLM is about 4 times faster on the same H100.** With the LoRA merged and vLLM 0.32.0 serving the model, one H100 answers 25.3 OpenDecisions questions/s at concurrency 8 and takes 57 ms at 512 prompt tokens. An endpoint serving vLLM is not built yet; the comparison across chips is in [speed.md](speed.md).

## Limits

- **Large models.** Gemma-4-31B-it has 62 GB of bf16 weights and has not been deployed on SageMaker. On an instance with several GPUs, ms-swift splits the model over all of them (`device_map=auto`), and that path fails today in accelerate's device hooks on the scoring head's forward (a `RecursionError`, seen on a GPU host). Until that is fixed, a 31B endpoint needs the server to see a single GPU of 80 GB or more: the server's engine fits on one H100 at batch 2 (64 GB, [above](#speed-of-gemma-4-31b-it-on-h100)), but no endpoint has been created with it. The model can also be served from Trainium2 ([trn2_deployment.md](trn2_deployment.md)).
- **26 options at most** (A–Z); requests with more are refused.
- **Template and head are bound to the checkpoint.** A hand-assembled `adapter/` must contain `args.json` and `scoring_head.json`.
- **Two copies of the training defaults.** `sagemaker/train_entry.sh` and `scripts/train_swift_decision.sh` each hold the `swift sft` arguments; change both together.
- **Image name.** Images built before the project's rename are in the ECR repository `strands-decider-sagemaker` (tag `v2`). `build_and_push.sh` now pushes to `decision-model-sagemaker`.

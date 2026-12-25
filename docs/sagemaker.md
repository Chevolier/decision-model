# SageMaker: training jobs and endpoints

The model trains as a SageMaker **training job** (ms-swift image) and serves from a **real-time endpoint** (vLLM image). Every command below ran end to end with Qwen3.5-2B on 11 December 2026 (training in us-east-1, endpoint in us-east-2). Chinese handoff notes, with current resources and an endpoint log: [sagemaker_handoff.md](sagemaker_handoff.md).

| File | Role |
|---|---|
| `sagemaker/Dockerfile` | training image: `decision-model:latest` ([docker/Dockerfile](../docker/Dockerfile)) plus the dataset plugin and entry |
| `sagemaker/Dockerfile.serve` | serving image: `vllm/vllm-openai:v0.32.0` plus `serve.py`, `neuron/decision_neuron.py` (prompt, letter head) and `neuron/merge_lora.py` |
| `sagemaker/setup_iam.sh`, `sagemaker/iam/` | least-privilege execution role and operator policy (templates), instead of `AmazonSageMakerFullAccess` |
| `sagemaker/build_and_push.sh` | builds both images, pushes them to ECR in each region |
| `sagemaker/submit_training_job.py`, `train_entry.sh` | submit a job; inside it, run `swift sft`, resume, export |
| `sagemaker/deploy_endpoint.py` | creates, updates in place, or deletes an endpoint |
| `sagemaker/serve.py` | front end (FastAPI, port 8080: `GET /ping`, `POST /invocations`) |
| `sagemaker/test_endpoint.py` | tests an endpoint or local container |

## Setup

Reference code for experiments only; delete the resources when you are done. For development, test and production
use a least-privilege role, a VPC with network isolation, KMS encryption and AWS Secrets Manager for secrets
([README](../README.md#security-and-intended-use)).

Needs: the AWS CLI with the `DecisionModelOperator` policy (`sagemaker/setup_iam.sh`), Python with `boto3` and the `hf` CLI, Docker, and `skopeo` (`apt install skopeo`).

```bash
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
sagemaker/setup_iam.sh        # once (IAM admin): role DecisionModelSageMakerExecutionRole + policy DecisionModelOperator
# the scripts use that role; --role or SAGEMAKER_ROLE_ARN overrides it. Job and endpoint names must start with decision-
R=us-east-1; B=s3://sagemaker-$R-$ACCOUNT/decision-model

# data and base model, once per region (SageMaker only reads from its own region)
scripts/fetch_jeff_data.sh train
python3 -I scripts/make_jeff_val.py --bank data/train/DecisionBank/data/DecisionBank-625k --out data/val/DecisionBank-heldout
python3 scripts/jeff_to_swift.py --out data/jeff_swift --train_only        # train 261,561 rows, val 3,884
aws s3 cp --recursive data/jeff_swift $B/data/jeff_swift/
hf download Qwen/Qwen3.5-2B --local-dir ~/models/Qwen3.5-2B && aws s3 sync --exclude ".cache/*" ~/models/Qwen3.5-2B $B/models/Qwen3.5-2B/

# images: rebuild after changing ms-swift/, sagemaker/, scripts/, neuron/ or decision_records/
REGIONS=$R DOCKER="sudo docker" sagemaker/build_and_push.sh v4            # SKIP_BASE=1 reuses decision-model:latest
# -> decision-model-sagemaker:v4 (training) and decision-model-sagemaker-serve:v4 (serving); IMAGES=serve builds one
```

Image sizes in ECR: training about 45 GB, serving about 9.2 GB. The script pushes `<tag>-oci`, then rewrites it as `<tag>` with a Docker v2 manifest, the only format endpoints accept. Always use the tag without `-oci`.

## Training

```bash
python sagemaker/submit_training_job.py \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v4" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/Qwen3.5-2B/" \
    --data-s3  "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p4d.24xlarge:8,us-east-1/ml.g6e.12xlarge:8,us-east-1/ml.p5.48xlarge:16 \
    --race --wait --job-name decision-qwen35-2b -- --group_by_length true
```

- `--instance-type` takes `[region/]type[:questions per GPU]`. `--race` submits all and keeps the first to start; without it, types are tried in order (needs `--wait`). `--spot` uses managed spot; an interrupted job resumes from the latest checkpoint.
- Recipe as on a GPU host ([training.md](training.md#the-recipe)): `generic_decision_chat`, LoRA r32, `distill_rps`, lr 1e-4, 192 questions per step, 800 steps, a checkpoint every 100 steps, temperatures fitted on val. Arguments after `--` go to `swift sft`:

| To | Add after `--` |
|---|---|
| train 1500 steps | `--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}'` |
| smoke-test in minutes | `--max_steps 20 --warmup_steps 10 --lr_scheduler_kwargs '{"num_decay_steps": 5, "decay_type": "cosine"}' --eval_steps 10 --save_steps 10` |
| train Gemma-4-31B-it | `--learning_rate 2e-5 --target_regex '^model\.language_model\.layers\.\d+\.(self_attn\.(q\|k\|v\|o)_proj\|mlp\.(gate\|up\|down)_proj)$'` at 4 questions per GPU on 80 GB GPUs (not yet run on SageMaker) |
| use another template | `--env TEMPLATE=generic_decision` (offline evaluation only: the endpoint serves `generic_decision_chat` checkpoints) |

- **Quotas.** The Service Quotas console is unreliable; submit to find out (a rejection costs nothing). On 11 December 2026 in us-east-1, ml.p5.48xlarge and ml.p4de.24xlarge were rejected for quota; ml.p4d.24xlarge was accepted and provisioned in 8.5 minutes. Reliable H100/H200 capacity needs a quota increase or a training plan.
- **Logs:** `aws logs tail /aws/sagemaker/TrainingJobs --region $R --log-stream-name-prefix <job> --follow`. The first step takes about 160 s (kernel compilation).
- **Outputs** in `$B/jobs/<job>/`: `checkpoints/run/checkpoint-<n>/` (LoRA, letter biases, `scoring_head.json`, optimizer state; synced during training) and `output/model.tar.gz` (last checkpoint and logs).
- **Reference run** (11 December 2026, us-east-1): ml.p4d.24xlarge (8× A100 40 GB, 8 questions per GPU), 800 steps in 45 minutes, 2,801 billable seconds. Val accuracy 0.744 at step 100, 0.836 at step 800 (0.646 before training, from an earlier run). An earlier ml.p4de.24xlarge (A100 80 GB) run took 39 minutes and reached 0.834.
- The job runs no benchmarks: evaluate checkpoints on a GPU host with `scripts/eval_decision_suite.sh` ([evaluation.md](evaluation.md)).

## Inference

`sagemaker/serve.py` fronts one **vLLM** server per GPU (a full model on each). A decision is one prefill and one output token: the front end renders the `generic_decision_chat` prompt, asks vLLM's `/v1/completions` for the top-64 next-token log-probabilities, and applies the letter head (biases and temperatures from `scoring_head.json`) on the host. Same code path as the per-chip benchmarks in [speed.md](speed.md).

Qwen3.5-2B, from the base model and a training checkpoint:

```bash
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region $R \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --checkpoint-s3 $B/jobs/<job>/checkpoints/run/checkpoint-800/ --base-model-s3 s3://sagemaker-$R-$ACCOUNT/decision-model/models/Qwen3.5-2B/ \
    --instance-type ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge
python sagemaker/test_endpoint.py --endpoint decision-qwen35-2b --region $R --val-file data/jeff_swift/val.jsonl --n 512
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region $R --delete     # endpoints bill by the hour
```

Gemma-4-31B-it: merge once on a host with about 70 GB free disk, or the server merges 62 GB of weights at every start:

```bash
python3 neuron/merge_lora.py --base ~/models/gemma-4-31B-it --adapter <checkpoint-800> --out ~/models/gemma4-31b-decision
aws s3 sync ~/models/gemma4-31b-decision $B/models/gemma4-31b-decision/
python sagemaker/deploy_endpoint.py --name decision-gemma4-31b --region $R \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --merged-model-s3 $B/models/gemma4-31b-decision/ --instance-type ml.p5.4xlarge \
    --temperatures '{"noul": 0.99, "choice": 1.28, "score": 1.0}'
```

`deploy_endpoint.py` copies the model into `$B/endpoints/<name>/<timestamp>/` (`base/` + `adapter/`, or the merged model), creates the model and endpoint config, and creates the endpoint or updates it in place (no downtime). On a capacity or quota error it tries the next instance type. The checkpoint may be in another region; `--base-model-s3` and `--merged-model-s3` should be in `--region`.

| Option (environment variable) | Default | Meaning |
|---|---|---|
| `--gpus-per-replica` (`GPUS_PER_REPLICA`) | 1 | GPUs per vLLM server (tensor parallel) |
| `--max-model-len` (`MAX_MODEL_LEN`) | 8192 | longest prompt in tokens; longer gets HTTP 400 |
| `--temperatures` (`TEMPERATURES`) | from `scoring_head.json` | per-type temperatures, JSON |
| `--startup-timeout`, `--provision-timeout`, `--ami-version` | 1200 s, 600 s, `al2023-ami-sagemaker-inference-gpu-4-1` | until `/ping` answers 200; to get capacity; host image (NVIDIA driver 580) |
| (`GPU_MEMORY_UTILIZATION`, `TOP_K`, `MAX_INSTANCES`, `VLLM_ARGS`) | 0.90, 64, 256, none | vLLM memory share, log-probabilities, questions per request, extra `vllm serve` arguments |

**Start-up.** With `base/` + `adapter/`, the server first merges the LoRA into `/tmp`; `/ping` returns 200 once all vLLM servers are up. On a start-up failure the container exits with the error at the end of the log `/aws/sagemaker/Endpoints/<name>`. SageMaker restarts it until `--startup-timeout`, so read the log instead of waiting. On ml.g6e.xlarge: container up 5.5 minutes after CreateEndpoint (mostly the image pull), merge 13 s, vLLM ready 150 s later, InService after 9 minutes.

**Request** (`POST /invocations`, `application/json`): one item, a list, or `{"instances": [...]}`. Items are Jev / OpenDecisions questions or decision records ([data.md](data.md#record-format)):

```json
{"instances": [
  {"id": "t1", "state": {"ticket": "My card was charged twice for the same order #4411.", "customer_tier": "gold"},
   "question": {"type": "choice", "instructions": "Which team should handle this ticket?",
                "criteria": {"billing": "payments, refunds, charges", "shipping": "delivery and tracking", "technical": "app or website problems"}}},
  {"id": "t2", "state": "Text 1: How do I reset my password?\nText 2: What are the steps to change my password?",
   "question": {"type": "noul", "instructions": "Are these two questions asking the same thing?"}},
  {"id": "t3", "state": "Review: The food was cold and the waiter ignored us for 40 minutes.",
   "question": {"type": "score", "instructions": "How positive is this review?",
                "criteria": ["very negative", "negative", "neutral", "positive", "very positive"]}}]}
```

**Response:** one prediction per question. `keys` are the options (choice labels, `false`/`true`, level indices, or option indices for records), `probs` the calibrated probabilities, `answer` the most likely key. A malformed request gets HTTP 400 with `{"error": ...}` (a `ModelError` through SageMaker). Checkpoint-800 of the reference run answers the request above with:

```json
{"predictions": [
  {"id": "t1", "kind": "choice", "keys": ["billing", "shipping", "technical"], "probs": [0.995, 0.001, 0.004], "answer": "billing"},
  {"id": "t2", "kind": "noul", "keys": ["false", "true"], "probs": [0.435, 0.565], "answer": "true"},
  {"id": "t3", "kind": "score", "keys": ["0", "1", "2", "3", "4"], "probs": [0.242, 0.695, 0.062, 0.0, 0.0], "answer": "1"}]}
```

**Measured** (11 December 2026; same checkpoint, one ml.g6e.xlarge (L40S), called from us-east-1; `test_endpoint.py --val-file data/jeff_swift/val.jsonl --n 512`):

| | vLLM (this image) | TransformersEngine (`v2`, 10 December, earlier p4de checkpoint) |
|---|---:|---:|
| val accuracy, first 512 questions | 0.826 (noul 0.866, choice 0.812, score 0.808) | 0.820 |
| one question per request, median | 91–95 ms | 95 ms |
| 16 questions per request, median | 0.26–0.33 s (49–57 questions/s) | 1.42 s (9.3 questions/s) |
| 128 questions per request, median | 2.11 s (64 questions/s; accuracy 0.836 on the first 1,024) | |

Requests were sequential; ranges cover two runs. All checks passed. The training job measured 0.836 on all 3,884 val questions.

**Host image.** The image is built on CUDA 13.0 and needs NVIDIA driver 580, hence `--ami-version` (`InferenceAmiVersion`). On the default host image, ml.g5.xlarge failed with `CannotStartContainerError` and no log.

**Capacity** (11 December 2026). CreateEndpoint does not check capacity. In us-east-1, ml.g6e.xlarge and then ml.g5.xlarge each sat in Creating (which cannot be deleted or updated) for about 31 minutes, then failed with `InsufficientInstanceCapacity`. `--provision-timeout` (`VariantInstanceProvisionTimeoutInSeconds`) makes this fail sooner. us-east-2 had ml.g6e.xlarge at once. Beyond the account's quota of 2 ml.g6e.xlarge endpoint instances, CreateEndpoint fails at once with `ResourceLimitExceeded`. After a capacity failure, deploy in another region instead of retrying.

## Limits

- **Template and head come from the checkpoint.** The server renders `generic_decision_chat` only and refuses other templates. A hand-assembled `adapter/` needs `args.json` and `scoring_head.json`.
- **26 options at most** (A–Z); requests with more are refused.
- **The merge needs disk** for one weight copy in `/tmp` (4.3 GB for Qwen3.5-2B). For large models use `--merged-model-s3`.
- **Gemma-4-31B-it is not yet deployed.** The merged model fits one 80 GB GPU (57 ms per decision at 512 prompt tokens on an H100, [speed.md](speed.md)), so an ml.p5.4xlarge (one H100) runs one replica and an ml.p5.48xlarge 8. Check the endpoint quota first.
- **Two copies of the training defaults:** `sagemaker/train_entry.sh` and `scripts/train_swift_decision.sh`. Change both together.
- **Old images.** Pre-rename images are in ECR repository `strands-decider-sagemaker` (tag `v2`). `decision-model-sagemaker:v3` and earlier contain a TransformersEngine server, now removed.

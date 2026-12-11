# SageMaker: training jobs and endpoints

The decision model trains as a SageMaker **training job** (the training image, ms-swift) and serves from a SageMaker **real-time endpoint** (the serving image, vLLM). Every command below was run end to end with Qwen3.5-2B on 11 December 2026 (training in us-east-1, the endpoint in us-east-2). The full handoff notes, including the resources that exist today and a measured endpoint log, are in Chinese: [sagemaker_handoff.md](sagemaker_handoff.md).

| File | Role |
|---|---|
| `sagemaker/Dockerfile` | the training image: `decision-model:latest` ([docker/Dockerfile](../docker/Dockerfile)) plus the dataset plugin, record conversion and training entry |
| `sagemaker/Dockerfile.serve` | the serving image: `vllm/vllm-openai:v0.32.0` plus the front end, the prompt and letter head (`neuron/decision_neuron.py`) and the LoRA merge (`neuron/merge_lora.py`) |
| `sagemaker/build_and_push.sh` | builds both images and pushes them to ECR in each region, in the manifest format endpoints accept |
| `sagemaker/submit_training_job.py` | submits a training job; `--race` submits to several instance types and regions and keeps the first that starts |
| `sagemaker/train_entry.sh` | the job's entry point: maps the input channels, runs `swift sft`, resumes from the latest checkpoint, exports the model |
| `sagemaker/deploy_endpoint.py` | creates, updates in place, or deletes an endpoint |
| `sagemaker/serve.py` | the inference front end (FastAPI: `GET /ping`, `POST /invocations`, port 8080) over one vLLM server per GPU |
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

# images: rebuild after changing ms-swift/, sagemaker/, scripts/, neuron/ or decision_records/
REGIONS=$R DOCKER="sudo docker" sagemaker/build_and_push.sh v4            # SKIP_BASE=1 reuses decision-model:latest
# -> decision-model-sagemaker:v4 (training) and decision-model-sagemaker-serve:v4 (serving); IMAGES=serve builds one
```

The training image is about 45 GB, the serving image about 9.2 GB (compressed, in ECR). `build_and_push.sh` pushes `<tag>-oci` first and rewrites it as `<tag>` in the Docker v2 manifest format: training jobs accept either, but endpoints only accept v2. Always use the tag without `-oci`. Building needs `skopeo` (`apt install skopeo`).

## Training

```bash
python sagemaker/submit_training_job.py \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v4" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/Qwen3.5-2B/" \
    --data-s3  "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p4d.24xlarge:8,us-east-1/ml.g6e.12xlarge:8,us-east-1/ml.p5.48xlarge:16 \
    --race --wait --job-name decision-qwen35-2b -- --group_by_length true
```

- `--instance-type` takes `[region/]type[:questions per GPU]`. Without `--race`, the types are tried in order (with `--wait`). `--spot` uses managed spot; an interrupted job resumes from the latest checkpoint.
- The recipe is the same as on a GPU host ([training.md](training.md#the-recipe)): `generic_decision_chat`, LoRA r32, `distill_rps`, lr 1e-4, 192 questions per step, 800 steps, a checkpoint every 100 steps, temperatures fitted on val at the end. Arguments after `--` go to `swift sft`:

| To | Add after `--` |
|---|---|
| train 1500 steps | `--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}'` |
| smoke-test in minutes | `--max_steps 20 --warmup_steps 10 --lr_scheduler_kwargs '{"num_decay_steps": 5, "decay_type": "cosine"}' --eval_steps 10 --save_steps 10` |
| train Gemma-4-31B-it | `--learning_rate 2e-5 --target_regex '^model\.language_model\.layers\.\d+\.(self_attn\.(q\|k\|v\|o)_proj\|mlp\.(gate\|up\|down)_proj)$'` at 4 questions per GPU on 80 GB GPUs (not yet run on SageMaker) |
| use another template | `--env TEMPLATE=generic_decision` (offline evaluation only: the endpoint serves `generic_decision_chat` checkpoints) |

- **Quotas.** The Service Quotas console is not reliable: `CreateTrainingJob` rejected instance types the console showed quota for. Submitting is the only reliable test, and a rejected submission costs nothing (on 11 December 2026 in us-east-1, ml.p5.48xlarge and ml.p4de.24xlarge were rejected for quota; ml.p4d.24xlarge was accepted). Being accepted does not mean capacity: the p4d job was provisioned in 8.5 minutes. Reliable H100/H200 capacity needs a quota increase or a training plan.
- **Monitoring.** `aws logs tail /aws/sagemaker/TrainingJobs --region $R --log-stream-name-prefix <job> --follow`. The first step takes about 160 s (kernel compilation).
- **Outputs** in `$B/jobs/<job>/`: `checkpoints/run/checkpoint-<n>/` (LoRA, letter biases, `scoring_head.json`, optimizer state; synced during training) and `output/model.tar.gz` (the last checkpoint and logs).
- **Reference run** (11 December 2026, us-east-1): Qwen3.5-2B on ml.p4d.24xlarge (8× A100 40 GB, 8 questions per GPU), 800 steps in 45 minutes of training, 2,801 billable seconds. Val accuracy 0.744 at step 100 and 0.836 at step 800 (0.646 before training, from an earlier run). An earlier run on ml.p4de.24xlarge (A100 80 GB) took 39 minutes and reached 0.834.
- The job does not run the benchmarks. Evaluate a checkpoint on a GPU host with `scripts/eval_decision_suite.sh` ([evaluation.md](evaluation.md)).

## Inference

The endpoint runs the serving image: one **vLLM** server per GPU (a full model on each GPU, nothing split) behind `sagemaker/serve.py`, a FastAPI front end on port 8080 that answers `GET /ping` and `POST /invocations`. A decision is one prefill and one output token: the front end renders the `generic_decision_chat` prompt (`neuron/decision_neuron.py`), asks vLLM's `/v1/completions` for the top-64 next-token log-probabilities of that prompt, and applies the trained letter head (letter biases and temperatures from `scoring_head.json`) on the host. This is the code path of the per-chip benchmarks in [speed.md](speed.md).

Qwen3.5-2B, from the base model and a training checkpoint:

```bash
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region $R \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --checkpoint-s3 $B/jobs/<job>/checkpoints/run/checkpoint-800/ --base-model-s3 s3://sagemaker-$R-$ACCOUNT/decision-model/models/Qwen3.5-2B/ \
    --instance-type ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge
python sagemaker/test_endpoint.py --endpoint decision-qwen35-2b --region $R --val-file data/jeff_swift/val.jsonl --n 512
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region $R --delete     # endpoints bill by the hour
```

Gemma-4-31B-it, from a merged model (merge once on a host with about 70 GB of free disk; the server would otherwise merge 62 GB of weights at every start):

```bash
python3 neuron/merge_lora.py --base ~/models/gemma-4-31B-it --adapter <checkpoint-800> --out ~/models/gemma4-31b-decision
aws s3 sync ~/models/gemma4-31b-decision $B/models/gemma4-31b-decision/
python sagemaker/deploy_endpoint.py --name decision-gemma4-31b --region $R \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --merged-model-s3 $B/models/gemma4-31b-decision/ --instance-type ml.p5.48xlarge \
    --temperatures '{"noul": 0.99, "choice": 1.28, "score": 1.0}'
```

`deploy_endpoint.py` copies the model into `$B/endpoints/<name>/<timestamp>/` (`base/` + `adapter/`, or the merged model), creates the SageMaker model and endpoint config, and creates the endpoint or updates it in place (no downtime). On a capacity error it tries the next instance type. The data and models must be in the endpoint's region: the training job's checkpoint can stay in its own region (the script copies it), but `--base-model-s3` and `--merged-model-s3` should be in `--region`.

| Option (environment variable) | Default | Meaning |
|---|---|---|
| `--gpus-per-replica` (`GPUS_PER_REPLICA`) | 1 | GPUs per vLLM server (tensor parallel); the instance runs GPUs ÷ this many servers |
| `--max-model-len` (`MAX_MODEL_LEN`) | 8192 | longest prompt in tokens; a longer one gets HTTP 400 |
| `--temperatures` (`TEMPERATURES`) | from `scoring_head.json` | per-type temperatures, JSON |
| `--startup-timeout`, `--provision-timeout`, `--ami-version` | 1200 s, 600 s, `al2023-ami-sagemaker-inference-gpu-4-1` | time for `/ping` to answer 200, time to get capacity, the host image (NVIDIA driver 580) |
| (`GPU_MEMORY_UTILIZATION`, `TOP_K`, `MAX_INSTANCES`, `VLLM_ARGS`) | 0.90, 64, 256, none | vLLM memory share, log-probabilities per request, questions per request, extra `vllm serve` arguments |

**Start-up.** With `base/` + `adapter/`, the server merges the LoRA into the base weights (`neuron/merge_lora.py`, into `/tmp`), then starts the vLLM servers and answers `/ping` with 200 once all are up. A failure at start-up (a bad checkpoint, a merge error, a vLLM replica that exits) stops the container with the error as the last lines of its CloudWatch log (`/aws/sagemaker/Endpoints/<name>`). SageMaker restarts the container until `--startup-timeout` (default 20 minutes) and only then fails the endpoint, so read the log rather than wait. Measured on ml.g6e.xlarge: the container started 5.5 minutes after CreateEndpoint (mostly pulling the image), the merge took 13 s, the vLLM server was ready 150 s later, and the endpoint was InService 9 minutes after it was created.

**Request** (`POST /invocations`, `application/json`): one item, a list, or `{"instances": [...]}`. Each item is a Jev / OpenDecisions question, or a decision record ([data.md](data.md#record-format)):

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

**Response:** one prediction per question. `keys` names the options (choice labels, `false`/`true`, or level indices; option indices for decision records), `probs` are the calibrated probabilities, and `answer` is the most likely key. A malformed request returns HTTP 400 with `{"error": ...}` (SageMaker passes it on as a `ModelError`).

The response of the trained Qwen3.5-2B (checkpoint-800 of the reference run) to the request above:

```json
{"predictions": [
  {"id": "t1", "kind": "choice", "keys": ["billing", "shipping", "technical"], "probs": [0.995, 0.001, 0.004], "answer": "billing"},
  {"id": "t2", "kind": "noul", "keys": ["false", "true"], "probs": [0.435, 0.565], "answer": "true"},
  {"id": "t3", "kind": "score", "keys": ["0", "1", "2", "3", "4"], "probs": [0.242, 0.695, 0.062, 0.0, 0.0], "answer": "1"}]}
```

**Measured** (11 December 2026; Qwen3.5-2B, checkpoint-800 of the reference run, one ml.g6e.xlarge with one L40S, called from us-east-1; `test_endpoint.py --val-file data/jeff_swift/val.jsonl --n 512`):

| | vLLM endpoint (this image) | TransformersEngine endpoint (`v2`, 10 December, the earlier p4de checkpoint) |
|---|---:|---:|
| val accuracy, first 512 questions | 0.826 (noul 0.866, choice 0.812, score 0.808) | 0.820 |
| one question per request, median | 91–95 ms | 95 ms |
| 16 questions per request, median | 0.26–0.33 s (49–57 questions/s) | 1.42 s (9.3 questions/s) |
| 128 questions per request, median | 2.11 s (64 questions/s; accuracy 0.836 on the first 1,024) | |

Requests were sent one after another; the ranges are two runs. All example, error-handling and accuracy checks passed. The training job measured 0.836 on all 3,884 val questions.

**Host image.** The vLLM image is built on CUDA 13.0, so the instance needs NVIDIA driver 580: `deploy_endpoint.py` sets `InferenceAmiVersion` to `al2023-ami-sagemaker-inference-gpu-4-1` (`--ami-version`). With the default host image, ml.g5.xlarge refused to start the container (`CannotStartContainerError`, no log at all).

**Capacity** (11 December 2026). Endpoint capacity is not checked when the endpoint is created: in us-east-1, ml.g6e.xlarge and then ml.g5.xlarge each stayed in Creating for about 31 minutes and then failed with `InsufficientInstanceCapacity`, and an endpoint in Creating cannot be deleted or updated. `deploy_endpoint.py` now sets `VariantInstanceProvisionTimeoutInSeconds` (`--provision-timeout`, default 600 s) so a capacity failure comes sooner. us-east-2 had ml.g6e.xlarge at once. The account's quota for ml.g6e.xlarge endpoints is 2 instances; beyond it CreateEndpoint fails at once with `ResourceLimitExceeded` and the script tries the next type. If an endpoint fails for capacity, deploy to another region (with the base model and image in that region) rather than retrying.

## Limits

- **Template and head are bound to the checkpoint.** The server renders `generic_decision_chat` prompts only (the training default) and reads a letter head; it refuses checkpoints trained with another template. A hand-assembled `adapter/` must contain `args.json` and `scoring_head.json`.
- **26 options at most** (A–Z); requests with more are refused.
- **The merge needs disk** for one copy of the weights in `/tmp` (4.3 GB for Qwen3.5-2B). For large models, deploy a merged model (`--merged-model-s3`).
- **Gemma-4-31B-it has not been deployed as an endpoint.** vLLM serves the merged model on one 80 GB GPU (57 ms per decision at 512 prompt tokens on an H100, [speed.md](speed.md)), so an ml.p5.48xlarge would run 8 replicas. Check the account's endpoint quota for it first.
- **Two copies of the training defaults.** `sagemaker/train_entry.sh` and `scripts/train_swift_decision.sh` each hold the `swift sft` arguments; change both together.
- **Image names.** Images built before the project's rename are in the ECR repository `strands-decider-sagemaker` (tag `v2`); `decision-model-sagemaker:v3` and earlier also contained a TransformersEngine server, which is gone.

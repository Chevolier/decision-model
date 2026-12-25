# SageMaker 训练与部署 handoff 手册

用 SageMaker **training job** 训练 decision model（ms-swift 配方），部署成 **real-time endpoint** 并测试。命令在仓库根目录执行，均已跑通（2026-12-09/10/11，Qwen3.5-2B；12-11 起推理用 vLLM）。选项表和限制见英文参考 [sagemaker.md](sagemaker.md)；配方、数据、指标见 [training.md](training.md)、[data.md](data.md)、[evaluation.md](evaluation.md)。

## 0. 一页速览

```
DecisionBank ──jeff_to_swift.py──► train.jsonl / val.jsonl ──► S3 (data/jeff_swift/)
Qwen3.5-2B (HF) ─────────────────────────────────────────────► S3 (models/Qwen3.5-2B/)
docker/Dockerfile + sagemaker/Dockerfile ──build_and_push.sh──► ECR decision-model-sagemaker:<tag>（训练，各 region 一份）
vllm/vllm-openai + sagemaker/Dockerfile.serve ──build_and_push.sh──► ECR decision-model-sagemaker-serve:<tag>（推理）

submit_training_job.py ──► SageMaker training job（8 GPU DDP, swift sft）
        └─► S3 jobs/<job>/checkpoints/run/checkpoint-<n>/   （训练中持续同步）
        └─► S3 jobs/<job>/output/model.tar.gz             （最后一个 checkpoint + 日志）

deploy_endpoint.py ──► S3 endpoints/<name>/<version>/{base,adapter}/ 或合并后的模型 ──► Model ──► EndpointConfig ──► Endpoint
test_endpoint.py   ──► 示例请求 / 错误请求 / val 准确率 / 延迟
```

各文件的作用见 [sagemaker.md](sagemaker.md) 开头的表格。另有两个 ENTRYPOINT：训练镜像的 `sagemaker/entry.sh`（传 `serve` 会报错退出）和推理镜像的 `sagemaker/serve_entry.sh`（`serve` → `sagemaker/serve.py`）。

## 1. 现有资源（交接时的状态）

账号 ID 和执行角色不写进仓库：`<ACCOUNT_ID>`、`$ACCOUNT` 指本账号，脚本参数里的 `{account}`、`{region}` 由脚本填入。

```bash
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
sagemaker/setup_iam.sh     # 一次（IAM 管理员）：最小权限执行角色 DecisionModelSageMakerExecutionRole 和操作者策略 DecisionModelOperator
# submit_training_job.py 和 deploy_endpoint.py 默认使用该角色；--role 或 SAGEMAKER_ROLE_ARN 可覆盖
```

执行角色不再使用 `AmazonSageMakerFullAccess`：`sagemaker/setup_iam.sh` 按 `sagemaker/iam/` 中的模板创建最小权限的角色和策略。执行角色只能读 SageMaker 默认桶中的 `decision-model/`、只能写 `decision-model/jobs/`、只能拉取本项目的 ECR 镜像；操作者策略只允许对 `decision-*` 训练作业和端点执行 SageMaker 操作，且只能把该角色传给 SageMaker。训练作业和端点的名字必须以 `decision-` 开头。

> 本 repo 提供的是参考代码，仅供实验，使用完成请删除。作为开发、测试和生产使用，请遵循最小权限原则，使用 VPC 做网络隔离，
> 使用 KMS 进行加密，并使用 AWS Secrets Manager 存储密钥和密码。训练作业和端点脚本没有设置 VPC、网络隔离和 KMS 参数，
> 详见 [README](../README.md#security-and-intended-use)。

| 资源 | 位置 |
|---|---|
| 训练数据 | `s3://sagemaker-us-east-1-<ACCOUNT_ID>/decision-model/data/jeff_swift/`（us-east-2 同路径也有） |
| 基座模型 | `s3://sagemaker-us-east-1-<ACCOUNT_ID>/decision-model/models/Qwen3.5-2B/`（us-east-2 同路径也有） |
| 镜像 | `<ACCOUNT_ID>.dkr.ecr.{us-east-1,us-east-2}.amazonaws.com/decision-model-sagemaker:v4`（训练）和 `decision-model-sagemaker-serve:v4`（推理）。`strands-decider-sagemaker:v2` 和 `decision-model-sagemaker:v3` 的推理服务是已弃用的 TransformersEngine。`*-oci` tag 是中间产物 |
| 训练 job | `decision-qwen35-2b-p4d-20261211-082754`（us-east-1，ml.p4d.24xlarge，Completed）；更早的 `decision-qwen35-2b-p4de-20261209-150420`（ml.p4de.24xlarge） |
| checkpoint | `s3://sagemaker-us-east-1-<ACCOUNT_ID>/decision-model/jobs/decision-qwen35-2b-p4d-20261211-082754/checkpoints/run/checkpoint-{100..800}/` |
| 最终模型包 | `…/jobs/decision-qwen35-2b-p4d-20261211-082754/output/model.tar.gz` |
| Endpoint | 无（测试完已删除，按 §6.1 约 9 分钟可重新部署）。最后一次的模型目录：`s3://sagemaker-us-east-2-<ACCOUNT_ID>/decision-model/endpoints/decision-qwen35-2b-c/20261211-104733/` |

> **Endpoint 按小时计费**，不用就删（命令见 §6.1，S3 模型目录保留）。

## 2. 前置条件

能跑 Docker 的 Linux 机器（构建镜像约需 100 GB 磁盘；本地调试需要 NVIDIA GPU，可选）：

```bash
# AWS CLI + 凭证（能访问 SageMaker、S3、ECR）
aws sts get-caller-identity
# Python 环境：boto3（脚本只依赖 boto3），hf CLI 用来下载模型和数据
uv venv ~/venvs/sm --python 3.12 && uv pip install --python ~/venvs/sm/bin/python boto3 huggingface_hub hf_xet
export PATH=~/venvs/sm/bin:$PATH
# Docker（当前机器上 docker 要 sudo）和 skopeo（转换镜像 manifest，见 §4）
sudo apt-get install -y skopeo
```

## 3. 准备数据和模型（一次性）

```bash
scripts/fetch_jeff_data.sh train                                     # DecisionBank（约 1.8 GB，带 SHA256 校验）
python3 -I scripts/make_jeff_val.py --bank data/train/DecisionBank/data/DecisionBank-625k \
    --out data/val/DecisionBank-heldout                              # 3,884 题的验证集（替代论文未公开的验证集）
python3 scripts/jeff_to_swift.py --out data/jeff_swift --train_only  # train.jsonl 261,561 条，val.jsonl 3,884 条

R=us-east-1; B=s3://sagemaker-$R-$ACCOUNT/decision-model
aws s3 cp --recursive data/jeff_swift $B/data/jeff_swift/
hf download Qwen/Qwen3.5-2B --local-dir ~/models/Qwen3.5-2B
aws s3 sync --exclude ".cache/*" ~/models/Qwen3.5-2B $B/models/Qwen3.5-2B/
```

换模型只需同步到 `$B/models/<名字>/`。SageMaker 只从本 region 读数据、模型和镜像，换 region 要复制一份：

```bash
aws s3 sync --source-region us-east-1 --region us-east-2 \
    s3://sagemaker-us-east-1-$ACCOUNT/decision-model/models/ s3://sagemaker-us-east-2-$ACCOUNT/decision-model/models/
```

## 4. 构建并推送镜像

改了 `ms-swift/`、`sagemaker/`、`scripts/`、`neuron/` 或 `decision_records/` 之后要重新构建：

```bash
DOCKER="sudo docker" sagemaker/build_and_push.sh v4               # 两个镜像，默认推到 us-east-1 和 us-east-2
DOCKER="sudo docker" SKIP_BASE=1 sagemaker/build_and_push.sh v4    # 只改了 sagemaker/ 等上层文件时，跳过训练底层镜像
DOCKER="sudo docker" IMAGES=serve sagemaker/build_and_push.sh v4   # 只构建推理镜像（几分钟）
```

- 训练镜像 = `docker/Dockerfile`（`decision-model:latest`：verl + transformers 5.17 + ms-swift + flash-linear-attention + tilelang）+ `sagemaker/Dockerfile`，约 45 GB，首次 push 每个 region 10 多分钟。推理镜像基于 `vllm/vllm-openai:v0.32.0`，ECR 中约 9.2 GB。
- **manifest 格式**：本机 Docker（containerd image store）推出的是 OCI image index，training job 能用，CreateModel 却报 `Unsupported manifest media type`。脚本先推 `<tag>-oci`，再用 skopeo 写出 Docker v2 schema 2 的 `<tag>`。**一律用不带 `-oci` 的 tag**，输出里应有 `(application/vnd.docker.distribution.manifest.v2+json)`。
- 不传 tag 时用 `git rev-parse --short HEAD`（有未提交改动加 `-dirty`）。

## 5. 训练（SageMaker training job）

### 5.1 提交

race 模式同时向多个 region、机型提交，**先拿到机器的运行，其余自动 stop**：

```bash
python sagemaker/submit_training_job.py \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v4" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/Qwen3.5-2B/" \
    --data-s3 "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p5.48xlarge:16,us-east-1/ml.p5en.48xlarge:16,us-east-1/ml.p4de.24xlarge:16,us-east-1/ml.p4d.24xlarge:4,us-east-1/ml.g5.48xlarge:4,us-east-2/ml.g6e.12xlarge:8 \
    --race --job-name decision-qwen35-2b \
    -- --group_by_length true
```

- `--instance-type` 格式 `[region/]机型[:每卡题数]`。不加 `--race` 时按顺序尝试，前一个失败才提交下一个（需 `--wait`）。`--` 之后的参数追加给 `swift sft`（见 5.2）。
- 脚本跟踪到 job 结束，可用 `nohup python sagemaker/submit_training_job.py ... > submit.log 2>&1 &` 放后台。**别用 `pkill -f submit_training_job`**（会匹配到 pkill 所在的 shell），用 `ps` 找 PID。停本地脚本不停 job，停 job 用 `aws sagemaker stop-training-job --training-job-name <job>`。
- `--spot`：managed spot，中断后从最新 checkpoint 续训。W&B：容器在设置了 `WANDB_API_KEY` 时上报；`--env` 会把它以明文写进训练作业配置，仅限实验。开发、测试和生产请把密钥存在 AWS Secrets Manager。

### 5.2 默认训练配置（`sagemaker/train_entry.sh`）

同 `scripts/run_jeff_experiment.sh`：`generic_decision_chat` 模板，LoRA r32/alpha 64，`all-linear`，`distill_rps` loss，lr 1e-4，**每步 192 题**（梯度累积 = ceil(192 / (GPU 数 × 每卡题数))），800 步，warmup 到 500、保持到 600、cosine 到 800，`max_length 8192`，每 100 步验证并保存 checkpoint（全部保留，含 optimizer 状态）。结束时在 val 上拟合每种题型的温度，写进 `scoring_head.json`。`scripts/train_swift_decision.sh` 里有同一份参数，改配方时两边同步。

常用覆盖：

| 目的 | `--` 之后加 |
|---|---|
| 1500 步（README 中 2B 的结果） | `--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}'` |
| 冒烟测试（几分钟） | `--max_steps 20 --warmup_steps 10 --lr_scheduler_kwargs '{"num_decay_steps": 5, "decay_type": "cosine"}' --eval_steps 10 --save_steps 10` |
| Gemma-4-31B | `--learning_rate 2e-5 --target_regex '^model\.language_model\.layers\.\d+\.(self_attn\.(q\|k\|v\|o)_proj\|mlp\.(gate\|up\|down)_proj)$'`，每卡 4 |
| 换模板 | `--env TEMPLATE=generic_decision`（推理端只支持 `generic_decision_chat`，换模板的 checkpoint 只能离线评测） |

每卡题数：2B 在 A100 80G 上 8 题峰值 27 GB，可开到 16–24；24 GB 卡（A10G、L4）用 4；A100 40G 用 4–6。

### 5.3 机型和配额（实测）

**Service Quotas 控制台不可信**：us-east-2 显示 p5/p5en/p4d/g5.48xlarge 配额 1–8，CreateTrainingJob 实际报 0。以提交结果为准（被拒不收费）。2026-12-09 实测：

| Region | 能提交（training） | 被拒（配额 0 或不可用） |
|---|---|---|
| us-east-1 | p5.48xlarge、p5en.48xlarge、p4de.24xlarge、p4d.24xlarge、g5.48xlarge、g6e.12xlarge | g6e.48xlarge、g6.48xlarge |
| us-east-2 | g6e.12xlarge、g5.12xlarge、g6.12xlarge | p5、p5en、p4d、g5.48xlarge、g6.48xlarge；p4de 在该 region 不提供 |

2026-12-11 复测 us-east-1：p5.48xlarge、p4de.24xlarge 被拒（配额 0），p4d.24xlarge 被接受，8.5 分钟拿到机器。

能提交不等于有容量（`Pending: Training job waiting for capacity`）：12-09 的 race 里 p4de 4 分钟拿到机器，其他等了 20 多分钟。稳定拿 H100/H200 需要配额或 training plan / capacity reservation。

### 5.4 监控

```bash
J=decision-qwen35-2b-p4de-20261209-150420; R=us-east-1
aws sagemaker describe-training-job --region $R --training-job-name $J \
    --query "{status:TrainingJobStatus,secondary:SecondaryStatus,reason:FailureReason}"
aws logs tail /aws/sagemaker/TrainingJobs --region $R --log-stream-name-prefix $J --follow      # 实时日志
aws logs tail /aws/sagemaker/TrainingJobs --region $R --log-stream-name-prefix $J --since 3h \
    | grep -oE "\{'eval_loss'[^}]*\}|temperature_calibration (done|CV).*"                       # 验证指标和温度
```

正常日志：`nvidia-smi` 列出 GPU → `8 GPUs x 8 questions x 3 accumulation = 192 questions/step` → `temperature_calibration: base metrics (pre-training …)` → 每 10 步 `{'loss': …}`、每 100 步 `{'eval_loss': …, 'eval_acc': …}` → `temperature_calibration done …` → 上传。第一步约 160 s（kernel 编译），之后 2B 在 8×A100 上约 2.8 s/步。

### 5.5 输出

`s3://sagemaker-<region>-<ACCOUNT_ID>/decision-model/jobs/<job>/`：

- `checkpoints/run/checkpoint-<n>/`：`adapter_model.safetensors`、`adapter_config.json`（LoRA），`scoring_head.safetensors`（字母偏置），`scoring_head.json`（字母 id、范围和温度；只有最后一个 checkpoint 有温度），以及 `optimizer.pt` 等续训状态。`checkpoints/run/` 下还有 `train.log`、`logging.jsonl`、`args.json`、TensorBoard `runs/`。
- `output/model.tar.gz`：最后一个 checkpoint（不含 optimizer 状态）和日志。

### 5.6 2B 训练结果（参考基线）

2026-12-11：job `decision-qwen35-2b-p4d-20261211-082754`，ml.p4d.24xlarge（8×A100 40G），每卡 8 题 × 累积 3，800 步，训练 45 分钟，计费 2,801 s。val 准确率：step 100 0.744、400 0.804、800 **0.836**；val eval_loss 0.137。

2026-12-09：job `decision-qwen35-2b-p4de-20261209-150420`，8×A100 80G，每卡 8 题 × 累积 3，800 步，训练 39 分钟，计费 2,711 s。

| step | 0（训练前） | 100 | 200 | 400 | 600 | 800 |
|---|---:|---:|---:|---:|---:|---:|
| val 准确率（3,904 题） | 0.646 | 0.746 | 0.777 | 0.810 | 0.823 | **0.834** |
| val eval_loss | – | 0.204 | 0.178 | 0.155 | 0.150 | 0.137 |

拟合温度：noul 0.93、choice 1.00、score 0.83；校准后（交叉验证）accuracy 0.834、ECE 0.011、Brier 0.043。这是同分布 val 指标，**不能**和 README 的 OpenDecisions 分数直接比较。job 不跑评测，要在 GPU 机器上跑 `scripts/eval_decision_suite.sh`（评测集用 `scripts/fetch_jeff_data.sh` 下载）。

## 6. 部署成 endpoint

### 6.1 部署

```bash
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-2 \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --checkpoint-s3 s3://sagemaker-us-east-1-{account}/decision-model/jobs/decision-qwen35-2b-p4d-20261211-082754/checkpoints/run/checkpoint-800/ \
    --base-model-s3 s3://sagemaker-us-east-2-{account}/decision-model/models/Qwen3.5-2B/ \
    --instance-type ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge
```

脚本的步骤：

1. 在 `s3://…/decision-model/endpoints/<name>/<时间戳>/` 下组装模型目录（S3 复制，checkpoint 可在别的 region）：`base/` = 基座，`adapter/` = checkpoint 中推理用的 6 个文件（不含 optimizer 状态）。或用 `--merged-model-s3` 给合并好的模型；用 `--model-s3 s3://…/endpoints/<name>/<时间戳>/` 复用已组装的目录。
2. 创建 Model `<name>-<时间戳>`（`ModelDataSource` 不压缩，挂载到 `/opt/ml/model`）和 EndpointConfig（1 个实例，下载超时 1 小时，`--startup-timeout` 默认 20 分钟，`--provision-timeout` 默认 10 分钟，`--ami-version`）。
3. 创建 endpoint，或对同名 endpoint **原地更新（无停机）**；容量或配额错误时换下一个机型；等到 `InService`。

- 换 checkpoint 或镜像：用同一个 `--name` 重跑。其他参数和默认值见 [sagemaker.md](sagemaker.md#inference) 的选项表。
- 机型：2B 只需 1 张 GPU，`ml.g6e.xlarge`（L40S 48G）、`ml.g5.xlarge`（A10G 24G）、`ml.g6.xlarge`（L4 24G）均可。Gemma-4-31B-it 先合并再用 `--merged-model-s3 … --instance-type ml.p5.4xlarge`（1 块 H100，一个副本；ml.p5.48xlarge 则 8 个副本；尚未部署）。
- **宿主机镜像**：vLLM 镜像基于 CUDA 13.0，需要驱动 580，`--ami-version` 默认 `al2023-ami-sagemaker-inference-gpu-4-1`。用默认宿主机镜像时 ml.g5.xlarge 报 `CannotStartContainerError`，没有日志。
- **容量和配额（2026-12-11）**：创建 endpoint 时不检查容量。us-east-1 的 ml.g6e.xlarge、ml.g5.xlarge 都在 Creating 等了约 31 分钟才报 `InsufficientInstanceCapacity`，us-east-2 立刻拿到。**Creating 状态的 endpoint 不能删除或更新。** `--provision-timeout`（默认 600 s）让容量失败更早返回。本账号 ml.g6e.xlarge endpoint 配额 2 个实例，超出报 `ResourceLimitExceeded`。
- 删除：`python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-2 --delete`（删 endpoint 及其 `<name>-<时间戳>` 的 config 和 model，S3 目录保留）。

### 6.2 推理服务（`sagemaker/serve.py`）

- 启动：`/opt/ml/model` 是 `base/` + `adapter/` 时先用 `neuron/merge_lora.py` 合并到 `/tmp/decision-model`（2B 约 12 s）。然后每 `GPUS_PER_REPLICA` 块 GPU 起一个 `vllm serve`（端口 8100、8101…，bf16，`--logprobs-mode raw_logprobs`，`--enable-prefix-caching`），全部 `/health` 正常后 `/ping` 返回 200。
- 推理：按 `generic_decision_chat` 渲染提示词（与训练逐 token 相同），调 vLLM `/v1/completions`（`max_tokens=1`，前 64 个对数概率），在主机上给选项字母的 logit 加偏置、除以温度、softmax。一个请求的多道题并发分给各副本。
- 只接受 `generic_decision_chat` 模板的 checkpoint。手动组装 `adapter/` 必须含 `args.json` 和 `scoring_head.json`。
- 启动失败时进程退出，错误在日志最后几行；SageMaker 会反复重启到 `--startup-timeout`，所以直接看日志。重启时 `/tmp` 保留，已完成的合并会复用（先写 `.partial`，完成后改名）。运行中有副本退出时 `/ping` 返回 500。
- 日志：CloudWatch `/aws/sagemaker/Endpoints/<endpoint>`，启动时有 `[serve] merging …`、`merged in … s`、`… vLLM replica(s)`、`ready: …`。
- 吞吐：多卡机型、加实例（`update-endpoint-weights-and-capacities` 或 auto scaling），或一个请求放多道题（`MAX_INSTANCES`，默认 256）。

### 6.3 请求和返回格式

`POST /invocations`，`Content-Type: application/json`。body 是单个题目、题目列表或 `{"instances": [...]}`，题目有两种写法。

**Jev / OpenDecisions 格式**（推荐）：

```json
{"instances": [
  {"id": "t1", "state": {"ticket": "My card was charged twice for order #4411."},
   "question": {"type": "choice", "instructions": "Which team should handle this ticket?",
                "criteria": {"billing": "payments, refunds, charges", "shipping": "delivery and tracking",
                             "technical": "app or website problems"}}},
  {"id": "t2", "state": "Text 1: How do I reset my password?\nText 2: What are the steps to change my password?",
   "question": {"type": "noul", "instructions": "Are these two questions asking the same thing?"}},
  {"id": "t3", "state": "Review: The food was cold and the waiter ignored us for 40 minutes.",
   "question": {"type": "score", "instructions": "How positive is this review?",
                "criteria": ["very negative", "negative", "neutral", "positive", "very positive"]}}
]}
```

- `state`：字符串或任意 JSON 对象（对象按 decider 的方式序列化）。
- `choice`：`criteria` 是 `{名字: 描述}`（描述可为 null）或名字列表，2–26 个。
- `noul`（是/否）：`criteria` 可选，`{"true": "...", "false": "..."}`。
- `score`：`criteria` 是从低到高的等级描述列表，2–26 级。

**decision record 格式**（训练数据的格式）：

```json
{"id": "r1", "state": "Which part of a plant is most responsible for producing food?",
 "questions": [{"kind": "choice", "question": "Which option is correct?", "options": ["stem", "leaf", "flower", "root"]}]}
```

`kind` 取 `choice` / `noul` / `score`；noul 选项按"否、是"顺序，score 按从低到高。一个 record 有多个 question 时，每个返回一条预测（id 加 `::q<i>`）。

**返回：**

```json
{"predictions": [
  {"id": "t1", "kind": "choice", "keys": ["billing", "shipping", "technical"], "probs": [0.993, 0.001, 0.006], "answer": "billing"},
  {"id": "t2", "kind": "noul", "keys": ["false", "true"], "probs": [0.467, 0.533], "answer": "true"},
  {"id": "t3", "kind": "score", "keys": ["0", "1", "2", "3", "4"], "probs": [0.239, 0.688, 0.072, 0.001, 0.0], "answer": "1"}
]}
```

`keys` 是选项名（choice 的 label、noul 的 `false`/`true`、score 的等级序号、record 的选项下标），`probs` 是校准后的概率，`answer` 是概率最大的 key。格式错误返回 HTTP 400 和 `{"error": "..."}`（经 SageMaker 是 `ModelError`，`OriginalStatusCode` 400）。最多 26 个选项（A–Z，且不超过 head 的槽数）。

示例 noul 题模型并不确定（约 0.53/0.47），换 checkpoint 后测试里这一项可能翻转，这不是服务问题。

### 6.4 调用示例

```bash
# AWS CLI
aws sagemaker-runtime invoke-endpoint --region us-east-1 --endpoint-name decision-qwen35-2b \
    --content-type application/json --cli-binary-format raw-in-base64-out \
    --body '{"id":"x","state":"Text 1: How do I reset my password?\nText 2: How can I change my password?","question":{"type":"noul","instructions":"Are these two questions asking the same thing?"}}' \
    /dev/stdout
```

```python
import boto3, json
rt = boto3.client("sagemaker-runtime", region_name="us-east-1")
r = rt.invoke_endpoint(EndpointName="decision-qwen35-2b", ContentType="application/json",
                       Body=json.dumps({"instances": [ ... ]}))
print(json.loads(r["Body"].read())["predictions"])
```

调用方需要 `sagemaker:InvokeEndpoint` 权限。

## 7. 测试

```bash
python sagemaker/test_endpoint.py --endpoint decision-qwen35-2b --region us-east-2                   # 冒烟
python sagemaker/test_endpoint.py --endpoint decision-qwen35-2b --region us-east-2 \
    --val-file data/jeff_swift/val.jsonl --n 512 --batch 16                                          # + 准确率和延迟
python sagemaker/test_endpoint.py --url http://localhost:8080 ...                                    # 本地容器
```

检查：4 个示例（choice、noul、score 各一个 Jev 题，一个 record 题）答案正确、概率和为 1；非法 JSON、缺 question、未知题型、27 个选项都返回 400 且服务不受影响；`--val-file` 时按 batch 发前 n 条 val，输出总体和各题型准确率（对比 `gold` 的 argmax）及延迟。全部通过时最后一行是 `ALL CHECKS PASSED`，否则退出码非 0。实测见 §9。

## 8. 本地调试（不花 SageMaker 的钱）

两个镜像都能在有 GPU 的机器上按 SageMaker 的目录结构运行。

**训练冒烟**（1 GPU，几分钟）：

```bash
mkdir -p /tmp/smtest/{data,ckpt,model,out}
shuf -n 400 data/jeff_swift/train.jsonl > /tmp/smtest/data/train.jsonl; head -64 data/jeff_swift/val.jsonl > /tmp/smtest/data/val.jsonl
sudo docker run --rm --gpus all --ipc=host -v /tmp/smtest/data:/opt/ml/input/data/train:ro \
    -v ~/models/Qwen3.5-2B:/opt/ml/input/data/model:ro -v /tmp/smtest/ckpt:/opt/ml/checkpoints \
    -v /tmp/smtest/model:/opt/ml/model -v /tmp/smtest/out:/opt/ml/output -e PER_DEVICE=4 -e GLOBAL_BATCH=8 \
    decision-model-sagemaker:v4 --max_steps 6 --warmup_steps 2 \
    --lr_scheduler_kwargs '{"num_decay_steps": 2, "decay_type": "cosine"}' --eval_steps 3 --save_steps 3 --max_length 2048
```

改 `--max_steps 9` 再跑，日志出现 `resuming from /opt/ml/checkpoints/run/checkpoint-6` 即续训正常。

**推理服务：**

```bash
aws s3 sync --exclude "optimizer.pt" --exclude "scheduler.pt" --exclude "rng_state*" \
    s3://…/checkpoints/run/checkpoint-800/ /tmp/ep/adapter/
sudo docker run -d --name eptest --gpus all -p 8080:8080 -v ~/models/Qwen3.5-2B:/opt/ml/model/base:ro \
    -v /tmp/ep/adapter:/opt/ml/model/adapter:ro decision-model-sagemaker-serve:v4 serve
until curl -sf localhost:8080/ping; do sleep 3; done          # 合并 LoRA 约 12 s，然后启动 vLLM
python sagemaker/test_endpoint.py --url http://localhost:8080 --val-file data/jeff_swift/val.jsonl --n 512
sudo docker rm -f eptest
```

## 9. Endpoint 实测记录

### 2026-12-11：vLLM 推理镜像

endpoint `decision-qwen35-2b-c`，us-east-2，ml.g6e.xlarge（1×L40S 48G），推理镜像 `decision-model-sagemaker-serve:v4`，宿主机镜像 `al2023-ami-sagemaker-inference-gpu-4-1`，checkpoint-800（job `decision-qwen35-2b-p4d-20261211-082754`）。

- **部署**：10:35:49 创建，10:41:16 容器启动（约 5.5 分钟，主要是拉镜像），合并 LoRA 13 s，vLLM 150 s 后就绪，10:44:38 InService，共 9 分钟。原地更新（换镜像）也是 9 分钟，无停机。
- **`test_endpoint.py`**：两次都 `ALL CHECKS PASSED`。
  - val 前 512 条准确率 0.826（noul 0.866、choice 0.812、score 0.808）；前 1,024 条 0.836，与训练日志中全量 val 的 0.836 一致。
  - 每个请求 16 题：中位 0.26–0.33 s，49–57 题/s（两次）；每个请求 128 题：中位 2.11 s，64 题/s。请求逐个发送。
  - 单题延迟（20 次，从 us-east-1 调用）：中位 91–95 ms。
- **遇到并已修复的问题**：
  1. us-east-1 两种机型约 31 分钟后才报容量不足 → 换 us-east-2；加 `--provision-timeout`。
  2. Qwen3.5 的 LoRA 键名是 `model.layers.*`，基座是 `model.language_model.layers.*`（还有 `mtp.layers.*`）→ `merge_lora.py` 按多模态前缀映射。
  3. vLLM 0.32 去掉了 `--disable-log-requests` → 删掉；副本退出时前端随之退出。
  4. ml.g5.xlarge 默认驱动跑不了 CUDA 13 → `--ami-version` 默认驱动 580 的镜像。
  5. 合并目录里的 `scoring_head.safetensors` 被 vLLM 当权重加载（`bias` 错）→ 合并时不复制。
  6. 128 题并发时偶发 `httpx.ReadError`（与 vLLM 5 s keep-alive 竞争）→ 连接 2 s 过期并重试。
  7. `--delete` 按子串匹配，会误删同前缀 endpoint 的 model 和 config → 只匹配 `<name>-<时间戳>`。

### 2026-12-10：TransformersEngine（旧镜像 v2，已弃用）

us-east-1，ml.g6e.xlarge，checkpoint-800（p4de job）：8 分钟 InService，`ALL CHECKS PASSED`；val 前 512 条准确率 0.8203，batch 16 中位 1.42 s（约 9.3 题/s），单题中位 95 ms。

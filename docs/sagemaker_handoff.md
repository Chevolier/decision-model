# SageMaker 训练与部署 handoff 手册

本手册说明如何在 Amazon SageMaker 上用 **training job** 训练 decision model（本仓库的 ms-swift 配方），把训练好的 checkpoint 部署成 **real-time endpoint**，以及如何测试。所有命令都在仓库根目录执行，都已实际跑通（2026-12-09/10/11，Qwen3.5-2B；12-11 起推理改用 vLLM）。

- 训练配方、数据、指标的背景见 [training.md](training.md)、[data.md](data.md)、[evaluation.md](evaluation.md)；本手册只讲 SageMaker 上怎么跑。
- 代码都在 `sagemaker/`。训练和推理用两个镜像：训练镜像（ms-swift）`decision-model-sagemaker:<tag>`，推理镜像（vLLM）`decision-model-sagemaker-serve:<tag>`。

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

| 文件 | 作用 |
|---|---|
| `sagemaker/Dockerfile` | 训练镜像：在 `decision-model:latest`（docker/Dockerfile）之上加入数据插件、记录转换代码和训练入口 |
| `sagemaker/entry.sh` | 训练镜像的 ENTRYPOINT：参数交给训练入口（`serve` 会报错退出，推理请用推理镜像） |
| `sagemaker/Dockerfile.serve` | 推理镜像：`vllm/vllm-openai:v0.32.0` 加上推理前端、提示词与字母读出头（`neuron/decision_neuron.py`）和 LoRA 合并（`neuron/merge_lora.py`） |
| `sagemaker/serve_entry.sh` | 推理镜像的 ENTRYPOINT：`serve` → `sagemaker/serve.py` |
| `sagemaker/train_entry.sh` | 训练入口：映射输入 channel，跑 `swift sft`，自动断点续训，导出最终模型 |
| `sagemaker/serve.py` | 推理前端（FastAPI，`GET /ping`、`POST /invocations`，端口 8080），后面每块 GPU 一个 vLLM 服务 |
| `sagemaker/build_and_push.sh` | 构建两个镜像并推到各 region 的 ECR（自动转成 endpoint 能用的 manifest 格式；`IMAGES=serve` 只构建推理镜像） |
| `sagemaker/submit_training_job.py` | 提交 training job；支持多机型/多 region "抢占"（race）和按顺序回退 |
| `sagemaker/deploy_endpoint.py` | 部署 / 更新 / 删除 endpoint |
| `sagemaker/test_endpoint.py` | 测试 endpoint 或本地容器 |
| `scripts/jeff_to_swift.py --train_only` | 只生成 train/val，不需要评测集 |

## 1. 现有资源（交接时的状态）

账号 ID 和执行角色不写进仓库，运行前设置成环境变量。下文中的 `<ACCOUNT_ID>` 和 `$ACCOUNT` 都指这个账号；脚本参数里的 `{account}`、`{region}` 由脚本自动填入（account 通过 STS 获取）。

```bash
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
aws iam list-roles --query "Roles[?contains(RoleName,'SageMaker-ExecutionRole')].Arn" --output text   # 找到执行角色
export SAGEMAKER_ROLE_ARN=<上面查到的 ARN>     # submit_training_job.py 和 deploy_endpoint.py 默认读取它（也可以传 --role）
```

执行角色需要带 `AmazonSageMakerFullAccess`（能读写名字含 `sagemaker` 的 bucket，能拉 ECR 镜像）。

| 资源 | 位置 |
|---|---|
| 训练数据 | `s3://sagemaker-us-east-1-<ACCOUNT_ID>/decision-model/data/jeff_swift/`（us-east-2 同路径也有一份） |
| 基座模型 | `s3://sagemaker-us-east-1-<ACCOUNT_ID>/decision-model/models/Qwen3.5-2B/`（us-east-2 同路径也有） |
| 镜像 | `<ACCOUNT_ID>.dkr.ecr.{us-east-1,us-east-2}.amazonaws.com/decision-model-sagemaker:v4`（训练）和 `decision-model-sagemaker-serve:v4`（推理，vLLM）。旧的 `strands-decider-sagemaker:v2` 和 `decision-model-sagemaker:v3` 里的推理服务是 ms-swift TransformersEngine，已弃用。`*-oci` tag 是中间产物 |
| 训练 job | `decision-qwen35-2b-p4d-20261211-082754`（us-east-1，ml.p4d.24xlarge，Completed）；更早的 `decision-qwen35-2b-p4de-20261209-150420`（ml.p4de.24xlarge） |
| checkpoint | `s3://sagemaker-us-east-1-<ACCOUNT_ID>/decision-model/jobs/decision-qwen35-2b-p4d-20261211-082754/checkpoints/run/checkpoint-{100..800}/` |
| 最终模型包 | `…/jobs/decision-qwen35-2b-p4d-20261211-082754/output/model.tar.gz` |
| Endpoint | 无（测试完已删除，按 §6.1 约 9 分钟可重新部署）。最后一次测试用的模型目录：`s3://sagemaker-us-east-2-<ACCOUNT_ID>/decision-model/endpoints/decision-qwen35-2b-c/20261211-104733/` |

> **Endpoint 按小时计费，一直开着就一直收费。** 不用时删掉：`python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-1 --delete`（S3 上的模型目录会保留，随时可以重新部署）。

## 2. 前置条件

一台能跑 Docker 的 Linux 机器（构建镜像要约 100 GB 磁盘；本地调试需要一张 NVIDIA GPU，非必需），以及：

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

换模型（如 Qwen3.5-9B）只需把模型同步到 `$B/models/<名字>/`。要在另一个 region 训练或部署，数据、模型、镜像都必须在那个 region 也有一份（SageMaker 只从本 region 拉）。S3 可以直接跨 region 复制：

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

- 底层镜像 `decision-model:latest` 来自 `docker/Dockerfile`（verl + transformers 5.17 + ms-swift + flash-linear-attention + tilelang），上层是 `sagemaker/Dockerfile`，训练镜像总共约 45 GB，第一次 push 每个 region 要 10 多分钟；之后只推变化的层，很快。推理镜像基于 `vllm/vllm-openai:v0.32.0`，ECR 里约 9.2 GB（压缩后）。
- **manifest 格式坑**：这台机器的 Docker 用 containerd image store，push 出去的是 OCI image index（带 attestation）。training job 能用，但 **CreateModel（endpoint）会报 `Unsupported manifest media type`**。脚本的做法是先推 `<tag>-oci`，再用 skopeo 以 Docker v2 schema 2 格式写出 `<tag>`（只改 manifest，几秒钟）。**训练和部署都用不带 `-oci` 的 tag。** 输出里应看到 `(application/vnd.docker.distribution.manifest.v2+json)`。
- 建议用 git commit 做 tag（不传 tag 时脚本自动用 `git rev-parse --short HEAD`，有未提交改动时加 `-dirty`）。

## 5. 训练（SageMaker training job）

### 5.1 提交

推荐用 race 模式：同时向多个 region、多种机型提交，**谁先拿到机器谁跑，其余自动 stop**（只有一台机器计费）：

```bash
python sagemaker/submit_training_job.py \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v4" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/Qwen3.5-2B/" \
    --data-s3 "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p5.48xlarge:16,us-east-1/ml.p5en.48xlarge:16,us-east-1/ml.p4de.24xlarge:16,us-east-1/ml.p4d.24xlarge:4,us-east-1/ml.g5.48xlarge:4,us-east-2/ml.g6e.12xlarge:8 \
    --race --job-name decision-qwen35-2b \
    -- --group_by_length true
```

- `{region}` 会按每个机型的 region 替换。`--instance-type` 的格式是 `[region/]机型[:每卡题数]`。
- 不加 `--race` 时按顺序尝试：前一个因为配额或容量失败才提交下一个（要配合 `--wait`）。
- `--` 之后的参数原样追加给 `swift sft`，会覆盖默认值（见 5.2）。
- 脚本会一直跟踪到 job 结束。可以放后台：`nohup python sagemaker/submit_training_job.py ... > submit.log 2>&1 &`。**不要用 `pkill -f submit_training_job` 杀它**，这个模式会把执行 pkill 的 shell 自己也匹配上；用 `ps` 找到 PID 再 kill。停掉本地脚本不会停 SageMaker 上的 job，要停 job 用 `aws sagemaker stop-training-job --training-job-name <job>`。
- `--spot`：managed spot（便宜，可能被中断）。中断后 SageMaker 会自动重启，`train_entry.sh` 从已同步的最新 checkpoint 续训。
- W&B：`--env WANDB_API_KEY=... --env WANDB_PROJECT=decider`。

### 5.2 默认训练配置（`sagemaker/train_entry.sh`）

和 `scripts/run_jeff_experiment.sh` 一样：`generic_decision_chat` 模板，LoRA r32/alpha 64，`all-linear`，`distill_rps` loss，lr 1e-4，**每步 192 题**（梯度累积 = ceil(192 / (GPU 数 × 每卡题数))），800 步，warmup 到 500、保持到 600、cosine 到 800，`max_length 8192`，每 100 步验证并保存 checkpoint（全部保留，含 optimizer 状态）。训练结束后 ms-swift 的 `temperature_calibration` 在 val 上拟合每种题型的温度，写进 `scoring_head.json`。

常用覆盖：

| 目的 | `--` 之后加 |
|---|---|
| 1500 步（README 中 2B 的结果） | `--max_steps 1500 --warmup_steps 940 --lr_scheduler_kwargs '{"num_decay_steps": 375, "decay_type": "cosine"}'` |
| 冒烟测试（几分钟） | `--max_steps 20 --warmup_steps 10 --lr_scheduler_kwargs '{"num_decay_steps": 5, "decay_type": "cosine"}' --eval_steps 10 --save_steps 10` |
| Gemma-4-31B | `--learning_rate 2e-5 --target_regex '^model\.language_model\.layers\.\d+\.(self_attn\.(q\|k\|v\|o)_proj\|mlp\.(gate\|up\|down)_proj)$'`，每卡 4 |
| 换模板 | `--env TEMPLATE=generic_decision`（训练和推理必须用同一个模板，推理端会自动从 adapter 的 `args.json` 读取） |

每卡题数参考：2B 在 A100 80G 上每卡 8 题，显存峰值只有 27 GB，可以开到 16–24；24 GB 卡（A10G、L4）用 4；40 GB（A100 40G）用 4–6。

### 5.3 机型和配额（实测，非常重要）

**Service Quotas 控制台显示的值不可信**：us-east-2 里显示 p5/p5en/p4d/g5.48xlarge 配额为 1–8，但 CreateTrainingJob 实际报 0。唯一可靠的判断方法是直接提交（被拒的提交不会产生费用）。2026-12-09 实测：

| Region | 能提交（training） | 被拒（配额 0 或不可用） |
|---|---|---|
| us-east-1 | p5.48xlarge、p5en.48xlarge、p4de.24xlarge、p4d.24xlarge、g5.48xlarge、g6e.12xlarge | g6e.48xlarge、g6.48xlarge |
| us-east-2 | g6e.12xlarge、g5.12xlarge、g6.12xlarge | p5、p5en、p4d、g5.48xlarge、g6.48xlarge；p4de 在该 region 不提供 |

2026-12-11 复测 us-east-1：p5.48xlarge、p4de.24xlarge 提交时被拒（配额 0），p4d.24xlarge 被接受，8.5 分钟拿到机器。

能提交不等于有容量：提交后多数会停在 `Pending: Training job waiting for capacity`。这次 race 里 p4de 在 4 分钟内拿到机器，其他机型等了 20 多分钟都没拿到。要稳定拿 H100/H200，需要申请配额或 SageMaker training plan / capacity reservation。

### 5.4 监控

```bash
J=decision-qwen35-2b-p4de-20261209-150420; R=us-east-1
aws sagemaker describe-training-job --region $R --training-job-name $J \
    --query "{status:TrainingJobStatus,secondary:SecondaryStatus,reason:FailureReason}"
aws logs tail /aws/sagemaker/TrainingJobs --region $R --log-stream-name-prefix $J --follow      # 实时日志
aws logs tail /aws/sagemaker/TrainingJobs --region $R --log-stream-name-prefix $J --since 3h \
    | grep -oE "\{'eval_loss'[^}]*\}|temperature_calibration (done|CV).*"                       # 验证指标和温度
```

正常的日志顺序：`nvidia-smi` 列出 GPU → `8 GPUs x 8 questions x 3 accumulation = 192 questions/step` → `temperature_calibration: base metrics (pre-training …)` → 每 10 步一行 `{'loss': …}`，每 100 步一行 `{'eval_loss': …, 'eval_acc': …}` → `temperature_calibration done …` → 上传。第一步约 160 s（kernel 编译），之后 2B 在 8×A100 上约 2.8 s/步。

### 5.5 输出

`s3://sagemaker-<region>-<ACCOUNT_ID>/decision-model/jobs/<job>/`：

- `checkpoints/run/checkpoint-<n>/`：`adapter_model.safetensors`、`adapter_config.json`（LoRA），`scoring_head.safetensors`（字母偏置），`scoring_head.json`（字母 id、范围和拟合的温度，最后一个 checkpoint 才有温度），以及 `optimizer.pt` 等续训状态；`checkpoints/run/` 下还有 `train.log`、`logging.jsonl`、`args.json`、TensorBoard `runs/`。
- `output/model.tar.gz`：最后一个 checkpoint（不含 optimizer 状态）和日志。

### 5.6 2B 训练的结果（参考基线）

2026-12-11：job `decision-qwen35-2b-p4d-20261211-082754`，ml.p4d.24xlarge（8×A100 40G），每卡 8 题 × 累积 3，800 步，训练 45 分钟，计费 2,801 s。val 准确率：step 100 0.744、400 0.804、800 **0.836**；val eval_loss 0.137。

更早的一次（2026-12-09）：
job `decision-qwen35-2b-p4de-20261209-150420`，8×A100 80G，每卡 8 题 × 累积 3，800 步，训练 39 分钟，计费 2,711 s。

| step | 0（训练前） | 100 | 200 | 400 | 600 | 800 |
|---|---:|---:|---:|---:|---:|---:|
| val 准确率（3,904 题） | 0.646 | 0.746 | 0.777 | 0.810 | 0.823 | **0.834** |
| val eval_loss | – | 0.204 | 0.178 | 0.155 | 0.150 | 0.137 |

拟合温度：noul 0.93、choice 1.00、score 0.83；校准后（交叉验证）accuracy 0.834、ECE 0.011、Brier 0.043。注意这是同分布 val 上的指标，**不能**直接和 README 里的 OpenDecisions 分数比较；要比较，需在 GPU 机器上对 checkpoint 跑 `scripts/eval_decision_suite.sh`（先 `scripts/fetch_jeff_data.sh` 下载评测集）。

## 6. 部署成 endpoint

### 6.1 部署

```bash
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-2 \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --checkpoint-s3 s3://sagemaker-us-east-1-{account}/decision-model/jobs/decision-qwen35-2b-p4d-20261211-082754/checkpoints/run/checkpoint-800/ \
    --base-model-s3 s3://sagemaker-us-east-2-{account}/decision-model/models/Qwen3.5-2B/ \
    --instance-type ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge
```

脚本做三件事：

1. 在 `s3://…/decision-model/endpoints/<name>/<时间戳>/` 下组装模型目录（S3 复制，checkpoint 可以在别的 region）：`base/` = 基座模型，`adapter/` = checkpoint 中推理需要的 6 个文件（不复制 optimizer 状态）。大模型用 `--merged-model-s3` 直接给合并好的模型（见下）。
2. 创建 Model `<name>-<时间戳>`（`ModelDataSource` 指向这个目录，不压缩，挂载到容器 `/opt/ml/model`），以及 EndpointConfig（1 个实例；下载超时 1 小时，启动超时 `--startup-timeout` 默认 20 分钟，容量等待 `--provision-timeout` 默认 10 分钟，宿主机镜像 `--ami-version`）。
3. Endpoint 不存在就创建，已存在就 **原地更新（无停机，新实例健康后才切流量）**；遇到容量或配额错误换下一个机型；等到 `InService`。

- 已组装好的目录可以直接复用：`--model-s3 s3://…/endpoints/<name>/<时间戳>/`（跳过第 1 步）。
- 换 checkpoint 或镜像：用同一个 `--name` 重新运行即可（滚动更新）。
- 其他参数：`--gpus-per-replica`（每个 vLLM 副本几块 GPU，默认 1）、`--max-model-len`（默认 8192）、`--temperatures '{"choice": 1.28}'`（覆盖 `scoring_head.json` 里的温度）。
- 机型：2B 只需要 1 张 GPU。`ml.g6e.xlarge`（L40S 48G）、`ml.g5.xlarge`（A10G 24G）、`ml.g6.xlarge`（L4 24G）都可以。Gemma-4-31B-it 先合并 LoRA（`neuron/merge_lora.py`），上传合并后的模型，用 `--merged-model-s3 … --instance-type ml.p5.48xlarge`（每块 H100 一个副本，共 8 个；尚未实际部署）。
- **宿主机镜像**：vLLM 镜像基于 CUDA 13.0，需要 NVIDIA 驱动 580。`deploy_endpoint.py` 默认把 `InferenceAmiVersion` 设成 `al2023-ami-sagemaker-inference-gpu-4-1`（`--ami-version`）。用默认宿主机镜像时 ml.g5.xlarge 直接报 `CannotStartContainerError`，连日志都没有。
- **容量和配额（2026-12-11 实测）**：endpoint 创建时不检查容量。us-east-1 里 ml.g6e.xlarge 和 ml.g5.xlarge 都是在 Creating 状态等了约 31 分钟后才报 `InsufficientInstanceCapacity`；us-east-2 的 ml.g6e.xlarge 立刻拿到。本账号 `ml.g6e.xlarge for endpoint usage` 配额是 2 个实例，满了会直接报 `ResourceLimitExceeded`，脚本换下一个机型。**Creating 状态的 endpoint 不能删除也不能更新**，只能等它成功或失败。脚本现在设置 `VariantInstanceProvisionTimeoutInSeconds`（`--provision-timeout`，默认 600 s），拿不到容量时更早失败。
- 删除：`python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-2 --delete`（删除 endpoint、它的所有 config 和 model，S3 目录保留）。

### 6.2 推理服务做了什么（`sagemaker/serve.py`）

- 启动时：如果 `/opt/ml/model` 是 `base/` + `adapter/`，先用 `neuron/merge_lora.py` 把 LoRA 合并进基座权重（写到 `/tmp/decision-model`，2B 约 12 s）；已经是合并好的模型就直接用。然后每 `GPUS_PER_REPLICA` 块 GPU 起一个 `vllm serve`（端口 8100、8101…，bf16，`--logprobs-mode raw_logprobs`，`--enable-prefix-caching`），全部 `/health` 正常后 `/ping` 才返回 200。
- 推理：前端按 `generic_decision_chat` 模板渲染提示词（与训练逐 token 相同），以 token id 调 vLLM 的 `/v1/completions`（`max_tokens=1`，前 64 个对数概率），在主机上套用字母读出头：选项字母的 logit 加训练好的偏置，除以拟合的温度，在选项上做 softmax。一个请求里的多道题并发发给各个副本，由 vLLM 自己做连续批处理。
- 只支持 `generic_decision_chat` 模板（训练默认）和字母读出头的 checkpoint，其他模板启动时报错。
- 启动失败（checkpoint 不对、合并失败、vLLM 起不来）时进程直接退出，错误是日志最后几行。SageMaker 会反复重启容器，直到 `--startup-timeout`（默认 20 分钟）才把 endpoint 标成 Failed，所以出问题时直接看日志，不用等。重启时 `/tmp` 保留，已完成的合并会复用（合并先写到 `.partial` 目录，完成后才改名）。运行中某个 vLLM 副本退出时 `/ping` 返回 500。
- 环境变量：`GPUS_PER_REPLICA`（默认 1）、`MAX_MODEL_LEN`（默认 8192）、`GPU_MEMORY_UTILIZATION`（默认 0.90）、`TOP_K`（默认 64）、`MAX_INSTANCES`（每个请求最多几题，默认 256）、`TEMPERATURES`（JSON）、`VLLM_ARGS`（追加给 `vllm serve` 的参数）。
- 日志：CloudWatch `/aws/sagemaker/Endpoints/<endpoint>`，启动时会打印 `[serve] merging …`、`merged in … s`、`… vLLM replica(s)`、`ready: …`，以及 vLLM 自己的日志。

### 6.3 请求和返回格式

`POST /invocations`，`Content-Type: application/json`。body 可以是单个题目、题目列表，或 `{"instances": [...]}`。每个题目有两种写法。

**Jev / OpenDecisions 格式**（推荐，和 OpenDecisions、JevBench 一致）：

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

- `state`：字符串或任意 JSON 对象（对象会按 decider 的方式序列化）。
- `choice`：`criteria` 是 `{名字: 描述}`（描述可以为 null）或名字列表，2–26 个。
- `noul`（是/否）：`criteria` 可选，`{"true": "...", "false": "..."}`。
- `score`：`criteria` 是从低到高的等级描述列表，2–26 级。

**decision record 格式**（训练数据的格式）：

```json
{"id": "r1", "state": "Which part of a plant is most responsible for producing food?",
 "questions": [{"kind": "choice", "question": "Which option is correct?", "options": ["stem", "leaf", "flower", "root"]}]}
```

`kind` 取 `choice` / `noul` / `score`；noul 的选项按"否、是"顺序，score 的选项按从低到高。一个 record 有多个 question 时，每个 question 返回一条预测（id 会加 `::q<i>`）。

**返回：**

```json
{"predictions": [
  {"id": "t1", "kind": "choice", "keys": ["billing", "shipping", "technical"], "probs": [0.993, 0.001, 0.006], "answer": "billing"},
  {"id": "t2", "kind": "noul", "keys": ["false", "true"], "probs": [0.467, 0.533], "answer": "true"},
  {"id": "t3", "kind": "score", "keys": ["0", "1", "2", "3", "4"], "probs": [0.239, 0.688, 0.072, 0.001, 0.0], "answer": "1"}
]}
```

`keys` 是选项的名字（choice 是 label，noul 是 `false`/`true`，score 是等级序号，record 格式是选项下标），`probs` 是校准后的概率（和为 1），`answer` 是概率最大的 key。格式错误返回 HTTP 400 和 `{"error": "..."}`，通过 SageMaker 调用时表现为 `ModelError`，`OriginalStatusCode` 为 400。超过 26 个选项会被拒绝。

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

检查内容：

1. **示例**：choice、noul、score 各一个 Jev 题目，加一个 record 格式的题目。检查答案是否符合预期、概率和是否为 1。
2. **错误处理**：非法 JSON、缺 question、未知题型、27 个选项，都必须返回 400，而且之后服务还能正常回答。
3. **准确率和延迟**（`--val-file`）：取前 n 条 val，按 batch 发送，对比 `gold` 的 argmax，输出总体和各题型准确率，以及每个请求的延迟。

全部通过时最后一行是 `ALL CHECKS PASSED`，否则退出码非 0。

endpoint 上的实测结果见 §10。

## 8. 本地调试（不花 SageMaker 的钱）

两个镜像都可以在任何有 GPU 的机器上模拟 SageMaker 的目录结构运行。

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

把 `--max_steps` 改成 9 再跑一次，日志里会出现 `resuming from /opt/ml/checkpoints/run/checkpoint-6`，用来验证续训。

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

## 9. 已知问题和注意事项

- **配额显示不可信**（§5.3）：以提交结果为准。
- **endpoint 要求 Docker v2 manifest**（§4）：一定要用 `build_and_push.sh` 推镜像，或者手动用 skopeo `--format v2s2` 转换。
- **推理镜像约 9.2 GB**（vLLM）：拉取比原来 45 GB 的单一镜像快得多，endpoint 从创建到容器启动约 5 分钟。
- **模板和 head 与 checkpoint 绑定**：推理端会自动从 checkpoint 读取。如果手动组装 `adapter/`，必须包含 `args.json` 和 `scoring_head.json`。
- **最多 26 个选项**（字母 A–Z），且不超过 head 的槽数；超过的请求返回 400。
- **吞吐**：每块 GPU 一个 vLLM 副本，连续批处理；一个请求里的多道题并发执行。要提高吞吐，可以用多卡机型（自动每卡一个副本）、加实例（`update-endpoint-weights-and-capacities` 或 auto scaling），或者把多道题放进同一个请求（每个请求最多 256 题）。
- **训练脚本有两份参数**：`sagemaker/train_entry.sh` 和 `scripts/train_swift_decision.sh` 各有一份 `swift sft` 默认参数，改配方时两边要同步。
- **评测没有放进 job**：OpenDecisions 等评测仍然要在 GPU 机器上用 `scripts/eval_decision_suite.sh` 离线跑。

## 10. Endpoint 实测记录

### 2026-12-11：vLLM 推理镜像

endpoint `decision-qwen35-2b-c`，us-east-2，ml.g6e.xlarge（1×L40S 48G），推理镜像 `decision-model-sagemaker-serve:v4`，宿主机镜像 `al2023-ami-sagemaker-inference-gpu-4-1`，checkpoint-800（job `decision-qwen35-2b-p4d-20261211-082754`）。

- **部署**：10:35:49 创建，10:41:16 容器启动（约 5.5 分钟，主要是拉镜像），合并 LoRA 13 s，vLLM 150 s 后就绪，10:44:38 InService，共 9 分钟。原地更新（换镜像）也是 9 分钟，无停机。
- **`test_endpoint.py`**：两次都 `ALL CHECKS PASSED`；4 个示例全对，4 种错误请求都返回 400。
  - val 前 512 条准确率 0.826（noul 0.866、choice 0.812、score 0.808）；前 1,024 条 0.836，和训练日志中全量 val 的 0.836 一致。
  - 每个请求 16 题：中位 0.26–0.33 s，49–57 题/s（两次）；每个请求 128 题：中位 2.11 s，64 题/s。请求是一个接一个发的。旧的 TransformersEngine 服务是 batch 16 中位 1.42 s、9.3 题/s。
  - 单题延迟（20 次，从 us-east-1 调用）：中位 91–95 ms。
- **一路上遇到的问题**（都已修复，记下来供参考）：
  1. us-east-1 的 ml.g6e.xlarge、ml.g5.xlarge 等了约 31 分钟才报容量不足 → 换 us-east-2。
  2. Qwen3.5 的 LoRA 键名是 `model.layers.*`，基座是 `model.language_model.layers.*`（还有同后缀的 `mtp.layers.*`）→ `merge_lora.py` 按多模态前缀映射。
  3. vLLM 0.32 去掉了 `--disable-log-requests` → 删掉这个参数；副本退出时前端也随之退出。
  4. ml.g5.xlarge 默认宿主机驱动跑不了 CUDA 13 镜像（`CannotStartContainerError`）→ `--ami-version` 默认用驱动 580 的镜像。
  5. 合并后的目录里多了 `scoring_head.safetensors`，单文件模型 vLLM 会把它当权重加载报 `bias` 错 → 合并时不再复制它。
  6. 128 题并发时偶发 `httpx.ReadError`（与 vLLM 的 5 s keep-alive 竞争）→ 连接 2 s 过期并重试。
  7. `deploy_endpoint.py --delete` 按子串匹配，会误删同前缀其他 endpoint 的 model 和 config → 改成只匹配 `<name>-<时间戳>`。

### 2026-12-10：TransformersEngine（旧镜像 v2，已弃用）

endpoint `decision-qwen35-2b`，us-east-1，ml.g6e.xlarge（1×L40S 48G），镜像 `v2`，checkpoint-800：

- **部署**：00:29 开始创建，00:37 InService，共 8 分钟。CloudWatch 日志：加载模型 10 s，预热 35 s。
- **`test_endpoint.py --val-file data/jeff_swift/val.jsonl --n 512 --batch 16`**：`ALL CHECKS PASSED`。
  - 4 个示例全对；4 种错误请求都返回 400，之后服务正常。
  - 准确率 0.8203（420/512）：noul 0.852、choice 0.808、score 0.808。与本地容器的结果逐条一致。
  - batch 16 的请求中位延迟 1.42 s，最大 5.1 s（长 state 的 batch），约 9.3 题/s。
- **单题延迟**（20 次 InvokeEndpoint，从 us-east-1 内调用）：中位 95 ms，p90 98 ms。

示例里的 noul 题（两个改密码的问题是否相同）概率是 0.53/0.47，模型其实不太确定。测试只检查答案是否为 `true`，所以如果换了 checkpoint，这一项可能会翻转。这种情况说明的是模型的判断，不是服务有问题。

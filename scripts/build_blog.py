"""Draft the AWS China blog post (Chinese) on training and serving the decision model on AWS, as a Word file.

    python3 scripts/build_blog.py --out outputs/blog

Writes <out>/gemma4_31b_decision_model_blog.docx and the figures it embeds (<out>/figures/*.png). The layout follows
the AWS China blog (aws.amazon.com/cn/blogs/china): 摘要, 目录, numbered sections, figure captions "[图 N：...]",
总结, 参考资料, the China-region disclaimer and 本篇作者.

The numbers come from README.md, docs/evaluation.md, docs/sagemaker.md, docs/trn2_deployment.md and docs/speed.md; the
speed tables and figure 4 are read from results/benchmark/ (Trainium2 from neuron/results/ until results/benchmark/trn2/ exists). Fill DECISIONPIVOT
once the DecisionPivot run is scored.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

REPO = Path(__file__).resolve().parents[1]
ZH_FONT_FILE = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
NAVY, ORANGE, BLUE, TEAL, GREY, GREEN = "#232F3E", "#FF9900", "#007DBC", "#00A0C8", "#7F8C8D", "#1D8900"

# DecisionPivot v1.1 for jeff_gemma4_31b_j11_ce/checkpoint-800 (scripts/decisionpivot.py headline), in percent; the
# reference total is over 34 of 35 tasks (browsesafe did not fit in 80 GB).
DECISIONPIVOT = {"core_acc": 72.4, "pair_acc": 46.1, "auto_at_5": 42.5, "reference": 56.8}   # 8x H100, 10 Dec 2026

EXAMPLE_JSON = """{"id": "t1",
 "state": {"ticket": "My card was charged twice for order #4411."},
 "question": {"type": "choice",
              "instructions": "Which team should handle this ticket?",
              "criteria": {"billing": "payments, refunds, charges",
                           "shipping": "delivery and tracking",
                           "technical": "app or website problems"}}}
→ {"id": "t1", "kind": "choice", "keys": ["billing", "shipping", "technical"],
   "probs": [0.993, 0.001, 0.006], "answer": "billing"}"""

SETUP_CMDS = """export SAGEMAKER_ROLE_ARN=<SageMaker 执行角色 ARN>
B=s3://sagemaker-us-east-1-<account>/decision-model
scripts/fetch_jeff_data.sh train          # DecisionBank，约 1.8 GB
python3 -I scripts/make_jeff_val.py \\
    --bank data/train/DecisionBank/data/DecisionBank-625k \\
    --out data/val/DecisionBank-heldout    # 3,884 条验证集
python3 scripts/jeff_to_swift.py --out data/jeff_swift --train_only
aws s3 cp --recursive data/jeff_swift $B/data/jeff_swift/
aws s3 sync ~/models/gemma-4-31B-it $B/models/gemma-4-31B-it/   # 基座模型，62 GB
DOCKER="sudo docker" sagemaker/build_and_push.sh v4
# → ECR：decision-model-sagemaker:v4（训练，ms-swift）和 decision-model-sagemaker-serve:v4（推理，vLLM）"""

TRAIN_CMD = r"""python sagemaker/submit_training_job.py \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker:v4" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/gemma-4-31B-it/" \
    --data-s3  "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p5.48xlarge:4,us-east-1/ml.p4de.24xlarge:4 \
    --race --job-name decision-gemma4-31b \
    -- --group_by_length true --max_steps 1500 --warmup_steps 250 \
    --lr_scheduler_kwargs '{"num_decay_steps": 100, "decay_type": "cosine"}' \
    --learning_rate 2e-5 --loss_type scoring \
    --target_regex '^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'"""

DEPLOY_CMD = r"""python3 neuron/merge_lora.py --base ~/models/gemma-4-31B-it \
    --adapter <checkpoint-800> --out ~/models/gemma4-31b-decision   # 合并一次 LoRA
aws s3 sync ~/models/gemma4-31b-decision $B/models/gemma4-31b-decision/
python sagemaker/deploy_endpoint.py --name decision-gemma4-31b --region us-east-1 \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
    --merged-model-s3 $B/models/gemma4-31b-decision/ --instance-type ml.p5.48xlarge \
    --temperatures '{"noul": 0.99, "choice": 1.28, "score": 1.0}'   # 等到 InService 才返回"""

TEST_CMD = r"""# 另开一个终端看启动日志：merged / vLLM replica(s) / ready 依次出现即正常；start-up failed 时错误在上面几行
aws logs tail /aws/sagemaker/Endpoints/decision-gemma4-31b --region us-east-1 --follow \
    | grep --line-buffered "\[serve\]\|rror"

# 完整测试：示例、错误处理、验证集准确率与延迟，最后一行应为 ALL CHECKS PASSED
python sagemaker/test_endpoint.py --endpoint decision-gemma4-31b --region us-east-1 \
    --val-file data/jeff_swift/val.jsonl --n 512

# 用 AWS CLI 发一个请求
aws sagemaker-runtime invoke-endpoint --region us-east-1 --endpoint-name decision-gemma4-31b \
    --content-type application/json --cli-binary-format raw-in-base64-out \
    --body '{"id": "t1", "state": {"ticket": "My card was charged twice for the same order #4411."},
             "question": {"type": "choice", "instructions": "Which team should handle this ticket?",
                          "criteria": {"billing": "payments, refunds, charges",
                                       "shipping": "delivery and tracking",
                                       "technical": "app or website problems"}}}' /dev/stdout

# 用完删除（端点按小时计费；S3 上的模型保留，随时可以重新部署）
python sagemaker/deploy_endpoint.py --name decision-gemma4-31b --region us-east-1 --delete"""

INVOKE_PY = r"""import boto3, json

rt = boto3.client("sagemaker-runtime", region_name="us-east-1")
body = {"instances": [
    {"id": "q1", "state": "Text 1: How do I reset my password?\nText 2: How can I change my password?",
     "question": {"type": "noul", "instructions": "Are these two questions asking the same thing?"}},
    {"id": "q2", "state": "Review: The food was cold and the waiter ignored us for 40 minutes.",
     "question": {"type": "score", "instructions": "How positive is this review?",
                  "criteria": ["very negative", "negative", "neutral", "positive", "very positive"]}}]}
r = rt.invoke_endpoint(EndpointName="decision-gemma4-31b", ContentType="application/json",
                       Body=json.dumps(body))
for p in json.loads(r["Body"].read())["predictions"]:
    print(p["id"], p["answer"], dict(zip(p["keys"], [round(x, 3) for x in p["probs"]])))"""

TRN2_CMD = r"""VENV=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0     # Neuron DLAMI 自带
sudo $VENV/bin/pip install --no-deps --no-build-isolation -e neuron/gemma4   # Gemma 4 的 vLLM Neuron 模型
$VENV/bin/python neuron/merge_lora.py --base ~/models/gemma-4-31B-it \
    --adapter <checkpoint> --out ~/models/gemma4-31b-decision         # LoRA 合并进基座权重
neuron/serve_gemma4_decision.sh ~/models/gemma4-31b-decision          # TP=4，OpenAI 兼容接口，端口 8000
$VENV/bin/python neuron/decision_client.py --model ~/models/gemma4-31b-decision \
    --head ~/models/gemma4-31b-decision/scoring_head.json --out outputs/neuron/od
$VENV/bin/python neuron/bench_decision.py --model ~/models/gemma4-31b-decision --out outputs/neuron/bench"""

GPU_CMD = r"""N=/opt/dlami/nvme        # 本地 NVMe；先用 merge_lora.py 把 LoRA 合并进基座权重（与 Trainium2 相同）
docker run -d --name vllm_dec --gpus device=0 --ipc=host --network host -v $N:$N \
    vllm/vllm-openai:v0.32.0 --model $N/models/gemma4-31b-decision --served-model-name decision \
    --port 8000 --dtype bfloat16 --max-model-len 4096 --max-logprobs 64 \
    --logprobs-mode raw_logprobs --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}'      # 每块 GPU 一个服务、一个端口
python3 -I neuron/bench_decision.py --model $N/models/gemma4-31b-decision --out results/benchmark/h100
python3 -I neuron/stress_decision.py --model $N/models/gemma4-31b-decision --out results/benchmark/h100 \
    --concurrency 1,2,4,8,16,32,64,128 --tokens 512"""


# ---------------------------------------------------------------------------------------------------- figures


def _font():
    font_manager.fontManager.addfont(ZH_FONT_FILE)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=ZH_FONT_FILE).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def _box(ax, x, y, w, h, text, color, size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="white", fontsize=size, weight="bold",
            linespacing=1.4)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.6))


def fig_readout(path):
    fig, ax = plt.subplots(figsize=(11, 3.0), dpi=200)
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.0); ax.axis("off")
    boxes = [(0.2, "状态 + 题目\nchoice / yes-no\n/ score", BLUE),
             (2.4, "聊天提示词\n选项写在\n字母 A–Z 后", TEAL),
             (4.6, "大模型 + LoRA\n一次前向\n（不生成）", NAVY),
             (6.8, "最后位置的\n字母 logits\n+ 训练的偏置", ORANGE),
             (9.0, "÷ 题型温度 T\nsoftmax\n→ 选项概率", GREEN)]
    for x, text, color in boxes:
        _box(ax, x, 0.9, 1.8, 1.3, text, color)
    for x in (2.05, 4.25, 6.45, 8.65):
        _arrow(ax, x, 1.55, x + 0.3, 1.55)
    ax.text(5.5, 0.35, "训练：对每道题的目标分布做交叉熵（LoRA r32，偏置一起训练）     校准：训练后在留出数据上按题型拟合温度",
            ha="center", fontsize=10, color="#333")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_pipeline(path):
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=200)
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis("off")
    _box(ax, 0.1, 1.35, 1.9, 1.0, "Amazon S3\n数据 + 基座模型", GREY)
    _box(ax, 2.5, 1.35, 2.2, 1.0, "SageMaker 训练作业\n（多实例类型竞速）", NAVY)
    _box(ax, 5.2, 1.35, 1.9, 1.0, "Amazon S3\nLoRA 检查点", GREY)
    _box(ax, 7.8, 2.35, 3.0, 1.0, "SageMaker 实时端点\nGPU，ms-swift 推理", BLUE)
    _box(ax, 7.8, 0.35, 3.0, 1.0, "Amazon EC2 trn2.3xlarge\nvLLM Neuron（LoRA 合并后）", ORANGE)
    _box(ax, 2.5, 0.05, 2.2, 0.8, "Amazon ECR\n训练 + 推理同一镜像", TEAL, size=8.5)
    _arrow(ax, 2.0, 1.85, 2.5, 1.85); _arrow(ax, 4.7, 1.85, 5.2, 1.85)
    _arrow(ax, 7.1, 2.0, 7.8, 2.8); _arrow(ax, 7.1, 1.7, 7.8, 0.9)
    _arrow(ax, 3.6, 0.85, 3.6, 1.35)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_leaderboard(path):
    rows = [("Jeff-1.1-Large（31B）", 89.0), ("本文：Gemma-4-31B-it + LoRA", 88.86), ("StartLux-Decision v1.1 27B", 88.5),
            ("Jeff-1.1-Qwen-27B", 86.8), ("Jeff-1.1-Medium（12B）", 85.0), ("vLLM-SR d3（27B）", 84.5),
            ("Amos-1-Large（27B）", 84.1), ("StartLux-Decision v1.1 4B", 82.2), ("pplx-decider v1.1 27B", 81.3),
            ("Jev 1.13.0（闭源 API）", 80.1), ("Jeff-1.1-Qwen-4B", 79.3), ("Wald-4B v2.0", 77.1)]
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    colors = [ORANGE if n.startswith("本文") else BLUE for n, _ in rows]
    ax.barh([n for n, _ in rows], [v for _, v in rows], color=colors, height=0.7)
    for i, (_, v) in enumerate(rows):
        ax.text(v + 0.15, i, f"{v:.2f}"[:-1] if f"{v:.2f}".endswith("0") else f"{v:.2f}", va="center", fontsize=9, color="#333")
    ax.set_xlim(70, 92); ax.set_xlabel("OpenDecisions Capability（单次前向，不推理）")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_latency(path):
    """Latency of one decision against prompt length on Trainium2, with two bucket settings."""
    tokens = [128, 256, 512, 1024, 2048, 4000]
    series = [("Trainium2，预填充桶 128…2048（默认）", [166, 194, 260, 393, 699, 1392], ORANGE, "o"),
              ("Trainium2，仅 512 一个桶", [263, 259, 258, 516, 1026, 2045], BLUE, "s")]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    for name, ms, color, marker in series:
        ax.plot(tokens, ms, color=color, lw=2, marker=marker, ms=6, label=name)
        ax.text(tokens[-1] * 1.06, ms[-1], f"{ms[-1]} ms", va="center", fontsize=9, color="#333")
    ax.set_xscale("log", base=2); ax.set_xticks(tokens); ax.set_xticklabels([str(t) for t in tokens])
    ax.set_xlim(100, 6000); ax.set_ylim(0, 2300)
    ax.set_xlabel("提示词长度（token）"); ax.set_ylabel("单次决策延迟 p50（ms）")
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


# Speed per chip (docs/speed.md): one full model per chip, vLLM 0.32.0 on the GPUs, vLLM Neuron on Trainium2. The
# Trainium2 entry is the existing measurement (no stress test yet); replace it when results/benchmark/trn2/ exists.
CHIPS = [("H100", "h100", BLUE, "o"), ("H200", "h200", NAVY, "s"), ("RTX Pro 6000", "rtxpro6000", GREEN, "^"),
         ("Trainium2，1 颗芯片", "trn2", ORANGE, "D"), ("Trainium2，2 颗芯片", "trn2_2chip", "#B35C00", "v")]
# instance, USD per hour, chips per instance, how it is bought (EC2 Linux prices, docs/speed.md#cost-per-million-decisions)
PRICES = {"H100": [("p5.48xlarge（8 块 H100）", 55.04, 8, "按需"), ("p5.48xlarge（8 块 H100）", 47.76, 8, "Capacity Block，us-east-2")],
          "H200": [("p5en.48xlarge（8 块 H200）", 63.296, 8, "按需")],
          "RTX Pro 6000": [("g7e.4xlarge（1 块 RTX Pro 6000）", 3.99816, 1, "按需")],
          "Trainium2，1 颗芯片": [("trn2.3xlarge（1 颗 Trainium2）", 2.235, 1, "Capacity Block，sa-east-1")],
          # one server over two chips (TP=8, chips 0-1 of a trn2.48xlarge), priced as two chips at the trn2.3xlarge rate
          "Trainium2，2 颗芯片": [("2 颗芯片，按 trn2.3xlarge 价格", 2 * 2.235, 2, "Capacity Block，sa-east-1")]}


def speed_runs():
    """{chip: {"bench": bench.json, "stress": stress.json or None}} from results/benchmark (neuron/results for Trainium2)."""
    out = {}
    for label, key, _, _ in CHIPS:
        d = REPO / "results" / "benchmark" / key
        bench = d / "bench.json" if (d / "bench.json").exists() else REPO / "neuron/results/bench_buckets_128-2048.json"
        stress = d / "stress.json"
        out[label] = {"bench": json.loads(bench.read_text()),
                      "stress": json.loads(stress.read_text()) if stress.exists() else None}
    return out


def fig_chips(path):
    runs = speed_runs()
    fig, (ln, tp, lat) = plt.subplots(1, 3, figsize=(15, 4.4), dpi=200)
    ends = []
    for label, _, color, marker in CHIPS:
        r = runs[label]
        rows = r["bench"]["length_sweep"]
        ln.plot([w["prompt_tokens"] for w in rows], [1000 * w["latency_p50_s"] for w in rows], color=color, lw=2,
                marker=marker, ms=5, label=label)
        rows, ls, src = ((r["stress"]["levels"], "-", "512 token 随机提示词") if r["stress"]
                         else (r["bench"]["concurrency_sweep"], "--", "OpenDecisions 提示词，现有结果"))
        x = [w["concurrency"] for w in rows]
        t = [w["prompt_tokens_per_s"] for w in rows]
        tp.plot(x, t, color=color, lw=2, ls=ls, marker=marker, ms=5, label=f"{label}（{src}）")
        ends.append((t[-1], x[-1], f"{max(t):,.0f}"))
        lat.plot(x, [1000 * w["latency_p50_s"] for w in rows], color=color, lw=2, ls=ls, marker=marker, ms=5, label=label)
    last = None                                     # end labels, highest first, kept apart vertically
    for y, x, text in sorted(ends, reverse=True):
        y = y if last is None else min(y, last - 450)
        tp.text(x * 1.25, y, text, va="center", fontsize=8.5, color="#333")
        last = y
    for ax, xl, yl, title in ((ln, "提示词长度（token）", "单次决策延迟 p50", "一次一个请求"),
                              (tp, "并发请求数", "每秒处理的提示词 token", "吞吐（一个服务，512 token 随机提示词）"),
                              (lat, "并发请求数", "每个请求的延迟 p50", "负载下的延迟")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title, loc="left", fontsize=11)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(alpha=0.3)
    ln.set_xticks([128, 256, 512, 1024, 2048, 4000]); ln.set_xticklabels(["128", "256", "512", "1024", "2048", "4000"])
    for ax in (tp, lat):
        ax.set_xticks([2 ** k for k in range(8)]); ax.set_xticklabels([str(2 ** k) for k in range(8)])
    ms = plt.FuncFormatter(lambda v, _: f"{v / 1000:g} s" if v >= 1000 else f"{v:g} ms")
    for ax in (ln, lat):
        ax.set_yscale("log"); ax.yaxis.set_major_formatter(ms)
        ax.legend(fontsize=8.5, frameon=False)
    tp.set_ylim(0, 12500); tp.set_xlim(right=400)
    tp.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if any(not runs[label]["stress"] for label, *_ in CHIPS):      # dashed lines need their legend
        tp.legend(fontsize=8, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.62))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------------------------------- document


def set_font(run, size=None, bold=None, color=None, mono=False):
    name = "Consolas" if mono else "Calibri"
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "等线" if not mono else "等线")
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color.lstrip("#"))


def runs(p, text, size=11, bold=None, color=None):
    """Add text to a paragraph: **bold** and `code` (monospace)."""
    for i, part in enumerate(text.split("**")):
        for j, piece in enumerate(part.split("`")):
            if piece:
                set_font(p.add_run(piece), size=size if j % 2 == 0 else size - 1, bold=(i % 2 == 1) or bold,
                         color=color, mono=(j % 2 == 1))


def para(doc, text, size=11, bold=None, color=None, align=None, space_after=6, style=None):
    p = doc.add_paragraph(style=style)
    runs(p, text, size=size, bold=bold, color=color)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.3
    if align:
        p.alignment = align
    return p


def bullet(doc, text, level=0):
    p = para(doc, text, style="List Bullet" if level == 0 else "List Bullet 2", space_after=3)
    return p


def numbered(doc, text, n):
    p = para(doc, f"{n}. {text}", space_after=3)
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.first_line_indent = Cm(-0.6)
    return p


def heading(doc, text, level):
    h = doc.add_heading(level=level)
    set_font(h.add_run(text), size={1: 16, 2: 13.5}[level], bold=True, color=NAVY)
    h.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    h.paragraph_format.space_after = Pt(6)
    return h


def shade(element, hex_fill):
    pr = element.get_or_add_tcPr() if element.tag.endswith("tc") else element.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    pr.append(shd)


def code(doc, text, lang):
    """A shaded code block whose first line names the language (Bash, Python, JSON)."""
    for i, line in enumerate([lang] + text.strip("\n").split("\n")):
        p = doc.add_paragraph()
        set_font(p.add_run(line if line else " "), size=9, mono=True, bold=True if i == 0 else None,
                 color="#5F6B7A" if i == 0 else None)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(4 if i == 0 else 0)
        p.paragraph_format.left_indent = Cm(0.3)
        shade(p._p, "F2F4F6")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def table(doc, rows, widths=None, size=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    if widths:
        t.autofit = False
        for c, w in enumerate(widths):
            t.columns[c].width = Cm(w)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = ""
            p = cell.paragraphs[0]
            runs(p, str(val), size=size, bold=True if r == 0 else None, color="FFFFFF" if r == 0 else None)
            if r == 0:
                shade(cell._tc, "232F3E")
            elif r % 2 == 0:
                shade(cell._tc, "F2F4F6")
            if widths:
                cell.width = Cm(widths[c])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, path, caption, width_cm=16):
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(doc, f"[{caption}]", size=9.5, color="#5F6B7A", align=WD_ALIGN_PARAGRAPH.CENTER)


def _dp_cells():
    if DECISIONPIVOT is None:
        return "【评测进行中】", "【评测进行中】"
    d = DECISIONPIVOT
    return f"**{d['core_acc']:.1f}** / {d['pair_acc']:.1f} / {d['auto_at_5']:.1f}", f"{d['reference']:.1f}"


def speed_section(doc, figs):
    runs = speed_runs()
    heading(doc, "6. 推理速度与成本：每块芯片一个模型", 1)
    para(doc, "一次决策只是一次预填充加一个输出 token，所以我们在每块芯片上放一个完整的模型（不跨芯片切分），用同一个客户端比较四种芯片："
              "H100 80 GB（p5.48xlarge 的一块 GPU）、H200 141 GB（p5en.48xlarge 的一块 GPU）、RTX PRO 6000 Blackwell 96 GB（g7e.4xlarge）"
              "和 Trainium2（trn2.3xlarge，一颗芯片；模型在芯片内的 4 个逻辑核上 TP=4）。模型都是合并 LoRA 后的第 800 步检查点（bf16）。")
    heading(doc, "6.1 测试方法", 2)
    para(doc, "GPU 上用 vLLM 0.32.0 的官方镜像，每块 GPU 起一个服务；客户端与 Trainium2 完全相同：通过 `/v1/completions` 直接发送 token id，"
              "`max_tokens=1`，返回前 64 个对数概率，由客户端套用字母读出头：")
    code(doc, GPU_CMD, "Bash")
    bullet(doc, "**`bench_decision.py`：**(1) 一次一个请求，提示词是 `<bos>` 加随机 token id、长度恰好为 N，每个请求都是新的 id，前缀缓存不会命中；"
                "(2) OpenDecisions 提示词在并发 1、2、4、8 下的吞吐，每档 200 题。")
    bullet(doc, "**`stress_decision.py`（压力测试）：**512 token 的随机 token 提示词，并发从 1 翻倍到 128；每档有这么多个客户端背靠背地发请求，"
                "共 max(200, 8 × 并发) 个请求。")
    bullet(doc, "**精度：**合并后的检查点在一块 H200 上经 vLLM 服务，OpenDecisions 为 87.7（T = 1），与未合并的 ms-swift 离线评测（87.68）一致；"
                "拟合温度后为 88.4，与 3.3 节的 88.9 之差属于不同 GPU 之间的数值噪声。")
    para(doc, "说明：Trainium2 的数据是 5.3 节的现有结果（OpenDecisions 提示词，并发 1–8），压力测试尚未在 Trainium2 上运行，"
              "`stress_decision.py` 可以直接对 vLLM Neuron 服务运行，结果出来后替换本节中 Trainium2 的数据。", size=10, color="#5F6B7A")
    heading(doc, "6.2 延迟与吞吐", 2)
    figure(doc, figs / "fig4_chips.png", "图 4：每块芯片一个模型：延迟随提示词长度、吞吐与延迟随并发的变化（GPU 为压力测试，Trainium2 为现有结果，虚线）",
           width_cm=16.5)
    lengths = [w["prompt_tokens"] for w in runs["H100"]["bench"]["length_sweep"]]
    table(doc, [["提示词 token"] + [f"{n:,}" for n in lengths]] +
          [[label] + [f"{1000 * w['latency_p50_s']:,.0f} ms" for w in runs[label]["bench"]["length_sweep"]] for label, *_ in CHIPS],
          widths=[3.4] + [2.1] * len(lengths), size=9)
    para(doc, "[表：单次决策延迟 p50（一次一个请求，随机 token id）]", size=9.5, color="#5F6B7A", align=WD_ALIGN_PARAGRAPH.CENTER)
    rows = [["并发数"] + [label for label, *_ in CHIPS]]
    for c in (1, 2, 4, 8):
        rows.append([str(c)] + [next(f"{w['questions_per_s']:.2f}（{1000 * w['latency_p50_s']:,.0f} / {1000 * w['latency_p99_s']:,.0f} ms）"
                                     for w in runs[label]["bench"]["concurrency_sweep"] if w["concurrency"] == c) for label, *_ in CHIPS])
    table(doc, rows, widths=[1.8, 3.6, 3.6, 3.6, 3.6], size=9)
    para(doc, "[表：OpenDecisions 提示词上的吞吐：题/秒（延迟 p50 / p99）；提示词平均约 425 token]", size=9.5, color="#5F6B7A",
         align=WD_ALIGN_PARAGRAPH.CENTER)
    stressed = [label for label, *_ in CHIPS if runs[label]["stress"]]
    rows = [["并发数"] + stressed]
    for c in (1, 4, 16, 64, 128):
        rows.append([str(c)] + [next(f"{w['prompt_tokens_per_s']:,.0f} token/秒，{w['questions_per_s']:.1f} 题/秒（p50 {1000 * w['latency_p50_s']:,.0f} ms）"
                                     for w in runs[label]["stress"]["levels"] if w["concurrency"] == c) for label in stressed])
    table(doc, rows, widths=[1.8] + [(16.4 - 1.8) / len(stressed)] * len(stressed), size=8.5)
    para(doc, "[表：压力测试（512 token 随机提示词）；完整数据见代码仓库 docs/speed.md]", size=9.5, color="#5F6B7A",
         align=WD_ALIGN_PARAGRAPH.CENTER)
    bullet(doc, "**决策受算力限制：**一次决策只有预填充、没有解码，所以算力相同的 H100 和 H200 一样快（约 1.0–1.06 万 token/秒），"
                "H200 更大更快的显存在这里用不上；RTX Pro 6000 约为它们的 55%，一颗 Trainium2 约为 15%。")
    bullet(doc, "**GPU 很早就饱和：**并发 8–16 时吞吐已到平台，再增加并发只会排队：并发每翻一倍延迟翻一倍，吞吐不变。"
                "建议每块 GPU 保持 4–8 的并发（H100/H200 上 OpenDecisions 提示词的 p99 低于 0.5 秒），用更多副本横向扩展。")
    bullet(doc, "**一卡一模型线性扩展：**在 p5en.48xlarge 上 8 块 GPU 各起一个服务、同时以并发 8 处理 OpenDecisions 提示词，"
                "每块 GPU 保持单卡速度（25.4–26.2 题/秒），合计 205.7 题/秒，约每小时 74 万次决策。")
    heading(doc, "6.3 成本：每百万次决策", 2)
    para(doc, "按 OpenDecisions 提示词上测得的最高吞吐和 Amazon EC2 的 Linux 价格折算。按需价格取自 2026 年 12 月 9 日与 11 日读取的公开价目表"
              "（us-east-1 与 us-east-2 相同）；Trn2 实例通过 EC2 Capacity Blocks for ML 购买，没有按需价格，Capacity Block 价格为 2026 年 12 月 10 日"
              "查询到的 24 小时报价，会随时间和时长变化：")
    rows = [["芯片", "实例", "购买方式", "每小时价格", "每块芯片", "每块芯片每小时题数", "每百万次决策"]]
    for label, *_ in CHIPS:
        q = max(w["questions_per_s"] for w in runs[label]["bench"]["concurrency_sweep"])
        for inst, usd, n, how in PRICES[label]:
            rows.append([label, inst, how, f"${usd:,.2f}", f"${usd / n:.2f}", f"{q * 3600:,.0f}", f"**${usd / n / (q * 3600) * 1e6:,.0f}**"])
    table(doc, rows, widths=[2.2, 3.6, 2.8, 1.9, 1.7, 2.2, 2.0], size=8.5)
    bullet(doc, "**三种 GPU 的成本接近（按需 $76–85）：**H100 与 H200 一样快、价格更低，所以最便宜；RTX Pro 6000 每小时最便宜，但慢约一半。"
                "g7e.2xlarge（同样一块 RTX Pro 6000，8 个 vCPU、64 GiB 内存）每小时 $3.36，若速度相同约为每百万次 $68，但未实测。")
    bullet(doc, "**Trainium2 目前约贵一倍：**芯片每小时价格是这些 GPU 的 1/1.8–1/3.5，但当前 vLLM Neuron 下速度只有它们的 1/3.8–1/7。"
                "5.3 节中的提升方向（适配 Gemma 4 头维度的注意力内核、把多个决策打包进一个预填充段、FP8 权重）会直接改变这个结论。")
    bullet(doc, "以上是 EC2 实例价格；SageMaker 实时端点的 ml.* 实例另行计价，端点运行的是同样的 vLLM 服务和代码路径（第 4 节）。")


def build(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    figs = out / "figures"; figs.mkdir(exist_ok=True)
    for old in figs.glob("*.png"):
        old.unlink()
    _font()
    fig_readout(figs / "fig1_readout.png")
    fig_pipeline(figs / "fig2_pipeline.png")
    fig_latency(figs / "fig3_latency.png")
    fig_chips(figs / "fig4_chips.png")
    fig_leaderboard(figs / "fig5_leaderboard.png")
    dp_core, dp_ref = _dp_cells()

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.2)
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.element.rPr.rFonts.set(qn("w:eastAsia"), "等线")

    t = doc.add_heading(level=0)
    set_font(t.add_run("在亚马逊云科技上训练与部署 Jev 式决策模型"), size=20, bold=True, color=NAVY)
    para(doc, "by 【作者】 on 【日期】 in Amazon SageMaker AI, AWS Trainium, Generative AI", size=9.5, color="#5F6B7A")
    para(doc, "**摘要：**决策模型读入一段状态和一道有类型的题目（多选一、是/否、或在量表上打分），用一次前向、一个输出 token "
              "给出每个选项的校准概率。本文介绍如何用 Amazon SageMaker AI 训练作业以 LoRA 微调开源大模型得到这样的模型，"
              "如何用 SageMaker 实时端点或 AWS Trainium2（Amazon EC2 trn2.3xlarge + vLLM Neuron）部署它，"
              "以及它在 OpenDecisions、JevBench 公开集和 DecisionPivot 三个基准上的表现。我们最好的模型基于 Gemma-4-31B-it，"
              "在 OpenDecisions 上 Capability 为 88.9（训练后拟合温度；不拟合时为 87.7），与 Jeff-1.1-Large（89.0）接近，DecisionPivot 参考赛道 56.8；"
              "我们用同一个客户端、每块芯片一个完整模型，比较了 H100、H200、RTX Pro 6000 和 Trainium2：512 个 token 的提示下单次决策分别为 57、56、103 和 260 ms，"
              "每块芯片每秒处理 25.3、25.8、13.8 和 3.6 道 OpenDecisions 题目；按 EC2 价格折算，每百万次决策三种 GPU 为 $76–85，Trainium2 为 $170。")

    para(doc, "**目录**", size=11)
    for i, s_ in enumerate(["Jev 式决策模型简介", "方案架构", "在 SageMaker 上训练", "部署到 SageMaker 实时端点",
                            "部署到 AWS Trainium2", "推理速度与成本：每块芯片一个模型", "基准测试结果", "总结", "参考资料"], 1):
        para(doc, f"{i:02d}  {s_}", size=10.5, space_after=1)

    para(doc, "**相关产品：**Amazon SageMaker AI — 托管的模型训练与实时推理；AWS Trainium — 面向生成式 AI 的自研加速芯片"
              "（Amazon EC2 Trn2 实例）；Amazon S3；Amazon ECR。")

    # 1 ------------------------------------------------------------------------------------------------------------
    heading(doc, "1. Jev 式决策模型简介", 1)
    para(doc, "很多业务环节需要的不是一段生成的文字，而是一个可以直接用于自动化的判断：工单该派给哪个团队、"
              "两个问题是否在问同一件事、一条评价有多正面。Jev 是这类“决策 API”的代表：输入状态（文本、JSON 记录或一段对话）"
              "和一道题，输出每个选项的概率。题目有三种类型：")
    bullet(doc, "**choice**：从 N 个选项中选一个；")
    bullet(doc, "**noul**（是/否）：输出 P(是)；")
    bullet(doc, "**score**：在有序量表（例如“非常负面”到“非常正面”）上给出每一档的概率。")
    para(doc, "下面是一个请求和返回的例子（与本文 SageMaker 端点的接口一致）：")
    code(doc, EXAMPLE_JSON, "JSON")
    para(doc, "Geuter 等人在论文 *Releasing the Inner Jev* 中给出了一个简单的开源做法（Jeff 系列模型）：把每个选项写在一个字母后面，"
              "让模型读完提示词后，只看最后一个位置上各字母的 logits，加上一个可训练的偏置，再除以按题型拟合的温度，经 softmax 得到选项概率。"
              "整个决策是一次前向、不需要生成，所以延迟低、输出天然是概率，并且可以通过温度校准，让“说 80% 的事情大约 80% 会发生”。")
    figure(doc, figs / "fig1_readout.png", "图 1：字母读出：一次前向得到每个选项的概率")
    para(doc, "评测上我们沿用 OpenDecisions 的官方指标：**Capability = (Intelligence + Calibration) / 2**。Intelligence 是按机会校正的准确率"
              "（0 为随机猜测，100 为全对），Calibration 为 100 ·（1 − ECE / 0.5），两者都按题型和难度档加权平均。")

    # 2 ------------------------------------------------------------------------------------------------------------
    heading(doc, "2. 方案架构", 1)
    para(doc, "训练数据（Jeff 公开的 DecisionBank-260k，约 26 万道题，目标为软标签分布）和基座模型放在 Amazon S3。"
              "同一个容器镜像（推送到 Amazon ECR）既是训练作业的镜像，也是推理端点的镜像。训练作业把 LoRA 检查点同步回 S3，"
              "之后可以部署为 SageMaker 实时端点（GPU），或者把 LoRA 合并进基座权重后，用 vLLM Neuron 部署在 Trainium2 上。")
    figure(doc, figs / "fig2_pipeline.png", "图 2：训练与部署流程")
    para(doc, "模型侧，我们在开源的 ms-swift 上增加了 decision 任务：`generic_decision_chat` 提示词模板、字母读出头、"
              "按题目目标分布计算的交叉熵（可选加上打分题的 RPS 项）、训练后按题型拟合温度并写入检查点的 `scoring_head.json`。"
              "推理服务和离线评测使用同一份代码，因此端点返回的概率与离线评测完全一致。")

    # 3 ------------------------------------------------------------------------------------------------------------
    heading(doc, "3. 在 SageMaker 上训练", 1)
    heading(doc, "3.1 准备数据、模型与镜像", 2)
    para(doc, "SageMaker 只读取本区域的 S3，所以数据和基座模型需要在每个要使用的区域各放一份。镜像约 45 GB；"
              "`build_and_push.sh` 先推送 OCI 格式，再改写成端点能接受的 Docker v2 格式：")
    code(doc, SETUP_CMDS, "Bash")
    heading(doc, "3.2 提交训练作业", 2)
    para(doc, "大 GPU 实例的容量常常是训练的第一道门槛。`submit_training_job.py` 的 `--race` 会把同一个作业同时提交到多个实例类型和区域，"
              "第一个拿到容量开始运行的作业被保留，其余自动停止。`--instance-type` 中的 `:4` 表示每块 GPU 一次处理的题数"
              "（80 GB 显存的 GPU 上 31B 模型为 4），梯度累积会保持每步 192 道题不变。`--` 之后是本文最佳模型的参数："
              "Jeff 1.1 的学习率与调度（1500 步，学习率 2e-5，仅交叉熵，取第 800 步），并用 `--target_regex` 把 LoRA 限制在语言模型上"
              "（Gemma 4 会连同视觉塔一起加载）：")
    code(doc, TRAIN_CMD, "Bash")
    para(doc, "训练配方的默认值如下；`--` 之后的参数直接传给 `swift sft`，覆盖这些默认值（上面的命令覆盖了步数、学习率、调度、损失和 LoRA 的目标层）：")
    table(doc, [["设置", "取值"],
                ["读出", "字母读出（A–Z），字母偏置与 LoRA 一起训练"],
                ["LoRA", "rank 32，alpha 64，all-linear"],
                ["损失", "目标分布上的交叉熵 + 0.5 × RPS（仅打分题）；`--loss_type scoring` 只用交叉熵"],
                ["批大小 / 步数", "每步 192 道题；默认 800 步，学习率 1e-4"],
                ["长度", "最长 8192 token，`--group_by_length true` 按长度分组以减少填充"],
                ["检查点", "每 100 步一个，训练中同步到 `$B/jobs/<job>/checkpoints/`；Spot 中断后自动续训"],
                ["温度", "训练结束后在留出数据上按题型拟合（见 3.3 节）"]], widths=[3.5, 12.5])
    heading(doc, "3.3 温度拟合", 2)
    para(doc, "字母 logits 先除以按题型拟合的温度 T 再做 softmax。温度只改变概率的置信程度，从不改变最可能的答案，所以只影响 Calibration。"
              "温度在训练之后、在留出数据上拟合，从不使用任何基准的数据：")
    table(doc, [["题型", "拟合数据", "温度 T"],
                ["是/否（noul）", "3,884 道验证题（Brier）", "0.99"],
                ["打分（score）", "3,884 道验证题（RPS）", "1.00"],
                ["选择（choice）", "decider 1.10.0 留出任务中的 3,300 道选择题（NLL）", "1.28"]], widths=[3.5, 9.5, 3])
    para(doc, "选择题温度大于 1，说明训练后的模型在困难的选择题上偏自信。在 DecisionBank 验证题上拟合的选择题温度是 0.96，反而让模型更自信；"
              "在 decider 留出任务上拟合的 1.28 让 OpenDecisions 的 Calibration 从 93.0 提升到 95.4，Capability 从 87.7 提升到 88.9。"
              "SageMaker 端点和 Trainium2 客户端从检查点的 `scoring_head.json` 读取温度；本文最佳检查点（第 800 步）里存的是 T = 1，"
              "部署前需要把拟合的温度写进去。")
    heading(doc, "3.4 实测与经验", 2)
    bullet(doc, "**训练时间：**本文的 31B 结果是用同一配方在 8× H200 的 GPU 实例上训练的（用代码仓库的训练镜像，不是 SageMaker 训练作业），每步约 9.5 秒，一次 1500 步的训练加评测约 5.5 小时；"
                "31B 模型尚未以 SageMaker 训练作业完整跑完一次。")
    bullet(doc, "**配额与容量：**Service Quotas 控制台显示有配额并不代表 `CreateTrainingJob` 会接受，提交是最可靠的检验，被拒绝的提交不产生费用。"
                "被接受也不代表有容量：我们的竞速中 p4de 在 4 分钟内开始运行，其他类型等待超过 20 分钟。稳定获得 H100/H200 容量需要提升配额或使用训练计划。")
    bullet(doc, "**监控：**`aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix <job> --follow`；第一步约 160 秒（内核编译）。")
    bullet(doc, "训练作业本身不跑基准评测；检查点可以在 GPU 实例上用 `scripts/eval_decision_suite.sh` 评测。")

    # 4 ------------------------------------------------------------------------------------------------------------
    heading(doc, "4. 部署到 SageMaker 实时端点", 1)
    para(doc, "推理镜像基于 `vllm/vllm-openai:v0.32.0`：每块 GPU 起一个 vLLM 服务（每块 GPU 一个完整模型，不切分），"
              "前面是一个很小的 FastAPI 前端（`sagemaker/serve.py`，`GET /ping`、`POST /invocations`，端口 8080）。"
              "一次决策只是一次预填充加一个输出 token：前端按训练时的模板渲染提示词，以 token id 调用 vLLM 的 `/v1/completions`"
              "（`max_tokens=1`，返回前 64 个对数概率），再在主机上套用训练好的字母读出头（偏置与温度来自 `scoring_head.json`），"
              "与第 6 节测速用的是同一条代码路径。")
    para(doc, "`deploy_endpoint.py` 把模型组装到 S3（基座加 LoRA 检查点，服务端启动时合并；或者直接给合并好的模型），"
              "创建模型、端点配置和端点；端点已存在时原地更新、不中断服务；遇到容量或配额不足时自动尝试下一个实例类型。"
              "Gemma-4-31B-it 的权重有 62 GB，先合并一次 LoRA 再上传，每块 H100 一个副本。"
              "基座或合并后的模型必须和端点在同一区域，检查点可以在别的区域。")
    heading(doc, "4.1 部署", 2)
    code(doc, DEPLOY_CMD, "Bash")
    heading(doc, "4.2 查看启动、测试和删除", 2)
    para(doc, "创建端点后约 5 分钟容器启动，CloudWatch 日志组才出现。启动失败时 SageMaker 会反复重启容器，直到启动超时（默认 20 分钟）"
              "才把端点标为失败，所以出问题时直接看日志，不必等待。处于 Creating 状态的端点不能删除，想立即重试就换一个 `--name` 或区域。")
    code(doc, TEST_CMD, "Bash")
    para(doc, "在程序里调用：请求可以是一道题、一个列表或 `{\"instances\": [...]}`，每道题返回选项名 `keys`、校准后的概率 `probs`"
              "和最可能的答案 `answer`（见第 1 节的例子）；格式错误返回 HTTP 400，SageMaker 以 `ModelError` 转给调用方。")
    code(doc, INVOKE_PY, "Python")
    heading(doc, "4.3 实测结果", 2)
    para(doc, "我们用 Qwen3.5-2B 把训练和部署完整跑了一遍（2026 年 12 月 11 日）：训练作业在 us-east-1 的 ml.p4d.24xlarge 上 45 分钟完成 800 步，"
              "验证集准确率 0.836；端点部署在 us-east-2 的 ml.g6e.xlarge（一块 L40S）上，创建后 9 分钟可用（启动时合并 LoRA 只要 13 秒）。")
    table(doc, [["指标（Qwen3.5-2B，checkpoint-800，一台 ml.g6e.xlarge）", "vLLM 端点", "旧的 TransformersEngine 端点"],
                ["验证集准确率（前 512 题）", "0.826", "0.820"],
                ["每个请求 1 题，中位延迟", "91–95 ms", "95 ms"],
                ["每个请求 16 题，中位延迟（吞吐）", "0.26–0.33 s（49–57 题/秒）", "1.42 s（9.3 题/秒）"],
                ["每个请求 128 题，中位延迟（吞吐）", "2.11 s（64 题/秒）", ""]], widths=[7, 4.5, 4.5])
    para(doc, "成批的题目由 vLLM 连续批处理：每个请求 16 题时，吞吐是旧服务的 5–6 倍。"
              "部署时要注意：vLLM 0.32 镜像基于 CUDA 13，端点的宿主机镜像要选 NVIDIA 驱动 580 的 `al2023-ami-sagemaker-inference-gpu-4-1`"
              "（`deploy_endpoint.py` 的默认值）；端点创建时不检查容量，某个区域拿不到实例时可以换区域部署。")
    # 5 ------------------------------------------------------------------------------------------------------------
    heading(doc, "5. 部署到 AWS Trainium2", 1)
    heading(doc, "5.1 部署方式", 2)
    para(doc, "我们把 Gemma-4-31B-it 部署在一台 trn2.3xlarge 上（1 颗 Trainium2 芯片，LNC=2 时 4 个逻辑 NeuronCore，96 GB HBM，TP=4）。"
              "一次决策只是一次预填充加一个输出 token：服务端（vLLM Neuron，OpenAI 兼容接口）以 `max_tokens=1` 返回下一个 token 的前 64 个对数概率，"
              "客户端在主机上套用字母读出头（偏置与温度来自 `scoring_head.json`），公式与 GPU 上的 ms-swift 完全一致。"
              "客户端直接发送 token id，服务端不重新分词，保证提示词与训练时逐 token 相同。")
    para(doc, "vLLM Neuron 对这个模型没有 LoRA 路径，所以先用 `merge_lora.py` 把 LoRA 合并进基座权重（float32 计算 W + (α/r)·B·A，以 bf16 分片存储，"
              "并复制 `scoring_head.json`）：")
    code(doc, TRN2_CMD, "Bash")
    para(doc, "首次启动需要编译计算图，默认的 5 个预填充桶（128、256、512、1024、2048）约 640 秒；之后的启动复用 `~/.cache/vllm/neuron` 中的编译缓存。")
    heading(doc, "5.2 精度：与 GPU 一致", 2)
    table(doc, [["OpenDecisions 全集（2,352 题），基座模型零样本", "Capability", "Intelligence", "Calibration"],
                ["Trainium2（本部署）", "**72.9**", "75.6", "70.1"],
                ["GPU（ms-swift TransformersEngine，相同提示词）", "72.7", "", ""]], widths=[8, 2.6, 2.6, 2.6])
    para(doc, "与 CPU 上的 Hugging Face 前向逐题对比 60 道题：56 道的选项概率总变差距离（TVD）小于 1e-3，最大字母对数概率差的中位数为 1.2e-7；"
              "只有 1 道处于 bf16 精度边界的打分题答案不同。")
    heading(doc, "5.3 推理速度", 2)
    figure(doc, figs / "fig3_latency.png", "图 3：Trainium2 上单次决策延迟随提示词长度的变化（一次一个请求，p50）", width_cm=14)
    table(doc, [["并发数", "题/秒", "token/秒", "延迟 p50 / p99"],
                ["1", "3.48", "1,496", "259 / 700 ms"],
                ["2", "3.60", "1,497", "514 / 1,088 ms"],
                ["4", "3.60", "1,517", "1,093 / 1,530 ms"],
                ["8", "3.64", "1,533", "2,121 / 2,947 ms"]], widths=[3, 3, 3, 5])
    para(doc, "[表：OpenDecisions 提示词上的吞吐（默认预填充桶；提示词平均 425 token，最长 1,730）]", size=9.5, color="#5F6B7A",
         align=WD_ALIGN_PARAGRAPH.CENTER)
    bullet(doc, "**每个预填充段有固定开销。**小桶让短提示词更快（128 token 只需 166 ms），大桶让长提示词更快（2,048 token 为 699 ms，"
                "只用 512 桶时为 1,026 ms）。")
    bullet(doc, "**并发不增加吞吐。**vLLM Neuron 一次只预填充一个序列，而决策只有预填充，所以请求排队：延迟随并发线性增长，吞吐稳定在约 3.6 题/秒。"
                "追求延迟时用 1–2 的并发；追求吞吐时保持一个短队列，并按实例数横向扩展。")
    bullet(doc, "**容量：**一台 trn2.3xlarge 每小时约可处理 1.3 万道 OpenDecisions 规模的题目。")
    bullet(doc, "**提升空间：**512 token 用时 260 ms 约为芯片 bf16 峰值的 20%。Gemma 4 的注意力头维度（256 和 512）超出当前 NKI 注意力内核支持的 128，"
                "注意力走的是 PyTorch 实现；FP8 权重、把多个短决策打包进一个预填充段，都是后续可以提速的方向。")
    para(doc, "说明：以上精度和速度都是用基座模型（零样本读出头）测得的，速度与是否微调无关。LoRA 合并脚本已经在真实检查点上验证："
              "合并后的第 800 步检查点由 GPU 上的 vLLM 服务时，OpenDecisions 为 87.7（T = 1），与未合并的离线评测（87.68）一致（见第 6 节）；"
              "合并后的检查点尚未在 Trainium2 上实测。")
    speed_section(doc, figs)

    # 7 ------------------------------------------------------------------------------------------------------------
    heading(doc, "7. 基准测试结果", 1)
    para(doc, "最佳检查点：Gemma-4-31B-it + LoRA r32，Jeff 1.1 调度（1500 步，学习率 2e-5），只用交叉熵损失，第 800 步，`generic_decision_chat` 提示词。"
              "OpenDecisions 与 JevBench 为 8× H200 上的评测（11 月 1 日），DecisionPivot 为 8× H100 上的评测（12 月 10 日）；"
              "“拟合温度”使用 3.3 节的温度，“不拟合”即 T = 1：")
    table(doc, [["基准", "指标", "拟合温度", "不拟合（T = 1）", "参考"],
                ["OpenDecisions（2,352 题）", "Capability（Intelligence / Calibration）",
                 "**88.9**（82.4 / 95.4）", "87.7（82.4 / 93.0）", "Jeff-1.1-Large 89.0；StartLux-Decision v1.1 27B 88.5；Jev 1.13 80.1"],
                ["JevBench 公开集（231 题）", "Capability（Intelligence / Calibration）", "**83.5**（79.7 / 87.3）", "83.8（79.7 / 87.9）", ""],
                ["DecisionPivot v1.1 核心赛道", "准确率 / 成对准确率 / auto_at_5", "", dp_core, "Perplexity Decider v1.1（27B）：83.4 / 70.1 / 72.3；StartLux-Decision v1.1 27B：71.7 / 46.3 / 41.8"],
                ["DecisionPivot v1.1 参考赛道（35 个公开测试集）", "总分（7 层平均）", "", dp_ref + "（34/35 个任务）", "StartLux-Decision v1.1 27B 57.5；Perplexity Decider v1.1 57.1；Jev 1.13 55.2"]],
          widths=[3.2, 3.2, 3.0, 3.0, 4.0], size=9)
    figure(doc, figs / "fig5_leaderboard.png", "图 5：OpenDecisions 排行榜（单次前向系统；本文为拟合温度后的 88.86）", width_cm=14)
    bullet(doc, "**OpenDecisions 与 JevBench** 使用 OpenDecisions 官方 `score.py`（JevBench v1.6 的复现）。同一检查点 12 月在 8× H100 上复测为 "
                "OpenDecisions 88.5（拟合温度）/ 87.5（不拟合）、JevBench 82.6 / 83.7，与首次评测的差别属于 GPU 之间的数值噪声。")
    bullet(doc, "**DecisionPivot** 有 48 个任务、41,904 道题：13 个带对照组（同一案例只改一处关键事实、答案随之翻转）的生成任务构成核心赛道，"
                "35 个公开测试集构成参考赛道。成对准确率要求一个对照组的每道题都答对；auto_at_5 是能以 ≤5% 错误率自动决策的题目比例。"
                "它的题目只用于评测，从未进入训练数据。"
                "参考赛道的 browsesafe 有 13 个网页太长、在 80 GB 显存中放不下，不足 99% 的题有答案，按基准的规则不计分，所以总分基于其余 34 个任务。"
                "在核心赛道上，我们与 StartLux-Decision v1.1 27B 持平，但比 Perplexity Decider v1.1 低约 11 分（准确率）和 24 分（成对准确率）。")
    bullet(doc, "**温度的作用：**同一组温度让 OpenDecisions 的 Calibration 从 93.0 提升到 95.4，但让 JevBench 公开集从 87.9 略降到 87.3，"
                "所以表中两种结果都列出。DecisionPivot 只用检查点自身的概率（T = 1）评测。")
    bullet(doc, "**噪声：**各项消融（RPS 项、读出头、字母偏置、随机种子）的差别都在 1–2 分以内，与不同种子之间的波动相当。")

    # 8 ------------------------------------------------------------------------------------------------------------
    heading(doc, "8. 总结", 1)
    para(doc, "本文展示了在亚马逊云科技上构建 Jev 式决策模型的完整路径：")
    numbered(doc, "**训练：**用 SageMaker 训练作业以 LoRA 微调开源模型，竞速提交解决 GPU 容量问题，检查点自动同步到 S3，中断后自动续训；", 1)
    numbered(doc, "**部署：**检查点合并 LoRA 后用 vLLM 服务：SageMaker 实时端点（GPU，每块 GPU 一个副本）或 Trainium2（vLLM Neuron），精度与离线评测一致；", 2)
    numbered(doc, "**速度与成本：**一次决策只是一次预填充，受算力限制。每块芯片一个模型时，H100 与 H200 一样快（512 token 约 57 ms，每秒约 25 题），"
                  "RTX Pro 6000 约为其 55%，Trainium2 约为 15%；每百万次决策三种 GPU 为 $76–85，Trainium2 为 $170；", 3)
    numbered(doc, "**效果：**基于 Gemma-4-31B-it 的模型在 OpenDecisions 上达到 88.9（拟合温度后），"
                  "与当前最好的开源决策模型 Jeff-1.1-Large（89.0）接近。", 4)
    para(doc, "代码、文档与全部实验结果见本文代码仓库。")

    # 9 ------------------------------------------------------------------------------------------------------------
    heading(doc, "9. 参考资料", 1)
    for i, ref in enumerate(["Geuter, Cheng, Alvarez-Melis：Releasing the Inner Jev: A Simple Recipe for Open Decision Models（arXiv 2610.17205）",
                "Hugging Face：jgeuter/OpenDecisions 数据集与 score.py",
                "Hugging Face：startlux-models/DecisionPivot 数据集",
                "Hugging Face：DecisionBank 数据集；jgeuter/Jeff-1.1-Large 模型卡",
                "GitHub：modelscope/ms-swift；Mapika/decider",
                "Google：Gemma-4-31B-it 模型",
                "Amazon SageMaker AI 开发者指南：训练作业与实时推理",
                "AWS Neuron 文档：vLLM on Neuron；Amazon EC2 Trn2 实例",
                "vLLM：vllm-project/vllm（v0.32.0）",
                "本文示例代码：【代码仓库链接待补充】"], 1):
        numbered(doc, ref, i)

    para(doc, "*前述特定亚马逊云科技生成式人工智能相关的服务目前在亚马逊云科技海外区域可用。亚马逊云科技中国区域相关云服务由西云数据和光环新网运营，"
              "具体信息以中国区域官网为准。本文实验在亚马逊云科技海外区域（us-east-1、us-east-2）完成，中国区域可用的实例类型请以官网为准。",
         size=9, color="#5F6B7A")

    heading(doc, "本篇作者", 1)
    para(doc, "【作者照片】", size=9, color="#5F6B7A")
    para(doc, "**Chuang Zhang**", size=11)
    para(doc, "亚马逊云科技 AI Field Lab 应用科学家，主要关注大模型训练、决策模型与概率校准。【请确认中文署名与简介】", size=10)

    path = out / "gemma4_31b_decision_model_blog.docx"
    doc.save(str(path))
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/blog")
    print(build(Path(ap.parse_args().out)))

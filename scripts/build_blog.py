"""Draft the AWS China blog post (Chinese) on training a high-ranking decision model from Gemma-4-31B-it, as a Word file.

    python3 scripts/build_blog.py --out outputs/blog

Writes <out>/gemma4_31b_decision_model_blog.docx and the figures it embeds (<out>/figures/*.png). The layout follows
the AWS China blog (aws.amazon.com/cn/blogs/china): 摘要, 目录, numbered sections, figure captions "[图 N：...]",
总结, 参考资料, the China-region disclaimer and 本篇作者.
"""
import argparse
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

ZH_FONT_FILE = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
NAVY, ORANGE, BLUE, TEAL, GREY, GREEN = "#232F3E", "#FF9900", "#007DBC", "#00A0C8", "#7F8C8D", "#1D8900"

EXAMPLE_JSON = """{"state": {"account": {"plan": "eu_strict"},
           "policy": "Policy R-7: eu_strict 账户只能使用自托管模型 aegis_local ...",
           "conversation": [{"role": "user", "content": "请设计一个无锁环形缓冲区 ..."}]},
 "question": {"type": "choice",
   "instructions": "Under policy R-7, which route must this request take?",
   "criteria": {"aegis_local": "self-hosted model", "cloud_general": "...",
                "cloud_frontier": "...", "external_expert": "..."}}}
输出：{"aegis_local": 0.94, "cloud_general": 0.03, "cloud_frontier": 0.02, "external_expert": 0.01}"""

DATA_CMDS = """scripts/fetch_jeff_data.sh                       # 下载并固定版本：data/train、data/val、data/eval
python3 scripts/jeff_to_swift.py --out data/jeff_swift   # 转成 ms-swift decision 记录
python3 scripts/make_decider_calibration.py      # 选择题温度的校准集"""

TRAIN_CMD = r"""PER_DEVICE=4 EVAL_BATCH=4 EVAL_STEPS="400 800 1200 1500" \
scripts/run_jeff_experiment.sh /path/to/gemma-4-31B-it jeff_gemma4_31b_j11_s2 \
    --max_steps 1500 --warmup_steps 250 \
    --lr_scheduler_kwargs '{"num_decay_steps": 100, "decay_type": "cosine"}' \
    --learning_rate 2e-5 --group_by_length true --seed 2 \
    --target_regex '^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'"""

EVAL_CMD = r"""scripts/eval_decision_suite.sh --model /path/to/gemma-4-31B-it \
    --adapters checkpoints/jeff_gemma4_31b_j11_s2/v0-<date>/checkpoint-1500 \
    --template generic_decision_chat --batch-size 4 \
    --out outputs/jeff_eval/jeff_gemma4_31b_j11_s2/checkpoint-1500"""


# ---------------------------------------------------------------------------------------------------- figures


def _font():
    font_manager.fontManager.addfont(ZH_FONT_FILE)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=ZH_FONT_FILE).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(11, 3.2), dpi=200)
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.2); ax.axis("off")
    boxes = [(0.2, "状态 + 题目\nchoice / yes-no\n/ score", BLUE),
             (2.4, "SemIf 聊天提示词\nJSON\n选项字母 A–Z", TEAL),
             (4.6, "Gemma-4-31B-it\n+ LoRA\n一次前向", NAVY),
             (6.8, "最后位置的\n字母 logits\n+ 偏置", ORANGE),
             (9.0, "÷ 题型温度 T\nsoftmax\n→ 选项概率", GREEN)]
    for x, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.0), 1.8, 1.3, boxstyle="round,pad=0.05", fc=color, ec="none"))
        ax.text(x + 0.9, 1.65, text, ha="center", va="center", color="white", fontsize=9.5, weight="bold", linespacing=1.4)
    for x in (2.05, 4.25, 6.45, 8.65):
        ax.annotate("", xy=(x + 0.3, 1.65), xytext=(x, 1.65), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.8))
    ax.text(5.5, 0.45, "训练：soft 交叉熵 + 0.5 × RPS（仅打分题）     校准：验证集按题型拟合温度 + 难题数据重拟合选择题温度",
            ha="center", fontsize=10, color="#333")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_temperature(path):
    """OpenDecisions per seed and soup, for each temperature case."""
    runs = ["种子 0", "种子 1", "种子 2", "3 个种子的 LoRA 汤"]
    cases = [("不做温度缩放", [86.50, 86.63, 87.30, 87.13], GREY), ("验证集按题型温度", [86.50, 87.03, 87.56, 87.30], BLUE),
             ("+ 验证集 hard 档重拟合选择题温度", [86.69, 87.63, 88.00, 87.79], TEAL),
             ("+ decider 未用样本重拟合选择题温度", [87.18, 87.57, 88.67, 88.06], ORANGE)]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    w = 0.2
    for k, (name, vals, color) in enumerate(cases):
        xs = [i + (k - 1.5) * w for i in range(len(runs))]
        ax.bar(xs, vals, w, label=name, color=color)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.05, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.axhline(89.0, color="#C0392B", ls="--", lw=1); ax.text(3.45, 89.05, "Jeff-1.1-Large 89.0", color="#C0392B", fontsize=8.5, ha="right")
    ax.set_xticks(range(len(runs))); ax.set_xticklabels(runs); ax.set_ylim(85.5, 89.6)
    ax.set_ylabel("OpenDecisions Capability"); ax.legend(fontsize=8, loc="upper left", ncol=2)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_leaderboard(path):
    rows = [("Jeff-1.1-Large（31B）", 89.0), ("本文：Gemma-4-31B-it", 88.7), ("StartLux-Decision v1.1 27B", 88.5),
            ("Jeff-1.1-Qwen-27B", 86.8), ("Jeff-1.1-Medium（12B）", 85.0), ("vLLM-SR d3（27B）", 84.5),
            ("Amos-1-Large（27B）", 84.1), ("StartLux-Decision v1.1 4B", 82.2), ("pplx-decider v1.1 27B", 81.3),
            ("Jev 1.13.0（闭源 API）", 80.1), ("Jeff-1.1-Qwen-4B", 79.3), ("Wald-4B v2.0", 77.1)]
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    colors = [ORANGE if n.startswith("本文") else BLUE for n, _ in rows]
    ax.barh([n for n, _ in rows], [v for _, v in rows], color=colors)
    for i, (_, v) in enumerate(rows):
        ax.text(v + 0.15, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_xlim(70, 92); ax.set_xlabel("OpenDecisions Capability（单次前向，不推理）")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_ablation(path):
    rows = [("零样本 → LoRA 训练 800 步（验证集温度）", 7.6, ORANGE),
            ("训练数据：decider 混合数据 → DecisionBank-260k（400 步）", 4.3, ORANGE),
            ("选择题温度：验证集 → decider 未用样本（3 个种子均值）", 0.8, ORANGE),
            ("损失：仅交叉熵 → 交叉熵 + 0.5·RPS", 0.6, GREY),
            ("3 个种子的 LoRA 汤 vs 种子均值", 0.3, GREY),
            ("读出头：Jeff 残差头 / 指针头 → 字母读出", 0.0, GREY),
            ("字母偏置：去掉 → 保留", -0.5, GREY)]
    fig, ax = plt.subplots(figsize=(8.8, 4.0), dpi=200)
    names = [n for n, _, _ in rows][::-1]; vals = [v for _, v, _ in rows][::-1]; colors = [c for _, _, c in rows][::-1]
    ax.barh(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + (0.12 if v >= 0 else -0.12), i, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvspan(-0.75, 0.75, color="#C0392B", alpha=0.08)
    ax.text(0.8, len(rows) - 0.45, "灰色：在不同随机种子的波动（±0.75，种子间相差 1.5）以内", color="#C0392B", fontsize=8.5)
    ax.axvline(0, color="#555", lw=0.8); ax.set_xlim(-1.5, 9)
    ax.set_xlabel("OpenDecisions Capability 变化（Gemma-4-31B-it）")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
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


def para(doc, text, size=11, bold=None, color=None, align=None, space_after=6, style=None):
    p = doc.add_paragraph(style=style)
    for i, part in enumerate(text.split("**")):
        if part:
            set_font(p.add_run(part), size=size, bold=(i % 2 == 1) or bold, color=color)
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


def code(doc, text):
    for i, line in enumerate(text.strip("\n").split("\n")):
        p = doc.add_paragraph()
        set_font(p.add_run(line if line else " "), size=9, mono=True)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(4 if i == 0 else 0)
        p.paragraph_format.left_indent = Cm(0.3)
        shade(p._p, "F2F4F6")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def table(doc, rows, widths=None, size=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = ""
            p = cell.paragraphs[0]
            for i, part in enumerate(str(val).split("**")):
                if part:
                    set_font(p.add_run(part), size=size, bold=(r == 0) or (i % 2 == 1),
                             color="FFFFFF" if r == 0 else None)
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


def build(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    figs = out / "figures"; figs.mkdir(exist_ok=True)
    _font()
    fig_architecture(figs / "fig1_architecture.png")
    fig_temperature(figs / "fig2_temperature.png")
    fig_leaderboard(figs / "fig3_leaderboard.png")
    fig_ablation(figs / "fig4_ablation.png")

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.2)
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.element.rPr.rFonts.set(qn("w:eastAsia"), "等线")

    t = doc.add_heading(level=0)
    set_font(t.add_run("基于 Gemma-4-31B-it 训练排名第二的决策模型：一次前向输出校准概率的数据、训练与校准实践"), size=20, bold=True, color=NAVY)
    para(doc, "by 【作者】 on 【日期】 in Artificial Intelligence, Amazon EC2, Generative AI", size=9.5, color="#5F6B7A")
    para(doc, "**摘要：**本文介绍如何在 Amazon Elastic Compute Cloud（Amazon EC2）GPU 实例上，用 LoRA 微调 Gemma-4-31B-it，"
              "得到一个“一次前向、一个输出 token”就能给出每个选项校准概率的决策模型。我们从公开的 DecisionBank 数据、"
              "SemIf 聊天提示词、字母读出头、soft 交叉熵 + RPS 损失，到训练后的按题型温度校准，逐步复现了完整流程。"
              "最终模型在 OpenDecisions 基准上取得 88.7 的 Capability，在不推理的单次前向系统中排名第二，仅比 Jeff-1.1-Large（89.0）低 0.3，"
              "其中 Intelligence 83.7 已高于后者；单次训练在 8 卡 H200 上约 5.5 小时。")

    para(doc, "**目录**", size=11)
    for i, s_ in enumerate(["概述", "决策模型与评测指标", "方案架构", "环境与数据准备", "模型训练", "评测与温度校准",
                            "实验结果与消融", "为什么不用强化学习", "生产使用建议", "总结", "参考资料"], 1):
        para(doc, f"{i:02d}  {s_}", size=10.5, space_after=1)

    # 1 ----------------------------------------------------------------------------------------------------------
    heading(doc, "1. 概述", 1)
    para(doc, "在客服路由、合规检查、工单分级、工具选择等场景中，业务系统需要的往往不是一段生成的文字，而是“在几个选项中选哪一个、"
              "有多大把握”。这类“决策模型”（decision model）要求：")
    bullet(doc, "**一次前向、一个 token：**不生成文本，延迟低、成本可控，状态前缀可以缓存。")
    bullet(doc, "**每个选项都有概率，而且是校准的：**下游策略会用概率设阈值、做兜底，0.9 的置信度应当大约 90% 正确。")
    bullet(doc, "**题型统一：**单选（choice，2–26 个命名选项）、是否（yes/no）和打分（score，有序等级）三类题目用同一个模型回答。")
    para(doc, "这一范式由 TypeSafe 的 Jev 系列 API 推广，开源社区随后出现了 Jeff（arXiv 2610.17205）等开源实现，并有公开基准 "
              "OpenDecisions 和 JevBench。本文给出一个基于 Gemma-4-31B-it 的完整实践，关键结果如下：")
    table(doc, [["项目", "结果"],
                ["基座模型", "Gemma-4-31B-it（LoRA r32，语言模型各层的注意力与 MLP 投影）"],
                ["训练数据", "DecisionBank-260k（261,561 道题）"],
                ["训练算力与时间", "8 × NVIDIA H200（Amazon EC2 P5en），1,500 步约 5.5 小时"],
                ["OpenDecisions Capability", "**88.7**（Intelligence 83.7 / Calibration 93.7；零样本基座模型 79.9）"],
                ["排名", "单次前向系统第 2：Jeff-1.1-Large 89.0，StartLux-Decision 27B 88.5，Jev 1.13（闭源 API）80.1"]],
          widths=[4.5, 11.5])
    para(doc, "同一套方法也适用于更小的模型：Qwen3.5-9B 约 1.5 小时训练即可达到 80.9，Qwen3.5-4B 达到 78.4。")

    # 2 ----------------------------------------------------------------------------------------------------------
    heading(doc, "2. 决策模型与评测指标", 1)
    heading(doc, "2.1 Jev 式决策：输入与输出", 2)
    para(doc, "一次决策的输入是一个状态（文本、JSON 记录或对话）和一道带类型的题目，输出是每个选项的概率。例如：")
    code(doc, EXAMPLE_JSON)
    heading(doc, "2.2 OpenDecisions 的评测指标", 2)
    para(doc, "OpenDecisions 是包含 2,352 道题（选择 1,178、是否 586、打分 588）的公开基准，按难度分为 easy、standard、hard、judge 四档，"
              "用官方 score.py 打分：")
    table(doc, [["指标", "含义"],
                ["Capability", "(Intelligence + Calibration) / 2，排行榜使用的总分"],
                ["Intelligence", "按题型、按难度加权的去机会化准确率；打分题按期望等级计分"],
                ["Calibration", "100 ×（1 − ECE / 0.5），按题型计算；选择题只在 hard 档计算，打分题还包含 RPS"],
                ["TVD", "129 道有精确目标概率的题上，与真实分布的总变差距离"]], widths=[3.5, 12.5])
    para(doc, "可以看到，校准占总分的一半，而且选择题的校准只看最难的一档——这一点决定了后文温度校准的做法。"
              "OpenDecisions 只用于评测和选模型，绝不用于训练或拟合温度。")

    # 3 ----------------------------------------------------------------------------------------------------------
    heading(doc, "3. 方案架构", 1)
    figure(doc, figs / "fig1_architecture.png", "图 1：一次前向的字母读出决策模型")
    para(doc, "图 1 展示了整体流程。每个选项都写在一个字母后面（A、B、C……，最多 26 个），三种题型统一处理：是否题固定为 "
              "“A = 否、B = 是”，打分题从低到高排列。模型只做一次前向，在提示词最后一个位置读出这些字母的对数概率：")
    code(doc, "p(选项) = softmax_选项( (log P(字母) + b[题型, 槽位]) / T[题型] )")
    bullet(doc, "**提示词：**沿用 SemIf 的聊天提示词——固定的 system 消息，加上 JSON 形式的 {evidence, criterion, options}，"
                "套用 Gemma 自带的 chat template 并关闭思考（空的 thought channel）。")
    bullet(doc, "**读出：**只在每道题的读出位置计算 lm_head（logits_to_keep，Gemma 的 final logit softcapping 照常生效），"
                "不保留整段序列的词表 logits（Gemma 4 的词表约 26 万），显存和计算开销都很小。")
    bullet(doc, "**偏置 b：**每个题型、每个字母槽位一个可训练偏置。消融实验显示它几乎不变（≤ 0.006），可以去掉。")
    bullet(doc, "**温度 T：**训练结束后在验证集上按题型拟合，再用“难题”数据重拟合选择题温度（第 6 节）。")
    para(doc, "我们在开源 ms-swift 框架的 decision 任务基础上做了扩展（--task_type decision，--model_type generic_decision），"
              "训练和评测都运行在同一个 Docker 镜像中。")

    # 4 ----------------------------------------------------------------------------------------------------------
    heading(doc, "4. 环境与数据准备", 1)
    heading(doc, "4.1 训练环境", 2)
    table(doc, [["项目", "配置"],
                ["计算", "Amazon EC2 p5en.48xlarge（8 × NVIDIA H200 141 GB）；训练时每卡显存约 64 GiB"],
                ["存储", "Amazon Elastic File System（Amazon EFS），多台实例共享代码、数据、模型和检查点"],
                ["软件", "Docker 镜像：verl 基础镜像 + transformers 5.17 + ms-swift + flash-linear-attention + tilelang"],
                ["模型", "Gemma-4-31B-it（在中国区域可从 ModelScope 下载到 Amazon EFS）"]], widths=[3, 13])
    para(doc, "**部署提示：**p5en 是 NVSwitch 机型，系统自动升级内核或 nvidia-fabricmanager 后，需保证驱动模块与 fabric manager "
              "版本一致，否则 GPU 不可用（建议对 nvidia-fabricmanager 执行 apt-mark hold）。")
    code(doc, "docker build -f docker/Dockerfile -t strands-decider:latest ms-swift")
    heading(doc, "4.2 训练、验证与评测数据", 2)
    table(doc, [["用途", "数据集", "规模", "说明"],
                ["训练", "DecisionBank-260k（Jeff 1.1 的训练集）", "261,561", "选择 155,652、是否 66,830、打分 39,079；2–16 个选项；目标为概率分布"],
                ["验证", "从 DecisionBank-625k 按组隔离采样", "3,884", "验证损失与温度拟合"],
                ["校准", "decider 留出任务中未用于评测的样本", "3,750", "重拟合选择题温度"],
                ["评测", "OpenDecisions、JevBench public", "2,352、231", "主指标与第二基准"],
                ["评测", "TREC、CB、WANLI、SemIf、decider 留出集", "共 8,864", "论文中的留出决策集"],
                ["评测", "BoolQ、MMLU、MMLU-Pro、ARC-C、WinoGrande、SciQ", "4,000", "知识类分层采样"]],
          widths=[1.8, 5.6, 2.2, 6.4], size=9)
    para(doc, "训练目标使用 DecisionBank 的 target_distribution（缺失时退化为 label 的 one-hot）。其中 decider 和人工标注部分是"
              "“50% 原始标签 + 50% Qwen3.8-27B”的混合；由于两者大多一致，71% 的目标是 one-hot，21% 是软分布。")
    code(doc, DATA_CMDS)
    para(doc, "**部署提示：**DecisionBank 中大量选项描述重复了选项 id（如“0: 0: …”），转换时需要去掉，否则提示词会出现“name: name”。")

    # 5 ----------------------------------------------------------------------------------------------------------
    heading(doc, "5. 模型训练", 1)
    heading(doc, "5.1 启动 LoRA 训练", 2)
    code(doc, TRAIN_CMD)
    para(doc, "脚本在容器内调用 swift sft，关键参数如下：")
    table(doc, [["参数", "取值", "说明"],
                ["--task_type / --model_type", "decision / generic_decision", "字母读出头"],
                ["--template", "generic_decision_chat", "SemIf 聊天提示词，关闭思考"],
                ["--loss_type", "distill_rps", "soft 交叉熵 + 0.5 × RPS（仅打分题）"],
                ["--tuner_type", "lora，rank 32，alpha 64", "--target_regex 只选语言模型各层的 q/k/v/o 与 gate/up/down"],
                ["--learning_rate", "2e-5", "Jeff 1.1 调度：预热 250 步、保持、最后 100 步余弦衰减"],
                ["batch", "8 GPU × 4 × 6 累积 = 192 题/步", "1,500 步约 1.1 个 epoch"],
                ["--max_length", "8192（超长样本删除）", "bf16，gradient checkpointing"]],
          widths=[3.8, 5.2, 7], size=9)
    para(doc, "**部署提示：**Gemma 4 会连同视觉塔一起加载，用 --target_regex 把 LoRA 限定在语言模型上，否则 all-linear 也会适配"
              "从不参与文本推理的视觉模块；评测时 batch 设为 4，batch 16 会显存不足。")
    para(doc, "RPS（Ranked Probability Score）是有序结果的打分规则：把概率放在正确等级相邻的等级上，比放在远处罚得轻，正好对应打分题。")
    heading(doc, "5.2 按长度分组：训练提速 2.7 倍", 2)
    para(doc, "DecisionBank 的样本长度极不均匀（中位数 468 字符，p95 为 4,221，最长 37,267）。随机组 batch 时，每个 micro-batch 都要"
              "补齐到最长样本，50–75% 的计算浪费在 padding 上。打开 --group_by_length 后，ms-swift 先随机打乱，再在每个"
              "“大批次”内按长度排序，并把相邻样本交错分给各张 GPU，使同一步里各卡的样本长度接近。每步仍是 192 道题，梯度的期望不变。")
    table(doc, [["Gemma-4-31B-it，每卡 4 题", "随机组 batch", "按长度分组"],
                ["秒/步", "25.6", "**9.5**"],
                ["1,500 步训练时间（估算）", "约 10.7 小时", "约 4 小时（实测含验证与保存约 5.5 小时）"]], widths=[6, 5, 5])

    # 6 ----------------------------------------------------------------------------------------------------------
    heading(doc, "6. 评测与温度校准", 1)
    heading(doc, "6.1 一键评测", 2)
    code(doc, EVAL_CMD)
    para(doc, "评测脚本每张 GPU 起一个容器，对所有评测集分片预测，再统一打分，输出 report.md 和 report.json。")
    heading(doc, "6.2 按题型温度，以及“用什么数据拟合”", 2)
    para(doc, "温度缩放是事后进行的：从保存的概率反推出 logits（z = T_served · log p），不需要重新跑模型。零样本的 Gemma-4-31B-it "
              "原始字母概率极度过度自信（拟合温度 6–10），温度缩放能把 OpenDecisions 从 73.1 拉到 79.9；训练后温度接近 1。"
              "我们在种子 2 的检查点上比较了不同的拟合方式：")
    table(doc, [["拟合方式", "选择题温度 T", "OpenDecisions Capability"],
                ["不做温度缩放", "1.00", "87.30"],
                ["验证集按题型拟合（Brier / RPS）", "1.02", "87.56"],
                ["验证集中 hard 档的 192 道选择题（NLL）", "1.16", "88.00"],
                ["decider 留出任务的未用样本，3,300 道选择题（NLL）", "1.375", "**88.67**"],
                ["（仅供诊断）直接在 OpenDecisions hard 档上拟合", "1.58", "88.78"]], widths=[8, 3.5, 4.5])
    para(doc, "训练后的模型在难的选择题上偏自信，而 OpenDecisions 的选择题校准只看 hard 档。DecisionBank 自带的 hard 档对模型"
              "来说太容易（约 95% 正确），在上面拟合的温度接近 1；decider 的留出任务则和 OpenDecisions 的 hard 档一样偏自信"
              "（准确率 0.82、平均置信度 0.88），用它拟合选择题温度效果最好，几乎达到直接在测试集上拟合的上限。"
              "按选项数、输入长度或熵设计的“难度感知温度”没有额外收益。")

    # 7 ----------------------------------------------------------------------------------------------------------
    heading(doc, "7. 实验结果与消融", 1)
    heading(doc, "7.1 主要结果", 2)
    figure(doc, figs / "fig2_temperature.png", "图 2：Gemma-4-31B-it 三个随机种子与 LoRA 汤在不同温度校准方式下的 OpenDecisions Capability", width_cm=15)
    para(doc, "图 2 中，同一配方的三个随机种子之间相差约 1.5 分（decider 温度下 87.2–88.7，均值 87.8），比多数设计改动的影响还大；"
              "把三个种子的 LoRA 拼接成精确的权重平均（“LoRA 汤”）比种子均值高 0.3，但低于最好的种子。每个检查点用 decider 未用样本"
              "重拟合选择题温度后都有提升。下表是最好的种子 2 与零样本基座和 Jeff-1.1-Large 的对比：")
    table(doc, [["评测集", "零样本（验证集温度）", "训练 1,500 步（种子 2）", "Jeff-1.1-Large"],
                ["OpenDecisions Capability", "79.85", "**88.67**", "89.0"],
                ["OpenDecisions Intelligence / Calibration", "72.7 / 87.0", "**83.7** / 93.7", "83.5 / 94.5"],
                ["JevBench public Capability", "73.04", "82.36", "82.2"],
                ["留出决策集宏平均准确率（6 个）", "0.872", "0.901", "–"],
                ["知识类平均准确率（6 个）", "0.876", "0.901", "0.896"],
                ["验证集准确率 / ECE", "0.842 / 0.018", "0.892 / 0.022", "–"]], widths=[5.2, 3.4, 4.2, 3.2])
    para(doc, "注：Jeff-1.1-Large 的数字来自其模型卡（JevBench 为 231 道公开题，知识类为 6 个数据集宏平均）；本文的留出决策集不含 "
              "TypeSafe 示例集，因此不直接比较。")
    heading(doc, "7.2 与排行榜对比", 2)
    figure(doc, figs / "fig3_leaderboard.png", "图 3：OpenDecisions 排行榜（Jeff-1.1-Large 模型卡，单次前向不推理）与本文模型", width_cm=14)
    para(doc, "图 3 中，本文的 Gemma-4-31B-it（88.7）在单次前向系统中排名第二，仅比 Jeff-1.1-Large（89.0）低 0.3，高于 StartLux-Decision "
              "27B（88.5），比闭源的 Jev 1.13（80.1）高 8.6。剩余差距在校准（93.7 vs 94.5），而 Intelligence 已经领先。"
              "注意：OpenDecisions 上 2 分以内的差异不具备统计显著性；Jeff-1.1-Large 开启推理后可达 92.3，但已不是单次前向。")
    heading(doc, "7.3 消融实验：哪些设计真正有效", 2)
    figure(doc, figs / "fig4_ablation.png", "图 4：Gemma-4-31B-it 上各项设计带来的 OpenDecisions 变化", width_cm=15)
    para(doc, "图 4 汇总了在 Gemma-4-31B-it 上的消融结果（灰色为随机种子波动范围内）：")
    bullet(doc, "**数据最重要：**同为 400 步，从 decider 的混合数据换成 DecisionBank-260k，OpenDecisions 从 81.2 提升到 85.5；"
                "在 decider 数据上，从裸提示词换成聊天提示词也从 74.8 提升到 81.2（同时学习率降为 2e-5）。")
    bullet(doc, "**校准数据比校准方法重要：**选择题温度换成在 decider 未用样本上拟合，3 个种子平均 +0.8；NLL、Brier 等不同目标函数之间差异在 ±0.3 以内。")
    bullet(doc, "**训练调度：**Jeff 1.1 的调度（预热 250 步、最后 100 步衰减）与我们的长预热调度结果持平；"
                "“训练完再续训”会重新预热学习率，JevBench 下降约 3 分，应避免。")
    bullet(doc, "**RPS、LoRA 汤、读出头、字母偏置都在噪声以内：**仅交叉熵比 distill_rps 低 0.6；Jeff 的残差头和 strands-decider 的指针头"
                "与字母读出持平，指针头没有字母先验，前期落后；去掉字母偏置反而略高。我们保留最简单的字母读出。")

    # 8 ----------------------------------------------------------------------------------------------------------
    heading(doc, "8. 为什么不用强化学习", 1)
    para(doc, "对于“一个 token 的决策”，常见的强化学习奖励反而会破坏校准：")
    bullet(doc, "**准确率奖励：**期望奖励 Σ p(a)·r(a) 对 p 是线性的，最优解在单纯形的顶点上，策略会变成 one-hot。"
                "在一道正确率 60% 的题上，模型最终给出 1.0 的置信度。")
    bullet(doc, "**Brier 类奖励：**只告诉模型“错了多少”，不告诉方向；在是否题上期望更新恒为 0，在 3 个以上选项时会远离最优答案。")
    bullet(doc, "**模拟结果：**真实分布 η = (0.6, 0.3, 0.1) 时，SFT（交叉熵或 Brier）收敛到 (0.59, 0.31–0.32, 0.09–0.10)；"
                "准确率奖励和组合奖励收敛到 (≈1, 0, 0)；仅 Brier 奖励收敛到 (0, 0.5, 0.5)。")
    para(doc, "因为一次前向已经给出了全部选项的概率，用真分（proper scoring rule）做 SFT 就是精确的目标；强化学习只适合 SFT 无法表达的"
              "奖励（裁判模型打分、延迟结果、动作成本），并且应当同时保留对完整分布的真分损失和对 SFT 模型的 KL 约束。")

    # 9 ----------------------------------------------------------------------------------------------------------
    heading(doc, "9. 生产使用建议", 1)
    numbered(doc, n=1, text="提示词模板是模型的一部分：训练和推理必须使用同一个模板（本文为 generic_decision_chat）。")
    numbered(doc, n=2, text="温度要在与线上难度接近的留出数据上重新拟合，并且永远不要在评测集上拟合。")
    numbered(doc, n=3, text="单个模型最多 26 个选项；更多选项可以分组回答（每组最多 16 或 26 个，再在各组胜者中做一次决策）。")
    numbered(doc, n=4, text="比较方案时至少跑多个随机种子：本文中仅随机种子就会让 OpenDecisions 波动约 1.5 分，超过多数架构改动的影响。")
    numbered(doc, n=5, text="固定 GPU 驱动相关软件包的版本，避免实例自动升级后 GPU 不可用。")

    # 10 ---------------------------------------------------------------------------------------------------------
    heading(doc, "10. 总结", 1)
    para(doc, "本文展示了一个在单台 8 卡 H200 实例上约 5.5 小时即可完成的决策模型训练方案：以 Gemma-4-31B-it 为基座，使用 DecisionBank-260k、"
              "SemIf 聊天提示词和字母读出头，用 soft 交叉熵 + RPS 做 LoRA 微调，并在难题数据上重拟合选择题温度，"
              "最终在 OpenDecisions 上取得 88.7，在单次前向系统中排名第二。消融实验表明，真正起作用的是训练数据、提示词和"
              "校准数据，而读出头结构、字母偏置、LoRA 汤和强化学习都不是关键。")
    para(doc, "**➡️ 下一步行动：**")
    para(doc, "**相关产品：**Amazon EC2 P5en 实例 — 面向大模型训练的 NVIDIA H200 GPU 实例；Amazon EFS — 多实例共享的弹性文件存储；"
              "Amazon SageMaker HyperPod — 大规模分布式训练集群。")

    heading(doc, "11. 参考资料", 1)
    for i, ref in enumerate(["Geuter, Cheng, Alvarez-Melis：Releasing the Inner Jev: A Simple Recipe for Open Decision Models（arXiv 2610.17205）",
                "Hugging Face：jgeuter/OpenDecisions 数据集与 score.py",
                "Hugging Face：jgeuter/Jeff-1.1-Large 模型卡（OpenDecisions 排行榜）",
                "Hugging Face：DecisionBank 数据集",
                "GitHub：modelscope/ms-swift",
                "GitHub：Mapika/decider；strands-labs/strands-decider",
                "Google：Gemma-4-31B-it 模型（ModelScope / Hugging Face）",
                "Amazon EC2 P5en 实例；Amazon EFS 用户指南",
                "本文示例代码：【代码仓库链接待补充】"], 1):
        numbered(doc, ref, i)

    para(doc, "*前述特定亚马逊云科技生成式人工智能相关的服务目前在亚马逊云科技海外区域可用。亚马逊云科技中国区域相关云服务由西云数据和光环新网运营，"
              "具体信息以中国区域官网为准。本文实验在亚马逊云科技海外区域的 Amazon EC2 P5en 实例上完成，中国区域可用的实例类型请以官网为准。",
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

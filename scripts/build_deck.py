"""Build the Strands-Decider summary deck from the AWS template (python-pptx).

    python3 scripts/build_deck.py --template /path/to/template.pptx --out outputs/ppt/strands_decider_summary.pptx
"""
import argparse
import copy
import re

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Pt, Inches

NAVY = RGBColor(0x23, 0x2F, 0x3E)
INK = RGBColor(0x00, 0x2D, 0x43)
ORANGE = RGBColor(0xFF, 0x99, 0x00)
TEAL = RGBColor(0x00, 0xA0, 0xC8)
BLUE = RGBColor(0x00, 0x7D, 0xBC)
GREEN = RGBColor(0x1D, 0x89, 0x00)
RED = RGBColor(0xD1, 0x3A, 0x2A)
GREY = RGBColor(0x5F, 0x6B, 0x7A)
LIGHT = RGBColor(0xF2, 0xF4, 0xF6)
HILITE = RGBColor(0xE6, 0xF4, 0xEA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

L = {"title": 0, "toc": 1, "divider": 2, "bullets": 6, "two": 7, "blank": 21}
X0, Y0, W = Emu(548640), Emu(1645920), Emu(13510260)


def runs(paragraph, text, size=None, color=None, bold=None):
    """Add text with **bold** and [[orange]] markup to a paragraph."""
    for part in re.split(r"(\*\*.+?\*\*|\[\[.+?\]\])", text):
        if not part:
            continue
        r = paragraph.add_run()
        if part.startswith("**"):
            r.text, r.font.bold = part[2:-2], True
        elif part.startswith("[["):
            r.text, r.font.bold, r.font.color.rgb = part[2:-2], True, ORANGE
        else:
            r.text = part
            if bold is not None:
                r.font.bold = bold
        if size:
            r.font.size = Pt(size)
        if color is not None and not part.startswith("[["):
            r.font.color.rgb = color


def fill_text(tf, items, size=18, gap=8):
    """items: str (level 0), (str, level), or ('#', heading)."""
    tf.clear()
    bp = tf._txBody.bodyPr                  # no shrink-on-overflow: keep the sizes we set
    for child in list(bp):
        if child.tag.endswith("Autofit") or child.tag.endswith("noAutofit"):
            bp.remove(child)
    bp.append(bp.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}noAutofit", {}))
    first = True
    for it in items:
        if isinstance(it, str):
            it = (it, 0)
        text, level = it
        if text == "#":
            text, level = level, "#"
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        if level == "#":
            runs(p, text, size=size, color=TEAL, bold=True)
            p.level = 0
            p.space_before = Pt(gap * 2)
            continue
        p.level = level
        runs(p, text, size=size - 2 * level)
        p.space_after = Pt(gap)


def textbox(slide, x, y, w, h, items, size=14, color=None, align=None, anchor=None):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    if anchor:
        tf.vertical_anchor = anchor
    first = True
    for it in ([items] if isinstance(items, str) else items):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        runs(p, it, size=size, color=color)
        if align:
            p.alignment = align
        p.space_after = Pt(4)
    return tb


class Deck:
    def __init__(self, template):
        self.prs = Presentation(template)
        ids = self.prs.slides._sldIdLst
        for sid in list(ids):            # drop the template's sample slides
            self.prs.part.drop_rel(sid.rId)
            ids.remove(sid)

    def add(self, layout, title=None):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[L[layout]])
        if title is not None and s.shapes.title is not None:
            s.shapes.title.text = title
            if layout not in ("divider", "title"):
                for r in s.shapes.title.text_frame.paragraphs[0].runs:
                    r.font.size = Pt(30)
        return s

    def title(self, title, subtitle, speaker):
        s = self.add("title")
        ph = {p.placeholder_format.idx: p for p in s.placeholders}
        for idx, text, size in ((12, title, 40), (13, subtitle, 22), (10, speaker, 18)):
            tf = ph[idx].text_frame
            tf.text = text
            for r in tf.paragraphs[0].runs:
                r.font.size = Pt(size)

    def toc(self, title, items):
        s = self.add("toc", title)
        ph = [p for p in s.placeholders if p.placeholder_format.idx == 10][0]
        fill_text(ph.text_frame, items, size=24, gap=10)

    def divider(self, title, subtitle):
        s = self.add("divider", title)
        [p for p in s.placeholders if p.placeholder_format.idx == 10][0].text_frame.text = subtitle

    def bullets(self, title, items, size=20, note=None):
        s = self.add("bullets", title)
        body = [p for p in s.placeholders if p.placeholder_format.idx == 1][0]
        fill_text(body.text_frame, items, size=size)
        if note:
            self.note(s, note)
        return s

    def two(self, title, left, right, size=18, note=None):
        s = self.add("two", title)
        ph = {p.placeholder_format.idx: p for p in s.placeholders}
        fill_text(ph[10].text_frame, left, size=size)
        fill_text(ph[11].text_frame, right, size=size)
        if note:
            self.note(s, note)
        return s

    def blank(self, title):
        return self.add("blank", title)

    def note(self, s, text):
        textbox(s, X0, Emu(7230000), W, Emu(500000), text, size=11, color=GREY)

    def table(self, s, rows, x=X0, y=Y0, w=W, h=None, col_w=None, size=12, header_size=None, hilite=(), bold_cells=(),
              first_col_bold=True, row_h=None):
        """rows[0] is the header. hilite: set of (r, c) to shade green; bold_cells: (r, c) to bold."""
        nr, nc = len(rows), len(rows[0])
        row_h = row_h or (Emu(int(h / nr)) if h else Emu(int(370000 * size / 12)))
        gt = s.shapes.add_table(nr, nc, x, y, w, h or row_h * nr)
        t = gt.table
        tbl = gt._element.graphic.graphicData.tbl
        style = tbl.tblPr                   # plain look: no banding from the default style
        style.set("bandRow", "0"); style.set("firstRow", "0")
        if col_w:
            tot = sum(col_w)
            for i, cw in enumerate(col_w):
                t.columns[i].width = Emu(int(w * cw / tot))
        for r in range(nr):
            t.rows[r].height = row_h
            for c in range(nc):
                cell = t.cell(r, c)
                cell.margin_left = cell.margin_right = Emu(70000)
                cell.margin_top = cell.margin_bottom = Emu(30000)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = cell.text_frame
                tf.word_wrap = True
                tf.paragraphs[0].text = ""
                text = str(rows[r][c])
                p = tf.paragraphs[0]
                if r == 0:
                    runs(p, text, size=header_size or size, color=WHITE, bold=True)
                    cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
                else:
                    bold = (c == 0 and first_col_bold) or (r, c) in bold_cells
                    runs(p, text, size=size, color=INK, bold=True if bold else None)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = HILITE if (r, c) in hilite else (LIGHT if r % 2 == 0 else WHITE)
                p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        return gt

    def box(self, s, x, y, w, h, text, fill=NAVY, color=WHITE, size=16, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        b = s.shapes.add_shape(shape, x, y, w, h)
        b.fill.solid(); b.fill.fore_color.rgb = fill
        b.line.fill.background()
        tf = b.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        lines = text.split("\n")
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            runs(p, line, size=size if i == 0 else size - 1, color=color, bold=(i == 0))
            p.alignment = PP_ALIGN.CENTER
        return b

    def arrow(self, s, x1, y1, x2, y2):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
        c.line.color.rgb = GREY
        c.line.width = Pt(2)
        ln = c.line._get_or_add_ln()
        from pptx.oxml.ns import qn
        tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
        ln.append(tail)

    def bar(self, s, cats, series, x=X0, y=Y0, w=W, h=Emu(5300000), horizontal=False, colors=None, vmin=None,
            vmax=None, fmt='0.0', legend=True, size=12, point_colors=None):
        cd = CategoryChartData()
        cd.categories = cats
        for name, vals in series:
            cd.add_series(name, vals)
        kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        ch = s.shapes.add_chart(kind, x, y, w, h, cd).chart
        self._style_chart(ch, colors, vmin, vmax, legend and len(series) > 1, size)
        plot = ch.plots[0]
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = fmt, False
        dl.font.size = Pt(size - 1)
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        plot.gap_width = 60
        if point_colors:
            for i, col in enumerate(point_colors):
                pt = plot.series[0].points[i]
                pt.format.fill.solid(); pt.format.fill.fore_color.rgb = col
        return ch

    def line(self, s, cats, series, x=X0, y=Y0, w=W, h=Emu(5300000), colors=None, vmin=None, vmax=None, size=12):
        cd = CategoryChartData()
        cd.categories = cats
        for name, vals in series:
            cd.add_series(name, vals)
        ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, x, y, w, h, cd).chart
        self._style_chart(ch, colors, vmin, vmax, True, size)
        for i, ser in enumerate(ch.plots[0].series):
            ser.smooth = False
            ser.format.line.width = Pt(2.5)
            if colors:
                ser.format.line.color.rgb = colors[i]
                ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = colors[i]
                ser.marker.format.line.color.rgb = colors[i]
        return ch

    @staticmethod
    def _style_chart(ch, colors, vmin, vmax, legend, size):
        ch.has_title = False
        ch.has_legend = legend
        if legend:
            ch.legend.position = XL_LEGEND_POSITION.BOTTOM
            ch.legend.include_in_layout = False
            ch.legend.font.size = Pt(size)
        ch.font.size = Pt(size)
        ch.font.color.rgb = INK
        va = ch.value_axis
        if vmin is not None:
            va.minimum_scale = vmin
        if vmax is not None:
            va.maximum_scale = vmax
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
        va.format.line.fill.background()
        ch.category_axis.format.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
        if colors:
            for i, ser in enumerate(ch.plots[0].series):
                ser.format.fill.solid(); ser.format.fill.fore_color.rgb = colors[i % len(colors)]

    def save(self, path):
        self.prs.save(path)


def build(template, out):
    d = Deck(template)

    # 1 ------------------------------------------------------------------ title
    d.title("Strands-Decider: calibrated one-pass decision models",
            "Jev-style decisions with Qwen3.5 and Gemma 4: designs, SFT vs RL, results and ablations",
            "Chuang Zhang · Applied Scientist, AI Field Lab · November 2026")

    # 2 ------------------------------------------------------------------ agenda
    # (no agenda slide: the section dividers carry the structure; the deck is capped at 30 slides)

    # ===================================================================== 1
    d.divider("1. Jev-style decisions", "A state, a typed question, a calibrated probability per option")

    s = d.blank("A Jev-style decision: one forward pass, one output token")
    textbox(s, X0, Y0, Emu(8000000), Emu(500000), "**Request:** a state and typed questions", size=18, color=INK)
    code = ('{"state": "Customer: I was charged twice for order #1234.",\n'
            ' "questions": {\n'
            '   "team": {"type": "choice",\n'
            '            "instructions": "Which team should handle this ticket?",\n'
            '            "criteria": {"billing": "payments and invoices",\n'
            '                         "shipping": "delivery and tracking",\n'
            '                         "technical": "app or login problems"}},\n'
            '   "refund": {"type": "noul", "instructions": "Does the customer want a refund?"},\n'
            '   "urgency": {"type": "score", "instructions": "How urgent is it?",\n'
            '               "criteria": ["low", "medium", "high"]}}}')
    b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, X0, Emu(2150000), Emu(8000000), Emu(2650000))
    b.fill.solid(); b.fill.fore_color.rgb = LIGHT; b.line.fill.background()
    tf = b.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT; r = p.add_run(); r.text = code; r.font.size = Pt(12); r.font.name = "Courier New"; r.font.color.rgb = INK
    textbox(s, X0, Emu(4950000), Emu(8000000), Emu(500000), "**Response:** a calibrated probability for every option", size=18, color=INK)
    code2 = ('team    {"billing": 0.95, "shipping": 0.02, "technical": 0.03}\n'
             'refund  P(yes) = 0.81\n'
             'urgency {"low": 0.10, "medium": 0.62, "high": 0.28}')
    b2 = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, X0, Emu(5500000), Emu(8000000), Emu(1150000))
    b2.fill.solid(); b2.fill.fore_color.rgb = HILITE; b2.line.fill.background()
    tf2 = b2.text_frame; tf2.word_wrap = True
    tf2.vertical_anchor = MSO_ANCHOR.MIDDLE
    p2 = tf2.paragraphs[0]; p2.alignment = PP_ALIGN.LEFT; r2 = p2.add_run(); r2.text = code2; r2.font.size = Pt(13); r2.font.name = "Courier New"; r2.font.color.rgb = INK
    d.box(s, Emu(9000000), Emu(2250000), Emu(5000000), Emu(1150000),
          "Why one pass\nlow latency, cacheable state prefix, deterministic", fill=BLUE, size=16)
    d.box(s, Emu(9000000), Emu(3550000), Emu(5000000), Emu(1150000),
          "Why calibration\np(option) is consumed by downstream policies and thresholds", fill=TEAL, size=16)
    d.box(s, Emu(9000000), Emu(4850000), Emu(5000000), Emu(1150000),
          "Typical uses\nrouting, policy checks, triage, rubric scoring, tool selection", fill=NAVY, size=16)
    d.note(s, "Three question types: choice (2–26 named options), yes/no (noul), score (ordered levels). Illustrative probabilities. Each question is one forward pass with one output token; no text is generated.")

    s = d.blank("How decisions are scored: OpenDecisions and JevBench")
    d.table(s, [["Metric", "Definition"],
                ["Capability", "(Intelligence + Calibration) / 2 — the leaderboard number"],
                ["Intelligence", "chance-corrected accuracy per question type, weighted by difficulty tier; score questions graded on the expected level"],
                ["Calibration", "100 · (1 − ECE / 0.5) per type; choice on the hard tier only; score also includes RPS"],
                ["TVD", "distance to exact target probabilities on 129 generated items"]],
            y=Y0, h=Emu(2400000), col_w=[2, 9], size=16)
    d.table(s, [["Benchmark", "Items", "Tiers", "Reference scores (Capability)"],
                ["OpenDecisions", "2,352 (choice 1,178 · yes/no 586 · score 588)", "easy · standard · hard · judge",
                 "Jeff-1.1-Large 89.0 · Jeff-1.0-Large 85.1 · Jev 1.13 (API) 80.1"],
                ["JevBench public", "231 (139 · 74 · 18)", "easy · standard · hard", "Jeff-1.0-Large 80.1 · Jev 1.13 73.6"]],
            y=Emu(4400000), h=Emu(1400000), col_w=[2, 3.2, 2.6, 4.6], size=15)
    textbox(s, X0, Emu(6150000), W, Emu(1000000), [
        "Our selection metric is OpenDecisions; it is never trained on and never used to fit temperatures.",
        "Differences under about 2 Capability points are not statistically significant (and seeds alone move it by 1–1.5)."],
        size=14, color=GREY)

    # ===================================================================== 2
    d.divider("2. Three ways to build a decision model", "Jeff · strands-decider · our design")

    s = d.blank("Three designs side by side")
    d.table(s, [
        ["", "Jeff (Geuter et al., 2026)", "strands-decider (strands-labs)", "Ours (Strands-Decider)"],
        ["Base model", "Gemma 4 31B / Qwen 27B / 4B", "Qwen3.5-2B-Base, Gemma 4 E2B–26B", "Qwen3.5-2B / 4B / 9B, Gemma-4-31B-it"],
        ["Prompt", "SemIf chat prompt: JSON {evidence, criterion, options} with letters", "own plain-text layout, numbered option lines", "SemIf chat prompt (same as Jeff), thinking off"],
        ["Readout", "letter logits W₀h + learned residual A·std(h) + b", "pointer: q(last token) · k(option's last token)", "log P(letter) + bias per (type, slot)"],
        ["Head init / size", "starts exactly at the letter readout; 16 slots", "random init, 1–3M params; any option count", "letter prior from lm_head; 26 slots, 54 biases"],
        ["Loss", "soft-target CE (+ abstain unit in training)", "CE + KL to frozen model + teacher KL", "soft CE + 0.5 · RPS on score questions"],
        ["Data", "DecisionBank-260k (Jeff 1.1): targets partly mixed with Qwen3.8-27B", "decider v5 corpus + generated + adequacy rows", "DecisionBank-260k"],
        ["Calibration", "per-type T by NLL, T ≥ 1", "one fitted temperature", "per-type T on val + choice T on hard-like data"],
        ["Extras", "3-seed LoRA soup, Jeff 1.1 schedule, optional reasoning", "LoRA soups, ordinal smoothing", "length-grouped batches, exact LoRA soup"]],
        y=Y0, h=Emu(5400000), col_w=[1.6, 4, 4, 4], size=14)

    s = d.blank("Jeff: letter readout plus a residual correction")
    d.box(s, X0, Emu(1900000), Emu(3000000), Emu(1100000), "Chat prompt\nJSON, options A–P", fill=BLUE)
    d.box(s, Emu(4000000), Emu(1900000), Emu(3000000), Emu(1100000), "LLM (LoRA)\nlast prompt token → h", fill=NAVY)
    d.box(s, Emu(7450000), Emu(1350000), Emu(3100000), Emu(950000), "Letter logits\nz₀ = cap(W₀ h)", fill=TEAL, size=15)
    d.box(s, Emu(7450000), Emu(2600000), Emu(3100000), Emu(950000), "Residual\nA·(h − μ)/σ + b,  A, b ← 0", fill=ORANGE, size=15)
    d.box(s, Emu(11000000), Emu(1900000), Emu(3050000), Emu(1100000), "softmax over k slots\n÷ T_type (NLL, T ≥ 1)", fill=GREEN)
    d.arrow(s, Emu(3548640), Emu(2450000), Emu(4000000), Emu(2450000))
    d.arrow(s, Emu(7000000), Emu(2450000), Emu(7450000), Emu(1825000))
    d.arrow(s, Emu(7000000), Emu(2450000), Emu(7450000), Emu(3075000))
    d.arrow(s, Emu(10550000), Emu(2450000), Emu(11000000), Emu(2450000))
    textbox(s, X0, Emu(3900000), W, Emu(3200000), [
        "**Head:** z = c·tanh(W₀h / c) + A·std(h) + b. W₀ are lm_head's rows for the letters, so training starts exactly at the model's own letter readout; the residual adds 16 × (d + 1) parameters.",
        "**Slots are shared** by all question types; a question with k options reads the first k slots (16 max; wider questions answered in groups of 16).",
        "**Recipe (Jeff 1.1):** DecisionBank-260k (decider and human-label rows: 50% original + 50% Qwen3.8-27B; written rows: Qwen3.8-27B; generated rows: computed); 1,500 steps, warm-up 250, decay over the last 100; token-budget batches; soup of 3 seeds.",
        "**Reported:** Jeff-1.0-Large 85.1, Jeff-1.1-Large 89.0 OpenDecisions Capability (Intelligence 83.5 / Calibration 94.5)."], size=18, color=INK)

    s = d.blank("strands-decider: a pointer head over option positions")
    d.box(s, X0, Emu(1900000), Emu(3000000), Emu(1100000), "Plain-text prompt\n1. name — description", fill=BLUE)
    d.box(s, Emu(4000000), Emu(1900000), Emu(3000000), Emu(1100000), "LLM (LoRA)\nall hidden states", fill=NAVY)
    d.box(s, Emu(7450000), Emu(1350000), Emu(3100000), Emu(950000), "Query\nq = W_q LN(h_answer)", fill=TEAL, size=15)
    d.box(s, Emu(7450000), Emu(2600000), Emu(3100000), Emu(950000), "Keys\nk_i = W_k LN(h_end of option i)", fill=ORANGE, size=15)
    d.box(s, Emu(11000000), Emu(1900000), Emu(3050000), Emu(1100000), "logit_i = q·k_i / √256\nsoftmax, ÷ T", fill=GREEN)
    d.arrow(s, Emu(3548640), Emu(2450000), Emu(4000000), Emu(2450000))
    d.arrow(s, Emu(7000000), Emu(2450000), Emu(7450000), Emu(1825000))
    d.arrow(s, Emu(7000000), Emu(2450000), Emu(7450000), Emu(3075000))
    d.arrow(s, Emu(10550000), Emu(2450000), Emu(11000000), Emu(2450000))
    textbox(s, X0, Emu(3900000), W, Emu(3200000), [
        "**Scores each option by its own content**, not a letter slot: no per-slot parameters, no positional bias by construction, no cap on the number of options (context length only).",
        "**Cost:** no zero-shot prior — the head (LayerNorm + two 256-d projections, fp32) starts random and is trained with its own learning rate (1e-3).",
        "**Recipe (v19):** Qwen3.5-2B-Base, LoRA r16, 1 epoch of the decider v5 corpus + generated rows, CE + 0.3 · KL to the frozen model + teacher KL, ordinal smoothing 0.1, LoRA soups.",
        "**Released models we measured:** OpenDecisions 56–75 (2B 60.9, 26B-A4B 75.1)."], size=18, color=INK)

    s = d.blank("Our design: letter readout in a vendored ms-swift")
    d.box(s, X0, Emu(1900000), Emu(3000000), Emu(1100000), "SemIf chat prompt\nJSON, options A–Z", fill=BLUE)
    d.box(s, Emu(4000000), Emu(1900000), Emu(3000000), Emu(1100000), "LLM + LoRA r32\nlogits at last token only", fill=NAVY)
    d.box(s, Emu(7450000), Emu(1900000), Emu(3100000), Emu(1100000), "log P(letter)\n+ b[type, slot]", fill=TEAL)
    d.box(s, Emu(11000000), Emu(1900000), Emu(3050000), Emu(1100000), "÷ T_type, softmax\nover the k options", fill=GREEN)
    d.arrow(s, Emu(3548640), Emu(2450000), Emu(4000000), Emu(2450000))
    d.arrow(s, Emu(7000000), Emu(2450000), Emu(7450000), Emu(2450000))
    d.arrow(s, Emu(10550000), Emu(2450000), Emu(11000000), Emu(2450000))
    textbox(s, X0, Emu(3400000), W, Emu(3700000), [
        "**p(option) = softmax over the question's options of (log P(letter) + b_type,slot) / T_type**; every type is lettered (yes/no: A = no, B = yes; score: lowest level first).",
        "**Efficient readout:** lm_head runs only at each question's last prompt token (logits_to_keep) — no full-sequence logits or hidden states kept.",
        "**Loss distill_rps:** soft-target cross-entropy over the options + 0.5 × ranked probability score on score questions (respects level order).",
        "**Calibration after training:** a global and a per-type temperature on val (Brier for choice / yes/no, RPS for score), then the choice T refitted by NLL on hard-like held-out data.",
        "**Alternatives implemented for ablation** (SWIFT_DECISION_HEAD): Jeff's residual head, strands-decider's pointer head, the letter head without biases."], size=18, color=INK)

    # ===================================================================== 3
    d.divider("3. SFT vs RL for decision models", "Why reinforcement learning with common rewards does not fit a one-token decision")

    s = d.blank("SFT vs RL on a one-token decision")
    d.table(s, [
        ["", "SFT with a proper scoring rule (ours)", "RL (policy gradient, e.g. GRPO / PPO)"],
        ["What the model outputs", "the full distribution over the k options, in one pass", "a sampled option (or text) per rollout"],
        ["Training signal per question", "exact gradient of CE / RPS against the target distribution", "a scalar reward for G sampled answers"],
        ["Soft / ambiguous targets", "used directly (DecisionBank: 21% of targets are soft)", "only through the sampled reward; usually lost"],
        ["Optimum of the objective", "p = target distribution (proper scoring rule)", "accuracy reward: p → one-hot on the best answer"],
        ["Calibration (half of Capability)", "preserved, then fixed with a temperature", "pushed toward overconfidence"],
        ["Compute per step", "one forward + backward", "G rollouts + reward + update; high variance"],
        ["When it helps", "single-token decisions (this task)", "multi-token reasoning before the decision"]],
        y=Y0, h=Emu(5300000), col_w=[2.6, 4.6, 4.6], size=16)
    d.note(s, "From the Analysis page \"Comparison of SFT and RL on probability calibration\": derivations plus a numerical simulation. No RL runs on the full models.")

    s = d.blank("One lemma: every update is J · s, and stops where s is flat")
    textbox(s, X0, Y0, W, Emu(1300000), [
        "Logits z of the K letters, p = softmax(z), true label distribution η, softmax Jacobian J = diag(p) − p pᵀ (J·1 = 0).",
        "**SFT and RL both move z along J · s** for some per-option signal s. Training stops where sₖ is the same for every option still in use. "
        "For RL, s is the expected reward r̄ₖ of answering k (sampled answer, detached reward, group baseline adds a multiple of 1 and changes nothing)."],
        size=17, color=INK)
    d.table(s, [
        ["Objective", "Signal sₖ", "Where training stops", "Result"],
        ["SFT, cross-entropy", "ηₖ / pₖ", "p = η", "calibrated"],
        ["SFT, MSE on probabilities (Brier)", "2(ηₖ − pₖ)", "p = η", "calibrated"],
        ["RL, correctness reward c", "ηₖ", "one-hot on argmax η", "overconfident"],
        ["RL, Brier only −(pₐ − c)²", "−(pₖ − ηₖ)² − ηₖ(1 − ηₖ)", "yes/no: no signal at all; 3+ options: away from the best answer", "useless or wrong"],
        ["RL, composite c − (pₐ − c)²", "pₖ(2ηₖ − pₖ) = p⊙2(η − p) + p⊙p", "overshoots η (sharpening term p⊙p)", "overconfident"],
        ["Reward not depending on the sampled answer", "same for every k", "no RL signal; differentiated through p it is SFT", "—"]],
        y=Emu(3150000), h=Emu(3700000), col_w=[3.4, 3.4, 4.2, 1.8], size=15,
        hilite={(1, 3), (2, 3)})

    s = d.blank("Simulation: SFT vs RL on one decision")
    d.bar(s, ["option 1 (η = 0.6)", "option 2 (η = 0.3)", "option 3 (η = 0.1)"], [
        ("target η", [0.6, 0.3, 0.1]), ("SFT, CE", [0.591, 0.316, 0.093]), ("SFT, Brier", [0.590, 0.310, 0.100]),
        ("RL, correctness", [0.998, 0.001, 0.001]), ("RL, Brier only", [0.002, 0.499, 0.499]), ("RL, composite", [0.996, 0.002, 0.002])],
        colors=[GREY, GREEN, RGBColor(0x69, 0xAE, 0x35), RED, ORANGE, BLUE], vmin=0, vmax=1.1, fmt='0.00', size=12,
        x=X0, y=Y0, w=Emu(8000000), h=Emu(4600000))
    d.table(s, [
        ["Method", "Yes/no, η = 0.7: final P(majority)"],
        ["SFT, CE / Brier", "not simulated; optimum is p = η = 0.70"],
        ["RL, correctness", "0.999"],
        ["RL, Brier only", "no drift: from 0.60 → 0.54–0.71; from 0.50 stays 0.50"],
        ["RL, composite", "0.999"]],
        x=Emu(8800000), y=Y0, w=Emu(5250000), h=Emu(2600000), col_w=[2, 3.2], size=14, hilite={(1, 1)})
    textbox(s, Emu(8800000), Emu(4400000), Emu(5250000), Emu(1900000), [
        "**SFT recovers η;** correctness and composite rewards collapse to one-hot (confidence 1.0 for an answer right 60% of the time).",
        "**Brier only** abandons the best answer (accuracy 20%) and gives no signal on yes/no."], size=15, color=INK)
    d.note(s, "One item, logits start at 0, lr 0.05, 20,000 steps. RL: G = 8 sampled answers, group-mean baseline (GRPO-style), detached reward; SFT: one label y ~ η per step. Mean of 5 seeds (3 for yes/no).")

    s = d.bullets("Why RL fails here, and when it would help", [
        ("#", "Why common rewards fail on a one-token readout"),
        ("Correctness: expected accuracy Σ pₖηₖ is linear in p, so it is maximised at a vertex — one-hot, overconfident; soft targets are lost.", 1),
        ("The confidence is the sampled answer's own probability: one distribution cannot be both the exploration policy and the reported belief under a score-function gradient.", 1),
        ("Brier-style rewards report how wrong, not in which direction: they disagree in sign with SFT on 2 of 4 cases (unconfident right answers are punished, unconfident wrong ones rewarded).", 1),
        ("#", "When RL does give calibration or adds value"),
        ("Confidence as a separate sampled output (RLCR: −(c − correct)² scores the value c, maximised at the true accuracy).", 1),
        ("Rewards SFT cannot express: judge scores on unlabelled traffic, delayed outcomes, action costs, multi-step decisions.", 1),
        ("Then keep a proper-score term on the full distribution (exact over K options) and a KL to the SFT model in the loss.", 1)], size=19)

    # ===================================================================== 4
    d.divider("4. Results and ablations", "Best recipe, comparisons, and what each design choice is worth")

    s = d.blank("Data: train, validation, calibration and evaluation")
    d.table(s, [
        ["Role", "Set", "Questions", "Notes"],
        ["Train", "DecisionBank-260k (Jeff 1.1)", "261,561", "choice 155,652 · yes/no 66,830 · score 39,079; 2–16 options; target_distribution (71% one-hot, 21% soft, 7% label only)"],
        ["Validation", "stand-in for Jeff's val", "3,884", "group-disjoint sample of DecisionBank-625k; temperature fit"],
        ["Calibration", "decider held-out, unused rows", "3,750", "outside the 7,800 eval sample; choice-T fit (overconfidence like OD's hard tier)"],
        ["Eval: decision", "OpenDecisions · JevBench public", "2,352 · 231", "selection metric · second benchmark"],
        ["Eval: held-out", "TREC · CB · WANLI · SemIf · decider held-out", "500 · 56 · 256 · 252 · 7,800", "the paper's held-out decision sets (TypeSafe not public)"],
        ["Eval: knowledge", "BoolQ · MMLU · MMLU-Pro · ARC-C · WinoGrande · SciQ", "4,000", "stratified samples at the paper's sizes"]],
        y=Y0, h=Emu(4800000), col_w=[1.8, 4.2, 2.4, 6], size=15)
    d.note(s, "Switching from decider's mixture to DecisionBank-260k raised Qwen3.5-9B from 67.0 to 79.6 OpenDecisions Capability with the same chat prompt — the largest single gain of the project.")

    s = d.two("Our best recipe", [
        ("#", "Model and training"),
        "**Gemma-4-31B-it**, LoRA r32 / α64 on attention + MLP of the language layers",
        "lr 2e-5, Jeff 1.1 schedule: 1,500 steps, warm-up 250, cosine over the last 100",
        "192 questions / step (8 GPUs × 4 × 6), length-grouped batches, bf16, max length 8,192",
        "5.5 h on 8× H200",
        ("#", "Prompt and readout"),
        "SemIf chat prompt in Gemma's chat template, thinking off",
        "letter readout at the last prompt token (biases optional)"], [
        ("#", "Loss"),
        "soft-target cross-entropy + 0.5 × RPS on score questions",
        ("#", "Calibration (post-hoc, no OpenDecisions data)"),
        "per-type temperatures on val (Brier / RPS)",
        "choice temperature refitted by NLL on 3,300 unused decider held-out questions: **T = 1.375**",
        ("#", "Result"),
        "[[OpenDecisions 88.67]] (Intelligence 83.67 / Calibration 93.67)",
        "JevBench public 82.36 · held-out decision 0.901 · knowledge 0.901",
        "Jeff-1.1-Large: 89.0 (83.5 / 94.5)"], size=20)

    s = d.blank("OpenDecisions leaderboard with our models")
    board = [   # (system, size, Capability, Intelligence, Calibration); Jeff-1.1-Large model card, single pass
        ("Jeff-1.1-Large + reasoning", "31B", 92.3, 89.1, 95.4),
        ("Jeff-1.1-Large", "31B", 89.0, 83.5, 94.5),
        ("Ours: Gemma-4-31B-it", "31B", 88.7, 83.7, 93.7),
        ("StartLux-Decision v1.1 27B Instant", "27B", 88.5, 85.2, 91.7),
        ("Jeff-1.1-Qwen-27B", "27B", 86.8, 81.2, 92.5),
        ("Jeff-1.1-Medium", "12B", 85.0, 77.2, 92.8),
        ("vLLM-SR d3", "27B", 84.5, 77.9, 91.1),
        ("Amos-1-Large", "27B", 84.1, 78.5, 89.6),
        ("StartLux-Decision v1.1 4B Instant", "4B", 82.2, 72.8, 91.6),
        ("pplx-decider v1.1 27B", "27B", 81.3, 77.3, 85.3),
        ("Ours: Qwen3.5-9B", "9B", 80.9, 71.3, 90.6),
        ("Jev 1.13.0 (TypeSafe API)", "closed", 80.1, 71.9, 88.3),
        ("Jeff-1.1-Qwen-4B", "4B", 79.3, 68.4, 90.2),
        ("Ours: Qwen3.5-4B", "4B", 78.4, 67.3, 89.4),
        ("Wald-4B v2.0", "4B", 77.1, 67.0, 87.3),
        ("strands-decider-26B-A4B", "26B", 75.1, 63.2, 87.0),
        ("Ours: Qwen3.5-2B", "2B", 68.8, 55.2, 82.3)]
    rows = list(reversed(board))     # a horizontal bar chart lists its first category at the bottom
    cats = [f"{n} ({sz})" for n, sz, *_ in rows]
    colors = [ORANGE if n.startswith("Ours") else GREY if "reasoning" in n else BLUE for n, *_ in rows]
    d.bar(s, cats, [("Capability", [c for _, _, c, _, _ in rows])], horizontal=True, vmin=60, vmax=95, legend=False,
          size=12, point_colors=colors, x=X0, y=Y0, w=Emu(8600000), h=Emu(5450000))
    textbox(s, Emu(9450000), Y0, Emu(4600000), Emu(5450000), [
        "**Our Gemma-4-31B-it is 2nd among single-pass systems:** 88.7, 0.3 behind Jeff-1.1-Large (89.0) and just ahead of StartLux 27B (88.5).",
        "Its **Intelligence (83.7) is above Jeff-1.1-Large (83.5)**; the gap is Calibration (93.7 vs 94.5).",
        "**Our 9B (80.9)** is above Jev 1.13 and Jeff-1.1-Qwen-4B, but below StartLux 4B (82.2) and the 12B–27B systems.",
        "**Our 4B (78.4)** is 0.9 behind Jeff-1.1-Qwen-4B (79.3): Intelligence 67.3 vs 68.4, Calibration 89.4 vs 90.2.",
        "**Reasoning** lifts Jeff-1.1-Large to 92.3 (15% of questions reason, 35 tokens on average) — outside the one-pass setting.",
        "Differences under ~2 points are within noise."], size=15, color=INK)
    d.note(s, "Others: Jeff-1.1-Large model card (huggingface.co/jgeuter/Jeff-1.1-Large), scored with OpenDecisions' score.py, single pass. Ours: Gemma seed 2, 9B and 4B (1500 steps) with the decider-fitted choice T, 2B step 1500 with the hard T; strands-decider measured by us.")

    s = d.blank("Against Jeff-1.0-Large on every dataset (Gemma, step 800)")
    d.table(s, [
        ["Set", "n", "Jev 1.13", "Gemma 4 31B zero-shot", "Jeff-1.0-Large", "Ours"],
        ["OpenDecisions Capability", "2,352", "80.1", "79.6", "84.4", "87.4"],
        ["OpenDecisions Intelligence / Calibration", "", "71.9 / 88.3", "71.9 / 87.4", "76.4 / 92.3", "83.3 / 91.5"],
        ["JevBench-Open Capability", "231", "73.6", "73.4", "80.1", "83.4"],
        ["Held-out decision macro (6 sets)", "8,864", "88.2", "88.6", "89.6", "87.7"],
        ["Held-out mean ECE", "", ".066", ".077", ".047", ".050"],
        ["Knowledge macro (6 sets)", "4,000", "92.9", "88.2", "88.8", "89.8"],
        ["MMLU-Pro", "800", "84.0", "70.3", "71.5", "75.0"]],
        y=Y0, h=Emu(4000000), col_w=[4, 1.2, 2, 2.6, 2.2, 2], size=16,
        hilite={(1, 5), (2, 5), (3, 5), (6, 5), (4, 4), (5, 4), (7, 2)})
    textbox(s, X0, Emu(5850000), W, Emu(1300000), [
        "**Ours leads on the decision benchmarks** (+3.0 OpenDecisions, +6.9 Intelligence, +3.3 JevBench) and on knowledge (+1.0).",
        "**Jeff is slightly better calibrated** and ahead on the held-out decision sets (mostly CB: 6 of 56 items, TREC −3).",
        "Jeff's numbers from the paper (mean of 3 seeds); ours single runs, val-fitted temperatures."], size=16, color=INK)

    s = d.blank("Model size and the released strands-decider models")
    cats = ["2B", "E2B", "4B / E4B", "9B", "12B", "26B-A4B", "31B"]
    d.bar(s, cats, [("strands-decider (released)", [60.9, 57.2, 69.8, None, 74.6, 75.1, None]),
                    ("Ours (DecisionBank, SFT)", [68.8, None, 78.4, 80.9, None, None, 88.7])],
          colors=[BLUE, ORANGE], vmin=40, vmax=95, size=13, w=Emu(8200000), h=Emu(5300000))
    textbox(s, Emu(9000000), Y0, Emu(5050000), Emu(5300000), [
        "**OpenDecisions Capability by base-model size.**",
        "Same size (Qwen3.5-2B): ours **68.8 vs 60.9**, all from Intelligence (55.2 vs 41.7); Calibration is equal (80.5 vs 80.1).",
        "Our 9B (80.9) beats their largest, 26B-A4B (75.1), by 5.8.",
        "Their pointer models trail mostly on Intelligence, and their TVD on exact-probability items is 3× ours (0.22 vs 0.07).",
        "Scaling the base model is the largest lever after data: 2B 68.8 → 4B 78.4 → 9B 80.9 → 31B 88.7 (most of the small-model gain is 2B → 4B)."], size=17, color=INK)

    s = d.blank("strands-decider-2B vs our Qwen3.5-2B on every set")
    d.table(s, [
        ["Set", "strands-decider-2B (served)", "strands-decider-2B (val T)", "Ours 2B · 1500 (val T)"],
        ["OpenDecisions Capability (I / C)", "60.9 (41.7 / 80.1)", "63.5 (45.3 / 81.6)", "67.8 (55.2 / 80.5)"],
        ["JevBench public Capability", "59.8", "64.9", "62.4"],
        ["JevBench public accuracy", "180 / 231", "180 / 231", "180 / 231"],
        ["Held-out decision macro / ECE", "82.9 / 0.110", "82.9 / 0.107", "83.4 / 0.065"],
        ["TREC · CB · WANLI", "81.4 · 85.7 · 68.8", "same", "78.2 · 91.1 · 71.1"],
        ["Knowledge macro / ECE", "71.7 / 0.063", "71.7 / 0.062", "72.5 / 0.068"],
        ["MMLU · MMLU-Pro · WinoGrande", "59.3 · 39.4 · 63.8", "same", "60.8 · 38.9 · 67.4"]],
        y=Y0, h=Emu(4500000), col_w=[3.6, 3, 3, 3], size=16, hilite={(1, 3), (2, 2), (4, 3), (6, 3)})
    textbox(s, X0, Emu(6350000), W, Emu(800000), [
        "strands-decider served by its own engine, prompt, pointer head and temperature, scored by our scorer; no question refused. "
        "Our lead is OpenDecisions accuracy; elsewhere the two are within about a point."], size=14, color=GREY)

    s = d.blank("Calibration: the data the choice temperature is fitted on")
    d.table(s, [
        ["Choice questions (Gemma seed 2, T = 1)", "accuracy", "confidence", "best T"],
        ["Val, all", "0.890", "0.898", "1.05"],
        ["DecisionBank hard tier (val_hard)", "0.953", "0.901", "1.00"],
        ["decider held-out", "0.817", "0.880", "1.40"],
        ["JevBench public, hard tier", "0.791", "0.843", "1.40"],
        ["OpenDecisions, hard tier (diagnostic)", "0.816", "0.877", "1.55"]],
        x=X0, y=Y0, w=Emu(6500000), h=Emu(2900000), col_w=[4, 1.4, 1.6, 1.2], size=14, hilite={(3, 3), (5, 3)})
    d.table(s, [
        ["OpenDecisions Capability", "Gemma seed 2", "Gemma soup", "Qwen3.5-9B"],
        ["val T", "87.56", "87.30", "79.84"],
        ["hard T (val hard tier, 192)", "88.00", "87.79", "80.58"],
        ["decider T (unused rows)", "88.67", "88.06", "80.94"],
        ["oracle (fitted on OD, diagnostic)", "88.78", "88.53", "81.53"]],
        x=Emu(7400000), y=Y0, w=Emu(6650000), h=Emu(2600000), col_w=[3.4, 1.6, 1.6, 1.6], size=14,
        hilite={(3, 1), (3, 2), (3, 3)})
    textbox(s, X0, Emu(4800000), W, Emu(2300000), [
        "**Trained models are overconfident on hard choice questions,** and OpenDecisions scores choice calibration on its hard tier only.",
        "**DecisionBank's own hard tier is too easy** for them (95% correct), so a temperature fitted there stays near 1.",
        "**decider's held-out tasks show the same overconfidence as OpenDecisions' hard tier.** Fitting the choice T on its unused rows gains +0.3 to +1.1 for every model and nearly reaches the oracle.",
        "**Difficulty-aware temperatures** (by option count, input length, entropy or confidence) add nothing beyond ±0.25."], size=16, color=INK)

    s = d.blank("Ablation: training length, schedule, seeds and soup")
    d.table(s, [
        ["Run", "OpenDecisions (val T)", "JevBench (val T)"],
        ["Qwen3.5-2B · 400 → 1500 steps", "61.1 → 67.8", "61.7 → 62.4"],
        ["Qwen3.5-4B · 400 → 1500 steps", "70.9 → 77.3", "68.2 → 77.1"],
        ["Qwen3.5-9B · 800 steps", "79.55", "74.57"],
        ["Qwen3.5-9B · 1500 from scratch", "79.84", "75.16"],
        ["Qwen3.5-9B · 800 resumed to 1500 (re-warm)", "79.73", "70.69"],
        ["Gemma-4-31B-it · 800 steps", "87.41", "83.40"],
        ["Gemma-4-31B-it · resumed to 1500", "87.33", "80.00"],
        ["Gemma · Jeff 1.1 schedule, seeds 0 / 1 / 2", "86.50 / 87.03 / 87.56", "80.38 / 81.81 / 81.56"],
        ["Gemma · soup of the 3 seeds (exact LoRA concat)", "87.30", "81.00"]],
        x=X0, y=Y0, w=Emu(8600000), h=Emu(5000000), col_w=[5, 2.4, 2.4], size=15, hilite={(1, 1), (2, 1), (4, 1), (4, 2), (6, 2)})
    textbox(s, Emu(9450000), Y0, Emu(4600000), Emu(5300000), [
        "**Small models need the long schedule** (2B +6.7, 4B +6.4 from 400 to 1500 steps); 9B and 31B are converged by 800.",
        "**Never resume a finished run with a re-warm:** same OpenDecisions, −4.5 JevBench.",
        "**Jeff 1.1's schedule ties ours.**",
        "**Seeds alone move OpenDecisions by ~1–1.5.**",
        "**The soup** is +0.3 over the mean seed but below the best seed (decider T: 88.06 vs 88.67)."], size=17, color=INK)

    s = d.blank("Ablation: the RPS term in the loss")
    d.table(s, [
        ["Run (step 1500)", "OpenDecisions val T / hard T / decider T", "Score competence / calibration", "JevBench (no T)"],
        ["Qwen3.5-9B · distill_rps", "79.84 / 80.58 / 80.94", "58.6 / 92.4", "77.35"],
        ["Qwen3.5-9B · CE only", "78.82 / 79.48 / –", "59.6 / 90.0", "71.20"],
        ["Gemma · distill_rps (3 seeds)", "86.50–87.56 / 86.69–88.00 / 87.18–88.67", "74.5–75.4 / 91.2–93.7", "81.6–82.2"],
        ["Gemma · CE only", "86.44 / 86.92 / 87.21", "76.2 / 91.5", "80.11"]],
        y=Y0, h=Emu(2600000), col_w=[3.2, 4.6, 3.2, 2], size=14)
    d.line(s, ["400", "800", "1200", "1500"], [
        ("9B distill_rps (val T)", [76.06, 76.29, 79.59, 79.84]), ("9B CE only (val T)", [None, 74.71, 78.76, 78.82])],
        x=X0, y=Emu(4450000), w=Emu(6500000), h=Emu(2700000), colors=[ORANGE, BLUE], vmin=72, vmax=82, size=12)
    textbox(s, Emu(7400000), Emu(4450000), Emu(6650000), Emu(2700000), [
        "**RPS helps a little, through calibration:** +0.4 to +1.6 OpenDecisions at every 9B step; Gemma +0.6 vs the seed mean.",
        "Without RPS, score-question competence is slightly higher but calibration lower (mostly choice).",
        "Keep it: it never hurts; it is a small lever, within seed noise on Gemma."], size=17, color=INK)

    s = d.blank("Ablation: training labels (Qwen3.8-27B labels, soft targets)")
    textbox(s, X0, Y0, Emu(6600000), Emu(500000), "**1. Original labels only (no Qwen3.8-27B labels), each vs its own baseline**", size=15, color=INK)
    d.table(s, [
        ["Model", "Capability", "Intelligence", "Calibration"],
        ["Qwen3.5-2B", "68.59 → 68.23 (−0.36)", "52.27 → 52.20 (−0.08)", "84.90 → 84.26 (−0.64)"],
        ["Qwen3.5-9B", "80.23 → 79.45 (−0.79)", "67.67 → 67.12 (−0.55)", "92.80 → 91.78 (−1.02)"],
        ["Gemma-4-31B-it", "88.09 → 87.86 (−0.23)", "82.99 → 81.80 (−1.19)", "93.19 → 93.91 (+0.72)"]],
        x=X0, y=Emu(2200000), w=Emu(6600000), h=Emu(1900000), col_w=[2.2, 3, 3, 3], size=13)
    textbox(s, Emu(7450000), Y0, Emu(6600000), Emu(500000), "**2. Hard labels vs soft labels (Qwen3.5-9B, 1500 steps)**", size=15, color=INK)
    d.table(s, [
        ["OpenDecisions", "Zero-shot", "DFL γ=2, soft labels", "One-hot + CE"],
        ["Capability", "60.6", "78.7", "79.1"],
        ["Intelligence", "38.0", "69.4", "70.7"],
        ["Calibration", "83.2", "88.0", "87.6"],
        ["choice: acc / comp / cal", "65.5 / 52.8 / 87.5", "82.8 / 77.8 / 79.7", "83.5 / 79.1 / 74.9"],
        ["yes/no: acc / comp / cal", "73.7 / 44.5 / 73.7", "88.6 / 73.7 / 93.4", "88.9 / 74.1 / 93.9"],
        ["score: acc / comp / cal", "50.9 / 16.6 / 88.5", "77.9 / 56.9 / 90.9", "77.6 / 58.9 / 94.1"]],
        x=Emu(7450000), y=Emu(2200000), w=Emu(6600000), h=Emu(2700000), col_w=[3.2, 2.4, 2.8, 2.6], size=12,
        hilite={(4, 2), (6, 3)})
    textbox(s, X0, Emu(5150000), W, Emu(2000000), [
        "**Qwen3.8-27B's extra labels help a little, consistently:** removing them costs 0.2–0.8 Capability on all three models — small (within seed noise for each), but the same sign every time.",
        "**Soft vs hard targets is a wash overall:** one-hot + CE is +0.4 Capability (+1.3 Intelligence) but −4.8 on choice calibration; soft targets calibrate choice questions better, hard targets help score questions.",
        "**Neither is a major lever** compared with the training data itself (decider mixture → DecisionBank: +12.6 on the 9B) or calibration data (+0.3 to +1.1)."], size=15, color=INK)
    d.note(s, "Separate runs on a different baseline setup, each compared with its own baseline. Table 2: DFL γ=2 is the soft-label loss of that setup.")

    s = d.blank("Ablation: readout heads on Qwen3.5-9B")
    d.line(s, ["400", "800", "1200", "1500"], [
        ("letter (ours)", [76.06, 76.29, 79.59, 79.84]), ("Jeff residual (head lr 1e-4)", [73.31, 76.43, 78.52, 79.15]),
        ("pointer (head lr 1e-3)", [73.77, 72.89, 78.42, 79.55]), ("letter, no bias", [74.90, 75.45, 78.36, 78.11])],
        x=X0, y=Y0, w=Emu(8200000), h=Emu(5300000), colors=[ORANGE, BLUE, TEAL, GREY], vmin=70, vmax=82, size=13)
    textbox(s, Emu(9000000), Y0, Emu(5050000), Emu(5300000), [
        "**OpenDecisions Capability (val T) over training,** same data, prompt, loss, schedule and seed.",
        "**Letter head best or tied at every step.** All four within 1.7 at step 1500 — run-to-run noise.",
        "**Pointer head** starts 2–3 behind (no letter prior), catches up by 1500; best raw val calibration (ECE 0.011).",
        "**Jeff's residual** barely trained at lr 1e-4 (|A| ≈ 5e-4).",
        "**Biases** never exceed 0.006 in logits: the no-bias gap measures noise, not the bias."], size=17, color=INK)

    s = d.blank("Gemma-4-31B-it ablations: bias, RPS, heads")
    cats = ["seed 0", "seed 1", "seed 2", "no bias", "no RPS", "Jeff head", "pointer head"]
    d.bar(s, cats, [("OpenDecisions (decider T)", [87.18, 87.57, 88.67, 88.32, 87.21, 87.82, 87.81])],
          vmin=84, vmax=90, legend=False, size=13, point_colors=[GREY, GREY, GREY, ORANGE, ORANGE, BLUE, TEAL],
          x=X0, y=Y0, w=Emu(7000000), h=Emu(3700000))
    d.table(s, [
        ["Step", "no bias", "no RPS", "Jeff head", "pointer"],
        ["400", "86.39", "87.10", "81.21", "85.62"],
        ["800", "87.15", "88.86", "86.20", "87.97"],
        ["1200", "88.28", "87.72", "85.76", "86.39"],
        ["1500", "88.32", "87.21", "87.82", "87.81"]],
        x=Emu(7800000), y=Y0, w=Emu(6250000), h=Emu(2800000), size=15)
    textbox(s, Emu(7800000), Emu(4550000), Emu(6250000), Emu(600000), "OpenDecisions (decider T) over training; seed 0, Jeff 1.1 schedule; heads at head lr 1e-3.", size=12, color=GREY)
    textbox(s, X0, Emu(5450000), W, Emu(1800000), [
        "**At step 1500 all four land inside the baseline seeds' range** (87.18–88.67, mean 87.81): no bias +0.5, Jeff and pointer ±0.0, no RPS −0.6.",
        "**Jeff's head** trains at lr 1e-3 (|A| 12× larger) but starts −5 at step 400 and only catches up at 1500; **pointer** has the lowest yes/no competence and JevBench (78.7).",
        "**Seed variance (1.5) exceeds every architecture and loss effect.** The pointer head's unlimited option count is never exercised: OpenDecisions needs ≤ 7 options."], size=16, color=INK)

    # ===================================================================== 5
    d.divider("5. Summary", "Which designs are effective")

    s = d.two("What worked, and what did not", [
        ("#", "Effective"),
        "**Data:** DecisionBank-260k instead of decider's mixture (9B, same chat prompt: 67.0 → 79.6)",
        "**Prompt:** SemIf chat prompt in the model's chat template (Gemma, decider data: bare 74.8 → chat 81.2, with lr 2e-5)",
        "**Base model size:** 2B 68.8 → 4B 78.4 → 9B 80.9 → 31B 88.7",
        "**Calibration data:** choice T fitted on hard-like held-out data (+0.3 to +1.1)",
        "**Long schedule for small models** (2B +6.7)",
        "**RPS term:** small but consistent (+0.4 to +1.6 on 9B)",
        "**Qwen3.8-27B's extra labels:** small but consistent (+0.2 to +0.8 on 2B / 9B / 31B)",
        "**Engineering:** last-token readout, length-grouped batches (2–2.7× faster)"], [
        ("#", "Not effective (within noise)"),
        "Letter biases (drop them); 16 instead of 26 letter slots (identical training)",
        "Soft vs one-hot targets (9B: 78.7 vs 79.1; soft helps choice calibration)",
        "Jeff's residual correction head",
        "strands-decider's pointer head (on ≤ 26-option benchmarks)",
        "Difficulty-aware temperatures",
        "DecisionBank's hard tier as calibration data",
        "Jeff 1.1's schedule vs ours; 3-seed soup vs the best seed",
        "Resuming a finished run with a learning-rate re-warm (hurts JevBench)",
        "RL with accuracy rewards (by analysis: destroys calibration)"], size=17)

    d.bullets("Takeaways and next steps", [
        ("#", "Takeaways"),
        "Our Gemma-4-31B-it reaches **88.67 OpenDecisions** with SFT only — 0.3 below Jeff-1.1-Large; Intelligence is already above it (83.7 vs 83.5).",
        "The remaining gap is **calibration on hard choice questions** (93.7 vs 94.5): a data problem, not a head or loss problem.",
        "For a one-token decision, **SFT with a proper scoring rule is the right objective**; RL adds variance without new information.",
        ("#", "Next steps"),
        "More calibration data that looks like OpenDecisions' hard tier (adversarial / trap items).",
        "Improve score questions (competence 75 vs 87–88 for choice and yes/no).",
        "Several seeds per configuration before acting on differences under 2 points.",
        "Reasoning before the decision only if the latency budget allows (Jeff 1.1 reports ~92 with reasoning)."], size=22)

    d.save(out)
    return len(d.prs.slides)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(build(a.template, a.out), "slides ->", a.out)

"""Compare chips: latency against prompt length, and throughput and latency against concurrency.

    python scripts/plot_stress.py --out outputs/stress/chips.png \
        --run "H100=outputs/box_p5/h100_vllm,outputs/box_p5/stress/h100_1gpu" \
        --run "Trainium2=neuron/results/bench_buckets_128-2048.json"

Each --run is label=paths: bench.json files of neuron/bench_decision.py and stress.json files of
neuron/stress_decision.py (or their directories). The length panel uses bench.json's length sweep; the concurrency
panels use stress.json when the run has one (solid), else bench.json's OpenDecisions sweep (dashed). Throughput is in
prompt tokens/s, which compares runs with different prompt lengths. Also writes the numbers next to the figure (.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17"]   # categorical slots, fixed order
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MS = FuncFormatter(lambda v, _: f"{v / 1000:g} s" if v >= 1000 else f"{v:g} ms")


def load(paths):
    run = {}
    for p in paths.split(","):
        p = Path(p)
        for f in ([p] if p.is_file() else [p / "bench.json", p / "stress.json"]):
            if f.exists():
                d = json.loads(f.read_text())
                run["stress" if "levels" in d else "bench"] = d
    return run


def style(ax, xlabel, ylabel, title, logx=2):
    ax.set_xscale("log", base=logx)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=11)


def _ms(s):
    return f"{1000 * s:,.0f}"


def tables(runs, prices) -> str:
    """The numbers behind the figure as markdown tables, and the cost per million decisions where a price is given."""
    md = []
    bench = [(label, r["bench"]) for label, r in runs if "bench" in r]
    if bench:
        lengths = [w["prompt_tokens"] for w in bench[0][1]["length_sweep"]]
        md += ["## Latency of one decision against prompt length", "",
               "One request at a time, random token ids (never cached), p50 of 5.", "",
               "| Chip | " + " | ".join(f"{n:,}" for n in lengths) + " |", "|---|" + "---:|" * len(lengths)]
        md += [f"| {label} | " + " | ".join(f"{_ms(w['latency_p50_s'])} ms" for w in b["length_sweep"]) + " |"
               for label, b in bench]
        levels = sorted({w["concurrency"] for _, b in bench for w in b["concurrency_sweep"]})
        md += ["", "## Throughput on OpenDecisions prompts", "",
               "Questions/s, then latency p50 / p99 in ms; 200 questions per level, prompts average about 425 tokens.", "",
               "| Concurrency | " + " | ".join(label for label, _ in bench) + " |", "|---:|" + "---:|" * len(bench)]
        for c in levels:
            cells = []
            for _, b in bench:
                w = next((w for w in b["concurrency_sweep"] if w["concurrency"] == c), None)
                cells.append(f"{w['questions_per_s']:.2f} ({_ms(w['latency_p50_s'])} / {_ms(w['latency_p99_s'])})" if w else "")
            md.append(f"| {c} | " + " | ".join(cells) + " |")
    stress = [(label, r["stress"]) for label, r in runs if "stress" in r]
    if stress:
        tokens = stress[0][1]["config"]["tokens"]
        levels = sorted({w["concurrency"] for _, s in stress for w in s["levels"]})
        md += ["", f"## Stress test: {tokens}-token random prompts", "",
               "Prompt tokens/s, questions/s, then latency p50 / p99 in ms; closed loop, max(200, 8 x concurrency) "
               "requests per level.", "",
               "| Concurrency | " + " | ".join(label for label, _ in stress) + " |", "|---:|" + "---:|" * len(stress)]
        for c in levels:
            cells = []
            for _, s in stress:
                w = next((w for w in s["levels"] if w["concurrency"] == c), None)
                cells.append(f"{w['prompt_tokens_per_s']:,.0f} tok/s, {w['questions_per_s']:.1f} q/s "
                             f"({_ms(w['latency_p50_s'])} / {_ms(w['latency_p99_s'])})"
                             + (f", {w['failed']} failed" if w["failed"] else "") if w else "")
            md.append(f"| {c} | " + " | ".join(cells) + " |")
    if prices:
        md += ["", "## Cost per million decisions (OpenDecisions prompts, best measured throughput)", "",
               "| Chip | Instance | USD per hour | Per chip | Questions/s per chip | Decisions per hour per chip | "
               "USD per 1M decisions |", "|---|---|---:|---:|---:|---:|---:|"]
        for label, b in bench:
            if label not in prices:
                continue
            inst, usd, chips, *used = prices[label].split(":")
            per_chip = float(usd) / int(chips)
            used = int(used[0]) if used else 1  # chips the run uses (one server over several chips)
            q = max(w["questions_per_s"] for w in b["concurrency_sweep"]) / used
            md.append(f"| {label} | {inst} | ${float(usd):,.2f} | ${per_chip:.2f} | {q:.2f} | {q * 3600:,.0f} | "
                      f"**${per_chip / (q * 3600) * 1e6:,.0f}** |")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=path[,path]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--price", action="append", default=[],
                    help="label=instance:USD per hour:chips[:chips used by the run], for the cost table (OpenDecisions throughput)")
    a = ap.parse_args()
    runs = [(s.split("=", 1)[0], load(s.split("=", 1)[1])) for s in a.run]

    fig, (ln, tp, lat) = plt.subplots(1, 3, figsize=(16, 4.8))
    ends, sources = [], set()
    for (label, r), color in zip(runs, SERIES):
        if "bench" in r:
            rows = r["bench"]["length_sweep"]
            x, y = [w["prompt_tokens"] for w in rows], [1000 * w["latency_p50_s"] for w in rows]
            ln.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, label=label)
        if "stress" in r:
            rows, ls, src = r["stress"]["levels"], "-", f"{r['stress']['config']['tokens']}-token random prompts"
        else:
            rows, ls, src = r["bench"]["concurrency_sweep"], "--", "OpenDecisions prompts"
        sources.add(src)
        x = [w["concurrency"] for w in rows]
        t = [w["prompt_tokens_per_s"] for w in rows]
        p50 = [1000 * w["latency_p50_s"] for w in rows]
        tp.plot(x, t, color=color, linewidth=2, linestyle=ls, marker="o", markersize=5, label=f"{label} ({src})")
        ends.append((t[-1], x[-1], f"{label} {max(t):,.0f}"))
        lat.plot(x, p50, color=color, linewidth=2, linestyle=ls, marker="o", markersize=5, label=label)

    last = None                                     # end labels, highest first, kept apart vertically
    for y, x, text in sorted(ends, reverse=True):
        y = y if last is None else min(y, last - 450)
        tp.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        last = y
    style(ln, "Prompt tokens", "Latency (p50)", "One request at a time: random token ids")
    ln.set_yscale("log")
    ln.yaxis.set_major_formatter(MS)
    style(tp, "Concurrent requests", "Prompt tokens per second", "Throughput per server" + (f": {next(iter(sources))}" if len(sources) == 1 else ""))
    tp.set_ylim(bottom=0)
    tp.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    tp.set_xlim(right=tp.get_xlim()[1] * 3)
    style(lat, "Concurrent requests", "Latency per request (p50)", "Latency under load")
    lat.set_yscale("log")
    lat.yaxis.set_major_formatter(MS)
    for ax in (ln, lat):
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    if len(sources) > 1:  # the end labels name the series; the legend is only needed to tell the prompt sets apart
        tp.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="center", bbox_to_anchor=(0.45, 0.66))
    for ax in (tp, lat):
        ax.set_xticks([2 ** k for k in range(0, 8)])
    fig.suptitle("Gemma-4-31B decision model, one server per run: one prefill and one output token per decision",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    out.with_suffix(".md").write_text(tables(runs, dict(p.split("=", 1) for p in a.price)))
    print(out)


if __name__ == "__main__":
    main()

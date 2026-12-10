"""Benchmark the decision model served by neuron/serve_gemma4_decision.sh.

    python neuron/bench_decision.py --model ~/models/gemma-4-31B-it --out outputs/neuron/bench

A decision is one prefill and one output token (max_tokens=1 with the top-k log-probabilities), so the latency of a
decision is the time to first token and the throughput is prefill throughput. Two measurements:

1. **Latency against prompt length** (`--lengths`), one request at a time: random token ids, new ones for every
   request, so the prefix cache never hits. `--reps` timed requests per length after one warm-up request.
2. **Throughput on OpenDecisions prompts** at each `--concurrency` level: `--items` items per level, a different
   slice of a shuffled OpenDecisions for every level (the prefix cache only reuses what real traffic would: the shared
   system prompt). Reports questions/s, prompt tokens/s and the latency percentiles.

Writes bench.json and bench.md to --out.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "decider"), str(REPO / "neuron")]

from decision_client import DecisionClient, wait_for_server  # noqa: E402
from decision_neuron import LetterHead, prompt_ids  # noqa: E402


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def length_sweep(client: DecisionClient, vocab: int, lengths: list[int], reps: int, rng: random.Random):
    rows = []
    for n in lengths:
        times = []
        for r in range(reps + 1):
            ids = [2] + [rng.randrange(1000, vocab - 1000) for _ in range(n - 1)]  # <bos> + random tokens
            t0 = time.perf_counter()
            await client.next_token_logprobs(ids)
            if r:  # the first request is a warm-up
                times.append(time.perf_counter() - t0)
        rows.append({"prompt_tokens": n, "reps": reps, "latency_p50_s": statistics.median(times),
                     "latency_min_s": min(times), "latency_max_s": max(times),
                     "prefill_tokens_per_s": n / statistics.median(times)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


async def concurrency_sweep(client: DecisionClient, jobs: list, levels: list[int], per_level: int):
    rows, start = [], 0
    for c in levels:
        batch = jobs[start:start + per_level]
        start += per_level
        if len(batch) < per_level:
            print(f"not enough items for concurrency {c}; skipped", flush=True)
            continue
        sem = asyncio.Semaphore(c)
        lat, missing = [], 0

        async def one(job):
            nonlocal missing
            kind, n_opt, ids = job
            async with sem:
                d, t, _ = await client.decide(kind, ids, n_opt)
            lat.append(t)
            missing += d.missing > 0

        t0 = time.perf_counter()
        await asyncio.gather(*(one(j) for j in batch))
        wall = time.perf_counter() - t0
        tokens = sum(len(j[2]) for j in batch)
        rows.append({"concurrency": c, "questions": len(batch), "wall_s": wall, "questions_per_s": len(batch) / wall,
                     "prompt_tokens_per_s": tokens / wall, "mean_prompt_tokens": tokens / len(batch),
                     "latency_p50_s": pct(lat, 0.5), "latency_p90_s": pct(lat, 0.9), "latency_p99_s": pct(lat, 0.99),
                     "items_with_missing_letters": missing})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def markdown(res: dict) -> str:
    lines = ["## Latency against prompt length (one request at a time)", "",
             "| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |", "|---:|---:|---:|---:|"]
    for r in res["length_sweep"]:
        lines.append(f"| {r['prompt_tokens']} | {r['latency_p50_s'] * 1000:.0f} ms | "
                     f"{r['latency_min_s'] * 1000:.0f} / {r['latency_max_s'] * 1000:.0f} ms | "
                     f"{r['prefill_tokens_per_s']:.0f} |")
    lines += ["", f"## Throughput on OpenDecisions prompts ({res['config']['items']} questions per level)", "",
              "| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |", "|---:|---:|---:|---:|---:|---:|"]
    for r in res["concurrency_sweep"]:
        lines.append(f"| {r['concurrency']} | {r['questions_per_s']:.2f} | {r['prompt_tokens_per_s']:.0f} | "
                     f"{r['latency_p50_s'] * 1000:.0f} ms | {r['latency_p90_s'] * 1000:.0f} ms | "
                     f"{r['latency_p99_s'] * 1000:.0f} ms |")
    return "\n".join(lines) + "\n"


async def run(a) -> None:
    from transformers import AutoTokenizer

    from decision_records.swift_records import jev_item_to_record

    tok = AutoTokenizer.from_pretrained(a.model)
    head = LetterHead.zero_shot(tok)
    rng = random.Random(a.seed)
    with open(a.data, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    rng.shuffle(items)
    levels = [int(c) for c in a.concurrency.split(",")]
    jobs = []
    for item in items[:a.items * len(levels)]:
        record, keys = jev_item_to_record(item)
        q = record["questions"][0]
        jobs.append((q["kind"], len(keys), prompt_ids(tok, record["state"], q["question"], q["options"])))

    await wait_for_server(a.url)
    client = DecisionClient(a.url, head, a.top_k)
    res = {"config": vars(a)}
    lengths = [int(n) for n in a.lengths.split(",")] if a.lengths else []
    res["length_sweep"] = await length_sweep(client, len(tok), lengths, a.reps, rng)
    res["concurrency_sweep"] = await concurrency_sweep(client, jobs, levels, a.items)
    await client.aclose()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "bench.md").write_text(markdown(res))
    print(markdown(res))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model directory (tokenizer and chat template)")
    ap.add_argument("--data", default=str(REPO / "data/OpenDecisions/opendecisions.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--lengths", default="128,256,512,1024,2048,4000")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--items", type=int, default=200, help="OpenDecisions questions per concurrency level")
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()

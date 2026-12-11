"""Stress-test decision servers: throughput and latency against the number of requests in flight.

    python neuron/stress_decision.py --model ~/models/gemma-4-31B-it --out outputs/stress/h200_1gpu \
        --concurrency 1,2,4,8,16,32,64,128,256,512 --tokens 512
    python neuron/stress_decision.py ... --url http://localhost:8000,http://localhost:8001,...   # several servers

Every request is a decision as in neuron/bench_decision.py: `<bos>` plus random token ids, exactly --tokens prompt
tokens, max_tokens=1 with the top-k log-probabilities. New random ids for every request, so the prefix cache never
hits. At each concurrency level, that many workers send requests back to back (a closed loop, spread round-robin over
the --url servers) for max(--min-requests, --waves x concurrency) requests after one warm-up wave. Reports
questions/s, prompt tokens/s, latency p50 / p90 / p99 and failed requests per level; writes stress.json and stress.md.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import random
import time
from pathlib import Path

import httpx


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def level(http, urls, c, n, tokens, vocab, top_k, rng):
    rr = itertools.cycle(urls)
    todo = iter(range(n))
    lat, failed = [], 0

    async def worker():
        nonlocal failed
        for _ in todo:
            ids = [2] + [rng.randrange(1000, vocab - 1000) for _ in range(tokens - 1)]
            body = {"model": "decision", "prompt": ids, "max_tokens": 1, "temperature": 0.0, "logprobs": top_k}
            t0 = time.perf_counter()
            try:
                r = await http.post(next(rr) + "/v1/completions", json=body)
                r.raise_for_status()
                lat.append(time.perf_counter() - t0)
            except httpx.HTTPError:
                failed += 1

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(c)))
    return time.perf_counter() - t0, lat, failed


async def run(a):
    from transformers import AutoTokenizer

    vocab = len(AutoTokenizer.from_pretrained(a.model))
    urls = [u.rstrip("/") for u in a.url.split(",")]
    rng = random.Random(a.seed)
    levels = [int(c) for c in a.concurrency.split(",")]
    rows = []
    async with httpx.AsyncClient(timeout=a.timeout, limits=httpx.Limits(max_connections=max(levels) + 16)) as http:
        for c in levels:
            await level(http, urls, c, c, a.tokens, vocab, a.top_k, rng)          # warm-up wave
            n = max(a.min_requests, a.waves * c)
            wall, lat, failed = await level(http, urls, c, n, a.tokens, vocab, a.top_k, rng)
            rows.append({"concurrency": c, "requests": n, "failed": failed, "wall_s": wall,
                         "questions_per_s": len(lat) / wall, "prompt_tokens_per_s": len(lat) * a.tokens / wall,
                         "latency_p50_s": pct(lat, 0.5), "latency_p90_s": pct(lat, 0.9), "latency_p99_s": pct(lat, 0.99)})
            print(json.dumps(rows[-1]), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stress.json").write_text(json.dumps({"config": vars(a), "levels": rows}, indent=2) + "\n")
    md = [f"Prompt tokens {a.tokens}, {len(urls)} server(s)", "",
          "| Concurrency | Questions/s | Prompt tokens/s | p50 | p90 | p99 | Failed |", "|---:|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {r['concurrency']} | {r['questions_per_s']:.1f} | {r['prompt_tokens_per_s']:.0f} | "
           f"{r['latency_p50_s'] * 1000:.0f} ms | {r['latency_p90_s'] * 1000:.0f} ms | {r['latency_p99_s'] * 1000:.0f} ms | "
           f"{r['failed']} |" for r in rows]
    (out / "stress.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model directory (for the vocabulary size)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://localhost:8000", help="one server or a comma-separated list")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--concurrency", default="1,2,4,8,16,32,64,128,256")
    ap.add_argument("--waves", type=int, default=8, help="requests per level = waves x concurrency (at least --min-requests)")
    ap.add_argument("--min-requests", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()

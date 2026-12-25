"""Sustained load: throughput and mean latency at fixed concurrency over several minutes, on OpenDecisions prompts.

    python neuron/sustained_decision.py --model ~/models/gemma-4-31B-it --out outputs/sustained --concurrency 8,16,32 \
        --duration 300

At each --concurrency level that many workers send OpenDecisions questions back to back (a closed loop) for --duration
seconds, after a --warmup of 20 s that is not counted. Questions come from a shuffled OpenDecisions and continue
across levels; after all 2,352 they start again (a server with prefix caching would then hit its cache; vLLM Neuron
with packing runs without it). Reports, per level, questions/s, prompt tokens/s, mean latency and p50 / p90 / p99 over
the whole level, and questions/s per minute to show whether the speed drifts. Writes sustained.json and sustained.md.
Uses the client of decision_client.py, like bench_decision.py, so it runs against GPU servers as well.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import random
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "neuron")]

from bench_decision import pct  # noqa: E402
from decision_client import DecisionClient, wait_for_server  # noqa: E402
from decision_neuron import LetterHead, prompt_ids  # noqa: E402


async def level(client, jobs, c: int, duration: float, warmup: float):
    done = []  # (finish time, latency, prompt tokens) of requests that finished inside the timed window
    t_start = time.perf_counter() + warmup
    t_end = t_start + duration

    async def worker():
        while True:
            kind, n_opt, ids = next(jobs)
            t0 = time.perf_counter()
            if t0 >= t_end:
                return
            await client.decide(kind, ids, n_opt)
            t1 = time.perf_counter()
            if t0 >= t_start and t1 <= t_end:
                done.append((t1 - t_start, t1 - t0, len(ids)))

    await asyncio.gather(*(worker() for _ in range(c)))
    lat = [d[1] for d in done]
    minutes = [sum(1 for d in done if m * 60 <= d[0] < (m + 1) * 60) / 60 for m in range(int(duration // 60))]
    return {"concurrency": c, "duration_s": duration, "questions": len(done),
            "questions_per_s": len(done) / duration, "prompt_tokens_per_s": sum(d[2] for d in done) / duration,
            "latency_mean_s": statistics.fmean(lat), "latency_p50_s": pct(lat, 0.5), "latency_p90_s": pct(lat, 0.9),
            "latency_p99_s": pct(lat, 0.99), "questions_per_s_by_minute": minutes}


def markdown(res: dict) -> str:
    d = res["config"]["duration"]
    lines = [f"## Sustained load on OpenDecisions prompts ({d:.0f} s per level after {res['config']['warmup']:.0f} s "
             "of warm-up)", "",
             "| Concurrency | Questions/s | Prompt tokens/s | Latency mean | p50 | p90 | p99 | Questions/s by minute |",
             "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in res["levels"]:
        by_min = ", ".join(f"{q:.1f}" for q in r["questions_per_s_by_minute"])
        lines.append(f"| {r['concurrency']} | {r['questions_per_s']:.2f} | {r['prompt_tokens_per_s']:.0f} | "
                     f"{r['latency_mean_s'] * 1000:.0f} ms | {r['latency_p50_s'] * 1000:.0f} ms | "
                     f"{r['latency_p90_s'] * 1000:.0f} ms | {r['latency_p99_s'] * 1000:.0f} ms | {by_min} |")
    return "\n".join(lines) + "\n"


async def run(a) -> None:
    from transformers import AutoTokenizer

    from decision_records.swift_records import jev_item_to_record

    tok = AutoTokenizer.from_pretrained(a.model)
    rng = random.Random(a.seed)
    with open(a.data, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    rng.shuffle(items)
    jobs = []
    for item in items:
        record, keys = jev_item_to_record(item)
        q = record["questions"][0]
        jobs.append((q["kind"], len(keys), prompt_ids(tok, record["state"], q["question"], q["options"])))
    cycle = itertools.cycle(jobs)

    await wait_for_server(a.url)
    client = DecisionClient(a.url, LetterHead.zero_shot(tok), a.top_k)
    res = {"config": vars(a), "levels": []}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for c in (int(x) for x in a.concurrency.split(",")):
        res["levels"].append(await level(client, cycle, c, a.duration, a.warmup))
        print(json.dumps(res["levels"][-1]), flush=True)
        (out / "sustained.json").write_text(json.dumps(res, indent=2) + "\n")
        (out / "sustained.md").write_text(markdown(res))
    await client.aclose()
    print(markdown(res))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model directory (tokenizer and chat template)")
    ap.add_argument("--data", default=str(REPO / "data/OpenDecisions/opendecisions.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--concurrency", default="1,4,8,16,32")
    ap.add_argument("--duration", type=float, default=300.0, help="timed seconds per level")
    ap.add_argument("--warmup", type=float, default=20.0, help="untimed seconds at the start of each level")
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()

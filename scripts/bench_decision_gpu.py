"""Benchmark a decision model on one GPU, with the engine the SageMaker server and the evaluation use.

    python -I scripts/bench_decision_gpu.py --model <base> --adapters <checkpoint> --template generic_decision_chat \
        --out outputs/bench/<name>

ms-swift's TransformersEngine (bf16, LoRA not merged, the letter head), as in sagemaker/serve.py and
scripts/predict_decision_sets.py. A decision is one forward pass over the prompt, so its latency is the prefill time.
The measurements match neuron/bench_decision.py, with the batch size in place of the concurrency (the server runs one
batch at a time, `MAX_BATCH_SIZE`):

1. **Latency against prompt length** (`--lengths`), one question at a time: a yes/no question over a state of
   random words drawn from OpenDecisions' states, new words for every request, padded to the target prompt length
   (the full chat prompt, as tokenized by the template). `--reps` timed requests per length after one warm-up.
2. **Throughput on OpenDecisions prompts** at each `--batch-sizes` value: `--items` questions per value, a different
   slice of a shuffled OpenDecisions (seed 0, offset by `--offset`) for every value, in arrival order (not grouped by
   length). Reports questions/s, prompt tokens/s and the per-batch latency percentiles (a question waits for its
   batch). Run one process per GPU with different `--offset` values to measure a whole instance.

Every timing includes the prompt encoding and the host-side head, as a request to the server would. Writes bench.json
and bench.md to --out.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from predict_decision_sets import infer_wide, to_record  # noqa: E402


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main() -> None:
    import torch
    from swift.dataset.preprocessor.decision import GenericDecisionPreprocessor
    from swift.infer_engine import RequestConfig, TransformersEngine

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapters", default=None)
    ap.add_argument("--template", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items-file", default=str(REPO / "data/OpenDecisions/opendecisions.jsonl"))
    ap.add_argument("--lengths", type=int, nargs="*", default=[128, 256, 512, 1024, 2048, 4000])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--batch-sizes", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    ap.add_argument("--items", type=int, default=200)
    ap.add_argument("--offset", type=int, default=0, help="start of the first slice in the shuffled items")
    a = ap.parse_args()

    bmax = max(a.batch_sizes or [1])
    engine = TransformersEngine(a.model, model_type="generic_decision", task_type="decision",
                                adapters=[a.adapters] if a.adapters else None, torch_dtype=torch.bfloat16,
                                max_batch_size=bmax, template_type=a.template)
    pre = GenericDecisionPreprocessor()
    rc = RequestConfig()

    def to_input(item):
        (inp, ) = pre.preprocess(to_record(item)[0])
        inp.pop("target_probs", None)
        return inp

    def n_tokens(inp):
        return len(engine.template.encode(copy.deepcopy(inp))["input_ids"])

    def run(batch):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        infer_wide(engine, rc, batch, 26)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    items = [json.loads(line) for line in open(a.items_file, encoding="utf-8") if line.strip()]
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "model": a.model, "adapters": a.adapters,
              "template": a.template, "latency": [], "throughput": []}

    # 1. latency against prompt length
    rng = random.Random(0)
    words = sorted({w for it in items for w in json.dumps(it["state"], ensure_ascii=False).split() if w.isalpha()})

    def padded(n):
        """A yes/no question whose full prompt has about n tokens (binary search over the number of words)."""
        pool = [rng.choice(words) for _ in range(4 * n)]
        make = lambda k: to_input({"id": "bench", "state": " ".join(pool[:k]),
                                   "question": {"type": "noul", "instructions": "Does the text mention a refund?"}})
        lo, hi = 0, len(pool)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if n_tokens(make(mid)) <= n else (lo, mid - 1)
        inp = make(lo)
        return inp, n_tokens(inp)

    for n in a.lengths:
        times, toks = [], []
        for r in range(a.reps + 1):
            inp, t = padded(n)
            dt = run([inp])
            if r:
                times.append(dt); toks.append(t)
        row = {"target_tokens": n, "prompt_tokens": round(statistics.mean(toks)), "reps": a.reps,
               "latency_p50_s": statistics.median(times), "latency_min_s": min(times), "latency_max_s": max(times),
               "prefill_tokens_per_s": statistics.mean(toks) / statistics.median(times)}
        report["latency"].append(row)
        print(json.dumps(row), flush=True)

    # 2. throughput on OpenDecisions prompts against the batch size
    order = list(range(len(items)))
    random.Random(0).shuffle(order)
    start = a.offset
    run([to_input(items[order[0]])])                                    # warm-up
    for b in a.batch_sizes:
        sl = [order[(start + i) % len(order)] for i in range(a.items)]
        start += a.items
        inputs = [to_input(items[i]) for i in sl]
        toks = sum(n_tokens(x) for x in inputs)
        lat, t0 = [], time.perf_counter()
        for i in range(0, len(inputs), b):
            dt = run(inputs[i:i + b])
            lat += [dt] * len(inputs[i:i + b])
        total = time.perf_counter() - t0
        row = {"batch_size": b, "questions": len(inputs), "seconds": total, "questions_per_s": len(inputs) / total,
               "prompt_tokens_per_s": toks / total, "mean_prompt_tokens": toks / len(inputs),
               "latency_p50_s": pct(lat, 0.5), "latency_p99_s": pct(lat, 0.99),
               "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30}
        report["throughput"].append(row)
        print(json.dumps(row), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(report, indent=1))
    md = [f"# {report['gpu']}: {a.adapters or a.model}", "", "| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |",
          "|---:|---:|---:|---:|"]
    md += [f"| {r['prompt_tokens']} | {1000 * r['latency_p50_s']:.0f} ms | {1000 * r['latency_min_s']:.0f} / "
           f"{1000 * r['latency_max_s']:.0f} ms | {r['prefill_tokens_per_s']:.0f} |" for r in report["latency"]]
    md += ["", "| Batch size | Questions/s | Prompt tokens/s | Latency p50 / p99 | Peak memory |", "|---:|---:|---:|---:|---:|"]
    md += [f"| {r['batch_size']} | {r['questions_per_s']:.2f} | {r['prompt_tokens_per_s']:.0f} | {1000 * r['latency_p50_s']:.0f} / "
           f"{1000 * r['latency_p99_s']:.0f} ms | {r['peak_memory_gb']:.1f} GB |" for r in report["throughput"]]
    (out / "bench.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

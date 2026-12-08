"""Stratified samples of decider's held-out tasks and the knowledge sets, at the sizes Jeff's paper scores.

The full files stay where they are; each sample is written next to them as sample_<n>.jsonl, one source row per line
with `_index` (its row number in the full file) added. Seed 0.

- decider held-out, 7,800 rows: stratified by task with equal allocation (each task gets the same number, a task
  smaller than its share is kept whole and the rest is shared by the others), since the paper reports macro accuracy
  over tasks.
- knowledge sets: proportional allocation over the stratum column below (largest remainder), so each sample keeps
  the full split's mix. SciQ has no category or fixed answer position, so it is a simple random sample.
"""

import collections
import glob
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

E = Path("data/eval")
SEED = 0
# name: (parquet glob, stratum column or None, sample size from the paper's Table 15)
KNOWLEDGE = {
    "boolq": ("boolq/data/validation-*.parquet", "answer", 500),
    "mmlu": ("mmlu/all/test-*.parquet", "subject", 1200),
    "mmlu_pro": ("mmlu_pro/data/test-*.parquet", "category", 800),
    "arc_challenge": ("arc_challenge/ARC-Challenge/test-*.parquet", "answerKey", 600),
    "winogrande": ("winogrande/winogrande_xl/validation-*.parquet", "answer", 500),
    "sciq": ("sciq/data/test-*.parquet", None, 400),
}


def proportional(sizes, n):
    quota = {k: n * s / sum(sizes.values()) for k, s in sizes.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (quota[k] - take[k], str(k)), reverse=True)[:n - sum(take.values())]:
        take[k] += 1
    return take


def equal(sizes, n):
    take, left = {}, dict(sizes)
    while left:
        share = (n - sum(take.values())) / len(left)
        small = {k: s for k, s in left.items() if s <= share}
        if not small:
            base = int(share)
            extra = n - sum(take.values()) - base * len(left)
            for i, k in enumerate(sorted(left, key=str)):
                take[k] = base + (i < extra)
            break
        take.update(small)
        for k in small:
            del left[k]
    return take


def sample(rows, key, n, allocate, rng):
    strata = collections.defaultdict(list)
    for i, r in enumerate(rows):
        strata[key(r)].append(i)
    take = allocate({k: len(v) for k, v in strata.items()}, n)
    picked = sorted(i for k in sorted(strata, key=str) for i in rng.sample(strata[k], take[k]))
    return picked, take


def write(path, rows, picked):
    with open(path, "w") as f:
        for i in picked:
            f.write(json.dumps({**rows[i], "_index": i}, ensure_ascii=False, default=str) + "\n")


def main():
    report = {}
    src = E / "decider_heldout/heldout.jsonl"
    rows = [json.loads(line) for line in open(src)]
    picked, take = sample(rows, lambda r: r["task"], 7800, equal, random.Random(SEED))
    write(E / "decider_heldout/sample_7800.jsonl", rows, picked)
    report["decider_heldout"] = {"full": len(rows), "sample": len(picked), "stratum": "task (equal allocation)",
                                 "per_stratum": dict(sorted(take.items()))}

    for name, (pattern, col, n) in KNOWLEDGE.items():
        rows = [r for p in sorted(glob.glob(str(E / "knowledge" / pattern))) for r in pq.read_table(p).to_pylist()]
        key = (lambda r: r[col]) if col else (lambda r: "all")
        picked, take = sample(rows, key, n, proportional, random.Random(SEED))
        write(E / "knowledge" / name / f"sample_{n}.jsonl", rows, picked)
        report[name] = {"full": len(rows), "sample": len(picked), "stratum": col or "none (simple random)",
                        "per_stratum": {str(k): v for k, v in sorted(take.items(), key=lambda kv: str(kv[0]))}}

    (E / "sampling_stats.json").write_text(json.dumps(report, indent=1))
    for name, s in report.items():
        print(f"{name:16s} {s['sample']:5d} of {s['full']:6d}  by {s['stratum']}  ({len(s['per_stratum'])} strata)")


if __name__ == "__main__":
    main()

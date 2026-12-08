"""Build a hard-tier calibration set from DecisionBank, for fitting the per-type temperatures.

    python3 scripts/make_hard_calibration.py --bank data/train/DecisionBank/data/DecisionBank-625k \
        --val data/val/DecisionBank-heldout/val.jsonl --out data/val/DecisionBank-hard

The 3,884-row validation set is mostly easy in-distribution questions, so temperatures fitted on it stay near 1,
while the trained models are overconfident on hard questions (OpenDecisions scores choice calibration on its hard
tier only). This samples --per-type rows (default 1,000) of tier "hard" for each question type from DecisionBank-625k:

- only rows outside DecisionBank-260k (the training file), from groups with no row in it;
- not in the validation set, and from groups with no row in it;
- uniformly at random within each type, seed 0.

Only the rows written or generated for Jeff 1.1 (parts j11_written, j11_generator) carry a tier.
"""
import argparse
import collections
import glob
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-type", type=int, default=1000)
    ap.add_argument("--tier", default="hard")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(line) for f in sorted(glob.glob(f"{a.bank}/train-*.jsonl")) for line in open(f)]
    train_groups = {r["group_id"] for r in rows if r["in_jeff_1_1"]}
    val = [json.loads(line) for line in open(a.val)]
    val_ids, val_groups = {r["id"] for r in val}, {r["group_id"] for r in val}
    pool = collections.defaultdict(list)
    for r in rows:
        if (r["in_jeff_1_1"] or r["group_id"] in train_groups or r["id"] in val_ids or r["group_id"] in val_groups
                or r.get("tier") != a.tier):
            continue
        pool[r["qtype"]].append(r)
    rng = random.Random(a.seed)
    out = [r for q in sorted(pool) for r in rng.sample(pool[q], min(a.per_type, len(pool[q])))]
    rng.shuffle(out)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(f"{a.out}/val_hard.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    stats = {"rows": len(out), "tier": a.tier, "seed": a.seed,
             "per_type": dict(collections.Counter(r["qtype"] for r in out)),
             "per_part": dict(collections.Counter(r["part"] for r in out)),
             "pool": {q: len(v) for q, v in pool.items()}}
    Path(f"{a.out}/stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

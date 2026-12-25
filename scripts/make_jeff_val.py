"""Build a stand-in for Jeff's validation set from DecisionBank.

Jeff 1.0 fitted its temperatures on "3,884 held-out questions drawn from the training distribution", which is not
released. Jeff 1.1 trained on DecisionBank-260k, a subset of DecisionBank-625k, so the 625k rows outside it are the
same distribution and never trained on. This samples 3,884 of them:

- only rows whose group_id has no row in DecisionBank-260k, so no pair or sibling of a training row leaks in;
- stratified by (part, qtype) in DecisionBank-260k's proportions, largest-remainder rounding, seed 0.
  human_soft choice (ChaosNLI) has no such rows, so it is absent.

Use it only with DecisionBank-260k as the training set: every row is in DecisionBank-625k.
"""

import argparse
import collections
import glob
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True, help="the DecisionBank-625k directory of train-*.jsonl shards")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3884)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    train_groups, train_strata, pool = set(), collections.Counter(), collections.defaultdict(list)
    rows = [json.loads(line) for f in sorted(glob.glob(f"{a.bank}/train-*.jsonl")) for line in open(f)]
    for r in rows:
        if r["in_jeff_1_1"]:
            train_groups.add(r["group_id"])
            train_strata[(r["part"], r["qtype"])] += 1
    for r in rows:
        if not r["in_jeff_1_1"] and r["group_id"] not in train_groups:
            pool[(r["part"], r["qtype"])].append(r)

    # Strata with no rows outside the 260k (ChaosNLI, kept whole there) are left out; the others share their quota
    strata = {k: c for k, c in train_strata.items() if pool[k]}
    total = sum(strata.values())
    quota = {k: a.n * c / total for k, c in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[:a.n - sum(take.values())]:
        take[k] += 1
    rng = random.Random(a.seed)
    out = []
    for k in sorted(take):
        if len(pool[k]) < take[k]:
            raise SystemExit(f"stratum {k}: {len(pool[k])} rows available, {take[k]} needed")
        out += rng.sample(pool[k], take[k])
    rng.shuffle(out)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(f"{a.out}/val.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    stats = {"rows": len(out), "pool_rows": sum(map(len, pool.values())), "seed": a.seed,
             "per_part_qtype": {f"{p}/{q}": n for (p, q), n in sorted(take.items())}}
    Path(f"{a.out}/stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

"""A calibration set from decider's held-out tasks: rows outside the 7,800-row evaluation sample.

    python3 scripts/make_decider_calibration.py --per-task 150 --out data/jeff_swift/extra/decider_heldout_rest.jsonl

decider's 28 held-out tasks have 32,983 evaluation rows; data/eval/decider_heldout/sample_7800.jsonl evaluates
7,800 of them. This samples --per-task rows (default 150) of the remaining 25,183 per task, uniformly, seed 0, and
skips the tasks that are also evaluation sets of their own (trec, sciq; cb has no rows left). The rows are decider
records, as in data/jeff_swift/eval/decider_heldout.jsonl. Trained models are overconfident on these tasks the way
they are on OpenDecisions' hard tier (NLL-optimal choice temperature about 1.4 for Gemma-4-31B-it), unlike
DecisionBank's own hard tier, so they make a better set for fitting the choice temperature.
"""
import argparse
import collections
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL_TASKS = {"trec", "sciq", "cb"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-task", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "data/jeff_swift/extra/decider_heldout_rest.jsonl"))
    a = ap.parse_args()
    d = REPO / "data/eval/decider_heldout"
    used = {json.loads(line)["_index"] for line in open(d / "sample_7800.jsonl")}
    by_task = collections.defaultdict(list)
    for i, line in enumerate(open(d / "heldout.jsonl")):
        r = json.loads(line)
        if i not in used and r["task"] not in EVAL_TASKS:
            by_task[r["task"]].append(r)
    rng = random.Random(a.seed)
    out = [r for t in sorted(by_task) for r in rng.sample(by_task[t], min(a.per_task, len(by_task[t])))]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(f"{len(out)} rows from {len(by_task)} tasks -> {a.out}")


if __name__ == "__main__":
    main()

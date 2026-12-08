"""Training-target variants of DecisionBank-260k, for ablations on the labels.

    python3 scripts/make_label_variants.py --variant hard      # -> data/jeff_swift_hard/{train,val}.jsonl
    python3 scripts/make_label_variants.py --variant original  # -> data/jeff_swift_original/{train,val}.jsonl

Both keep the prompts of data/jeff_swift/train.jsonl exactly (same conversion and the same option shuffle, seed 0,
applied to every row before any is dropped); only the targets change. val.jsonl is the standard one (symlink).

hard      every row trained on a one-hot target at `label` (the argmax of target_distribution): no soft targets.
original  the targets without Qwen3.8-27B's labels, from each row's `target_origin`:
          - decider (50% decider label + 50% Qwen): for a hard original label, target = 1/2 one-hot + 1/2 Qwen, so the
            original is the one option with target >= 0.5 (126,744 rows one-hot, 27,881 with one such option). The
            7,013 rows with two options at exactly 0.5 (Qwen put all its mass elsewhere) are ambiguous and dropped;
          - j11_written (Qwen3.8-27B only): one-hot at `label`, the writer's intended answer (a row is kept in
            DecisionBank only when Qwen's answer matches it);
          - j11_generator (computed by code): unchanged;
          - human_soft and jeff10_llm (50% annotators / Jeff 1.0 teachers + 50% Qwen): the Qwen half cannot be
            removed from the numbers, so these rows are dropped.
"""
import argparse
import collections
import glob
import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from jeff_to_swift import bank_row_to_record, write  # noqa: E402


def one_hot(i, n):
    return [float(j == i) for j in range(n)]


def original_target(row):
    """The row's target without Qwen3.8-27B's labels, or None to drop the row."""
    n, part, t = len(row["options"]), row["part"], row.get("target_distribution")
    if part == "j11_generator":
        return t if t is not None else one_hot(row["label"], n)
    if part == "j11_written":
        return one_hot(row["label"], n)
    if part == "decider":
        if t is None:
            return one_hot(row["label"], n)
        hi = [i for i, v in enumerate(t) if v >= 0.5 - 1e-6]
        return one_hot(hi[0], n) if len(hi) == 1 else None
    return None                                     # human_soft, jeff10_llm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["hard", "original"], required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or REPO / "data" / f"jeff_swift_{a.variant}")
    bank = REPO / "data" / "train" / "DecisionBank" / "data" / "DecisionBank-260k"
    rows = [json.loads(line) for f in sorted(glob.glob(str(bank / "train-*.jsonl"))) for line in open(f)]
    rng = random.Random(0)                          # the same option shuffle as jeff_to_swift.py
    records, stats = [], collections.Counter()
    for row in rows:
        target = one_hot(row["label"], len(row["options"])) if a.variant == "hard" else original_target(row)
        rec = bank_row_to_record(dict(row, target_distribution=target if target is not None else [0.0] * len(row["options"])), rng)
        if rec is None:
            continue
        if target is None:
            stats[f"dropped {row['part']}"] += 1
            continue
        stats[f"kept {row['part']}"] += 1
        records.append(rec)
    out.mkdir(parents=True, exist_ok=True)
    n = write(out / "train.jsonl", records)
    val = out / "val.jsonl"
    if not val.exists():
        os.symlink(os.path.relpath(REPO / "data" / "jeff_swift" / "val.jsonl", out), val)
    (out / "stats.json").write_text(json.dumps({"variant": a.variant, "records": n, **stats}, indent=1))
    print(json.dumps({"variant": a.variant, "records": n, **stats}, indent=1))


if __name__ == "__main__":
    main()

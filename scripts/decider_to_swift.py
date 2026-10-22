"""Convert decider's training mixture into ms-swift decision records (decision_records/swift_records.py).

    python scripts/decider_to_swift.py --mixture data/decider/mixture_full.pkl --out data/decider/swift

Writes to --out:
  train.jsonl    --train_examples examples of the shuffled mixture (each example keeps all of its questions; ms-swift
                 fans them out into one row per question), with decider's none-of-the-above augmentation
  val.jsonl      up to --val_per_task examples from the eval split of every in-task (not held-out) task: the
                 validation loss and ms-swift's post-training temperature fit run on it
  heldout.jsonl  up to --val_per_task examples from every held-out task, for testing generalisation
  stats.json     counts per kind, questions dropped (no gold, more than 26 levels) and examples per file

Kinds are inferred from the options: noul for a no/yes pair, score for "i: ..." levels, else choice. Choice options
are shuffled once per question (fixed seed) and lists over 26 options are subsampled, keeping the gold and any
abstain option.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "decider"))

from decision_records.swift_records import MAX_OPTIONS, decider_example_to_record  # noqa: E402


def write(records, path, stats, name):
    kinds = collections.Counter()
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            kinds.update(q["kind"] for q in r["questions"])
    stats[name] = {"examples": len(records), "questions": sum(kinds.values()), "kinds": dict(kinds)}
    print(f"{name}: {len(records)} examples, {sum(kinds.values())} questions {dict(kinds)} -> {path}", flush=True)


def main() -> None:
    from decider import data as D
    from decider.data.augment import build_label_pool, none_augment

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mixture", required=True, help="mixture pickle from decider.data.mixture")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_examples", type=int, default=150000)
    ap.add_argument("--val_per_task", type=int, default=30)
    ap.add_argument("--none_prob", type=float, default=0.1, help="decider's none-of-the-above augmentation rate")
    ap.add_argument("--max_options", type=int, default=MAX_OPTIONS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    train, evals = D.load_cache(a.mixture)
    print(f"mixture: {len(train)} train examples, {len(evals)} eval tasks", flush=True)
    rng.shuffle(train)

    pool = build_label_pool(train) if a.none_prob > 0 else None
    stats, dropped = {"args": vars(a)}, collections.Counter()
    records = []
    for i, e in enumerate(train):
        if len(records) >= a.train_examples:
            break
        r = decider_example_to_record(none_augment(e, rng, a.none_prob, pool), rng, i, a.max_options)
        if r is None:
            dropped["train_examples_without_usable_question"] += 1
            continue
        records.append(r)
    write(records, out / "train.jsonl", stats, "train")

    for name, held in (("val", False), ("heldout", True)):
        records = []
        for task, examples in sorted(evals.items()):
            if bool(D.TASKS.get(task, {}).get("heldout", False)) != held:
                continue
            for j, e in enumerate(examples[:a.val_per_task]):
                r = decider_example_to_record(e, rng, j, a.max_options)
                if r is not None:
                    records.append(r)
        write(records, out / f"{name}.jsonl", stats, name)
    stats["dropped"] = dict(dropped)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

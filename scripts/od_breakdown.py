"""Per question type and per family accuracy vs. mean confidence of OpenDecisions predictions.

    python scripts/od_breakdown.py predictions.jsonl --data data/OpenDecisions/opendecisions.jsonl

The top answer follows score.py: choice takes the most likely label (ties: the smallest label), yes/no is "yes" when
P(yes) >= 0.5, score takes the most likely level (ties: the lowest level). Confidence is the probability of the top
answer. A gap (confidence - accuracy) well above 0 means the model is over-confident on that group. Items without a
prediction are left out.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict


def top_answer(task: dict, probs: dict) -> tuple[bool, float]:
    """Whether the top answer is correct, and its probability."""
    qtype, labels = task["question"]["type"], task["labels"]
    if qtype == "noul":
        p_yes = probs["yes"]
        return (p_yes >= 0.5) == (task["expected"] == "yes"), max(p_yes, 1.0 - p_yes)
    if qtype == "choice":
        best = max(sorted(labels), key=lambda lab: probs.get(lab, 0.0))
        return best == task["expected"], probs.get(best, 0.0)
    vector = [probs.get(str(level), 0.0) for level in range(len(labels))]
    best = max(range(len(labels)), key=lambda level: (vector[level], -level))
    return best == int(task["expected"]), vector[best]


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions")
    parser.add_argument("--data", required=True, help="opendecisions.jsonl")
    args = parser.parse_args()

    tasks = {t["id"]: t for t in read_jsonl(args.data)}
    groups = {"type": defaultdict(list), "family": defaultdict(list), "tier": defaultdict(list)}
    for pred in read_jsonl(args.predictions):
        task = tasks[pred["id"]]
        outcome = top_answer(task, pred["probs"])
        groups["type"][task["question"]["type"]].append(outcome)
        groups["family"][task["family"]].append(outcome)
        groups["tier"][task["tier"]].append(outcome)

    for name, by_key in groups.items():
        print(f"{name:20s} {'n':>5s} {'acc':>6s} {'conf':>6s} {'gap':>6s}")
        for key, outcomes in sorted(by_key.items(), key=lambda kv: -len(kv[1])):
            acc = 100 * sum(c for c, _ in outcomes) / len(outcomes)
            conf = 100 * sum(p for _, p in outcomes) / len(outcomes)
            print(f"{key:20s} {len(outcomes):5d} {acc:6.1f} {conf:6.1f} {conf - acc:+6.1f}")
        print()


if __name__ == "__main__":
    main()

"""DecisionPivot (huggingface.co/datasets/startlux-models/DecisionPivot) <-> this repo's prediction format.

    python3 scripts/decisionpivot.py sets --bench data/eval/DecisionPivot --out data/eval/decisionpivot_sets [--skip rerank_nfcorpus,rerank_scifact]
    python3 scripts/decisionpivot.py runs --preds outputs/decisionpivot/<name>/preds --out outputs/decisionpivot/<name>/run

`sets` writes one OpenDecisions-style file per task ({"id", "family", "state", "question", "expected"}), which
scripts/predict_decision_sets.py reads (eval_decision_suite.sh with SETS=...). `runs` merges the prediction shards
into the benchmark's answer files, <task>.jsonl with {"id", "p": {option key: probability}}, for its score.py.
The items are evaluation only: never put data/eval/decisionpivot_sets into a training mixture.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def make_sets(bench: Path, out: Path, skip: set[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for task in sorted(p for p in (bench / "tasks").iterdir() if p.is_dir() and p.name not in skip):
        n = 0
        with open(task / "items.jsonl", encoding="utf-8") as f, open(out / f"{task.name}.jsonl", "w", encoding="utf-8") as w:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                w.write(json.dumps({"id": r["id"], "family": task.name, "state": r["state"],
                                    "question": r["questions"]["q"], "expected": r["gold"]}, ensure_ascii=False) + "\n")
                n += 1
        total += n
        print(f"{task.name}: {n}")
    print(f"{total} items -> {out}")


def make_runs(preds: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    by_task = collections.defaultdict(list)
    for f in sorted(preds.glob("*.shard*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            by_task[f.name.split(".shard")[0]] += [json.loads(line) for line in fh if line.strip()]
    for task, rows in sorted(by_task.items()):
        with open(out / f"{task}.jsonl", "w", encoding="utf-8") as w:
            for r in rows:
                w.write(json.dumps({"id": r["id"], "p": dict(zip(r["keys"], r["probs"]))}) + "\n")
        print(f"{task}: {len(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sets"); s.add_argument("--bench", required=True); s.add_argument("--out", required=True)
    s.add_argument("--skip", default="", help="comma-separated task names to leave out")
    r = sub.add_parser("runs"); r.add_argument("--preds", required=True); r.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "sets":
        make_sets(Path(a.bench), Path(a.out), {t for t in a.skip.split(",") if t})
    else:
        make_runs(Path(a.preds), Path(a.out))


if __name__ == "__main__":
    main()

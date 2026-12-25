"""DecisionPivot (huggingface.co/datasets/startlux-models/DecisionPivot) <-> this repo's prediction format.

    python3 scripts/decisionpivot.py sets --bench data/eval/DecisionPivot --out data/eval/decisionpivot_sets [--skip rerank_nfcorpus,rerank_scifact]
    python3 scripts/decisionpivot.py runs --preds outputs/decisionpivot/<name>/preds --out outputs/decisionpivot/<name>/run
    python3 scripts/decisionpivot.py headline --bench data/eval/DecisionPivot --run outputs/decisionpivot/<name>/run

`sets` writes one OpenDecisions-style file per task ({"id", "family", "state", "question", "expected"}), which
scripts/predict_decision_sets.py reads (eval_decision_suite.sh with SETS=...). `runs` merges the prediction shards
into the benchmark's answer files, <task>.jsonl with {"id", "p": {option key: probability}}, for its score.py.
`headline` computes the benchmark's two headline numbers for one run with its own score.py functions: the core track
(T1: macro means over the headline families) and the reference track (T3: mean of the layer scores); score.py itself
computes them only with --all over a folder of runs. When a reference task has no valid run, the total is given over
the tasks that have one.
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


def headline(bench: Path, run: Path) -> None:
    import sys
    sys.path.insert(0, str(bench))
    import score as S                                          # the benchmark's scorer
    meta = json.load(open(bench / "scores.json", encoding="utf-8"))["meta"]
    tasks = sorted(meta["tasks"])
    tj = {t: S.jload(f"{bench}/tasks/{t}/task.json") for t in tasks}
    results, not_run, boots = S.run_scoring([("run", str(run.resolve()))], tasks, 1000, None, 8, S.load_index())
    res, boot = results["run"], boots["run"]
    core = S.aggregate_core(res, boot, meta["headline_families"], tj)
    if core:
        print(f"core track over {core['families']} families: accuracy {100 * core['accuracy']:.1f}, pair accuracy "
              f"{100 * core['pair_accuracy']:.1f}, level-3 pair accuracy {100 * core['level3_pair_accuracy']:.1f}, "
              f"auto_at_5 {100 * core['auto_at_5']:.1f}, acc_at_090 {100 * core['acc_at_090']:.1f} "
              f"(share {100 * core['share_at_090']:.1f}), calibration error {100 * core['ece']:.1f}")
    else:
        print("core track: not every headline family has a valid run")
    ref = [t for t in tasks if tj[t].get("track") == "reference" and t in res]
    out = S.aggregate_reference(res, {t: boot[t] for t in ref}, ref, tj)
    n_ref = sum(tj[t].get("track") == "reference" for t in tasks)
    print(f"reference track over {len(ref)} of {n_ref} tasks: total {out['overall']:.1f} "
          f"[{out['overall_ci'][0]:.1f}, {out['overall_ci'][1]:.1f}]; layers "
          + ", ".join(f"{k} {v:.1f}" for k, v in sorted(out["layers"].items())))
    for t, why in sorted(not_run["run"].items()):
        print(f"not scored: {t} ({why})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sets"); s.add_argument("--bench", required=True); s.add_argument("--out", required=True)
    s.add_argument("--skip", default="", help="comma-separated task names to leave out")
    r = sub.add_parser("runs"); r.add_argument("--preds", required=True); r.add_argument("--out", required=True)
    h = sub.add_parser("headline"); h.add_argument("--bench", required=True); h.add_argument("--run", required=True)
    a = ap.parse_args()
    if a.cmd == "sets":
        make_sets(Path(a.bench), Path(a.out), {t for t in a.skip.split(",") if t})
    elif a.cmd == "runs":
        make_runs(Path(a.preds), Path(a.out))
    else:
        headline(Path(a.bench), Path(a.run))


if __name__ == "__main__":
    main()

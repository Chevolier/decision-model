"""Compare temperature-fitting objectives on saved predictions (no GPU, no torch).

    python3 scripts/compare_temperature_fits.py outputs/jeff_eval/<run>/checkpoint-<n>

Reads <dir>/preds (from scripts/predict_decision_sets.py) and <dir>/report.json (its served temperatures and the
Brier/RPS fit of scripts/score_decision_sets.py). Every fit uses the val predictions only; OpenDecisions and JevBench
public are then scored with OpenDecisions' score.py:

  T = 1                       no scaling
  Brier / RPS per type        ours (from report.json)
  NLL per type, T >= 1        Jeff's serving rule
  NLL per type                the same without the floor
  NLL global                  one temperature for every type
"""
import importlib.util
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KINDS = ["noul", "choice", "score"]
OD_DIR = Path(os.environ.get("OPENDECISIONS_DIR", REPO / "data/OpenDecisions"))   # opendecisions.jsonl + score.py
JEV = {"opendecisions": OD_DIR / "opendecisions.jsonl",
       "jevbench_public": REPO / "data/jeff_swift/eval/jevbench_public.jsonl"}


def softmax(z, t):
    m = max(v / t for v in z)
    e = [math.exp(v / t - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def nll(rows, t):
    total = 0.0
    for r in rows:
        p = softmax(r["z"], t)
        g = r["gold"] if isinstance(r["gold"], list) else [float(i == r["gold"]) for i in range(len(p))]
        total -= sum(gv * math.log(max(pv, 1e-12)) for gv, pv in zip(g, p) if gv > 0)
    return total / len(rows)


def fit_nll(rows, lo=0.05, hi=20.0):
    """NLL is convex in the inverse temperature: golden-section search on beta = 1 / T."""
    a, b = 1 / hi, 1 / lo
    g = (5 ** 0.5 - 1) / 2
    for _ in range(80):
        c, d = b - g * (b - a), a + g * (b - a)
        if nll(rows, 1 / c) < nll(rows, 1 / d):
            b = d
        else:
            a = c
    return 1 / ((a + b) / 2)


def main():
    d = Path(sys.argv[1])
    report = json.load(open(d / "report.json"))
    served = report["served_temperatures"]
    sets = defaultdict(list)
    for f in sorted((d / "preds").glob("*.shard*.jsonl")):
        sets[f.name.split(".shard")[0]] += [json.loads(line) for line in open(f)]
    for rows in sets.values():
        for r in rows:
            r["z"] = [served[r["kind"]] * math.log(max(p, 1e-30)) for p in r["probs"]]
    val = sets["val"]
    by_kind = {k: [r for r in val if r["kind"] == k] for k in KINDS}
    g = fit_nll(val)
    fits = {
        "T = 1": {k: 1.0 for k in KINDS},
        "Brier / RPS per type (ours)": report["temperatures"]["val_temperature"],
        "NLL per type, T >= 1 (Jeff)": {k: max(1.0, fit_nll(v)) for k, v in by_kind.items()},
        "NLL per type": {k: fit_nll(v) for k, v in by_kind.items()},
        "NLL global": {k: g for k in KINDS},
    }
    spec = importlib.util.spec_from_file_location("od_score", OD_DIR / "score.py")
    scorer = importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
    tasks = {n: [json.loads(line) for line in open(p)] for n, p in JEV.items()}
    print(f"{d}\n{'fit':30s} {'T yes/no, choice, score':24s} {'OD Cap':>7s} {'I':>6s} {'C':>6s} {'C choice':>8s} {'JB Cap':>7s} {'JB C':>6s}")
    for name, temps in fits.items():
        out = {}
        for n in JEV:
            preds = []
            for r in sets[n]:
                p = softmax(r["z"], temps[r["kind"]])
                preds.append({"id": r["id"], "probs": {"no": p[0], "yes": p[1]} if r["kind"] == "noul" else dict(zip(r["keys"], p))})
            out[n] = scorer.score(tasks[n], preds)
        od, jb = out["opendecisions"], out["jevbench_public"]
        ts = ", ".join(f"{temps[k]:.2f}" for k in KINDS)
        print(f"{name:30s} {ts:24s} {od['capability']:7.2f} {od['intelligence']:6.2f} {od['calibration']:6.2f} "
              f"{od['calibration_per_type']['choice']:8.2f} {jb['capability']:7.2f} {jb['calibration']:6.2f}")


if __name__ == "__main__":
    main()

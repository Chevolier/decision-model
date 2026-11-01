"""Choice-temperature variants for one evaluated checkpoint, fitted on calibration data and scored on OpenDecisions
and JevBench public (CPU only, from saved predictions).

    OPENDECISIONS_DIR=data/OpenDecisions python3 scripts/calibration_experiments.py \
        --report outputs/jeff_eval/<run>/checkpoint-1500/report.json [--extra-preds <dir> ...] [--out <file>.json]

Yes/no and score questions keep the report's val temperatures; only the choice temperature changes. Every variant
is fitted by NLL on a calibration pool that never contains OpenDecisions; pools containing JevBench public are marked,
and their JevBench numbers are not clean. Variants:

  global          one choice T for the pool
  by_options      one T per option-count bucket (2, 3-4, 5-9, 10+)
  by_length       one T per input-length tercile of the pool
  adaptive        log T = a + b * normalized entropy + c * log(length) + d * log(options), per question
  by_confidence   log T = a + b * top probability (at T = 1)

Pools: val (all choice), val tier=hard, val_hard, decider held-out, knowledge (MMLU, MMLU-Pro, ARC, WinoGrande, SciQ),
JevBench public hard, and the unused remainders predicted separately (--extra-preds: <name>.shard*.jsonl files, e.g.
the decider held-out rows outside the 7,800 sample).
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

REPO = Path(__file__).resolve().parents[1]
OD_DIR = Path(os.environ.get("OPENDECISIONS_DIR", REPO / "data/OpenDecisions"))
KNOWLEDGE = ["mmlu", "mmlu_pro", "arc_challenge", "winogrande", "sciq", "boolq"]


def jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def load_preds(pred_dir):
    sets = defaultdict(list)
    for f in sorted(glob.glob(f"{pred_dir}/*.shard*.jsonl")):
        sets[Path(f).name.split(".shard")[0]] += jsonl(f)
    return sets


def lengths() -> dict:
    """Input length in characters per item id: state + question + options."""
    out = {}
    D = REPO / "data/jeff_swift"
    for f in [D / "val.jsonl", D / "val_hard.jsonl", *sorted((D / "eval").glob("*.jsonl")),
              *sorted((D / "extra").glob("*.jsonl"))]:
        if not f.exists():
            continue
        for r in jsonl(f):
            if "questions" in r:
                q = r["questions"][0]
                out[r["id"]] = len(str(r["state"])) + len(q["question"]) + sum(len(o) for o in q["options"])
            else:
                out[r["id"]] = len(json.dumps(r["state"], ensure_ascii=False)) + len(json.dumps(r["question"], ensure_ascii=False))
    return out


def gold_vec(r):
    g = r["gold"]
    return [float(i == g) for i in range(len(r["probs"]))] if isinstance(g, int) else g


def prep(rows, served, L):
    """Choice rows with gold -> per-row logits z (served T undone) and features."""
    out = []
    for r in rows:
        if r["kind"] != "choice" or r.get("gold") is None:
            continue
        z = np.array([served["choice"] * math.log(max(p, 1e-30)) for p in r["probs"]])
        p1 = np.exp(z - z.max()); p1 /= p1.sum()
        k = len(z)
        H = float(-(p1 * np.log(np.clip(p1, 1e-30, 1))).sum() / math.log(k))
        out.append({"id": r["id"], "z": z, "g": np.array(gold_vec(r)), "k": k, "H": H, "conf": float(p1.max()),
                    "len": L.get(r["id"], 1000)})
    return out


_PADDED = {}


def _padded(rows):
    """Rows as padded matrices (cached): logits Z (-inf padding) and targets G."""
    key = id(rows)
    if key not in _PADDED:
        k = max(r["k"] for r in rows)
        Z = np.full((len(rows), k), -np.inf); G = np.zeros((len(rows), k))
        for i, r in enumerate(rows):
            Z[i, :r["k"]] = r["z"]; G[i, :r["k"]] = r["g"]
        _PADDED[key] = (rows, Z, G)
    return _PADDED[key][1:]


def nll(rows, temps):
    Z, G = _padded(rows)
    Zt = Z / np.asarray(temps, dtype=float)[:, None]
    m = Zt.max(1, keepdims=True)
    logp = Zt - m - np.log(np.exp(Zt - m).sum(1, keepdims=True))
    return float(-(np.where(G > 0, G * logp, 0.0)).sum() / len(rows))


def fit_scalar(rows):
    return float(minimize_scalar(lambda lt: nll(rows, [math.exp(lt)] * len(rows)), bounds=(-1.5, 1.5), method="bounded").x)


def bucket_options(r):
    k = r["k"]
    return "2" if k == 2 else "3-4" if k <= 4 else "5-9" if k <= 9 else "10+"


def make_bucketed(pool, key, min_items=30):
    glob_t = math.exp(fit_scalar(pool))
    by = defaultdict(list)
    for r in pool:
        by[key(r)].append(r)
    temps = {b: (math.exp(fit_scalar(v)) if len(v) >= min_items else glob_t) for b, v in by.items()}
    return lambda r: temps.get(key(r), glob_t), {"global": glob_t, **temps}


def make_parametric(pool, feats):
    X = np.array([feats(r) for r in pool])
    def loss(w):
        return nll(pool, list(np.exp(np.clip(X @ w, -2, 2))))
    w0 = np.zeros(X.shape[1]); w0[0] = fit_scalar(pool)
    w = minimize(loss, w0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-6}).x
    return (lambda r: float(math.exp(np.clip(np.array(feats(r)) @ w, -2, 2)))), [round(float(v), 4) for v in w]


def score_jev(name, rows, served, val_t, choice_temp, scorer, tasks):
    preds = []
    for r in rows:
        t = choice_temp(r) if r["kind"] == "choice" else val_t[r["kind"]]
        z = np.array([served[r["kind"]] * math.log(max(p, 1e-30)) for p in r["probs"]]) / t
        p = np.exp(z - z.max()); p /= p.sum()
        probs = {"no": float(p[0]), "yes": float(p[1])} if r["kind"] == "noul" else dict(zip(r["keys"], map(float, p)))
        preds.append({"id": r["id"], "probs": probs})
    s = scorer.score(tasks, preds)
    return {"capability": s["capability"], "intelligence": s["intelligence"], "calibration": s["calibration"],
            "choice_calibration": s["calibration_per_type"]["choice"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", required=True)
    ap.add_argument("--extra-preds", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    report = json.load(open(a.report))
    served, val_t = report["served_temperatures"], report["temperatures"]["val_temperature"]
    sets = load_preds(Path(a.report).parent / "preds")
    for d in a.extra_preds:
        for k, v in load_preds(d).items():
            sets["extra_" + k] += v
    L = lengths()
    spec = importlib.util.spec_from_file_location("od_score", OD_DIR / "score.py")
    scorer = importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
    od_tasks = jsonl(OD_DIR / "opendecisions.jsonl")
    jb_tasks = jsonl(REPO / "data/jeff_swift/eval/jevbench_public.jsonl")
    od_rows, jb_rows = sets["opendecisions"], sets["jevbench_public"]
    od_feat = {r["id"]: r for r in prep(od_rows, served, L)}
    jb_feat = {r["id"]: r for r in prep(jb_rows, served, L)}
    feat_of = {**od_feat, **jb_feat}

    tiers = {r["id"]: r.get("tier") for r in jsonl(REPO / "data/val/DecisionBank-heldout/val.jsonl")}
    jb_tier = {r["id"]: r.get("tier") for r in jb_tasks}
    P = lambda rows: prep(rows, served, L)
    pools = {
        "val": P(sets["val"]),
        "val tier=hard": P([r for r in sets["val"] if tiers.get(r["id"]) == "hard"]),
        "val_hard (3,000 set)": P(sets.get("val_hard", [])),
        "decider held-out (7,800 sample)": P(sets["decider_heldout"]),
        "knowledge sets": P([r for n in KNOWLEDGE for r in sets.get(n, [])]),
        "val tier=hard + decider held-out": P([r for r in sets["val"] if tiers.get(r["id"]) == "hard"] + sets["decider_heldout"]),
        "JevBench public hard [JB not clean]": P([r for r in jb_rows if jb_tier.get(r["id"]) == "hard"]),
    }
    for k in sorted(s for s in sets if s.startswith("extra_")):
        pools[k[6:] + " (unused rows)"] = P(sets[k])
    pools = {k: v for k, v in pools.items() if len(v) >= 30}

    results = []
    def run(label, pool_name, temp_fn, params):
        od = score_jev("opendecisions", od_rows, served, val_t, lambda r: temp_fn(feat_of[r["id"]]), scorer, od_tasks)
        jb = score_jev("jevbench_public", jb_rows, served, val_t, lambda r: temp_fn(feat_of[r["id"]]), scorer, jb_tasks)
        results.append({"variant": label, "pool": pool_name, "params": params, "od": od, "jb": jb})
        print(f"{label:14s} {pool_name:40s} OD {od['capability']:.2f} (C {od['calibration']:.2f}, choice C "
              f"{od['choice_calibration']:.1f})  JB {jb['capability']:.2f}  {params}", flush=True)

    run("val T", "val (report)", lambda r: val_t["choice"], {"T": round(val_t["choice"], 3)})
    for name, pool in pools.items():
        t = math.exp(fit_scalar(pool))
        run("global", name, lambda r, t=t: t, {"T": round(t, 3), "n": len(pool)})
        fn, temps = make_bucketed(pool, bucket_options)
        run("by_options", name, fn, {k: round(v, 3) for k, v in temps.items()})
        cuts = np.quantile([r["len"] for r in pool], [1 / 3, 2 / 3])
        fn, temps = make_bucketed(pool, lambda r, c=cuts: int(np.searchsorted(c, r["len"])))
        run("by_length", name, fn, {str(k): round(v, 3) for k, v in temps.items()} | {"cuts": [int(c) for c in cuts]})
        fn, w = make_parametric(pool, lambda r: [1.0, r["H"], math.log(r["len"]) - 7, math.log(r["k"]) - 1.4])
        run("adaptive", name, fn, {"w": w})
        fn, w = make_parametric(pool, lambda r: [1.0, r["conf"] - 0.9])
        run("by_confidence", name, fn, {"w": w})

    # Diagnostic only (fitted on OpenDecisions itself, not a method): the best single choice T on OD's hard tier
    od_tier = {r["id"]: r.get("tier") for r in od_tasks}
    oracle = [od_feat[i] for i in od_feat if od_tier.get(i) == "hard"]
    t = math.exp(fit_scalar(oracle))
    run("ORACLE", "OD hard choice (diagnostic, not clean)", lambda r: t, {"T": round(t, 3)})
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

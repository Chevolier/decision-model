"""Score a checkpoint's predictions on Jeff's evaluation sets, without and with per-type temperatures fitted on val.

    python scripts/score_decision_sets.py --pred-dir <dir from predict_decision_sets.py> --checkpoint <ckpt> --out <dir>

The served probabilities are p = softmax(z / T_kind) with T_kind from the checkpoint's scoring_head.json, so the
script recovers z = T_kind * log p (up to a per-question constant the softmax ignores) and scores every set three times:

  no_temperature    p = softmax(z), T = 1 for every type
  val_temperature   p = softmax(z / T_kind), one T per question type fitted on the val predictions with ms-swift's
                    temperature_calibration fit (a global T, then one relative T per type; Brier for choice and
                    yes/no, RPS for score, as at the end of training)
  hard_temperature  val_temperature, except the choice T, refitted by NLL on the val questions of tier "hard" (tiers
                    from data/val/DecisionBank-heldout/val.jsonl; 192 choice questions). The trained models are
                    overconfident on hard choice questions, and OpenDecisions scores choice calibration on its hard
                    tier only (yes/no and score over all tiers, where the val fit is the better match; fitting those
                    on hard questions too was tried and helped less).
  hard_set_temperature  the same refit on the val_hard set (scripts/make_hard_calibration.py, 1,000 hard choice
                    questions), when it was predicted. Reported for comparison: the trained models are right on about
                    95% of it, its choice T stays near 1, and it does not reproduce the gains of hard_temperature.
  decider_temperature  the same refit on decider's unused held-out rows (scripts/make_decider_calibration.py, 3,300
                    choice questions), when they were predicted. The trained models are overconfident on them as on
                    OpenDecisions' hard tier; this is the best choice temperature found (Gemma-4-31B-it seed 2: OD
                    88.00 -> 88.67 over hard_temperature).

Metrics: OpenDecisions and JevBench public with OpenDecisions' score.py (Capability, Intelligence, Calibration);
every other set accuracy, top-label ECE (10 bins), NLL and Brier; decider held-out also macro accuracy over tasks.
Summary lines: the paper's held-out decision sets (macro accuracy over TREC, CB, WANLI, SemIf authored, SemIf
perturbations and decider held-out; TypeSafe's set is not public) and the knowledge sets (mean accuracy).
Writes <out>/report.json and <out>/report.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
JEV_SETS = {"opendecisions": REPO / "data/OpenDecisions/opendecisions.jsonl",
            "jevbench_public": REPO / "data/jeff_swift/eval/jevbench_public.jsonl"}
HELDOUT = ["trec", "cb", "wanli", "semif_authored", "semif_perturbations", "decider_heldout"]
KNOWLEDGE = ["boolq", "mmlu", "mmlu_pro", "arc_challenge", "winogrande", "sciq"]
KINDS = ["noul", "choice", "score"]


def load_preds(pred_dir: Path) -> dict[str, list[dict]]:
    sets = defaultdict(list)
    for f in sorted(pred_dir.glob("*.shard*.jsonl")):
        sets[f.name.split(".shard")[0]] += [json.loads(line) for line in open(f)]
    return dict(sets)


def softmax(z, t):
    m = max(v / t for v in z)
    e = [math.exp(v / t - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def gold_dist(row):
    g = row["gold"]
    if g is None:
        return None
    if isinstance(g, list):
        return g
    return [float(i == g) for i in range(len(row["probs"]))]


def fit_temperatures(val_rows) -> dict[str, float]:
    import torch
    from swift.callbacks.temperature_calibration import TemperatureCalibrationCallback
    from swift.model.decision_head import KIND_NAMES, QUESTION_TYPES

    fit = TemperatureCalibrationCallback.__new__(TemperatureCalibrationCallback)
    fit.loss_name, fit.score_loss_name, fit.min_items = "brier", "rps", 10
    items = [{"logits": torch.tensor(r["z"]), "target": torch.tensor(gold_dist(r), dtype=torch.float32),
              "mask": torch.ones(len(r["z"]), dtype=torch.bool), "kind": QUESTION_TYPES[r["kind"]]} for r in val_rows]
    head = fit._fit_head_temperature(items)
    temps = {}
    for k in range(len(KIND_NAMES)):
        sub = [it for it in items if it["kind"] == k]
        rel = fit._fit_relative_temperature(sub, head, fit._kind_loss(k)) if len(sub) >= fit.min_items else 1.0
        temps[KIND_NAMES[k]] = head * rel
    return temps


def fit_hard_temperatures(sets, fallback: dict, min_items: int = 30, kinds=("choice",),
                          source_set: str = "val") -> tuple[dict, str]:
    """The val temperatures with the `kinds` refitted by NLL on hard-tier questions (see the module docstring)."""
    import torch
    from swift.callbacks.temperature_calibration import TemperatureCalibrationCallback

    if source_set != "val":
        rows, source = sets[source_set], source_set
    else:
        tiers = {}
        tier_file = REPO / "data/val/DecisionBank-heldout/val.jsonl"
        if tier_file.exists():
            tiers = {r["id"]: r.get("tier") for r in map(json.loads, open(tier_file))}
        rows, source = [r for r in sets.get("val", []) if tiers.get(r["id"]) == "hard"], "val tier=hard"
    temps = dict(fallback)
    for k in kinds:
        sub = [r for r in rows if r["kind"] == k]
        if len(sub) < min_items:
            continue
        items = [{"logits": torch.tensor(r["z"]), "target": torch.tensor(gold_dist(r), dtype=torch.float32),
                  "mask": torch.ones(len(r["z"]), dtype=torch.bool)} for r in sub]
        temps[k] = TemperatureCalibrationCallback._fit_temperature_nll(*TemperatureCalibrationCallback._stack_items(items))
    return temps, f"{source}, {', '.join(kinds)} ({sum(r['kind'] in kinds for r in rows)} questions)"


def generic_metrics(rows, temps, macro=False) -> dict:
    """Accuracy, ECE, NLL, Brier; with macro, also the mean accuracy over tasks (decider's held-out tasks)."""
    conf, correct, nll, brier, by_task = [], [], [], [], defaultdict(list)
    for r in rows:
        p = softmax(r["z"], temps[r["kind"]])
        g = gold_dist(r)
        gi = max(range(len(g)), key=g.__getitem__)
        top = max(range(len(p)), key=p.__getitem__)
        conf.append(p[top]); correct.append(top == gi); by_task[r["task"]].append(top == gi)
        nll.append(-sum(gv * math.log(max(pv, 1e-12)) for gv, pv in zip(g, p) if gv > 0))
        brier.append(sum((pv - gv) ** 2 for pv, gv in zip(p, g)))
    bins = defaultdict(list)
    for c, ok in zip(conf, correct):
        bins[min(int(c * 10), 9)].append((c, ok))
    ece = sum(len(b) * abs(sum(c for c, _ in b) / len(b) - sum(ok for _, ok in b) / len(b)) for b in bins.values()) / len(conf)
    mean = lambda v: sum(v) / len(v)
    out = {"n": len(rows), "accuracy": mean(correct), "ece": ece, "nll": mean(nll), "brier": mean(brier)}
    if macro and len(by_task) > 1:
        out["macro_accuracy"] = mean([mean(v) for v in by_task.values()])
        out["tasks"] = len(by_task)
    return out


def jev_metrics(name, rows, temps, scorer) -> dict:
    tasks = [json.loads(line) for line in open(JEV_SETS[name])]
    preds = []
    for r in rows:
        p = softmax(r["z"], temps[r["kind"]])
        probs = {"no": p[0], "yes": p[1]} if r["kind"] == "noul" else dict(zip(r["keys"], p))
        preds.append({"id": r["id"], "probs": probs})
    s = scorer.score(tasks, preds)
    keep = ("capability", "intelligence", "calibration", "competence_per_type", "calibration_per_type",
            "accuracy_per_type", "items", "predicted", "calibration_items_tvd")
    return {k: s[k] for k in keep if k in s}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--checkpoint", default=None,
                    help="the checkpoint the predictions came from (scoring_head.json); omit for a zero-shot model (T = 1)")
    ap.add_argument("--served-from", default=None,
                    help="an earlier report.json of the same predictions: take the served temperatures from it "
                         "instead of --checkpoint (for rescoring when the checkpoint is elsewhere)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-set", default="val")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("od_score", REPO / "data/OpenDecisions/score.py")
    scorer = importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)

    if a.served_from:
        served = json.load(open(a.served_from))["served_temperatures"]
    elif a.checkpoint:
        meta = json.load(open(Path(a.checkpoint) / "scoring_head.json"))
        served = {k: float(meta.get("head_temperature", 1.0)) * float(meta["temperatures"][k]) for k in KINDS}
    else:
        served = {k: 1.0 for k in KINDS}
    sets = load_preds(Path(a.pred_dir))
    for rows in sets.values():
        for r in rows:
            r["z"] = [served[r["kind"]] * math.log(max(p, 1e-30)) for p in r["probs"]]

    val_t = fit_temperatures(sets[a.val_set])
    hard_t, hard_source = fit_hard_temperatures(sets, val_t)
    cases = {"no_temperature": {k: 1.0 for k in KINDS}, "val_temperature": val_t, "hard_temperature": hard_t}
    if "val_hard" in sets:
        cases["hard_set_temperature"], hard_set_source = fit_hard_temperatures(sets, val_t, source_set="val_hard")
    if "decider_heldout_rest" in sets:
        cases["decider_temperature"], decider_source = fit_hard_temperatures(sets, val_t, source_set="decider_heldout_rest")
    ckpt = json.load(open(a.served_from))["checkpoint"] if a.served_from else \
        str(Path(a.checkpoint).resolve()) if a.checkpoint else "zero-shot"
    report = {"checkpoint": ckpt, "served_temperatures": served,
              "temperatures": cases, "hard_temperature_source": hard_source, "sets": {}}
    if "val_hard" in sets:
        report["hard_set_temperature_source"] = hard_set_source
    if "decider_heldout_rest" in sets:
        report["decider_temperature_source"] = decider_source
    for case, temps in cases.items():
        res = {}
        for name, rows in sorted(sets.items()):
            res[name] = jev_metrics(name, rows, temps, scorer) if name in JEV_SETS else \
                generic_metrics(rows, temps, macro=name == "decider_heldout")
        acc = lambda n: res[n].get("macro_accuracy", res[n]["accuracy"])
        res["summary"] = {
            "opendecisions_capability": res.get("opendecisions", {}).get("capability"),
            "jevbench_public_capability": res.get("jevbench_public", {}).get("capability"),
            "heldout_decision_macro_accuracy": sum(acc(n) for n in HELDOUT if n in res) / max(1, sum(n in res for n in HELDOUT)),
            "heldout_decision_mean_ece": sum(res[n]["ece"] for n in HELDOUT if n in res) / max(1, sum(n in res for n in HELDOUT)),
            "knowledge_mean_accuracy": sum(res[n]["accuracy"] for n in KNOWLEDGE if n in res) / max(1, sum(n in res for n in KNOWLEDGE)),
            "val_accuracy": res[a.val_set]["accuracy"], "val_ece": res[a.val_set]["ece"], "val_nll": res[a.val_set]["nll"],
        }
        report["sets"][case] = res

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    names = list(cases)
    lines = [f"# {report['checkpoint']}", "", "Temperatures: " + "; ".join(
        f"{c}: " + ", ".join(f"{k} {v:.3f}" for k, v in t.items()) for c, t in cases.items()),
        f"hard_temperature fitted on {hard_source}", "",
        "| Set | Metric | " + " | ".join(n.replace("_", " ") for n in names) + " |", "|---|---|" + "---:|" * len(names)]
    f = lambda v: "–" if v is None else f"{v:.4f}" if abs(v) < 2 else f"{v:.2f}"
    for k in report["sets"]["no_temperature"]["summary"]:
        lines.append(f"| summary | {k} | " + " | ".join(f(report["sets"][n]["summary"][k]) for n in names) + " |")
    for name in sorted(sets):
        keys = ("capability", "intelligence", "calibration", "calibration_items_tvd") if name in JEV_SETS else \
               ("macro_accuracy", "accuracy", "ece", "nll", "brier")
        for k in keys:
            if report["sets"]["no_temperature"][name].get(k) is not None:
                lines.append(f"| {name} | {k} | " + " | ".join(f"{report['sets'][n][name][k]:.4f}" for n in names) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

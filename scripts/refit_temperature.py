"""Refit a trained decision checkpoint's temperatures from its decider_val predictions, without retraining.

    swift infer --model ... --model_type generic_decision --adapters <ckpt> --external_plugins scripts/swift_decider_plugin.py \
        --val_dataset decider_val --metric acc --result_path val_predictions.jsonl
    python scripts/refit_temperature.py --predictions val_predictions.jsonl --checkpoint <ckpt> --score-loss rps \
        --out <ckpt>-rps

The served probabilities are p = softmax(z / T_kind), so z = T_kind * log p up to a per-question constant, which the
option softmax ignores. The script recovers z for every question, then runs ms-swift's temperature_calibration fit:
a global temperature by --loss, then one relative temperature per kind, the score kind by --score-loss. It prints the
2-fold cross-validated metrics of the served and the refitted temperatures. With --out it writes a copy of the
checkpoint (symlinks) whose scoring_head.json holds the refitted temperatures.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path


def load_items(path: str, served: dict[str, float]):
    import torch
    from swift.model.decision_head import QUESTION_TYPES
    items = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        row = json.loads(line)
        response = row["response"]
        response = ast.literal_eval(response) if isinstance(response, str) else response
        probs, target, kind = response[0]["probs"], row["target_probs"][0], row["kinds"][0]
        z = [served[kind] * math.log(max(p, 1e-30)) for p in probs]
        items.append({"logits": torch.tensor(z), "target": torch.tensor(target, dtype=torch.float32),
                      "mask": torch.ones(len(z), dtype=torch.bool), "kind": QUESTION_TYPES[kind], "record_id": i})
    return items


def served_metrics(items, served: dict[str, float]) -> dict[str, float]:
    """Accuracy, ECE, Brier, NLL and the score metrics at the served temperatures (the same set they were fitted on)."""
    import torch
    from swift.callbacks import temperature_calibration as tc
    from swift.model.decision_head import KIND_NAMES, QUESTION_TYPES
    conf, correct, brier, nll, nrps, ev = [], [], [], [], [], []
    for it in items:
        t = served[KIND_NAMES[it["kind"]]]
        row = (it["logits"][None], it["target"][None], it["mask"][None])
        p = tc._masked_softmax(row[0] / t, row[2])
        conf.append(float(p.max())); correct.append(int(p.argmax()) == int(it["target"].argmax()))
        brier.append(tc._brier_score(p, row[1], row[2])); nll.append(tc._nll_score(*row, t))
        if it["kind"] == QUESTION_TYPES["score"]:
            nrps.append(tc._rps_score(p, row[1], row[2])); ev.append(tc._expected_level_error(p, row[1], row[2]))
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    return {"accuracy": mean(correct), "ece": tc._ece_score(conf, correct), "brier": mean(brier), "nll": mean(nll),
            "score_nrps": mean(nrps), "score_ev_nmae": mean(ev)}


def main() -> None:
    from swift.callbacks.temperature_calibration import TemperatureCalibrationCallback
    from swift.model.decision_head import KIND_NAMES

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="swift infer --val_dataset decider_val --result_path output")
    ap.add_argument("--checkpoint", required=True, help="the checkpoint the predictions came from")
    ap.add_argument("--loss", default="brier", choices=["brier", "nll"], help="global and choice/noul objective")
    ap.add_argument("--score-loss", default="rps", choices=["brier", "nll", "rps"], help="the score kind's objective")
    ap.add_argument("--out", default=None, help="write the refitted checkpoint here")
    a = ap.parse_args()

    meta = json.load(open(Path(a.checkpoint) / "scoring_head.json"))
    head_t = float(meta["head_temperature"])
    served = {k: head_t * float(meta["temperatures"][k]) for k in KIND_NAMES}
    items = load_items(a.predictions, served)

    fit = TemperatureCalibrationCallback.__new__(TemperatureCalibrationCallback)   # the fitting code, no trainer
    fit.loss_name, fit.score_loss_name, fit.min_items = a.loss, a.score_loss, 10

    def report(name, m, temps):
        print(f"{name:34s} T: " + ", ".join(f"{k} {v:.3f}" for k, v in temps.items()))
        print(f"{'':34s} " + ", ".join(f"{k} {v:.4f}" for k, v in m.items()))

    by_kind = {k: [it for it in items if it["kind"] == k] for k in range(len(KIND_NAMES))}
    print(f"{len(items)} questions: " + ", ".join(f"{KIND_NAMES[k]} {len(v)}" for k, v in by_kind.items()))
    report("served (fitted on all of val)", served_metrics(items, served), served)
    new_head = fit._fit_head_temperature(items)
    rel = {k: (fit._fit_relative_temperature(v, new_head, fit._kind_loss(k)) if len(v) >= fit.min_items else 1.0)
           for k, v in by_kind.items()}
    report(f"refit, loss {a.loss}, score {a.score_loss} (2-fold)", fit._cross_validated_metrics(items, new_head, rel),
           {KIND_NAMES[k]: new_head * rel[k] for k in rel})

    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for f in Path(a.checkpoint).iterdir():
            if f.name != "scoring_head.json" and not (out / f.name).exists():
                os.symlink(f.resolve(), out / f.name)
        # The fit ran on the recovered z, so the new temperatures replace the served ones.
        meta["head_temperature"] = new_head
        meta["temperatures"] = {KIND_NAMES[k]: rel[k] for k in rel}
        meta["refit"] = {"from": str(Path(a.checkpoint).resolve()), "loss": a.loss, "score_loss": a.score_loss}
        json.dump(meta, open(out / "scoring_head.json", "w"), indent=2)
        print(f"wrote {out}/scoring_head.json")


if __name__ == "__main__":
    main()

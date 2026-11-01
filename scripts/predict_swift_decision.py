"""OpenDecisions predictions from an ms-swift decision model (generic_decision, letter readout), in score.py's format.

    python scripts/predict_swift_decision.py --model /path/to/Qwen3.5-9B --adapters checkpoints/.../checkpoint-400 \
        --data data/OpenDecisions/opendecisions.jsonl --out predictions.jsonl
    python scripts/predict_swift_decision.py --model /path/to/Qwen3.5-9B --data ... --out ...     # zero-shot

Each item becomes a decision record with decider's Jev mapping (decision_records/swift_records.py: choice options
"name: description", noul "no: ..." / "yes: ...", score "i: description"), goes through ms-swift's
GenericDecisionPreprocessor and TransformersEngine (the same template and head as training: options lettered A..Z,
the letter logits read at "[decision]:", the trained bias and the fitted per-kind temperatures from
scoring_head.json), and the per-option probabilities are written as {"id", "probs"}.

--export PATH also writes the records, so `swift infer --external_plugins scripts/swift_decider_plugin.py
--val_dataset opendecisions --metric acc` can score the same items.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "decider"))

from decision_records.swift_records import jev_item_to_record  # noqa: E402


def to_prediction(item_id: str, kind: str, keys: list[str], probs: list[float]) -> dict:
    total = sum(probs) or 1.0
    probs = [p / total for p in probs]
    if kind == "noul":                                    # options are [false, true]
        return {"id": item_id, "probs": {"yes": probs[1], "no": probs[0]}}
    return {"id": item_id, "probs": dict(zip(keys, probs))}


def main() -> None:
    import torch
    from swift.dataset.preprocessor.decision import GenericDecisionPreprocessor
    from swift.infer_engine import RequestConfig, TransformersEngine

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the base model")
    ap.add_argument("--adapters", default=None, help="a checkpoint from swift sft (LoRA + scoring_head)")
    ap.add_argument("--data", required=True, help="opendecisions.jsonl (or a shard of it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--export", default=None, help="also write the decision records here")
    ap.add_argument("--template", default=None,
                    help="ms-swift template type, e.g. generic_decision_chat (default: the model type's, generic_decision)")
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()][:a.limit]
    converted = [(item, *jev_item_to_record(item)) for item in items]
    if a.export:
        with open(a.export, "w", encoding="utf-8") as f:
            for _, record, _ in converted:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    preprocessor = GenericDecisionPreprocessor()
    rows = []
    for item, record, keys in converted:
        (row, ) = preprocessor.preprocess(record)        # one question per item -> one row
        row.pop("target_probs", None)
        rows.append(row)

    engine = TransformersEngine(a.model, model_type="generic_decision", task_type="decision",
                                adapters=[a.adapters] if a.adapters else None, torch_dtype=torch.bfloat16,
                                max_batch_size=a.batch_size, template_type=a.template)
    responses = engine.infer(rows, RequestConfig(), use_tqdm=True)

    with open(a.out, "w", encoding="utf-8") as out:
        for (item, record, keys), response in zip(converted, responses):
            (decision, ) = response.choices[0].message.content
            prediction = to_prediction(item["id"], record["questions"][0]["kind"], keys, decision["probs"])
            out.write(json.dumps(prediction) + "\n")
    print(f"wrote {len(converted)} predictions to {a.out}")


if __name__ == "__main__":
    main()

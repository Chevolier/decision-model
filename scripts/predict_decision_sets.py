"""Predict several decision sets with one model load: per-option probabilities for every question.

    python scripts/predict_decision_sets.py --model /path/to/base --adapters <checkpoint> --template generic_decision_chat \
        --sets data/jeff_swift/val.jsonl data/jeff_swift/eval/*.jsonl --out-dir preds --shard 0 --num-shards 8

A set file holds decision records ({"state", "questions": [one question]}) or Jev items (OpenDecisions format,
converted with `jev_item_to_record`). Shard i of n takes every n-th row. For each set this writes
<out-dir>/<set>.shard<i>.jsonl with {"id", "task", "kind", "keys", "gold", "probs"}: `keys` name the options
(Jev labels, "false"/"true" for noul, or option indices for records), `gold` is the record's gold (an index or a
distribution, absent when unknown), and `probs` are the served probabilities (trained bias and the checkpoint's
temperatures from scoring_head.json).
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


def to_record(row: dict) -> tuple[dict, list[str]]:
    if "questions" in row:
        if len(row["questions"]) != 1:
            raise ValueError(f"{row.get('id')}: one question per record expected")
        return row, [str(i) for i in range(len(row["questions"][0]["options"]))]
    return jev_item_to_record(row)


def main() -> None:
    import torch
    from swift.dataset.preprocessor.decision import GenericDecisionPreprocessor
    from swift.infer_engine import RequestConfig, TransformersEngine

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapters", default=None)
    ap.add_argument("--template", default=None)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()

    engine = TransformersEngine(a.model, model_type="generic_decision", task_type="decision",
                                adapters=[a.adapters] if a.adapters else None, torch_dtype=torch.bfloat16,
                                max_batch_size=a.batch_size, template_type=a.template)
    preprocessor = GenericDecisionPreprocessor()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in a.sets:
        name = Path(path).stem
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()][a.shard::a.num_shards]
        converted, inputs = [], []
        for row in rows:
            record, keys = to_record(row)
            (inp, ) = preprocessor.preprocess(record)
            inp.pop("target_probs", None)
            converted.append((row, record, keys))
            inputs.append(inp)
        responses = engine.infer(inputs, RequestConfig(), use_tqdm=False) if inputs else []
        with open(out_dir / f"{name}.shard{a.shard}.jsonl", "w", encoding="utf-8") as out:
            for (row, record, keys), response in zip(converted, responses):
                (decision, ) = response.choices[0].message.content
                q = record["questions"][0]
                out.write(json.dumps({"id": row["id"], "task": record.get("task", ""), "kind": q["kind"], "keys": keys,
                                      "gold": q.get("gold"), "probs": [float(p) for p in decision["probs"]]}) + "\n")
        print(f"{name}: {len(converted)} predictions", flush=True)


if __name__ == "__main__":
    main()

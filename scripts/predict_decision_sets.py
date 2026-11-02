"""Predict several decision sets with one model load: per-option probabilities for every question.

    python scripts/predict_decision_sets.py --model /path/to/base --adapters <checkpoint> --template generic_decision_chat \
        --sets data/jeff_swift/val.jsonl data/jeff_swift/eval/*.jsonl --out-dir preds --shard 0 --num-shards 8

A set file holds decision records ({"state", "questions": [one question]}) or Jev items (OpenDecisions format,
converted with `jev_item_to_record`). Shard i of n takes every n-th row. For each set this writes
<out-dir>/<set>.shard<i>.jsonl with {"id", "task", "kind", "keys", "gold", "probs"}: `keys` name the options
(Jev labels, "false"/"true" for noul, or option indices for records), `gold` is the record's gold (an index or a
distribution, absent when unknown), and `probs` are the served probabilities (trained bias and the checkpoint's
temperatures from scoring_head.json).

With a 16-slot head (SWIFT_DECISION_HEAD=letter16, set by eval_decision_suite.sh from the adapter) a choice question
with more than 16 options is answered as Jeff does: the options are split into groups of at most 16, as equal in size
as possible (17 -> 9 + 8), each group is answered, then one final question over the group winners; option i in group
g gets P_final(g's winner) * P_group(i).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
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


def split_groups(n: int, size: int) -> list[list[int]]:
    """Indices 0..n-1 in consecutive groups of at most `size`, as equal in size as possible (17 -> 9 + 8)."""
    count = -(-n // size)
    bounds = [round(i * n / count) for i in range(count + 1)]
    return [list(range(bounds[i], bounds[i + 1])) for i in range(count)]


def subset_input(inp: dict, idx: list[int]) -> dict:
    """A preprocessed request restricted to the options idx (in that order)."""
    sub = copy.deepcopy(inp)
    sub["options"] = [[inp["options"][0][i] for i in idx]]
    return sub


def infer_wide(engine, request_config, inputs: list[dict], max_options: int | None) -> list[list[float]]:
    """Per-option probabilities for every input; inputs with more than max_options options are answered in groups."""
    def probs_of(responses):
        return [[float(p) for p in r.choices[0].message.content[0]["probs"]] for r in responses]
    if not max_options:
        return probs_of(engine.infer(inputs, request_config, use_tqdm=False)) if inputs else []
    plan, first = [], []                     # plan[i]: None (direct) or the groups of input i
    for inp in inputs:
        n = len(inp["options"][0])
        if n <= max_options:
            plan.append(None); first.append(inp)
        else:
            groups = split_groups(n, max_options)
            plan.append(groups); first += [subset_input(inp, g) for g in groups]
    out1 = probs_of(engine.infer(first, request_config, use_tqdm=False)) if first else []
    pos, finals, staged = 0, [], []
    for inp, groups in zip(inputs, plan):
        if groups is None:
            staged.append(("direct", out1[pos])); pos += 1
            continue
        inner = out1[pos:pos + len(groups)]; pos += len(groups)
        winners = [g[max(range(len(g)), key=p.__getitem__)] for g, p in zip(groups, inner)]
        finals.append(subset_input(inp, winners))
        staged.append(("wide", groups, inner))
    out2 = probs_of(engine.infer(finals, request_config, use_tqdm=False)) if finals else []
    result, k = [], 0
    for st in staged:
        if st[0] == "direct":
            result.append(st[1]); continue
        _, groups, inner = st
        final = out2[k]; k += 1
        probs = [0.0] * sum(len(g) for g in groups)
        for gi, (g, p) in enumerate(zip(groups, inner)):
            for j, i in enumerate(g):
                probs[i] = final[gi] * p[j]
        result.append(probs)
    return result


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
    max_options = 16 if os.environ.get("SWIFT_DECISION_HEAD", "letter") == "letter16" else None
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
        all_probs = infer_wide(engine, RequestConfig(), inputs, max_options)
        with open(out_dir / f"{name}.shard{a.shard}.jsonl", "w", encoding="utf-8") as out:
            for (row, record, keys), probs in zip(converted, all_probs):
                q = record["questions"][0]
                out.write(json.dumps({"id": row["id"], "task": record.get("task", ""), "kind": q["kind"], "keys": keys,
                                      "gold": q.get("gold"), "probs": probs}) + "\n")
        print(f"{name}: {len(converted)} predictions", flush=True)


if __name__ == "__main__":
    main()

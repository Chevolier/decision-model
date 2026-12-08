"""Predict every evaluation set with a released strands-decider model, in predict_decision_sets.py's format, so that
scripts/score_decision_sets.py scores it like our checkpoints.

    python scripts/predict_strands_decider_sets.py --checkpoint /path/to/strands-decider-2B-qwen3.5-v1-2610 \
        --sets data/jeff_swift/val.jsonl data/jeff_swift/eval/*.jsonl --out-dir <dir>/preds [--shard 0 --num-shards 8]

Needs the strands-decider package (github.com/strands-labs/strands-decider). Each question is one SystemOneRequest
answered by the package's own engine: their prompt, pointer head and fitted temperature. The question is built as
close to its source as possible:

- OpenDecisions and JevBench public: the Jev item itself.
- Sets built from DecisionBank-format rows (val, val_hard, WANLI, the SemIf sets): the same Jev item that
  scripts/jeff_to_swift.py renders for our models (bank_row_to_item).
- decider and knowledge records (TREC, CB, decider held-out, BoolQ, MMLU, ...): choice options become criteria
  named by their text when every option is at most 60 characters, else "A", "B", ... with the text as description;
  yes/no keeps its "no" / "yes" descriptions.

The output rows carry the record's gold and our option order. A question the engine refuses (a score question with
more than 10 levels) gets uniform probabilities, which counts as a wrong, maximally unsure answer; refusals are
listed in <out-dir>/../errors/<set>.shard<i>.jsonl.
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "decider"))
sys.path.insert(0, str(REPO / "scripts"))

E = REPO / "data" / "eval"
BANK_SOURCES = {
    "val": [REPO / "data/val/DecisionBank-heldout/val.jsonl"],
    "val_hard": [REPO / "data/val/DecisionBank-hard/val_hard.jsonl"],
    "wanli": [E / "heldout_decision/wanli/wanli256.jsonl"],
    "semif_authored": [E / "heldout_decision/semif_authored/authored144.jsonl"],
    "semif_perturbations": [E / "heldout_decision/semif_perturbations/perturbations108.jsonl"],
}
JEV_SETS = {"opendecisions", "jevbench_public"}


def jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def record_item(rec: dict) -> tuple[dict, list[str]]:
    """A decider / knowledge record -> (Jev item, option names in the record's option order)."""
    q = rec["questions"][0]
    opts = [str(o) for o in q["options"]]
    if q["kind"] == "noul":
        desc = [re.sub(r"^\s*(no|yes|false|true)\s*:\s*", "", o, flags=re.I) for o in opts]
        desc = [None if d.strip().lower() in {"no", "yes", "false", "true", ""} else d for d in desc]
        return {"type": "noul", "instructions": q["question"], "criteria": {"false": desc[0], "true": desc[1]}}, ["false", "true"]
    if q["kind"] == "score":
        return {"type": "score", "instructions": q["question"],
                "criteria": [re.sub(r"^\s*\d+\s*:\s*", "", o) for o in opts]}, [str(i) for i in range(len(opts))]
    if all(len(o) <= 60 for o in opts) and len(set(opts)) == len(opts):
        return {"type": "choice", "instructions": q["question"], "criteria": {o: None for o in opts}}, opts
    names = [chr(65 + i) if i < 26 else f"option_{i + 1}" for i in range(len(opts))]
    return {"type": "choice", "instructions": q["question"], "criteria": dict(zip(names, opts))}, names


def questions_of(set_path: Path):
    """(id, task, kind, gold, Jev state, Jev question, names in our option order) for every question of a set."""
    from decision_records.swift_records import jev_item_to_record
    name = set_path.stem
    records = jsonl(set_path)
    if name in JEV_SETS:
        for item in records:
            rec, keys = jev_item_to_record(item)
            q = rec["questions"][0]
            yield item["id"], rec.get("task", ""), q["kind"], q.get("gold"), item["state"], item["question"], keys
        return
    if name in BANK_SOURCES:
        from jeff_to_swift import bank_row_to_item
        items = {}
        for src in BANK_SOURCES[name]:
            for row in jsonl(src):
                converted = bank_row_to_item(row, None)
                if converted is not None:
                    items[row["id"]] = converted[0]
        for rec in records:
            item = items[rec["id"]]
            _, keys = jev_item_to_record(item)
            q = rec["questions"][0]
            yield rec["id"], rec.get("task", ""), q["kind"], q.get("gold"), item["state"], item["question"], keys
        return
    for rec in records:
        question, keys = record_item(rec)
        q = rec["questions"][0]
        yield rec["id"], rec.get("task", ""), q["kind"], q.get("gold"), rec["state"], question, keys


def main():
    from strands_decider.infer import load_engine
    from strands_decider.schema import SystemOneRequest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    engine = load_engine(a.checkpoint, device=a.device)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for path in map(Path, a.sets):
        rows = list(questions_of(path))[a.shard::a.num_shards]
        errors = []
        with open(out_dir / f"{path.stem}.shard{a.shard}.jsonl", "w", encoding="utf-8") as out:
            for qid, task, kind, gold, state, question, keys in rows:
                try:
                    ans = engine.evaluate(SystemOneRequest(state=state, questions={"q": question})).answers["q"]
                    if kind == "noul":
                        probs = [1.0 - float(ans.noul), float(ans.noul)]
                    else:
                        by_name = {str(k): float(v) for k, v in ans.probabilities.items()}
                        probs = [by_name[str(k)] for k in keys]
                        s = sum(probs); probs = [p / s for p in probs]
                except Exception as e:  # noqa: BLE001 - recorded, scored as a uniform answer
                    errors.append({"id": qid, "error": f"{type(e).__name__}: {e}"[:300]})
                    probs = [1.0 / len(keys)] * len(keys)
                out.write(json.dumps({"id": qid, "task": task, "kind": kind, "keys": keys, "gold": gold,
                                      "probs": probs}) + "\n")
        (out_dir.parent / "errors").mkdir(exist_ok=True)
        with open(out_dir.parent / "errors" / f"{path.stem}.shard{a.shard}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(e) + "\n" for e in errors)
        print(f"{path.stem}: {len(rows)} predictions, {len(errors)} refused", flush=True)


if __name__ == "__main__":
    main()

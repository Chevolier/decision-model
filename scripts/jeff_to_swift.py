"""Convert Jeff's data (docs/data.md) into ms-swift decision records, and every evaluation set into records.

    python scripts/jeff_to_swift.py --out data/jeff_swift

Writes
  train.jsonl          DecisionBank-260k, soft targets (`gold` is the row's target distribution, or one-hot on `label`
                       where it has none); choice options shuffled once (seed 0), noul false first, score lowest first
  val.jsonl            the 3,884-row stand-in validation set, the same conversion without shuffling
  val_hard.jsonl       the hard-tier calibration set (scripts/make_hard_calibration.py), if it has been built
  eval/<set>.jsonl     records for the record-format sets, Jev items for OpenDecisions and JevBench (scored by score.py)
  stats.json           counts

DecisionBank rows are rendered as Jev requests with decider's Jev mapping (`jev_item_to_record`), so training prompts
read like the OpenDecisions and JevBench prompts: choice options "name: description", noul "no: ..." / "yes: ...",
score "i: description". TREC, CB and the knowledge sets use decider's question wording for the same datasets
(decider 1.10.0, `decider/data/core.py`), which DecisionBank's decider rows were built with.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from decision_records.swift_records import POSITIVE, convert_question, jev_item_to_record  # noqa: E402

E = REPO / "data" / "eval"


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return len(rows)


def _strip_name(description: str, name: str) -> str:
    """'-3: response 1 is much better' with id '-3' -> 'response 1 is much better'. Many DecisionBank descriptions start
    with their option id, some twice ("0: 0: ..."), and the renderer writes "name: description" (score levels
    "i: description") itself."""
    pattern = re.compile(rf"^\s*{re.escape(name)}\s*:\s*", re.IGNORECASE)
    while description and (m := pattern.match(description)):
        description = description[m.end():]
    return description


def _described(description: str, *names: str):
    """None when the description only repeats the option's name ("order" / "order", "no" / "no"), so the renderer
    writes the bare name instead of "order: order"."""
    for n in names:
        description = _strip_name(description, n)
    d = (description or "").strip()
    return None if d.lower() in {n.lower() for n in names} | {""} else d


def bank_row_to_item(row: dict, rng: random.Random | None) -> tuple[dict, list[float]] | None:
    """A DecisionBank-format row (also SemIf's and WANLI's) -> (Jev item, target distribution in its option order).

    rng shuffles choice options (training); None keeps the stored order.
    """
    options, qtype = row["options"], row["qtype"] if "qtype" in row else "choice"
    target = row.get("target_distribution")
    if target is None:
        target = [float(i == row["label"]) for i in range(len(options))]
    ids = [str(o["id"]) for o in options]
    if qtype == "choice":
        if len(set(ids)) != len(ids):
            return None
        order = list(range(len(options)))
        if rng is not None:
            rng.shuffle(order)
        criteria = {ids[i]: _described(options[i]["description"], ids[i]) for i in order}
        gold = [target[i] for i in order]
    elif qtype == "noul":
        pos = [i for i, k in enumerate(ids) if k.lower() in POSITIVE]
        if len(options) != 2 or len(pos) != 1:
            return None
        t, f = pos[0], 1 - pos[0]
        criteria = {"true": _described(options[t]["description"], ids[t], "yes", "true"),
                    "false": _described(options[f]["description"], ids[f], "no", "false")}
        gold = [target[f], target[t]]
    else:
        order = list(range(len(options)))
        try:
            order.sort(key=lambda i: float(ids[i]))
        except ValueError:
            pass
        criteria = [_strip_name(options[i]["description"], ids[i]) for i in order]
        gold = [target[i] for i in order]
    state = row["state"]
    if row.get("state_is_json"):
        state = json.loads(state)
    item = {"id": row["id"], "family": row.get("family", ""), "state": state,
            "question": {"type": qtype, "instructions": row["question"], "criteria": criteria}}
    return item, gold


def bank_row_to_record(row: dict, rng: random.Random | None) -> dict | None:
    """A DecisionBank-format row -> a record with a target distribution as `gold` (see bank_row_to_item)."""
    converted = bank_row_to_item(row, rng)
    if converted is None:
        return None
    item, gold = converted
    record, _ = jev_item_to_record(item)
    record["questions"][0]["gold"] = gold
    return record


def bank_file_to_records(paths, rng):
    rows = [r for p in paths for r in jsonl(p)]
    records = [bank_row_to_record(r, rng) for r in rows]
    return [r for r in records if r is not None], len(rows)


def mcq(index, task, state, question, options, gold) -> dict:
    q = convert_question(question, [str(o).strip() for o in options], gold, random.Random(0), shuffle=False)
    return {"id": f"{task}-{index}", "task": task, "state": state.strip(), "questions": [q]}


NLI = ["entailment (text 2 follows from text 1)", "neutral", "contradiction"]


def heldout_choice_records(hd: Path) -> dict[str, list[dict]]:
    """TREC (coarse labels, 500 test questions) and CB (56 validation pairs) as decider words them; the options are
    shuffled once per row (seeded by the row index)."""
    import pyarrow.parquet as pq

    def rec(task, i, state, question, options, gold):
        q = convert_question(question, options, gold, random.Random(i))
        return {"id": f"{task}-{i}", "task": task, "state": state.strip(), "questions": [q]}

    trec = jsonl(hd / "trec" / "test.jsonl")
    names = sorted({r["label_coarse_text"] for r in trec})
    out = {"trec": [rec("trec", i, r["text"], "What type of answer is this question asking for?", names,
                        names.index(r["label_coarse_text"])) for i, r in enumerate(trec)]}
    cb2nli = {0: 0, 1: 2, 2: 1}      # super_glue cb: 0 entailment, 1 contradiction, 2 neutral -> NLI list order
    cb = [r for f in sorted((hd / "cb" / "cb").glob("validation-*.parquet")) for r in pq.read_table(f).to_pylist()]
    out["cb"] = [rec("cb", i, f"Text 1: {r['premise']}\nText 2: {r['hypothesis']}",
                     "What is the logical relation between text 1 and text 2?", NLI, cb2nli[int(r["label"])])
                 for i, r in enumerate(cb)]
    return out


def knowledge_records(name: str, rows) -> list[dict]:
    out = []
    for r in rows:
        i = r["_index"]
        if name == "boolq":
            ans = r["answer"] if isinstance(r["answer"], bool) else str(r["answer"]).lower() == "true"
            out.append(mcq(i, name, f"Passage: {r['passage'][:2000]}\nQuestion: {r['question']}",
                           "Based on the passage, what is the answer?", ["no", "yes"], int(ans)))
        elif name == "mmlu":
            out.append(mcq(i, name, r["question"][:2000], "Which option is correct?", r["choices"], int(r["answer"])))
        elif name == "mmlu_pro":
            out.append(mcq(i, name, r["question"][:2000], "Which option is correct?", r["options"], int(r["answer_index"])))
        elif name == "arc_challenge":
            labels = r["choices"]["label"]
            out.append(mcq(i, name, r["question"], "Which option correctly answers the question?", r["choices"]["text"],
                           labels.index(r["answerKey"])))
        elif name == "winogrande":
            out.append(mcq(i, name, r["sentence"], "Which option correctly fills the blank (_)?",
                           [r["option1"], r["option2"]], int(r["answer"]) - 1))
        elif name == "sciq":       # decider shuffles with hash(question), which varies per process; seed by row instead
            opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
            perm = list(range(4)); random.Random(i).shuffle(perm)
            support = f"Support: {r['support'][:1500]}\n" if r["support"] else ""
            out.append(mcq(i, name, support + f"Question: {r['question']}", "Which option correctly answers the question?",
                           [opts[k] for k in perm], perm.index(0)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "data" / "jeff_swift"))
    ap.add_argument("--train_only", action="store_true",
                    help="write only train, val (and val_hard); needs only data/train and data/val (e.g. for SageMaker)")
    a = ap.parse_args()
    out = Path(a.out)
    stats = {}

    bank = REPO / "data" / "train" / "DecisionBank" / "data" / "DecisionBank-260k"
    records, n = bank_file_to_records(sorted(bank.glob("train-*.jsonl")), random.Random(0))
    stats["train"] = {"rows": n, "records": write(out / "train.jsonl", records)}
    records, n = bank_file_to_records([REPO / "data" / "val" / "DecisionBank-heldout" / "val.jsonl"], None)
    stats["val"] = {"rows": n, "records": write(out / "val.jsonl", records)}
    hard = REPO / "data" / "val" / "DecisionBank-hard" / "val_hard.jsonl"
    if hard.exists():
        records, n = bank_file_to_records([hard], None)
        stats["val_hard"] = {"rows": n, "records": write(out / "val_hard.jsonl", records)}
    if a.train_only:
        (out / "stats.json").write_text(json.dumps(stats, indent=1))
        print(json.dumps(stats, indent=1))
        return

    ev = {}
    # Jev items, scored by OpenDecisions' score.py; JevBench needs the tier, which its file names give
    ev["opendecisions"] = jsonl(REPO / "data" / "OpenDecisions" / "opendecisions.jsonl")
    ev["jevbench_public"] = [{**r, "tier": tier} for f, tier in (("easy", "easy"), ("original", "standard"), ("hard", "hard"))
                             for r in jsonl(E / "JevBench-public" / f"{f}.jsonl")]
    # Held-out decision sets
    hd = E / "heldout_decision"
    ev["wanli"] = bank_file_to_records([hd / "wanli" / "wanli256.jsonl"], None)[0]
    ev["semif_authored"] = bank_file_to_records([hd / "semif_authored" / "authored144.jsonl"], None)[0]
    ev["semif_perturbations"] = bank_file_to_records([hd / "semif_perturbations" / "perturbations108.jsonl"], None)[0]
    ev.update(heldout_choice_records(hd))
    for name, n in (("boolq", 500), ("mmlu", 1200), ("mmlu_pro", 800), ("arc_challenge", 600), ("winogrande", 500),
                    ("sciq", 400)):
        ev[name] = knowledge_records(name, jsonl(E / "knowledge" / name / f"sample_{n}.jsonl"))
    stats["eval"] = {name: write(out / "eval" / f"{name}.jsonl", rows) for name, rows in ev.items()}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

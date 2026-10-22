"""Decision records for ms-swift's `decision` task (`--model_type generic_decision`), with a letter readout.

A record is ms-swift's unified JEV schema, one row per question after `GenericDecisionPreprocessor`'s fan-out:

    {"state": str, "questions": [{"kind": "noul" | "choice" | "score", "question": str,
                                  "options": [str, ...], "gold": int}], "task": str, "id": str}

The patched `GenericDecisionTemplate` writes every option behind a letter (`A) ...`, `B) ...`) and the patched
`JevVerbalizerHead.from_tokenizer` reads those letters, so all three kinds use a letter readout over at most 26
options. Option order conventions: noul is [negative, positive] (false first, as ms-swift's noul targets);
score levels are lowest first; choice options keep the order given here.

Two sources map onto it:
- decider's training mixture (`decider.data.Example`: a context plus questions with option strings and a gold
  index), where the kind is inferred from the options (`decider_example_to_record`);
- Jev requests such as OpenDecisions items, rendered with decider's own Jev mapping
  (`decider.systemone.render_question`) so evaluation prompts look like the training prompts (`jev_item_to_record`).
"""
from __future__ import annotations

import random
import re
from typing import Optional

MAX_OPTIONS = 26                                   # A..Z
NEGATIVE, POSITIVE = ("no", "false"), ("yes", "true")
_LEVEL = re.compile(r"^\s*(-?\d+)\s*:")


def _head(option: str) -> str:
    """"no: the request is not urgent" -> "no"."""
    return option.split(":", 1)[0].strip().lower()


def infer_kind(options: list[str]) -> str:
    """noul for a no/yes (or false/true) pair, score for ascending "i: ..." levels (decider's scale form), else choice."""
    heads = [_head(o) for o in options]
    if len(options) == 2 and (set(heads) == {"no", "yes"} or set(heads) == {"false", "true"}):
        return "noul"
    levels = [_LEVEL.match(o) for o in options]
    if len(options) >= 2 and all(levels):
        values = [int(m.group(1)) for m in levels]
        if values == sorted(values) and len(set(values)) == len(values):
            return "score"
    return "choice"


def _is_abstain(option: str) -> bool:
    from decider.prompt import is_abstain_option
    return is_abstain_option(option)


def convert_question(text: str, options: list[str], gold: int, rng: random.Random,
                     max_options: int = MAX_OPTIONS, shuffle: bool = True) -> Optional[dict]:
    """One decider question -> a record question, or None when it has no gold answer or cannot fit 26 letters."""
    if gold is None or gold < 0 or gold >= len(options):
        return None
    options = list(options)
    kind = infer_kind(options)
    if kind == "noul":
        order = [0, 1] if _head(options[0]) in NEGATIVE else [1, 0]
    elif kind == "score":
        if len(options) > max_options:
            return None
        order = list(range(len(options)))
    else:
        order = list(range(len(options)))
        if len(order) > max_options:              # keep the gold and any abstain option, as decider.prompt._select does
            forced = {gold} | {i for i, o in enumerate(options) if _is_abstain(o)}
            others = [i for i in order if i not in forced]
            order = rng.sample(others, max_options - len(forced)) + sorted(forced)
        if shuffle:
            rng.shuffle(order)
    return {"kind": kind, "question": text, "options": [options[i] for i in order], "gold": order.index(gold)}


def decider_example_to_record(example, rng: random.Random, index: int, max_options: int = MAX_OPTIONS) -> Optional[dict]:
    questions = [q for q in (convert_question(q.text, q.options, q.gold, rng, max_options) for q in example.qs) if q]
    if not questions:
        return None
    return {"id": f"{example.task}-{index}", "task": example.task, "state": example.context, "questions": questions}


def jev_item_to_record(item: dict) -> tuple[dict, list[str]]:
    """A Jev request item (OpenDecisions format) -> (record, answer keys in option order).

    Uses decider's Jev mapping: choice options "name: description", noul options "no: ..." / "yes: ..."
    (false first), score levels "i: description"; the state is serialised as decider does. The answer keys are
    the choice labels, ("false", "true") for noul, and "0".."K-1" for score.
    """
    from decider.systemone import render_question, render_state

    question = item["question"]
    rq = render_question(question)
    kind = rq["type"]
    if kind == "noul":
        keys = ["false", "true"]
    elif kind == "score":
        keys = [str(i) for i in range(len(rq["options"]))]
    else:
        keys = [str(n) for n in rq["names"]]
    record_q = {"kind": kind, "question": rq["question"], "options": list(rq["options"])}
    expected = item.get("expected")
    if expected is not None:
        if kind == "noul":
            record_q["gold"] = 1 if str(expected).lower() in POSITIVE else 0
        elif kind == "score":
            record_q["gold"] = int(expected)
        elif str(expected) in keys:
            record_q["gold"] = keys.index(str(expected))
    record = {"id": item["id"], "task": item.get("family", ""), "state": render_state(item["state"]),
              "questions": [record_q]}
    return record, keys

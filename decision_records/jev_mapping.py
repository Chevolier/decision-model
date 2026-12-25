"""Jev requests -> decider's prompt text: the state serialisation and the question/option rendering.

Copied unchanged from decider 1.10.0 (https://github.com/Mapika/decider, Apache-2.0, Copyright 2026 Mark Marosi):
`decider/systemone.py` (`render_state`, `render_question` and their helpers) and `decider/prompt.py`
(`is_abstain_option`). Every training and evaluation prompt goes through these functions, so they are part of the
model's input format: change them and trained checkpoints no longer see the prompts they were trained on.

    state      str | dict | list            JSON state is serialised compactly
    question   {"type": "choice", "instructions": ..., "criteria": {name: description | {...} | [...] | None}}  up to 255 options
               {"type": "score",  "instructions": ..., "criteria": [level 0 description, level 1 description, ...]}  2..10 levels
               {"type": "noul",   "instructions": ... (optional), "criteria": {"true": ..., "false": ...} (optional)}
    a noul question needs instructions or at least one true/false description.
"""
import json

ABSTAIN_PREFIXES = ("none of the above", "none of these", "not listed", "no suitable", "does not apply", "cannot tell")
ABSTAIN_EXACT = ("other", "unsure", "something else", "neither of these", "other / not covered")


def is_abstain_option(o):
    o = o.strip().lower()
    return o.startswith(ABSTAIN_PREFIXES) or o in ABSTAIN_EXACT


MAX_CHOICE, MAX_LEVELS = 255, 10


def _txt(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


ANNOTATE_MIN = 8


def annotate_indices(x, min_len=ANNOTATE_MIN):
    """Write each element's position into long arrays ({"_index": i, ...}).  A path such as `records[47].text` otherwise makes
    the model count 47 elements; with the index written down it is a lookup (json_k64 probe: 0.49 -> 0.57 accuracy)."""
    if isinstance(x, list):
        if len(x) >= min_len:
            return [({"_index": i, **annotate_indices(v, min_len)} if isinstance(v, dict) else {"_index": i, "value": annotate_indices(v, min_len)}) for i, v in enumerate(x)]
        return [annotate_indices(v, min_len) for v in x]
    if isinstance(x, dict):
        return {k: annotate_indices(v, min_len) for k, v in x.items()}
    return x


def render_state(state, index_arrays=True):
    if isinstance(state, str):
        return state
    return json.dumps(annotate_indices(state) if index_arrays else state, ensure_ascii=False)


def render_question(spec):
    """-> dict(question=str, options=[str], type=..., names=[...])  (names: what the answer reports for each option)"""
    t = spec.get("type", "choice"); crit = spec.get("criteria", spec.get("options"))
    raw = spec.get("instructions", spec.get("question", ""))
    if t in ("noul", "bool") and raw in (None, ""):          # the criteria carry the question (NOUL_WITHOUT_INSTRUCTIONS)
        ins = NOUL_WITHOUT_INSTRUCTIONS
        described = isinstance(crit, dict) and any(d not in (None, "") for d in (crit.get("true", crit.get(True)), crit.get("false", crit.get(False))))
        if not described and (crit is None or isinstance(crit, dict)):     # a non-map is rejected below with the criteria message
            raise ValueError("noul question without instructions: criteria must describe true or false")
    else:
        ins = _txt(raw)
    if not ins:
        raise ValueError("question without instructions")
    if t == "choice":
        if isinstance(crit, (list, tuple)):
            crit = {str(c): None for c in crit}
        if not isinstance(crit, dict) or not 2 <= len(crit) <= MAX_CHOICE:
            raise ValueError(f"choice criteria: a map of 2..{MAX_CHOICE} options")
        names = list(crit); opts = [n if crit[n] in (None, "") else f"{n}: {_txt(crit[n])}" for n in names]
    elif t == "score":
        if isinstance(crit, dict):                                   # legend form {"0": "...", "1": "..."}
            crit = [crit[k] for k in sorted(crit, key=float)]
        if not isinstance(crit, (list, tuple)) or not 2 <= len(crit) <= MAX_LEVELS:
            raise ValueError(f"score criteria: an ordered list of 2..{MAX_LEVELS} level descriptions")
        names = list(range(len(crit))); opts = [f"{i}: {_txt(c)}" for i, c in enumerate(crit)]
    elif t in ("noul", "bool"):
        if crit is not None and not isinstance(crit, dict):
            raise ValueError("noul criteria: a map of optional true/false descriptions")
        names = [False, True]; c = crit if crit is not None else {}
        f, tr = c.get("false", c.get(False)), c.get("true", c.get(True))
        opts = ["no" if f in (None, "") else f"no: {_txt(f)}", "yes" if tr in (None, "") else f"yes: {_txt(tr)}"]
    else:
        raise ValueError(f"unknown question type {t!r}")
    return dict(question=ins, options=opts, type="noul" if t == "bool" else t, names=names, legend=[_txt(c) for c in crit] if t == "score" else None,
                isolated=bool(spec.get("isolated", True)))


# A noul question may omit `instructions` (TypeSafe's OpenAPI file marks it optional).  The question id is never shown to the
# model, so the question text is this fixed sentence and the true/false descriptions, rendered as the options "no: ..." and
# "yes: ...", say what is being asked.  A request that gives instructions is rendered exactly as before.
NOUL_WITHOUT_INSTRUCTIONS = "Which answer fits the context?"


# ---- isolated levels: every Score level is judged in its own row, without its number or its neighbours

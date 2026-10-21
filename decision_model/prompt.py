"""Decision prompts for the letter readout, from Jev /v1/systemone questions.

A question is {"type": "choice" | "score" | "noul", "instructions": str, "criteria": ...}:
  choice  criteria {label: description} (or a list of labels)  -> answer keys = the labels, in the given order
  score   criteria [level description, ...] lowest first         -> answer keys "0".."K-1"
  noul    criteria {"true": description, "false": description}  -> answer keys ("true", "false"); both optional
The state is a string, a JSON object or a list (a conversation).

Prompt formats (PROMPTS):
  quyet-v1  Quyet's training prompt (Quyet-1.0-Medium): a system message, then "State / Question / type hint /
            Options" with lettered options and a closing line. This is our default.
  quyet-v2  Quyet's "diet" prompt (Quyet-1.0-Large): no system message, no closing line, compact JSON states.
  semif     SemIf's prompt (Jeff, OpenDecisions' predict_letters.py): a system message and the item as one JSON
            object {evidence, criterion, options}. Kept for comparison with published numbers.
Every prompt goes through the model's chat template with thinking disabled. The next-token logits of the option
letters A, B, ... give the decision distribution (softmax over the K letters, divided by a per-type temperature).

The quyet-* formats reproduce github.com/ncchinh/quyet (src/quyet/questions.py, src/quyet/llm/prompt.py;
Apache-2.0, "Quyet by Chinh Nguyen") character for character, so a Quyet checkpoint can be evaluated with its own
prompt and our models are trained on the same format. The semif format reproduces SemIf's
(github.com/TheoLeeCJ/SemIf, MIT), as in OpenDecisions' predict_letters.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

PROMPTS = ("quyet-v1", "quyet-v2", "semif")
TYPES = ("choice", "score", "noul")
LETTERS = "ABCDEFGHIJKLMNOP"
MAX_OPTIONS = len(LETTERS)          # Quyet models were trained with at most 10 (A-J)

QUYET_SYSTEM = ("You are a decision model. Read the state and the question, then choose exactly one option. "
                "Base the decision only on the state and the option descriptions. Reply with the option letter only.")
QUYET_KIND = {"choice": "Choose the option that fits best.",
              "score": "Choose the level that fits best (levels are ordered from lowest to highest).",
              "noul": "Choose A if the statement is true for this state, B if it is not."}
QUYET_CLOSING = "Answer with one letter."
SEMIF_SYSTEM = ("Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
                "Respond with only its uppercase letter, with no explanation or reasoning.")


class PromptError(ValueError):
    """The question is malformed, or the prompt cannot fit the token limit."""


@dataclass(frozen=True)
class Decision:
    type: str
    instructions: str
    labels: tuple       # answer keys in prompt order
    texts: tuple        # option descriptions in prompt order; None where none was given
    criteria: object    # the request's criteria, unchanged (the semif format renders from them)


def describe(value):
    """Option description as text: strings as they are, other JSON values as compact JSON, falsy values as None."""
    if not value:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "), default=str)


def parse_question(q: dict) -> Decision:
    if not isinstance(q, dict):
        raise PromptError("a question must be an object with type, instructions and criteria")
    qtype, instructions, criteria = q.get("type"), q.get("instructions"), q.get("criteria")
    if qtype not in TYPES:
        raise PromptError(f"unknown question type {qtype!r}; expected one of {list(TYPES)}")
    if not isinstance(instructions, str) or not instructions.strip():
        raise PromptError("instructions must be a non-empty string")
    if qtype == "choice":
        if isinstance(criteria, dict):
            pairs = [(str(k), describe(v)) for k, v in criteria.items()]
        elif isinstance(criteria, list):
            pairs = [(str(k), None) for k in criteria]
        else:
            raise PromptError("choice criteria must be an object {label: description} or a list of labels")
        if len({k for k, _ in pairs}) != len(pairs):
            raise PromptError("choice labels must be unique")
    elif qtype == "score":
        if not isinstance(criteria, list):
            raise PromptError("score criteria must be a list of level descriptions, lowest first")
        pairs = [(str(i), describe(c)) for i, c in enumerate(criteria)]
    else:
        criteria = {} if criteria is None else criteria
        if not isinstance(criteria, dict):
            raise PromptError("noul criteria must be an object with optional keys true and false")
        pairs = [("true", describe(criteria.get("true"))), ("false", describe(criteria.get("false")))]
    if not 2 <= len(pairs) <= MAX_OPTIONS:
        raise PromptError(f"{qtype} needs 2 to {MAX_OPTIONS} options, got {len(pairs)}")
    return Decision(qtype, instructions, tuple(k for k, _ in pairs), tuple(v for _, v in pairs), criteria)


def option_texts(d: Decision) -> list[str]:
    """Option lines of the quyet formats, in letter order, with the fallbacks Quyet was trained with."""
    if d.type == "noul":
        return [d.texts[0] or "true", d.texts[1] or "false"]
    if d.type == "score":
        return [t if t is not None else str(i) for i, t in enumerate(d.texts)]
    return [t if t is not None else k for k, t in zip(d.labels, d.texts)]


def serialize_state(state, compact: bool = False) -> str:
    if isinstance(state, str):
        return state
    if compact:
        return json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(state, ensure_ascii=False, indent=1)


def truncate_state(tokenizer, state, max_tokens: int, compact: bool = False) -> tuple[str, int, bool]:
    """(state text, state tokens before truncation, truncated?). Conversations keep their tail, other states their head."""
    text = serialize_state(state, compact)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text, len(ids), False
    is_list = isinstance(state, list)
    keep = ids[-max_tokens:] if is_list else ids[:max_tokens]
    return ("… " if is_list else "") + tokenizer.decode(keep) + ("" if is_list else " …"), len(ids), True


def quyet_messages(state_text: str, d: Decision, version: int) -> list[dict]:
    options = "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(option_texts(d)))
    user = f"State:\n{state_text}\n\nQuestion: {d.instructions}\n{QUYET_KIND[d.type]}\n\nOptions:\n{options}"
    if version == 1:
        return [{"role": "system", "content": QUYET_SYSTEM}, {"role": "user", "content": f"{user}\n\n{QUYET_CLOSING}"}]
    return [{"role": "user", "content": user}]


def semif_messages(state, d: Decision) -> list[dict]:
    """SemIf's messages; option descriptions are "<id>: <text>", and the state is embedded as JSON, untruncated."""
    criteria = d.criteria
    if d.type == "noul":
        pairs = [(key, criteria.get(key, f"The proposition is {key}.")) for key in ("true", "false")]
    elif d.type == "choice" and isinstance(criteria, dict):
        pairs = [(key, text or key) for key, text in criteria.items()]
    elif d.type == "choice":
        pairs = [(str(key), str(key)) for key in criteria]
    else:
        pairs = [(str(i), text) for i, text in enumerate(criteria)]
    payload = {"evidence": state, "criterion": d.instructions,
               "options": [{"letter": LETTERS[i], "description": f"{key}: {text}"} for i, (key, text) in enumerate(pairs)]}
    return [{"role": "system", "content": SEMIF_SYSTEM}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def render(tokenizer, messages: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:                                   # templates without the enable_thinking switch
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(tokenizer, state, d: Decision, prompt: str = "quyet-v1", max_state_tokens: int = 6000,
           max_prompt_tokens: int = 8000, min_state_tokens: int = 256) -> tuple[list[int], bool]:
    """(prompt token ids, state truncated?). The quyet formats shrink the state budget until the prompt fits, as
    Quyet's runtime does; semif never truncates and rejects prompts over max_prompt_tokens."""
    if prompt not in PROMPTS:
        raise PromptError(f"unknown prompt {prompt!r}; expected one of {list(PROMPTS)}")
    if prompt == "semif":
        ids = tokenizer.encode(render(tokenizer, semif_messages(state, d)), add_special_tokens=False)
        if len(ids) > max_prompt_tokens:
            raise PromptError(f"prompt has {len(ids)} tokens, over the limit of {max_prompt_tokens}")
        return ids, False
    version = int(prompt[-1])
    cap = max_state_tokens
    for _ in range(4):
        state_text, n_state, truncated = truncate_state(tokenizer, state, cap, compact=version == 2)
        ids = tokenizer(render(tokenizer, quyet_messages(state_text, d, version)), add_special_tokens=False)["input_ids"]
        over = len(ids) - max_prompt_tokens
        if over <= 0:
            return ids, truncated
        cap = min(cap, n_state) - over - 16
        if cap < min_state_tokens:
            break
    raise PromptError(f"the question and options leave no room for the state within {max_prompt_tokens} tokens")


def letter_ids(tokenizer, n: int = MAX_OPTIONS) -> list[int]:
    """Token ids of the first n option letters; each must be a single token."""
    ids = []
    for letter in LETTERS[:n]:
        encoded = tokenizer.encode(letter, add_special_tokens=False)
        if len(encoded) != 1 or tokenizer.decode(encoded) != letter:
            raise PromptError(f"the letter {letter!r} is not a single token for this tokenizer")
        ids.append(encoded[0])
    return ids


def size_bucket(k: int) -> str:
    return "2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+"


def temperature(temps: dict, qtype: str, k: int) -> float:
    """Temperature for a question: "<type>:<size bucket>" if present, else "<type>", else 1 (Quyet's lookup)."""
    return float(temps.get(f"{qtype}:{size_bucket(k)}", temps.get(qtype, 1.0)))

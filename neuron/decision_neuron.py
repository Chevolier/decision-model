"""The decision model's prompt and letter readout, for serving on AWS Trainium (vLLM Neuron).

The prompt is ms-swift's `generic_decision_chat` (ms-swift/swift/template/templates/decision.py,
`GenericDecisionChatTemplate`): a fixed system message, then the question as one JSON object
{"evidence", "criterion", "options": [{"letter", "description"}]} in the model's chat template with thinking off,
ending at the generation prompt. The server prefills it and returns the log-probabilities of the next token
(`max_tokens=1`), and the letter head is applied on the host:

    p(option) = softmax over the question's options of (log P(letter) + b_kind,slot) / (T_head * T_kind)

as `JevVerbalizerHead.forward` (ms-swift/swift/model/decision_head.py). Without a trained head (`scoring_head.json`)
the biases are 0 and the temperatures 1: the zero-shot readout.

Only the top-k next-token log-probabilities come back from the server. A letter outside the top k gets the smallest
returned log-probability, an upper bound on its true value; `Decision.missing` counts those letters.
"""
from __future__ import annotations

import json
import math
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

LETTERS = string.ascii_uppercase  # A..Z, at most 26 options
KINDS = ("noul", "choice", "score")

# Exactly `_SEMIF_SYSTEM` in ms-swift/swift/template/templates/decision.py.
SEMIF_SYSTEM = ('Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. '
                'Respond with only its uppercase letter, with no explanation or reasoning.')


def chat_messages(state: str, question: str, options: Sequence[str]) -> list[dict]:
    if not 1 <= len(options) <= len(LETTERS):
        raise ValueError(f"a decision question takes 1 to {len(LETTERS)} options, got {len(options)}")
    payload = {
        "evidence": state,
        "criterion": question,
        "options": [{"letter": LETTERS[i], "description": o} for i, o in enumerate(options)],
    }
    return [{"role": "system", "content": SEMIF_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def prompt_text(tokenizer, state: str, question: str, options: Sequence[str]) -> str:
    """The rendered `generic_decision_chat` prompt (thinking off, generation prompt added)."""
    chat_template = getattr(tokenizer, "chat_template", None) or ""
    kwargs = {"enable_thinking": False} if "enable_thinking" in chat_template else {}
    return tokenizer.apply_chat_template(chat_messages(state, question, options), tokenize=False,
                                         add_generation_prompt=True, **kwargs)


def prompt_ids(tokenizer, state: str, question: str, options: Sequence[str]) -> list[int]:
    """Token ids of the prompt. The chat template already writes <bos>, so no special tokens are added (as ms-swift)."""
    return tokenizer(prompt_text(tokenizer, state, question, options), add_special_tokens=False)["input_ids"]


@dataclass
class LetterHead:
    """The letter readout: per-kind letter token ids, biases and temperatures (ms-swift's `scoring_head.json`)."""

    verbalizer_ids: list[int]
    bias: list[float]
    ranges: dict[str, tuple[int, int]]
    temperatures: dict[str, float] = field(default_factory=lambda: {k: 1.0 for k in KINDS})
    head_temperature: float = 1.0

    @classmethod
    def zero_shot(cls, tokenizer) -> "LetterHead":
        """`JevVerbalizerHead.from_tokenizer`: noul reads A..B, score and choice A..Z; zero biases, unit temperatures."""
        ids = []
        for letter in list(LETTERS[:2]) + list(LETTERS) + list(LETTERS):
            enc = tokenizer.encode(letter, add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError(f"letter {letter!r} is not a single token ({enc})")
            ids.append(enc[0])
        ranges = {"noul": (0, 2), "score": (2, 28), "choice": (28, 54)}
        return cls(ids, [0.0] * len(ids), ranges)

    @classmethod
    def from_json(cls, path: str | Path) -> "LetterHead":
        """A trained head: the `scoring_head.json` that `swift sft` writes next to the LoRA adapter."""
        meta = json.loads(Path(path).read_text())
        head_type = meta.get("head_type", "letter")
        if head_type not in ("letter", "letter_nobias", "letter16"):
            raise ValueError(f"{path}: head_type {head_type!r} reads hidden states; only letter heads can be served")
        temps = {k: 1.0 for k in KINDS}
        temps.update({k: float(v) for k, v in (meta.get("temperatures") or {}).items() if k in temps})
        return cls(list(meta["verbalizer_ids"]), [float(b) for b in meta["bias"]],
                   {k: tuple(v) for k, v in meta["ranges"].items()}, temps, float(meta.get("head_temperature", 1.0)))

    def letter_ids(self, kind: str, n: int) -> list[int]:
        lo, hi = self.ranges[kind]
        if n > hi - lo:
            raise ValueError(f"kind {kind} reads at most {hi - lo} options, got {n}")
        return self.verbalizer_ids[lo:lo + n]

    def all_letter_ids(self) -> set[int]:
        return set(self.verbalizer_ids)

    def probabilities(self, kind: str, letter_logprobs: Sequence[float]) -> list[float]:
        lo, _ = self.ranges[kind]
        t = self.head_temperature * self.temperatures[kind]
        z = [(lp + self.bias[lo + i]) / t for i, lp in enumerate(letter_logprobs)]
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = sum(e)
        return [v / s for v in e]


@dataclass
class Decision:
    probs: list[float]
    letter_logprobs: list[float]
    missing: int  # letters outside the returned top-k (given the floor log-probability)
    prompt_tokens: int


def decide_from_logprobs(head: LetterHead, kind: str, n_options: int, top_logprobs: dict[int, float],
                         prompt_tokens: int = 0) -> Decision:
    """Apply the head to one question's next-token log-probabilities ({token id: logprob}, top-k)."""
    floor = min(top_logprobs.values()) if top_logprobs else -1e4
    lps, missing = [], 0
    for tid in head.letter_ids(kind, n_options):
        if tid in top_logprobs:
            lps.append(top_logprobs[tid])
        else:
            lps.append(floor)
            missing += 1
    return Decision(head.probabilities(kind, lps), lps, missing, prompt_tokens)


def load_head(tokenizer, head_json: Optional[str]) -> LetterHead:
    return LetterHead.from_json(head_json) if head_json else LetterHead.zero_shot(tokenizer)

"""Check that decision_model/prompt.py renders exactly the prompts of its references, on every OpenDecisions item.

    python scripts/check_prompt_parity.py --tokenizer /path/to/Qwen3.5-9B --data data/OpenDecisions/opendecisions.jsonl

quyet-v1 and quyet-v2 are compared with the `quyet` package (pip install quyet; quyet.llm.prompt.build_prompt after
its own state truncation), and semif with OpenDecisions' predict_letters.py (its messages(), rendered the same way).
The token ids are compared too. Exits 1 on the first mismatch.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decision_model import prompt as P  # noqa: E402


def main() -> None:
    from quyet.llm import prompt as QP
    from quyet.questions import parse_question as quyet_parse
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--max-state-tokens", type=int, default=6000)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("predict_letters", Path(args.data).parent / "predict_letters.py")
    letters_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(letters_module)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    with open(args.data, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    for item in items:
        d = P.parse_question(item["question"])
        for version in (1, 2):
            state_text, _, _ = P.truncate_state(tokenizer, item["state"], args.max_state_tokens, compact=version == 2)
            ours = P.render(tokenizer, P.quyet_messages(state_text, d, version))
            their_state, _, _ = QP.truncate_state(tokenizer, item["state"], args.max_state_tokens, compact=version == 2)
            theirs = QP.build_prompt(tokenizer, their_state, quyet_parse(item["question"]), version)
            if ours != theirs:
                sys.exit(f"{item['id']}: quyet-v{version} prompt differs\n--- ours\n{ours}\n--- quyet\n{theirs}")
            ids, _ = P.encode(tokenizer, item["state"], d, f"quyet-v{version}", max_state_tokens=args.max_state_tokens)
            if ids != tokenizer(theirs, add_special_tokens=False)["input_ids"]:
                sys.exit(f"{item['id']}: quyet-v{version} token ids differ")
        ours = P.render(tokenizer, P.semif_messages(item["state"], d))
        theirs = P.render(tokenizer, letters_module.messages(item)[0])
        if ours != theirs:
            sys.exit(f"{item['id']}: semif prompt differs\n--- ours\n{ours}\n--- predict_letters\n{theirs}")
    print(f"all {len(items)} items: quyet-v1, quyet-v2 and semif prompts identical to their references")


if __name__ == "__main__":
    main()

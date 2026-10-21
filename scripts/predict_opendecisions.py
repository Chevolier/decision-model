"""Letter-readout predictions of a Hugging Face chat model on OpenDecisions, in score.py's format.

    python scripts/predict_opendecisions.py --model /path/to/Qwen3.5-9B --out predictions.jsonl
    python scripts/predict_opendecisions.py --model ... --out ... --prompt semif           # as predict_letters.py
    python scripts/predict_opendecisions.py --model /path/to/Quyet-1.0-Large --out ... \
        --quyet-config /path/to/Quyet-1.0-Large/quyet_config.json                         # Quyet as it is served

One forward pass per item (batch size 1, so no padding reaches the linear-attention layers). The prompt formats are
in decision_model/prompt.py; the default is quyet-v1. --temperatures choice,yesno,score divides the letter logits by
one temperature per question type; --quyet-config takes the prompt version, temperatures and token limits from a
Quyet checkpoint instead. Never fit temperatures on OpenDecisions.

Each line is {"id", "probs", "letter_mass"}: score.py reads id and probs; letter_mass is the share of the full
next-token distribution that falls on the item's option letters (a check that the readout is meaningful). Items whose
prompt cannot fit --max-prompt-tokens are skipped and count as wrong in score.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decision_model import prompt as P  # noqa: E402


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, help="opendecisions.jsonl (or a shard of it)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--prompt", default="quyet-v1", choices=P.PROMPTS)
    parser.add_argument("--temperatures", default="1,1,1", help="choice,yesno,score")
    parser.add_argument("--quyet-config", default=None, help="quyet_config.json: overrides --prompt, --temperatures and the limits")
    parser.add_argument("--max-state-tokens", type=int, default=6000)
    parser.add_argument("--max-prompt-tokens", type=int, default=8192)
    parser.add_argument("--min-state-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="only the first N items (for a quick test)")
    args = parser.parse_args()

    prompt = args.prompt
    temps = dict(zip(("choice", "noul", "score"), (float(x) for x in args.temperatures.split(","))))
    limits = dict(max_state_tokens=args.max_state_tokens, max_prompt_tokens=args.max_prompt_tokens,
                  min_state_tokens=args.min_state_tokens)
    if args.quyet_config:
        config = json.loads(Path(args.quyet_config).read_text())
        prompt = f"quyet-v{int(config.get('prompt_version', 1))}"
        temps = dict(config.get("temperatures") or {})
        limits.update({k: int(v) for k, v in (config.get("limits") or {}).items() if k in limits})
    print(f"prompt {prompt}, temperatures {temps}, limits {limits}", flush=True)

    torch.backends.cuda.enable_cudnn_sdp(False)      # as in OpenDecisions' predict_letters.py
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto").eval()
    letters = P.letter_ids(tokenizer)
    with open(args.data, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()][:args.limit]

    written = skipped = truncated = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for item in items:
            d = P.parse_question(item["question"])
            try:
                ids, cut = P.encode(tokenizer, item["state"], d, prompt, **limits)
            except P.PromptError as error:
                print(f"skipped {item['id']}: {error}", flush=True)
                skipped += 1
                continue
            truncated += cut
            with torch.inference_mode():
                logits = model(input_ids=torch.tensor([ids], device=model.device), use_cache=False,
                               logits_to_keep=1).logits[0, -1].float()
            k = len(d.labels)
            option_logits = logits[letters[:k]]
            mass = torch.softmax(logits, dim=-1)[letters[:k]].sum().item()
            probs = torch.softmax(option_logits / P.temperature(temps, d.type, k), dim=-1).tolist()
            by_key = dict(zip(d.labels, probs))
            if d.type == "noul":
                by_key = {"yes": by_key["true"], "no": by_key["false"]}
            out.write(json.dumps({"id": item["id"], "probs": by_key, "letter_mass": mass}) + "\n")
            written += 1
    print(f"wrote {written} predictions to {args.out}; skipped {skipped} items over {limits['max_prompt_tokens']} "
          f"tokens; truncated {truncated} states")


if __name__ == "__main__":
    main()

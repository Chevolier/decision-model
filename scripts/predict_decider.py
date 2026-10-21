"""OpenDecisions predictions through decider's own runtime (decider.infer.Decider.system_one), in score.py's format.

    python scripts/predict_decider.py --model runs/qwen35_9b_lora32/model --data opendecisions.jsonl --out predictions.jsonl
    python scripts/predict_decider.py --model /path/to/Qwen3.5-9B --layout chat --data ... --out ...     # zero-shot

OpenDecisions items are Jev requests, so each item goes to Decider.system_one unchanged: decider renders the question
(decider.systemone.render_question: choice options "name: description", yes/no as "no" / "yes", score levels
"i: description"), keeps the option order, and reads the letter logits at the "Answer: (" slot. Score questions are read
as isolated levels (one yes/no row per level, renormalised) when the model's decider_config.json says
"isolated_levels": true; --isolated / --no-isolated overrides it.

Settings come from the model's decider_config.json. A model folder without one (a stock checkpoint) needs --layout;
--temperatures choice,yesno,score overrides the config's temperatures. Never fit temperatures on OpenDecisions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decider"))


def to_prediction(item: dict, answer: dict) -> dict:
    """decider's answer for one question -> score.py's {"id", "probs"}."""
    qtype = item["question"]["type"]
    if qtype == "noul":
        p_yes = float(answer["noul"])
        return {"id": item["id"], "probs": {"yes": p_yes, "no": 1.0 - p_yes}}
    probs = {str(k): float(v) for k, v in answer["probabilities"].items()}
    total = sum(probs.values()) or 1.0                     # decider rounds to 4 decimals
    return {"id": item["id"], "probs": {k: v / total for k, v in probs.items()}}


def main() -> None:
    import torch
    from decider.infer import Decider
    from decider.prompt import chat_template, with_layout, resolve_layout

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layout", choices=("plain", "chat"), default=None, help="override decider_config.json's layout")
    parser.add_argument("--isolated", dest="isolated", action="store_true", default=None)
    parser.add_argument("--no-isolated", dest="isolated", action="store_false")
    parser.add_argument("--temperatures", default=None, help="choice,yesno,score (default: decider_config.json, else 1)")
    parser.add_argument("--max-state-tokens", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    by_type = None
    if args.temperatures:
        by_type = dict(zip(("choice", "noul", "score"), (float(x) for x in args.temperatures.split(","))))
    d = Decider(args.model, device="cuda" if torch.cuda.is_available() else "cpu", use_graphs=False,
                temperature=1.0 if by_type else None, temperature_by_type=by_type)
    cfg_path = Path(args.model) / "decider_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    if args.layout:                                         # a stock checkpoint, or a deliberate override
        d.layout = resolve_layout(with_layout(cfg, args.layout))
        d.chat = chat_template(d.m.tok) if d.layout == "chat" else None
    if not cfg:
        d.neutralize_none = False                           # stock models never learned decider's abstain token
        d.isolated_levels = True
    if args.isolated is not None:
        d.isolated_levels = args.isolated
    print(f"layout {d.layout}, isolated levels {d.isolated_levels}, neutralize_none {d.neutralize_none}, "
          f"temperature {d.T}, by type {d.T_by_type}", flush=True)

    with open(args.data, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()][:args.limit]
    written = skipped = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for item in items:
            try:
                result = d.system_one(item["state"], {"q": item["question"]}, max_state_tokens=args.max_state_tokens,
                                      layout="state_first")
            except ValueError as error:
                print(f"skipped {item['id']}: {error}", flush=True)
                skipped += 1
                continue
            out.write(json.dumps(to_prediction(item, result["answers"]["q"])) + "\n")
            written += 1
    print(f"wrote {written} predictions to {args.out}; skipped {skipped} items")


if __name__ == "__main__":
    main()

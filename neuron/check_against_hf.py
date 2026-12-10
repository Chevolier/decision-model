"""Compare the Neuron server's letter log-probabilities with a Hugging Face reference forward on CPU.

    python neuron/check_against_hf.py --model ~/models/gemma-4-31B-it --run outputs/neuron/od_zeroshot --n 12

Takes `--n` evenly spaced questions from a decision_client.py run (requests.jsonl), recomputes log P(letter) at the last
prompt token with transformers (bfloat16 on CPU, the full model, about 62 GB of host memory; stop the server first),
and reports per question the largest letter log-probability difference (letters with reference log-probability above
-12), the total variation distance between the two option distributions, and whether both pick the same option. Writes hf_check.json to --run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "decider"), str(REPO / "neuron")]

from decision_client import evenly_spaced  # noqa: E402
from decision_neuron import LetterHead, prompt_ids  # noqa: E402


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from decision_records.swift_records import jev_item_to_record

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True, help="output directory of decision_client.py")
    ap.add_argument("--data", default=str(REPO / "data/OpenDecisions/opendecisions.jsonl"))
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()

    run = Path(a.run)
    neuron = {r["id"]: r for r in map(json.loads, open(run / "requests.jsonl"))}
    items = [i for i in map(json.loads, open(a.data)) if i["id"] in neuron]
    items = evenly_spaced(items, a.n)

    tok = AutoTokenizer.from_pretrained(a.model)
    head = LetterHead.zero_shot(tok)
    torch.set_num_threads(torch.get_num_threads())
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    model.eval()

    rows = []
    for item in items:
        record, keys = jev_item_to_record(item)
        q = record["questions"][0]
        ids = prompt_ids(tok, record["state"], q["question"], q["options"])
        t0 = time.time()
        with torch.no_grad():
            logits = model(torch.tensor([ids]), logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        ref = [float(lp[t]) for t in head.letter_ids(q["kind"], len(keys))]
        got = neuron[item["id"]]["letter_logprobs"]
        # letters outside the server's top k got a floor value: compare log-probabilities only where the reference
        # gives the letter more than e^-12; compare option probabilities (the zero-shot readout) everywhere
        diff = max([abs(r - g) for r, g in zip(ref, got) if r > -12] or [0.0])
        p_ref, p_got = head.probabilities(q["kind"], ref), head.probabilities(q["kind"], got)
        tvd = 0.5 * sum(abs(x - y) for x, y in zip(p_ref, p_got))
        row = {"id": item["id"], "kind": q["kind"], "prompt_tokens": len(ids), "max_abs_logprob_diff": diff, "option_prob_tvd": tvd,
               "same_argmax": max(range(len(ref)), key=ref.__getitem__) == max(range(len(got)), key=got.__getitem__),
               "hf_letter_logprobs": ref, "neuron_letter_logprobs": got, "cpu_s": time.time() - t0}
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("id", "prompt_tokens", "max_abs_logprob_diff", "option_prob_tvd", "same_argmax", "cpu_s")}),
              flush=True)
    summary = {"questions": len(rows), "same_argmax": sum(r["same_argmax"] for r in rows),
               "max_abs_logprob_diff": max(r["max_abs_logprob_diff"] for r in rows),
               "median_abs_logprob_diff": sorted(r["max_abs_logprob_diff"] for r in rows)[len(rows) // 2],
               "max_option_prob_tvd": max(r["option_prob_tvd"] for r in rows),
               "mean_option_prob_tvd": sum(r["option_prob_tvd"] for r in rows) / len(rows)}
    (run / "hf_check.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

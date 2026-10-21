"""OpenDecisions predictions from a Quyet model, served the way its authors serve it; writes predictions for score.py.

    pip install quyet
    python scripts/predict_quyet.py --model /path/to/Quyet-1.0-Large --data opendecisions.jsonl --out predictions.jsonl

OpenDecisions items are already in Jev's request format (state; question with type, instructions and criteria), so
each item goes to `quyet` unchanged. The package builds the prompt the model was trained with (its prompt_version),
truncates long states as it does when serving, and applies the per-type temperatures in quyet_config.json. This is
how the OpenDecisions leaderboard scores Quyet, unlike predict_letters.py, which uses SemIf's prompt for every model.
Items that quyet rejects (for example more than 10 options) are skipped and count as wrong in score.py.
"""
from __future__ import annotations

import argparse
import json


def to_prediction(item: dict, probs: list[float], labels: tuple) -> dict:
    """quyet's probabilities (aligned with its labels) -> score.py's {"id", "probs"}."""
    if item["question"]["type"] == "noul":            # quyet's labels are ("true", "false")
        return {"id": item["id"], "probs": {"yes": probs[0], "no": probs[1]}}
    return {"id": item["id"], "probs": dict(zip(labels, probs))}


def main() -> None:
    import quyet
    from quyet.errors import QuestionError
    from quyet.questions import parse_question

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=32, help="requests per predict call (quyet batches by tokens inside)")
    args = parser.parse_args()

    model = quyet.load(args.model, device="cuda")
    with open(args.data, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    valid, skipped = [], 0
    for item in items:
        try:
            valid.append((item, parse_question(item["question"]).labels))
        except QuestionError as error:
            print(f"skipping {item['id']}: {error}")
            skipped += 1

    written = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for start in range(0, len(valid), args.batch):
            chunk = valid[start:start + args.batch]
            requests = [{"state": item["state"], "questions": {"q": item["question"]}} for item, _ in chunk]
            for (item, labels), probs in zip(chunk, model.raw_probabilities(requests)):
                out.write(json.dumps(to_prediction(item, [float(p) for p in probs["q"]], labels)) + "\n")
                written += 1
    print(f"wrote {written} predictions to {args.out}; skipped {skipped} items quyet rejects")


if __name__ == "__main__":
    main()

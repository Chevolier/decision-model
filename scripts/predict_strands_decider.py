"""Predict OpenDecisions-format items with a released strands-decider model, in score.py's prediction format.

    python scripts/predict_strands_decider.py --checkpoint /path/to/strands-decider-2B-qwen3.5-v1-2610 \
        --data data/OpenDecisions/opendecisions.jsonl --out preds.jsonl [--shard 0 --num-shards 8]

Needs the strands-decider package (github.com/strands-labs/strands-decider) installed. Each item becomes one
SystemOneRequest (its state and its one TypeSafe question) answered by the package's own engine, served as its
authors serve it: their prompt, pointer head and fitted temperature. The answer becomes {"id", "probs"}:
yes/no {"yes": p, "no": 1 - p}, choice and score their per-option probabilities. An item the engine refuses (for
example a score question with more than 10 levels) gets no prediction, which score.py counts as wrong; it is
listed in <out>.errors.jsonl.
"""
import argparse
import json


def main():
    from strands_decider.infer import load_engine
    from strands_decider.schema import SystemOneRequest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    items = [json.loads(line) for line in open(a.data, encoding="utf-8") if line.strip()][a.shard::a.num_shards][:a.limit]
    engine = load_engine(a.checkpoint, device=a.device)
    n_ok, errors = 0, []
    with open(a.out, "w", encoding="utf-8") as out:
        for item in items:
            try:
                answer = engine.evaluate(SystemOneRequest(state=item["state"], questions={"q": item["question"]})).answers["q"]
            except Exception as e:  # noqa: BLE001 - recorded, scored as a missing prediction
                errors.append({"id": item["id"], "error": f"{type(e).__name__}: {e}"[:300]})
                continue
            if item["question"]["type"] == "noul":
                probs = {"yes": float(answer.noul), "no": 1.0 - float(answer.noul)}
            else:
                probs = {str(k): float(v) for k, v in answer.probabilities.items()}
            out.write(json.dumps({"id": item["id"], "probs": probs}) + "\n")
            n_ok += 1
    with open(a.out + ".errors.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in errors)
    print(f"{n_ok} predictions, {len(errors)} errors -> {a.out}")


if __name__ == "__main__":
    main()

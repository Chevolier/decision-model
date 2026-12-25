"""Rebuild SemIf's 256-row WANLI evaluation (used by Jeff) from the pinned WANLI test split.

Same rows and rendering as SemIf-OpenJev's benchmarks/build_wanli.py (commit 23cf1f3), reimplemented here so no
downloaded code is run. Output rows use DecisionBank's fields: state, question, options [{id, description}], label.
"""

import argparse
import json
from pathlib import Path

DESCRIPTIONS = {
    "supported": "The evidence establishes the claim",
    "insufficient": "The evidence does not establish either",
    "contradicted": "The evidence establishes the opposite",
}
LABELS = {"entailment": "supported", "neutral": "insufficient", "contradiction": "contradicted"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="WANLI test.jsonl")
    ap.add_argument("--selection", type=Path, required=True, help="SemIf's source-selection.jsonl")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    source = {str(r["id"]): r for r in map(json.loads, a.source.read_text().splitlines())}
    rows = []
    for line in a.selection.read_text().splitlines():
        item = json.loads(line) if line.strip() else None
        if not item or item["source"] != "wanli":
            continue
        up = source[str(item["upstream"]["source_id"])]
        ids = item["option_ids"]
        rows.append({
            "id": item["id"], "group_id": item["group_id"], "family": item["family"],
            "state": up["premise"],
            "question": "Assess the claim using only the supplied evidence: " + up["hypothesis"],
            "options": [{"id": k, "description": DESCRIPTIONS[k]} for k in ids],
            "qtype": "choice", "label": ids.index(LABELS[up["gold"]]),
            "provenance": {"source": "WANLI", "source_id": up["id"], "revision": item["upstream"]["revision"],
                           "split": "test", "original_label": up["gold"], "licence": "CC-BY-4.0"},
        })
    if len(rows) != 256 or len({r["id"] for r in rows}) != 256:
        raise SystemExit(f"expected 256 unique WANLI rows, got {len(rows)}")
    a.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {a.output}")


if __name__ == "__main__":
    main()

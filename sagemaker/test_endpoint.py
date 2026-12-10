"""Test a decision-model endpoint (sagemaker/serve.py): example requests, error handling, accuracy on a set, latency.

    python sagemaker/test_endpoint.py --endpoint decision-qwen35-2b --region us-east-1           # SageMaker endpoint
    python sagemaker/test_endpoint.py --url http://localhost:8080                                 # local container
    python sagemaker/test_endpoint.py --endpoint ... --val-file data/jeff_swift/val.jsonl --n 500 --batch 16

Steps: (1) one Jev item of each type (choice, noul, score) and a decision record, printed with their probabilities;
(2) malformed requests must give HTTP 400 (ModelError from SageMaker) and leave the server healthy; (3) with
--val-file, the first --n records in batches of --batch: accuracy against the argmax of `gold`, and the latency of
each request. Exits non-zero when a check fails.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

EXAMPLES = [
    {"id": "ex-choice", "state": {"ticket": "My card was charged twice for the same order #4411.",
                                  "customer_tier": "gold"},
     "question": {"type": "choice", "instructions": "Which team should handle this ticket?",
                  "criteria": {"billing": "payments, refunds, charges", "shipping": "delivery and tracking",
                               "technical": "app or website problems"}}},
    {"id": "ex-noul", "state": "Text 1: How do I reset my password?\nText 2: What are the steps to change my password?",
     "question": {"type": "noul", "instructions": "Are these two questions asking the same thing?"}},
    {"id": "ex-score", "state": "Review: The food was cold and the waiter ignored us for 40 minutes.",
     "question": {"type": "score", "instructions": "How positive is this review?",
                  "criteria": ["very negative", "negative", "neutral", "positive", "very positive"]}},
    {"id": "ex-record", "state": "Which part of a plant is most responsible for using energy from the Sun to produce food?",
     "questions": [{"kind": "choice", "question": "Which option is correct?", "options": ["stem", "leaf", "flower", "root"]}]},
]
EXPECTED = {"ex-choice": "billing", "ex-noul": "true", "ex-score": {"0", "1"}, "ex-record": "1"}

BAD = [
    ("not JSON", b"{not json"),
    ("no question", json.dumps({"id": "x", "state": "s"}).encode()),
    ("unknown type", json.dumps({"id": "x", "state": "s", "question": {"type": "rank", "instructions": "q",
                                                                         "criteria": ["a", "b"]}}).encode()),
    ("27 options", json.dumps({"id": "x", "state": "s", "questions": [{"kind": "choice", "question": "q",
                                                                       "options": [f"o{i}" for i in range(27)]}]}).encode()),
]


class Client:
    def __init__(self, a):
        self.url, self.endpoint = a.url, a.endpoint
        if a.endpoint:
            import boto3
            from botocore.config import Config
            self.rt = boto3.client("sagemaker-runtime", region_name=a.region,
                                   config=Config(read_timeout=120, retries={"max_attempts": 0}))

    def call(self, body: bytes) -> tuple[int, dict | str]:
        if self.endpoint:
            try:
                r = self.rt.invoke_endpoint(EndpointName=self.endpoint, ContentType="application/json", Body=body)
                return 200, json.loads(r["Body"].read())
            except self.rt.exceptions.ModelError as e:
                return e.response.get("OriginalStatusCode", 400), e.response.get("OriginalMessage", str(e))
        req = urllib.request.Request(f"{self.url.rstrip('/')}/invocations", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def predict(self, instances: list[dict]) -> list[dict]:
        status, out = self.call(json.dumps({"instances": instances}).encode())
        if status != 200:
            raise RuntimeError(f"HTTP {status}: {out}")
        return out["predictions"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--url", help="a local server instead of an endpoint, e.g. http://localhost:8080")
    ap.add_argument("--val-file", help="decision records with gold (e.g. data/jeff_swift/val.jsonl)")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    if not (a.endpoint or a.url):
        ap.error("give --endpoint or --url")
    c, failed = Client(a), []

    print("== examples")
    t = time.time()
    for p in c.predict(EXAMPLES):
        probs = ", ".join(f"{k}={v:.3f}" for k, v in zip(p["keys"], p["probs"]))
        exp = EXPECTED[p["id"]]
        ok = p["answer"] in exp if isinstance(exp, set) else p["answer"] == exp
        ok = ok and abs(sum(p["probs"]) - 1) < 1e-3
        print(f"{'ok  ' if ok else 'FAIL'} {p['id']:10s} {p['kind']:6s} answer={p['answer']:10s} [{probs}]")
        failed += [] if ok else [p["id"]]
    print(f"({time.time() - t:.2f} s for {len(EXAMPLES)} questions)")

    print("== malformed requests (expect HTTP 400)")
    for name, body in BAD:
        status, out = c.call(body)
        ok = status == 400
        print(f"{'ok  ' if ok else 'FAIL'} {name:14s} HTTP {status}: {str(out)[:120]}")
        failed += [] if ok else [name]
    try:
        c.predict(EXAMPLES[:1])
        print("ok   server still answers")
    except Exception as e:
        print(f"FAIL server after bad requests: {e}"); failed.append("health")

    if a.val_file:
        print(f"== {a.val_file}: first {a.n} records, batches of {a.batch}")
        with open(a.val_file, encoding="utf-8") as f:
            rows = [json.loads(line) for _, line in zip(range(a.n), f)]
        correct, lat, by_kind = 0, [], {}
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            t = time.time()
            preds = c.predict([{k: v for k, v in r.items() if k != "_index"} for r in chunk])
            lat.append(time.time() - t)
            for r, p in zip(chunk, preds):
                gold = r["questions"][0]["gold"]
                g = max(range(len(gold)), key=gold.__getitem__) if isinstance(gold, list) else int(gold)
                hit = int(p["answer"]) == g
                correct += hit
                k = by_kind.setdefault(p["kind"], [0, 0]); k[0] += hit; k[1] += 1
        acc = correct / len(rows)
        print(f"accuracy {acc:.4f} ({correct}/{len(rows)}); " + ", ".join(f"{k} {h / n:.3f} (n={n})" for k, (h, n) in by_kind.items()))
        print(f"latency per request of {a.batch}: median {statistics.median(lat):.2f} s, max {max(lat):.2f} s; "
              f"{len(rows) / sum(lat):.1f} questions/s")

    print("ALL CHECKS PASSED" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

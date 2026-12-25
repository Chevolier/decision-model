"""Client for the decision model served by neuron/serve_gemma4_decision.sh, and OpenDecisions predictions with it.

    python neuron/decision_client.py --model ~/models/gemma-4-31B-it --data data/OpenDecisions/opendecisions.jsonl \
        --out outputs/neuron/od_zeroshot [--head checkpoint/scoring_head.json] [--limit 200] [--concurrency 4]

Each OpenDecisions item becomes a decision record with decider's Jev mapping (decision_records/swift_records.py, as
scripts/predict_swift_decision.py), is rendered with the `generic_decision_chat` prompt and sent as token ids to
/v1/completions with max_tokens=1 and the top-k log-probabilities. The letter head turns those into option
probabilities. Writes predictions.jsonl (score.py's format), requests.jsonl (per-request latency, prompt length and
the number of letters outside the top k), score.txt / score.json from the dataset's score.py, and summary.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "neuron")]

from decision_neuron import LetterHead, decide_from_logprobs, load_head, prompt_ids  # noqa: E402


class DecisionClient:
    """Sends prompts to the vLLM OpenAI-compatible server and applies the letter head."""

    def __init__(self, url: str, head: LetterHead, top_k: int = 64, model: str = "decision", timeout: float = 600):
        self.url = url.rstrip("/") + "/v1/completions"
        self.head, self.top_k, self.model = head, top_k, model
        self.http = httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=256))

    async def next_token_logprobs(self, ids: list[int]) -> tuple[dict[int, float], dict]:
        body = {"model": self.model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "logprobs": self.top_k,
                "return_tokens_as_token_ids": True}
        r = await self.http.post(self.url, json=body)
        r.raise_for_status()
        out = r.json()
        top = out["choices"][0]["logprobs"]["top_logprobs"][0]
        return {int(k.split(":", 1)[1]): float(v) for k, v in top.items()}, out.get("usage", {})

    async def decide(self, kind: str, ids: list[int], n_options: int):
        t0 = time.perf_counter()
        top, usage = await self.next_token_logprobs(ids)
        latency = time.perf_counter() - t0
        return decide_from_logprobs(self.head, kind, n_options, top, len(ids)), latency, top

    async def aclose(self):
        await self.http.aclose()


async def wait_for_server(url: str, timeout: float = 3600) -> None:
    deadline = time.time() + timeout
    async with httpx.AsyncClient(timeout=5) as c:
        while time.time() < deadline:
            try:
                if (await c.get(url.rstrip("/") + "/health")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(5)
    raise TimeoutError(f"server at {url} not healthy after {timeout} s")


def to_prediction(item_id: str, kind: str, keys: list[str], probs: list[float]) -> dict:
    """score.py's format; the same as scripts/predict_swift_decision.py."""
    if kind == "noul":  # options are [false, true]
        return {"id": item_id, "probs": {"yes": probs[1], "no": probs[0]}}
    return {"id": item_id, "probs": dict(zip(keys, probs))}


def evenly_spaced(items: list, n: int | None) -> list:
    """n evenly spaced items (the file is grouped by family)."""
    if not n or n >= len(items):
        return items
    out, last = [], -1
    for i, item in enumerate(items):
        k = i * n // len(items)
        if k != last:
            out.append(item)
            last = k
    return out


async def run(a) -> None:
    from transformers import AutoTokenizer

    from decision_records.swift_records import jev_item_to_record

    tok = AutoTokenizer.from_pretrained(a.model)
    head = load_head(tok, a.head)
    with open(a.data, encoding="utf-8") as f:
        items = evenly_spaced([json.loads(line) for line in f if line.strip()], a.limit)
    jobs = []
    for item in items:
        record, keys = jev_item_to_record(item)
        q = record["questions"][0]
        jobs.append((item["id"], q["kind"], keys, prompt_ids(tok, record["state"], q["question"], q["options"])))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    await wait_for_server(a.url)
    client = DecisionClient(a.url, head, a.top_k)
    sem = asyncio.Semaphore(a.concurrency)
    results: list = [None] * len(jobs)
    done = 0

    async def one(i):
        nonlocal done
        item_id, kind, keys, ids = jobs[i]
        async with sem:
            decision, latency, _ = await client.decide(kind, ids, len(keys))
        results[i] = (decision, latency)
        done += 1
        if done % 100 == 0:
            print(f"{done}/{len(jobs)}", flush=True)

    t0 = time.perf_counter()
    await asyncio.gather(*(one(i) for i in range(len(jobs))))
    wall = time.perf_counter() - t0
    await client.aclose()

    with open(out / "predictions.jsonl", "w") as fp, open(out / "requests.jsonl", "w") as fr:
        for (item_id, kind, keys, ids), (d, latency) in zip(jobs, results):
            fp.write(json.dumps(to_prediction(item_id, kind, keys, d.probs)) + "\n")
            fr.write(json.dumps({"id": item_id, "kind": kind, "prompt_tokens": d.prompt_tokens, "latency_s": latency,
                                 "missing_letters": d.missing, "letter_logprobs": d.letter_logprobs}) + "\n")
    tokens = sum(len(j[3]) for j in jobs)
    summary = {"items": len(jobs), "concurrency": a.concurrency, "wall_s": wall, "questions_per_s": len(jobs) / wall,
               "prompt_tokens_per_s": tokens / wall, "prompt_tokens": tokens,
               "items_with_missing_letters": sum(r[0].missing > 0 for r in results),
               "head": a.head or "zero-shot (bias 0, T 1)"}
    if a.limit:
        subset = out / "subset.jsonl"
        subset.write_text("".join(json.dumps(i) + "\n" for i in items))
        data = subset
    else:
        data = Path(a.data)
    score_py = Path(a.data).with_name("score.py")
    if score_py.exists():
        for flag, name in (([], "score.txt"), (["--json"], "score.json")):
            res = subprocess.run([sys.executable, str(score_py), str(out / "predictions.jsonl"), "--data", str(data),  # nosemgrep -- argument list without a shell; arguments from local config
                                  *flag], capture_output=True, text=True, check=True)
            (out / name).write_text(res.stdout)
        print((out / "score.txt").read_text())
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model directory (for the tokenizer and chat template)")
    ap.add_argument("--data", default=str(REPO / "data/OpenDecisions/opendecisions.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", default=None, help="a trained scoring_head.json (default: zero-shot readout)")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--top-k", type=int, default=64, help="top log-probabilities per request (<= server MAX_LOGPROBS)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()

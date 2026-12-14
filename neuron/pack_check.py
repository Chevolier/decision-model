"""Check that packed prefill gives each prompt the same next-token log-probabilities as running it alone.

    python neuron/pack_check.py --lengths 1309,848,667,1401,716 [--url http://localhost:8000] [--rounds 3]

Sends each random-token prompt alone, then all of them at once in shuffled orders, and prints the largest difference
of the top log-probabilities and whether the top token changed. A server with packing on (PACK > 1) packs the
concurrent requests into shared steps.
"""

import argparse
import asyncio
import random

import httpx


async def one(client, url, ids, top_k):
    body = {"model": "decision", "prompt": ids, "max_tokens": 1, "temperature": 0, "logprobs": top_k}
    r = await client.post(url + "/v1/completions", json=body, timeout=600)
    r.raise_for_status()
    top = r.json()["choices"][0]["logprobs"]["top_logprobs"][0]
    return top


def diff(a, b):
    keys = set(a) & set(b)
    d = max((abs(a[k] - b[k]) for k in keys), default=99.0)
    return d, max(a, key=a.get) == max(b, key=b.get), len(keys)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--lengths", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    lengths = [int(x) for x in a.lengths.split(",")]
    prompts = [[2] + [rng.randrange(1000, 200000) for _ in range(n - 1)] for n in lengths]
    async with httpx.AsyncClient() as c:
        alone = [await one(c, a.url, p, a.top_k) for p in prompts]
        bad = 0
        for r in range(a.rounds):
            order = list(range(len(prompts)))
            rng.shuffle(order)
            outs = await asyncio.gather(*(one(c, a.url, prompts[i], a.top_k) for i in order))
            for i, o in zip(order, outs):
                d, same, n = diff(alone[i], o)
                flag = "" if d < 0.5 and same else "  <-- BAD"
                bad += bool(flag)
                print(f"round {r} order {order} prompt {i} len {lengths[i]}: max |dlogprob| {d:.3f} top same {same} shared {n}{flag}")
        print("BAD", bad)




async def companions(url="http://localhost:8000", n=500, top_k=20, seed=1):
    """X packed with Y, then with Z (same lengths, same bucket): leakage changes X's output, bucket numerics do not."""
    rng = random.Random(seed)
    rand = lambda m: [2] + [rng.randrange(1000, 200000) for _ in range(m - 1)]
    x, y, z, blocker = rand(n), rand(n), rand(n), rand(3000)
    async with httpx.AsyncClient() as c:
        async def packed(a, b):
            t = asyncio.create_task(one(c, url, blocker, top_k))
            await asyncio.sleep(0.15)  # the blocker step is running; a and b wait and share the next step
            ra, rb = await asyncio.gather(one(c, url, a, top_k), one(c, url, b, top_k))
            await t
            return ra
        alone = await one(c, url, x, top_k)
        xy1, xy2, xz1, xz2 = [await packed(x, o) for o in (y, y, z, z)]
        xx = await packed(x, list(x))
    for name, o in [("X|Y vs X|Y", (xy1, xy2)), ("X|Y vs X|Z", (xy1, xz1)), ("X|Z vs X|Z", (xz1, xz2)),
                    ("X|Y vs alone", (xy1, alone)), ("X|X vs X|Y", (xx, xy1))]:
        d, same, k = diff(*o)
        print(f"{name}: max |dlogprob| {d:.4f} top same {same} shared {k}")


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["companions"]:
        asyncio.run(companions(n=int(sys.argv[2]) if len(sys.argv) > 2 else 500))
    else:
        asyncio.run(main())

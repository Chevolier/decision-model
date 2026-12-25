"""On a Neuron device: the nkilib flash attention kernel with packing bounds against the float32 packed attention.

    NEURON_RT_VISIBLE_CORES=0 python neuron/gemma4/test/device_packed_attention.py

Gemma 4 shapes per core at TP=8: sliding layers 4 query heads, 2 KV heads, d=256, window 1024; global layers 4 query
heads, 1 KV head, d=512. Prints the error on the real rows and the time of each version.
"""

import time

import torch

from gemma4_neuron.packed_prefill_attention import (
    packed_prefill_attention,
    packed_prefill_attention_nki,
    packed_prefill_mask,
)


def case(nh, nkv, d, window, lengths, bucket, dev):
    torch.manual_seed(0)
    pad = bucket - sum(lengths)
    pos, real = [], []
    for j, n in enumerate(lengths):
        pos += list(range(n)); real += [True] * n
        if j == 0:
            pos += [n - 1] * pad; real += [False] * pad
    positions = torch.tensor(pos)
    real = torch.tensor(real)
    slots = torch.where(real, torch.arange(bucket) + 64, torch.zeros(bucket, dtype=torch.long))
    # Unit-variance rows with scale 1.0 give scores of std sqrt(d), as peaked as Gemma 4 (QK-norm, scale 1.0).
    q = torch.randn(nh, bucket, d).bfloat16()
    k = torch.randn(nkv, bucket, d).bfloat16()
    v = torch.randn(nkv, bucket, d).bfloat16()
    want = packed_prefill_attention(q, k, v, packed_prefill_mask(positions, slots, 64, window), 1.0).float()

    fn = torch.compile(lambda q, k, v, p: packed_prefill_attention_nki(q, k, v, p, 1.0, window), backend=BACKEND)
    ref = torch.compile(
        lambda q, k, v, p, s: packed_prefill_attention(q, k, v, packed_prefill_mask(p, s, 64, window), 1.0),
        backend=BACKEND,
    )
    qd, kd, vd, pd, sd = (t.to(dev) for t in (q, k, v, positions, slots))
    got = fn(qd, kd, vd, pd).cpu().float()
    err = (got[:, real] - want[:, real]).abs()

    def timeit(f, *a):
        f(*a).cpu()
        t = time.perf_counter()
        for _ in range(10):
            f(*a)[:1, :1, :1].cpu()  # one at a time: the runtime queue is short
        return (time.perf_counter() - t) / 10 * 1e3

    t_nki = timeit(fn, qd, kd, vd, pd)
    t_ref = timeit(ref, qd, kd, vd, pd, sd)
    print(f"heads {nh}/{nkv} d {d} window {window} bucket {bucket} prompts {lengths}: "
          f"max err {err.max():.4f} mean err {err.mean():.5f} | nki {t_nki:.2f} ms, torch fp32 {t_ref:.2f} ms")


if __name__ == "__main__":
    from vllm_neuron.envs import get_compile_backend_name

    BACKEND = get_compile_backend_name()
    dev = torch.device("neuron:0")
    for bucket, lengths in [(2048, [430, 900, 300, 380]), (4096, [1309, 848, 667, 1000])]:
        case(4, 2, 256, 1024, lengths, bucket, dev)
        case(4, 1, 512, None, lengths, bucket, dev)

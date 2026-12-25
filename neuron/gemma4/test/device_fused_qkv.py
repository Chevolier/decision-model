"""On a Neuron device: the nkilib QKV kernel with fused input RMSNorm, QK-norm and RoPE against the model's torch path.

    NEURON_RT_VISIBLE_CORES=0 python neuron/gemma4/test/device_fused_qkv.py

Gemma 4 31B per core (hidden 5376): TP=4 sliding layers 8 query heads and 4 KV heads of 256 (fused width 4096), TP=8
sliding 4 and 2 of 256, TP=8 global 4 and 1 of 512 with partial RoPE. The torch path is the one in model.py: input
RMSNorm, the QKV matmul, per-head RMSNorm of Q and K, RoPE. V is compared raw (its norm stays outside the kernel).
Prints the error of Q, K and V and the time of each version.
"""

import time

import torch

from gemma4_neuron.model import Gemma4RotaryEmbedding, apply_rotary_pos_emb
from gemma4_neuron.fused_qkv import fused_qkv

H, EPS = 5376, 1e-6


def _rms(x, w):
    """Gemma4RMSNorm.forward without the module."""
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + EPS)
    return w * y.to(x.dtype)


def reference(x, w_in, w_qkv, qg, kg, cos, sin, nq, nkv, d):
    t = x.shape[0]
    qkv = _rms(x, w_in) @ w_qkv
    q, k, v = torch.tensor_split(qkv, [nq * d, (nq + nkv) * d], dim=-1)
    q = _rms(q.view(t, nq, d).transpose(0, 1), qg)
    k = _rms(k.view(t, nkv, d).transpose(0, 1), kg)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v.view(t, nkv, d).transpose(0, 1)


def case(name, nq, nkv, d, theta, partial, tokens, dev):
    torch.manual_seed(0)
    lengths = [430, 900, 300, tokens - 1630]
    positions = torch.cat([torch.arange(n) for n in lengths])
    x = torch.randn(tokens, H).bfloat16()
    w_in = (1 + 0.1 * torch.randn(H)).bfloat16()
    w_qkv = (torch.randn(H, (nq + 2 * nkv) * d) / H ** 0.5).bfloat16()
    qg, kg = (1 + 0.1 * torch.randn(d)).bfloat16(), (1 + 0.1 * torch.randn(d)).bfloat16()
    rope = Gemma4RotaryEmbedding(d, theta, partial)
    cos, sin = rope(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
    args = (x, w_in, w_qkv, qg, kg, cos, sin)
    want = [t.float() for t in reference(*(a.float() for a in args), nq, nkv, d)]  # float32 on CPU

    fused = torch.compile(lambda *a: fused_qkv(*a, nq, nkv, d, EPS), backend=BACKEND)
    ref = torch.compile(lambda *a: reference(*a, nq, nkv, d), backend=BACKEND)
    dargs = [a.to(dev) for a in args]
    got = [t.cpu().float() for t in fused(*dargs)]
    old = [t.cpu().float() for t in ref(*dargs)]
    errs = []
    for label, g, o, w in zip("QKV", got, old, want):
        errs.append(f"{label} fused {(g - w).abs().max():.3f}/{(g - w).abs().mean():.4f} "
                    f"torch {(o - w).abs().max():.3f}/{(o - w).abs().mean():.4f}")

    def timeit(f):
        f(*dargs)[0].cpu()
        t = time.perf_counter()
        for _ in range(10):
            f(*dargs)[0][:1, :1, :1].cpu()
        return (time.perf_counter() - t) / 10 * 1e3

    print(f"{name}: tokens {tokens} | " + " | ".join(errs) +
          f" | fused {timeit(fused):.2f} ms, torch {timeit(ref):.2f} ms (max/mean abs error against float32)", flush=True)


if __name__ == "__main__":
    from vllm_neuron.envs import get_compile_backend_name

    BACKEND = get_compile_backend_name()
    dev = torch.device("neuron:0")
    for tokens in (2048,):
        case("TP=4 sliding", 8, 4, 256, 10000.0, 1.0, tokens, dev)
        case("TP=8 sliding", 4, 2, 256, 10000.0, 1.0, tokens, dev)
        case("TP=8 global", 4, 1, 512, 1e6, 0.25, tokens, dev)

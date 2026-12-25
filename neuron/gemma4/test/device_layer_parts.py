"""On a Neuron device: time the parts of one Gemma 4 31B prefill layer at TP=4 on 2,048 tokens, one core.

    NEURON_RT_VISIBLE_CORES=4 python neuron/gemma4/test/device_layer_parts.py

The MLP is the model's NF.mlp call (CTE MLP kernel, I split into the chunks Gemma4MLP uses at TP=4), the output
projection a bf16 matmul, the front of attention the torch path of model.py. Prints each time and its rate against
the bf16 peak of a logical core (2 physical cores).
"""

import time

import torch

H, T, I_RANK = 5376, 2048, 21504 // 4
PEAK = 2 * 83.4e12  # bf16 dense flops/s of a Trainium2 logical core at LNC=2 (667 TFLOPS per chip / 8 physical cores)


def timeit(f, *a):
    f(*a).cpu()
    t = time.perf_counter()
    for _ in range(10):
        f(*a).reshape(-1)[:1].cpu()
    return (time.perf_counter() - t) / 10


def report(name, s, flops):
    print(f"{name}: {s * 1e3:.2f} ms, {flops / 1e9:.0f} GFLOP, {flops / s / PEAK:.0%} of peak", flush=True)


if __name__ == "__main__":
    import vllm_neuron.functional as NF
    from nkilib.core.utils.common_types import ActFnType, NormType
    from vllm_neuron.envs import get_compile_backend_name

    from gemma4_neuron.model import _num_intermediate_chunks

    backend = get_compile_backend_name()
    dev = torch.device("neuron:0")
    torch.manual_seed(0)
    x = torch.randn(T, H).bfloat16().to(dev)
    ln = (1 + 0.1 * torch.randn(H)).bfloat16().to(dev)
    g = (torch.randn(H, I_RANK) / H ** 0.5).bfloat16().to(dev)
    u = (torch.randn(H, I_RANK) / H ** 0.5).bfloat16().to(dev)
    dn = (torch.randn(I_RANK, H) / I_RANK ** 0.5).bfloat16().to(dev)
    chunks = _num_intermediate_chunks(I_RANK)

    def mlp(x, g, u, dn, ln):
        step = I_RANK // chunks
        out = None
        for c in range(chunks):
            sl = slice(c * step, (c + 1) * step)
            part = NF.mlp(x, g[:, sl], u[:, sl], dn[sl, :], act_fn=ActFnType.GELU_Tanh_Approx,
                          eps=1e-6, ln_w=ln.unsqueeze(0), norm_type=NormType.RMS_NORM)
            out = part if out is None else out + part
        return out

    def mlp_torch(x, g, u, dn, ln):
        y = x.float()
        y = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * ln
        a = y @ g
        a = 0.5 * a * (1 + torch.tanh(0.7978845608 * (a + 0.044715 * a * a * a)))
        return (a * (y @ u)) @ dn

    mlp_flops = 2 * T * H * I_RANK * 3
    report(f"MLP, NF.mlp kernel in {chunks} chunk(s)", timeit(torch.compile(mlp, backend=backend), x, g, u, dn, ln), mlp_flops)
    report("MLP, torch (compiler), bf16 GELU", timeit(torch.compile(mlp_torch, backend=backend), x, g, u, dn, ln), mlp_flops)

    def mlp_model(x, g, u, dn, ln):  # Gemma4MLP._torch_mlp: float32 GELU
        y = x.float()
        y = ln * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
        a = (y @ g).float()
        a = 0.5 * a * (1.0 + torch.tanh(0.7978845608028654 * (a + 0.044715 * a * a * a)))
        return ((a * (y @ u).float()).to(x.dtype)) @ dn

    report("MLP, torch (compiler), float32 GELU (GEMMA4_PREFILL_MLP=torch)",
           timeit(torch.compile(mlp_model, backend=backend), x, g, u, dn, ln), mlp_flops)
    ref = torch.compile(mlp, backend=backend)(x, g, u, dn, ln).float().cpu()
    for name, f in (("bf16 GELU", mlp_torch), ("float32 GELU", mlp_model)):
        d = (torch.compile(f, backend=backend)(x, g, u, dn, ln).float().cpu() - ref).abs()
        print(f"  {name} against the kernel: max {d.max():.4f} mean {d.mean():.5f} (output std {ref.std():.3f})")

    wo = (torch.randn(8 * 256, H) / 2048 ** 0.5).bfloat16().to(dev)
    a = torch.randn(T, 8 * 256).bfloat16().to(dev)
    report("o_proj sliding (2048 -> 5376)", timeit(torch.compile(lambda a, w: a @ w, backend=backend), a, wo), 2 * T * 2048 * H)
    wqkv = (torch.randn(H, 4096) / H ** 0.5).bfloat16().to(dev)
    report("QKV matmul sliding (5376 -> 4096)", timeit(torch.compile(lambda a, w: a @ w, backend=backend), x, wqkv), 2 * T * H * 4096)

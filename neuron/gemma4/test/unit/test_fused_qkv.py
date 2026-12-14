# SPDX-License-Identifier: Apache-2.0
"""fused_qkv (vLLM Neuron's QKV entry point; its torch fallback on CPU) against the model's separate passes."""

import pytest
import torch

pytest.importorskip("vllm_neuron")

from gemma4_neuron.fused_qkv import fused_qkv, fused_qkv_fits
from gemma4_neuron.model import Gemma4RMSNorm, Gemma4RotaryEmbedding, apply_rotary_pos_emb

EPS = 1e-6


def _separate(x, norm, w, qn, kn, cos, sin, nq, nkv, d):
    t = x.shape[0]
    q, k, v = torch.tensor_split(norm(x) @ w, [nq * d, (nq + nkv) * d], dim=-1)
    q = qn(q.view(t, nq, d).transpose(0, 1))
    k = kn(k.view(t, nkv, d).transpose(0, 1))
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v.view(t, nkv, d).transpose(0, 1)


@pytest.mark.parametrize("nq,nkv,d,theta,partial", [(4, 2, 64, 1e4, 1.0), (2, 1, 128, 1e6, 0.25)])
def test_fused_qkv_matches_separate_passes(nq, nkv, d, theta, partial):
    torch.manual_seed(0)
    h, t = 256, 96
    positions = torch.cat([torch.arange(40), torch.arange(56)])  # two packed prompts
    x = torch.randn(t, h)
    norm, qn, kn = Gemma4RMSNorm(h, EPS, torch.float32), Gemma4RMSNorm(d, EPS, torch.float32), Gemma4RMSNorm(d, EPS, torch.float32)
    for m in (norm, qn, kn):
        m.weight.data = 1 + 0.1 * torch.randn_like(m.weight)
    w = torch.randn(h, (nq + 2 * nkv) * d) / h ** 0.5
    cos, sin = Gemma4RotaryEmbedding(d, theta, partial)(positions, device=torch.device("cpu"), dtype=torch.float32)

    want = _separate(x, norm, w, qn, kn, cos, sin, nq, nkv, d)
    got = fused_qkv(x, norm.weight, w, qn.weight, kn.weight, cos, sin, nq, nkv, d, EPS)
    for g, e in zip(got, want):
        assert g.shape == e.shape
        torch.testing.assert_close(g, e, rtol=1e-4, atol=1e-4)


def test_fits():
    assert fused_qkv_fits(8, 4, 256)  # TP=4 sliding: 4096 columns
    assert not fused_qkv_fits(8, 1, 512)  # TP=4 global: 5120
    assert fused_qkv_fits(4, 1, 512) and fused_qkv_fits(4, 2, 256)  # TP=8


def test_torch_prefill_mlp_matches_kernel_reference():
    """Gemma4MLP._torch_mlp (GEMMA4_PREFILL_MLP=torch) against NF.mlp with the fused RMSNorm (its torch path on CPU)."""
    import types

    import vllm_neuron.functional as NF
    from nkilib.core.utils.common_types import ActFnType, NormType

    from gemma4_neuron.model import Gemma4MLP

    torch.manual_seed(0)
    h, i, t = 256, 384, 64
    m = types.SimpleNamespace(gate_proj_weight=torch.randn(h, i) / h ** 0.5, up_proj_weight=torch.randn(h, i) / h ** 0.5,
                              down_proj_weight=torch.randn(i, h) / i ** 0.5)
    x, ln = torch.randn(t, h), 1 + 0.1 * torch.randn(h)
    got = Gemma4MLP._torch_mlp(m, x, ln, EPS)
    want = NF.mlp(x, m.gate_proj_weight, m.up_proj_weight, m.down_proj_weight, act_fn=ActFnType.GELU_Tanh_Approx,
                  eps=EPS, ln_w=ln.unsqueeze(0), norm_type=NormType.RMS_NORM)
    torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)

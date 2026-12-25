# SPDX-License-Identifier: Apache-2.0
"""The front of Gemma 4's prefill attention in one NKI kernel.

model.py runs the attention input as separate passes: input RMSNorm, the QKV matmul, a per-head RMSNorm of Q and K
(QK-norm), RoPE. nkilib's QKV kernel (``qkv_cte``, through ``vllm_neuron.functional.qkv_proj``) does all four in one
pass over the tokens:

- input RMSNorm: ``x * gamma / sqrt(mean(x^2) + eps)``, like ``Gemma4RMSNorm``;
- QK-norm before RoPE, the same RMSNorm per head over d_head;
- RoPE as ``x * cos + [-x2, x1] * sin``, the rotate-half form of ``apply_rotary_pos_emb``. Global layers rotate only
  a quarter of the head: their cos/sin caches span the whole head with cos = 1 and sin = 0 elsewhere, so the full-width
  kernel RoPE gives the same result.

V comes out raw; its norm (RMSNorm without a scale) stays in the model. The kernel takes a fused width of at most 4096
columns and a head dim that divides 512: at TP=4 the global layers (5120 columns) keep the torch path.
"""

import torch

MAX_FUSED_WIDTH = 4096


def fused_qkv_fits(num_q_heads, num_kv_heads, head_dim):
    return (num_q_heads + 2 * num_kv_heads) * head_dim <= MAX_FUSED_WIDTH and 512 % head_dim == 0


def fused_qkv(x, norm_weight, qkv_weight, q_gamma, k_gamma, cos, sin, num_q_heads, num_kv_heads, head_dim, eps):
    """x [T, H] (before the input norm), norm_weight [H], qkv_weight [H, (Nq + 2 Nkv) * d], q_gamma/k_gamma [d],
    cos/sin [T, d] -> q [Nq, T, d] and k [Nkv, T, d] normed and rotated, v [Nkv, T, d] raw."""
    import vllm_neuron.functional as NF
    from nkilib.core.utils.common_types import NormType

    t = x.shape[0]
    qkv = NF.qkv_proj(
        hidden=x.unsqueeze(0),
        qkv_weights=qkv_weight,
        norm_weights=norm_weight.view(1, -1),
        norm_type=NormType.RMS_NORM,
        eps=eps,
        d_head=head_dim,
        cos_cache=cos.unsqueeze(0),
        sin_cache=sin.unsqueeze(0),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
        qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
        qk_norm_pre_rope_eps=eps,
        qk_norm_pre_rope_q_gamma=q_gamma.view(1, -1),
        qk_norm_pre_rope_k_gamma=k_gamma.view(1, -1),
    ).squeeze(0)
    q, k, v = torch.tensor_split(qkv, [num_q_heads * head_dim, (num_q_heads + num_kv_heads) * head_dim], dim=-1)
    return (
        q.reshape(t, num_q_heads, head_dim).transpose(0, 1),
        k.reshape(t, num_kv_heads, head_dim).transpose(0, 1),
        v.reshape(t, num_kv_heads, head_dim).transpose(0, 1),
    )

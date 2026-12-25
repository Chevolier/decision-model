# SPDX-License-Identifier: Apache-2.0
"""Prefill attention for a step that packs several new prompts into one token row.

vLLM Neuron's scheduler normally runs one prefill per step. With packing (see ``neuron/packing.py``)
one step carries the whole prompt of several new requests, back to back, each starting at position 0,
and the padding of the bucket at the end. No request has cached tokens, so attention only needs the
K/V of this step:

- a key is visible to a query when both belong to the same prompt and the key is not after the query
  (and, on sliding layers, inside the window);
- a prompt starts where the position is 0, so the prompt id of a token is the running count of zeros;
- padding writes go to the null block (slot < block_size), so padding keys are dropped by their slot.

A one-prompt step gives exactly the causal mask of the stock full-prefill path.
"""

import torch


def packed_prefill_mask(positions, slot_mapping, block_size, sliding_window=None):
    """[T, T] bool: query row may attend to key column."""
    pos = positions.reshape(-1).to(torch.int32)
    seq = torch.cumsum((pos == 0).to(torch.int32), dim=0)
    valid = slot_mapping.reshape(-1) >= block_size
    q_pos, k_pos = pos.unsqueeze(1), pos.unsqueeze(0)
    allowed = (seq.unsqueeze(1) == seq.unsqueeze(0)) & (k_pos <= q_pos) & valid.unsqueeze(0)
    if sliding_window is not None:
        allowed = allowed & (k_pos > q_pos - sliding_window)
    # Every row keeps its diagonal, so a padding row is never all -inf (its output is not used).
    eye = torch.eye(pos.shape[0], dtype=torch.bool, device=pos.device)
    return allowed | eye


def packed_prefill_attention(q, k, v, mask, scale):
    """q [Nh, T, D], k/v [Nkv, T, D], mask [T, T] bool -> [Nh, T, D] in q's dtype.

    GQA without expanding K/V: the G query heads of a KV head are stacked along the rows. Math in
    float32, like the model's other attention paths (Gemma 4 uses scale 1.0 with QK-norm).
    """
    nh, t, d = q.shape
    nkv = k.shape[0]
    groups = nh // nkv
    qg = q.reshape(nkv, groups * t, d).float()
    scores = torch.bmm(qg, k.float().transpose(1, 2)) * scale  # [Nkv, G*T, T]
    scores = scores.masked_fill(~mask.repeat(groups, 1).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.bmm(probs, v.float())  # [Nkv, G*T, D]
    return out.reshape(nh, t, d).to(q.dtype)


def packed_prefill_bounds(positions, heads):
    """Row bounds for the NKI kernel: a query attends to rows [row - position, row]. In a packed step each prompt's
    positions count from 0 at its first row, so ``row - position`` is the first row of its own prompt; padding rows
    come after the real rows of their prompt, so causal masking keeps every real query away from them."""
    rows = torch.arange(positions.shape[0], dtype=torch.int32, device=positions.device)
    lo = rows - positions.reshape(-1).to(torch.int32)
    hi = rows + 1
    return lo.view(1, -1, 1).expand(heads, -1, 1).contiguous(), hi.view(1, -1, 1).expand(heads, -1, 1).contiguous()


def packed_prefill_attention_nki(q, k, v, positions, scale, sliding_window=None):
    """The nkilib flash attention kernel (``attention_cte``) with sequence-packing bounds: bf16 matmuls with float32
    accumulation and float32 softmax, causal tile skipping, sliding window and GQA inside the kernel. vLLM Neuron's
    ``flash_attention`` wrapper stops at head_dim 128; the kernel itself takes d <= 512, so call it directly.
    q [Nh, T, D], k/v [Nkv, T, D] -> [Nh, T, D]."""
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    if _JITTED is None:
        raise RuntimeError("GEMMA4_PACKED_ATTN=nki needs nki, nkilib and libtorch_neuronx_lite")
    lo, hi = packed_prefill_bounds(positions, q.shape[0])
    if scale != 1.0:
        q = q * scale
    return _JITTED[get_logical_nc_config()](
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        scale=1.0,
        causal_mask=True,
        sliding_window=sliding_window or 0,
        tp_q=True,
        tp_k=True,
        tp_out=False,
        cache_softmax=False,
        softmax_dtype=torch.float32,
        bound_min=lo,
        bound_max=hi,
    )



def _jit_kernel():
    # Built once at import: building it inside the traced forward leaves a guard on this global in the first graph,
    # and the next graph then needs a recompile (fail_on_recompile).
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from nkilib.core.attention.attention_cte import attention_cte
    except ImportError:
        return None
    return wrap_nki(nki.jit()(attention_cte))


_JITTED = _jit_kernel()

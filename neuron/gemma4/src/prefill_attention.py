# SPDX-License-Identifier: Apache-2.0
"""Segmented (chunked) prefill attention for Gemma 4 over the paged KV cache.

Gemma 4's head dims (256, 512) are above the 128 that vLLM Neuron's NKI attention kernels take, so the plugin's
``NF.segmented_attention`` falls back to ``_torch_segmented_attention_impl``. In every layer that fallback:

- gathers the whole block-table span (``max_model_len`` tokens) with torch indexing on views of the cache;
- expands K and V to every query head (``repeat_interleave``);
- computes over all of it in float32.

This version keeps the math (float32 scores, softmax and PV; the same causal and sliding-window masks) and changes
what it reads:

1. The cache is read with the NKI gather kernel (``kv_write.gather_kv``), ordered after this step's cache write.
   This is the same way the decode path reads it, so no torch op reads a view of the cache.
2. A sliding-window layer gathers only the blocks its queries can see: about ``sliding_window + S_q`` tokens,
   starting at the block of ``prior - sliding_window + 1``. The span is static (it depends only on the bucket),
   and the start block is a tensor.
3. GQA is grouped: queries are viewed as ``[kv_heads, groups * S_q, D]``, so K and V are never expanded.

Masked positions get probability exactly 0, so the outputs equal the fallback's up to the order of float32 sums
(``test/unit/test_prefill_attention.py``).
"""

import torch

from .kv_write import gather_kv


def window_span_blocks(sliding_window: int, s_q: int, block_size: int, max_blocks: int) -> int:
    """Blocks that cover every key a segment of ``s_q`` queries can see in a window of ``sliding_window``."""
    need = sliding_window - 1 + s_q  # keys from first_query - (window - 1) to last_query
    return min(max_blocks, -(-need // block_size) + 1)  # +1: the span need not start on a block boundary


def segmented_prefill_attention(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    kv_dims: tuple,
    block_table: torch.Tensor,
    prior_tokens: torch.Tensor,
    block_size: int,
    scale: float,
    sliding_window: int | None = None,
    after: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention of one sequence's prefill segment over its cached prefix and itself.

    Args:
        q: ``[Nh, S_q, D]`` queries of this rank (head ``h`` uses KV head ``h // groups``).
        kv_flat, kv_dims: the layer's flat cache and ``(n_blocks, kv_heads, block_size, D)``; this step's K/V rows
            are already written.
        block_table: ``[1, max_blocks]`` block ids of the sequence (unallocated: -1 or 0).
        prior_tokens: tokens before this segment (a tensor; any shape, first element used).
        sliding_window: window of a local layer, or None for a global layer.
        after: the token returned by ``write_kv``, so the gather starts after the write.

    Returns:
        ``[Nh, S_q, D]`` in ``q.dtype``.
    """
    n_heads, s_q, d = q.shape
    kv_heads = kv_dims[1]
    groups = n_heads // kv_heads
    max_blocks = block_table.shape[1]
    bt = block_table[0].clamp_min(0)
    prior = prior_tokens.reshape(-1)[0].to(torch.int64)

    if sliding_window:
        nb = window_span_blocks(sliding_window, s_q, block_size, max_blocks)
        first = torch.div(prior - (sliding_window - 1), block_size, rounding_mode="floor")
        start = first.clamp(min=0, max=max_blocks - nb)
        ids = bt[start + torch.arange(nb, device=bt.device)]
        k_pos0 = start * block_size
    else:
        nb = max_blocks
        ids = bt
        k_pos0 = torch.zeros((), dtype=torch.int64, device=bt.device)
    span = nb * block_size

    k_blocks, v_blocks = gather_kv(kv_flat, ids.to(torch.int64), kv_dims, after=after)  # [nb, kvh, bs, D]
    k = k_blocks.permute(1, 0, 2, 3).reshape(kv_heads, span, d)
    v = v_blocks.permute(1, 0, 2, 3).reshape(kv_heads, span, d)

    q_pos = prior + torch.arange(s_q, device=q.device, dtype=torch.int64).unsqueeze(1)  # [S_q, 1]
    k_pos = k_pos0 + torch.arange(span, device=q.device, dtype=torch.int64).unsqueeze(0)  # [1, span]
    allowed = k_pos <= q_pos
    if sliding_window:
        allowed = allowed & (k_pos > q_pos - sliding_window)
    allowed = allowed.repeat(groups, 1)  # [groups * S_q, span], row g * S_q + s

    qg = q.reshape(kv_heads, groups * s_q, d)  # heads are kv-major: h = kv * groups + g
    scores = torch.bmm(qg.float(), k.float().transpose(1, 2)) * scale
    scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    out = torch.bmm(probs, v.float())  # [kvh, groups * S_q, D]
    return out.reshape(n_heads, s_q, d).to(q.dtype)

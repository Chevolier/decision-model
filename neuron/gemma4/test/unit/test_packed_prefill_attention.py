# SPDX-License-Identifier: Apache-2.0
"""Packed prefill attention gives each prompt the same output as running it alone (CPU)."""

import pytest
import torch

from gemma4_neuron.packed_prefill_attention import packed_prefill_attention, packed_prefill_mask


def _alone(q, k, v, window, scale):
    t = q.shape[1]
    i = torch.arange(t)
    mask = i.unsqueeze(0) <= i.unsqueeze(1)
    if window is not None:
        mask = mask & (i.unsqueeze(1) - i.unsqueeze(0) < window)
    groups = q.shape[0] // k.shape[0]
    ke, ve = k.repeat_interleave(groups, 0).float(), v.repeat_interleave(groups, 0).float()
    s = (q.float() @ ke.transpose(1, 2)) * scale
    s = s.masked_fill(~mask, float("-inf"))
    return (torch.softmax(s, -1) @ ve).to(q.dtype)


@pytest.mark.parametrize("window", [None, 64])
@pytest.mark.parametrize("lengths", [[200], [37, 1, 150, 90], [1], [128, 128]])
def test_each_prompt_matches_running_alone(lengths, window):
    torch.manual_seed(0)
    nkv, groups, d, bs, bucket = 2, 4, 64, 32, 512
    real = sum(lengths)
    positions = torch.cat([torch.arange(n) for n in lengths] + [torch.full((bucket - real,), lengths[-1] - 1)])
    slots = torch.cat([torch.arange(real) + bs, torch.zeros(bucket - real, dtype=torch.long)])
    q = torch.randn(nkv * groups, bucket, d).bfloat16()
    k = torch.randn(nkv, bucket, d).bfloat16()
    v = torch.randn(nkv, bucket, d).bfloat16()

    mask = packed_prefill_mask(positions, slots, bs, window)
    got = packed_prefill_attention(q, k, v, mask, 0.125)
    assert got.shape == q.shape and torch.isfinite(got.float()).all()

    start = 0
    for n in lengths:
        sl = slice(start, start + n)
        ref = _alone(q[:, sl], k[:, sl], v[:, sl], window, 0.125)
        torch.testing.assert_close(got[:, sl].float(), ref.float(), rtol=0, atol=2e-2)
        start += n


@pytest.mark.parametrize("window", [None, 64])
@pytest.mark.parametrize("lengths", [[200], [37, 1, 150, 90], [128, 128]])
@pytest.mark.parametrize("pad_after", [-1, 0])  # the runner may put the bucket padding after any prompt
def test_kernel_bounds_match_packed_mask(lengths, window, pad_after):
    """attention_cte's reference (causal + sliding window + bound_min/bound_max on rows) with packed_prefill_bounds
    gives the packed attention on every real row."""
    from vllm_neuron.functional.attention.attention_cte import _torch_attention_impl

    from gemma4_neuron.packed_prefill_attention import packed_prefill_bounds

    torch.manual_seed(0)
    nkv, groups, d, bs, bucket = 2, 2, 32, 32, 512
    pad = bucket - sum(lengths)
    pos, slots, real = [], [], []
    for j, n in enumerate(lengths):
        pos += list(range(n)); real += [True] * n
        if j == (pad_after % len(lengths)):
            pos += [n - 1] * pad; real += [False] * pad
    positions = torch.tensor(pos)
    real = torch.tensor(real)
    slots = torch.where(real, torch.arange(bucket) + bs, torch.zeros(bucket, dtype=torch.long))
    q = torch.randn(nkv * groups, bucket, d)
    k = torch.randn(nkv, bucket, d)
    v = torch.randn(nkv, bucket, d)

    mask = packed_prefill_mask(positions, slots, bs, window)
    want = packed_prefill_attention(q, k, v, mask, 1.0)
    lo, hi = packed_prefill_bounds(positions, nkv * groups)
    got = _torch_attention_impl(
        q, k, v, 1.0, causal_mask=True, sliding_window=window or 0, tp_q=True, tp_k=True, tp_out=False,
        bound_min=lo, bound_max=hi,
    )
    torch.testing.assert_close(got[:, real], want[:, real], rtol=1e-4, atol=1e-4)

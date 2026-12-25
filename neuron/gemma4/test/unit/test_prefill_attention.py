# SPDX-License-Identifier: Apache-2.0
"""segmented_prefill_attention against vLLM Neuron's torch fallback for segmented attention, on CPU.

Run with ``VLLM_NEURON_CPU_MODE=1`` (gather_kv then reads the cache with index_select).
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("VLLM_NEURON_CPU_MODE") != "1", reason="needs VLLM_NEURON_CPU_MODE=1"
)


@pytest.mark.parametrize(
    "kv_heads,groups,dh,bs,window,s_q,prior",
    [
        (4, 2, 256, 32, 1024, 128, 0),  # sliding layer, first segment
        (4, 2, 256, 32, 1024, 512, 1500),  # sliding, window starts inside the prefix, mid-block
        (4, 2, 256, 32, 1024, 256, 37),  # sliding, short prefix (a cached system prompt)
        (1, 8, 512, 64, None, 128, 0),  # global layer
        (1, 8, 512, 64, None, 512, 700),  # global, with a prefix
    ],
)
def test_matches_plugin_fallback(kv_heads, groups, dh, bs, window, s_q, prior):
    from vllm_neuron.functional.attention.attention_segmented_cte import _torch_segmented_attention_impl

    from gemma4_neuron.prefill_attention import segmented_prefill_attention

    torch.manual_seed(0)
    max_blocks, n_blocks = 4096 // bs, 4096 // bs + 8
    planes = torch.randn(2, n_blocks, kv_heads, bs, dh).bfloat16()
    flat = planes.reshape(-1).clone()
    used = -(-(prior + s_q) // bs)
    perm = torch.randperm(n_blocks - 1)[:used] + 1  # block 0 is the null block
    block_table = torch.zeros(1, max_blocks, dtype=torch.int64)
    block_table[0, :used] = perm
    q = torch.randn(kv_heads * groups, s_q, dh).bfloat16()
    prior_t = torch.full((kv_heads * groups, 1), prior, dtype=torch.int32)

    ref = _torch_segmented_attention_impl(
        q, planes[0], planes[1], block_table, prior_t, block_size=bs, kv_segment_size=s_q,
        scale=1.0, tp_q=True, tp_out=False, sliding_window=window,
    )
    got = segmented_prefill_attention(
        q, flat, (n_blocks, kv_heads, bs, dh), block_table, prior_t, bs, 1.0, sliding_window=window,
    )
    assert got.shape == ref.shape and got.dtype == ref.dtype
    torch.testing.assert_close(got.float(), ref.float(), rtol=0, atol=1e-2)
    assert (got.float() - ref.float()).abs().mean() < 1e-4  # differences are bf16 rounding of a few outputs


def test_window_span_blocks():
    from gemma4_neuron.prefill_attention import window_span_blocks

    assert window_span_blocks(1024, 512, 32, 128) == 49  # ceil(1535 / 32) + 1
    assert window_span_blocks(1024, 2048, 32, 128) == 97  # ceil(3071 / 32) + 1
    assert window_span_blocks(1024, 4096, 32, 128) == 128  # capped at the table

# SPDX-License-Identifier: Apache-2.0
"""Row padding of prefill calls for packed prefill (CPU, no vLLM Neuron needed)."""

import torch

from gemma4_neuron.packing import PackedPrefillModel, pad_prefill_kwargs


def _kwargs(n_reqs, tokens):
    bt = torch.arange(n_reqs * 4).reshape(n_reqs, 4)
    layer = {"block_table_tensor": bt, "full_block_table_tensor": bt.clone(), "block_size": 32}
    return dict(
        input_ids=torch.ones(tokens, dtype=torch.int32),
        sampling_positions=torch.arange(n_reqs) * 10 + 9,
        sampling_params=torch.tensor([[0, 1.0, 1.0]] * n_reqs),
        logit_mask=None,
        spec_decode_metadata=None,
        attn_metadata={"layers.0.self_attn": layer, "layers.1.self_attn": dict(layer)},
    )


def test_prefill_rows_are_padded_and_tables_stay_shared():
    kw = _kwargs(3, 512)
    assert pad_prefill_kwargs(kw, 8) == 3
    assert kw["sampling_positions"].tolist() == [9, 19, 29, 29, 29, 29, 29, 29]
    assert kw["sampling_params"].shape == (8, 3)
    l0, l1 = kw["attn_metadata"]["layers.0.self_attn"], kw["attn_metadata"]["layers.1.self_attn"]
    assert l0["block_table_tensor"].shape == (8, 4) and l0["block_table_tensor"][3:].eq(0).all()
    assert l0["block_table_tensor"] is l1["block_table_tensor"]  # one tensor for all layers, as before
    assert l0["full_block_table_tensor"] is not l0["block_table_tensor"]  # distinct, as the runner needs


def test_decode_and_full_calls_are_untouched():
    kw = _kwargs(4, 4)  # decode: one token per request
    assert pad_prefill_kwargs(kw, 8) is None and kw["sampling_positions"].shape == (4,)
    kw = _kwargs(8, 1024)  # already P rows: nothing to pad, max_query_len still set to the bucket
    kw["attn_metadata"]["layers.0.self_attn"]["max_query_len"] = 300
    assert pad_prefill_kwargs(kw, 8) == 8 and kw["sampling_positions"].shape == (8,)
    assert kw["attn_metadata"]["layers.0.self_attn"]["max_query_len"] == 1024


def test_wrapper_cuts_outputs_back():
    seen = {}

    def model(**kw):
        seen["rows"] = kw["sampling_positions"].shape[0]
        rows = seen["rows"]
        return torch.zeros(rows, 1, dtype=torch.int32), torch.zeros(rows, 16)

    tokens, logits = PackedPrefillModel(model, 8)(**_kwargs(2, 256))
    assert seen["rows"] == 8 and tokens.shape == (2, 1) and logits.shape == (2, 16)
    tokens, _ = PackedPrefillModel(model, 8)(**_kwargs(4, 4))
    assert seen["rows"] == 4 and tokens.shape == (4, 1)


def test_scheduler_pads_the_step_once(monkeypatch):
    import types

    from gemma4_neuron import packing
    from vllm_neuron.utils.bucket_utils import get_bucket_for_count

    buckets = [128, 256, 512, 1024, 2048, 4096]

    class Base:
        def __init__(self):
            self.num_batched_tokens_buckets = buckets

        def _calculate_padded_count(self, n):
            return get_bucket_for_count(n, buckets)

        def can_schedule(self, request):
            return len(self.waiting) < self.max_prefills_per_batch

        def _apply_padding_and_log_stats(self, out):  # the stock rule: each prefill to its own bucket
            out.num_scheduled_tokens_padded = {r: self._calculate_padded_count(n) for r, n in out.num_scheduled_tokens.items()}
            return out

    fake = types.SimpleNamespace(NeuronScheduler=Base)
    monkeypatch.setattr(packing, "PACK", 8)
    monkeypatch.setitem(__import__("sys").modules, "vllm_neuron.vllm.core.scheduler", fake)
    packing._patch_scheduler()
    s = Base()
    assert s.max_prefills_per_batch == 8

    out = s._apply_padding_and_log_stats(types.SimpleNamespace(num_scheduled_tokens={"a": 300, "b": 900, "c": 40}))
    assert out.num_scheduled_tokens_padded == {"a": 300, "b": 900 + (2048 - 1240), "c": 40}
    out = s._apply_padding_and_log_stats(types.SimpleNamespace(num_scheduled_tokens={"a": 300}))
    assert out.num_scheduled_tokens_padded == {"a": 512}


    # Admission stops at GEMMA4_PACK_TOKENS, but a long prompt alone is always admitted.
    req = lambda n: types.SimpleNamespace(num_tokens=n, num_computed_tokens=0)
    monkeypatch.setattr(packing, "PACK_TOKENS", 2048)
    s.waiting = []
    assert s.can_schedule(req(3000))
    s.waiting = [req(900), req(700)]
    assert s.can_schedule(req(400)) and not s.can_schedule(req(500))
    s.waiting = [req(100)] * 8
    assert not s.can_schedule(req(10))  # the stock limit of P prefills still holds

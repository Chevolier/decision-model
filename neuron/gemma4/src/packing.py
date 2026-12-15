# SPDX-License-Identifier: Apache-2.0
"""Pack several new prompts into one prefill step on vLLM Neuron.

vLLM Neuron runs one prefill per step (``NeuronScheduler.max_prefills_per_batch = 1``). A decision
request is a single prefill (``max_tokens=1``), so throughput is flat with concurrency and a
512-token prompt runs at about 80% of the per-token speed of a 2048-token step. With
``GEMMA4_PACK_PREFILLS=P`` (P > 1) this module:

- lets the scheduler put up to P waiting requests, and up to ``GEMMA4_PACK_TOKENS`` tokens (2048), into one
  prefill step, and pads the step once:
  the request with the longest prompt takes the padding up to the bucket of the total;
- pads every prefill call to the model to P request rows (sampling positions, sampling params,
  logit mask, block tables) and cuts the outputs back to the real rows, so each token bucket still
  has exactly one compiled graph (serving runs under ``fail_on_recompile``);
- relies on the model's full-prefill attention (``packed_prefill_attention.py``) to keep the
  prompts apart.

It needs single-shot prefill with no cached tokens: ``--max-num-batched-tokens`` equal to
``--max-model-len``, ``--no-enable-prefix-caching`` and ``--no-enable-chunked-prefill``.
``install()`` checks nothing of that; ``neuron/serve_gemma4_decision.sh`` sets it.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)

PACK = int(os.environ.get("GEMMA4_PACK_PREFILLS", "1"))
# Stop adding prompts to a step past this many tokens (a single prompt can still be longer). Steps of 1024-2048 tokens
# have the best tokens/s on TP=8; a fuller 4096 step is slower per token and pads more.
PACK_TOKENS = int(os.environ.get("GEMMA4_PACK_TOKENS", "2048"))
# GEMMA4_PACK_LOG=N: every N prefill steps, log how many prompts and tokens the steps carried (0: off).
PACK_LOG = int(os.environ.get("GEMMA4_PACK_LOG", "0"))
_PREFILL_MIN_TOKENS = 128  # the smallest prefill bucket; decode steps carry a few tokens


def _pad_rows(t, rows):
    """Repeat the last row of ``t`` until it has ``rows`` rows."""
    n = t.shape[0]
    if n >= rows:
        return t
    # Built on the host: the Neuron device rejects cat of an expanded (non-contiguous) view.
    c = t.cpu()
    return torch.cat([c, c[-1:].repeat(rows - n, *([1] * (c.dim() - 1)))], dim=0).to(t.device)


def _cut_rows(out, n, rows):
    if isinstance(out, torch.Tensor):
        return out[:n] if out.dim() > 0 and out.shape[0] == rows else out
    if isinstance(out, tuple):
        return tuple(_cut_rows(o, n, rows) for o in out)
    if isinstance(out, list):
        return [_cut_rows(o, n, rows) for o in out]
    return out


def pad_prefill_kwargs(kwargs, rows):
    """Pad the per-request inputs of a prefill call to ``rows`` rows. Returns the real row count,
    or None when the call is not a prefill (left unchanged)."""
    sp = kwargs.get("sampling_positions")
    ids = kwargs.get("input_ids")
    if sp is None or ids is None or ids.shape[0] < _PREFILL_MIN_TOKENS or sp.shape[0] > rows:
        return None
    if kwargs.get("spec_decode_metadata") is not None:
        return None
    n = sp.shape[0]
    kwargs["sampling_positions"] = _pad_rows(sp, rows)
    for key in ("sampling_params", "logit_mask"):
        if isinstance(kwargs.get(key), torch.Tensor):
            kwargs[key] = _pad_rows(kwargs[key], rows)
    meta = kwargs.get("attn_metadata")
    if isinstance(meta, dict):
        padded = {}  # layers share block tables; pad each tensor once and keep the sharing
        new_meta = {}
        for name, layer in meta.items():
            if not isinstance(layer, dict):
                new_meta[name] = layer
                continue
            layer = dict(layer)
            # The graph only tests max_query_len for prefill against decode, but Dynamo guards its value. A packed
            # step has several shorter prompts, so give the bucket size, as in the one-prompt warmup.
            if "max_query_len" in layer:
                layer["max_query_len"] = ids.shape[0]
            for key in ("block_table_tensor", "full_block_table_tensor"):
                t = layer.get(key)
                if isinstance(t, torch.Tensor) and t.shape[0] == n < rows:
                    if id(t) not in padded:
                        # Extra rows point at the null block; nothing reads them.
                        c = t.cpu()
                        extra = torch.zeros((rows - n, *c.shape[1:]), dtype=c.dtype)
                        padded[id(t)] = torch.cat([c, extra], dim=0).to(t.device)
                    layer[key] = padded[id(t)]
            new_meta[name] = layer
        kwargs["attn_metadata"] = new_meta
    return n


class PackedPrefillModel:
    """Wraps the compiled model; prefill calls run with ``rows`` request rows."""

    def __init__(self, model, rows):
        object.__setattr__(self, "_packed_inner", model)
        object.__setattr__(self, "_packed_rows", rows)

    def __call__(self, *args, **kwargs):
        n = pad_prefill_kwargs(kwargs, self._packed_rows)
        out = self._packed_inner(*args, **kwargs)
        return out if n is None else _cut_rows(out, n, self._packed_rows)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_packed_inner"), name)

    def __setattr__(self, name, value):
        setattr(self._packed_inner, name, value)


def _patch_scheduler():
    from vllm_neuron.vllm.core import scheduler as sched_mod

    cls = sched_mod.NeuronScheduler
    if getattr(cls, "_gemma4_packing", False):
        return
    init, apply, can_schedule = cls.__init__, cls._apply_padding_and_log_stats, cls.can_schedule

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.max_prefills_per_batch = PACK
        logger.info("Gemma 4 packing: up to %d prefills per step", PACK)

    def _apply_padding_and_log_stats(self, scheduler_output):
        out = apply(self, scheduler_output)
        padded = out.num_scheduled_tokens_padded
        real = out.num_scheduled_tokens
        # A Neuron step is all prefills or all decodes, and a prefill is padded to a bucket (>= 128).
        prefills = list(padded) if any(p >= _PREFILL_MIN_TOKENS for p in padded.values()) else []
        if PACK_LOG and prefills:
            _log_step(self, len(prefills), sum(real[r] for r in prefills))
        if len(prefills) > 1:
            total = sum(real[r] for r in prefills)
            bucket = self._calculate_padded_count(total)
            for r in prefills:
                padded[r] = real[r]
            padded[max(prefills, key=lambda r: real[r])] += bucket - total
        return out

    stats = {"steps": 0, "prompts": {}, "tokens": 0, "why": {}}

    def _log_step(self, n, tokens):  # nosemgrep -- called above in this function
        stats["steps"] += 1
        stats["prompts"][n] = stats["prompts"].get(n, 0) + 1
        stats["tokens"] += tokens
        why = ("kv_cap" if self._kv_in_use_for_admission() >= self._max_kv_concurrent else
               "capacity" if self.at_capacity else "queue_empty" if not self.holdback_queue else "tokens_or_other")
        stats["why"][why] = stats["why"].get(why, 0) + 1
        if stats["steps"] % PACK_LOG == 0:
            logger.info("Gemma 4 packing, last %d prefill steps: prompts per step %s, %.0f tokens per step, "
                        "after the step: %s (running %d, held back %d, KV in use %d of cap %d)", PACK_LOG,
                        dict(sorted(stats["prompts"].items())), stats["tokens"] / PACK_LOG, stats["why"],
                        len(self.running), len(self.holdback_queue), self._kv_in_use_for_admission(),
                        self._max_kv_concurrent)
            stats.update(steps=0, prompts={}, tokens=0, why={})

    def _new_tokens(request):
        return request.num_tokens - request.num_computed_tokens

    def can_schedule_(self, request):
        # schedule() restores waiters one by one while this holds; self.waiting holds the ones restored so far.
        if self.waiting and sum(_new_tokens(r) for r in self.waiting) + _new_tokens(request) > PACK_TOKENS:
            return False
        return can_schedule(self, request)

    cls.__init__ = __init__
    cls.can_schedule = can_schedule_
    cls._apply_padding_and_log_stats = _apply_padding_and_log_stats
    cls._gemma4_packing = True


def _patch_runner():
    from vllm_neuron.vllm.worker import neuron_model_runner as runner_mod

    cls = runner_mod.NeuronModelRunner
    if getattr(cls, "_gemma4_packing", False):
        return
    compile_model = cls._compile_model

    def _compile_model(self, model):
        compiled = compile_model(self, model)
        if getattr(self, "supports_mm_inputs", False):
            return compiled
        return PackedPrefillModel(compiled, PACK)

    cls._compile_model = _compile_model
    cls._gemma4_packing = True


def install():
    if PACK <= 1:
        return
    _patch_scheduler()
    _patch_runner()

"""Merge a `swift sft` LoRA checkpoint into the base weights, for serving on Trainium (vLLM Neuron has no LoRA path for
the contrib Gemma 4 model).

    python neuron/merge_lora.py --base ~/models/gemma-4-31B-it --adapter checkpoints/<run>/checkpoint-1500 \
        --out ~/models/gemma4-31b-decision

For every LoRA pair the base weight becomes W + s * B @ A (s = lora_alpha / r, or lora_alpha / sqrt(r) with rsLoRA),
computed in float32 and stored in the base dtype. Tensors are streamed into new shards (`--shard-gb`), so host memory
stays near one shard. Every file of the base directory except its weights is copied (config, tokenizer, chat template),
and the adapter's scoring_head.json (the letter biases and fitted temperatures) is copied next to them, for
`decision_client.py --head`. Adapter key prefixes (peft's `base_model.model.`, ms-swift's wrapper) are matched by the
longest suffix that names a base weight. Only plain LoRA on linear weights is supported (no DoRA, no modules_to_save).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path


# A model trained as its text-only class names the decoder `model.layers.*`, while the checkpoint of the multimodal
# class (Qwen3.5, Gemma 4) stores it as `model.language_model.layers.*`.
TEXT_PREFIXES = ("model.language_model.", "language_model.model.", "language_model.")


def base_weight_key(lora_key: str, base_keys: set[str]) -> str:
    """`...<module>.lora_A.weight` -> the base checkpoint's `<module>.weight`: the longest suffix of the module path
    that is a base key, else the path with its text-model prefix `model.` replaced by the multimodal one. A plain
    suffix match is not enough: `layers.0.mlp.down_proj` also names Qwen3.5's `mtp.layers.0.mlp.down_proj`."""
    module = lora_key.split(".lora_A.")[0].split(".lora_B.")[0]
    parts = module.split(".")
    for i in range(len(parts)):
        for cand in (".".join(parts[i:]) + ".weight", ".".join(parts[i:]) + ".base_layer.weight"):
            if cand in base_keys:
                return cand
    for i in range(len(parts)):
        if parts[i] == "model" and i + 1 < len(parts) and parts[i + 1] == "layers":
            rest = ".".join(parts[i + 1:])
            hits = [p + rest + ".weight" for p in TEXT_PREFIXES if p + rest + ".weight" in base_keys]
            if len(hits) == 1:
                return hits[0]
            if hits:
                raise KeyError(f"LoRA tensor {lora_key} matches several base weights: {hits}")
    raise KeyError(f"no base weight for LoRA tensor {lora_key}")


def lora_scale(cfg: dict) -> float:
    r, alpha = int(cfg["r"]), float(cfg.get("lora_alpha", cfg["r"]))
    return alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r


def merge(base: Path, adapter: Path, out: Path, shard_gb: float = 5.0) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg = json.loads((adapter / "adapter_config.json").read_text())
    if cfg.get("use_dora"):
        raise ValueError("DoRA adapters are not supported")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("per-module rank or alpha patterns are not supported")
    scale = lora_scale(cfg)

    index_file = base / "model.safetensors.index.json"
    if index_file.exists():
        weight_map = json.loads(index_file.read_text())["weight_map"]
    else:
        with safe_open(base / "model.safetensors", "pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
    base_keys = set(weight_map)

    lora: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(adapter / "adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            if ".lora_A." in k or ".lora_B." in k:
                lora.setdefault(base_weight_key(k, base_keys), {})["A" if ".lora_A." in k else "B"] = f.get_tensor(k)
            elif "scoring_head" not in k:
                raise ValueError(f"unsupported adapter tensor {k} (modules_to_save?)")
    for k, ab in lora.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"{k}: LoRA A or B missing")

    out.mkdir(parents=True, exist_ok=True)
    for p in base.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != index_file.name:
            shutil.copy2(p, out / p.name)
    # scoring_head.json holds the letter ids, biases and temperatures. scoring_head.safetensors is not copied: vLLM
    # loads every *.safetensors of a model without an index, and its `bias` tensor is not a model weight.
    if (adapter / "scoring_head.json").exists():
        shutil.copy2(adapter / "scoring_head.json", out / "scoring_head.json")

    new_map, shard, shard_bytes, n_shard, merged = {}, {}, 0, 0, 0
    limit = int(shard_gb * 2**30)

    def flush():
        nonlocal shard, shard_bytes, n_shard
        if shard:
            n_shard += 1
            name = f"model-{n_shard:05d}.safetensors"
            save_file(shard, str(out / name), metadata={"format": "pt"})
            new_map.update({k: name for k in shard})
            shard, shard_bytes = {}, 0

    for file in sorted(set(weight_map.values())):
        with safe_open(base / file, "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k in lora:
                    a, b = lora[k]["A"].float(), lora[k]["B"].float()
                    t = (t.float() + scale * (b @ a)).to(t.dtype)
                    merged += 1
                nbytes = t.numel() * t.element_size()
                if shard and shard_bytes + nbytes > limit:
                    flush()
                shard[k] = t.contiguous()
                shard_bytes += nbytes
    flush()
    if n_shard == 1:  # a single file keeps the plain name
        (out / "model-00001.safetensors").rename(out / "model.safetensors")
        new_map = {k: "model.safetensors" for k in new_map}
    else:
        total = sum((out / n).stat().st_size for n in set(new_map.values()))
        (out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": new_map}, indent=2) + "\n")
    return {"merged_weights": merged, "lora_pairs": len(lora), "scale": scale, "shards": n_shard}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--adapter", required=True, type=Path, help="a swift sft checkpoint (adapter_model.safetensors)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shard-gb", type=float, default=5.0)
    a = ap.parse_args()
    print(json.dumps(merge(a.base, a.adapter, a.out, a.shard_gb), indent=2))


if __name__ == "__main__":
    main()

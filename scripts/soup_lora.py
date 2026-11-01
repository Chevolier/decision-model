"""Average several LoRA decision checkpoints in weight space ("model soup"), exactly.

    python scripts/soup_lora.py --checkpoints ckpt_seed0 ckpt_seed1 ckpt_seed2 --out checkpoints/<run>_soup

Averaging LoRA A and B matrices separately does not average the weight updates (mean(B) mean(A) != mean(BA)), so
the adapters are concatenated instead, as Jeff 1.1 does: A = [A_1; ...; A_n] and B = [B_1, ..., B_n] / n give a
rank n*r adapter whose update B A = (1/n) sum_i B_i A_i is exactly the mean update. lora_alpha is multiplied by n so
the scaling alpha / r stays the same. The head's letter biases are averaged; its temperatures are reset to 1 (fit
them afterwards, e.g. with scripts/score_decision_sets.py). Every run must share the base model and LoRA config.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cks = [Path(c) for c in a.checkpoints]
    n = len(cks)
    configs = [json.load(open(c / "adapter_config.json")) for c in cks]
    for cfg in configs[1:]:
        for key in ("r", "lora_alpha", "target_modules", "use_rslora", "use_dora", "base_model_name_or_path"):
            if cfg.get(key) != configs[0].get(key):
                raise SystemExit(f"adapter configs differ in {key}: {cfg.get(key)} vs {configs[0].get(key)}")
    if configs[0].get("use_rslora") or configs[0].get("use_dora"):
        raise SystemExit("rsLoRA / DoRA adapters cannot be concatenated this way")

    states = [load_file(str(c / "adapter_model.safetensors")) for c in cks]
    soup = {}
    for key in states[0]:
        tensors = [s[key] for s in states]
        if "lora_A" in key:
            soup[key] = torch.cat(tensors, dim=0)                       # [n*r, in]
        elif "lora_B" in key:
            soup[key] = torch.cat(tensors, dim=1) / n                   # [out, n*r]
        else:
            soup[key] = torch.stack([t.float() for t in tensors]).mean(0).to(tensors[0].dtype)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(soup, str(out / "adapter_model.safetensors"))
    cfg = dict(configs[0], r=configs[0]["r"] * n, lora_alpha=configs[0]["lora_alpha"] * n)
    json.dump(cfg, open(out / "adapter_config.json", "w"), indent=2)

    heads = [load_file(str(c / "scoring_head.safetensors")) for c in cks]
    save_file({k: torch.stack([h[k].float() for h in heads]).mean(0).to(heads[0][k].dtype) for k in heads[0]},
              str(out / "scoring_head.safetensors"))
    metas = [json.load(open(c / "scoring_head.json")) for c in cks]
    meta = dict(metas[0])
    meta["bias"] = [sum(m["bias"][i] for m in metas) / n for i in range(len(metas[0]["bias"]))]
    meta["head_temperature"] = 1.0
    meta["temperatures"] = {k: 1.0 for k in metas[0]["temperatures"]}
    meta["soup"] = [str(c.resolve()) for c in cks]
    json.dump(meta, open(out / "scoring_head.json", "w"), indent=2)
    for name in ("additional_config.json", "args.json", "README.md"):
        if (cks[0] / name).exists():
            shutil.copy(cks[0] / name, out / name)
    print(f"soup of {n} checkpoints -> {out} (LoRA rank {cfg['r']}, alpha {cfg['lora_alpha']})")


if __name__ == "__main__":
    main()

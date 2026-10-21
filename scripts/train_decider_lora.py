"""LoRA fine-tune of a chat model on decider's decision mixture, in decider's chat layout, data-parallel over GPUs.

    torchrun --nproc_per_node 8 scripts/train_decider_lora.py --model /path/to/Qwen3.5-9B \
        --data data/decider/mixture_full.pkl --out runs/qwen35_9b_lora32

It reuses the decider recipe (the vendored repository in ./decider): the mixture from `python -m decider.data.mixture`,
its prompt builder (decider.prompt.build), length-bucketed batches, collate, and its readout: the hidden state at each
"Answer: (" slot times the LM-head rows of the option letters gives one logit per option, and the loss is cross-entropy
over the options (optionally + Brier). What differs from decider/train.py:

- LoRA (peft) on the attention and MLP projections and on the linear-attention projections of Qwen3.5's Gated DeltaNet
  layers. The base weights and the LM head stay frozen.
- Data parallel (torchrun + DDP). Every rank builds the same batch list from the same seed and takes every world-th batch.
- The chat layout ("layout": "chat"): each prompt is wrapped in the tokenizer's chat template with thinking off, and the
  answer pieces sit in the assistant turn. This is decider's layout for post-trained models.
- A step budget with Jeff's schedule (Releasing the Inner Jev): linear warm-up, constant, cosine to zero at --max_steps.
  Only --train_examples examples of the shuffled mixture are tokenized.

Writes <out>/adapter (peft), <out>/model (merged weights, the tokenizer and decider_config.json), train.log and hist.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "decider"))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from decider import data as D  # noqa: E402
from decider.data.augment import build_label_pool, none_augment  # noqa: E402
from decider.evaluate import aggregate, run_eval  # noqa: E402
from decider.model import cap_logits, collate, softcap_value  # noqa: E402
from decider.prompt import MAX_OPTIONS, build, chat_template, letter_ids  # noqa: E402
from decider.train import batches_by_tokens  # noqa: E402

# Attention and MLP projections, plus the Gated DeltaNet projections; without the last five, LoRA would reach only the
# 8 full-attention layers of Qwen3.5-9B's 32.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]


class LoraDecisionModel(nn.Module):
    """decider.model.DecisionModel with LoRA adapters: the same slot_logits, so decider.evaluate.run_eval scores it."""

    def __init__(self, path: str, r: int, alpha: int, dropout: float, targets: list[str], grad_ckpt: bool = True):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)              # as decider.model: wrong for masked attention on Blackwell
        self.tok = AutoTokenizer.from_pretrained(path)
        lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        lm.config.use_cache = False
        if grad_ckpt:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Kept outside the module tree (a list is not registered), so the parameters appear once, under self.lm.
        self._body = [lm.model]
        self._head = [lm.lm_head]
        config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=targets, bias="none")
        self.lm = get_peft_model(lm, config)                           # injects LoRA layers into lm.model in place
        self.register_buffer("letters", torch.tensor(letter_ids(self.tok)), persistent=False)
        self.softcap = softcap_value(lm.config)

    def slot_logits(self, input_ids, attention_mask, slot_idx, slot_batch, nopts):
        """As decider.model.DecisionModel.slot_logits: [N, MAX_OPTIONS] option logits, invalid options at -inf."""
        h = self._body[0](input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        hs = h[slot_batch, slot_idx]
        logits = cap_logits(self, F.linear(hs, self._head[0].weight[self.letters]).float())
        options = torch.arange(MAX_OPTIONS, device=logits.device)[None, :]
        return logits.masked_fill(options >= nopts[:, None], float("-inf"))

    def forward(self, batch):
        return self.slot_logits(batch["input_ids"], batch["attention_mask"], batch["slot_idx"], batch["slot_batch"],
                                batch["nopts"])


def make_items(examples, tok, chat, rng, max_ctx, none_prob, max_options, schema_first_prob):
    """decider.train.make_items in the chat layout."""
    pool = build_label_pool(examples) if none_prob > 0 else None
    items = []
    for i, e in enumerate(examples):
        layout = "schema_first" if rng.random() < schema_first_prob else "state_first"
        it = build(none_augment(e, rng, none_prob, pool), tok, rng, max_options=max_options, max_ctx_tokens=max_ctx,
                   layout=layout, chat=chat)
        it["task"], it["ex_id"] = e.task, i
        items.append(it)
    return items


def loss_fn(logits, golds, brier_w):
    """Cross-entropy over the options (+ brier_w * multiclass Brier); questions without a gold label are skipped."""
    ok = golds >= 0
    if not ok.any():
        return logits.sum() * 0.0, torch.zeros((), device=logits.device), 0
    logits, golds = logits[ok], golds[ok]
    ce = F.cross_entropy(logits, golds)
    loss = ce
    if brier_w > 0:
        p = torch.nan_to_num(torch.softmax(logits, -1))
        loss = loss + brier_w * ((p - F.one_hot(golds, p.shape[1]).float()) ** 2).sum(1).mean()
    return loss, ce.detach(), int(ok.sum())


def lr_at(step, lr, warmup, hold, total):
    """Linear warm-up to `warmup`, constant until `hold`, cosine to zero at `total`."""
    if step < warmup:
        return lr * (step + 1) / warmup
    if step < hold:
        return lr
    return lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - hold) / max(1, total - hold))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="a mixture pickle from decider.data.mixture (train, evals)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--lora_dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--warmup", type=int, default=250)
    ap.add_argument("--hold", type=int, default=300, help="constant learning rate until this step, then cosine")
    ap.add_argument("--max_tokens", type=int, default=8192, help="padded tokens per micro-batch per GPU (B*T)")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--max_ctx", type=int, default=8192, help="state tokens kept per example")
    ap.add_argument("--max_options", type=int, default=MAX_OPTIONS)
    ap.add_argument("--train_examples", type=int, default=150000, help="examples of the shuffled mixture to tokenize")
    ap.add_argument("--none_prob", type=float, default=0.1, help="share of questions given a none-of-the-above option")
    ap.add_argument("--schema_first_prob", type=float, default=0.5, help="share of examples rendered questions-first")
    ap.add_argument("--brier_w", type=float, default=0.0)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_limit", type=int, default=100, help="examples per evaluation task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--save_merged", type=int, default=1, help="also write merged full weights to <out>/model")
    a = ap.parse_args()

    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    main_rank = rank == 0

    os.makedirs(a.out, exist_ok=True)
    logf = open(f"{a.out}/train.log", "a") if main_rank else None

    def log(*parts):
        if main_rank:
            msg = " ".join(str(x) for x in parts)
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()

    log("[args]", json.dumps(vars(a)), f"world {world}")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    train, evals = D.load_cache(a.data)
    rng.shuffle(train)
    train = train[:a.train_examples]
    model = LoraDecisionModel(a.model, a.lora_r, a.lora_alpha, a.lora_dropout, LORA_TARGETS,
                              grad_ckpt=not a.no_grad_ckpt).to(device)
    tok = model.tok
    chat = chat_template(tok)
    if main_rank:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        log(f"[model] {a.model}: {trainable / 1e6:.1f}M trainable of {total / 1e9:.2f}B parameters")

    t0 = time.time()
    items = make_items(train, tok, chat, rng, a.max_ctx, a.none_prob, a.max_options, a.schema_first_prob)
    log(f"[data] {len(items)} examples, {sum(len(it['slots']) for it in items)} questions, "
        f"{sum(len(it['ids']) for it in items) / 1e6:.1f}M tokens, tokenized in {time.time() - t0:.0f}s")
    evals_small = {k: v[:a.eval_limit] for k, v in evals.items()}

    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[local] if device.type == "cuda" else None) \
        if distributed else model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))

    def evaluate(step, hist):
        if main_rank:
            res, _ = run_eval(model, evals_small, log=log, chat=chat, max_ctx=a.max_ctx)
            agg = aggregate(res)
            log(f"[eval-agg] step {step} " + json.dumps(agg))
            hist.append(dict(step=step, agg=agg, results=res))
            json.dump(hist, open(f"{a.out}/hist.json", "w"), indent=1)
        if distributed:
            dist.barrier()
        model.train()

    hist, step, epoch = [], 0, 0
    seen_q = 0
    model.train()
    t_last, ce_sum, n_sum, tok_sum = time.time(), 0.0, 0, 0
    while step < a.max_steps:
        batches = batches_by_tokens(items, a.max_tokens, random.Random(a.seed * 1000 + epoch))
        per_step = world * a.accum
        batches = batches[:len(batches) // per_step * per_step]     # every rank takes the same number of micro-batches
        for start in range(0, len(batches), per_step):
            if step >= a.max_steps:
                break
            for k in range(a.accum):
                b = collate([items[i] for i in batches[start + k * world + rank]], tok.pad_token_id)
                b = {key: (v.to(device) if torch.is_tensor(v) else v) for key, v in b.items()}
                sync = k == a.accum - 1 or not distributed
                ctx = ddp.no_sync() if (distributed and not sync) else torch.enable_grad()
                with ctx:
                    loss, ce, n = loss_fn(ddp(b), b["golds"], a.brier_w)
                    (loss / a.accum).backward()
                ce_sum += ce.item() * n
                n_sum += n
                tok_sum += b["input_ids"].numel()
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.lr, a.warmup, a.hold, a.max_steps)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == a.max_steps:
                stats = torch.tensor([ce_sum, n_sum, tok_sum], dtype=torch.float64, device=device)
                if distributed:
                    dist.all_reduce(stats)
                seen_q += int(stats[1])
                now = time.time()
                mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                log(f"[train] step {step}/{a.max_steps} ep {epoch} ce {stats[0] / max(1, stats[1]):.4f} gn {gn:.2f} "
                    f"lr {lr_at(step - 1, a.lr, a.warmup, a.hold, a.max_steps):.2e} questions {seen_q} "
                    f"{stats[2] / (now - t_last):.0f} tok/s mem {mem:.0f}GB")
                t_last, ce_sum, n_sum, tok_sum = now, 0.0, 0, 0
            if a.eval_every and step % a.eval_every == 0 and step < a.max_steps:
                evaluate(step, hist)
        epoch += 1

    evaluate(step, hist)
    if main_rank:
        model.lm.save_pretrained(f"{a.out}/adapter")
        tok.save_pretrained(f"{a.out}/adapter")
        log("[save]", f"{a.out}/adapter")
        if a.save_merged:
            merged = model.lm.merge_and_unload()
            merged.save_pretrained(f"{a.out}/model")
            tok.save_pretrained(f"{a.out}/model")
            config = {"layout": "chat", "temperature": 1.0, "neutralize_none": False, "isolated_levels": True,
                      "max_options": a.max_options, "max_state_tokens": a.max_ctx, "schema_first": False,
                      "version": Path(a.out).name, "base_model": a.model,
                      "lora": {"r": a.lora_r, "alpha": a.lora_alpha, "targets": LORA_TARGETS}}
            json.dump(config, open(f"{a.out}/model/decider_config.json", "w"), indent=1)
            log("[save]", f"{a.out}/model (merged; temperature 1.0 until fitted)")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

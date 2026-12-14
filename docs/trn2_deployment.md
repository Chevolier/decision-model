# Serving the decision model on AWS Trainium2 (Gemma-4-31B-it)

Gemma-4-31B-it in BF16 with vLLM Neuron, `generic_decision_chat` prompt, letter readout. One chip (`trn2.3xlarge`: 4 logical NeuronCores at LNC=2, 96 GB of HBM, TP=4) or two chips at TP=8 ([Serving on two chips](#serving-on-two-chips)). All measurements use the base model (zero-shot readout); a trained LoRA checkpoint is served after merging ([Serving a trained checkpoint](#serving-a-trained-checkpoint)).

## How a decision is served

A decision is one prefill and one output token. The server returns the next token's top-k log-probabilities (`max_tokens=1`, `logprobs=64`); the client applies the letter head on the host, as `JevVerbalizerHead.forward` does in ms-swift:

$$p(\text{option}) = \mathrm{softmax}_{\text{options}}\big((\log P(\text{letter}) + b_{\text{kind,slot}}) / (T_\text{head} T_\text{kind})\big)$$

- **Prompt.** `neuron/decision_neuron.py` renders `generic_decision_chat` exactly as ms-swift's `GenericDecisionChatTemplate` does: the fixed SemIf system message, the `{"evidence", "criterion", "options": [{"letter", "description"}]}` user turn, and Gemma's chat template with thinking off, which ends at `<|turn>model\n<|channel>thought\n<channel|>`. The client tokenizes it without extra special tokens (the template writes `<bos>`) and sends token ids, so the server never re-tokenizes. OpenDecisions items go through decider's Jev mapping (`decision_records/swift_records.py`), as in `scripts/predict_swift_decision.py`.
- **Head.** Zero-shot by default (biases 0, temperatures 1); `--head scoring_head.json` loads trained biases and fitted temperatures. Only the letter heads (`letter`, `letter_nobias`, `letter16`) can be served; the `jeff` and `pointer` heads read hidden states, which the server does not return.
- **Top-k.** A letter outside the top 64 gets the smallest returned log-probability, an upper bound. With the base model 1570 of 2352 OpenDecisions questions had such a letter, which then gets a probability of at most 5.4e-5 (p99 1.6e-8): no effect. `requests.jsonl` records the count per question (`missing_letters`).

## Setup

```bash
VENV=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0      # Neuron DLAMI venv: vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0

# 1. the Gemma 4 model for vLLM Neuron (a contrib model, vendored in neuron/gemma4). It adds a vllm.general_plugins
#    entry point that registers Gemma 4 in every vLLM process. The venv belongs to root, hence sudo; --no-deps keeps it
#    from touching anything else.
sudo $VENV/bin/pip install --no-deps --no-build-isolation -e neuron/gemma4

# 2. weights (not gated; 62 GB) and OpenDecisions
$VENV/bin/hf download google/gemma-4-31B-it --local-dir ~/models/gemma-4-31B-it
$VENV/bin/hf download jgeuter/OpenDecisions --repo-type dataset --local-dir data/OpenDecisions

# 3. serve (OpenAI-compatible, port 8000; up to 8 prompts per prefill step)
neuron/serve_gemma4_decision.sh ~/models/gemma-4-31B-it

# 4. OpenDecisions through the server: predictions.jsonl, requests.jsonl, score.txt / score.json, summary.json
$VENV/bin/python neuron/decision_client.py --model ~/models/gemma-4-31B-it --out outputs/neuron/od_zeroshot

# 5. the benchmark (latency against prompt length; throughput on OpenDecisions prompts against concurrency)
$VENV/bin/python neuron/bench_decision.py --model ~/models/gemma-4-31B-it --out outputs/neuron/bench
#    and the stress test of docs/speed.md (512-token random prompts, concurrency 1 to 128)
$VENV/bin/python neuron/stress_decision.py --model ~/models/gemma-4-31B-it --out results/benchmark/trn2 \
    --concurrency 1,2,4,8,16,32,64,128 --tokens 512

# 6. accuracy against a Hugging Face forward on CPU (stop the server first: it needs the host memory)
$VENV/bin/python neuron/check_against_hf.py --model ~/models/gemma-4-31B-it --run outputs/neuron/od_zeroshot --n 60
```

`neuron/serve_gemma4_decision.sh` keeps the contrib model's tested configuration (TP=4, as the 62 GB of weights do not fit at TP=2 with 24 GB per logical core; synchronous scheduling; on-device greedy sampling) and adds log-probabilities (`--max-logprobs 64`, `--logprobs-mode raw_logprobs`, `neuron_config.max_logprobs`), `--max-model-len 4096` (OpenDecisions prompts are at most 1730 tokens) and prefill buckets in place of the contrib default of one 512 bucket. A step is padded to the smallest bucket that fits; the largest is the step size. With packing (`PACK=8`, the default) the buckets are `256,512,768,1024,1280,1536,1792,2048,3072,4096`; with `PACK=1`, `128,256,384,512,768,1024,2048` with prefix caching and `--max-num-seqs 4`. The script's header lists all overrides (`PACK`, `PACK_TOKENS`, `PACKED_ATTN`, `PREFILL_BUCKETS`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `MAX_LOGPROBS`, `GPU_MEM_UTIL`, `PORT`, `LNC`, `TP`, `EXTRA_ARGS`, `PROFILE_DIR`).

Send greedy requests only (`temperature=0`, as every client here does): with `all_greedy` on-device sampling, any other temperature goes to the host sampler, which fails with a device mismatch and stops the server.

From other code, `DecisionClient(url, head).decide(kind, prompt_ids(...), n_options)` (`neuron/decision_client.py`) returns the option probabilities, the latency and the raw top-k.

## Accuracy

**OpenDecisions, zero-shot, full set (2352 questions):**

| | Capability | Intelligence | Calibration |
|---|---:|---:|---:|
| Trainium2, this deployment | **72.9** | 75.6 | 70.1 |
| GPU, ms-swift TransformersEngine, same prompt, zero-shot | 72.7 | | |

Accuracy per type: choice 87.6%, yes/no 90.3%, score 74.7%; mean TVD on the calibration items 0.359 ([neuron/results/od_zeroshot_score.txt](../neuron/results/od_zeroshot_score.txt)). Capability is 72.9 on one and on two chips (72.8 and 73.1 with the NKI MLP kernel), against 72.7 before packing.

**Against a Hugging Face forward** (transformers 5.17, BF16 on CPU, sdpa attention), letter log-probabilities at the last prompt token of 60 evenly spaced questions ([neuron/results/hf_check_60.json](../neuron/results/hf_check_60.json)):
- 56 agree closely: option-probability TVD below 1e-3 (below 1e-7 for 47; the zero-shot model is very confident on most questions). Over all 60, the median of the largest letter log-probability difference is 1.2e-7.
- Three differ slightly (TVD 0.003, 0.019, 0.047) with the same answer.
- One answer differs: `jb16-llm_router-09cddba131`, an 826-token score question. Levels 2 / 3 get −0.35 / −1.23 in HF and −2.40 / −0.10 on Neuron (gold: level 3). It is borderline in BF16: HF's eager attention instead of sdpa already gives −0.52 / −0.90. Segmented prefill is not the cause: Neuron gives the same values with two 512-token segments or one 1024-token bucket, and the other prompts over 512 tokens agree with HF.

**Server configurations.** One 512 bucket against five buckets, on 300 evenly spaced questions: the same answer on 300 of 300 (mean option-probability TVD 0.001). Packed against the unpacked TP=8 server: the same answer on 2,333 of 2,352 (mean TVD 0.007); the differences come from the bucket size and the other graph. Packing does not leak: a prompt packed with Y and with Z (same lengths, same bucket) gives identical log-probabilities (`neuron/pack_check.py companions`). CPU tests: `test/unit/test_packed_prefill_attention.py` (each packed prompt gets the attention it gets alone; the kernel's bounds give the same mask) and `test/unit/test_packing.py` (padding, wrapper, scheduler).

## Performance

Same client code as on GPUs ([speed.md](speed.md)); zero-shot head, top-64 log-probabilities, BF16 weights and activations (no FP8, like the GPU runs). `neuron/bench_decision.py`: latency against prompt length, and throughput on OpenDecisions prompts at concurrency 1–32 (a different slice of a shuffled OpenDecisions per level). `neuron/stress_decision.py`: 512-token random prompts at concurrency 1–128. `neuron/decision_client.py`: the full OpenDecisions (2,352 questions, 1.0M prompt tokens) at concurrency 32. `neuron/sustained_decision.py`: fixed concurrency for 5 minutes per level.

| Directory | Configuration |
|---|---|
| [results/benchmark/trn2/](../results/benchmark/trn2/) | **one chip** (trn2.3xlarge layout: TP=4, LNC=2), the defaults of `serve_gemma4_decision.sh`: `PACK=8`, NKI attention, the prefill MLP compiled from torch ops |
| [results/benchmark/trn2_2chip/](../results/benchmark/trn2_2chip/) | **two chips**, one server at TP=8 (chips 0–1 of a trn2.48xlarge), same settings |
| [results/benchmark/trn2_power/](../results/benchmark/trn2_power/README.md) | one chip under back-to-back load: the speed drifts with the chip's power management |
| [results/benchmark/trn2_2chip_steps/](../results/benchmark/trn2_2chip_steps/README.md) | the two-chip steps, one optimization at a time |
| [results/benchmark/trn2_segattn/](../results/benchmark/trn2_segattn/) | one chip, one prefill per step (`PACK=1`), segmented prefill attention, 7 buckets |
| [results/benchmark/trn2_attn/](../results/benchmark/trn2_attn/), [trn2_baseline/](../results/benchmark/trn2_baseline/) | one chip, the steps before: new attention with five buckets; the contrib model as shipped |

### What was optimized

1. **Segmented prefill attention** (`neuron/gemma4/src/prefill_attention.py`, used with `PACK=1`). Gemma 4's head dims (256, 512) exceed the 128 of vLLM Neuron's NKI attention kernels, so segmented prefill used the plugin's torch fallback, which in every layer gathers the whole block-table span (`max_model_len` = 4096 tokens, even for a 128-token prompt), copies K and V per query head and computes in float32 over all of it. The replacement keeps the float32 math and masks, but reads the cache with the NKI gather kernel (as decode does), reads only the blocks a 1024-token window can see on the 50 sliding-window layers, and groups GQA instead of expanding it. `GEMMA4_PREFILL_ATTENTION=plugin` switches back; `test/unit/test_prefill_attention.py` checks it against the plugin's on CPU.
2. **Several prompts per prefill step** (`neuron/gemma4/src/packing.py`, `PACK=8`). vLLM Neuron runs one prefill per step (`max_prefills_per_batch = 1`), and a decision is only a prefill, so throughput was flat from 1 to 128 requests in flight. With packing a step carries up to `PACK` whole new prompts back to back: the scheduler admits prompts while the step stays under `PACK_TOKENS` (2,048) tokens and puts the bucket padding on one prompt; a wrapper pads the per-request tensors (sampling positions and parameters, logit mask, block tables) to `PACK` rows and cuts the logits back, so each bucket keeps one compiled graph; attention uses only the step's own K/V, each query seeing its own prompt's keys (found from the positions; a prompt starts at position 0), with padding keys dropped by slot (`packed_prefill_attention.py`). Packing needs single-shot prefill, so it turns prefix caching and chunked prefill off.
3. **Buckets and step size.** Steps filled to about 2,048 tokens, with buckets every 256 tokens up to 2,048, then 3,072 and 4,096, gave 15.5 questions/s on two chips, against 12.2 with steps of up to 4,096 tokens and coarser buckets.
4. **nkilib flash attention for the packed step** (`PACKED_ATTN=nki`, the default). `nkilib`'s `attention_cte` takes head dims up to 512, causal and sliding-window masks, GQA and sequence packing (per-row key bounds, here `[row - position, row]`); vLLM Neuron's wrapper stops at head dim 128, so the plugin calls the kernel directly (BF16 matmuls, float32 accumulation and softmax). Against the float32 torch version on one core at TP=8 shapes (`test/device_packed_attention.py`): 0.33 against 1.74 ms on a 2,048-token sliding layer, 0.63 against 1.34 ms on a global layer, 0.62 against 6.69 ms on a 4,096-token sliding layer. The largest difference is 0.016, one BF16 rounding step.
5. **Prefill MLP compiled from torch ops** (`GEMMA4_PREFILL_MLP=torch`, the default; `nki` keeps the kernel). At TP=4 vLLM Neuron's CTE MLP kernel needs two calls per layer (the per-core intermediate size, 5,376, exceeds its PSUM banks). The same MLP as torch ops (RMSNorm, gate and up projections, tanh GELU in float32, down projection) compiles to faster code: 2.77 against 3.40 ms for 2,048 tokens on one core (`test/device_layer_parts.py`). This speeds up short prompts on one chip (the `PACK=8`, NKI MLP column below); full 2,048-token steps gain little, so peak throughput moves within the run-to-run spread. At TP=8 the kernel needs one call and both are as fast.

Tried and left off: nkilib's fused QKV kernel (`src/fused_qkv.py`, `GEMMA4_FUSED_QKV=1`; input RMSNorm, QKV projection, QK-norm and RoPE in one kernel). Same numbers, but slower than the compiler: 1.56 against 1.19 ms on a TP=4 sliding layer, 0.73 against 0.74 ms at TP=8, 1.24 against 0.91 ms on a TP=8 global layer (`test/device_fused_qkv.py`). The sampler (logits and top-k) costs 2–3% of a step.

**Where a step's time goes** (device profile of one 2,048-token step on one chip, rank 0, via `PROFILE_DIR`): 404 ms on the device, 427 ms at the client. The tensor engine is active 72% of the step at 50% MFU; collectives take 41 ms; power throttling holds the tensor engine to about 71% of its rate for most of the step. Of about 6.7 ms per layer, the MLP takes about half, the QKV and output projections 1.3 ms, attention 0.7 ms. The step is matmul-bound; the compiler already fuses the norms and RoPE into neighbouring work.

### Results

**Latency of one decision against prompt length** (one request at a time, random tokens, never cached; p50 of 5):

| Prompt tokens | Contrib model | `PACK=1`, segmented attention | `PACK=8`, NKI MLP | **One chip** | **Two chips** (TP=8) | RTX Pro 6000 | H100 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 166 ms | 121 ms | 118 ms | **78 ms** | **62 ms** | 54 ms | 35 ms |
| 256 | 194 ms | 138 ms | 117 ms | **78 ms** | **60 ms** | 62 ms | 37 ms |
| 512 | 260 ms | 191 ms | 156 ms | **134 ms** | **82 ms** | 103 ms | 57 ms |
| 1024 | 393 ms | 309 ms | 228 ms | **194 ms** | **133 ms** | 198 ms | 111 ms |
| 2048 | 699 ms | 607 ms | 407 ms | **407 ms** | **238 ms** | 394 ms | 210 ms |
| 4000 | 1392 ms | 1209 ms | 868 ms | **868 ms** | **448 ms** | 806 ms | 407 ms |

**Throughput on OpenDecisions prompts** (questions/s, then latency p50 / p99 in ms; latencies of the older runs in their directories; 200 questions per level, under a minute each; prompts average 425 tokens):

| Concurrency | Contrib model | `PACK=1` | `PACK=8`, NKI MLP | **One chip** | **Two chips** | RTX Pro 6000 | H100 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.48 | 4.93 | 6.23 (156 / 282) | **7.79** (135 / 257) | **11.37** (83 / 169) | 10.55 | 19.03 |
| 2 | 3.60 | 5.01 | 6.57 (295 / 499) | **8.31** (222 / 436) | **12.37** (155 / 287) | 11.05 | 20.95 |
| 4 | 3.60 | 5.08 | 8.70 (470 / 619) | **9.33** (437 / 603) | **15.27** (269 / 350) | 12.89 | 24.51 |
| 8 | 3.64 | 5.15 | 9.66 (756 / 1,312) | **9.84** (739 / 1,292) | **17.49** (420 / 730) | 13.76 | 25.26 |
| 16 | | | 9.79 (1,621 / 2,288) | **9.74** (1,611 / 2,391) | **18.25** (880 / 1,149) | | |
| 32 | | | 8.99 (3,358 / 4,478) | **8.92** (3,402 / 4,350) | **17.49** (1,728 / 2,242) | | |

The full OpenDecisions run at concurrency 32 took 282 s on one chip (8.33 questions/s; 5.16 with `PACK=1`, 2.99 with the contrib model) and 143 s on two (16.48).

**Sustained load** (questions/s; 5 minutes per level after 20 s of warm-up; latencies and per-minute rates in [trn2/sustained.md](../results/benchmark/trn2/sustained.md) and [trn2_2chip/sustained.md](../results/benchmark/trn2_2chip/sustained.md)):

| Concurrency | **One chip** | **Two chips** |
|---:|---:|---:|
| 1 | 6.93 | 11.51 |
| 8 | 8.00 | 16.06 |
| 16 | 8.06 | 15.57 |
| 32 | 8.01 | 15.43 |

One chip settles at about 8.0 questions/s within one or two minutes, two chips at about 15.5. The short sweeps run 10–20% faster because the chip's power management lowers the clock only after some time under load ([trn2_power/](../results/benchmark/trn2_power/README.md)).

**Stress test** (512-token random prompts; prompt tokens/s, questions/s; latencies and all levels in each directory's `stress.md`):

| Concurrency | `PACK=1` | **One chip** | **Two chips** |
|---:|---:|---:|---:|
| 1 | 2,661, 5.2 | **3,314, 6.5** | **6,227, 12.2** |
| 4 | 2,730, 5.3 | **4,286, 8.4** | **7,509, 14.7** |
| 8 | 2,718, 5.3 | **4,462, 8.7** | **8,349, 16.3** |
| 16 | 2,727, 5.3 | **4,061, 7.9** | **8,352, 16.3** |
| 32 | 2,719, 5.3 | **3,674, 7.2** | **8,353, 16.3** |
| 128 | 2,722, 5.3 | **3,653, 7.1** | **8,004, 15.6** |

No request failed. The one-chip levels run back to back, so power management slows the later ones; the steps stay full (about 1,970 tokens and 4 prompts each, logged with `GEMMA4_PACK_LOG=200`).

**Reading the numbers:**
- **Concurrency adds throughput up to about 8 requests in flight**, where a packed step of about 2,048 tokens runs near the speed of large segments. Serve at concurrency 8 per server; more adds only latency.
- **Against GPUs** (best levels; sustained against the GPUs' sweep; RTX Pro 6000 stress peak 5,789 tokens/s, [speed.md](speed.md)):

  | | OpenDecisions sweep | Sustained | Stress test |
  |---|---:|---:|---:|
  | One chip, share of an RTX Pro 6000 | 72% | 59% | 77% |
  | One chip, share of an H100 | 39% | | 42% |
  | Two chips, times an RTX Pro 6000 | 1.33 | 1.13 | 1.45 (8,371 tokens/s at concurrency 64) |
  | Two chips, share of an H100 | 72% | 62% | 79% |

  Two chips also have lower latency than an RTX Pro 6000 from 256 tokens up.
- **Cost.** At $2.24 per chip-hour (Capacity Block), one chip costs about $63 per million decisions at its sweep speed and $77 sustained; two chips $68 and $80. GPUs: $66 for an H100 on a Capacity Block, $76–85 on demand ([speed.md](speed.md#cost-per-million-decisions)). Two chips per server buy latency, not cost.

### Serving on two chips

One server over two chips of a trn2.48xlarge (or any instance with more than one chip) at TP=8:

```bash
NEURON_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TP=8 neuron/serve_gemma4_decision.sh ~/models/gemma-4-31B-it
```

`NEURON_VISIBLE_DEVICES` takes logical cores (4 per chip at LNC=2): `0,1` would give 2 cores. vLLM's multiprocessing mode does not accept `NEURON_RT_VISIBLE_CORES`. The two-chip numbers were measured with `GPU_MEM_UTIL=0.70`.

**Profiling.** `PROFILE_DIR=/path neuron/serve_gemma4_decision.sh ...` mounts `/start_profile` and `/stop_profile` and writes rank 0's device profiles there; `neuron-explorer view -d /path --output-format summary-text` summarizes them. The profiler needs device memory: run it with `GPU_MEM_UTIL=0.70` (at 0.90 it fails with `Allocation Failure`).

### Startup time

The first start of a configuration compiles its graphs (`~/.cache/vllm/neuron`); later starts reuse them. The first start after a reboot takes several minutes more, as the 62 GB of weights are read from a cold EBS volume (about 130 MB/s).

| Configuration | First start (compilation) |
|---|---:|
| Contrib model, bucket `512` | 483 s (224 s from the cache) |
| Contrib model, buckets `128…2048` | 640 s |
| `PACK=1`, segmented attention, 7 buckets | 747 s |
| `PACK=8`, NKI attention, NKI MLP, 10 buckets, one chip | 885 s |
| the same, two chips at TP=8 | 594 s |
| `PACK=8`, NKI attention, torch MLP (default), one chip | 812 s |

## Serving a trained checkpoint

vLLM Neuron has no LoRA path for this contrib model, so merge the adapter into the base weights first:

```bash
$VENV/bin/python neuron/merge_lora.py --base ~/models/gemma-4-31B-it --adapter checkpoints/<run>/checkpoint-1500 \
    --out ~/models/gemma4-31b-decision
neuron/serve_gemma4_decision.sh ~/models/gemma4-31b-decision
$VENV/bin/python neuron/decision_client.py --model ~/models/gemma4-31b-decision \
    --head ~/models/gemma4-31b-decision/scoring_head.json --out outputs/neuron/od_trained
```

`merge_lora.py` computes W + (α/r)·B·A (α/√r with rsLoRA) in float32 and streams BF16 tensors into 5 GB shards. It keeps the base key names (matching the adapter's peft and ms-swift prefixes by longest suffix) and copies the config, tokenizer, chat template and the adapter's `scoring_head.json`. Plain LoRA on linear weights only: no DoRA, no `modules_to_save`.

`tests/test_neuron_decision.py` checks the merge against the closed form on a synthetic checkpoint. On a real checkpoint (`jeff_gemma4_31b_j11_ce/checkpoint-800`), the merged model served by vLLM on a GPU scores 87.7 on OpenDecisions at T = 1, the same as the ms-swift evaluation of the unmerged checkpoint (87.68) ([speed.md](speed.md#how-to-reproduce-on-a-gpu)). A `letter16` head also needs the grouping for choice questions with more than 16 options (`scripts/predict_decision_sets.py`), which `decision_client.py` does not do.

## Files

| File | Role |
|---|---|
| `neuron/gemma4/` | Gemma 4 31B (text) for vLLM Neuron, from vLLM Neuron's `contrib/models/gemma4` (release 0.32.0.1.3.0, Apache-2.0), with the changes above (listed in its `NOTICE`); `test/device_*.py` are the on-core kernel and layer timings |
| `neuron/serve_gemma4_decision.sh` | starts the server |
| `neuron/decision_neuron.py`, `decision_client.py` | the prompt and the letter head; the async client, OpenDecisions predictions and scoring |
| `neuron/bench_decision.py`, `stress_decision.py`, `sustained_decision.py` | the benchmarks (stress and sustained also used on GPUs) |
| `neuron/pack_check.py`, `check_against_hf.py` | packing against alone and across companions; letter log-probabilities against a Hugging Face forward |
| `neuron/merge_lora.py` | merges a LoRA checkpoint into the base weights |
| `neuron/results/`, `results/benchmark/trn2*/` | the measurements above |
| `tests/test_neuron_decision.py` | unit tests: head layout and formula, top-k floor, `scoring_head.json`, the prompt against ms-swift's, the LoRA merge |

## Limits and next steps

- **Packing** turns prefix caching and chunked prefill off, and a prompt is at most `MAX_MODEL_LEN` tokens and one step. `PACK=16` with 4,096-token steps was about as fast on two chips (18.64 against 18.14 questions/s at best, 16.48 against 16.70 on the full run), so it is not the default.
- **LNC=1 (8 physical cores, TP=8)** is not available: the contrib model's NKI KV-cache kernels do not compile at LNC=1 (`NCC_INKI009 Unrecognized DRAM input location`).
- **Weights are BF16 only**: the contrib model loads no FP8 checkpoints. FP8 weights would halve the weight memory and could allow TP=2 with two replicas per chip; FP8 on the GPUs would speed them up as well.
- **Compute.** A step is matmul-bound and the compiler already fuses the norms and RoPE; what is left is the 10% of a step in collectives and the power limit, which caps the sustained speed below the short-run speed.
- **Trained checkpoints.** The merge is verified on a real checkpoint on GPU; serving a merged checkpoint on Trainium2 is not measured yet.
- **Text only.** The vision and audio towers are not served.

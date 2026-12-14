# Serving the decision model on AWS Trainium2 (Gemma-4-31B-it)

This document covers serving the decision model on Trainium2 with vLLM Neuron, on one chip (`trn2.3xlarge`) or one server over two chips, and its accuracy and speed there.

- Model: Gemma-4-31B-it in BF16.
- Instance: one Trainium2 chip, 4 logical NeuronCores at LNC=2, 96 GB of HBM (TP=4); or two chips at TP=8 ([Serving on two chips](#serving-on-two-chips)).
- Prompt: `generic_decision_chat`, with the letter readout.

Everything here was measured with the base model (zero-shot readout). A trained LoRA checkpoint is served the same way after it is merged ([Serving a trained checkpoint](#serving-a-trained-checkpoint)). That path is only tested on synthetic weights, because no trained checkpoint was available on the instance.

## How a decision is served

A decision is one prefill and one output token. The server runs the prompt and returns the top-k log-probabilities of the next token (`max_tokens=1`, `logprobs=64`). The client then applies the letter head on the host, as `JevVerbalizerHead.forward` does in ms-swift:

$$p(\text{option}) = \mathrm{softmax}_{\text{options}}\big((\log P(\text{letter}) + b_{\text{kind,slot}}) / (T_\text{head} T_\text{kind})\big)$$

- **Prompt.** `neuron/decision_neuron.py` renders `generic_decision_chat` exactly as ms-swift's `GenericDecisionChatTemplate` does:
  - the fixed SemIf system message;
  - the `{"evidence", "criterion", "options": [{"letter", "description"}]}` user turn;
  - Gemma's chat template with thinking off, which ends at `<|turn>model\n<|channel>thought\n<channel|>`.

  It is tokenized without extra special tokens (the template writes `<bos>`), and the client sends token ids, so the server never re-tokenizes. OpenDecisions items go through decider's Jev mapping (`decision_records/swift_records.py`), as `scripts/predict_swift_decision.py` does.
- **Head.** Without `--head` the biases are 0 and the temperatures 1 (zero-shot). `--head scoring_head.json` loads the trained biases and fitted temperatures. Only the letter heads (`letter`, `letter_nobias`, `letter16`) can be served this way. The `jeff` and `pointer` heads read hidden states, which the server does not return.
- **Top-k.** A letter outside the top 64 gets the smallest returned log-probability, an upper bound on its true value. On OpenDecisions with the base model, 1570 of 2352 questions had such a letter. The probability this gives those letters is at most 5.4e-5 (p99 1.6e-8), so it changes nothing. `requests.jsonl` records the count per question (`missing_letters`).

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

`neuron/serve_gemma4_decision.sh` starts from the contrib model's tested configuration and changes three things:
- **Log-probabilities on:** `--max-logprobs 64`, `--logprobs-mode raw_logprobs` and `neuron_config.max_logprobs`.
- **Prefill buckets `128,256,384,512,768,1024,2048`:** a prefill chunk is padded to the smallest bucket that fits, and the largest bucket is the prefill segment. The contrib default is a single 512 bucket.
- **`--max-model-len 4096`:** OpenDecisions prompts are 1730 tokens at most.

It keeps the rest of the contrib configuration:
- TP=4, because the 62 GB of weights do not fit at TP=2 (24 GB per logical core);
- prefix caching;
- synchronous scheduling;
- on-device greedy sampling;
- `--max-num-seqs 4`.

Environment overrides are listed in the script's header (`PREFILL_BUCKETS`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `MAX_LOGPROBS`, `PORT`, `LNC`, `TP`, `EXTRA_ARGS`).

Send greedy requests (`temperature=0`, as every client here does). With `all_greedy` on-device sampling, a request at another temperature goes to the host sampler, which fails with a device mismatch and stops the server.

The client can be used from other code: `DecisionClient(url, head).decide(kind, prompt_ids(...), n_options)` returns the option probabilities, the request latency and the raw top-k (`neuron/decision_client.py`).

## Accuracy

**OpenDecisions, zero-shot, full set (2352 questions):**

| | Capability | Intelligence | Calibration |
|---|---:|---:|---:|
| Trainium2, this deployment | **72.9** | 75.6 | 70.1 |
| GPU, ms-swift TransformersEngine, same prompt, zero-shot | 72.7 | | |

Accuracy per type is choice 87.6%, yes/no 90.3% and score 74.7%. The calibration items have a mean TVD of 0.359. Full output: [neuron/results/od_zeroshot_score.txt](../neuron/results/od_zeroshot_score.txt).

**Against a Hugging Face forward** (transformers 5.17, BF16 on CPU, sdpa attention): 60 evenly spaced OpenDecisions questions, letter log-probabilities at the last prompt token ([neuron/results/hf_check_60.json](../neuron/results/hf_check_60.json)).

- 56 of the 60 questions agree closely: option-probability TVD below 1e-3, and below 1e-7 for 47 of them.
- Over all 60, the median of the largest letter log-probability difference is 1.2e-7.
- The zero-shot model is very confident on most questions, which keeps these TVDs small.
- Three questions differ slightly: TVD 0.003, 0.019 and 0.047, all with the same answer.
- One question has a different answer: `jb16-llm_router-09cddba131`, a score question of 826 tokens.
  - HF gives levels 2 / 3 log-probabilities of −0.35 / −1.23; Neuron gives −2.40 / −0.10. The gold answer is level 3.
  - The question is borderline in BF16. Switching HF's own attention from sdpa to eager already moves the two values to −0.52 / −0.90.
  - Neuron gives the same values for it whether it is prefilled in two 512-token segments or in one 1024-token bucket.
  - The other prompts longer than 512 tokens agree with HF, so the segmented prefill is not the cause.

**The two server configurations** (one 512 bucket against five buckets), on 300 evenly spaced questions: the same answer on 300 of 300, with a mean option-probability TVD of 0.001.

## Performance

Measured with the same client code as on GPUs ([speed.md](speed.md)):
- `neuron/bench_decision.py`: latency against prompt length, and throughput on OpenDecisions prompts at concurrency 1–32, with a different slice of a shuffled OpenDecisions for each level;
- `neuron/stress_decision.py`: 512-token random prompts at concurrency 1–128;
- `neuron/decision_client.py`: the full OpenDecisions run (2,352 questions, 1.0M prompt tokens) at concurrency 32;
- `neuron/sustained_decision.py`: OpenDecisions questions at fixed concurrency for 5 minutes per level, with the mean latency.

Zero-shot head, top-64 log-probabilities, BF16 weights and activations (no FP8, like the GPU runs). The results:

| Directory | Configuration |
|---|---|
| [results/benchmark/trn2/](../results/benchmark/trn2/) | **one chip** (trn2.3xlarge layout: TP=4, LNC=2), the defaults of `serve_gemma4_decision.sh`: `PACK=8`, NKI attention, the prefill MLP compiled from torch ops; with `sustained.md` |
| [results/benchmark/trn2_2chip/](../results/benchmark/trn2_2chip/) | **two chips**, one server at TP=8 (chips 0–1 of a trn2.48xlarge), same settings; with `sustained.md` |
| [results/benchmark/trn2_power/](../results/benchmark/trn2_power/) | one chip under back-to-back load: the speed drifts with the chip's power management ([README](../results/benchmark/trn2_power/README.md)) |
| [results/benchmark/trn2_2chip_steps/](../results/benchmark/trn2_2chip_steps/) | the two-chip steps, one optimization at a time ([README](../results/benchmark/trn2_2chip_steps/README.md)) |
| `results/benchmark/trn2_segattn/` | one chip, one prefill per step (`PACK=1`), segmented prefill attention, 7 buckets |
| `results/benchmark/trn2_attn/`, `trn2_baseline/` | one chip, the steps before: new attention with five buckets; the contrib model as shipped |

### What was optimized

1. **Prefill attention for the segmented path** (`neuron/gemma4/src/prefill_attention.py`, used with `PACK=1`). Gemma 4's head dims (256, 512) are above the 128 that vLLM Neuron's NKI attention kernels take, so segmented prefill fell back to the plugin's torch implementation. In every layer that fallback:
   - gathers the whole block-table span (`max_model_len` = 4096 tokens), even for a 128-token prompt;
   - copies K and V for every query head;
   - computes in float32 over all of it.

   The replacement keeps the float32 math and the masks, and changes what it reads:
   - it reads the cache with the NKI gather kernel, as the decode path does;
   - the 50 sliding-window layers read only the blocks their 1024-token window can see;
   - GQA is grouped instead of expanded.

   `GEMMA4_PREFILL_ATTENTION=plugin` switches back to the plugin's attention. `test/unit/test_prefill_attention.py` checks it against the plugin's on CPU.
2. **Packing several prompts into one prefill step** (`neuron/gemma4/src/packing.py`, `PACK=8`). vLLM Neuron's scheduler runs one prefill per step (`max_prefills_per_batch = 1`), and a decision is only a prefill, so throughput was flat from 1 to 128 requests in flight. With packing, one step carries up to `PACK` whole new prompts back to back:
   - the scheduler admits more prompts while the step stays under `PACK_TOKENS` (2,048) tokens, and puts the bucket padding on one prompt;
   - the compiled model sees one request count per bucket: a wrapper pads the per-request tensors (sampling positions and parameters, logit mask, block tables) to `PACK` rows and cuts the logits back, so no new graph shapes are needed;
   - attention in a packed step needs only the step's own K/V (no request has cached tokens): a query sees the keys of its own prompt, found from the positions (a prompt starts at position 0), and padding keys are dropped by their slot (`packed_prefill_attention.py`).

   This needs single-shot prefill, so packing turns prefix caching and chunked prefill off.
3. **Buckets and step size.** With packing the buckets are every 256 tokens up to 2,048, then 3,072 and 4,096. Steps are filled to about 2,048 tokens: on two chips that gave 15.5 questions/s against 12.2 with steps of up to 4,096 tokens and coarser buckets.
4. **The nkilib flash attention kernel for the packed step** (`PACKED_ATTN=nki`, the default). `nkilib`'s `attention_cte` takes head dims up to 512, causal and sliding-window masks, GQA and sequence packing (per-row key bounds); vLLM Neuron's wrapper stops at head dim 128, so the plugin calls the kernel directly. Each row's bounds are `[row - position, row]`. On one core at TP=8 shapes, against the float32 torch version (`test/device_packed_attention.py`): 0.33 against 1.74 ms on a 2,048-token sliding layer, 0.63 against 1.34 ms on a global layer, 0.62 against 6.69 ms on a 4,096-token sliding layer. The largest difference is 0.016, one BF16 rounding step. The kernel uses BF16 matmuls with float32 accumulation and a float32 softmax.

5. **The prefill MLP compiled from torch ops** (`GEMMA4_PREFILL_MLP=torch`, the default). The contrib model ran the prefill MLP in vLLM Neuron's CTE MLP kernel, which at TP=4 needs two calls per layer (the per-core intermediate size, 5,376, is more than its PSUM banks hold). The same MLP written as torch ops (RMSNorm, gate and up projections, tanh GELU in float32, down projection) compiles to faster code: 2.77 against 3.40 ms for 2,048 tokens on one core (`test/device_layer_parts.py`). End to end on one chip a 128-token decision takes 78 instead of 118 ms and 512 tokens 134 instead of 156 ms; at concurrency 1 the chip answers 7.79 instead of 6.23 OpenDecisions questions/s. Full 2,048-token steps gain little (407 ms either way), so the peak throughput moves within the run-to-run spread. At TP=8 the kernel runs in one call and both are as fast. `GEMMA4_PREFILL_MLP=nki` keeps the kernel.

Tried and left off:
- **nkilib's fused QKV kernel** (`src/fused_qkv.py`, `GEMMA4_FUSED_QKV=1`): input RMSNorm, QKV projection, QK-norm and RoPE in one kernel. It gives the same numbers but is slower than what the compiler makes of the torch ops: 1.56 against 1.19 ms on a TP=4 sliding layer, 0.73 against 0.74 ms at TP=8, 1.24 against 0.91 ms on a TP=8 global layer (`test/device_fused_qkv.py`).
- The sampler (logits and top-k) costs 2–3% of a step.

**Where a step's time goes** (device profile of one 2,048-token step on one chip, rank 0, `PROFILE_DIR` in `serve_gemma4_decision.sh`): 404 ms on the device, the client sees 427 ms. The tensor engine is active 72% of the step at 50% MFU, collectives take 41 ms, and power throttling limits the tensor engine to about 71% of its rate for most of the step. Per layer (about 6.7 ms) the MLP takes about half, the QKV and output projections 1.3 ms, attention 0.7 ms. The step is matmul-bound; the norms and RoPE are already fused into neighbouring work by the compiler.

**Accuracy.** Full OpenDecisions Capability 72.9 on one chip and 72.9 on two (72.8 and 73.1 with the NKI MLP kernel), against 72.7 before packing and 72.7 on GPU. Against the unpacked TP=8 server, 2,333 of 2,352 questions give the same answer (mean option-probability TVD 0.007). Packing does not leak between prompts: a prompt packed with Y and with Z (same lengths, same bucket) gives identical log-probabilities (`neuron/pack_check.py companions`). The small differences from running alone come from the bucket size and the other graph. `test/unit/test_packed_prefill_attention.py` checks on CPU that every packed prompt gets the attention it gets alone, and that the kernel's bounds give the same mask. `test/unit/test_packing.py` covers the padding, the wrapper and the scheduler.

**Latency of one decision against prompt length** (one request at a time, random tokens, never cached; p50 of 5):

| Prompt tokens | Contrib model | `PACK=1`, segmented attention | `PACK=8`, NKI MLP | **One chip** | **Two chips** (TP=8) | RTX Pro 6000 | H100 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 166 ms | 121 ms | 118 ms | **78 ms** | **62 ms** | 54 ms | 35 ms |
| 256 | 194 ms | 138 ms | 117 ms | **78 ms** | **60 ms** | 62 ms | 37 ms |
| 512 | 260 ms | 191 ms | 156 ms | **134 ms** | **82 ms** | 103 ms | 57 ms |
| 1024 | 393 ms | 309 ms | 228 ms | **194 ms** | **133 ms** | 198 ms | 111 ms |
| 2048 | 699 ms | 607 ms | 407 ms | **407 ms** | **238 ms** | 394 ms | 210 ms |
| 4000 | 1392 ms | 1209 ms | 868 ms | **868 ms** | **448 ms** | 806 ms | 407 ms |

**Throughput on OpenDecisions prompts** (questions/s, then latency p50 / p99 in ms; 200 questions per level, under a minute each; prompts average 425 tokens):

| Concurrency | Contrib model | `PACK=1` | `PACK=8`, NKI MLP | **One chip** | **Two chips** | RTX Pro 6000 | H100 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.48 (259 / 700) | 4.93 (173 / 607) | 6.23 (156 / 282) | **7.79** (135 / 257) | **11.37** (83 / 169) | 10.55 | 19.03 |
| 2 | 3.60 (514 / 1,088) | 5.01 (359 / 843) | 6.57 (295 / 499) | **8.31** (222 / 436) | **12.37** (155 / 287) | 11.05 | 20.95 |
| 4 | 3.60 (1,093 / 1,530) | 5.08 (775 / 1,217) | 8.70 (470 / 619) | **9.33** (437 / 603) | **15.27** (269 / 350) | 12.89 | 24.51 |
| 8 | 3.64 (2,121 / 2,947) | 5.15 (1,473 / 2,268) | 9.66 (756 / 1,312) | **9.84** (739 / 1,292) | **17.49** (420 / 730) | 13.76 | 25.26 |
| 16 | | | 9.79 (1,621 / 2,288) | **9.74** (1,611 / 2,391) | **18.25** (880 / 1,149) | | |
| 32 | | | 8.99 (3,358 / 4,478) | **8.92** (3,402 / 4,350) | **17.49** (1,728 / 2,242) | | |

The full OpenDecisions run at concurrency 32 took 282 s on one chip (8.33 questions/s; 5.16 with `PACK=1`, 2.99 with the contrib model) and 143 s on two (16.48).

**Sustained load** (`neuron/sustained_decision.py`, OpenDecisions questions, 5 minutes per level after 20 s of warm-up; questions/s, then latency mean / p50 / p99):

| Concurrency | **One chip** | **Two chips** |
|---:|---:|---:|
| 1 | 6.93 (144 / 146 / 317 ms) | 11.51 (87 / 83 / 168 ms) |
| 8 | 8.00 (997 / 930 / 1,684 ms) | 16.06 (497 / 469 / 822 ms) |
| 16 | 8.06 (1,970 / 2,012 / 2,844 ms) | 15.57 (1,025 / 1,041 / 1,503 ms) |
| 32 | 8.01 (3,941 / 3,910 / 5,069 ms) | 15.43 (2,060 / 2,056 / 2,661 ms) |

Questions/s per minute are in `sustained.md`. One chip settles at about 8.0 questions/s within the first one or two minutes, and two chips at about 15.5. The short sweep levels run 10–20% faster, because the chip's power management lowers the clock only after some time under load ([trn2_power/](../results/benchmark/trn2_power/README.md)): five back-to-back stress runs on one chip went from 9.1 to 8.4 questions/s, and 4 minutes of idle brought back 9.3.

**Stress test** (512-token random prompts; prompt tokens/s, questions/s, latency p50 / p99):

| Concurrency | `PACK=1` | **One chip** | **Two chips** |
|---:|---:|---:|---:|
| 1 | 2,661, 5.2 (192 / 196 ms) | **3,314, 6.5** (154 / 159 ms) | **6,227, 12.2** (82 / 83 ms) |
| 4 | 2,730, 5.3 (749 / 759 ms) | **4,286, 8.4** (477 / 485 ms) | **7,509, 14.7** (272 / 282 ms) |
| 8 | 2,718, 5.3 (1,507 / 1,516 ms) | **4,462, 8.7** (914 / 1,044 ms) | **8,349, 16.3** (490 / 584 ms) |
| 16 | 2,727, 5.3 (3,003 / 3,021 ms) | **4,061, 7.9** (2,003 / 2,108 ms) | **8,352, 16.3** (980 / 1,067 ms) |
| 32 | 2,719, 5.3 (6,020 / 6,047 ms) | **3,674, 7.2** (4,441 / 4,573 ms) | **8,353, 16.3** (1,960 / 2,007 ms) |
| 128 | 2,722, 5.3 (24,064 / 24,134 ms) | **3,653, 7.1** (17,909 / 17,983 ms) | **8,004, 15.6** (8,393 / 8,793 ms) |

No request failed. All levels are in the `stress.md` of each directory. The one-chip stress levels run one after another, so the later ones are slowed by the power management as well.

What sets these numbers:
- **Concurrency adds throughput up to about 8 requests in flight.** A packed step of about 2,048 tokens runs near the speed of large segments. Serve at concurrency 8 per server; more only adds latency.
- **Against GPUs, one chip.** In the sweep 72% of an RTX Pro 6000 on OpenDecisions prompts (9.84 against 13.76 questions/s) and 77% in the stress test (4,462 against 5,789 tokens/s); 39% and 42% of an H100. Sustained it is 8.1 questions/s, 59% of the RTX Pro 6000's sweep.
- **Against GPUs, two chips (one server).** Faster than an RTX Pro 6000: 1.33 times on OpenDecisions prompts in the sweep (18.25 against 13.76), 1.13 times sustained (15.6), and 1.45 times in the stress test (8,371 against 5,789), with lower latency from 256 tokens up. 72% of an H100 on OpenDecisions prompts in the sweep, 62% sustained, 79% in the stress test. 2,048- and 4,000-token prompts take 238 and 448 ms, against 210 and 407 ms on an H100.
- **Cost.** At $2.24 per chip-hour (Capacity Block), one chip costs about $63 per million decisions at its sweep speed and $77 sustained; two chips $68 and $80. GPUs: $66 for an H100 on a Capacity Block, $76–85 on demand ([speed.md](speed.md#cost-per-million-decisions)). Two chips per server buy latency, not cost.

### Serving on two chips

One server over two chips of a trn2.48xlarge (or any instance with more than one chip) at TP=8:

```bash
NEURON_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TP=8 neuron/serve_gemma4_decision.sh ~/models/gemma-4-31B-it
```

`NEURON_VISIBLE_DEVICES` takes logical cores (4 per chip at LNC=2): `0,1` would give 2 cores. vLLM's multiprocessing mode does not accept `NEURON_RT_VISIBLE_CORES`. The two-chip numbers were measured with `GPU_MEM_UTIL=0.70`.

**Profiling.** `PROFILE_DIR=/path neuron/serve_gemma4_decision.sh ...` mounts `/start_profile` and `/stop_profile` and writes rank 0's device profiles there; `neuron-explorer view -d /path --output-format summary-text` summarizes them. The profiler needs device memory: run it with `GPU_MEM_UTIL=0.70` (at 0.90 it fails with `Allocation Failure`).

### Startup time

The first start of a configuration compiles its graphs (`~/.cache/vllm/neuron`); later starts reuse them.

| Configuration | First start (compilation) |
|---|---:|
| Contrib model, bucket `512` | 483 s (224 s from the cache) |
| Contrib model, buckets `128…2048` | 640 s |
| `PACK=1`, segmented attention, 7 buckets | 747 s |
| `PACK=8`, NKI attention, NKI MLP, 10 buckets, one chip | 885 s |
| the same, two chips at TP=8 | 594 s |
| `PACK=8`, NKI attention, torch MLP (default), one chip | 812 s |

The first start after a reboot can take several more minutes, because the 62 GB of weights are read from a cold EBS volume (about 130 MB/s).

## Serving a trained checkpoint

vLLM Neuron has no LoRA path for this contrib model, so merge the adapter into the base weights first:

```bash
$VENV/bin/python neuron/merge_lora.py --base ~/models/gemma-4-31B-it --adapter checkpoints/<run>/checkpoint-1500 \
    --out ~/models/gemma4-31b-decision
neuron/serve_gemma4_decision.sh ~/models/gemma4-31b-decision
$VENV/bin/python neuron/decision_client.py --model ~/models/gemma4-31b-decision \
    --head ~/models/gemma4-31b-decision/scoring_head.json --out outputs/neuron/od_trained
```

`merge_lora.py` does the following:
- writes W + (α/r)·B·A (α/√r with rsLoRA) in float32 and stores it in BF16, streaming the tensors into 5 GB shards;
- keeps the base checkpoint's key names, matching the adapter's peft and ms-swift prefixes by the longest suffix;
- copies the config, tokenizer and chat template, and the adapter's `scoring_head.json`.

It supports plain LoRA on linear weights only: no DoRA, no `modules_to_save`. `tests/test_neuron_decision.py` checks it against the closed form on a synthetic checkpoint. On a real checkpoint (`jeff_gemma4_31b_j11_ce/checkpoint-800`), the merged model served by vLLM on a GPU scores 87.7 on OpenDecisions at T = 1, the same as the ms-swift evaluation of the unmerged checkpoint (87.68) ([speed.md](speed.md#how-to-reproduce-on-a-gpu)). The merged checkpoint has not been served on Trainium2 yet. A `letter16` head also needs the grouping for choice questions with more than 16 options (`scripts/predict_decision_sets.py`), which `decision_client.py` does not do.

## Files

| File | Role |
|---|---|
| `neuron/gemma4/` | Gemma 4 31B (text) for vLLM Neuron, from vLLM Neuron's `contrib/models/gemma4` (release 0.32.0.1.3.0, Apache-2.0), with the new prefill attention (`src/prefill_attention.py`), prefill packing (`src/packing.py`) and the attention of a packed step (`src/packed_prefill_attention.py`); changes listed in its `NOTICE` |
| `neuron/gemma4/test/device_packed_attention.py` | on a Neuron core: the NKI kernel with packing bounds against the float32 version, error and time |
| `neuron/gemma4/test/device_fused_qkv.py`, `device_layer_parts.py` | on a Neuron core: nkilib's fused QKV kernel against the torch path; the times of the MLP (kernel and torch) and the projections of one layer |
| `neuron/serve_gemma4_decision.sh` | starts the server (TP=4 or 8, LNC=2, log-probabilities, packing, prefill buckets) |
| `neuron/pack_check.py` | through a server: each prompt packed against alone, and packed with different companions (leakage) |
| `neuron/decision_neuron.py` | the `generic_decision_chat` prompt and the letter head on the host |
| `neuron/decision_client.py` | async client for the server, and OpenDecisions predictions and scoring |
| `neuron/bench_decision.py` | latency against prompt length, and throughput against concurrency |
| `neuron/stress_decision.py` | stress test: random-token prompts, throughput and latency against concurrency (also used on GPUs) |
| `neuron/sustained_decision.py` | sustained load: OpenDecisions questions at fixed concurrency for minutes per level, mean latency and questions/s per minute (also for GPUs) |
| `neuron/check_against_hf.py` | letter log-probabilities compared with a Hugging Face forward on CPU |
| `neuron/merge_lora.py` | merges a LoRA checkpoint into the base weights for serving |
| `neuron/results/`, `results/benchmark/trn2*/` | the measurements above (scores, benchmarks, the HF comparison) |
| `tests/test_neuron_decision.py` | unit tests: head layout and formula, top-k floor, `scoring_head.json`, the prompt against ms-swift's, the LoRA merge |

## Limits and next steps

- **Prefill packing** is done (`PACK=8`). What is left of it:
  - prefix caching and chunked prefill are off while packing; a prompt is at most `MAX_MODEL_LEN` tokens and one step;
  - the stress test on one chip falls past 8 requests in flight; that is the power management over the run (the steps stay full: about 1,970 tokens and 4 prompts each, logged with `GEMMA4_PACK_LOG=200`), and the 5-minute sustained levels are flat from 8 to 32;
  - `PACK=16` with 4,096-token steps was about as fast on two chips (18.64 against 18.14 questions/s at best, 16.48 against 16.70 on the full run), so it is not the default.
- **LNC=1 (8 physical cores, TP=8).** Not available: the contrib model's NKI KV-cache kernels do not compile at LNC=1 (`NCC_INKI009 Unrecognized DRAM input location`).
- **Weights.** BF16 only, like the GPU runs it is compared with: the contrib model loads no FP8 checkpoints. FP8 weights would halve the weight memory and could allow TP=2 with two replicas per chip; FP8 on the GPUs would speed them up as well.
- **Compute efficiency.** A 2,048-token step is matmul-bound (50% MFU, the tensor engine active 72% of the step) and power-throttled to about 71% of the tensor engine's rate. The compiler already fuses the norms and RoPE (nkilib's fused QKV kernel was slower); what is left is the 10% in collectives and the power limit, which caps the sustained speed below the short-run speed.
- **Trained checkpoints.** The merge is verified on a real checkpoint on GPU; serving a merged checkpoint on Trainium2 is not measured yet (see above).
- **Text only.** The vision and audio towers are not served.

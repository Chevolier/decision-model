# Serving the decision model on AWS Trainium2 (Gemma-4-31B-it, trn2.3xlarge)

This document covers serving the decision model on one `trn2.3xlarge` with vLLM Neuron, and its accuracy and speed there.

- Model: Gemma-4-31B-it in BF16.
- Instance: one Trainium2 chip, 4 logical NeuronCores at LNC=2, 96 GB of HBM.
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

# 3. serve (OpenAI-compatible, port 8000)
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
- `neuron/bench_decision.py`: latency against prompt length, and throughput on OpenDecisions prompts at concurrency 1–8, with a different slice of a shuffled OpenDecisions for each level;
- `neuron/stress_decision.py`: 512-token random prompts at concurrency 1–128.

Zero-shot head, top-64 log-probabilities, prefix caching on. The results are in [results/benchmark/trn2/](../results/benchmark/trn2/) (current), `results/benchmark/trn2_attn/` (new attention, five buckets) and `results/benchmark/trn2_baseline/` (the contrib model as shipped).

### What was optimized

1. **Prefill attention** (`neuron/gemma4/src/prefill_attention.py`). Gemma 4's head dims (256, 512) are above the 128 that vLLM Neuron's NKI attention kernels take, so segmented prefill fell back to the plugin's torch implementation. In every layer that fallback:
   - gathers the whole block-table span (`max_model_len` = 4096 tokens), even for a 128-token prompt;
   - copies K and V for every query head;
   - computes in float32 over all of it.

   The replacement keeps the float32 math and the masks, and changes what it reads:
   - it reads the cache with the NKI gather kernel, as the decode path does;
   - the 50 sliding-window layers read only the blocks their 1024-token window can see (about 1.2k–3k tokens, depending on the bucket);
   - GQA is grouped instead of expanded.

   `GEMMA4_PREFILL_ATTENTION=plugin` switches back to the plugin's attention. `test/unit/test_prefill_attention.py` checks the new attention against the plugin's on CPU.
2. **Prefill buckets** `128,256,384,512,768,1024,2048`. 384 and 768 take the 21% and 15% of OpenDecisions prompts that otherwise pad to 512 and 1024.

Accuracy is unchanged: full OpenDecisions Capability 72.7, against 72.9 before (per-type accuracy within 0.2 points). On the 12 questions whose letter log-probabilities moved most, the new path is as close to the Hugging Face reference as the old one: mean option-probability TVD 0.065 against 0.127.

**Latency of one decision against prompt length** (one request at a time, random tokens, never cached; p50 of 5):

| Prompt tokens | Contrib model, buckets `128…2048` | New attention, 5 buckets | **Now** (new attention, 7 buckets) | H100 |
|---:|---:|---:|---:|---:|
| 128 | 166 ms | 123 ms | **121 ms** | 35 ms |
| 256 | 194 ms | 139 ms | **138 ms** | 37 ms |
| 512 | 260 ms | 193 ms | **191 ms** | 57 ms |
| 1024 | 393 ms | 309 ms | **309 ms** | 111 ms |
| 2048 | 699 ms | 606 ms | **607 ms** | 210 ms |
| 4000 | 1392 ms | 1211 ms | **1209 ms** | 407 ms |

**Throughput on OpenDecisions prompts** (questions/s, then latency p50 / p99 in ms; 200 questions per level; prompts average 425 tokens):

| Concurrency | Contrib model | **Now** |
|---:|---:|---:|
| 1 | 3.48 (259 / 700) | **4.93** (173 / 607) |
| 2 | 3.60 (514 / 1,088) | **5.01** (359 / 843) |
| 4 | 3.60 (1,093 / 1,530) | **5.08** (775 / 1,217) |
| 8 | 3.64 (2,121 / 2,947) | **5.15** (1,473 / 2,268) |

The full OpenDecisions run (2352 questions, 1.0M prompt tokens, concurrency 4) took 456 s: 5.16 questions/s, against 2.99 with the contrib model and a single 512 bucket.

**Stress test** (512-token random prompts; prompt tokens/s, questions/s, latency p50 / p99):

| Concurrency | Contrib model | **Now** |
|---:|---:|---:|
| 1 | 2,000, 3.9 (256 / 258 ms) | **2,661, 5.2** (192 / 196 ms) |
| 2 | 2,038, 4.0 (502 / 506 ms) | **2,727, 5.3** (375 / 380 ms) |
| 8 | 2,038, 4.0 (2,008 / 2,020 ms) | **2,718, 5.3** (1,507 / 1,516 ms) |
| 32 | 2,038, 4.0 (8,034 / 8,068 ms) | **2,719, 5.3** (6,020 / 6,047 ms) |
| 128 | 2,037, 4.0 (32,166 / 32,212 ms) | **2,722, 5.3** (24,064 / 24,134 ms) |

No request failed. All levels (1–128) are in `results/benchmark/trn2/stress.md`.

What sets these numbers:
- **Concurrency does not add throughput.** vLLM Neuron prefills one sequence per step (`max_prefills_per_batch = 1` in its scheduler). A decision is only a prefill, so requests queue: latency grows linearly with concurrency, and throughput is flat from 1 to 128 requests in flight. Serve at concurrency 1–2.
- **Each prefill step has a fixed cost of about 120 ms.** Larger segments are more efficient: about 3.3k tokens/s at 1024–4000 tokens, against 2.7k at 512 and 1.1k at 128.
- **Where a step's time goes.** A device profile of a 512-token step (`/start_profile`, rank 0) shows:
  - 179 ms on the device; the client sees about 192 ms;
  - the tensor engine busy 50% of the time (27% MFU);
  - collectives about 12 ms;
  - power and activity throttling active for almost all of the step, with the tensor engine limited to 81% utilization.
- **Against GPUs.** One Trainium2 chip reaches 26% of an H100's prompt tokens/s in the stress test (2,730 against 10,578) and 20% on OpenDecisions prompts (5.15 against 25.3 questions/s). Before these changes it was 19% and 14%. The cost per million decisions went from $170 to $121, against $66–85 on GPUs ([speed.md](speed.md)).
- **Capacity.** One `trn2.3xlarge` decides about 18.5k OpenDecisions-sized questions per hour.

### Startup time

The first start of a configuration compiles its graphs (`~/.cache/vllm/neuron`); later starts reuse them.

| Configuration | First start (compilation) |
|---|---:|
| Contrib model, bucket `512` | 483 s (224 s from the cache) |
| Contrib model, buckets `128…2048` | 640 s |
| New attention, buckets `128…2048` | 874 s |
| New attention, 7 buckets (default) | 747 s |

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
| `neuron/gemma4/` | Gemma 4 31B (text) for vLLM Neuron, from vLLM Neuron's `contrib/models/gemma4` (release 0.32.0.1.3.0, Apache-2.0), with the new prefill attention (`src/prefill_attention.py`; changes listed in its `NOTICE`) |
| `neuron/serve_gemma4_decision.sh` | starts the server (TP=4, LNC=2, log-probabilities, prefill buckets) |
| `neuron/decision_neuron.py` | the `generic_decision_chat` prompt and the letter head on the host |
| `neuron/decision_client.py` | async client for the server, and OpenDecisions predictions and scoring |
| `neuron/bench_decision.py` | latency against prompt length, and throughput against concurrency |
| `neuron/stress_decision.py` | stress test: random-token prompts, throughput and latency against concurrency (also used on GPUs) |
| `neuron/check_against_hf.py` | letter log-probabilities compared with a Hugging Face forward on CPU |
| `neuron/merge_lora.py` | merges a LoRA checkpoint into the base weights for serving |
| `neuron/results/` | the measurements above (scores, benchmarks, the HF comparison) |
| `tests/test_neuron_decision.py` | unit tests: head layout and formula, top-k floor, `scoring_head.json`, the prompt against ms-swift's, the LoRA merge |

## Limits and next steps

- **Prefill batching.** This is the largest remaining step. vLLM Neuron prefills one sequence per step. Packing several decisions into one 2048-token segment would run them at the ~3.3k tokens/s of large segments, against about 2.1k on OpenDecisions now: about 1.5 times the throughput, close to GPU cost per decision. It needs changes in three places:
  - the plugin's scheduler (`max_prefills_per_batch`);
  - the runner's prefill metadata;
  - the model's prefill attention (one block table and prior length per sequence, and a block-diagonal mask).
- **LNC=1 (8 physical cores, TP=8).** Not available: the contrib model's NKI KV-cache kernels do not compile at LNC=1 (`NCC_INKI009 Unrecognized DRAM input location`).
- **Weights.** BF16 only: the contrib model loads no FP8 checkpoints, and an FP8 KV cache does not work with prefix caching. FP8 weights would halve the weight memory and could allow TP=2 with two replicas per chip.
- **Compute efficiency.** The tensor engine is busy half of each prefill step (27% MFU), and the chip is power-throttled for most of it. Attention kernels for head dims 256/512 and fewer collectives per layer would help.
- **Trained checkpoints.** The merge is verified on a real checkpoint on GPU; serving a merged checkpoint on Trainium2 is not measured yet (see above).
- **Text only.** The vision and audio towers are not served.

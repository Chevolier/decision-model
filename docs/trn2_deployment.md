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
#    and the stress test of docs/speed.md (512-token random prompts, concurrency 1 to 512)
$VENV/bin/python neuron/stress_decision.py --model ~/models/gemma-4-31B-it --out results/benchmark/trn2 \
    --concurrency 1,2,4,8,16,32,64,128,256,512 --tokens 512

# 6. accuracy against a Hugging Face forward on CPU (stop the server first: it needs the host memory)
$VENV/bin/python neuron/check_against_hf.py --model ~/models/gemma-4-31B-it --run outputs/neuron/od_zeroshot --n 60
```

`neuron/serve_gemma4_decision.sh` starts from the contrib model's tested configuration and changes three things:
- **Log-probabilities on:** `--max-logprobs 64`, `--logprobs-mode raw_logprobs` and `neuron_config.max_logprobs`.
- **Prefill buckets `128,256,512,1024,2048`:** a prefill chunk is padded to the smallest bucket that fits, and the largest bucket is the prefill segment. The contrib default is a single 512 bucket.
- **`--max-model-len 4096`:** OpenDecisions prompts are 1730 tokens at most.

It keeps the rest of the contrib configuration:
- TP=4, because the 62 GB of weights do not fit at TP=2 (24 GB per logical core);
- prefix caching;
- synchronous scheduling;
- on-device greedy sampling;
- `--max-num-seqs 4`.

Environment overrides are listed in the script's header (`PREFILL_BUCKETS`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `MAX_LOGPROBS`, `PORT`).

The client can be used from other code: `DecisionClient(url, head).decide(kind, prompt_ids(...), n_options)` returns the option probabilities, the request latency and the raw top-k (`neuron/decision_client.py`).

### Startup time

The first start of a configuration compiles its graphs. Later starts reuse the compile cache in `~/.cache/vllm/neuron`.

| Prefill buckets | First start (compilation) | Restart from the cache |
|---|---:|---:|
| `512` | 483 s | 224 s |
| `128,256,512,1024,2048` (default) | 640 s | not measured |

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

Measured with `neuron/bench_decision.py` against the server: zero-shot head, top-64 log-probabilities, prefix caching on. Each concurrency level uses a different slice of a shuffled OpenDecisions, so the cache only reuses the shared system prompt. The full numbers are in [neuron/results/](../neuron/results/).

**Latency of one decision against prompt length** (one request at a time, random tokens, never cached; p50 of 5):

| Prompt tokens | Bucket `512` only | Buckets `128…2048` (default) |
|---:|---:|---:|
| 128 | 263 ms | **166 ms** |
| 256 | 259 ms | **194 ms** |
| 512 | 258 ms | 260 ms |
| 1024 | 516 ms | **393 ms** |
| 2048 | 1026 ms | **699 ms** |
| 4000 | 2045 ms | **1392 ms** |

**Throughput on OpenDecisions prompts** (200 questions per level; prompts average 425 tokens, median 328, p99 1229, max 1730):

| Concurrency | Bucket `512`: questions/s | tokens/s | latency p50 / p99 | Buckets `128…2048`: questions/s | tokens/s | latency p50 / p99 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.83 | 1217 | 261 / 773 ms | **3.48** | 1496 | 259 / 700 ms |
| 2 | 2.97 | 1234 | 516 / 1278 ms | 3.60 | 1497 | 514 / 1088 ms |
| 4 | 3.02 | 1272 | 1281 / 1792 ms | 3.60 | 1517 | 1093 / 1530 ms |
| 8 | 3.01 | 1267 | 2563 / 3588 ms | **3.64** | 1533 | 2121 / 2947 ms |

The full OpenDecisions run (single 512 bucket, concurrency 4) took 787 s for 2352 questions and 1.0M prompt tokens: 2.99 questions/s.

What sets these numbers:
- **Each prefill segment has a fixed cost.**
  - With one 512 bucket, every prompt of up to 512 tokens costs the same ~258 ms, and longer prompts cost 258 ms per 512 tokens.
  - Smaller buckets help short prompts.
  - Larger buckets process long prompts at up to ~2.9k tokens/s, against 2.0k with 512-token segments.
- **Concurrency does not add throughput.** vLLM Neuron prefills one sequence at a time ("Neuron only supports chunking prefills with batch size 1"). A decision is only a prefill, so requests queue: latency grows linearly with concurrency and throughput stays at ~3.6 questions/s. Run at concurrency 1–2 for latency, or keep a short queue for throughput.
- **Capacity.** One `trn2.3xlarge` decides about 13k OpenDecisions-sized questions per hour with the default buckets. Throughput scales with the number of instances.
- **Against GPUs.** The same client and benchmark against vLLM 0.32.0 on one GPU (merged LoRA, one full model per GPU) give 57 ms at 512 tokens and 25.3 OpenDecisions questions/s on an H100, the same on an H200, and 103 ms and 13.8 questions/s on an RTX Pro 6000. One Trainium2 chip has about 15% of an H100's throughput and costs about twice as much per decision ($170 against $76–85 per million). Tables, the stress test and prices: [speed.md](speed.md).
- **Why it isn't faster.** 260 ms for 512 tokens is about 20% of the chip's BF16 peak for a 31B model. Gemma 4's head dims (256 and 512) are above the 128 that the plugin's NKI attention kernels accept, so attention runs in PyTorch.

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
| `neuron/gemma4/` | Gemma 4 31B (text) for vLLM Neuron, copied unchanged from vLLM Neuron's `contrib/models/gemma4` (release 0.32.0.1.3.0, Apache-2.0; see its README for the model notes) |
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

- **Weights.** BF16 only: the contrib model loads no FP8 checkpoints, and an FP8 KV cache does not work with prefix caching. FP8 weights would halve the weight memory and could allow TP=2 with two replicas per chip.
- **Prefill batching.** Prefill runs one sequence at a time. Packing several short decisions into one prefill segment would raise throughput, but the plugin does not do it today.
- **Buckets.** More bucket sizes (for example 384, near the median OpenDecisions prompt) would cut padding further, at the cost of more compilation.
- **Trained checkpoints.** The merge is verified on a real checkpoint on GPU; serving a merged checkpoint on Trainium2 is not measured yet (see above).
- **Stress test.** `neuron/stress_decision.py` (random-token prompts, concurrency 1 to 512) has been run on GPUs only ([speed.md](speed.md)); run it here and put the results in `results/benchmark/trn2/`.
- **Text only.** The vision and audio towers are not served.

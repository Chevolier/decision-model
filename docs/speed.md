# Speed and cost per chip: H100, H200, RTX Pro 6000 and Trainium2

The decision model (Gemma-4-31B-it with the merged LoRA of `jeff_gemma4_31b_j11_ce/checkpoint-800`, bf16) served on one
chip at a time. Nothing is split across chips. Each GPU runs a full model in its own vLLM server. On Trainium2 the model
is split over the 4 logical NeuronCores of one chip (TP=4 at LNC=2, [trn2_deployment.md](trn2_deployment.md)), which is
still one chip.

A decision is one prefill and one output token: `/v1/completions` with the prompt as token ids, `max_tokens=1` and the
top-64 log-probabilities. The client applies the letter head on the host. Every chip is measured with the same client
code (`neuron/bench_decision.py`, `neuron/stress_decision.py`), so the numbers compare the serving stacks, not the
clients.

| Chip | Memory | Instance used | Engine |
|---|---|---|---|
| NVIDIA H100 | 80 GB | p5.48xlarge, one GPU | vLLM 0.32.0 (`vllm/vllm-openai:v0.32.0`) |
| NVIDIA H200 | 141 GB | p5en.48xlarge, one GPU | vLLM 0.32.0 |
| NVIDIA RTX PRO 6000 Blackwell Server Edition | 96 GB | g7e.4xlarge (one GPU) | vLLM 0.32.0 |
| AWS Trainium2 | 96 GB | trn2.3xlarge (one chip) | vLLM Neuron 0.32.0.1.3.0, default prefill buckets 128…2048 |

The Trainium2 numbers are the existing measurements in [neuron/results/](../neuron/results/) (zero-shot weights, which
cost the same compute as merged weights). They cover concurrency 1–8 on OpenDecisions prompts and have no stress test
yet. `neuron/stress_decision.py` runs unchanged against the vLLM Neuron server; its results go in
`results/benchmark/trn2/` and replace the Trainium2 rows below.

## How to reproduce on a GPU

```bash
# 1. merge the LoRA into the base weights (the same script as for Trainium2), inside the vLLM image
docker run --rm -v $N:$N -v $PWD:/repo -w /repo --entrypoint python3 vllm/vllm-openai:v0.32.0 -I \
    neuron/merge_lora.py --base $N/models/gemma-4-31B-it --adapter <checkpoint> \
    --out $N/models/gemma4-31b-decision

# 2. one server per GPU (here GPU 0, port 8000); on an 8-GPU instance start one per GPU with ports 8000-8007
docker run -d --name vllm_dec --gpus device=0 --ipc=host --network host -v $N:$N -e HF_HUB_OFFLINE=1 \
    vllm/vllm-openai:v0.32.0 --model $N/models/gemma4-31b-decision --served-model-name decision --port 8000 \
    --dtype bfloat16 --max-model-len 4096 --max-logprobs 64 --logprobs-mode raw_logprobs --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}'

# 3. the benchmarks, from the same image (the client needs transformers and httpx)
R="docker run --rm --network host -v $N:$N -v $PWD:/repo -w /repo --entrypoint python3 vllm/vllm-openai:v0.32.0 -I"
$R neuron/bench_decision.py --model $N/models/gemma4-31b-decision --out results/benchmark/h100
$R neuron/stress_decision.py --model $N/models/gemma4-31b-decision --out results/benchmark/h100 \
    --concurrency 1,2,4,8,16,32,64,128,256,512 --tokens 512

# 4. the figure and the tables below
python3 -I scripts/plot_stress.py --out results/benchmark/chips.png --run "H100=results/benchmark/h100" \
    --run "Trainium2=neuron/results/bench_buckets_128-2048.json" --price "H100=p5.48xlarge (8 GPUs):55.04:8" ...
```

`$N` is a local NVMe directory. A server is ready 80–190 s after it starts, including compilation and the CUDA graph
capture. After the weights (59 GB) the server has 10 GB of KV cache on
an H100, 25 GB on an RTX Pro 6000, and more on an H200.

**Accuracy through vLLM.** With the merged checkpoint on one H200, OpenDecisions scores 87.7 at T = 1 (Intelligence
82.5, Calibration 93.0), the same as the ms-swift evaluation of the unmerged checkpoint (87.68). This also validates
`merge_lora.py` on a real checkpoint. With the fitted temperatures it scores 88.4 (82.5 / 94.2). That is within the
numerical noise between GPUs of the 88.9 reported in the [README](../README.md); the H100 rerun gave 88.5.

## Results

![Latency against prompt length, throughput and latency against concurrency](../results/benchmark/chips.png)

All numbers: [results/benchmark/](../results/benchmark/), with the tables in [chips.md](../results/benchmark/chips.md).

**Latency of one decision against prompt length** (one request at a time, random token ids, never cached, p50 of 5):

| Chip | 128 | 256 | 512 | 1,024 | 2,048 | 4,000 |
|---|---:|---:|---:|---:|---:|---:|
| H100 | 35 ms | 37 ms | 57 ms | 111 ms | 210 ms | 407 ms |
| H200 | 26 ms | 35 ms | 56 ms | 111 ms | 212 ms | 410 ms |
| RTX Pro 6000 | 54 ms | 62 ms | 103 ms | 198 ms | 394 ms | 806 ms |
| Trainium2 | 166 ms | 194 ms | 260 ms | 393 ms | 699 ms | 1,392 ms |

**Throughput on OpenDecisions prompts** (questions/s, then latency p50 / p99 in ms; 200 questions per level, a
different slice of a shuffled OpenDecisions for each level; prompts average about 425 tokens):

| Concurrency | H100 | H200 | RTX Pro 6000 | Trainium2 |
|---:|---:|---:|---:|---:|
| 1 | 19.03 (43 / 117) | 20.20 (40 / 117) | 10.55 (80 / 228) | 3.48 (259 / 700) |
| 2 | 20.95 (87 / 183) | 21.93 (83 / 194) | 11.05 (171 / 396) | 3.60 (514 / 1,088) |
| 4 | 24.51 (166 / 248) | 24.70 (162 / 234) | 12.89 (308 / 448) | 3.60 (1,093 / 1,530) |
| 8 | 25.26 (307 / 477) | 25.80 (307 / 482) | 13.76 (563 / 912) | 3.64 (2,121 / 2,947) |

**Stress test** (`neuron/stress_decision.py`): 512-token prompts of random token ids, new ids for every request, one
output token. At each level that many workers send requests back to back, max(200, 8 × concurrency) requests after one
warm-up wave. Prompt tokens/s, questions/s, then latency p50 / p99 in ms:

| Concurrency | H100 | H200 | RTX Pro 6000 | Trainium2 |
|---:|---:|---:|---:|---:|
| 1 | 8,708, 17.0 (59 / 61) | 8,791, 17.2 (58 / 63) | 5,085, 9.9 (101 / 101) | to be measured |
| 2 | 9,259, 18.1 (110 / 113) | 9,199, 18.0 (111 / 115) | 5,202, 10.2 (197 / 198) | |
| 4 | 9,939, 19.4 (206 / 211) | 9,864, 19.3 (207 / 213) | 5,467, 10.7 (374 / 376) | |
| 8 | 10,145, 19.8 (403 / 410) | 10,103, 19.7 (405 / 414) | 5,665, 11.1 (723 / 728) | |
| 16 | 10,406, 20.3 (785 / 806) | 10,229, 20.0 (800 / 814) | 5,751, 11.2 (1,422 / 1,443) | |
| 32 | 10,578, 20.7 (1,540 / 1,870) | 10,283, 20.1 (1,587 / 1,664) | 5,768, 11.3 (2,835 / 2,956) | |
| 64 | 10,348, 20.2 (3,380 / 3,562) | 10,220, 20.0 (3,196 / 3,789) | 5,788, 11.3 (5,649 / 6,067) | |
| 128 | 10,350, 20.2 (6,445 / 7,271) | 10,172, 19.9 (6,411 / 7,077) | 5,789, 11.3 (11,305 / 11,756) | |
| 256 | 10,422, 20.4 (12,355 / 14,472) | 10,176, 19.9 (12,821 / 12,904) | 5,791, 11.3 (22,606 / 22,628) | |
| 512 | 10,563, 20.6 (24,436 / 25,165) | 10,180, 19.9 (25,639 / 25,861) | 5,792, 11.3 (45,209 / 45,233) | |

One request of 4,096 failed at concurrency 512 on the H100; there were no other failures.

What the numbers say:
- **A decision is compute-bound.** It is a single prefill with nothing to decode, so the H100 and the H200 (the same
  compute, more and faster memory) are equally fast. The RTX Pro 6000 runs at about 55% of their speed, and one
  Trainium2 chip at about 15% (1,533 against 10,000–10,600 prompt tokens/s).
- **Each GPU saturates early.** Throughput reaches its plateau at 8–16 requests in flight. Beyond that, extra
  concurrency only queues: each doubling doubles the latency and adds nothing. Serve at concurrency 4–8 per GPU (p99
  under 0.5 s on H100/H200 for OpenDecisions prompts) and scale out with replicas.
- **One model per GPU scales linearly.** On a p5en.48xlarge with 8 servers, each at concurrency 8 on 1,000
  OpenDecisions prompts at the same time, every GPU kept its single-GPU speed: 25.4–26.2 questions/s each and 205.7 in
  total, about 740,000 decisions per hour ([results/benchmark/h200x8/](../results/benchmark/h200x8/)).
- **Short prompts.** Below about 256 tokens a GPU decision costs a fixed 26–60 ms. On Trainium2 each prefill segment has
  a fixed cost of about 166 ms.

## Cost per million decisions

The best measured throughput on OpenDecisions prompts, from the table above, priced at the EC2 Linux rates. On-demand
prices are from the public price list for us-east-1 and us-east-2, which charge the same; the list was read on 9 and
11 December 2026. Trn2 has no on-demand price; it is sold through EC2 Capacity Blocks for ML, and the price is the 24-hour
quote of 10 December 2026, which varies with time and duration.

| Chip | Instance | USD per hour | Per chip | Decisions per hour per chip | USD per 1M decisions |
|---|---|---:|---:|---:|---:|
| H100 | p5.48xlarge, 8 GPUs (p5.4xlarge, 1 GPU, costs the same per GPU) | $55.04 | $6.88 | 90,951 | **$76** |
| H100 | p5.48xlarge, Capacity Block, us-east-2 | $47.76 | $5.97 | 90,951 | **$66** |
| H200 | p5en.48xlarge, 8 GPUs | $63.30 | $7.91 | 92,891 | **$85** |
| RTX Pro 6000 | g7e.4xlarge, 1 GPU | $4.00 | $4.00 | 49,530 | **$81** |
| Trainium2 | trn2.3xlarge, Capacity Block, sa-east-1 | $2.24 | $2.24 | 13,110 | **$170** |

- The three GPUs cost about the same per decision, $76–85 on demand. The H100 is the cheapest because it is as fast as
  the H200 and costs less.
- The RTX Pro 6000 is the cheapest per hour. g7e.2xlarge ($3.36 per hour) has the same GPU with fewer vCPUs and 64 GiB
  of host memory. It would cost $68 per million decisions at the same speed, but it has not been measured.
- Trainium2 costs about twice as much per decision with the current vLLM Neuron stack: the chip is 1.8–3.5 times cheaper
  per hour than these GPUs but 3.8–7 times slower. Packing several decisions into one prefill segment and attention
  kernels for Gemma 4's head dimensions would change this ([trn2_deployment.md](trn2_deployment.md#limits-and-next-steps)).
- These are EC2 prices. SageMaker real-time endpoints (`ml.*` instances) are priced separately, and today's SageMaker
  server runs ms-swift's TransformersEngine, which is about 4 times slower than vLLM on the same H100 (6.5 against 25.3
  questions/s, [sagemaker.md](sagemaker.md#speed-of-gemma-4-31b-it-on-h100)).

# Speed and cost per chip: H100, H200, RTX Pro 6000 and Trainium2

The decision model (Gemma-4-31B-it with the merged LoRA of `jeff_gemma4_31b_j11_ce/checkpoint-800`, bf16), served on
one chip at a time. Each GPU runs the full model in its own vLLM server. "Trainium2, 1 chip" splits the model over the
4 logical NeuronCores of one chip (TP=4 at LNC=2, [trn2_deployment.md](trn2_deployment.md)). "Trainium2, 2 chips" is
one server over two chips (TP=8), priced as two chips.

A decision is one prefill and one output token: `/v1/completions` with the prompt as token ids, `max_tokens=1` and the
top-64 log-probabilities; the client applies the letter head. All chips use the same client
(`neuron/bench_decision.py`, `neuron/stress_decision.py`), so the numbers compare serving stacks.

| Chip | Memory | Instance used | Engine |
|---|---|---|---|
| NVIDIA H100 | 80 GB | p5.48xlarge, one GPU | vLLM 0.32.0 (`vllm/vllm-openai:v0.32.0`) |
| NVIDIA H200 | 141 GB | p5en.48xlarge, one GPU | vLLM 0.32.0 |
| NVIDIA RTX PRO 6000 Blackwell Server Edition | 96 GB | g7e.4xlarge (one GPU) | vLLM 0.32.0 |
| AWS Trainium2 | 96 GB | trn2.3xlarge layout (one chip, TP=4); chips 0–1 of a trn2.48xlarge (TP=8) for the two-chip run | vLLM Neuron 0.32.0.1.3.0, the Gemma 4 model in `neuron/gemma4` with prefill packing (8 prompts per step) and an NKI attention kernel for the packed step |

Trainium2 ([results/benchmark/trn2/](../results/benchmark/trn2/), [trn2_2chip/](../results/benchmark/trn2_2chip/)) ran
`neuron/serve_gemma4_decision.sh` with zero-shot weights (same compute as merged) and the optimizations in
[trn2_deployment.md](trn2_deployment.md#performance). All runs are BF16, no FP8. Older Trainium2 runs: before packing
in `results/benchmark/trn2_segattn/`, the contrib model as shipped in `results/benchmark/trn2_baseline/`.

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
    --concurrency 1,2,4,8,16,32,64,128 --tokens 512

# 4. the figure and the tables below
python3 -I scripts/plot_stress.py --out results/benchmark/chips.png --run "H100=results/benchmark/h100" \
    --run "Trainium2, 1 chip=results/benchmark/trn2" --price "H100=p5.48xlarge (8 GPUs):55.04:8" ...
```

`$N` is a local NVMe directory. A server is ready 80–190 s after start, including compilation and CUDA graph capture.
After the weights (59 GB) it has 10 GB of KV cache on an H100, 25 GB on an RTX Pro 6000, and more on an H200.

**Accuracy through vLLM.** The merged checkpoint on one H200 scores 87.7 on OpenDecisions at T = 1 (Intelligence
82.5, Calibration 93.0), the same as the ms-swift evaluation of the unmerged checkpoint (87.68), which also validates
`merge_lora.py`. With the fitted temperatures it scores 88.4 (82.5 / 94.2), within GPU-to-GPU noise of the 88.9 in the
[README](../README.md); the H100 rerun gave 88.5.

## Results

![Latency against prompt length, throughput and latency against concurrency](../results/benchmark/chips.png)

All numbers: [results/benchmark/](../results/benchmark/), with the tables in [chips.md](../results/benchmark/chips.md).

**Latency of one decision against prompt length** (one request at a time, random token ids, never cached, p50 of 5):

| Chip | 128 | 256 | 512 | 1,024 | 2,048 | 4,000 |
|---|---:|---:|---:|---:|---:|---:|
| H100 | 35 ms | 37 ms | 57 ms | 111 ms | 210 ms | 407 ms |
| H200 | 26 ms | 35 ms | 56 ms | 111 ms | 212 ms | 410 ms |
| RTX Pro 6000 | 54 ms | 62 ms | 103 ms | 198 ms | 394 ms | 806 ms |
| Trainium2, 1 chip | 78 ms | 78 ms | 134 ms | 194 ms | 407 ms | 868 ms |
| Trainium2, 2 chips | 62 ms | 60 ms | 82 ms | 133 ms | 238 ms | 448 ms |

**Throughput on OpenDecisions prompts** (questions/s, then latency p50 / p99 in ms; 200 questions per level, a
different slice of a shuffled OpenDecisions for each level; prompts average about 425 tokens). The GPUs were run at
1–8, where they had reached their plateau; the H200's 16 and 32 come from a second run with 400 questions per level
(`results/benchmark/h200/bench_c16_32.json`), and – marks levels not measured:

| Concurrency | H100 | H200 | RTX Pro 6000 | Trainium2, 1 chip | Trainium2, 2 chips |
|---:|---:|---:|---:|---:|---:|
| 1 | 19.03 (43 / 117) | 20.20 (40 / 117) | 10.55 (80 / 228) | 7.79 (135 / 257) | 11.37 (83 / 169) |
| 2 | 20.95 (87 / 183) | 21.93 (83 / 194) | 11.05 (171 / 396) | 8.31 (222 / 436) | 12.37 (155 / 287) |
| 4 | 24.51 (166 / 248) | 24.70 (162 / 234) | 12.89 (308 / 448) | 9.33 (437 / 603) | 15.27 (269 / 350) |
| 8 | 25.26 (307 / 477) | 25.80 (307 / 482) | 13.76 (563 / 912) | 9.84 (739 / 1,292) | 17.49 (420 / 730) |
| 16 | – | 26.43 (617 / 793) | – | 9.74 (1,611 / 2,391) | 18.25 (880 / 1,149) |
| 32 | – | 24.72 (1,142 / 2,668) | – | 8.92 (3,402 / 4,350) | 17.49 (1,728 / 2,242) |

**Stress test** (`neuron/stress_decision.py`): 512-token prompts of fresh random token ids, one output token. At each
level that many workers send requests back to back, max(200, 8 × concurrency) requests after one warm-up wave. Prompt
tokens/s, questions/s, then latency p50 / p99 in ms. No request failed.

| Concurrency | H100 | H200 | RTX Pro 6000 | Trainium2, 1 chip | Trainium2, 2 chips |
|---:|---:|---:|---:|---:|---:|
| 1 | 8,708, 17.0 (59 / 61) | 8,791, 17.2 (58 / 63) | 5,085, 9.9 (101 / 101) | 3,314, 6.5 (154 / 159) | 6,227, 12.2 (82 / 82) |
| 2 | 9,259, 18.1 (110 / 113) | 9,199, 18.0 (111 / 115) | 5,202, 10.2 (197 / 198) | 3,568, 7.0 (287 / 292) | 6,649, 13.0 (154 / 155) |
| 4 | 9,939, 19.4 (206 / 211) | 9,864, 19.3 (207 / 213) | 5,467, 10.7 (374 / 376) | 4,286, 8.4 (477 / 485) | 7,509, 14.7 (272 / 281) |
| 8 | 10,145, 19.8 (403 / 410) | 10,103, 19.7 (405 / 414) | 5,665, 11.1 (723 / 728) | 4,462, 8.7 (914 / 1,044) | 8,349, 16.3 (489 / 578) |
| 16 | 10,406, 20.3 (785 / 806) | 10,229, 20.0 (800 / 814) | 5,751, 11.2 (1,422 / 1,443) | 4,061, 7.9 (2,003 / 2,108) | 8,352, 16.3 (977 / 1,068) |
| 32 | 10,578, 20.7 (1,540 / 1,870) | 10,283, 20.1 (1,587 / 1,664) | 5,768, 11.3 (2,835 / 2,956) | 3,674, 7.2 (4,441 / 4,573) | 8,353, 16.3 (1,954 / 2,002) |
| 64 | 10,348, 20.2 (3,380 / 3,562) | 10,220, 20.0 (3,196 / 3,789) | 5,788, 11.3 (5,649 / 6,067) | 3,557, 6.9 (9,208 / 9,272) | 8,371, 16.3 (3,903 / 3,915) |
| 128 | 10,350, 20.2 (6,445 / 7,271) | 10,172, 19.9 (6,411 / 7,077) | 5,789, 11.3 (11,305 / 11,756) | 3,653, 7.1 (17,909 / 17,983) | 8,004, 15.6 (8,064 / 8,639) |

**Sustained load on Trainium2** (`neuron/sustained_decision.py`): OpenDecisions questions in a closed loop, 5 minutes
per level after 20 s of warm-up: questions/s and prompt tokens/s, latency mean / p50 / p99, and questions/s per
minute. The sweeps above run under a minute per level; under sustained load the chip's power management lowers its
clock until the speed settles ([results/benchmark/trn2_power/](../results/benchmark/trn2_power/)). The GPUs were not
run this long; their sweeps were flat from 8 to 128 requests in flight.

| Concurrency | Trainium2, 1 chip | Trainium2, 2 chips |
|---:|---|---|
| 1 | 6.93 q/s, 2,948 tok/s; 144 / 146 / 317 ms; by minute 7.5, 7.4, 6.8, 6.5, 6.4 | 11.51 q/s, 4,895 tok/s; 87 / 83 / 168 ms; by minute 11.6, 11.4, 11.4, 11.6, 11.5 |
| 8 | 8.00 q/s, 3,402 tok/s; 997 / 930 / 1,684 ms; by minute 8.5, 7.9, 7.7, 7.9, 8.0 | 16.06 q/s, 6,836 tok/s; 497 / 469 / 822 ms; by minute 17.4, 17.1, 15.6, 15.2, 15.1 |
| 16 | 8.06 q/s, 3,432 tok/s; 1,970 / 2,012 / 2,844 ms; by minute 7.9, 8.2, 8.0, 8.1, 8.2 | 15.57 q/s, 6,636 tok/s; 1,025 / 1,041 / 1,503 ms; by minute 15.6, 15.5, 15.7, 15.7, 15.4 |
| 32 | 8.01 q/s, 3,407 tok/s; 3,941 / 3,910 / 5,069 ms; by minute 7.7, 8.0, 8.0, 8.1, 8.3 | 15.43 q/s, 6,577 tok/s; 2,060 / 2,056 / 2,661 ms; by minute 15.3, 15.2, 15.8, 15.5, 15.3 |

What the numbers say:
- **A decision is compute-bound**: one prefill, nothing to decode. The H100 and the H200 (same compute, more memory)
  are equally fast; the RTX Pro 6000 runs at about 55% of their speed, one Trainium2 chip at about 40%. Before packing
  Trainium2 was at 26% (stress) and 20% (OpenDecisions); the contrib model as shipped at 19% and 14%.
- **Two Trainium2 chips beat an RTX Pro 6000** in every throughput test, sustained included, with lower latency from 256 tokens
  up. They reach 72% of an H100 on OpenDecisions prompts (62% sustained) and come close to its latency on long prompts.
- **Each GPU saturates at 8–16 requests in flight**; beyond that, latency doubles with each doubling of concurrency.
  Serve at concurrency 4–8 per GPU and scale out with replicas.
- **One model per GPU scales linearly.** On a p5en.48xlarge, 8 servers at concurrency 8, each on 1,000 OpenDecisions
  prompts at the same time, kept their single-GPU speed: 25.4–26.2 questions/s each, 205.7 in total, about 740,000
  decisions per hour ([results/benchmark/h200x8/](../results/benchmark/h200x8/)).
- **Short prompts have a fixed cost** below about 256 tokens: about 78 ms per prefill step on one Trainium2 chip and
  61 ms on two.
- **Serve Trainium2 at concurrency 8.** vLLM Neuron prefills one sequence per step; the Gemma 4 model in
  `neuron/gemma4` packs up to 8 prompts (about 2,048 tokens) into one step, which took one chip from 5.15 to 9.84
  questions/s in the sweep. More concurrency only adds latency.

## Cost per million decisions

Best measured OpenDecisions throughput from the tables above, at EC2 Linux rates; for Trainium2 also the sustained
throughput (concurrency 16, 5 minutes). On-demand prices are from the public price list for us-east-1 and us-east-2
(the same), read on 9 and 11 December 2026. Trn2 has no on-demand price: it is sold as EC2 Capacity Blocks for ML, and
the price is the 24-hour quote of 10 December 2026, which varies with time and duration.

| Chip | Instance | USD per hour | Per chip | Decisions per hour per chip | USD per 1M decisions |
|---|---|---:|---:|---:|---:|
| H100 | p5.48xlarge, 8 GPUs (p5.4xlarge, 1 GPU, costs the same per GPU) | $55.04 | $6.88 | 90,951 | **$76** |
| H100 | p5.48xlarge, Capacity Block, us-east-2 | $47.76 | $5.97 | 90,951 | **$66** |
| H200 | p5en.48xlarge, 8 GPUs | $63.30 | $7.91 | 92,891 | **$85** |
| RTX Pro 6000 | g7e.4xlarge, 1 GPU | $4.00 | $4.00 | 49,530 | **$81** |
| Trainium2, 1 chip, sweep | trn2.3xlarge, Capacity Block, sa-east-1 | $2.24 | $2.24 | 35,440 | **$63** |
| Trainium2, 1 chip, sustained | the same | $2.24 | $2.24 | 29,016 | **$77** |
| Trainium2, 2 chips, sweep | two chips at the trn2.3xlarge rate (one server, TP=8) | $4.48 | $2.24 | 32,850 | **$68** |
| Trainium2, 2 chips, sustained | the same | $4.48 | $2.24 | 28,026 | **$80** |

- The GPUs cost about the same per decision; the H100 is the cheapest, as fast as the H200 for less. A g7e.2xlarge
  ($3.36 per hour, the RTX Pro 6000 with fewer vCPUs and 64 GiB of host memory) would cost $68 per million at the same
  speed; it has not been measured.
- Trainium2 costs about as much per decision as the GPUs ($121 before packing, $170 with the contrib model as shipped):
  the chip is 1.8–3.5 times cheaper per hour and 1.7–3.2 times slower sustained. Two chips per server cost about the
  same per decision as one and halve the latency: one server per chip for cost, two for latency.
- The two-chip run used chips 0–1 of a trn2.48xlarge. A trn2.48xlarge (16 chips) could run eight such servers, or
  sixteen one-chip servers; this was not measured.
- These are EC2 prices. SageMaker real-time endpoints (`ml.*` instances) are priced separately; they run the same
  vLLM server and client code path ([sagemaker.md](sagemaker.md#inference)).

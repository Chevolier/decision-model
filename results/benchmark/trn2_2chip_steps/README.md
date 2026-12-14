# Trainium2, two chips: the steps to `../trn2_2chip/`

Gemma-4-31B-it on chips 0 and 1 of a trn2.48xlarge, TP=8 at LNC=2 (one vLLM server), bf16. Each directory has the
results of `bench_decision.py` (latency against prompt length, OpenDecisions throughput at concurrency 1-32),
`stress_decision.py` (512-token prompts, concurrency 1-128) and the full OpenDecisions score.

| Step | Configuration | OpenDecisions full run (q/s) | best q/s | Stress tok/s (concurrency 128) | Capability |
|---|---|---:|---:|---:|---:|
| `1_tp8` | TP=8, one prefill per step (vLLM Neuron default), segmented attention | 10.62 | 10.51 | 5,569 | 73.0 |
| `2_pack8_4096` | + up to 8 prompts packed per step, buckets 256-4096 | 12.20 | 12.51 | 6,428 | 73.3 |
| `3_pack8_2048_buckets` | + steps filled to 2,048 tokens, buckets every 256 up to 2,048, then 3,072 and 4,096 | 15.52 | 15.74 | 7,060 | 73.3 |
| `4_nki` (in git history, commit 7ea32d3) | + nkilib flash attention kernel for the packed step (`PACKED_ATTN=nki`, the default) | 16.70 | 18.14 | 7,746 | 73.1 |
| `../trn2_2chip` | + prefill MLP compiled from torch ops (`GEMMA4_PREFILL_MLP=torch`, the default; same speed at TP=8) | 16.48 | 18.25 | 8,004 | 72.9 |
| `5_nki_pack16_4096` | the same with 16 prompts and 4,096 tokens per step | 16.48 | 18.64 | 7,499 | 73.4 |

The full run is `decision_client.py` over all 2,352 items at concurrency 32 (16 for `1_tp8`); "best q/s" is the best level of
`bench_decision.py`.

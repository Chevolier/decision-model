## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 62 ms | 61 / 65 ms | 2067 |
| 256 | 60 ms | 60 / 68 ms | 4253 |
| 512 | 82 ms | 82 / 83 ms | 6242 |
| 1024 | 133 ms | 133 / 135 ms | 7671 |
| 2048 | 238 ms | 238 / 240 ms | 8604 |
| 4000 | 448 ms | 447 / 450 ms | 8929 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.37 | 4887 | 83 ms | 136 ms | 169 ms |
| 2 | 12.37 | 5150 | 155 ms | 220 ms | 287 ms |
| 4 | 15.27 | 6434 | 269 ms | 320 ms | 350 ms |
| 8 | 17.49 | 7361 | 420 ms | 654 ms | 730 ms |
| 16 | 18.25 | 7596 | 880 ms | 1100 ms | 1149 ms |
| 32 | 17.49 | 7588 | 1728 ms | 2073 ms | 2242 ms |

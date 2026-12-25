## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 62 ms | 61 / 63 ms | 2081 |
| 256 | 60 ms | 60 / 61 ms | 4272 |
| 512 | 78 ms | 78 / 79 ms | 6561 |
| 1024 | 141 ms | 140 / 142 ms | 7284 |
| 2048 | 283 ms | 283 / 284 ms | 7232 |
| 4000 | 618 ms | 618 / 619 ms | 6472 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.27 | 4416 | 79 ms | 142 ms | 286 ms |
| 2 | 11.14 | 4638 | 148 ms | 274 ms | 418 ms |
| 4 | 11.48 | 4836 | 360 ms | 424 ms | 566 ms |
| 8 | 11.54 | 4858 | 721 ms | 917 ms | 919 ms |
| 16 | 12.51 | 5209 | 1276 ms | 1280 ms | 1910 ms |
| 32 | 12.01 | 5209 | 2551 ms | 3182 ms | 3187 ms |

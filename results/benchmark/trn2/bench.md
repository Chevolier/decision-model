## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 118 ms | 117 / 121 ms | 1089 |
| 256 | 117 ms | 117 / 117 ms | 2192 |
| 512 | 156 ms | 155 / 156 ms | 3290 |
| 1024 | 228 ms | 228 / 229 ms | 4489 |
| 2048 | 407 ms | 406 / 418 ms | 5032 |
| 4000 | 868 ms | 845 / 871 ms | 4607 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.23 | 2679 | 156 ms | 230 ms | 282 ms |
| 2 | 6.57 | 2733 | 295 ms | 390 ms | 499 ms |
| 4 | 8.70 | 3668 | 470 ms | 563 ms | 619 ms |
| 8 | 9.66 | 4066 | 756 ms | 1176 ms | 1312 ms |
| 16 | 9.79 | 4076 | 1621 ms | 1994 ms | 2288 ms |
| 32 | 8.99 | 3901 | 3358 ms | 4037 ms | 4478 ms |

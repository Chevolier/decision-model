## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 61 ms | 59 / 63 ms | 2092 |
| 256 | 70 ms | 70 / 73 ms | 3643 |
| 512 | 98 ms | 97 / 99 ms | 5204 |
| 1024 | 169 ms | 169 / 170 ms | 6062 |
| 2048 | 330 ms | 329 / 331 ms | 6204 |
| 4000 | 653 ms | 653 / 658 ms | 6122 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.85 | 4235 | 92 ms | 171 ms | 332 ms |
| 2 | 10.22 | 4252 | 180 ms | 266 ms | 454 ms |
| 4 | 10.50 | 4424 | 373 ms | 471 ms | 621 ms |
| 8 | 10.51 | 4423 | 713 ms | 1018 ms | 1204 ms |
| 16 | 10.46 | 4356 | 1474 ms | 1821 ms | 2118 ms |
| 32 | 10.04 | 4355 | 3126 ms | 3412 ms | 3663 ms |

## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 121 ms | 119 / 123 ms | 1056 |
| 256 | 138 ms | 138 / 139 ms | 1857 |
| 512 | 191 ms | 191 / 195 ms | 2680 |
| 1024 | 309 ms | 308 / 310 ms | 3309 |
| 2048 | 607 ms | 606 / 610 ms | 3376 |
| 4000 | 1209 ms | 1207 / 1210 ms | 3308 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.93 | 2119 | 173 ms | 310 ms | 607 ms |
| 2 | 5.01 | 2086 | 359 ms | 544 ms | 843 ms |
| 4 | 5.08 | 2140 | 775 ms | 997 ms | 1217 ms |
| 8 | 5.15 | 2167 | 1473 ms | 1996 ms | 2268 ms |

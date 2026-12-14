## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 78 ms | 78 / 82 ms | 1633 |
| 256 | 78 ms | 78 / 78 ms | 3298 |
| 512 | 134 ms | 134 / 135 ms | 3821 |
| 1024 | 194 ms | 194 / 195 ms | 5281 |
| 2048 | 407 ms | 392 / 417 ms | 5028 |
| 4000 | 868 ms | 856 / 881 ms | 4607 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 7.79 | 3348 | 135 ms | 195 ms | 257 ms |
| 2 | 8.31 | 3459 | 222 ms | 326 ms | 436 ms |
| 4 | 9.33 | 3931 | 437 ms | 546 ms | 603 ms |
| 8 | 9.84 | 4144 | 739 ms | 1180 ms | 1292 ms |
| 16 | 9.74 | 4054 | 1611 ms | 2093 ms | 2391 ms |
| 32 | 8.92 | 3868 | 3402 ms | 4155 ms | 4350 ms |

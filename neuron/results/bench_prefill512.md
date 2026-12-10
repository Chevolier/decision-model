## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 263 ms | 259 / 264 ms | 487 |
| 256 | 259 ms | 259 / 261 ms | 990 |
| 512 | 258 ms | 258 / 259 ms | 1983 |
| 1024 | 516 ms | 513 / 516 ms | 1986 |
| 2048 | 1026 ms | 1016 / 1029 ms | 1996 |
| 4000 | 2045 ms | 2034 / 2053 ms | 1956 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.83 | 1217 | 261 ms | 517 ms | 773 ms |
| 2 | 2.97 | 1234 | 516 ms | 1018 ms | 1278 ms |
| 4 | 3.02 | 1272 | 1281 ms | 1540 ms | 1792 ms |
| 8 | 3.01 | 1267 | 2563 ms | 3069 ms | 3588 ms |

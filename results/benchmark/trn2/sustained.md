## Sustained load on OpenDecisions prompts (300 s per level after 20 s of warm-up)

| Concurrency | Questions/s | Prompt tokens/s | Latency mean | p50 | p90 | p99 | Questions/s by minute |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 6.93 | 2948 | 144 ms | 146 ms | 220 ms | 317 ms | 7.5, 7.4, 6.8, 6.5, 6.4 |
| 8 | 8.00 | 3402 | 997 ms | 930 ms | 1413 ms | 1684 ms | 8.5, 7.9, 7.7, 7.9, 8.0 |
| 16 | 8.06 | 3432 | 1970 ms | 2012 ms | 2493 ms | 2844 ms | 7.9, 8.2, 8.0, 8.1, 8.2 |
| 32 | 8.01 | 3407 | 3941 ms | 3910 ms | 4530 ms | 5069 ms | 7.7, 8.0, 8.0, 8.1, 8.3 |

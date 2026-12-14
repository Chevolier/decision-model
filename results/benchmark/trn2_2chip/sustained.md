## Sustained load on OpenDecisions prompts (300 s per level after 20 s of warm-up)

| Concurrency | Questions/s | Prompt tokens/s | Latency mean | p50 | p90 | p99 | Questions/s by minute |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 11.51 | 4895 | 87 ms | 83 ms | 136 ms | 168 ms | 11.6, 11.4, 11.4, 11.6, 11.5 |
| 8 | 16.06 | 6836 | 497 ms | 469 ms | 686 ms | 822 ms | 17.4, 17.1, 15.6, 15.2, 15.1 |
| 16 | 15.57 | 6636 | 1025 ms | 1041 ms | 1292 ms | 1503 ms | 15.6, 15.5, 15.7, 15.7, 15.4 |
| 32 | 15.43 | 6577 | 2060 ms | 2056 ms | 2377 ms | 2661 ms | 15.3, 15.2, 15.8, 15.5, 15.3 |

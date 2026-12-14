## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 60 ms | 60 / 64 ms | 2123 |
| 256 | 60 ms | 59 / 64 ms | 4298 |
| 512 | 79 ms | 78 / 80 ms | 6468 |
| 1024 | 141 ms | 140 / 142 ms | 7277 |
| 2048 | 283 ms | 283 / 286 ms | 7224 |
| 4000 | 619 ms | 618 / 620 ms | 6465 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.09 | 4768 | 79 ms | 143 ms | 189 ms |
| 2 | 12.12 | 5046 | 149 ms | 238 ms | 319 ms |
| 4 | 14.00 | 5898 | 288 ms | 364 ms | 407 ms |
| 8 | 15.36 | 6465 | 490 ms | 731 ms | 868 ms |
| 16 | 15.74 | 6554 | 1018 ms | 1273 ms | 1569 ms |
| 32 | 15.23 | 6606 | 2018 ms | 2329 ms | 2625 ms |

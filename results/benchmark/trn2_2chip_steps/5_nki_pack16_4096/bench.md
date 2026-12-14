## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 62 ms | 62 / 66 ms | 2055 |
| 256 | 62 ms | 62 / 65 ms | 4136 |
| 512 | 80 ms | 80 / 81 ms | 6372 |
| 1024 | 133 ms | 133 / 135 ms | 7695 |
| 2048 | 240 ms | 240 / 241 ms | 8534 |
| 4000 | 451 ms | 451 / 452 ms | 8867 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.43 | 4911 | 81 ms | 135 ms | 167 ms |
| 2 | 12.40 | 5159 | 152 ms | 220 ms | 289 ms |
| 4 | 15.30 | 6447 | 268 ms | 319 ms | 353 ms |
| 8 | 17.07 | 7186 | 444 ms | 600 ms | 705 ms |
| 16 | 18.36 | 7644 | 838 ms | 943 ms | 1409 ms |
| 32 | 18.64 | 8086 | 1773 ms | 1896 ms | 2340 ms |

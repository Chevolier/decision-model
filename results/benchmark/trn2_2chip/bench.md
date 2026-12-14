## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 62 ms | 61 / 64 ms | 2069 |
| 256 | 61 ms | 61 / 62 ms | 4186 |
| 512 | 80 ms | 79 / 81 ms | 6415 |
| 1024 | 133 ms | 133 / 134 ms | 7703 |
| 2048 | 240 ms | 239 / 241 ms | 8546 |
| 4000 | 451 ms | 451 / 452 ms | 8872 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.46 | 4928 | 80 ms | 134 ms | 167 ms |
| 2 | 12.46 | 5185 | 151 ms | 220 ms | 289 ms |
| 4 | 15.30 | 6447 | 269 ms | 319 ms | 349 ms |
| 8 | 17.54 | 7382 | 419 ms | 639 ms | 705 ms |
| 16 | 18.14 | 7552 | 896 ms | 1116 ms | 1186 ms |
| 32 | 17.59 | 7632 | 1717 ms | 2036 ms | 2238 ms |

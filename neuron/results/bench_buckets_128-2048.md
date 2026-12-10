## Latency against prompt length (one request at a time)

| Prompt tokens | Latency p50 | min / max | Prefill tokens/s |
|---:|---:|---:|---:|
| 128 | 166 ms | 166 / 167 ms | 769 |
| 256 | 194 ms | 191 / 195 ms | 1322 |
| 512 | 260 ms | 260 / 262 ms | 1966 |
| 1024 | 393 ms | 392 / 394 ms | 2603 |
| 2048 | 699 ms | 699 / 699 ms | 2931 |
| 4000 | 1392 ms | 1390 / 1394 ms | 2874 |

## Throughput on OpenDecisions prompts (200 questions per level)

| Concurrency | Questions/s | Prompt tokens/s | Latency p50 | p90 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.48 | 1496 | 259 ms | 395 ms | 700 ms |
| 2 | 3.60 | 1497 | 514 ms | 779 ms | 1088 ms |
| 4 | 3.60 | 1517 | 1093 ms | 1389 ms | 1530 ms |
| 8 | 3.64 | 1533 | 2121 ms | 2685 ms | 2947 ms |

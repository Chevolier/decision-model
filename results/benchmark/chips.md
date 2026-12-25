## Latency of one decision against prompt length

One request at a time, random token ids (never cached), p50 of 5.

| Chip | 128 | 256 | 512 | 1,024 | 2,048 | 4,000 |
|---|---:|---:|---:|---:|---:|---:|
| H100 | 35 ms | 37 ms | 57 ms | 111 ms | 210 ms | 407 ms |
| H200 | 26 ms | 35 ms | 56 ms | 111 ms | 212 ms | 410 ms |
| RTX Pro 6000 | 54 ms | 62 ms | 103 ms | 198 ms | 394 ms | 806 ms |
| Trainium2, 1 chip | 78 ms | 78 ms | 134 ms | 194 ms | 407 ms | 868 ms |
| Trainium2, 2 chips | 62 ms | 60 ms | 82 ms | 133 ms | 238 ms | 448 ms |

## Throughput on OpenDecisions prompts

Questions/s, then latency p50 / p99 in ms; 200 questions per level, prompts average about 425 tokens. The GPUs were run at 1–8; the H200's 16 and 32 are a second run with 400 questions per level (`h200/bench_c16_32.json`), and – is not measured.

| Concurrency | H100 | H200 | RTX Pro 6000 | Trainium2, 1 chip | Trainium2, 2 chips |
|---:|---:|---:|---:|---:|---:|
| 1 | 19.03 (43 / 117) | 20.20 (40 / 117) | 10.55 (80 / 228) | 7.79 (135 / 257) | 11.37 (83 / 169) |
| 2 | 20.95 (87 / 183) | 21.93 (83 / 194) | 11.05 (171 / 396) | 8.31 (222 / 436) | 12.37 (155 / 287) |
| 4 | 24.51 (166 / 248) | 24.70 (162 / 234) | 12.89 (308 / 448) | 9.33 (437 / 603) | 15.27 (269 / 350) |
| 8 | 25.26 (307 / 477) | 25.80 (307 / 482) | 13.76 (563 / 912) | 9.84 (739 / 1,292) | 17.49 (420 / 730) |
| 16 | – | 26.43 (617 / 793) | – | 9.74 (1,611 / 2,391) | 18.25 (880 / 1,149) |
| 32 | – | 24.72 (1,142 / 2,668) | – | 8.92 (3,402 / 4,350) | 17.49 (1,728 / 2,242) |

## Stress test: 512-token random prompts

Prompt tokens/s, questions/s, then latency p50 / p99 in ms; closed loop, max(200, 8 x concurrency) requests per level.

| Concurrency | H100 | H200 | RTX Pro 6000 | Trainium2, 1 chip | Trainium2, 2 chips |
|---:|---:|---:|---:|---:|---:|
| 1 | 8,708 tok/s, 17.0 q/s (59 / 61) | 8,791 tok/s, 17.2 q/s (58 / 63) | 5,085 tok/s, 9.9 q/s (101 / 101) | 3,314 tok/s, 6.5 q/s (154 / 159) | 6,227 tok/s, 12.2 q/s (82 / 82) |
| 2 | 9,259 tok/s, 18.1 q/s (110 / 113) | 9,199 tok/s, 18.0 q/s (111 / 115) | 5,202 tok/s, 10.2 q/s (197 / 198) | 3,568 tok/s, 7.0 q/s (287 / 292) | 6,649 tok/s, 13.0 q/s (154 / 155) |
| 4 | 9,939 tok/s, 19.4 q/s (206 / 211) | 9,864 tok/s, 19.3 q/s (207 / 213) | 5,467 tok/s, 10.7 q/s (374 / 376) | 4,286 tok/s, 8.4 q/s (477 / 485) | 7,509 tok/s, 14.7 q/s (272 / 281) |
| 8 | 10,145 tok/s, 19.8 q/s (403 / 410) | 10,103 tok/s, 19.7 q/s (405 / 414) | 5,665 tok/s, 11.1 q/s (723 / 728) | 4,462 tok/s, 8.7 q/s (914 / 1,044) | 8,349 tok/s, 16.3 q/s (489 / 578) |
| 16 | 10,406 tok/s, 20.3 q/s (785 / 806) | 10,229 tok/s, 20.0 q/s (800 / 814) | 5,751 tok/s, 11.2 q/s (1,422 / 1,443) | 4,061 tok/s, 7.9 q/s (2,003 / 2,108) | 8,352 tok/s, 16.3 q/s (977 / 1,068) |
| 32 | 10,578 tok/s, 20.7 q/s (1,540 / 1,870) | 10,283 tok/s, 20.1 q/s (1,587 / 1,664) | 5,768 tok/s, 11.3 q/s (2,835 / 2,956) | 3,674 tok/s, 7.2 q/s (4,441 / 4,573) | 8,353 tok/s, 16.3 q/s (1,954 / 2,002) |
| 64 | 10,348 tok/s, 20.2 q/s (3,380 / 3,562) | 10,220 tok/s, 20.0 q/s (3,196 / 3,789) | 5,788 tok/s, 11.3 q/s (5,649 / 6,067) | 3,557 tok/s, 6.9 q/s (9,208 / 9,272) | 8,371 tok/s, 16.3 q/s (3,903 / 3,915) |
| 128 | 10,350 tok/s, 20.2 q/s (6,445 / 7,271) | 10,172 tok/s, 19.9 q/s (6,411 / 7,077) | 5,789 tok/s, 11.3 q/s (11,305 / 11,756) | 3,653 tok/s, 7.1 q/s (17,909 / 17,983) | 8,004 tok/s, 15.6 q/s (8,064 / 8,639) |

## Cost per million decisions (OpenDecisions prompts, best measured throughput)

| Chip | Instance | USD per hour | Per chip | Questions/s per chip | Decisions per hour per chip | USD per 1M decisions |
|---|---|---:|---:|---:|---:|---:|
| H100 | p5.48xlarge (8 GPUs) | $55.04 | $6.88 | 25.26 | 90,951 | **$76** |
| H200 | p5en.48xlarge (8 GPUs) | $63.30 | $7.91 | 25.80 | 92,891 | **$85** |
| RTX Pro 6000 | g7e.4xlarge (1 GPU) | $4.00 | $4.00 | 13.76 | 49,530 | **$81** |
| Trainium2, 1 chip | trn2.3xlarge (Capacity Block, sa-east-1) | $2.24 | $2.24 | 9.84 | 35,440 | **$63** |
| Trainium2, 2 chips | 2 chips at the trn2.3xlarge rate | $4.48 | $2.24 | 9.12 | 32,842 | **$68** |

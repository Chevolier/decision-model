## Latency of one decision against prompt length

One request at a time, random token ids (never cached), p50 of 5.

| Chip | 128 | 256 | 512 | 1,024 | 2,048 | 4,000 |
|---|---:|---:|---:|---:|---:|---:|
| H100 | 35 ms | 37 ms | 57 ms | 111 ms | 210 ms | 407 ms |
| H200 | 26 ms | 35 ms | 56 ms | 111 ms | 212 ms | 410 ms |
| RTX Pro 6000 | 54 ms | 62 ms | 103 ms | 198 ms | 394 ms | 806 ms |
| Trainium2 | 118 ms | 117 ms | 156 ms | 228 ms | 407 ms | 868 ms |
| Trainium2, 2 chips | 62 ms | 61 ms | 80 ms | 133 ms | 240 ms | 451 ms |

## Throughput on OpenDecisions prompts

Questions/s, then latency p50 / p99 in ms; 200 questions per level, prompts average about 425 tokens.

| Concurrency | H100 | H200 | RTX Pro 6000 | Trainium2 | Trainium2, 2 chips |
|---:|---:|---:|---:|---:|---:|
| 1 | 19.03 (43 / 117) | 20.20 (40 / 117) | 10.55 (80 / 228) | 6.23 (156 / 282) | 11.46 (80 / 167) |
| 2 | 20.95 (87 / 183) | 21.93 (83 / 194) | 11.05 (171 / 396) | 6.57 (295 / 499) | 12.46 (151 / 289) |
| 4 | 24.51 (166 / 248) | 24.70 (162 / 234) | 12.89 (308 / 448) | 8.70 (470 / 619) | 15.30 (269 / 349) |
| 8 | 25.26 (307 / 477) | 25.80 (307 / 482) | 13.76 (563 / 912) | 9.66 (756 / 1,312) | 17.54 (419 / 705) |
| 16 |  |  |  | 9.79 (1,621 / 2,288) | 18.14 (896 / 1,186) |
| 32 |  |  |  | 8.99 (3,358 / 4,478) | 17.59 (1,717 / 2,238) |

## Stress test: 512-token random prompts

Prompt tokens/s, questions/s, then latency p50 / p99 in ms; closed loop, max(200, 8 x concurrency) requests per level.

| Concurrency | H100 | H200 | RTX Pro 6000 | Trainium2 | Trainium2, 2 chips |
|---:|---:|---:|---:|---:|---:|
| 1 | 8,708 tok/s, 17.0 q/s (59 / 61) | 8,791 tok/s, 17.2 q/s (58 / 63) | 5,085 tok/s, 9.9 q/s (101 / 101) | 3,068 tok/s, 6.0 q/s (167 / 170) | 6,445 tok/s, 12.6 q/s (79 / 80) |
| 2 | 9,259 tok/s, 18.1 q/s (110 / 113) | 9,199 tok/s, 18.0 q/s (111 / 115) | 5,202 tok/s, 10.2 q/s (197 / 198) | 3,260 tok/s, 6.4 q/s (314 / 318) | 6,826 tok/s, 13.3 q/s (150 / 152) |
| 4 | 9,939 tok/s, 19.4 q/s (206 / 211) | 9,864 tok/s, 19.3 q/s (207 / 213) | 5,467 tok/s, 10.7 q/s (374 / 376) | 4,089 tok/s, 8.0 q/s (500 / 507) | 7,555 tok/s, 14.8 q/s (271 / 281) |
| 8 | 10,145 tok/s, 19.8 q/s (403 / 410) | 10,103 tok/s, 19.7 q/s (405 / 414) | 5,665 tok/s, 11.1 q/s (723 / 728) | 4,442 tok/s, 8.7 q/s (918 / 1,067) | 8,299 tok/s, 16.2 q/s (490 / 584) |
| 16 | 10,406 tok/s, 20.3 q/s (785 / 806) | 10,229 tok/s, 20.0 q/s (800 / 814) | 5,751 tok/s, 11.2 q/s (1,422 / 1,443) | 4,146 tok/s, 8.1 q/s (1,964 / 2,082) | 8,331 tok/s, 16.3 q/s (980 / 1,067) |
| 32 | 10,578 tok/s, 20.7 q/s (1,540 / 1,870) | 10,283 tok/s, 20.1 q/s (1,587 / 1,664) | 5,768 tok/s, 11.3 q/s (2,835 / 2,956) | 3,772 tok/s, 7.4 q/s (4,322 / 4,483) | 8,327 tok/s, 16.3 q/s (1,960 / 2,007) |
| 64 | 10,348 tok/s, 20.2 q/s (3,380 / 3,562) | 10,220 tok/s, 20.0 q/s (3,196 / 3,789) | 5,788 tok/s, 11.3 q/s (5,649 / 6,067) | 3,521 tok/s, 6.9 q/s (9,295 / 9,354) | 8,299 tok/s, 16.2 q/s (3,924 / 3,983) |
| 128 | 10,350 tok/s, 20.2 q/s (6,445 / 7,271) | 10,172 tok/s, 19.9 q/s (6,411 / 7,077) | 5,789 tok/s, 11.3 q/s (11,305 / 11,756) | 3,639 tok/s, 7.1 q/s (17,936 / 18,180) | 7,746 tok/s, 15.1 q/s (8,393 / 8,793) |

## Cost per million decisions (OpenDecisions prompts, best measured throughput)

| Chip | Instance | USD per hour | Per chip | Questions/s per chip | Decisions per hour per chip | USD per 1M decisions |
|---|---|---:|---:|---:|---:|---:|
| H100 | p5.48xlarge (8 GPUs) | $55.04 | $6.88 | 25.26 | 90,951 | **$76** |
| H200 | p5en.48xlarge (8 GPUs) | $63.30 | $7.91 | 25.80 | 92,891 | **$85** |
| RTX Pro 6000 | g7e.4xlarge (1 GPU) | $4.00 | $4.00 | 13.76 | 49,530 | **$81** |
| Trainium2 | trn2.3xlarge (Capacity Block, sa-east-1) | $2.24 | $2.24 | 9.79 | 35,251 | **$64** |
| Trainium2, 2 chips | 2 chips at the trn2.3xlarge rate | $4.48 | $2.24 | 9.07 | 32,652 | **$69** |

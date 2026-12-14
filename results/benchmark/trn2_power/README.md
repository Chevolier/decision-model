# Trainium2 under sustained load: one chip, power management

One chip (TP=4, `PACK=8`), 512-token random prompts at concurrency 32 (`stress_decision.py`, 400 requests per run),
five runs back to back, then one more after 4 minutes idle on the same server:

| Run | Start | Questions/s | Prompt tokens/s |
|---|---|---:|---:|
| 1 | 03:01 | 9.1 | 4,639 |
| 2 | 03:02 | 8.9 | 4,552 |
| 3 | 03:03 | 8.8 | 4,483 |
| 4 | 03:04 | 8.6 | 4,380 |
| 5 | 03:05 | 8.4 | 4,306 |
| after 4 min idle | 03:10 | 9.3 | 4,757 |

`chip0_temperature_power.txt` samples `/sys/class/neuron_device/neuron0/stats/hardware` every 15 s during runs 1-5:
the temperature reaches about 78 °C in the first 30 s and stays there, the one-minute power utilization stays at
about 100% of the limit, and its maximum falls from 141% to 121%. The speed recovers after idle on the same server
process, so the drift comes from the chip's power management, not from the server. A step profile showed the same: the
tensor engine limited to about 71% utilization by power throttling for most of a 2,048-token step.

The sustained runs (`sustained.md` in `../trn2/` and `../trn2_2chip/`, 5 minutes per level) give the throughput after
this settles.

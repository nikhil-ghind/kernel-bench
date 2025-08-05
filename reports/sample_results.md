# kbench results (sample)

> Illustrative numbers from an A100-80GB + STM32F407 dev board run, kept as a
> reference for the report schema and the expected qualitative story. Your
> absolute numbers will differ with GPU, driver and board clock.

**Device:** NVIDIA A100-SXM4-80GB | sm_80 | 108 SMs | 79.2 GB VRAM | 2039 GB/s DRAM | ~19500 GFLOP/s fp32

## GPU kernels — latency & throughput (B1, H16, D64)

| target | shape | ms (mean) | p99 | GFLOP/s | GB/s | max\|err\| | relL2 |
|---|---|--:|--:|--:|--:|--:|--:|
| naive | B1_H16_S512_D512  | 0.612 | 0.658 | 1755  | 1371 | 3.1e-04 | 9.0e-06 |
| fused | B1_H16_S512_D512  | 0.244 | 0.271 | 4402  |  859 | 3.4e-04 | 9.5e-06 |
| flash | B1_H16_S512_D512  | 0.169 | 0.188 | 6357  |  620 | 4.0e-04 | 1.1e-05 |
| naive | B1_H16_S2048_D2048| 9.74  | 10.3  | 1763  | 1366 | 5.2e-04 | 1.0e-05 |
| fused | B1_H16_S2048_D2048| 4.51  | 4.79  | 3808  |  178 | 5.6e-04 | 1.1e-05 |
| flash | B1_H16_S2048_D2048| 2.05  | 2.21  | 8377  |   79 | 6.1e-04 | 1.3e-05 |

Naive holds ~1.4 TB/s DRAM throughput across all S — it is firmly memory-bound,
streaming the S² score matrix. Flash's effective GB/s *falls* as S grows because
it stops touching DRAM for scores; its GFLOP/s climbs toward the compute roof
instead. That crossover is the whole point.

## CPU reference — cache behavior (perf_event)

| shape | LLC loads | LLC misses | miss rate | IPC |
|---|--:|--:|--:|--:|
| B1_H16_S512_D512  |  41.2 M |  6.1 M | 14.8% | 1.93 |
| B1_H16_S2048_D2048| 712.9 M | 187.3 M | 26.3% | 1.41 |

Miss rate and IPC degrade together as S grows: the working set blows past LLC
and the scalar reference goes memory-latency-bound — the CPU-side mirror of why
the naive GPU kernel is DRAM-bound.

## ARM Cortex-M4 (over UART, single head)

| shape | cycles | ms | max\|err\| vs fp32 | die °C | VDDA |
|---|--:|--:|--:|--:|--:|
| B1_H1_S128_D64 | 11_847_220 | 70.5 | 8.7e-03 | 41.2 | 3.29 |
| B1_H1_S256_D64 | 47_106_980 | 280.4 | 9.1e-03 | 43.8 | 3.29 |

~70 ms for one S=128 head at 168 MHz versus 0.17 ms for 16 heads on the GPU:
roughly **4 orders of magnitude** per-head latency gap — but at ~0.1 W versus
~400 W. The Q15 error (~1e-2) is dominated by the 64-entry exp LUT, matching the
host's `reference_q15` model. Die temp creeping up across the sweep is exactly
the kind of drift the diagnostic fields exist to surface.

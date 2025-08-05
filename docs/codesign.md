# Attention HW/SW co-design notes

This harness exists to answer one question with measurements rather than
intuition: **for transformer attention, where should the work run, and what
would a dedicated datapath buy us?** It does that by putting three very
different execution targets behind one identical problem definition and one
report schema.

## The three targets

| Target | What it is | Strength | Weakness |
|---|---|---|---|
| GPU `naive` | 3-pass kernel, S×S scores in DRAM | trivial, high occupancy | DRAM-bound; O(S²) traffic |
| GPU `fused` | 1 block/row, scores in shared mem | no score round-trip | shared-mem capped at moderate S |
| GPU `flash` | tiled, online softmax, O(Bc·d) smem | scales to long S | more arithmetic per byte |
| ARM Cortex-M4 | Q15 fixed-point, scalar | ~0.1 W, deterministic | tiny SRAM, single head, slow |

The GPU kernels share `gpu/include/kbench/device_softmax.cuh` for their
reductions; the MCU path (`arm/src/attention_q15.c`) mirrors the flash kernel's
*streaming* structure — one query row at a time, online-rescaled softmax — but
scalar and fixed-point because the M4 has an FPU but no `exp()` and prefers
16-bit data through its cache.

## Why fixed point on the MCU

The M4 has a single-precision FPU, so fp32 multiply-add is cheap, but:

1. **Memory, not flops, is the constraint.** 192 KB SRAM can't hold an S×S
   score matrix; Q15 halves the footprint of Q/K/V versus fp32, which is what
   lets `seq=256, dim=64` fit at all.
2. **No hardware transcendentals.** `exp()` is a 64-entry LUT
   (`s_exp_lut`), the same table the host's `reference_q15()` models, so the
   quantization error is *predictable* — `tests/test_reference.cpp` pins it
   under 5% relative L2 before any hardware is attached.
3. **Determinism.** Fixed-point + LUT means the DWT cycle count is stable
   run-to-run, which is what makes the reported `cycles` a usable datapoint.

## What the numbers feed

`scripts/roofline.py` places each GPU kernel on the device roofline. The
expected story: `naive` sits in the memory-bound region at every S; `flash`
walks toward the compute roof as S grows and its O(S²) score traffic stops
dominating.

`scripts/codesign.py` turns latency into energy-per-inference and adds a
first-order ASIC operating point (a systolic MAC array — lanes × clock ×
pJ/MAC). The point isn't precision; it's making the knobs explicit:

- **GPU**: lowest latency, highest power (~400 W board).
- **Cortex-M**: lowest power (~0.1 W), unusable latency at scale.
- **ASIC**: the energy floor a fixed-function datapath would hit — the gap
  between it and the best GPU kernel is the budget a co-design effort has to
  justify NRE against.

## Diagnostics correlation

Each MCU response carries die temperature and VDDA from ADC1
(`arm/src/diag.c`). Logging these alongside latency across a sweep is how you
catch thermal drift inflating cycle counts — the "hardware diagnostic logs" the
host stores in the report. On the GPU side the equivalent signals come from
Nsight (`scripts/run_nsight.sh`): L2/DRAM sector hit rates and DRAM throughput
% of peak, which is what confirms whether a kernel is actually memory-bound or
just under-occupied.

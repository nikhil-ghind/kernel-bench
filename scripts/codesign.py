#!/usr/bin/env python3
"""First-order HW/SW co-design model.

Takes the measured GPU and Cortex-M latencies (reports/results.csv) and projects
energy-per-inference and a notional fixed-function ASIC operating point, to
frame the trade-off the harness exists to inform: when is a dedicated attention
datapath worth it versus a GPU kernel or an MCU?

The ASIC estimate is deliberately simple — a systolic MAC array clocked at
`--asic-mhz` with `--asic-macs` lanes at `--asic-pj-per-mac` picojoules — but it
makes the area/energy/latency knobs explicit so they can be argued about.
"""
import argparse
import csv
import sys

# Rough device power envelopes (W) for energy = power * latency.
GPU_TDP_W = 400.0      # A100-class board, whole-card
MCU_ACTIVE_W = 0.12    # Cortex-M4 @168MHz, FPU active


def attn_macs(seq, dim, heads):
    # QK^T and P·V are each seq*seq*dim MACs per head.
    return 2 * seq * seq * dim * heads


def asic_model(macs, mhz, lanes, pj_per_mac):
    cycles = macs / lanes
    latency_s = cycles / (mhz * 1e6)
    energy_j = macs * pj_per_mac * 1e-12
    return latency_s, energy_j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="reports/results.csv")
    ap.add_argument("--asic-mhz", type=float, default=1000.0)
    ap.add_argument("--asic-macs", type=int, default=4096,
                    help="parallel MAC lanes (e.g. 64x64 systolic array)")
    ap.add_argument("--asic-pj-per-mac", type=float, default=0.30,
                    help="energy per MAC at the target node (pJ)")
    args = ap.parse_args()

    rows = []
    try:
        with open(args.csv) as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        print(f"no results at {args.csv} — run kbench first", file=sys.stderr)
        return 1

    print(f"{'target':<10}{'shape':<18}{'lat(ms)':>10}{'energy(mJ)':>12}{'rel-energy':>12}")
    print("-" * 62)

    # Use the best GPU kernel per shape as the GPU baseline.
    best_gpu = {}
    for r in rows:
        if r["target"] in ("naive", "fused", "flash"):
            key = (r["seq"], r["dim"], r["heads"])
            ms = float(r["ms_mean"])
            if key not in best_gpu or ms < best_gpu[key][1]:
                best_gpu[key] = (r["target"], ms)

    asic_ref = None
    for (seq, dim, heads), (kern, ms) in sorted(best_gpu.items(),
                                                key=lambda x: int(x[0][0])):
        S, D, H = int(seq), int(dim), int(heads)
        macs = attn_macs(S, D, H)
        gpu_j = GPU_TDP_W * (ms / 1e3)
        a_lat, a_j = asic_model(macs, args.asic_mhz, args.asic_macs, args.asic_pj_per_mac)
        if asic_ref is None:
            asic_ref = gpu_j
        shape = f"S{S}_D{D}_H{H}"
        print(f"{'gpu:'+kern:<10}{shape:<18}{ms:>10.3f}{gpu_j*1e3:>12.2f}{1.0:>12.2f}")
        print(f"{'asic':<10}{shape:<18}{a_lat*1e3:>10.3f}{a_j*1e3:>12.2f}"
              f"{a_j/gpu_j:>12.3f}")

    # MCU rows (single head) — the energy-efficient but latency-poor extreme.
    print()
    for r in rows:
        if r["target"] != "cortex-m":
            continue
        ms = float(r["ms_mean"])
        mcu_j = MCU_ACTIVE_W * (ms / 1e3)
        shape = f"S{r['seq']}_D{r['dim']}_H{r['heads']}"
        print(f"{'cortex-m':<10}{shape:<18}{ms:>10.3f}{mcu_j*1e3:>12.4f}{'—':>12}")

    print("\nTakeaway: the ASIC column shows the energy floor a fixed-function "
          "datapath would hit;\nthe gap to the best GPU kernel is the budget a "
          "co-design effort has to play with.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Roofline placement for the measured kernels.

Reads reports/results.csv, computes each kernel's achieved GFLOP/s vs its
arithmetic intensity (FLOPs / byte), and prints where it sits relative to the
device's compute and memory ceilings. The naive kernel should land deep in the
memory-bound region (it streams the S^2 score matrix through DRAM); flash should
climb toward the compute roof as S grows.

Usage:
    scripts/roofline.py [reports/results.csv] [--peak-gflops N --peak-gbs N]
    scripts/roofline.py results.csv --plot reports/roofline.png   # needs matplotlib
"""
import argparse
import csv
import sys


def arithmetic_intensity(seq, dim, heads):
    flops = 4.0 * seq * seq * dim * heads
    io_bytes = 4.0 * 4.0 * heads * seq * dim  # Q,K,V,O fp32
    return flops / io_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="reports/results.csv")
    ap.add_argument("--peak-gflops", type=float, default=19500.0,  # A100 fp32
                    help="device fp32 compute ceiling")
    ap.add_argument("--peak-gbs", type=float, default=1555.0,      # A100 HBM2e
                    help="device DRAM bandwidth ceiling")
    ap.add_argument("--plot", help="write a roofline PNG (requires matplotlib)")
    args = ap.parse_args()

    ridge = args.peak_gflops / args.peak_gbs  # AI where compute meets memory
    print(f"# peak {args.peak_gflops:.0f} GFLOP/s, {args.peak_gbs:.0f} GB/s, "
          f"ridge point AI={ridge:.1f} FLOP/byte\n")

    pts = []
    try:
        with open(args.csv) as f:
            for row in csv.DictReader(f):
                if row["target"] not in ("naive", "fused", "flash"):
                    continue
                seq, dim, heads = int(row["seq"]), int(row["dim"]), int(row["heads"])
                ai = arithmetic_intensity(seq, dim, heads)
                achieved = float(row["gflops"])
                roof = min(args.peak_gflops, args.peak_gbs * ai)
                eff = 100.0 * achieved / roof if roof else 0.0
                bound = "compute" if ai >= ridge else "memory"
                pts.append((row["target"], seq, ai, achieved, roof, eff, bound))
                print(f"{row['target']:<6} S={seq:<5} AI={ai:6.1f}  "
                      f"achieved={achieved:8.0f}  roof={roof:8.0f}  "
                      f"eff={eff:5.1f}%  [{bound}-bound]")
    except FileNotFoundError:
        print(f"no results at {args.csv} — run kbench first", file=sys.stderr)
        return 1

    if args.plot and pts:
        _plot(args, ridge, pts)
    return 0


def _plot(args, ridge, pts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ai = np.logspace(-1, 3, 200)
    roof = np.minimum(args.peak_gflops, args.peak_gbs * ai)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(ai, roof, "k-", lw=2, label="roofline")
    ax.axvline(ridge, ls="--", c="gray", label=f"ridge AI={ridge:.0f}")
    colors = {"naive": "tab:red", "fused": "tab:orange", "flash": "tab:green"}
    for name, seq, x, y, *_ in pts:
        ax.scatter(x, y, c=colors.get(name, "k"), s=40)
        ax.annotate(f"{name}/{seq}", (x, y), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("Attention kernels vs roofline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.plot, dpi=140)
    print(f"\nwrote {args.plot}")


if __name__ == "__main__":
    sys.exit(main())

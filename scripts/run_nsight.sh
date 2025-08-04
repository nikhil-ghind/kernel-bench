#!/usr/bin/env bash
# Capture GPU kernel profiles with Nsight Compute (ncu) and Nsight Systems
# (nsys). Runs the standalone gpu_microbench so the timeline/counters cover only
# the kernels, not the host harness. Outputs land in reports/.
#
#   scripts/run_nsight.sh [seq_csv]      e.g. scripts/run_nsight.sh 512,1024,2048
set -euo pipefail

BIN="${KBENCH_GPU_BIN:-build/gpu_microbench}"
SEQS="${1:-512,1024,2048}"
OUT=reports
mkdir -p "$OUT"
[ -x "$BIN" ] || { echo "build gpu_microbench first (needs CUDA)"; exit 1; }

# Per-kernel L2/DRAM throughput + occupancy. The section set is the standard
# memory-workload + occupancy bundle; --target-processes all so children count.
if command -v ncu >/dev/null; then
  echo ">> ncu (memory + occupancy sections)"
  ncu --set full \
      --section MemoryWorkloadAnalysis \
      --section Occupancy \
      --section SpeedOfLight \
      --metrics l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed \
      --target-processes all \
      -o "$OUT/ncu_attention" -f \
      "$BIN" "$SEQS" || echo "ncu failed (need perms / GPU)"
else
  echo "ncu not found — skipping kernel-level profile"
fi

# Whole-run timeline (launch gaps, H2D/D2H overlap).
if command -v nsys >/dev/null; then
  echo ">> nsys timeline"
  nsys profile --stats=true --force-overwrite true \
       -o "$OUT/nsys_attention" \
       "$BIN" "$SEQS" || echo "nsys failed"
else
  echo "nsys not found — skipping timeline"
fi

echo "profiles written under $OUT/"

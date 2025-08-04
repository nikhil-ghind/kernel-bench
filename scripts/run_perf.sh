#!/usr/bin/env bash
# Profile the CPU reference attention path's cache behavior with `perf stat`.
# The kbench binary also reads these counters internally via perf_event_open;
# this wrapper gives the same numbers from the outside (and works without
# CAP_PERFMON if perf is setuid/allowed), plus per-event breakdowns the
# in-process group can't gather.
#
#   scripts/run_perf.sh [build/kbench args...]
set -euo pipefail

BIN="${KBENCH_BIN:-build/kbench}"
[ -x "$BIN" ] || { echo "build kbench first (cmake --build build)"; exit 1; }

EVENTS=(
  task-clock instructions cycles
  L1-dcache-loads L1-dcache-load-misses
  LLC-loads LLC-load-misses
  cache-misses cache-references
  dTLB-load-misses
)
IFS=,; EV="${EVENTS[*]}"; unset IFS

# Force the CPU path only (skip GPU) so perf measures the reference kernel.
exec perf stat -e "$EV" --                                  \
  "$BIN" --kernels naive --iters 1 --warmup 0 "$@"

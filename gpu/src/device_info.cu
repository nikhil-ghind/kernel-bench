// Device capability query for the report header: name, SM count, peak fp32
// throughput and theoretical DRAM bandwidth (used to anchor the roofline).
#include "kbench/attention.hpp"

#include <cuda_runtime.h>
#include <cstdio>

namespace kbench {

std::string cuda_device_summary() {
    int dev = 0, ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return {};
    cudaGetDevice(&dev);
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return {};

    // Theoretical DRAM BW = 2 (DDR) * memBusWidth/8 * memClock.
    const double bw_gbs =
        2.0 * (p.memoryBusWidth / 8.0) * (p.memoryClockRate * 1e3) / 1e9;
    // Peak fp32 ≈ 2 (FMA) * cores/SM * SMs * clock. cores/SM varies by arch;
    // 128 covers Ampere/Ada SM_80+; good enough for a roofline anchor.
    const double peak_gflops =
        2.0 * 128.0 * p.multiProcessorCount * (p.clockRate * 1e3) / 1e9;

    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "%s | sm_%d%d | %d SMs | %.1f GB VRAM | %.0f GB/s DRAM | "
                  "~%.0f GFLOP/s fp32",
                  p.name, p.major, p.minor, p.multiProcessorCount,
                  p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), bw_gbs,
                  peak_gflops);
    return std::string(buf);
}

}  // namespace kbench

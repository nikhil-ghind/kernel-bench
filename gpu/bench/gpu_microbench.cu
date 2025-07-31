// Standalone GPU-only micro-benchmark. Sweeps a sequence-length range across
// all three kernels and prints a CSV to stdout. This is the entry point you run
// under Nsight Compute (`scripts/run_nsight.sh`) to capture per-kernel L2/DRAM
// counters; the full host harness (`kbench`) adds the ARM-over-UART comparison
// and CPU cache-miss profiling on top.
#include "kbench/attention.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace kbench;

int main(int argc, char** argv) {
    AttnConfig base;
    base.batch = 1;
    base.heads = 16;
    base.dim   = 64;

    std::vector<int> seqs = {128, 256, 512, 1024, 2048};
    if (argc > 1) {  // allow `gpu_microbench 512,1024,4096`
        seqs.clear();
        for (char* tok = std::strtok(argv[1], ","); tok; tok = std::strtok(nullptr, ","))
            seqs.push_back(std::atoi(tok));
    }

    const std::string dev = cuda_device_summary();
    if (dev.empty()) {
        std::fprintf(stderr, "no CUDA device available\n");
        return 1;
    }
    std::fprintf(stderr, "# device: %s\n", dev.c_str());
    std::printf("kernel,seq,heads,dim,ms_mean,ms_p50,ms_p99,gflops,gbytes_s\n");

    const Kernel kernels[] = {Kernel::Naive, Kernel::Fused, Kernel::Flash};
    for (int s : seqs) {
        AttnConfig cfg = base;
        cfg.seq = s;
        for (Kernel k : kernels) {
            LaunchResult r;
            if (!run_attention(k, cfg, /*warmup=*/10, /*iters=*/50, /*seed=*/1234, &r, nullptr)) {
                std::fprintf(stderr, "launch failed: %s seq=%d\n", kernel_name(k), s);
                continue;
            }
            std::printf("%s,%d,%d,%d,%.4f,%.4f,%.4f,%.1f,%.1f\n", kernel_name(k), s,
                        cfg.heads, cfg.dim, r.ms_mean, r.ms_p50, r.ms_p99, r.gflops,
                        r.gbytes_s);
        }
    }
    return 0;
}

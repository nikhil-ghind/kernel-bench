// CUDA-side implementation of the run_attention() entry point declared in
// attention.hpp. Owns device buffer lifetime, the timed-launch loop (CUDA
// events around the kernel only), and copy-out of the final result for the
// host correctness check.
#include "kbench/attention.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace kbench {

// Per-kernel launchers (defined in the kernels/*.cu translation units).
void launch_naive(const float*, const float*, const float*, float*, float*,
                  const AttnConfig&, cudaStream_t);
void launch_fused(const float*, const float*, const float*, float*,
                  const AttnConfig&, cudaStream_t);
void launch_flash(const float*, const float*, const float*, float*,
                  const AttnConfig&, cudaStream_t);

namespace {

#define CUDA_OK(expr)                                                        \
    do {                                                                     \
        cudaError_t _e = (expr);                                             \
        if (_e != cudaSuccess) {                                             \
            std::fprintf(stderr, "[cuda] %s -> %s\n", #expr,                 \
                         cudaGetErrorString(_e));                            \
            return false;                                                    \
        }                                                                    \
    } while (0)

void dispatch(Kernel k, const float* Q, const float* K, const float* V,
              float* O, float* scratch, const AttnConfig& cfg, cudaStream_t s) {
    switch (k) {
        case Kernel::Naive: launch_naive(Q, K, V, O, scratch, cfg, s); break;
        case Kernel::Fused: launch_fused(Q, K, V, O, cfg, s); break;
        case Kernel::Flash: launch_flash(Q, K, V, O, cfg, s); break;
    }
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * (v.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (idx - lo) * (v[hi] - v[lo]);
}

}  // namespace

bool run_attention(Kernel k, const AttnConfig& cfg, int warmup, int iters,
                   uint64_t seed, LaunchResult* out, float* host_out) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return false;

    const size_t n = cfg.elems();
    std::vector<float> hQ(n), hK(n), hV(n);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) { hQ[i] = nd(rng); hK[i] = nd(rng); hV[i] = nd(rng); }

    float *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dO = nullptr, *dScratch = nullptr;
    const size_t bytes = n * sizeof(float);
    CUDA_OK(cudaMalloc(&dQ, bytes));
    CUDA_OK(cudaMalloc(&dK, bytes));
    CUDA_OK(cudaMalloc(&dV, bytes));
    CUDA_OK(cudaMalloc(&dO, bytes));
    if (k == Kernel::Naive) {  // needs S²·H score scratch
        const size_t sb = static_cast<size_t>(cfg.flat_heads()) * cfg.seq * cfg.seq * sizeof(float);
        CUDA_OK(cudaMalloc(&dScratch, sb));
    }
    CUDA_OK(cudaMemcpy(dQ, hQ.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dK, hK.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dV, hV.data(), bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));
    cudaEvent_t beg, end;
    cudaEventCreate(&beg);
    cudaEventCreate(&end);

    for (int i = 0; i < warmup; ++i)
        dispatch(k, dQ, dK, dV, dO, dScratch, cfg, stream);
    CUDA_OK(cudaStreamSynchronize(stream));

    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(beg, stream);
        dispatch(k, dQ, dK, dV, dO, dScratch, cfg, stream);
        cudaEventRecord(end, stream);
        CUDA_OK(cudaEventSynchronize(end));
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, beg, end);
        samples.push_back(ms);
    }
    CUDA_OK(cudaGetLastError());

    if (host_out) CUDA_OK(cudaMemcpy(host_out, dO, bytes, cudaMemcpyDeviceToHost));

    double sum = 0.0, mn = 1e30;
    for (double s : samples) { sum += s; mn = std::min(mn, s); }
    const double mean = samples.empty() ? 0.0 : sum / samples.size();

    out->kernel   = k;
    out->cfg      = cfg;
    out->iters    = iters;
    out->ms_mean  = mean;
    out->ms_min   = mn;
    out->ms_p50   = percentile(samples, 0.50);
    out->ms_p99   = percentile(samples, 0.99);
    out->gflops   = (mean > 0) ? cfg.flops() / (mean * 1e6) : 0.0;
    out->gbytes_s = (mean > 0) ? cfg.io_bytes() / (mean * 1e6) : 0.0;

    cudaEventDestroy(beg);
    cudaEventDestroy(end);
    cudaStreamDestroy(stream);
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    if (dScratch) cudaFree(dScratch);
    return true;
}

}  // namespace kbench

// kbench attention problem definition + kernel dispatch surface.
//
// This header is shared by the CUDA translation units (gpu/) and the host
// harness (host/). It deliberately avoids any CUDA types in its public API so
// the orchestrator can link against it with a plain C++17 compiler while the
// kernels themselves are built by nvcc.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kbench {

// Scaled dot-product attention shape:  O = softmax(Q Kᵀ / √d) V
//
// Tensors are laid out [batch, heads, seq, dim] row-major. We benchmark a
// single (batch*heads) "flattened head" axis because the kernels treat each
// head independently; `flat_heads()` collapses the two.
struct AttnConfig {
    int batch    = 1;     // B
    int heads    = 16;    // H
    int seq      = 512;   // S  (query == key length; causal optional)
    int dim      = 64;    // d  (head dimension, == √-scaled)
    bool causal  = false; // apply lower-triangular mask

    int flat_heads() const { return batch * heads; }
    float scale()    const { return 1.0f / std::sqrt(static_cast<float>(dim)); }

    // Element counts for one tensor (Q, K, V or O are all the same size).
    std::size_t elems()  const {
        return static_cast<std::size_t>(flat_heads()) * seq * dim;
    }
    // 2*S*S*d (QKᵀ) + 2*S*S*d (PV) FLOPs per head, ignoring softmax exp cost.
    double flops() const {
        const double s = seq, d = dim, h = flat_heads();
        return 4.0 * s * s * d * h;
    }
    // Bytes moved assuming Q/K/V read once and O written once (fp32).
    double io_bytes() const {
        return 4.0 * static_cast<double>(elems()) * sizeof(float);
    }
    double arithmetic_intensity() const { return flops() / io_bytes(); }

    std::string label() const;
};

// Kernel variants under comparison.
enum class Kernel : int {
    Naive = 0,  // textbook: materialize S×S scores in global memory
    Fused = 1,  // tiled QKᵀ→softmax→PV, scores kept in shared memory
    Flash = 2,  // FlashAttention-style online softmax, never materializes S×S
};

const char* kernel_name(Kernel k);
bool        parse_kernel(const std::string& s, Kernel* out);

// Result of a single timed launch (all times in milliseconds, host-measured
// via CUDA events around the kernel only — no H2D/D2H in the window).
struct LaunchResult {
    Kernel  kernel;
    AttnConfig cfg;
    double  ms_mean   = 0;
    double  ms_p50    = 0;
    double  ms_p99    = 0;
    double  ms_min    = 0;
    double  gflops    = 0;   // achieved
    double  gbytes_s  = 0;   // achieved DRAM throughput (approx)
    double  max_abs_err = 0; // vs CPU reference, populated by host
    int     iters     = 0;
    bool    correct   = false;
};

// ---- CUDA-side entry points (defined in gpu/, callable from host) ----------
//
// Allocates device buffers, fills Q/K/V from `seed`, runs `warmup`+`iters`
// timed launches and returns timing. `host_out` (optional, size cfg.elems())
// receives the output of the last launch so the host can diff against its
// reference. Returns false if no CUDA device is usable.
bool run_attention(Kernel k, const AttnConfig& cfg, int warmup, int iters,
                   uint64_t seed, LaunchResult* out, float* host_out);

// Human-readable device summary (name, SM count, mem BW, peak fp32) for the
// report header. Empty string if no device.
std::string cuda_device_summary();

}  // namespace kbench

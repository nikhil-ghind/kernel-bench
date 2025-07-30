// Shared device-side primitives used by every attention kernel:
//   * warp/block reductions for the online-softmax running max & sum
//   * a numerically-stable scalar softmax accumulator
#pragma once

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

namespace kbench {
namespace dev {

// Full-warp max/sum reductions via shuffle. Caller must have all 32 lanes
// active (we pad partial tiles with -inf / 0 before calling).
__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Block-wide reduction through shared memory (one float per warp).
template <bool IsMax>
__device__ __forceinline__ float block_reduce(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = IsMax ? warp_reduce_max(v) : warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? smem[lane] : (IsMax ? -FLT_MAX : 0.0f);
    if (wid == 0) v = IsMax ? warp_reduce_max(v) : warp_reduce_sum(v);
    return v;
}

// Online-softmax running state à la FlashAttention. `rescale` returns the
// correction factor to apply to the previously-accumulated output when the
// running max grows.
struct OnlineSoftmax {
    float m = -FLT_MAX;  // running row max
    float l = 0.0f;      // running denominator (sum of exp)

    __device__ __forceinline__ float update(float block_max, float block_sum_unscaled,
                                             float block_max_local) {
        const float m_new   = fmaxf(m, block_max);
        const float rescale = (m == -FLT_MAX) ? 1.0f : __expf(m - m_new);
        // block_sum_unscaled is Σ exp(s - block_max_local); rebase to m_new.
        l = l * rescale + block_sum_unscaled * __expf(block_max_local - m_new);
        m = m_new;
        return rescale;
    }
};

}  // namespace dev
}  // namespace kbench

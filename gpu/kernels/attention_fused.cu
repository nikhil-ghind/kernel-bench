// Fused attention: one block computes one query row's output end-to-end,
// keeping the S-length score vector in shared memory so it never round-trips to
// DRAM. Reduces the naive kernel's three global passes to one, trading DRAM
// traffic for shared-memory pressure. Still O(S) shared mem per row, so it caps
// out at moderate sequence lengths — that ceiling is the point of comparison
// against the Flash kernel.
#include "kbench/device_softmax.cuh"

namespace kbench {

// Grid: (S rows, H heads). Block: blockDim.x threads cooperate on one row.
// Dynamic shared memory layout: [ scores: S floats | reduce: nwarps floats ].
__global__ void fused_attention(const float* __restrict__ Q, const float* __restrict__ K,
                                const float* __restrict__ V, float* __restrict__ O,
                                int seq, int dim, float scale, bool causal) {
    extern __shared__ float smem[];
    float* scores = smem;            // S floats
    float* reduce = smem + seq;      // nwarps floats

    const int h = blockIdx.y;
    const int i = blockIdx.x;
    const int t = threadIdx.x;
    const long head_off = static_cast<long>(h) * seq;
    const float* q = Q + (head_off + i) * dim;

    // 1) scores[j] = scale * <q, k_j>  (+ causal mask), strided over threads.
    float local_max = -FLT_MAX;
    for (int j = t; j < seq; j += blockDim.x) {
        const float* k = K + (head_off + j) * dim;
        float acc = 0.0f;
        for (int d = 0; d < dim; ++d) acc += q[d] * k[d];
        float s = acc * scale;
        if (causal && j > i) s = -FLT_MAX;
        scores[j] = s;
        local_max = fmaxf(local_max, s);
    }
    __syncthreads();

    // 2) row max + denominator via block reductions.
    float m = dev::block_reduce<true>(local_max, reduce);
    __shared__ float row_max;
    if (t == 0) row_max = m;
    __syncthreads();

    float local_sum = 0.0f;
    for (int j = t; j < seq; j += blockDim.x) {
        const float e = __expf(scores[j] - row_max);
        scores[j] = e;
        local_sum += e;
    }
    float l = dev::block_reduce<false>(local_sum, reduce);
    __shared__ float inv_sum;
    if (t == 0) inv_sum = 1.0f / (l > 0.0f ? l : 1.0f);
    __syncthreads();

    // 3) O[i, d] = Σ_j P[j] * V[j, d]. Each thread owns a slice of `dim`.
    for (int d = t; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < seq; ++j)
            acc += scores[j] * V[(head_off + j) * dim + d];
        O[(head_off + i) * dim + d] = acc * inv_sum;
    }
}

void launch_fused(const float* Q, const float* K, const float* V, float* O,
                  const AttnConfig& cfg, cudaStream_t stream) {
    const int H = cfg.flat_heads(), S = cfg.seq, D = cfg.dim;
    const int threads = 256;
    const int nwarps  = (threads + 31) / 32;
    const size_t smem = (static_cast<size_t>(S) + nwarps) * sizeof(float);
    dim3 grid(S, H);
    fused_attention<<<grid, threads, smem, stream>>>(Q, K, V, O, S, D, cfg.scale(), cfg.causal);
}

}  // namespace kbench

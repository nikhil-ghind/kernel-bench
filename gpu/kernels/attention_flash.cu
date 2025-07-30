// FlashAttention-style kernel: one block owns one query row of one head and
// streams over the keys/values in tiles of kBc, maintaining an online softmax
// (running max m, running denominator l) so the S×S score matrix is never
// materialized. Shared memory stays O(kBc·d + d) regardless of sequence length,
// which is why this kernel should win at long S where naive is DRAM-bound and
// fused is shared-memory-capped.
//
// Threads index the head dimension `d` (strided if d > blockDim.x). Each thread
// keeps its slice of the output accumulator in registers; the per-key dot
// product is a block-wide reduction across the dim threads, so it is correct
// for any block size (unlike a single-warp shuffle reduction).
#include "kbench/device_softmax.cuh"

namespace kbench {

constexpr int kBc = 32;  // key/value tile width (columns staged per step)

__global__ void flash_attention(const float* __restrict__ Q, const float* __restrict__ K,
                                const float* __restrict__ V, float* __restrict__ O,
                                int seq, int dim, float scale, bool causal) {
    extern __shared__ float smem[];
    float* Kt     = smem;                 // kBc * dim
    float* Vt     = Kt + kBc * dim;       // kBc * dim
    float* reduce = Vt + kBc * dim;       // nwarps scratch for block_reduce
    __shared__ float s_dot;               // broadcast slot for the current dot
    __shared__ float s_m, s_l, s_rescale; // online-softmax state (scalars)

    const int h = blockIdx.y;
    const int i = blockIdx.x;             // query row
    const int t = threadIdx.x;
    const long head = static_cast<long>(h) * seq;

    if (t == 0) { s_m = -FLT_MAX; s_l = 0.0f; }

    // This thread's output accumulator over its dim slice (strided).
    float acc[8];  // supports dim up to 8*blockDim.x
    const int slots = (dim + blockDim.x - 1) / blockDim.x;
#pragma unroll
    for (int s = 0; s < 8; ++s) acc[s] = 0.0f;

    // Cache this row's query slice in registers.
    float qreg[8];
    for (int s = 0; s < slots; ++s) {
        const int d = t + s * blockDim.x;
        qreg[s] = (d < dim) ? Q[(head + i) * dim + d] : 0.0f;
    }
    __syncthreads();

    const int kv_limit = causal ? (i + 1) : seq;
    for (int kv0 = 0; kv0 < kv_limit; kv0 += kBc) {
        // Stage the K/V tile into shared memory.
        for (int idx = t; idx < kBc * dim; idx += blockDim.x) {
            const int kj = kv0 + idx / dim;
            const int kd = idx % dim;
            const bool ok = kj < seq;
            Kt[idx] = ok ? K[(head + kj) * dim + kd] : 0.0f;
            Vt[idx] = ok ? V[(head + kj) * dim + kd] : 0.0f;
        }
        __syncthreads();

        const int cols = min(kBc, kv_limit - kv0);
        for (int c = 0; c < cols; ++c) {
            const int kj = kv0 + c;
            // dot(q_row, k_c) via block reduction over dim threads.
            float partial = 0.0f;
            for (int s = 0; s < slots; ++s) {
                const int d = t + s * blockDim.x;
                if (d < dim) partial += qreg[s] * Kt[c * dim + d];
            }
            float dot = dev::block_reduce<false>(partial, reduce);
            if (t == 0) {
                float s = dot * scale;
                if (causal && kj > i) s = -FLT_MAX;
                const float m_new = fmaxf(s_m, s);
                s_rescale = (s_m == -FLT_MAX) ? 1.0f : __expf(s_m - m_new);
                s_dot = __expf(s - m_new);          // p_c
                s_l   = s_l * s_rescale + s_dot;
                s_m   = m_new;
            }
            __syncthreads();
            // acc = acc * rescale + p_c * V[c]
            const float rescale = s_rescale, p = s_dot;
            for (int s = 0; s < slots; ++s) {
                const int d = t + s * blockDim.x;
                if (d < dim) acc[s] = acc[s] * rescale + p * Vt[c * dim + d];
            }
            __syncthreads();
        }
        __syncthreads();
    }

    // Normalize by the final denominator and write back.
    const float inv = (s_l > 0.0f) ? 1.0f / s_l : 0.0f;
    for (int s = 0; s < slots; ++s) {
        const int d = t + s * blockDim.x;
        if (d < dim) O[(head + i) * dim + d] = acc[s] * inv;
    }
}

void launch_flash(const float* Q, const float* K, const float* V, float* O,
                  const AttnConfig& cfg, cudaStream_t stream) {
    const int H = cfg.flat_heads(), S = cfg.seq, D = cfg.dim;
    const int threads = (D >= 256) ? 256 : ((D + 31) / 32) * 32;  // cover dim, warp-multiple
    const int nwarps  = (threads + 31) / 32;
    const size_t smem = (static_cast<size_t>(2) * kBc * D + nwarps) * sizeof(float);
    dim3 grid(S, H);
    flash_attention<<<grid, threads, smem, stream>>>(Q, K, V, O, S, D, cfg.scale(), cfg.causal);
}

}  // namespace kbench

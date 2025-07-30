// Naive attention: the textbook three-pass formulation. We materialize the
// full S×S score matrix in global memory, run a row-wise softmax over it, then
// a second GEMM for P·V. This is the memory-bound baseline every other kernel
// is measured against — it reads/writes O(S²) scores to DRAM.
#include "kbench/device_softmax.cuh"

namespace kbench {

// scores[h, i, j] = scale * Σ_d Q[h,i,d] * K[h,j,d]   (+ causal mask)
__global__ void naive_qk(const float* __restrict__ Q, const float* __restrict__ K,
                         float* __restrict__ scores, int seq, int dim, float scale,
                         bool causal) {
    const int h = blockIdx.z;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;  // query row
    const int j = blockIdx.x * blockDim.x + threadIdx.x;  // key column
    if (i >= seq || j >= seq) return;

    const float* q = Q + (static_cast<long>(h) * seq + i) * dim;
    const float* k = K + (static_cast<long>(h) * seq + j) * dim;
    float acc = 0.0f;
    for (int d = 0; d < dim; ++d) acc += q[d] * k[d];

    float s = acc * scale;
    if (causal && j > i) s = -FLT_MAX;  // future keys masked out
    scores[(static_cast<long>(h) * seq + i) * seq + j] = s;
}

// Row-wise softmax over the materialized score matrix. One block per (h, row),
// blockDim.x threads strided across the S columns.
__global__ void naive_softmax(float* __restrict__ scores, int seq) {
    extern __shared__ float smem[];
    const int h = blockIdx.y;
    const int i = blockIdx.x;
    float* row = scores + (static_cast<long>(h) * seq + i) * seq;

    float m = -FLT_MAX;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) m = fmaxf(m, row[j]);
    m = dev::block_reduce<true>(m, smem);
    __shared__ float row_max;
    if (threadIdx.x == 0) row_max = m;
    __syncthreads();

    float l = 0.0f;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) {
        const float e = __expf(row[j] - row_max);
        row[j] = e;
        l += e;
    }
    l = dev::block_reduce<false>(l, smem);
    __shared__ float row_sum;
    if (threadIdx.x == 0) row_sum = (l > 0.0f) ? l : 1.0f;
    __syncthreads();

    const float inv = 1.0f / row_sum;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) row[j] *= inv;
}

// O[h, i, d] = Σ_j P[h,i,j] * V[h,j,d]
__global__ void naive_pv(const float* __restrict__ P, const float* __restrict__ V,
                         float* __restrict__ O, int seq, int dim) {
    const int h = blockIdx.z;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= seq || d >= dim) return;

    const float* p = P + (static_cast<long>(h) * seq + i) * seq;
    float acc = 0.0f;
    for (int j = 0; j < seq; ++j) acc += p[j] * V[(static_cast<long>(h) * seq + j) * dim + d];
    O[(static_cast<long>(h) * seq + i) * dim + d] = acc;
}

// Host-side launcher (called from launch.cu). `scratch` is a caller-provided
// S²·H scratch buffer for the score matrix.
void launch_naive(const float* Q, const float* K, const float* V, float* O,
                  float* scratch, const AttnConfig& cfg, cudaStream_t stream) {
    const int H = cfg.flat_heads(), S = cfg.seq, D = cfg.dim;

    dim3 b1(16, 16);
    dim3 g1((S + 15) / 16, (S + 15) / 16, H);
    naive_qk<<<g1, b1, 0, stream>>>(Q, K, scratch, S, D, cfg.scale(), cfg.causal);

    const int threads = 256;
    dim3 g2(S, H);
    const int smem = ((threads + 31) / 32) * sizeof(float);
    naive_softmax<<<g2, threads, smem, stream>>>(scratch, S);

    dim3 b3(32, 8);
    dim3 g3((D + 31) / 32, (S + 7) / 8, H);
    naive_pv<<<g3, b3, 0, stream>>>(scratch, V, O, S, D);
}

}  // namespace kbench

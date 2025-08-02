/* Q15 fixed-point single-head attention. SRAM-budget-driven: instead of
 * materializing the seq*seq score matrix (impossible in 192 KB), we process one
 * query row at a time, recompute its scores against all keys into a single
 * row buffer, run an online-rescaled softmax, then a P·V pass. This is the same
 * streaming structure as the GPU flash kernel, just scalar and fixed-point. */
#include "attention_q15.h"
#include "board.h"

#include <math.h>

#define Q 15

/* SRAM scratch (BSS). Q15 copies of inputs + one fp score row. Sized to the
 * board.h limits: 3 * 256*64 int16 (96 KB) + 256 float (1 KB). */
static int16_t s_q[KB_MAX_SEQ * KB_MAX_DIM];
static int16_t s_k[KB_MAX_SEQ * KB_MAX_DIM];
static int16_t s_v[KB_MAX_SEQ * KB_MAX_DIM];
static float   s_row[KB_MAX_SEQ];

static inline int16_t to_q15(float x) {
    float s = x * (float)(1 << Q);
    if (s >  32767.0f) s =  32767.0f;
    if (s < -32768.0f) s = -32768.0f;
    return (int16_t)(s >= 0 ? s + 0.5f : s - 0.5f);
}
static inline float from_q15(int32_t x) { return (float)x / (float)(1 << Q); }

/* 64-entry exp(-x) LUT over x in [0,8], matches host reference_q15(). */
static float s_exp_lut[64];
static int   s_lut_ready = 0;
static void build_lut(void) {
    for (int i = 0; i < 64; ++i) s_exp_lut[i] = expf(-8.0f * (float)i / 63.0f);
    s_lut_ready = 1;
}
static float exp_neg(float x) {   /* x >= 0, returns exp(-x) */
    if (x >= 8.0f) return 0.0f;
    float t = x / 8.0f * 63.0f;
    int idx = (int)t;
    float frac = t - (float)idx;
    float a = s_exp_lut[idx];
    float b = s_exp_lut[idx + 1 < 64 ? idx + 1 : 63];
    return a + (b - a) * frac;
}

int q15_attention(const float *q, const float *k, const float *v, float *out,
                  uint16_t seq, uint16_t dim, float scale, uint8_t causal) {
    if ((uint32_t)seq * dim > KB_MAX_SEQ * KB_MAX_DIM) return -1;
    if (!s_lut_ready) build_lut();

    const int S = seq, D = dim;
    for (int i = 0; i < S * D; ++i) {
        s_q[i] = to_q15(q[i]);
        s_k[i] = to_q15(k[i]);
        s_v[i] = to_q15(v[i]);
    }

    for (int i = 0; i < S; ++i) {
        const int16_t *qi = &s_q[i * D];
        float m = -1e30f;
        const int jmax = causal ? (i + 1) : S;
        for (int j = 0; j < jmax; ++j) {
            const int16_t *kj = &s_k[j * D];
            int64_t acc = 0;                    /* Q30 dot product */
            for (int d = 0; d < D; ++d) acc += (int32_t)qi[d] * (int32_t)kj[d];
            float s = from_q15((int32_t)(acc >> Q)) * scale;
            s_row[j] = s;
            if (s > m) m = s;
        }
        float l = 0.0f;
        for (int j = 0; j < jmax; ++j) {
            float e = exp_neg(m - s_row[j]);    /* exp(s - m), s-m <= 0 */
            s_row[j] = e;
            l += e;
        }
        const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
        float *oi = &out[i * D];
        for (int d = 0; d < D; ++d) {
            float a = 0.0f;
            for (int j = 0; j < jmax; ++j) a += s_row[j] * from_q15(s_v[j * D + d]);
            oi[d] = a * inv;
        }
    }
    return 0;
}

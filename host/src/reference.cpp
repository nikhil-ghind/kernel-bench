#include "kbench/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace kbench {

void reference_fp32(const float* Q, const float* K, const float* V, float* O,
                    const AttnConfig& cfg) {
    const int H = cfg.flat_heads(), S = cfg.seq, D = cfg.dim;
    const float scale = cfg.scale();
    std::vector<float> row(S);
    for (int h = 0; h < H; ++h) {
        const long base = static_cast<long>(h) * S;
        for (int i = 0; i < S; ++i) {
            const float* q = Q + (base + i) * D;
            float m = -INFINITY;
            for (int j = 0; j < S; ++j) {
                const float* k = K + (base + j) * D;
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) acc += q[d] * k[d];
                float s = acc * scale;
                if (cfg.causal && j > i) s = -INFINITY;
                row[j] = s;
                m = std::max(m, s);
            }
            float l = 0.0f;
            for (int j = 0; j < S; ++j) { row[j] = std::exp(row[j] - m); l += row[j]; }
            const float inv = 1.0f / (l > 0.0f ? l : 1.0f);
            float* o = O + (base + i) * D;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < S; ++j) acc += row[j] * V[(base + j) * D + d];
                o[d] = acc * inv;
            }
        }
    }
}

double max_abs_err(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i)
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return m;
}

double rel_l2_err(const float* a, const float* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

// ---- Q15 fixed-point model (mirrors arm/src/attention_q15.c) --------------
namespace {
constexpr int kQ = 15;
inline int16_t to_q15(float x) {  // saturating
    float s = x * (1 << kQ);
    if (s >  32767.0f) s =  32767.0f;
    if (s < -32768.0f) s = -32768.0f;
    return static_cast<int16_t>(std::lround(s));
}
inline float from_q15(int32_t x) { return static_cast<float>(x) / (1 << kQ); }

// 64-entry exp() LUT over [-8, 0] in Q15, same table the firmware embeds.
float exp_lut_q15(float x) {
    if (x <= -8.0f) return 0.0f;
    if (x >= 0.0f)  return 1.0f;
    const float t = (-x) / 8.0f * 63.0f;  // 0..63
    const int idx = static_cast<int>(t);
    const float frac = t - idx;
    auto e = [](int i) { return std::exp(-8.0f * i / 63.0f); };
    return e(idx) * (1.0f - frac) + e(std::min(idx + 1, 63)) * frac;
}
}  // namespace

void reference_q15(const float* Q, const float* K, const float* V, float* O,
                   const AttnConfig& cfg, bool single_head) {
    const int H = single_head ? 1 : cfg.flat_heads();
    const int S = cfg.seq, D = cfg.dim;
    const float scale = cfg.scale();
    std::vector<int16_t> qh(S * D), kh(S * D), vh(S * D);
    std::vector<float> row(S);

    for (int h = 0; h < H; ++h) {
        const long base = static_cast<long>(h) * S;
        for (int idx = 0; idx < S * D; ++idx) {
            qh[idx] = to_q15(Q[base * D + idx]);
            kh[idx] = to_q15(K[base * D + idx]);
            vh[idx] = to_q15(V[base * D + idx]);
        }
        for (int i = 0; i < S; ++i) {
            float m = -INFINITY;
            for (int j = 0; j < S; ++j) {
                int64_t acc = 0;  // Q30 accumulator
                for (int d = 0; d < D; ++d)
                    acc += static_cast<int32_t>(qh[i * D + d]) * kh[j * D + d];
                float s = from_q15(static_cast<int32_t>(acc >> kQ)) * scale;
                if (cfg.causal && j > i) s = -INFINITY;
                row[j] = s;
                m = std::max(m, s);
            }
            float l = 0.0f;
            for (int j = 0; j < S; ++j) { row[j] = exp_lut_q15(row[j] - m); l += row[j]; }
            const float inv = 1.0f / (l > 0.0f ? l : 1.0f);
            float* o = O + (base + i) * D;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < S; ++j) acc += row[j] * from_q15(vh[j * D + d]);
                o[d] = acc * inv;
            }
        }
    }
}

}  // namespace kbench

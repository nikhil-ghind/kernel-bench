// CPU reference attention. Two variants:
//   * reference_fp32  — the golden output every GPU kernel is diffed against.
//   * reference_q15   — a bit-accurate model of the MCU's fixed-point path, so
//                       we can predict the quantization error the board will
//                       report before ever plugging in the hardware.
#pragma once

#include "kbench/attention.hpp"
#include <cstdint>
#include <vector>

namespace kbench {

// O = softmax(QKᵀ·scale) V over a single flattened head axis. Buffers are
// [flat_heads, seq, dim] row-major, matching the GPU layout.
void reference_fp32(const float* Q, const float* K, const float* V, float* O,
                    const AttnConfig& cfg);

// Max absolute element error between two equally-sized buffers.
double max_abs_err(const float* a, const float* b, size_t n);
// Relative L2 error ‖a-b‖ / ‖b‖.
double rel_l2_err(const float* a, const float* b, size_t n);

// Q15 fixed-point reference: inputs are quantized to Q15, scores accumulated in
// Q15.16, softmax approximated with a fixed-point exp LUT (same table the MCU
// ships). Returns dequantized fp32 so it can be diffed against reference_fp32.
// `single_head` runs only head 0 (the MCU only benchmarks one head).
void reference_q15(const float* Q, const float* K, const float* V, float* O,
                   const AttnConfig& cfg, bool single_head = true);

}  // namespace kbench

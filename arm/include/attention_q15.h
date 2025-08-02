/* Fixed-point (Q15) single-head attention for Cortex-M4.
 *
 * The M4 has a single-precision FPU but no hardware exp(), and fp32 is slower
 * and less cache-friendly than 16-bit fixed point on this core, so the firmware
 * runs the whole pipeline in Q15:
 *   scores in Q15.16 accumulator -> rescale -> Q15 exp() LUT -> Q15 P·V.
 * Output is dequantized back to fp32 before it goes on the wire, so the host
 * can diff it directly against its fp32 / Q15 reference models. */
#ifndef KBENCH_ATTENTION_Q15_H
#define KBENCH_ATTENTION_Q15_H

#include <stdint.h>

/* Compute O = softmax(QKᵀ·scale) V for a single head.
 *   q,k,v : fp32 input, [seq*dim] row-major
 *   out   : fp32 output, [seq*dim]
 *   scale : 1/sqrt(dim)
 * Returns 0 on success. Uses static SRAM scratch; seq*dim must fit the limits
 * in board.h. */
int q15_attention(const float *q, const float *k, const float *v, float *out,
                  uint16_t seq, uint16_t dim, float scale, uint8_t causal);

#endif /* KBENCH_ATTENTION_Q15_H */

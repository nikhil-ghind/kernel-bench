#include "protocol.h"

uint16_t kb_crc16_ccitt(const uint8_t *data, size_t n) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < n; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; ++b)
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021)
                                 : (uint16_t)(crc << 1);
    }
    return crc;
}

size_t kb_cobs_encode(const uint8_t *src, size_t n, uint8_t *out, size_t cap) {
    if (cap == 0) return 0;
    size_t out_i = 0, code_i = 0;
    out[out_i++] = 0;          /* placeholder code byte */
    uint8_t code = 1;
    for (size_t i = 0; i < n; ++i) {
        if (src[i] != 0) {
            if (out_i >= cap) return 0;
            out[out_i++] = src[i];
            if (++code != 0xFF) continue;
        }
        out[code_i] = code;
        code_i = out_i;
        if (out_i >= cap) return 0;
        out[out_i++] = 0;
        code = 1;
    }
    out[code_i] = code;
    return out_i;
}

size_t kb_cobs_decode(const uint8_t *src, size_t n, uint8_t *out, size_t cap) {
    size_t i = 0, out_i = 0;
    while (i < n) {
        const uint8_t code = src[i++];
        if (code == 0) return 0;
        for (uint8_t k = 1; k < code; ++k) {
            if (i >= n || out_i >= cap) return 0;
            out[out_i++] = src[i++];
        }
        if (code != 0xFF && i < n) {
            if (out_i >= cap) return 0;
            out[out_i++] = 0;
        }
    }
    return out_i;
}

#include "kbench/protocol.hpp"

namespace kbench {

uint16_t crc16_ccitt(const uint8_t* data, size_t n) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < n; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; ++b)
            crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x1021)
                                 : static_cast<uint16_t>(crc << 1);
    }
    return crc;
}

// Consistent Overhead Byte Stuffing: replaces zero bytes with a pointer to the
// next zero, so the frame body is guaranteed zero-free and 0x00 can delimit.
void cobs_encode(const uint8_t* src, size_t n, std::vector<uint8_t>& out) {
    size_t code_idx = out.size();
    out.push_back(0);  // placeholder for first code byte
    uint8_t code = 1;
    for (size_t i = 0; i < n; ++i) {
        if (src[i] != 0) {
            out.push_back(src[i]);
            if (++code != 0xFF) continue;
        }
        out[code_idx] = code;
        code_idx = out.size();
        out.push_back(0);
        code = 1;
    }
    out[code_idx] = code;
}

bool cobs_decode(const uint8_t* src, size_t n, std::vector<uint8_t>& out) {
    size_t i = 0;
    while (i < n) {
        const uint8_t code = src[i++];
        if (code == 0) return false;  // unexpected delimiter inside frame
        for (uint8_t k = 1; k < code; ++k) {
            if (i >= n) return false;
            out.push_back(src[i++]);
        }
        if (code != 0xFF && i < n) out.push_back(0);
    }
    return true;
}

std::vector<uint8_t> frame_encode(const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> body = payload;
    const uint16_t crc = crc16_ccitt(payload.data(), payload.size());
    body.push_back(static_cast<uint8_t>(crc & 0xFF));
    body.push_back(static_cast<uint8_t>(crc >> 8));

    std::vector<uint8_t> frame;
    cobs_encode(body.data(), body.size(), frame);
    frame.push_back(0x00);  // delimiter
    return frame;
}

}  // namespace kbench

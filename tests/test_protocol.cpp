// COBS + CRC framing round-trips, including the zero-heavy payloads that COBS
// exists to handle. The firmware ships byte-identical encoders, so a green test
// here is also a contract test for the wire format.
#include "kbench/protocol.hpp"
#include "test_util.hpp"

#include <vector>

using namespace kbench;

static bool roundtrip(const std::vector<uint8_t>& msg) {
    std::vector<uint8_t> enc;
    cobs_encode(msg.data(), msg.size(), enc);
    // encoded body must be zero-free (that's the whole point of COBS).
    for (uint8_t b : enc) if (b == 0) return false;
    std::vector<uint8_t> dec;
    if (!cobs_decode(enc.data(), enc.size(), dec)) return false;
    return dec == msg;
}

TEST(cobs_roundtrip_basic) {
    CHECK(roundtrip({1, 2, 3, 4, 5}));
    CHECK(roundtrip({}));
    CHECK(roundtrip({0}));
    CHECK(roundtrip({0, 0, 0, 0}));
    CHECK(roundtrip({1, 0, 2, 0, 3}));
}

TEST(cobs_roundtrip_long_runs) {
    std::vector<uint8_t> big;            // > 254 nonzero forces a code-byte split
    for (int i = 0; i < 600; ++i) big.push_back(static_cast<uint8_t>((i % 254) + 1));
    CHECK(roundtrip(big));
    std::vector<uint8_t> zeros(300, 0);
    CHECK(roundtrip(zeros));
}

TEST(crc16_known_vector) {
    // CRC-16/CCITT-FALSE("123456789") == 0x29B1.
    const char* s = "123456789";
    CHECK(crc16_ccitt(reinterpret_cast<const uint8_t*>(s), 9) == 0x29B1);
}

TEST(frame_encode_decodes_with_crc) {
    std::vector<uint8_t> payload = {0xA7, 0x02, 0x00, 0x01, 0x00, 0x00, 0x40};
    std::vector<uint8_t> frame = frame_encode(payload);
    CHECK(frame.back() == 0x00);                     // delimiter present
    frame.pop_back();
    std::vector<uint8_t> body;
    CHECK(cobs_decode(frame.data(), frame.size(), body));
    CHECK(body.size() == payload.size() + 2);        // payload + crc16
    const uint16_t crc = static_cast<uint16_t>(body[body.size()-2]) |
                         (static_cast<uint16_t>(body[body.size()-1]) << 8);
    body.resize(body.size() - 2);
    CHECK(body == payload);
    CHECK(crc16_ccitt(body.data(), body.size()) == crc);
}

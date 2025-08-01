// Host<->MCU wire protocol.
//
// Frames are COBS-encoded (zero byte = delimiter) with a trailing CRC-16/CCITT
// over the payload. Payloads are little-endian fixed structs — the MCU is also
// little-endian (ARM Cortex-M default), so we memcpy on both ends.
//
// Flow:
//   host -> MCU : ReqHeader + Q + K + V  (fp32, flattened single head)
//   MCU  -> host: RespHeader + O          (fp32) + cycle/temp diagnostics
//
// The same packet layout is mirrored byte-for-byte in arm/include/protocol.h.
#pragma once

#include <cstdint>
#include <vector>

namespace kbench {

inline constexpr uint8_t  kProtoMagic   = 0xA7;
inline constexpr uint8_t  kProtoVersion = 0x02;
inline constexpr uint16_t kCmdRunAttn   = 0x0001;
inline constexpr uint16_t kCmdPing      = 0x0002;

#pragma pack(push, 1)
struct ReqHeader {
    uint8_t  magic;     // kProtoMagic
    uint8_t  version;   // kProtoVersion
    uint16_t cmd;       // kCmd*
    uint16_t seq;       // sequence length S (single head benchmarked on MCU)
    uint16_t dim;       // head dim d
    uint8_t  causal;    // 0/1
    uint8_t  pad;
    uint32_t payload_floats;  // == 3*seq*dim (Q,K,V), sanity-checked by MCU
};

struct RespHeader {
    uint8_t  magic;
    uint8_t  version;
    uint16_t status;        // 0 = ok, else error code
    uint32_t cycles;        // DWT cycle count of the attention compute
    uint32_t out_floats;    // == seq*dim
    int16_t  temp_milli_c;  // on-die temp sensor, milli-°C (diagnostic)
    uint16_t vdda_milli_v;  // analog supply, milli-volts (diagnostic)
};
#pragma pack(pop)

// CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF). Shared with the firmware.
uint16_t crc16_ccitt(const uint8_t* data, size_t n);

// COBS encode/decode. encode() appends to `out`; the caller adds the trailing
// 0x00 delimiter. decode() expects the delimiter already stripped.
void cobs_encode(const uint8_t* src, size_t n, std::vector<uint8_t>& out);
bool cobs_decode(const uint8_t* src, size_t n, std::vector<uint8_t>& out);

// Build a complete on-wire frame (COBS(payload + crc16) + 0x00) from a raw
// payload buffer.
std::vector<uint8_t> frame_encode(const std::vector<uint8_t>& payload);

}  // namespace kbench

#include "kbench/mcu_client.hpp"
#include "kbench/protocol.hpp"

#include <cstring>

namespace kbench {

bool McuClient::connect(const std::string& device, int baud) {
    if (!serial_.open(device, baud)) {
        err_ = serial_.last_error();
        return false;
    }
    return true;
}

// Frame a payload, COBS-encode, ship it. Reading back means scanning the wire
// for the 0x00 delimiter, then COBS-decoding and checking the trailing CRC.
bool McuClient::send_frame(const std::vector<uint8_t>& payload) {
    const std::vector<uint8_t> frame = frame_encode(payload);
    if (!serial_.write_all(frame.data(), frame.size())) {
        err_ = serial_.last_error();
        return false;
    }
    return true;
}

bool McuClient::recv_frame(std::vector<uint8_t>& payload) {
    std::vector<uint8_t> raw;
    uint8_t byte = 0;
    // Read until delimiter (0x00). Serial read_exact honors the VTIME timeout,
    // so a wedged board surfaces as "read timeout" rather than hanging forever.
    for (;;) {
        if (!serial_.read_exact(&byte, 1)) { err_ = serial_.last_error(); return false; }
        if (byte == 0x00) break;
        raw.push_back(byte);
    }
    std::vector<uint8_t> body;
    if (!cobs_decode(raw.data(), raw.size(), body) || body.size() < 2) {
        err_ = "COBS decode failed";
        return false;
    }
    const uint16_t got = static_cast<uint16_t>(body[body.size() - 2]) |
                         (static_cast<uint16_t>(body[body.size() - 1]) << 8);
    body.resize(body.size() - 2);
    if (crc16_ccitt(body.data(), body.size()) != got) {
        err_ = "CRC mismatch";
        return false;
    }
    payload.swap(body);
    return true;
}

bool McuClient::ping() {
    std::vector<uint8_t> req(sizeof(ReqHeader));
    ReqHeader h{};
    h.magic = kProtoMagic; h.version = kProtoVersion; h.cmd = kCmdPing;
    std::memcpy(req.data(), &h, sizeof(h));
    if (!send_frame(req)) return false;
    std::vector<uint8_t> resp;
    if (!recv_frame(resp) || resp.size() < sizeof(RespHeader)) return false;
    RespHeader r{};
    std::memcpy(&r, resp.data(), sizeof(r));
    return r.magic == kProtoMagic && r.status == 0;
}

McuResult McuClient::run_attention(const float* Q, const float* K, const float* V,
                                   const AttnConfig& cfg) {
    McuResult out;
    const int S = cfg.seq, D = cfg.dim;
    const uint32_t nfloats = static_cast<uint32_t>(3) * S * D;

    std::vector<uint8_t> req(sizeof(ReqHeader) + nfloats * sizeof(float));
    ReqHeader h{};
    h.magic = kProtoMagic; h.version = kProtoVersion; h.cmd = kCmdRunAttn;
    h.seq = static_cast<uint16_t>(S); h.dim = static_cast<uint16_t>(D);
    h.causal = cfg.causal ? 1 : 0; h.payload_floats = nfloats;
    std::memcpy(req.data(), &h, sizeof(h));

    float* p = reinterpret_cast<float*>(req.data() + sizeof(ReqHeader));
    std::memcpy(p,                 Q, static_cast<size_t>(S) * D * sizeof(float));
    std::memcpy(p + S * D,         K, static_cast<size_t>(S) * D * sizeof(float));
    std::memcpy(p + 2 * S * D,     V, static_cast<size_t>(S) * D * sizeof(float));

    if (!send_frame(req)) return out;

    std::vector<uint8_t> resp;
    if (!recv_frame(resp) || resp.size() < sizeof(RespHeader)) {
        if (err_.empty()) err_ = "short response";
        return out;
    }
    RespHeader r{};
    std::memcpy(&r, resp.data(), sizeof(r));
    out.status = r.status;
    if (r.magic != kProtoMagic || r.status != 0) {
        err_ = "MCU reported error status";
        return out;
    }
    const size_t need = sizeof(RespHeader) + static_cast<size_t>(r.out_floats) * sizeof(float);
    if (resp.size() < need || r.out_floats != static_cast<uint32_t>(S) * D) {
        err_ = "response output size mismatch";
        return out;
    }
    out.output.resize(r.out_floats);
    std::memcpy(out.output.data(), resp.data() + sizeof(RespHeader),
                r.out_floats * sizeof(float));
    out.cycles  = r.cycles;
    out.ms      = (core_hz_ > 0) ? (r.cycles / core_hz_) * 1e3 : 0.0;
    out.temp_c  = r.temp_milli_c / 1000.0;
    out.vdda_v  = r.vdda_milli_v / 1000.0;
    out.ok      = true;
    return out;
}

}  // namespace kbench

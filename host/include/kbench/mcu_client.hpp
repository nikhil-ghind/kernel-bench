// Drives one attention computation on the Cortex-M board over UART and returns
// its output plus the on-board diagnostics (DWT cycle count, die temperature,
// analog supply voltage). Single flattened head only — the MCU has nowhere
// near the SRAM for batched multi-head work, which is exactly the asymmetry the
// co-design analysis is about.
#pragma once

#include "kbench/attention.hpp"
#include "kbench/serial.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace kbench {

struct McuResult {
    std::vector<float> output;       // seq*dim
    uint32_t cycles      = 0;        // DWT cycles for the compute region
    double   ms          = 0.0;      // cycles / core_clock
    double   temp_c      = 0.0;      // die temperature
    double   vdda_v      = 0.0;      // analog supply
    uint16_t status      = 0xFFFF;   // 0 == ok
    bool     ok          = false;
};

class McuClient {
public:
    // core_hz is used to convert the DWT cycle count to wall time.
    explicit McuClient(double core_hz = 168e6) : core_hz_(core_hz) {}

    bool connect(const std::string& device, int baud);
    bool ping();

    // Sends Q/K/V (single head, [seq,dim]) and decodes the board's response.
    McuResult run_attention(const float* Q, const float* K, const float* V,
                            const AttnConfig& cfg);

    const std::string& error() const { return err_; }

private:
    bool send_frame(const std::vector<uint8_t>& payload);
    bool recv_frame(std::vector<uint8_t>& payload);

    Serial      serial_;
    double      core_hz_;
    std::string err_;
};

}  // namespace kbench

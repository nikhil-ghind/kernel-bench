// Blocking POSIX serial port (termios) used to talk to the Cortex-M board.
// Raw 8N1, configurable baud, with a read timeout via VTIME/VMIN.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kbench {

class Serial {
public:
    Serial() = default;
    ~Serial();
    Serial(const Serial&) = delete;
    Serial& operator=(const Serial&) = delete;

    // Open `device` (e.g. /dev/ttyUSB0) at `baud`. read_timeout_ds is the
    // inter-byte timeout in deciseconds (termios VTIME). Returns false + sets
    // last_error() on failure.
    bool open(const std::string& device, int baud, int read_timeout_ds = 20);
    void close();
    bool is_open() const { return fd_ >= 0; }

    bool write_all(const uint8_t* data, size_t n);
    // Reads exactly `n` bytes or returns false on timeout/EOF.
    bool read_exact(uint8_t* dst, size_t n);

    const std::string& last_error() const { return err_; }

private:
    static int baud_constant(int baud);  // map int baud -> Bxxxx, -1 if unknown
    int         fd_ = -1;
    std::string err_;
};

}  // namespace kbench

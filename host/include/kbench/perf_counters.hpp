// Thin perf_event_open(2) wrapper for measuring CPU cache behavior around the
// reference attention path. We group LLC loads + LLC load-misses + retired
// instructions + cycles on one leader fd so they are scheduled together, then
// derive miss-rate and IPC. Linux-only; degrades to all-zero counters (enabled
// == false) if the syscall is unavailable (containers without CAP_PERFMON,
// perf_event_paranoid too high, etc.).
#pragma once

#include <cstdint>
#include <string>

namespace kbench {

struct CacheStats {
    uint64_t llc_loads        = 0;
    uint64_t llc_load_misses  = 0;
    uint64_t instructions     = 0;
    uint64_t cycles           = 0;
    bool     enabled          = false;

    double miss_rate() const {
        return llc_loads ? static_cast<double>(llc_load_misses) / llc_loads : 0.0;
    }
    double ipc() const {
        return cycles ? static_cast<double>(instructions) / cycles : 0.0;
    }
};

class PerfGroup {
public:
    PerfGroup();
    ~PerfGroup();
    PerfGroup(const PerfGroup&) = delete;
    PerfGroup& operator=(const PerfGroup&) = delete;

    bool ok() const { return leader_fd_ >= 0; }
    const std::string& error() const { return err_; }

    void reset();              // zero counters
    void start();              // ioctl ENABLE
    void stop();               // ioctl DISABLE
    CacheStats read() const;   // read grouped counters

private:
    int         leader_fd_ = -1;  // LLC loads (group leader)
    int         miss_fd_   = -1;  // LLC load misses
    int         insn_fd_   = -1;  // instructions retired
    int         cyc_fd_    = -1;  // cpu cycles
    std::string err_;
};

}  // namespace kbench

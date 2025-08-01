#include "kbench/perf_counters.hpp"

#include <cerrno>
#include <cstring>

#if defined(__linux__)
#include <asm/unistd.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace kbench {
namespace {

long perf_open(perf_event_attr* attr, int group_fd) {
    return syscall(__NR_perf_event_open, attr, /*pid=*/0, /*cpu=*/-1, group_fd,
                   /*flags=*/0UL);
}

int open_counter(uint32_t type, uint64_t config, int group_fd, bool leader) {
    perf_event_attr pe{};
    pe.type   = type;
    pe.size   = sizeof(pe);
    pe.config = config;
    pe.disabled       = leader ? 1 : 0;
    pe.exclude_kernel = 1;  // user-space only — the attention loop
    pe.exclude_hv     = 1;
    pe.read_format    = PERF_FORMAT_GROUP;
    return static_cast<int>(perf_open(&pe, group_fd));
}

// Read the whole group in one read() per PERF_FORMAT_GROUP layout:
//   u64 nr; { u64 value; }[nr]   (in fd-creation order)
struct GroupRead {
    uint64_t nr;
    uint64_t values[4];
};

}  // namespace

PerfGroup::PerfGroup() {
    leader_fd_ = open_counter(PERF_TYPE_HW_CACHE,
                              PERF_COUNT_HW_CACHE_LL |
                                  (PERF_COUNT_HW_CACHE_OP_READ << 8) |
                                  (PERF_COUNT_HW_CACHE_RESULT_ACCESS << 16),
                              -1, /*leader=*/true);
    if (leader_fd_ < 0) {
        err_ = std::string("perf_event_open(LLC loads): ") + std::strerror(errno);
        return;
    }
    miss_fd_ = open_counter(PERF_TYPE_HW_CACHE,
                            PERF_COUNT_HW_CACHE_LL |
                                (PERF_COUNT_HW_CACHE_OP_READ << 8) |
                                (PERF_COUNT_HW_CACHE_RESULT_MISS << 16),
                            leader_fd_, false);
    insn_fd_ = open_counter(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS,
                            leader_fd_, false);
    cyc_fd_  = open_counter(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES,
                            leader_fd_, false);
}

PerfGroup::~PerfGroup() {
    for (int fd : {cyc_fd_, insn_fd_, miss_fd_, leader_fd_})
        if (fd >= 0) ::close(fd);
}

void PerfGroup::reset() {
    if (leader_fd_ >= 0)
        ioctl(leader_fd_, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
}
void PerfGroup::start() {
    if (leader_fd_ >= 0)
        ioctl(leader_fd_, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
}
void PerfGroup::stop() {
    if (leader_fd_ >= 0)
        ioctl(leader_fd_, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
}

CacheStats PerfGroup::read() const {
    CacheStats s;
    if (leader_fd_ < 0) return s;
    GroupRead gr{};
    if (::read(leader_fd_, &gr, sizeof(gr)) <= 0) return s;
    // Values follow fd creation order: loads, misses, insns, cycles.
    if (gr.nr >= 1) s.llc_loads       = gr.values[0];
    if (gr.nr >= 2) s.llc_load_misses = gr.values[1];
    if (gr.nr >= 3) s.instructions    = gr.values[2];
    if (gr.nr >= 4) s.cycles          = gr.values[3];
    s.enabled = true;
    return s;
}

}  // namespace kbench

#else  // non-Linux: stub that reports disabled counters.
namespace kbench {
PerfGroup::PerfGroup() { err_ = "perf_event_open unavailable (non-Linux)"; }
PerfGroup::~PerfGroup() = default;
void PerfGroup::reset() {}
void PerfGroup::start() {}
void PerfGroup::stop()  {}
CacheStats PerfGroup::read() const { return {}; }
}  // namespace kbench
#endif

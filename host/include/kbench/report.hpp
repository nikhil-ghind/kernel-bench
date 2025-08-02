// Aggregates per-run measurements and emits CSV (machine-readable) + a Markdown
// summary (the artifact checked into reports/). One Row per (target, kernel,
// config) tuple, where target is a GPU kernel name or "cortex-m".
#pragma once

#include "kbench/attention.hpp"
#include "kbench/perf_counters.hpp"
#include <string>
#include <vector>

namespace kbench {

struct Row {
    std::string target;     // "naive" | "fused" | "flash" | "cortex-m"
    AttnConfig  cfg;
    double  ms_mean   = 0;
    double  ms_p50    = 0;
    double  ms_p99    = 0;
    double  gflops    = 0;
    double  gbytes_s  = 0;
    double  max_abs_err = 0;  // vs fp32 reference
    double  rel_l2_err  = 0;
    // CPU cache profile of the reference path (GPU rows leave this empty).
    bool       have_cache = false;
    CacheStats cache;
    // MCU diagnostics (cortex-m rows only).
    bool   have_mcu = false;
    double temp_c   = 0;
    double vdda_v   = 0;
    uint32_t cycles = 0;
};

class Report {
public:
    explicit Report(std::string device_summary) : device_(std::move(device_summary)) {}
    void add(Row r) { rows_.push_back(std::move(r)); }

    bool write_csv(const std::string& path) const;
    bool write_markdown(const std::string& path) const;

private:
    std::string      device_;
    std::vector<Row> rows_;
};

}  // namespace kbench

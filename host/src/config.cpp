// Plain-C++ helpers for AttnConfig / Kernel. Part of kbench_core, shared by the
// host harness, the standalone gpu_microbench, and the CUDA stub — one
// definition of kernel naming and config labelling everywhere.
#include "kbench/attention.hpp"

#include <cstdio>

namespace kbench {

const char* kernel_name(Kernel k) {
    switch (k) {
        case Kernel::Naive: return "naive";
        case Kernel::Fused: return "fused";
        case Kernel::Flash: return "flash";
    }
    return "unknown";
}

bool parse_kernel(const std::string& s, Kernel* out) {
    if (s == "naive") { *out = Kernel::Naive; return true; }
    if (s == "fused") { *out = Kernel::Fused; return true; }
    if (s == "flash") { *out = Kernel::Flash; return true; }
    return false;
}

std::string AttnConfig::label() const {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "B%d_H%d_S%d_D%d%s", batch, heads, seq, dim,
                  causal ? "_causal" : "");
    return std::string(buf);
}

}  // namespace kbench

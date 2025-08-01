// Built only when no CUDA toolkit is found. Lets the host harness compile and
// run the CPU-reference + ARM-over-UART paths on a machine with no GPU; the GPU
// rows are simply skipped (run_attention returns false).
#include "kbench/attention.hpp"

namespace kbench {

bool run_attention(Kernel, const AttnConfig&, int, int, uint64_t, LaunchResult*, float*) {
    return false;  // no CUDA device in this build
}

std::string cuda_device_summary() { return {}; }

}  // namespace kbench

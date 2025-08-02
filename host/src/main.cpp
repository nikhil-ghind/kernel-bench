// kbench — transformer attention micro-benchmark harness.
//
// Orchestrates three measurement backends over a sequence-length sweep:
//   1. CUDA kernels (naive / fused / flash) timed with CUDA events,
//   2. a CPU reference profiled with perf_event LLC counters,
//   3. (optional) an ARM Cortex-M board reached over UART.
// Every backend's output is diffed against the fp32 CPU reference, and the
// whole run is dumped to CSV + Markdown under reports/.
//
// The GPU and MCU paths are independently optional: with no CUDA device the GPU
// rows are skipped; with no --serial port the MCU comparison is skipped. This
// is what lets the harness run in CI on a GPU box and on an engineer's desk
// with the dev board, producing the same report schema.
#include "kbench/attention.hpp"
#include "kbench/mcu_client.hpp"
#include "kbench/perf_counters.hpp"
#include "kbench/reference.hpp"
#include "kbench/report.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace kbench;

namespace {

struct Args {
    std::vector<int> seqs    = {128, 256, 512, 1024};
    int heads                = 16;
    int dim                  = 64;
    bool causal              = false;
    std::vector<Kernel> kernels = {Kernel::Naive, Kernel::Fused, Kernel::Flash};
    int warmup               = 10;
    int iters                = 50;
    uint64_t seed            = 0xC0FFEE;
    bool cpu_cache           = true;   // profile CPU reference with perf_event
    std::string serial_dev;            // empty => skip MCU
    int baud                 = 921600;
    double mcu_clock_hz      = 168e6;  // STM32F4 default
    std::string csv  = "reports/results.csv";
    std::string md   = "reports/results.md";
};

void usage(const char* a0) {
    std::fprintf(stderr,
        "usage: %s [options]\n"
        "  --seq 128,256,512    sequence lengths to sweep\n"
        "  --heads N            flattened heads (default 16)\n"
        "  --dim N              head dim (default 64)\n"
        "  --causal             apply causal mask\n"
        "  --kernels a,b,c      subset of {naive,fused,flash}\n"
        "  --iters N            timed iterations (default 50)\n"
        "  --warmup N           warmup iterations (default 10)\n"
        "  --no-cpu-cache       skip perf_event CPU profiling\n"
        "  --serial /dev/ttyUSB0  enable Cortex-M comparison over UART\n"
        "  --baud N             UART baud (default 921600)\n"
        "  --mcu-clock HZ       MCU core clock for cycle->ms (default 168e6)\n"
        "  --csv PATH --md PATH output files\n", a0);
}

std::vector<int> parse_ints(char* s) {
    std::vector<int> v;
    for (char* t = std::strtok(s, ","); t; t = std::strtok(nullptr, ","))
        v.push_back(std::atoi(t));
    return v;
}

bool parse_args(int argc, char** argv, Args* a) {
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        auto next = [&](const char* name) -> char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", name); std::exit(2); }
            return argv[++i];
        };
        if      (f == "--seq")       a->seqs = parse_ints(next("--seq"));
        else if (f == "--heads")     a->heads = std::atoi(next("--heads"));
        else if (f == "--dim")       a->dim = std::atoi(next("--dim"));
        else if (f == "--causal")    a->causal = true;
        else if (f == "--iters")     a->iters = std::atoi(next("--iters"));
        else if (f == "--warmup")    a->warmup = std::atoi(next("--warmup"));
        else if (f == "--no-cpu-cache") a->cpu_cache = false;
        else if (f == "--serial")    a->serial_dev = next("--serial");
        else if (f == "--baud")      a->baud = std::atoi(next("--baud"));
        else if (f == "--mcu-clock") a->mcu_clock_hz = std::atof(next("--mcu-clock"));
        else if (f == "--csv")       a->csv = next("--csv");
        else if (f == "--md")        a->md = next("--md");
        else if (f == "--kernels") {
            a->kernels.clear();
            char* s = next("--kernels");
            for (char* t = std::strtok(s, ","); t; t = std::strtok(nullptr, ",")) {
                Kernel k;
                if (!parse_kernel(t, &k)) { std::fprintf(stderr, "unknown kernel %s\n", t); return false; }
                a->kernels.push_back(k);
            }
        } else if (f == "-h" || f == "--help") { usage(argv[0]); std::exit(0); }
        else { std::fprintf(stderr, "unknown arg %s\n", f.c_str()); return false; }
    }
    return true;
}

// Profile the fp32 reference attention under perf_event for one config.
CacheStats profile_cpu_reference(const AttnConfig& cfg, uint64_t seed,
                                 std::vector<float>* ref_out) {
    const size_t n = cfg.elems();
    std::vector<float> Q(n), K(n), V(n);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t i = 0; i < n; ++i) { Q[i] = nd(rng); K[i] = nd(rng); V[i] = nd(rng); }
    ref_out->assign(n, 0.f);

    PerfGroup pg;
    pg.reset();
    pg.start();
    reference_fp32(Q.data(), K.data(), V.data(), ref_out->data(), cfg);
    pg.stop();
    return pg.read();
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse_args(argc, argv, &a)) { usage(argv[0]); return 2; }

    const std::string dev = cuda_device_summary();
    std::fprintf(stderr, "device: %s\n", dev.empty() ? "(none)" : dev.c_str());
    Report report(dev);

    McuClient mcu(a.mcu_clock_hz);
    bool mcu_ready = false;
    if (!a.serial_dev.empty()) {
        if (mcu.connect(a.serial_dev, a.baud) && mcu.ping()) {
            mcu_ready = true;
            std::fprintf(stderr, "MCU: connected on %s @ %d\n", a.serial_dev.c_str(), a.baud);
        } else {
            std::fprintf(stderr, "MCU: unavailable (%s) — skipping\n", mcu.error().c_str());
        }
    }

    for (int s : a.seqs) {
        AttnConfig cfg;
        cfg.batch = 1; cfg.heads = a.heads; cfg.seq = s; cfg.dim = a.dim;
        cfg.causal = a.causal;

        // CPU reference (golden) + optional cache profile.
        std::vector<float> ref(cfg.elems());
        CacheStats cache;
        if (a.cpu_cache) {
            cache = profile_cpu_reference(cfg, a.seed, &ref);
            if (cache.enabled) {
                Row cr; cr.target = "cpu-ref"; cr.cfg = cfg;
                cr.have_cache = true; cr.cache = cache;
                report.add(cr);
            }
        } else {
            std::vector<float> Q(cfg.elems()), K(cfg.elems()), V(cfg.elems());
            std::mt19937_64 rng(a.seed);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (size_t i = 0; i < Q.size(); ++i) { Q[i]=nd(rng); K[i]=nd(rng); V[i]=nd(rng); }
            reference_fp32(Q.data(), K.data(), V.data(), ref.data(), cfg);
        }

        // GPU kernels.
        for (Kernel k : a.kernels) {
            LaunchResult lr;
            std::vector<float> gpu_out(cfg.elems());
            if (!run_attention(k, cfg, a.warmup, a.iters, a.seed, &lr, gpu_out.data())) {
                std::fprintf(stderr, "skip %s S=%d (no GPU)\n", kernel_name(k), s);
                continue;
            }
            Row r;
            r.target = kernel_name(k); r.cfg = cfg;
            r.ms_mean = lr.ms_mean; r.ms_p50 = lr.ms_p50; r.ms_p99 = lr.ms_p99;
            r.gflops = lr.gflops; r.gbytes_s = lr.gbytes_s;
            r.max_abs_err = max_abs_err(gpu_out.data(), ref.data(), cfg.elems());
            r.rel_l2_err  = rel_l2_err(gpu_out.data(), ref.data(), cfg.elems());
            report.add(r);
            std::fprintf(stderr, "  %-6s S=%-5d %.4f ms  %.0f GFLOP/s  L2err=%.2e\n",
                         kernel_name(k), s, r.ms_mean, r.gflops, r.rel_l2_err);
        }

        // ARM Cortex-M — only the single-head, small-S cases are tractable on
        // the board, so cap it to keep the round-trip from timing out.
        if (mcu_ready && s <= 256 && a.heads >= 1) {
            AttnConfig one = cfg; one.batch = 1; one.heads = 1;
            const size_t n1 = one.elems();
            std::vector<float> Q(n1), K(n1), V(n1), ref1(n1);
            std::mt19937_64 rng(a.seed);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (size_t i = 0; i < n1; ++i) { Q[i]=nd(rng); K[i]=nd(rng); V[i]=nd(rng); }
            reference_fp32(Q.data(), K.data(), V.data(), ref1.data(), one);

            McuResult mr = mcu.run_attention(Q.data(), K.data(), V.data(), one);
            if (mr.ok) {
                Row r; r.target = "cortex-m"; r.cfg = one;
                r.ms_mean = mr.ms; r.ms_p50 = mr.ms; r.ms_p99 = mr.ms;
                r.have_mcu = true; r.cycles = mr.cycles;
                r.temp_c = mr.temp_c; r.vdda_v = mr.vdda_v;
                r.max_abs_err = max_abs_err(mr.output.data(), ref1.data(), n1);
                r.rel_l2_err  = rel_l2_err(mr.output.data(), ref1.data(), n1);
                report.add(r);
                std::fprintf(stderr, "  cortex-m S=%-5d %u cyc  %.3f ms  %.1f C  L2err=%.2e\n",
                             s, mr.cycles, mr.ms, mr.temp_c, r.rel_l2_err);
            } else {
                std::fprintf(stderr, "  cortex-m S=%d failed: %s\n", s, mcu.error().c_str());
            }
        }
    }

    if (!report.write_csv(a.csv))      std::fprintf(stderr, "warn: cannot write %s\n", a.csv.c_str());
    if (!report.write_markdown(a.md))  std::fprintf(stderr, "warn: cannot write %s\n", a.md.c_str());
    std::fprintf(stderr, "wrote %s and %s\n", a.csv.c_str(), a.md.c_str());
    return 0;
}

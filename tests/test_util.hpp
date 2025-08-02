// Tiny test harness: a registry of named cases and CHECK macros. Avoids a gtest
// dependency so `ctest` works in any environment the core lib builds in.
#pragma once
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace tst {
struct Case { std::string name; std::function<void(int&)> fn; };
inline std::vector<Case>& registry() { static std::vector<Case> r; return r; }
struct Reg { Reg(const char* n, std::function<void(int&)> f) { registry().push_back({n, std::move(f)}); } };

inline int run_all() {
    int failures = 0;
    for (auto& c : registry()) {
        int local = 0;
        c.fn(local);
        std::printf("[%s] %s\n", local ? "FAIL" : "ok  ", c.name.c_str());
        failures += local;
    }
    std::printf("%s: %zu cases, %d failures\n", failures ? "FAILED" : "PASSED",
                registry().size(), failures);
    return failures ? 1 : 0;
}
}  // namespace tst

#define TEST(name)                                                            \
    static void name(int& _fail);                                             \
    static tst::Reg _reg_##name(#name, name);                                 \
    static void name(int& _fail)

#define CHECK(cond)                                                           \
    do { if (!(cond)) { std::printf("  CHECK failed: %s (%s:%d)\n", #cond,    \
        __FILE__, __LINE__); ++_fail; } } while (0)

#define CHECK_NEAR(a, b, tol)                                                 \
    do { double _d = std::fabs(double(a) - double(b));                        \
        if (_d > (tol)) { std::printf("  CHECK_NEAR failed: |%g-%g|=%g > %g " \
        "(%s:%d)\n", double(a), double(b), _d, double(tol), __FILE__,         \
        __LINE__); ++_fail; } } while (0)

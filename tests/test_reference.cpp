// Reference-attention sanity + the fp32-vs-Q15 error budget. The Q15 model is
// what the firmware runs, so this test pins the quantization error we expect
// the board to report (and fails loudly if the LUT/scale drifts).
#include "kbench/attention.hpp"
#include "kbench/reference.hpp"
#include "test_util.hpp"

#include <random>
#include <vector>

using namespace kbench;

static void fill(std::vector<float>& v, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& x : v) x = nd(rng);
}

TEST(softmax_rows_sum_to_one) {
    // With V = identity-ish ones, each output row equals the softmax-weighted
    // average of V rows; a uniform V makes every output element equal 1.
    AttnConfig cfg; cfg.batch = 1; cfg.heads = 1; cfg.seq = 8; cfg.dim = 4;
    const size_t n = cfg.elems();
    std::vector<float> Q(n), K(n), V(n, 1.0f), O(n);
    fill(Q, 1); fill(K, 2);
    reference_fp32(Q.data(), K.data(), V.data(), O.data(), cfg);
    for (float o : O) CHECK_NEAR(o, 1.0f, 1e-5);
}

TEST(causal_mask_ignores_future) {
    // Row 0 can only attend to key 0, so its output must equal V[0] exactly.
    AttnConfig cfg; cfg.batch = 1; cfg.heads = 1; cfg.seq = 6; cfg.dim = 3;
    cfg.causal = true;
    const size_t n = cfg.elems();
    std::vector<float> Q(n), K(n), V(n), O(n);
    fill(Q, 7); fill(K, 8); fill(V, 9);
    reference_fp32(Q.data(), K.data(), V.data(), O.data(), cfg);
    for (int d = 0; d < cfg.dim; ++d) CHECK_NEAR(O[d], V[d], 1e-5);
}

TEST(q15_within_error_budget) {
    AttnConfig cfg; cfg.batch = 1; cfg.heads = 1; cfg.seq = 64; cfg.dim = 32;
    const size_t n = cfg.elems();
    std::vector<float> Q(n), K(n), V(n), Ofp(n), Oq(n);
    fill(Q, 11); fill(K, 12); fill(V, 13);
    reference_fp32(Q.data(), K.data(), V.data(), Ofp.data(), cfg);
    reference_q15 (Q.data(), K.data(), V.data(), Oq.data(),  cfg, true);
    const double rl2 = rel_l2_err(Oq.data(), Ofp.data(), n);
    // Q15 inputs + 64-entry exp LUT: a few percent relative L2 is expected.
    CHECK(rl2 < 0.05);
}

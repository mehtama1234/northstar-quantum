// ============================================================================
// NorthStar-Quantum v8.0.0 — Frozen v8 Oracle Positive & Adversarial Tests (18)
// ============================================================================

#include "oracle/quantum_v8_oracle.hpp"
#include "solvers/v19_hhl_linear_solver.hpp"
#include "solvers/v20_color_code_qec.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
        std::printf("[PASS] %02d. %s\n", g_passed + g_failed, name);
    } else {
        ++g_failed;
        std::printf("[FAIL] %02d. %s\n", g_passed + g_failed, name);
    }
}

} // namespace

int main() {
    using namespace ns_quantum;

    // ------------------------------------------------------------------------
    // Part A: v19 Exact HHL Quantum Linear Solver Oracle Tests (1..9)
    // ------------------------------------------------------------------------

    {
        const auto prob = oracle_v8::make_poisson_1d_problem(1, 2.5, 0);
        const auto res = v19::solve_hhl_exact(prob, 9, true);
        check(res.oracle_passed && res.fidelity > 0.999 &&
                  res.normalized_residual < 1e-2 && res.max_unitarity_err < 1e-12 &&
                  res.ancilla_prob_err < 1e-12,
              "Positive: v19 HHL 2x2 SPD system (F > 0.999, res < 1e-2, unit & ancilla < 1e-12)");
    }

    {
        const auto prob = oracle_v8::make_poisson_1d_problem(2, 2.5, 1);
        const auto res = v19::solve_hhl_exact(prob, 9, true);
        check(res.oracle_passed && res.fidelity > 0.999 &&
                  res.normalized_residual < 1e-2 && res.max_unitarity_err < 1e-12 &&
                  res.ancilla_prob_err < 1e-12,
              "Positive: v19 HHL 4x4 1D Poisson system (F > 0.999, res < 1e-2, ancilla < 1e-12)");
    }

    {
        const auto prob = oracle_v8::make_poisson_1d_problem(3, 2.5, 0);
        const auto res = v19::solve_hhl_exact(prob, 9, true);
        check(res.oracle_passed && res.fidelity > 0.999 &&
                  res.normalized_residual < 1e-2 && res.max_unitarity_err < 1e-12 &&
                  res.ancilla_prob_err < 1e-12,
              "Positive: v19 HHL 8x8 1D Poisson system (F > 0.999, res < 1e-2, ancilla < 1e-12)");
    }

    {
        const auto bat = v19::benchmark_hhl_batch_64(2, 9, 16);
        check(bat.all_passed && bat.passed_count == 16 &&
                  bat.min_fidelity > 0.999 && bat.max_residual < 1e-2 &&
                  bat.max_unitarity_err < 1e-12 && bat.max_ancilla_prob_err < 1e-12,
              "Positive: v19 HHL OpenMP batch 16x 4x4 systems all verified by frozen oracle");
    }

    {
        // Adversarial: wrong solution vector (corrupted HHL output) rejected
        const auto prob = oracle_v8::make_poisson_1d_problem(2, 2.5, 0);
        const auto res = v19::solve_hhl_exact(prob, 9, true);
        oracle_v8::HhlCandidate bad;
        bad.n_clock = res.n_clock;
        bad.t0 = res.t0;
        bad.c_rot = res.c_rot;
        bad.x_hhl = res.x_hhl;
        std::swap(bad.x_hhl[0], bad.x_hhl[3]);
        bad.p_ancilla_1 = res.p_ancilla_1;
        bad.qpe_unitarity_err = 0.0;
        bad.crot_unitarity_err = 0.0;
        bad.uncomp_unitarity_err = 0.0;
        const auto rep = oracle_v8::verify_hhl_solution(prob, bad);
        check(!rep.passed && (!rep.fidelity_ok || !rep.residual_ok),
              "Adversarial: permuted/wrong HHL solution vector rejected");
    }

    {
        // Adversarial: wrong ancilla post-selection probability rejected
        const auto prob = oracle_v8::make_poisson_1d_problem(2, 2.5, 0);
        const auto res = v19::solve_hhl_exact(prob, 9, true);
        oracle_v8::HhlCandidate bad;
        bad.n_clock = res.n_clock;
        bad.t0 = res.t0;
        bad.c_rot = res.c_rot;
        bad.x_hhl = res.x_hhl;
        bad.p_ancilla_1 = res.p_ancilla_1 + 1e-6;
        bad.qpe_unitarity_err = 0.0;
        bad.crot_unitarity_err = 0.0;
        bad.uncomp_unitarity_err = 0.0;
        const auto rep = oracle_v8::verify_hhl_solution(prob, bad);
        check(!rep.passed && !rep.ancilla_prob_ok,
              "Adversarial: mismatched ancilla |1> post-selection probability rejected");
    }

    {
        // Adversarial: non-unitary QPE/uncomputation stage rejected
        const auto prob = oracle_v8::make_poisson_1d_problem(2, 2.5, 0);
        const auto res = v19::solve_hhl_exact(prob, 9, true);
        oracle_v8::HhlCandidate bad;
        bad.n_clock = res.n_clock;
        bad.t0 = res.t0;
        bad.c_rot = res.c_rot;
        bad.x_hhl = res.x_hhl;
        bad.p_ancilla_1 = res.p_ancilla_1;
        bad.qpe_unitarity_err = 1e-8;
        bad.crot_unitarity_err = 0.0;
        bad.uncomp_unitarity_err = 0.0;
        const auto rep = oracle_v8::verify_hhl_solution(prob, bad);
        check(!rep.passed && !rep.unitarity_ok,
              "Adversarial: non-unitary QPE stage (> 1e-12) rejected");
    }

    {
        // Adversarial: non-positive-definite (indefinite) matrix rejected
        oracle_v8::HhlProblem indef;
        indef.n_sys = 1;
        indef.A = {1.0, 0.0, 0.0, -2.0};
        indef.b = {1.0, 1.0};
        oracle_v8::HhlCandidate cand;
        cand.n_clock = 8;
        cand.t0 = 1.0;
        cand.c_rot = 0.2;
        cand.x_hhl = {oracle_v8::Complex(1.0, 0.0), oracle_v8::Complex(0.0, 0.0)};
        cand.p_ancilla_1 = 0.1;
        cand.qpe_unitarity_err = 0.0;
        cand.crot_unitarity_err = 0.0;
        cand.uncomp_unitarity_err = 0.0;
        const auto rep = oracle_v8::verify_hhl_solution(indef, cand);
        check(!rep.passed && !rep.spd_ok,
              "Adversarial: non-SPD indefinite matrix rejected");
    }

    {
        // Adversarial: NaN and unnormalized statevector rejected
        const auto prob = oracle_v8::make_poisson_1d_problem(1, 2.5, 0);
        const auto res = v19::solve_hhl_exact(prob, 9, true);
        oracle_v8::HhlCandidate bad_nan;
        bad_nan.n_clock = res.n_clock;
        bad_nan.t0 = res.t0;
        bad_nan.c_rot = res.c_rot;
        bad_nan.x_hhl = res.x_hhl;
        bad_nan.x_hhl[0] = oracle_v8::Complex(std::numeric_limits<double>::quiet_NaN(), 0.0);
        bad_nan.p_ancilla_1 = res.p_ancilla_1;
        bad_nan.qpe_unitarity_err = 0.0;
        bad_nan.crot_unitarity_err = 0.0;
        bad_nan.uncomp_unitarity_err = 0.0;

        oracle_v8::HhlCandidate bad_norm = bad_nan;
        bad_norm.x_hhl = {res.x_hhl[0] * 1.5, res.x_hhl[1] * 1.5};
        const auto r1 = oracle_v8::verify_hhl_solution(prob, bad_nan);
        const auto r2 = oracle_v8::verify_hhl_solution(prob, bad_norm);
        check(!r1.passed && !r1.all_finite && !r2.passed && !r2.norm_ok,
              "Adversarial: NaN and unnormalized HHL statevectors rejected");
    }

    // ------------------------------------------------------------------------
    // Part B: v20 Certified 2D Triangular Color-Code QEC Oracle Tests (10..18)
    // ------------------------------------------------------------------------

    {
        const auto m3 = v20::build_color_code(3);
        const auto rep = oracle_v8::verify_color_code_structure(m3.spec);
        check(rep.passed && rep.css_ortho_ok && rep.gf2_rank == 3 &&
                  rep.exact_distance == 3 && rep.coloring_ok,
              "Positive: [[7,1,3]] Steane color code CSS ortho, rank=3, exact d=3, 3-coloring");
    }

    {
        const auto m5 = v20::build_color_code(5);
        const auto rep = oracle_v8::verify_color_code_structure(m5.spec);
        check(rep.passed && rep.css_ortho_ok && rep.gf2_rank == 9 &&
                  rep.exact_distance == 5 && rep.coloring_ok,
              "Positive: [[19,1,5]] triangular color code CSS ortho, rank=9, exact d=5, 3-coloring");
    }

    {
        const auto m3 = v20::build_color_code(3);
        const auto rep = oracle_v8::verify_transversal_logic(m3.spec);
        check(rep.passed && rep.h_ok && rep.s_ok && rep.cnot_ok && rep.magic_t_ok &&
                  rep.max_fidelity_err < 1e-14,
              "Positive: [[7,1,3]] transversal H/S/CNOT & Magic-State |T> injection (F=1.0, <1e-14)");
    }

    {
        const auto m5 = v20::build_color_code(5);
        const auto rep = oracle_v8::verify_transversal_logic(m5.spec);
        check(rep.passed && rep.h_ok && rep.s_ok && rep.cnot_ok && rep.magic_t_ok &&
                  rep.max_fidelity_err < 1e-14,
              "Positive: [[19,1,5]] transversal H, bipartite S/S^dag & CNOT exact preservation");
    }

    {
        const auto m3 = v20::build_color_code(3);
        const auto m5 = v20::build_color_code(5);
        const auto d3 = oracle_v8::verify_color_code_decoder(m3.spec, m3.lut);
        const auto d5 = oracle_v8::verify_color_code_decoder(m5.spec, m5.lut);
        check(d3.passed && d3.total_tested_errors == 8 &&
                  d5.passed && d5.total_tested_errors == 191,
              "Positive: 100% exact syndrome recovery for all w<=1 ([[7,1,3]]) and w<=2 ([[19,1,5]])");
    }

    {
        const auto sw = v20::benchmark_color_code_sweep(200000, 0x20270800ULL);
        check(sw.all_passed && sw.threshold_monotonic_ok,
              "Positive: depolarizing sweep monotonic p_L(d=5) < p_L(d=3) < p_phys across [1e-3, 5e-2]");
    }

    {
        // Adversarial: broken CSS commutation (flip 1 bit in stabilizer) rejected
        auto m3 = v20::build_color_code(3);
        m3.spec.stabilizers[0] ^= 1u;
        const auto rep = oracle_v8::verify_color_code_structure(m3.spec);
        check(!rep.passed && !rep.css_ortho_ok,
              "Adversarial: non-commuting CSS stabilizer matrix rejected");
    }

    {
        // Adversarial: corrupted decoder LUT rejected
        auto m5 = v20::build_color_code(5);
        m5.lut[1] ^= 1u; // corrupt a weight-1 syndrome entry
        const auto rep = oracle_v8::verify_color_code_decoder(m5.spec, m5.lut);
        check(!rep.passed && rep.recovery_rate < 1.0,
              "Adversarial: corrupted [[19,1,5]] syndrome lookup table rejected");
    }

    {
        // Adversarial: non-monotonic threshold sweep (d=5 worse than d=3) rejected
        std::vector<oracle_v8::ThresholdSweepPoint> bad_pts = {
            {0.01, 0.002, 0.004, 1.0, 1.0}, // p_L(d=5) > p_L(d=3) -> violation!
            {0.02, 0.008, 0.003, 1.0, 1.0},
        };
        const auto rep = oracle_v8::verify_color_code_threshold_sweep(bad_pts);
        check(!rep.passed,
              "Adversarial: non-monotonic threshold curve (p_L(d=5) > p_L(d=3)) rejected");
    }

    std::printf("\n==================================================================\n");
    std::printf("v8 Oracle Test Summary: %d PASSED, %d FAILED (total %d)\n",
                g_passed, g_failed, g_passed + g_failed);
    std::printf("==================================================================\n");
    return (g_failed == 0) ? 0 : 1;
}

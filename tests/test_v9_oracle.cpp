// ============================================================================
// NorthStar-Quantum v9.0.0 — Frozen v9 Oracle Positive & Adversarial Tests (18)
// ============================================================================

#include "oracle/quantum_v9_oracle.hpp"
#include "solvers/v21_quantum_amplitude_estimation.hpp"
#include "solvers/v22_randomized_benchmarking.hpp"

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
    // Part A: v21 Certified Canonical & Iterative QAE Oracle Tests (1..9)
    // ------------------------------------------------------------------------

    {
        // 01. Positive: Sin^2(x) numerical quadrature (n=3, m=9) + IQAE
        const auto spec = oracle_v9::make_sin2_quadrature_problem(3);
        const auto res = v21::run_canonical_qae(spec, 9, true, 2e-3, 0x20270901ULL, true);
        check(res.oracle_passed && res.grover_unitarity_err < 1e-13 &&
                  res.eigenvalue_err < 1e-13 && res.qae_amplitude_err <= res.brassard_bound &&
                  res.iqae_err <= 2e-3,
              "Positive: v21 QAE + IQAE sin^2(x) quadrature (unitarity & eig < 1e-13, Brassard & IQAE OK)");
    }

    {
        // 02. Positive: European Call Option payoff (n=4, m=10) + IQAE
        const auto spec = oracle_v9::make_european_call_problem(4, 100.0, 100.0, 0.05, 0.20, 1.0);
        const auto res = v21::run_canonical_qae(spec, 10, true, 2e-3, 0x20270902ULL, true);
        check(res.oracle_passed && res.grover_unitarity_err < 1e-13 &&
                  res.eigenvalue_err < 1e-13 && res.qae_amplitude_err <= res.brassard_bound &&
                  res.iqae_err <= 2e-3,
              "Positive: v21 QAE + IQAE European Call Option (n=4, m=10, unitarity & eig < 1e-13)");
    }

    {
        // 03. Positive: Certified Heisenberg quadratic scaling sweep (slope ~ -1.0 vs -0.5, >= 10x)
        const auto spec = oracle_v9::make_sin2_quadrature_problem(3);
        const auto sw = v21::run_heisenberg_scaling_sweep(spec, {4, 5, 6, 7, 8, 9, 10, 11});
        check(sw.oracle_passed && sw.qae_slope <= -0.80 && sw.qae_slope >= -1.25 &&
                  sw.classical_slope <= -0.35 && sw.classical_slope >= -0.65 &&
                  sw.max_error_reduction >= 10.0,
              "Positive: v21 Heisenberg quadratic scaling (slope ~ -1.0 vs -0.5, >= 10x reduction)");
    }

    {
        // 04. Positive: OpenMP 16-payoff QAE batch verified bit-consistent with scalar
        const auto bat = v21::benchmark_qae_batch_64(3, 8, 16);
        check(bat.all_passed && bat.passed_count == 16 &&
                  bat.max_unitarity_err < 1e-13 && bat.max_eigenvalue_err < 1e-13,
              "Positive: v21 OpenMP 16-payoff QAE batch all verified by frozen oracle");
    }

    {
        // 05. Adversarial: Non-unitary Grover operator Q rejected
        const auto spec = oracle_v9::make_sin2_quadrature_problem(3);
        auto Q = v21::build_solver_grover_Q(spec);
        Q[0] += oracle_v9::Complex{1e-6, 0.0};
        oracle_v9::QaeCandidate bad;
        bad.m_eval_qubits = 8;
        bad.M_oracle_calls = 256;
        bad.a_est = spec.exact_amplitude;
        bad.theta_est = spec.exact_theta;
        bad.qpe_prob_sum = 1.0;
        bad.grover_Q = Q;
        const auto rep = oracle_v9::verify_qae_estimate(spec, bad);
        check(!rep.passed && !rep.unitarity_ok,
              "Adversarial: non-unitary Grover operator Q rejected");
    }

    {
        // 06. Adversarial: Unitary but wrong-eigenvalue Q (identity matrix) rejected
        const auto spec = oracle_v9::make_sin2_quadrature_problem(3);
        const int D = 2 * (1 << spec.n_index_qubits);
        std::vector<oracle_v9::Complex> Imat(static_cast<size_t>(D) * D, oracle_v9::Complex{0.0, 0.0});
        for (int i = 0; i < D; ++i) Imat[static_cast<size_t>(i) * D + i] = oracle_v9::Complex{1.0, 0.0};
        oracle_v9::QaeCandidate bad;
        bad.m_eval_qubits = 8;
        bad.M_oracle_calls = 256;
        bad.a_est = spec.exact_amplitude;
        bad.theta_est = spec.exact_theta;
        bad.qpe_prob_sum = 1.0;
        bad.grover_Q = Imat;
        const auto rep = oracle_v9::verify_qae_estimate(spec, bad);
        check(!rep.passed && rep.unitarity_ok && !rep.eigenvalue_ok,
              "Adversarial: unitary identity matrix with wrong eigenvalues rejected");
    }

    {
        // 07. Adversarial: Amplitude estimate violating Brassard bound rejected
        const auto spec = oracle_v9::make_sin2_quadrature_problem(3);
        oracle_v9::QaeCandidate bad;
        bad.m_eval_qubits = 9;
        bad.M_oracle_calls = 512;
        bad.a_est = spec.exact_amplitude + 0.05; // far exceeds pi/512 + pi^2/512^2 ~ 0.0062
        bad.theta_est = std::asin(std::sqrt(bad.a_est));
        bad.qpe_prob_sum = 1.0;
        bad.grover_Q = v21::build_solver_grover_Q(spec);
        const auto rep = oracle_v9::verify_qae_estimate(spec, bad);
        check(!rep.passed && !rep.qae_bound_ok,
              "Adversarial: amplitude estimate violating Brassard bound rejected");
    }

    {
        // 08. Adversarial: Classical-like O(1/sqrt(M)) scaling rejected by Heisenberg verifier
        std::vector<oracle_v9::QaeScalingPoint> fake_pts;
        for (int m : {4, 5, 6, 7, 8, 9, 10}) {
            const int M = 1 << m;
            const double err = 0.45 / std::sqrt(static_cast<double>(M));
            fake_pts.push_back({M, err, err});
        }
        const auto rep = oracle_v9::verify_heisenberg_scaling(fake_pts);
        check(!rep.passed && !rep.qae_slope_ok && !rep.reduction_ok,
              "Adversarial: classical O(1/sqrt(M)) scaling rejected by Heisenberg oracle");
    }

    {
        // 09. Adversarial: NaN amplitude estimate rejected
        const auto spec = oracle_v9::make_sin2_quadrature_problem(3);
        oracle_v9::QaeCandidate bad;
        bad.m_eval_qubits = 8;
        bad.M_oracle_calls = 256;
        bad.a_est = std::numeric_limits<double>::quiet_NaN();
        bad.theta_est = spec.exact_theta;
        bad.qpe_prob_sum = 1.0;
        bad.grover_Q = v21::build_solver_grover_Q(spec);
        const auto rep = oracle_v9::verify_qae_estimate(spec, bad);
        check(!rep.passed,
              "Adversarial: NaN QAE amplitude estimate rejected");
    }

    // ------------------------------------------------------------------------
    // Part B: v22 Certified Clifford RB + PTM/Choi CPTP Oracle Tests (10..18)
    // ------------------------------------------------------------------------

    {
        // 10. Positive: Exact 24-element 1-qubit Clifford group closure & Pauli conjugation
        const auto c1 = v22::generate_clifford_1q_group();
        const auto rep = oracle_v9::verify_clifford_1q_group(c1);
        check(rep.passed && rep.group_size == 24 && rep.max_unitarity_err < 1e-13 &&
                  rep.closure_ok && rep.pauli_conjugation_ok,
              "Positive: v22 exact 1-qubit Clifford group |C_1|=24 closure & Pauli conjugation");
    }

    {
        // 11. Positive: 1-Qubit composite noise RB (depol + amp-damping + over-rotation)
        const auto res = v22::run_clifford_rb(1, 0.02, 0.01, 0.04, 256, 0x20270911ULL);
        check(res.oracle_passed && res.avg_fidelity_err < 5e-3 &&
                  res.choi_min_eigenvalue >= -1e-12 && res.choi_tp_err < 1e-13,
              "Positive: v22 1-qubit Clifford RB matches exact F_avg (< 5e-3) & CPTP Choi");
    }

    {
        // 12. Positive: 2-Qubit entangling Clifford RB (uniform C_2, 11,520 elements)
        const auto res = v22::run_clifford_rb(2, 0.025, 0.008, 0.03, 256, 0x20270912ULL);
        check(res.oracle_passed && res.avg_fidelity_err < 5e-3 &&
                  res.choi_min_eigenvalue >= -1e-12 && res.choi_tp_err < 1e-13,
              "Positive: v22 2-qubit Clifford RB matches exact F_avg (< 5e-3) & CPTP Choi");
    }

    {
        // 13. Positive: OpenMP 16-noise-point 2-qubit RB sweep verified by frozen oracle
        const auto sw = v22::benchmark_rb_sweep_64(2, 128, 16);
        check(sw.all_passed && sw.passed_count == 16 && sw.max_fidelity_err < 5e-3 &&
                  sw.min_choi_eigenvalue >= -1e-12 && sw.max_tp_err < 1e-13,
              "Positive: v22 OpenMP 16-point 2Q RB sweep all verified by frozen oracle");
    }

    {
        // 14. Adversarial: Truncated 1-qubit Clifford group (23 elements) rejected
        auto c1 = v22::generate_clifford_1q_group();
        c1.pop_back();
        const auto rep = oracle_v9::verify_clifford_1q_group(c1);
        check(!rep.passed && rep.group_size == 23,
              "Adversarial: incomplete 23-element Clifford group rejected");
    }

    {
        // 15. Adversarial: Non-Clifford T gate injected into C_1 rejected
        auto c1 = v22::generate_clifford_1q_group();
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        c1[23] = {oracle_v9::Complex{1.0, 0.0}, oracle_v9::Complex{0.0, 0.0},
                  oracle_v9::Complex{0.0, 0.0}, oracle_v9::Complex{inv_s2, inv_s2}}; // T gate
        const auto rep = oracle_v9::verify_clifford_1q_group(c1);
        check(!rep.passed && (!rep.closure_ok || !rep.pauli_conjugation_ok),
              "Adversarial: non-Clifford T gate injected into C_1 rejected");
    }

    {
        // 16. Adversarial: Non-CP map (transpose map R = diag(1, 1, -1, 1), lambda_min = -0.5) rejected
        const std::vector<double> ptm_transpose = {
            1.0, 0.0,  0.0, 0.0,
            0.0, 1.0,  0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            0.0, 0.0,  0.0, 1.0
        };
        const auto rep = oracle_v9::verify_ptm_choi_cptp(1, ptm_transpose);
        check(!rep.passed && rep.tp_ok && !rep.cp_ok && rep.min_eigenvalue < -0.4,
              "Adversarial: non-CP transpose map (lambda_min = -0.5) rejected by Choi oracle");
    }

    {
        // 17. Adversarial: Non-TP map (R_{0,3} = 0.1) rejected by Choi partial-trace check
        auto ptm = v22::build_1q_noise_ptm(0.02, 0.01, 0.0);
        ptm[3] = 0.10; // violates trace preservation R_{0,b} = delta_{0,b}
        const auto rep = oracle_v9::verify_ptm_choi_cptp(1, ptm);
        check(!rep.passed && !rep.tp_ok && rep.trace_preservation_err > 1e-2,
              "Adversarial: trace-violating PTM rejected by Choi Tr_2(Lambda)=I/d check");
    }

    {
        // 18. Adversarial: Biased RB fidelity fit (off by 0.02 > 5e-3) rejected
        const auto res = v22::run_clifford_rb(1, 0.02, 0.01, 0.04, 256, 0x20270918ULL);
        oracle_v9::RbCandidate bad;
        bad.n_qubits = 1;
        bad.ptm = v22::build_1q_noise_ptm(0.02, 0.01, 0.04);
        bad.seq_lengths = res.seq_lengths;
        bad.survival_probs = res.survival_probs;
        bad.fit_A = res.fit_A;
        bad.fit_B = res.fit_B;
        bad.fit_p = res.fit_p - 0.04; // shifts F_avg by -0.02 > 5e-3
        bad.fit_avg_fidelity = 0.5 * bad.fit_p + 0.5;
        const auto rep = oracle_v9::verify_rb_experiment(bad);
        check(!rep.passed && !rep.fidelity_match_ok,
              "Adversarial: biased RB decay rate & F_avg mismatch (> 5e-3) rejected");
    }

    std::printf("\nFrozen v9 Oracle Test Suite: %d/%d PASSED.\n", g_passed, g_passed + g_failed);
    return (g_failed == 0) ? 0 : 1;
}

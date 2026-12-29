// ============================================================================
// NorthStar-Quantum v4.0.0 — 18 Positive & Adversarial Frozen v4 Oracle Tests
// ============================================================================

#include "oracle/quantum_v4_oracle.hpp"
#include "solvers/v10_qml_param_shift.hpp"
#include "solvers/v11_clifford_t_synth.hpp"
#include "solvers/v12_lindblad_rk4.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_failed;
        std::printf("[FAIL] %s\n", name);
    }
}

} // namespace

int main() {
    using namespace ns_quantum;

    // ------------------------------------------------------------------------
    // Part A: v10 QML Parameter-Shift Exact Gradient & VQC (6 tests)
    // ------------------------------------------------------------------------
    {
        const int n_layers = 3;
        const int n_params = 2 * 6 * n_layers;
        std::vector<double> params(static_cast<std::size_t>(n_params));
        for (int i = 0; i < n_params; ++i) {
            params[static_cast<std::size_t>(i)] = 0.31 * std::sin(1.7 * static_cast<double>(i) + 0.5);
        }

        double f_avx = 0.0;
        std::vector<double> g_avx;
        v10::eval_single_sample_grad_avx2(n_layers, 0.37, -0.62, params, f_avx, g_avx);
        const auto rep = oracle_v4::verify_param_shift_gradient(6, n_layers, 0.37, -0.62, params, f_avx, g_avx);
        std::printf("  [v10 grad] err_ana=%.2e err_ps=%.2e err_fd4=%.2e\n",
                    rep.max_err_vs_analytical, rep.max_err_vs_param_shift, rep.max_err_vs_fd4);
        check(rep.passed && rep.max_err_vs_analytical < 1e-12 && rep.max_err_vs_param_shift < 1e-12,
              "T01: v10 exact parameter-shift gradient matches analytical & FD4 (<1e-12)");

        // Test 2: AVX2+OMP batch gradient vs scalar sequential batch gradient
        const auto ds = v10::make_nonlinear_parity_dataset(16, 123ULL);
        std::vector<double> g_sc, g_par;
        const double l_sc = v10::eval_batch_loss_and_grad_scalar(n_layers, ds, params, g_sc);
        const double l_par = v10::eval_batch_loss_and_grad_avx2_omp(n_layers, ds, params, g_par);
        double max_d = std::abs(l_sc - l_par);
        for (std::size_t i = 0; i < g_sc.size(); ++i) {
            max_d = std::max(max_d, std::abs(g_sc[i] - g_par[i]));
        }
        check(max_d < 1e-12, "T02: v10 AVX2+OMP batched gradient matches scalar baseline (<1e-12)");

        // Test 3: 6-qubit VQC training convergence >= 95% on nonlinear parity benchmark
        const auto tr = v10::run_qml_param_shift_classifier(3, 64, 64, 35, 42ULL);
        std::printf("  [v10 train] loss %.4f -> %.4f | train_acc=%.1f%% test_acc=%.1f%% | %.1f ms\n",
                    tr.initial_loss, tr.final_loss, 100.0 * tr.train_accuracy,
                    100.0 * tr.test_accuracy, tr.elapsed_ms);
        check(tr.oracle_passed && tr.train_accuracy >= 0.95 && tr.test_accuracy >= 0.95,
              "T03: v10 6-qubit VQC converges >=95% train & test accuracy on nonlinear parity");

        // Test 4 (Adversarial): Perturbed gradient rejected
        auto g_bad = g_avx;
        g_bad[7] += 1e-9;
        const auto rep_bad = oracle_v4::verify_param_shift_gradient(6, n_layers, 0.37, -0.62, params, f_avx, g_bad);
        check(!rep_bad.passed, "T04 [ADV]: v10 oracle rejects 1e-9 perturbed gradient");

        // Test 5 (Adversarial): NaN gradient rejected
        auto g_nan = g_avx;
        g_nan[3] = std::numeric_limits<double>::quiet_NaN();
        const auto rep_nan = oracle_v4::verify_param_shift_gradient(6, n_layers, 0.37, -0.62, params, f_avx, g_nan);
        check(!rep_nan.passed, "T05 [ADV]: v10 oracle rejects NaN gradient");

        // Test 6 (Adversarial): Mismatched gradient dimension rejected
        auto g_short = g_avx;
        g_short.pop_back();
        const auto rep_short = oracle_v4::verify_param_shift_gradient(6, n_layers, 0.37, -0.62, params, f_avx, g_short);
        check(!rep_short.passed, "T06 [ADV]: v10 oracle rejects wrong-length gradient vector");
    }

    // ------------------------------------------------------------------------
    // Part B: v11 Clifford+T Fault-Tolerant Synthesis (6 tests)
    // ------------------------------------------------------------------------
    {
        // Test 7: Rz(pi/7) exact synthesis
        const auto r_pi7 = v11::synthesize_rz(oracle_v4::kPi / 7.0, 1e-6);
        std::printf("  [v11 pi/7] T=%d total=%d err=%.2e u_err=%.2e %.2f ms\n",
                    r_pi7.opt_t_count, r_pi7.opt_total_gates, r_pi7.spectral_err,
                    r_pi7.unitarity_err, r_pi7.elapsed_ms);
        check(r_pi7.oracle_passed && r_pi7.spectral_err < 1e-5 && r_pi7.unitarity_err < 1e-14,
              "T07: v11 Ross-Selinger synthesis of Rz(pi/7) (<1e-5 spectral, <1e-14 unitarity)");

        // Test 8: All 5 canonical target angles
        const double angles[5] = {
            oracle_v4::kPi / 7.0,
            oracle_v4::kPi / 12.0,
            1.0,
            std::sqrt(2.0),
            0.123456
        };
        bool all_ok = true;
        for (double th : angles) {
            const auto sr = v11::synthesize_rz(th, 1e-6);
            std::printf("  [v11 th=%.6f] T=%d->%d err=%.2e u_err=%.2e %.2f ms\n",
                        th, sr.raw_t_count, sr.opt_t_count, sr.spectral_err,
                        sr.unitarity_err, sr.elapsed_ms);
            if (!sr.oracle_passed || sr.spectral_err >= 1e-5 || sr.unitarity_err >= 1e-14) {
                all_ok = false;
            }
        }
        check(all_ok, "T08: v11 synthesizes all 5 target angles {pi/7, pi/12, 1.0, sqrt(2), 0.123456}");

        // Test 9: Peephole T-cancellation preserves exact unitary and reduces redundant gates
        const std::string dirty = "TTTTTTTTHHTSTSTTHSSHT" + r_pi7.opt_gates + "HHSSSSSSSS";
        const std::string clean = v11::optimize_clifford_t(dirty);
        oracle_v4::Mat2x2 u_dirty{}, u_clean{};
        int t_dirty = 0, t_clean = 0;
        const bool ok1 = oracle_v4::eval_clifford_t_sequence(dirty, u_dirty, t_dirty);
        const bool ok2 = oracle_v4::eval_clifford_t_sequence(clean, u_clean, t_clean);
        const double dist = oracle_v4::mat2_phase_invariant_spectral_distance(u_dirty, u_clean);
        check(ok1 && ok2 && dist < 1e-14 && t_clean < t_dirty && clean.size() < dirty.size(),
              "T09: v11 algebraic peephole optimizer cancels T^8/H^2/TT/THSSHT exactly (<1e-14)");

        // Test 10 (Adversarial): Invalid gate alphabet rejected
        const auto bad_alpha = oracle_v4::verify_clifford_t_synthesis("HSTX", oracle_v4::kPi / 7.0);
        check(!bad_alpha.passed && !bad_alpha.valid_alphabet,
              "T10 [ADV]: v11 oracle rejects non-{H,S,T} gate symbol");

        // Test 11 (Adversarial): Wrong target angle rejected
        const auto bad_ang = oracle_v4::verify_clifford_t_synthesis(r_pi7.opt_gates, oracle_v4::kPi / 7.0 + 0.05);
        check(!bad_ang.passed && bad_ang.spectral_err > 1e-2,
              "T11 [ADV]: v11 oracle rejects sequence checked against wrong angle");

        // Test 12 (Adversarial): Corrupted sequence (dropped gate) rejected
        std::string trunc = r_pi7.opt_gates;
        if (trunc.size() > 2) trunc.erase(trunc.size() / 2, 1);
        const auto bad_trunc = oracle_v4::verify_clifford_t_synthesis(trunc, oracle_v4::kPi / 7.0);
        check(!bad_trunc.passed, "T12 [ADV]: v11 oracle rejects corrupted/truncated gate sequence");
    }

    // ------------------------------------------------------------------------
    // Part C: v12 Open-System Lindblad Master Equation RK4 (6 tests)
    // ------------------------------------------------------------------------
    {
        // Test 13: Single-qubit exact analytical T1/T2 match (< 1e-11) & invariants (< 1e-14)
        const auto r1 = v12::run_lindblad_t1_t2_1q(1.2, 0.35, 0.25, 2.0, 400);
        std::printf("  [v12 1q T1/T2] linf_exact=%.2e tr=%.2e herm=%.2e min_eig=%.2e\n",
                    r1.linf_vs_exact, r1.trace_err, r1.hermiticity_err, r1.min_eigenvalue);
        check(r1.oracle_passed && r1.linf_vs_exact < 1e-11 &&
              r1.trace_err < 1e-14 && r1.hermiticity_err < 1e-14 && r1.min_eigenvalue >= -1e-14,
              "T13: v12 1-qubit T1/T2 RK4 matches exact analytical Bloch evolution (<1e-11)");

        // Test 14: 2q Bell, 3q GHZ super-decoherence, 4q damped Rabi
        const auto r2 = v12::run_lindblad_multiqubit("2q_Bell", 2, 0.8, 0.0, 0.3, 0.15, 0.20, 1.0, 200, true);
        // Pure dephasing on 3-qubit GHZ: off-diagonal |000><111| decays as 0.5 * exp(-3 * gamma_phi * t)
        const auto r3 = v12::run_lindblad_multiqubit("3q_GHZ_Dephasing", 3, 0.0, 0.0, 0.0, 0.0, 0.25, 1.2, 240, true);
        const double expected_ghz_coh = 0.5 * std::exp(-3.0 * 0.25 * 1.2);
        const double ghz_coh_err = std::abs(r3.final_rho[7].real() - expected_ghz_coh);
        const auto r4 = v12::run_lindblad_multiqubit("4q_Damped_Rabi", 4, 0.5, 0.9, 0.4, 0.12, 0.10, 0.8, 160, false);
        std::printf("  [v12 multi-q] 2q_ok=%d 3q_ghz_coh_err=%.2e 4q_speedup=%.2fx 4q_linf=%.2e\n",
                    r2.oracle_passed ? 1 : 0, ghz_coh_err, r4.speedup, r4.linf_vs_scalar);
        check(r2.oracle_passed && r3.oracle_passed && r4.oracle_passed && ghz_coh_err < 1e-11,
              "T14: v12 2q Bell, 3q GHZ super-decoherence (<1e-11), and 4q damped Rabi pass oracle");

        // Test 15 (Adversarial): Non-unit trace rejected
        auto bad_tr = r1.final_rho;
        bad_tr[0] += oracle_v4::Complex(1e-10, 0.0);
        check(!oracle_v4::verify_lindblad_state(bad_tr, 2).passed,
              "T15 [ADV]: v12 oracle rejects non-unit trace density matrix");

        // Test 16 (Adversarial): Non-Hermitian density matrix rejected
        auto bad_herm = r1.final_rho;
        bad_herm[1] += oracle_v4::Complex(0.0, 1e-10);
        check(!oracle_v4::verify_lindblad_state(bad_herm, 2).passed,
              "T16 [ADV]: v12 oracle rejects non-Hermitian density matrix");

        // Test 17 (Adversarial): Non-PSD density matrix (negative eigenvalue, Tr=1, Hermitian) rejected
        const std::vector<oracle_v4::Complex> bad_psd = {
            oracle_v4::Complex(1.0 + 1e-6, 0.0), oracle_v4::Complex(0.0, 0.0),
            oracle_v4::Complex(0.0, 0.0), oracle_v4::Complex(-1e-6, 0.0)
        };
        const auto psd_rep = oracle_v4::verify_lindblad_state(bad_psd, 2);
        check(!psd_rep.passed && psd_rep.min_eigenvalue < -5e-7,
              "T17 [ADV]: v12 oracle rejects negative-eigenvalue (non-PSD) density matrix");

        // Test 18 (Adversarial): Wrong T1/T2 evolution rejected even if valid density matrix
        const std::vector<oracle_v4::Complex> psi0 = {
            oracle_v4::Complex(std::cos(0.9), 0.0),
            std::exp(oracle_v4::Complex(0.0, 0.4)) * std::sin(0.9)
        };
        const auto rho0_aos = v12::make_pure_state_rho(psi0).to_aos();
        const auto bad_t1 = v12::run_lindblad_t1_t2_1q(1.2, 0.36, 0.25, 2.0, 400);
        const auto rep_wrong_t1 = oracle_v4::verify_lindblad_t1_t2(
            bad_t1.final_rho, rho0_aos, 1.2, 0.35, 0.25, 2.0);
        check(!rep_wrong_t1.passed,
              "T18 [ADV]: v12 oracle rejects wrong T1 relaxation dynamics");
    }

    std::printf("\nFrozen v4 Oracle Test Suite: %d/%d PASSED.\n", g_passed, g_passed + g_failed);
    return (g_failed == 0) ? 0 : 1;
}

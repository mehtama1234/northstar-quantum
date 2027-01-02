// ============================================================================
// NorthStar-Quantum v7.0.0 — Frozen v7 Oracle Positive & Adversarial Tests (18)
// ============================================================================

#include "oracle/quantum_v7_oracle.hpp"
#include "solvers/v17_qsp_qsvt.hpp"
#include "solvers/v18_quantum_gibbs_tfd.hpp"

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
    // Part A: QSP / QSVT Oracle Tests (1..9)
    // ------------------------------------------------------------------------

    {
        const auto res = v17::synthesize_qsp_phases(
            oracle_v7::QspTarget::JacobiAngerCos, 2.0, 20, 1e-6);
        check(res.oracle_passed && res.max_approx_err < 1e-8 &&
                  res.max_unitarity_err < 1e-13 && res.max_pq_err < 1e-13 &&
                  res.max_parity_err < 1e-12,
              "Positive: QSP Jacobi-Anger cos(2x) (< 1e-8 approx, < 1e-13 SU(2) unitarity)");
    }

    {
        const auto res = v17::synthesize_qsp_phases(
            oracle_v7::QspTarget::JacobiAngerCos, 4.0, 26, 1e-6);
        check(res.oracle_passed && res.max_approx_err < 1e-8 &&
                  res.max_unitarity_err < 1e-13 && res.max_pq_err < 1e-13,
              "Positive: QSP Jacobi-Anger cos(4x) (< 1e-8 approx, < 1e-13 SU(2) unitarity)");
    }

    {
        const auto res = v17::synthesize_qsp_phases(
            oracle_v7::QspTarget::MatrixInversion, 3.0, 45, 1e-6);
        check(res.oracle_passed && res.max_approx_err < 1e-6 &&
                  res.max_unitarity_err < 1e-13 && res.max_pq_err < 1e-13 &&
                  res.max_parity_err < 1e-12,
              "Positive: QSVT matrix inversion 1/(2*kappa*x) kappa=3 (< 1e-6 on [-1,-1/3]U[1/3,1])");
    }

    {
        const auto res = v17::synthesize_qsp_phases(
            oracle_v7::QspTarget::SignFilter, 6.0, 31, 1e-4);
        check(res.oracle_passed && res.max_approx_err < 1e-4 &&
                  res.max_unitarity_err < 1e-13 && res.max_parity_err < 1e-12,
              "Positive: QSP sign/threshold filter 0.9*erf(6x) (< 1e-4 approx, odd parity)");
    }

    {
        const auto res = v17::synthesize_qsp_phases(
            oracle_v7::QspTarget::JacobiAngerCos, 4.0, 26, 1e-6);
        const auto bench = v17::benchmark_qsp_batch(res.phases, 4096, 1);
        check(res.oracle_passed && bench.max_diff_scalar_avx2 < 1e-13 &&
                  bench.max_unitarity_err < 1e-13,
              "Positive: AVX2+OpenMP batched QSP evaluation matches scalar (< 1e-13)");
    }

    {
        const auto res = v17::synthesize_qsp_phases(
            oracle_v7::QspTarget::JacobiAngerCos, 2.0, 20, 1e-6);
        auto bad_phases = res.phases;
        bad_phases[bad_phases.size() / 2] += 0.35; // perturb middle phase
        const oracle_v7::QspTaskSpec spec{oracle_v7::QspTarget::JacobiAngerCos, 2.0, 1e-6, 129};
        const auto rep = oracle_v7::verify_qsp_sequence(spec, bad_phases);
        check(!rep.passed && !rep.approx_ok,
              "Adversarial: perturbed QSP phase angles rejected (high approximation error)");
    }

    {
        // Wrong degree parity (odd degree for even target cos(2x))
        std::vector<double> odd_phases(20, 0.1); // degree 19 (odd) for even target
        const oracle_v7::QspTaskSpec spec{oracle_v7::QspTarget::JacobiAngerCos, 2.0, 1e-6, 129};
        const auto rep = oracle_v7::verify_qsp_sequence(spec, odd_phases);
        check(!rep.passed && !rep.parity_ok,
              "Adversarial: wrong polynomial parity QSP sequence rejected");
    }

    {
        // Inject non-unitary 2x2 matrices directly into verify_qsp_unitary_grid
        const oracle_v7::QspTaskSpec spec{oracle_v7::QspTarget::JacobiAngerCos, 2.0, 1e-6, 65};
        std::vector<double> xs;
        std::vector<oracle_v7::Mat2c> mats;
        for (int i = 0; i < 65; ++i) {
            const double x = -1.0 + 2.0 * i / 64.0;
            xs.push_back(x);
            const double fx = std::cos(2.0 * x);
            // Fake matrix whose Re(U00) == cos(2x) but is NOT unitary!
            mats.push_back(oracle_v7::Mat2c{
                std::complex<double>(fx, 0.0), std::complex<double>(0.0, 0.0),
                std::complex<double>(0.0, 0.0), std::complex<double>(fx, 0.0)
            });
        }
        const auto rep = oracle_v7::verify_qsp_unitary_grid(spec, 20, xs, mats);
        check(!rep.passed && !rep.unitarity_ok,
              "Adversarial: non-unitary 2x2 QSP sequence rejected");
    }

    {
        const oracle_v7::QspTaskSpec spec{oracle_v7::QspTarget::JacobiAngerCos, 2.0, 1e-6, 65};
        std::vector<double> empty_phases;
        std::vector<double> nan_phases(21, 0.0);
        nan_phases[3] = std::numeric_limits<double>::quiet_NaN();
        const auto r1 = oracle_v7::verify_qsp_sequence(spec, empty_phases);
        const auto r2 = oracle_v7::verify_qsp_sequence(spec, nan_phases);
        check(!r1.passed && !r2.passed && !r2.all_finite,
              "Adversarial: empty and NaN QSP phase vectors rejected");
    }

    // ------------------------------------------------------------------------
    // Part B: Quantum Gibbs State & TFD Thermalizer Oracle Tests (10..18)
    // ------------------------------------------------------------------------

    {
        bool ok = true;
        const oracle_v7::SpinChainSpec spec{oracle_v7::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, false};
        for (double beta : {0.5, 1.0, 2.0, 4.0}) {
            const auto res = v18::run_gibbs_thermalizer(spec, beta, true, true);
            if (!res.oracle_passed || res.frobenius_err >= 1e-12 ||
                res.free_energy_err >= 1e-12 || res.tfd_partial_trace_err >= 1e-12) {
                ok = false;
            }
        }
        check(ok,
              "Positive: Heisenberg XXX n=4 Gibbs & TFD across beta={0.5,1,2,4} (< 1e-12 Frob)");
    }

    {
        bool ok = true;
        const oracle_v7::SpinChainSpec spec{oracle_v7::SpinModel::HeisenbergXXX, 6, 1.0, 0.0, false};
        for (double beta : {1.0, 2.0}) {
            const auto res = v18::run_gibbs_thermalizer(spec, beta, true, true);
            if (!res.oracle_passed || res.frobenius_err >= 1e-12 ||
                res.tfd_partial_trace_err >= 1e-12) {
                ok = false;
            }
        }
        check(ok,
              "Positive: Heisenberg XXX n=6 Gibbs & TFD purification (< 1e-12 Frob)");
    }

    {
        bool ok = true;
        for (int n : {4, 6}) {
            const oracle_v7::SpinChainSpec spec{oracle_v7::SpinModel::TFIM, n, 1.0, 0.8, false};
            const auto sc = v18::run_gibbs_thermalizer(spec, 1.5, false, true);
            const auto avx = v18::run_gibbs_thermalizer(spec, 1.5, true, true);
            if (!sc.oracle_passed || !avx.oracle_passed ||
                avx.frobenius_err >= 1e-12 ||
                std::abs(sc.free_energy - avx.free_energy) >= 1e-13) {
                ok = false;
            }
        }
        check(ok,
              "Positive: 1D TFIM n=4,6 Gibbs & TFD passes oracle & AVX2 == scalar (< 1e-13)");
    }

    {
        bool ok = true;
        for (auto model : {oracle_v7::SpinModel::HeisenbergXXX, oracle_v7::SpinModel::TFIM}) {
            const double h = (model == oracle_v7::SpinModel::TFIM) ? 0.8 : 0.0;
            const oracle_v7::SpinChainSpec spec{model, 8, 1.0, h, false};
            const auto res = v18::run_gibbs_thermalizer(spec, 1.0, true, false);
            if (!res.oracle_passed || res.free_energy_err >= 1e-10 || res.specific_heat <= 0.0) {
                ok = false;
            }
        }
        check(ok,
              "Positive: n=8 Chebyshev thermal expectations match 256x256 ED (< 1e-10, C_v > 0)");
    }

    {
        // Maximally mixed state I/D at beta=2.0 is NOT thermal: obeys F(I/D) >= F(rho_exact)
        // but fails free_energy_match and density_match.
        const oracle_v7::SpinChainSpec spec{oracle_v7::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, false};
        const int dim = 16;
        std::vector<double> rho_mixed(static_cast<std::size_t>(dim * dim), 0.0);
        for (int i = 0; i < dim; ++i) {
            rho_mixed[static_cast<std::size_t>(i * dim + i)] = 1.0 / dim;
        }
        const auto ref = oracle_v7::exact_thermal_reference(spec, 2.0, false);
        const auto rep = oracle_v7::verify_gibbs_state(
            spec, 2.0, rho_mixed, ref.free_energy, ref.entropy, ref.specific_heat);
        check(!rep.passed && rep.free_energy_bound_ok && !rep.density_match_ok &&
                  !rep.free_energy_match_ok,
              "Adversarial: non-thermal maximally mixed state rejected (obeys F >= F_exact)");
    }

    {
        // Negative eigenvalue density matrix (trace 1, Hermitian, but non-PSD)
        const oracle_v7::SpinChainSpec spec{oracle_v7::SpinModel::TFIM, 4, 1.0, 0.8, false};
        const auto res = v18::run_gibbs_thermalizer(spec, 1.0, true, true);
        auto bad_rho = res.rho_beta;
        const int dim = 16;
        bad_rho[0] -= 0.25;
        bad_rho[1 * dim + 1] += 0.25; // keeps trace == 1, creates negative eigenvalue
        const auto rep = oracle_v7::verify_gibbs_state(
            spec, 1.0, bad_rho, res.free_energy, res.entropy, res.specific_heat);
        check(!rep.passed && !rep.psd_ok && rep.min_eigenvalue < -1e-6,
              "Adversarial: non-PSD density matrix with negative eigenvalue rejected");
    }

    {
        const oracle_v7::SpinChainSpec spec{oracle_v7::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, false};
        const auto res = v18::run_gibbs_thermalizer(spec, 1.0, true, true);
        auto bad_trace = res.rho_beta;
        bad_trace[0] += 0.05;
        auto bad_herm = res.rho_beta;
        bad_herm[1] += 0.05; // breaks symmetry rho[0,1] != rho[1,0]
        const auto r_tr = oracle_v7::verify_gibbs_state(
            spec, 1.0, bad_trace, res.free_energy, res.entropy, res.specific_heat);
        const auto r_hm = oracle_v7::verify_gibbs_state(
            spec, 1.0, bad_herm, res.free_energy, res.entropy, res.specific_heat);
        check(!r_tr.passed && !r_tr.trace_ok && !r_hm.passed && !r_hm.hermitian_ok,
              "Adversarial: non-unit-trace and non-Hermitian density matrices rejected");
    }

    {
        const oracle_v7::SpinChainSpec spec{oracle_v7::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, false};
        const auto res = v18::run_gibbs_thermalizer(spec, 1.0, true, true);
        const auto r_f = oracle_v7::verify_gibbs_state(
            spec, 1.0, res.rho_beta, res.free_energy - 0.1, res.entropy, res.specific_heat);
        const auto r_cv = oracle_v7::verify_gibbs_state(
            spec, 1.0, res.rho_beta, res.free_energy, res.entropy, -0.5);
        check(!r_f.passed && !r_f.free_energy_match_ok &&
                  !r_cv.passed && !r_cv.specific_heat_ok,
              "Adversarial: wrong Helmholtz free energy and negative specific heat rejected");
    }

    {
        const oracle_v7::SpinChainSpec spec{oracle_v7::SpinModel::TFIM, 4, 1.0, 0.8, false};
        const auto res = v18::run_gibbs_thermalizer(spec, 1.0, true, true);
        auto bad_tfd = res.tfd_state;
        bad_tfd[0] += 0.2;
        auto nan_rho = res.rho_beta;
        nan_rho[3] = std::numeric_limits<double>::quiet_NaN();
        const auto r_tfd = oracle_v7::verify_tfd_purification(spec, 1.0, bad_tfd);
        const auto r_nan = oracle_v7::verify_gibbs_state(
            spec, 1.0, nan_rho, res.free_energy, res.entropy, res.specific_heat);
        check(!r_tfd.passed && !r_nan.passed && !r_nan.all_finite,
              "Adversarial: corrupted TFD purification and NaN density matrix rejected");
    }

    std::printf("\n==================================================================\n");
    std::printf("Frozen v7 Oracle Test Suite: %d/%d PASSED (%d failed)\n",
                g_passed, g_passed + g_failed, g_failed);
    std::printf("==================================================================\n");
    return (g_failed == 0) ? 0 : 1;
}

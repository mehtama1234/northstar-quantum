// ============================================================================
// NorthStar-Quantum v6.0.0 — Frozen v6 Oracle Positive & Adversarial Tests (18)
// ============================================================================

#include "oracle/quantum_v6_oracle.hpp"
#include "solvers/v15_qite_lanczos.hpp"
#include "solvers/v16_lattice_surgery_cnot.hpp"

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
    // Part A: QITE & Quantum Lanczos Ground-State Oracle Tests (1..9)
    // ------------------------------------------------------------------------

    {
        const oracle_v6::SpinChainSpec spec{oracle_v6::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, false};
        const auto res = v15::run_qite_lanczos(spec, 0.08, 60, 4, true);
        const auto rep = oracle_v6::verify_qite_trajectory(spec, res.energies, res.final_psi);
        check(res.oracle_passed && rep.passed && rep.final_energy_err < 1e-10 &&
                  rep.eigenstate_residual < 1e-5 && rep.monotonic_descent_ok,
              "Positive: Heisenberg XXX n=4 QITE+QLanczos exact ground state (< 1e-10)");
    }

    {
        const oracle_v6::SpinChainSpec spec{oracle_v6::SpinModel::HeisenbergXXX, 6, 1.0, 0.0, false};
        const auto res = v15::run_qite_lanczos(spec, 0.08, 70, 4, true);
        const auto rep = oracle_v6::verify_qite_trajectory(spec, res.energies, res.final_psi);
        check(res.oracle_passed && rep.passed && rep.final_energy_err < 1e-10 &&
                  rep.eigenstate_residual < 1e-5,
              "Positive: Heisenberg XXX n=6 QITE+QLanczos exact ground state (< 1e-10)");
    }

    {
        const oracle_v6::SpinChainSpec spec{oracle_v6::SpinModel::HeisenbergXXX, 8, 1.0, 0.0, false};
        const auto res = v15::run_qite_lanczos(spec, 0.08, 80, 5, true);
        const auto rep = oracle_v6::verify_qite_trajectory(spec, res.energies, res.final_psi);
        check(res.oracle_passed && rep.passed && rep.final_energy_err < 1e-10 &&
                  rep.eigenstate_residual < 1e-5,
              "Positive: Heisenberg XXX n=8 QITE+QLanczos exact ground state (< 1e-10)");
    }

    {
        bool all_tfim_ok = true;
        for (int n : {4, 6, 8}) {
            const oracle_v6::SpinChainSpec spec{oracle_v6::SpinModel::TFIM, n, 1.0, 0.8, false};
            const auto sc = v15::run_qite_lanczos(spec, 0.08, 70, 4, false);
            const auto avx = v15::run_qite_lanczos(spec, 0.08, 70, 4, true);
            if (!sc.oracle_passed || !avx.oracle_passed ||
                std::abs(sc.final_energy - avx.final_energy) > 1e-12) {
                all_tfim_ok = false;
            }
        }
        check(all_tfim_ok,
              "Positive: 1D TFIM n=4,6,8 QITE+QLanczos passes oracle & AVX2 == scalar (< 1e-12)");
    }

    {
        const oracle_v6::SpinChainSpec spec{oracle_v6::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, false};
        const auto res = v15::run_qite_lanczos(spec, 0.08, 60, 4, true);
        auto bad_energies = res.energies;
        bad_energies[5] += 0.25; // artificial uphill jump
        const auto rep = oracle_v6::verify_qite_trajectory(spec, bad_energies, res.final_psi);
        check(!rep.passed && !rep.monotonic_descent_ok,
              "Adversarial: non-monotonic QITE energy trajectory rejected");
    }

    {
        const oracle_v6::SpinChainSpec spec{oracle_v6::SpinModel::TFIM, 4, 1.0, 0.8, false};
        const auto res = v15::run_qite_lanczos(spec, 0.08, 60, 4, true);
        auto bad_energies = res.energies;
        bad_energies.back() = res.exact_energy - 0.05; // violates Rayleigh-Ritz variational bound
        const auto rep = oracle_v6::verify_qite_trajectory(spec, bad_energies, res.final_psi);
        check(!rep.passed && !rep.variational_bound_ok,
              "Adversarial: Rayleigh-Ritz variational bound violation rejected");
    }

    {
        const oracle_v6::SpinChainSpec spec{oracle_v6::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, false};
        const auto res = v15::run_qite_lanczos(spec, 0.08, 60, 4, true);
        auto bad_psi = res.final_psi;
        for (double& a : bad_psi) a *= 1.05; // unnormalized
        const auto rep = oracle_v6::verify_qite_trajectory(spec, res.energies, bad_psi);
        check(!rep.passed && !rep.norm_ok,
              "Adversarial: unnormalized final statevector rejected");
    }

    {
        const oracle_v6::SpinChainSpec spec{oracle_v6::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, false};
        // Ferromagnetic |0000> is a highest-energy eigenstate, NOT the ground state
        std::vector<double> ferro(16, 0.0);
        ferro[0] = 1.0;
        const std::vector<double> e_tr = {3.0, 3.0};
        const auto rep = oracle_v6::verify_qite_trajectory(spec, e_tr, ferro);
        check(!rep.passed && !rep.ground_energy_converged,
              "Adversarial: non-ground eigenstate |0000> rejected");
    }

    {
        const oracle_v6::SpinChainSpec spec{oracle_v6::SpinModel::TFIM, 4, 1.0, 0.8, false};
        const auto res = v15::run_qite_lanczos(spec, 0.08, 60, 4, true);
        auto nan_e = res.energies;
        nan_e[2] = std::numeric_limits<double>::quiet_NaN();
        const auto rep = oracle_v6::verify_qite_trajectory(spec, nan_e, res.final_psi);
        check(!rep.passed && !rep.all_finite,
              "Adversarial: NaN in QITE energy trajectory rejected");
    }

    // ------------------------------------------------------------------------
    // Part B: Fault-Tolerant Lattice-Surgery CNOT Oracle Tests (10..18)
    // ------------------------------------------------------------------------

    const auto spec_d3 = v16::build_rotated_lattice_surgery_spec(3);
    {
        const auto rep = oracle_v6::verify_lattice_surgery_code(spec_d3);
        check(rep.passed && spec_d3.n_qubits == 21 && rep.stabilizer_rank == 18 && rep.computed_k == 3,
              "Positive: d=3 (N=21) rotated surface-code patches + seam stabilizer algebra");
    }

    const auto spec_d5 = v16::build_rotated_lattice_surgery_spec(5);
    {
        const auto rep = oracle_v6::verify_lattice_surgery_code(spec_d5);
        check(rep.passed && spec_d5.n_qubits == 55 && rep.stabilizer_rank == 52 && rep.computed_k == 3,
              "Positive: d=5 (N=55) rotated surface-code patches + seam stabilizer algebra");
    }

    const auto spec_d7 = v16::build_rotated_lattice_surgery_spec(7);
    {
        const auto rep = oracle_v6::verify_lattice_surgery_code(spec_d7);
        check(rep.passed && spec_d7.n_qubits == 105 && rep.stabilizer_rank == 102 && rep.computed_k == 3,
              "Positive: d=7 (N=105) rotated surface-code patches + seam stabilizer algebra");
    }

    {
        const auto sc = v16::run_lattice_surgery_suite(3, 16, 6001ULL, false);
        const auto mp = v16::run_lattice_surgery_suite(3, 16, 6001ULL, true);
        check(sc.oracle_passed && mp.oracle_passed &&
                  mp.passed_shots == 16 && mp.basis_passed_count == 4 &&
                  mp.bell_z1z2 == 1 && mp.bell_x1x2 == 1 &&
                  mp.stabilizer_invariance_rate == 1.0,
              "Positive: d=3 lattice-surgery CNOT 4 basis + |+0> Bell + 100% stab invariance (16 shots)");
    }

    {
        const auto r5 = v16::run_lattice_surgery_suite(5, 4, 6005ULL, true);
        const auto r7 = v16::run_lattice_surgery_suite(7, 2, 6007ULL, true);
        check(r5.oracle_passed && r7.oracle_passed &&
                  r5.bell_z1z2 == 1 && r5.bell_x1x2 == 1 &&
                  r7.bell_z1z2 == 1 && r7.bell_x1x2 == 1 &&
                  r5.stabilizer_invariance_rate == 1.0 &&
                  r7.stabilizer_invariance_rate == 1.0,
              "Positive: d=5 (N=55) & d=7 (N=105) lattice-surgery CNOT + Bell exact");
    }

    {
        auto bad_spec = spec_d3;
        // Inject an X on qubit (0,1) into bulk Z-plaquette (0,0) so it anticommutes with top Z-plaquette {(0,1),(0,2)}
        bad_spec.control_stabs[0].x[1] ^= 1;
        const auto rep = oracle_v6::verify_lattice_surgery_code(bad_spec);
        check(!rep.passed && !rep.stabilizers_commute,
              "Adversarial: anti-commuting stabilizer in rotated surface code rejected");
    }

    {
        auto bad_spec = spec_d3;
        bad_spec.lz_c = bad_spec.lx_c; // breaks {LX_c, LZ_c} = 0
        const auto rep = oracle_v6::verify_lattice_surgery_code(bad_spec);
        check(!rep.passed && !rep.logical_algebra_ok,
              "Adversarial: commuting logical operator pair (L_Z = L_X) rejected");
    }

    {
        auto outcome = v16::run_full_cnot_truth_table(spec_d3, 6017ULL);
        // Corrupt |10> -> |11> output into |10> -> |10> (identity instead of CNOT)
        for (auto& bs : outcome.basis_states) {
            if (bs.control_in == 1 && bs.target_in == 0) {
                bs.exp_zt = 1;
            }
        }
        const auto rep = oracle_v6::verify_lattice_surgery_cnot(spec_d3, outcome);
        check(!rep.passed && !rep.basis_cnot_exact,
              "Adversarial: broken logical CNOT map (|10> -> |10>) rejected");
    }

    {
        auto bad_bell = v16::run_full_cnot_truth_table(spec_d3, 6018ULL);
        bad_bell.bell_state.exp_x1x2 = -1; // wrong Bell phase
        const auto rep_bell = oracle_v6::verify_lattice_surgery_cnot(spec_d3, bad_bell);

        auto bad_stab = v16::run_full_cnot_truth_table(spec_d3, 6018ULL);
        bad_stab.bell_state.post_control_stabs[0] = -1; // stabilizer leakage
        const auto rep_stab = oracle_v6::verify_lattice_surgery_cnot(spec_d3, bad_stab);

        check(!rep_bell.passed && !rep_bell.bell_entanglement_exact &&
                  !rep_stab.passed && !rep_stab.post_split_stabilizers_invariant,
              "Adversarial: broken Bell entanglement & post-split stabilizer leakage rejected");
    }

    std::printf("\nNorthStar-Quantum v6 Oracle Test Suite: %d/%d PASSED.\n",
                g_passed, g_passed + g_failed);
    return (g_failed == 0) ? 0 : 1;
}

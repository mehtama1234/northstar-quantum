#include "oracle/quantum_v3_oracle.hpp"
#include "solvers/v7_qpe_shor.hpp"
#include "solvers/v8_trotter_ising.hpp"
#include "solvers/v9_vqe_6qubit_lih.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using namespace ns_quantum;
using namespace ns_quantum::oracle_v3;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::cout << "[PASS] " << name << "\n";
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << name << "\n";
    }
}

} // namespace

int main() {
    // 1. Valid QPE on exact dyadic eigenphase phi = 3/8 (t = 8)
    {
        const auto res = v7::run_qpe_eigenphase(0.375, 8);
        check(res.oracle_passed && res.abs_error < 1e-12 && res.peak_prob > 0.999999,
              "01_qpe_valid_exact_dyadic_phase");
    }

    // 2. Valid QPE on non-dyadic eigenphase phi = 1/3 (t = 10)
    {
        const auto res = v7::run_qpe_eigenphase(1.0 / 3.0, 10);
        check(res.oracle_passed && res.abs_error < (1.0 / 512.0),
              "02_qpe_valid_non_dyadic_phase");
    }

    // 3. Adversarial: QPE eigenphase error >= 1/2^(t-1) rejected
    {
        const auto vr = verify_qpe_eigenphase(0.35, 0.375, 8); // err = 0.025 > 1/128 = 0.0078125
        check(!vr.passed, "03_qpe_adversarial_wrong_phase_rejected");
    }

    // 4. Valid Shor quantum period-finding factoring N = 15, 21, 35
    {
        const auto s15 = v7::run_shor_factor(15, 8);
        const auto s21 = v7::run_shor_factor(21, 9);
        const auto s35 = v7::run_shor_factor(35, 10);
        const bool ok = s15.oracle_passed && s15.factor_p == 3 && s15.factor_q == 5 &&
                        s21.oracle_passed && s21.factor_p == 3 && s21.factor_q == 7 &&
                        s35.oracle_passed && s35.factor_p == 5 && s35.factor_q == 7;
        check(ok, "04_shor_valid_factorization_15_21_35");
    }

    // 5. Adversarial: wrong modular period r rejected (2^3 mod 15 == 8 != 1)
    {
        const auto vr = verify_modular_period(2, 15, 3);
        check(!vr.passed, "05_shor_adversarial_wrong_period_rejected");
    }

    // 6. Adversarial: non-minimal modular period r rejected (2^8 == 1 mod 15, but r_min = 4)
    {
        const auto vr = verify_modular_period(2, 15, 8);
        check(!vr.passed, "06_shor_adversarial_non_minimal_period_rejected");
    }

    // 7. Adversarial: trivial factorization 1 * N rejected
    {
        const auto vr = verify_factorization(15, 1, 15);
        check(!vr.passed, "07_shor_adversarial_trivial_factor_rejected");
    }

    // 8. Adversarial: composite factor rejected (5 * 9 = 45, 9 not prime)
    {
        const auto vr = verify_factorization(45, 5, 9);
        check(!vr.passed, "08_shor_adversarial_composite_factor_rejected");
    }

    // 9. Exact TFIM Krylov/Taylor evolution preserves norm & energy to < 1e-13
    {
        const TfimParams p{8, 1.0, 0.7};
        const size_t dim = size_t{1} << p.n_qubits;
        std::vector<double> psi0_re(dim, 0.0), psi0_im(dim, 0.0);
        psi0_re[0] = 1.0;
        std::vector<double> ex_re, ex_im;
        exact_tfim_evolve(p, psi0_re, psi0_im, 1.0, ex_re, ex_im);
        const auto vr = verify_tfim_state(p, psi0_re, psi0_im, ex_re.data(), ex_im.data(), 1.0,
                                          1e-12, 1e-11);
        check(vr.passed && vr.norm_error < 1e-13 && vr.energy_drift < 1e-13,
              "09_tfim_exact_krylov_norm_energy_conservation");
    }

    // 10. Valid v8 AVX2+OMP 4th-order Trotter matches exact Krylov (L2 < 1e-7) & scalar (L_inf < 1e-12)
    {
        const TfimParams p{8, 1.0, 0.7};
        const size_t dim = size_t{1} << p.n_qubits;
        std::vector<double> psi0_re(dim, 0.0), psi0_im(dim, 0.0);
        psi0_re[0] = 1.0;

        v8::Avx2OmpTrotterIsing opt(p);
        opt.evolve(1.0, 800, 4);
        v8::ScalarTrotterIsing sc(p);
        sc.evolve(1.0, 800, 4);
        std::vector<double> sc_re, sc_im;
        sc.export_soa(sc_re, sc_im);

        double linf = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            linf = std::max(linf, std::hypot(opt.re()[i] - sc_re[i], opt.im()[i] - sc_im[i]));
        }
        const auto vr = verify_tfim_state(p, psi0_re, psi0_im, opt.re(), opt.im(), 1.0,
                                          1e-7, 1e-11);
        check(vr.passed && vr.l2_error_vs_exact < 1e-7 && linf < 1e-12,
              "10_tfim_valid_v8_order4_exact_and_scalar_match");
    }

    // 11. Valid 2nd-order O(dt^2) and 4th-order O(dt^4) convergence verified by oracle
    {
        const TfimParams p{8, 1.0, 0.7};
        const size_t dim = size_t{1} << p.n_qubits;
        std::vector<double> psi0_re(dim, 0.0), psi0_im(dim, 0.0);
        psi0_re[0] = 1.0;

        std::vector<TrotterOrderSample> s2, s4;
        for (int steps : {10, 20, 40}) {
            v8::Avx2OmpTrotterIsing sim2(p);
            sim2.evolve(1.0, steps, 2);
            TrotterOrderSample smp2;
            smp2.dt = 1.0 / static_cast<double>(steps);
            sim2.export_soa(smp2.re, smp2.im);
            s2.push_back(std::move(smp2));

            v8::Avx2OmpTrotterIsing sim4(p);
            sim4.evolve(1.0, steps, 4);
            TrotterOrderSample smp4;
            smp4.dt = 1.0 / static_cast<double>(steps);
            sim4.export_soa(smp4.re, smp4.im);
            s4.push_back(std::move(smp4));
        }
        const auto vr2 = verify_trotter_order(p, psi0_re, psi0_im, 1.0, s2, 2);
        const auto vr4 = verify_trotter_order(p, psi0_re, psi0_im, 1.0, s4, 4);
        check(vr2.passed && vr4.passed && vr2.measured_order > 1.8 && vr4.measured_order > 3.8,
              "11_tfim_valid_order2_and_order4_convergence");
    }

    // 12. Adversarial: perturbed TFIM state rejected
    {
        const TfimParams p{8, 1.0, 0.7};
        const size_t dim = size_t{1} << p.n_qubits;
        std::vector<double> psi0_re(dim, 0.0), psi0_im(dim, 0.0);
        psi0_re[0] = 1.0;
        std::vector<double> ex_re, ex_im;
        exact_tfim_evolve(p, psi0_re, psi0_im, 1.0, ex_re, ex_im);
        // Unit-preserving phase perturbation on amplitude 0
        ex_re[0] = -ex_re[0];
        ex_im[0] = -ex_im[0];
        const auto vr = verify_tfim_state(p, psi0_re, psi0_im, ex_re.data(), ex_im.data(), 1.0,
                                          1e-7, 1e-11);
        check(!vr.passed, "12_tfim_adversarial_perturbed_state_rejected");
    }

    // 13. Adversarial: wrong Trotter order rejected (2nd-order claimed as 4th-order)
    {
        const TfimParams p{8, 1.0, 0.7};
        const size_t dim = size_t{1} << p.n_qubits;
        std::vector<double> psi0_re(dim, 0.0), psi0_im(dim, 0.0);
        psi0_re[0] = 1.0;
        std::vector<TrotterOrderSample> s2;
        for (int steps : {10, 20, 40}) {
            v8::Avx2OmpTrotterIsing sim2(p);
            sim2.evolve(1.0, steps, 2);
            TrotterOrderSample smp;
            smp.dt = 1.0 / static_cast<double>(steps);
            sim2.export_soa(smp.re, smp.im);
            s2.push_back(std::move(smp));
        }
        const auto vr_wrong = verify_trotter_order(p, psi0_re, psi0_im, 1.0, s2, 4);
        check(!vr_wrong.passed, "13_tfim_adversarial_wrong_trotter_order_rejected");
    }

    // 14. Adversarial: non-unit norm TFIM state rejected
    {
        const TfimParams p{8, 1.0, 0.7};
        const size_t dim = size_t{1} << p.n_qubits;
        std::vector<double> psi0_re(dim, 0.0), psi0_im(dim, 0.0);
        psi0_re[0] = 1.0;
        std::vector<double> ex_re, ex_im;
        exact_tfim_evolve(p, psi0_re, psi0_im, 1.0, ex_re, ex_im);
        for (size_t i = 0; i < dim; ++i) {
            ex_re[i] *= 1.01;
            ex_im[i] *= 1.01;
        }
        const auto vr = verify_tfim_state(p, psi0_re, psi0_im, ex_re.data(), ex_im.data(), 1.0,
                                          1e-7, 1e-11);
        check(!vr.passed, "14_tfim_adversarial_non_unit_norm_rejected");
    }

    // 15. Valid v9 6-qubit LiH VQE at R = 1.60 A and R = 2.50 A (< 1e-6 Ha vs exact 64x64)
    {
        const auto v160 = v9::run_vqe_6q_lih(1.60);
        const auto v250 = v9::run_vqe_6q_lih(2.50);
        const bool ok = v160.oracle_passed && v160.abs_error_ha < 1e-6 &&
                        v250.oracle_passed && v250.abs_error_ha < 1e-6;
        check(ok, "15_vqe6q_valid_lih_r160_and_r250");
    }

    // 16. Adversarial: 6-qubit VQE violated variational bound (E < E_exact - 1e-12) rejected
    {
        const auto v160 = v9::run_vqe_6q_lih(1.60);
        const auto vr = verify_vqe_6q_lih(
            v160.state_re.data(), v160.state_im.data(), v160.exact_energy_ha - 0.01, 1.60, 1e-5);
        check(!vr.passed, "16_vqe6q_adversarial_violated_variational_bound_rejected");
    }

    // 17. Adversarial: 6-qubit VQE fake claimed energy (HF state claiming E_exact) rejected
    {
        const auto v160 = v9::run_vqe_6q_lih(1.60);
        std::array<double, 64> hf_re{}, hf_im{};
        hf_re[3] = 1.0; // |110000>
        const auto vr = verify_vqe_6q_lih(
            hf_re.data(), hf_im.data(), v160.exact_energy_ha, 1.60, 1e-5);
        check(!vr.passed, "17_vqe6q_adversarial_fake_claimed_energy_rejected");
    }

    // 18. Adversarial: 6-qubit VQE uncorrelated HF state fails chemical accuracy (< 1e-5 Ha)
    {
        std::array<double, 64> hf_re{}, hf_im{};
        hf_re[3] = 1.0; // |110000>
        const auto terms = lih_6q_jw_hamiltonian(1.60);
        const double e_hf = eval_pauli6_expectation(hf_re.data(), hf_im.data(), terms);
        const auto vr = verify_vqe_6q_lih(hf_re.data(), hf_im.data(), e_hf, 1.60, 1e-5);
        check(!vr.passed, "18_vqe6q_adversarial_hf_fails_chemical_accuracy");
    }

    std::cout << "\nOracle v3 Verification Summary: " << g_pass << " passed, " << g_fail
              << " failed.\n";
    return g_fail == 0 ? 0 : 1;
}

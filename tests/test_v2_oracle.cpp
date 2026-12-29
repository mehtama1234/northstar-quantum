#include "oracle/quantum_v2_oracle.hpp"
#include "solvers/v4_noisy_density_matrix.hpp"
#include "solvers/v5_mps_50qubit.hpp"
#include "solvers/v6_qaoa_maxcut.hpp"

#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <vector>

using namespace ns_quantum;
using namespace ns_quantum::oracle;
using namespace ns_quantum::oracle_v2;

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
    // 1. Valid pure 2-qubit Bell density matrix passes CPTP & purity == 1.0
    {
        OracleDensityMatrix ref(2);
        ref.apply_gate(GateOp::h(0));
        ref.apply_gate(GateOp::cnot(0, 1));
        auto vr = verify_density_matrix(ref.re.data(), ref.im.data(), ref.dim, &ref);
        check(vr.passed && std::abs(vr.purity - 1.0) < 1e-12 && vr.min_eigenvalue >= -1e-11,
              "01_dm_valid_pure_bell");
    }

    // 2. Valid Depolarizing channel matches oracle (< 1e-12), purity < 1
    {
        OracleDensityMatrix ref(3);
        v4::Avx2OmpDensityMatrix dm(3);
        std::vector<GateOp> circ = {GateOp::h(0), GateOp::cnot(0, 1), GateOp::ry(2, 0.7), GateOp::cz(1, 2)};
        for (const auto& g : circ) {
            ref.apply_gate(g);
            dm.apply_gate(g);
        }
        ref.apply_depolarizing(0, 0.12);
        dm.apply_depolarizing(0, 0.12);
        ref.apply_depolarizing(2, 0.08);
        dm.apply_depolarizing(2, 0.08);
        auto vr = verify_density_matrix(dm.re(), dm.im(), dm.dim(), &ref);
        check(vr.passed && vr.linf_vs_oracle < 1e-12 && vr.purity < 0.99 && vr.purity > 1.0 / 8.0,
              "02_dm_valid_depolarizing_match");
    }

    // 3. Valid Amplitude-Damping (T1) channel matches oracle (< 1e-12)
    {
        OracleDensityMatrix ref(3);
        v4::Avx2OmpDensityMatrix dm(3);
        ref.apply_gate(GateOp::x(0));
        dm.apply_gate(GateOp::x(0));
        ref.apply_gate(GateOp::h(1));
        dm.apply_gate(GateOp::h(1));
        ref.apply_gate(GateOp::cnot(1, 2));
        dm.apply_gate(GateOp::cnot(1, 2));
        ref.apply_amplitude_damping(0, 0.25);
        dm.apply_amplitude_damping(0, 0.25);
        ref.apply_amplitude_damping(2, 0.15);
        dm.apply_amplitude_damping(2, 0.15);
        auto vr = verify_density_matrix(dm.re(), dm.im(), dm.dim(), &ref);
        check(vr.passed && vr.linf_vs_oracle < 1e-12 && vr.trace_error < 1e-12,
              "03_dm_valid_t1_amplitude_damping");
    }

    // 4. Valid Phase-Damping (T2) channel matches oracle (< 1e-12)
    {
        OracleDensityMatrix ref(3);
        v4::Avx2OmpDensityMatrix dm(3);
        ref.apply_gate(GateOp::h(0));
        dm.apply_gate(GateOp::h(0));
        ref.apply_gate(GateOp::cp(0, 1, 0.9));
        dm.apply_gate(GateOp::cp(0, 1, 0.9));
        ref.apply_gate(GateOp::rx(2, 1.2));
        dm.apply_gate(GateOp::rx(2, 1.2));
        ref.apply_phase_damping(0, 0.30);
        dm.apply_phase_damping(0, 0.30);
        ref.apply_phase_damping(2, 0.20);
        dm.apply_phase_damping(2, 0.20);
        auto vr = verify_density_matrix(dm.re(), dm.im(), dm.dim(), &ref);
        check(vr.passed && vr.linf_vs_oracle < 1e-12 && vr.hermiticity_error < 1e-12,
              "04_dm_valid_t2_phase_damping");
    }

    // 5. Adversarial: non-unit trace rejected
    {
        OracleDensityMatrix ref(2);
        ref.apply_gate(GateOp::h(0));
        auto bad_re = ref.re;
        bad_re[0] += 0.01; // Tr(rho) = 1.01
        auto vr = verify_density_matrix(bad_re.data(), ref.im.data(), ref.dim);
        check(!vr.passed && vr.trace_error > 1e-3, "05_dm_reject_non_unit_trace");
    }

    // 6. Adversarial: non-Hermitian rho rejected
    {
        OracleDensityMatrix ref(2);
        ref.apply_gate(GateOp::h(0));
        auto bad_re = ref.re;
        bad_re[0 * 4 + 1] += 1e-6; // breaks rho[0,1] == conj(rho[1,0])
        auto vr = verify_density_matrix(bad_re.data(), ref.im.data(), ref.dim);
        check(!vr.passed && vr.hermiticity_error > 1e-7, "06_dm_reject_non_hermitian");
    }

    // 7. Adversarial: non-PSD rho (unit trace, Hermitian, negative eigenvalue) rejected
    {
        // diag(1.05, -0.05, 0, 0) -> Tr = 1, Hermitian, min_eig = -0.05
        std::vector<double> re(16, 0.0), im(16, 0.0);
        re[0 * 4 + 0] = 1.05;
        re[1 * 4 + 1] = -0.05;
        auto vr = verify_density_matrix(re.data(), im.data(), 4);
        check(!vr.passed && vr.trace_error < 1e-12 && vr.hermiticity_error < 1e-12 &&
                  vr.min_eigenvalue < -0.04,
              "07_dm_reject_non_psd_negative_eigenvalue");
    }

    // 8. Adversarial: valid CPTP state that does not match expected Kraus output rejected
    {
        OracleDensityMatrix ref(2);
        ref.apply_gate(GateOp::h(0));
        ref.apply_gate(GateOp::cnot(0, 1));
        ref.apply_depolarizing(0, 0.10);

        OracleDensityMatrix wrong(2);
        wrong.apply_gate(GateOp::h(0));
        wrong.apply_gate(GateOp::cnot(0, 1));
        wrong.apply_depolarizing(0, 0.15); // wrong noise parameter!

        auto vr = verify_density_matrix(wrong.re.data(), wrong.im.data(), wrong.dim, &ref);
        check(!vr.passed && vr.linf_vs_oracle > 1e-3, "08_dm_reject_wrong_kraus_output");
    }

    // 9. Adversarial: NaN entry in rho rejected
    {
        OracleDensityMatrix ref(2);
        auto bad_re = ref.re;
        bad_re[5] = std::numeric_limits<double>::quiet_NaN();
        auto vr = verify_density_matrix(bad_re.data(), ref.im.data(), ref.dim);
        check(!vr.passed && !vr.all_finite, "09_dm_reject_nan");
    }

    // 10. Valid 50-qubit GHZ MPS passes left-canonical isometry, norm, and <Z_0 Z_49> = 1.0
    {
        v5::MpsSimulator mps(50, 16);
        mps.apply_gate(GateOp::h(0));
        for (int q = 0; q < 49; ++q) {
            mps.apply_cnot(q, q + 1);
        }
        mps.canonicalize_left();
        auto vr = verify_mps(mps.sites(), nullptr, true, 1e-11);
        const double zz = mps_expectation_zz(mps.sites(), 0, 49);
        check(vr.passed && vr.norm_error < 1e-12 && vr.max_left_isometry_error < 1e-11 &&
                  std::abs(zz - 1.0) < 1e-12 && mps.max_bond_dim() == 2,
              "10_mps_valid_50q_ghz");
    }

    // 11. Valid 12-qubit MPS matches dense OracleStatevector (< 1e-11)
    {
        constexpr int n = 12;
        v5::MpsSimulator mps(n, 64); // untruncated for shallow entangling circuit
        OracleStatevector dense(n);
        std::vector<GateOp> circ;
        for (int q = 0; q < n; ++q) {
            circ.push_back(GateOp::h(q));
            circ.push_back(GateOp::ry(q, 0.21 * static_cast<double>(q + 1)));
            circ.push_back(GateOp::rz(q, 0.13 * static_cast<double>(q + 1)));
        }
        for (int q = 0; q + 1 < n; q += 2) circ.push_back(GateOp::cnot(q, q + 1));
        for (int q = 1; q + 1 < n; q += 2) circ.push_back(GateOp::cz(q, q + 1));
        for (int q = 0; q < n; ++q) circ.push_back(GateOp::rx(q, 0.37 * static_cast<double>(q + 1)));
        for (int q = 0; q + 1 < n; q += 2) circ.push_back(GateOp::cp(q, q + 1, 0.45));

        for (const auto& g : circ) {
            mps.apply_gate(g);
            dense.apply_gate(g);
        }
        mps.canonicalize_left();
        auto vr = verify_mps(mps.sites(), &dense, true, 1e-11);
        check(vr.passed && vr.dense_checked && vr.dense_linf_error < 1e-11,
              "11_mps_valid_12q_dense_crosscheck");
    }

    // 12. Adversarial: broken MPS left-canonical isometry rejected
    {
        v5::MpsSimulator mps(6, 8);
        mps.apply_gate(GateOp::h(0));
        for (int q = 0; q < 5; ++q) mps.apply_cnot(q, q + 1);
        mps.canonicalize_left();
        auto bad_sites = mps.sites();
        // Scale site 1 by 2.0 and site 2 by 0.5 -> preserves global state & norm, breaks isometry!
        for (int s = 0; s < 2; ++s) {
            for (auto& v : bad_sites[1].a[s]) v *= 2.0;
            for (auto& v : bad_sites[2].a[s]) v *= 0.5;
        }
        auto vr = verify_mps(bad_sites, nullptr, true, 1e-11);
        check(!vr.passed && vr.norm_error < 1e-12 && vr.max_left_isometry_error > 1.0,
              "12_mps_reject_broken_isometry");
    }

    // 13. Adversarial: unnormalized MPS rejected
    {
        v5::MpsSimulator mps(6, 8);
        mps.apply_gate(GateOp::h(0));
        mps.apply_cnot(0, 1);
        mps.canonicalize_left();
        auto bad_sites = mps.sites();
        for (int s = 0; s < 2; ++s) {
            for (auto& v : bad_sites.back().a[s]) v *= 1.02;
        }
        auto vr = verify_mps(bad_sites, nullptr, true, 1e-11);
        check(!vr.passed && vr.norm_error > 1e-2, "13_mps_reject_unnormalized");
    }

    // 14. Adversarial: MPS dense mismatch on n = 12 rejected
    {
        v5::MpsSimulator mps(12, 16);
        OracleStatevector dense(12);
        mps.apply_gate(GateOp::h(0));
        dense.apply_gate(GateOp::h(0));
        mps.apply_cnot(0, 1);
        dense.apply_gate(GateOp::cnot(0, 1));
        dense.apply_gate(GateOp::z(1)); // intentional mismatch
        mps.canonicalize_left();
        auto vr = verify_mps(mps.sites(), &dense, true, 1e-11);
        check(!vr.passed && vr.dense_linf_error > 0.5, "14_mps_reject_dense_mismatch");
    }

    // 15. Valid QAOA Max-Cut exact brute-force check on Petersen (C_opt=12) & 12-node 3-regular
    {
        const auto pet = petersen_graph_10();
        const auto opt_pet = exact_bruteforce_maxcut(pet);
        const auto reg12 = regular3_graph_12();
        const auto opt_reg = exact_bruteforce_maxcut(reg12);
        check(opt_pet.c_opt == 12 && opt_reg.c_opt == 16, "15_qaoa_exact_bruteforce_c_opt");
    }

    // 16. Adversarial: overstated QAOA cut (> C_opt) rejected
    {
        const auto pet = petersen_graph_10();
        const auto opt = exact_bruteforce_maxcut(pet);
        const size_t dim = size_t{1} << pet.n_nodes;
        std::vector<double> re(dim, 0.0), im(dim, 0.0);
        re[opt.opt_bitstring] = 1.0; // exact optimal basis state (<C> = 12)
        auto vr = verify_qaoa_maxcut(pet, re.data(), im.data(), 12.5, 0.85);
        check(!vr.passed && !vr.within_opt_bound, "16_qaoa_reject_overstated_cut");
    }

    // 17. Adversarial: claimed cut disagreeing with <psi|H_C|psi> rejected
    {
        const auto pet = petersen_graph_10();
        const size_t dim = size_t{1} << pet.n_nodes;
        std::vector<double> re(dim, 1.0 / std::sqrt(static_cast<double>(dim))), im(dim, 0.0);
        // Uniform superposition has <C> = |E|/2 = 7.5; falsely claim 11.0 (<= C_opt=12)
        auto vr = verify_qaoa_maxcut(pet, re.data(), im.data(), 11.0, 0.0);
        check(!vr.passed && vr.cut_match_error > 3.0, "17_qaoa_reject_mismatched_expectation");
    }

    // 18. Positive end-to-end verification of v4, v5, and v6 solvers by frozen v2 oracle
    {
        const auto bell = v4::run_noisy_bell_fidelity(0.05, 0.04, 0.03);
        const auto qaoa_pet = v6::run_qaoa_maxcut(petersen_graph_10(), 3);
        const auto qaoa_reg = v6::run_qaoa_maxcut(regular3_graph_12(), 3);
        check(bell.oracle_passed && bell.fidelity > 0.8 && bell.fidelity < 1.0 &&
                  qaoa_pet.oracle_passed && qaoa_pet.approx_ratio >= 0.85 &&
                  qaoa_reg.oracle_passed && qaoa_reg.approx_ratio >= 0.85,
              "18_v4_v5_v6_solvers_accepted_by_v2_oracle");
    }

    std::cout << "\nFrozen v2 Oracle Verification: " << g_pass << " passed, " << g_fail << " failed.\n";
    return g_fail == 0 ? 0 : 1;
}

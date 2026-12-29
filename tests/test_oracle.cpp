#include "oracle/quantum_oracle.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using namespace ns_quantum::oracle;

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

// Compute exact ground state of H2 in the {|1100>, |0011>} subspace (idx 3 and 12)
void make_exact_h2_ground_state(double R, std::vector<double>& re, std::vector<double>& im, double& out_e) {
    re.assign(16, 0.0);
    im.assign(16, 0.0);
    const auto terms = h2_jw_hamiltonian(R);
    // |1100> -> q0=1,q1=1,q2=0,q3=0 -> idx = 3
    // |0011> -> q0=0,q1=0,q2=1,q3=1 -> idx = 12
    std::vector<double> r3(16, 0.0), z(16, 0.0), r12(16, 0.0), rplus(16, 0.0);
    r3[3] = 1.0;
    r12[12] = 1.0;
    rplus[3] = std::sqrt(0.5);
    rplus[12] = std::sqrt(0.5);
    const double h00 = eval_h2_expectation(r3.data(), z.data(), terms);
    const double h11 = eval_h2_expectation(r12.data(), z.data(), terms);
    const double h_plus = eval_h2_expectation(rplus.data(), z.data(), terms);
    const double h01 = h_plus - 0.5 * (h00 + h11);
    const double theta = 0.5 * std::atan2(2.0 * h01, h00 - h11);
    // Pick eigenvector with lower eigenvalue
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    std::vector<double> v1(16, 0.0), v2(16, 0.0);
    v1[3] = c; v1[12] = s;
    v2[3] = -s; v2[12] = c;
    const double e1 = eval_h2_expectation(v1.data(), z.data(), terms);
    const double e2 = eval_h2_expectation(v2.data(), z.data(), terms);
    if (e1 <= e2) {
        re = v1;
        out_e = e1;
    } else {
        re = v2;
        out_e = e2;
    }
}

} // namespace

int main() {
    // 1. Valid 2-qubit Bell state
    {
        OracleStatevector ref(2);
        ref.apply_circuit({GateOp::h(0), GateOp::cnot(0, 1)});
        auto res = verify_statevector(ref.re.data(), ref.im.data(), ref.dim, ref);
        check(res.passed && res.norm_error < 1e-12 && res.linf_error < 1e-12,
              "01_sv_valid_bell_state");
    }

    // 2. Valid 4-qubit multi-gate circuit (H, T, RX, RY, RZ, CNOT, CZ, CP)
    {
        OracleStatevector ref(4);
        std::vector<GateOp> circ = {
            GateOp::h(0), GateOp::t(0), GateOp::rx(1, 0.7), GateOp::ry(2, -1.1),
            GateOp::rz(3, 0.4), GateOp::cnot(0, 1), GateOp::cz(1, 2),
            GateOp::cp(2, 3, 0.5), GateOp::s(3), GateOp::y(2), GateOp::x(0), GateOp::z(1)
        };
        ref.apply_circuit(circ);
        auto res = verify_statevector(ref.re.data(), ref.im.data(), ref.dim, ref);
        check(res.passed && res.all_finite, "02_sv_valid_4q_mixed_circuit");
    }

    // 3. Adversarial: unnormalized state rejected
    {
        OracleStatevector ref(2);
        ref.apply_circuit({GateOp::h(0), GateOp::cnot(0, 1)});
        auto bad_re = ref.re;
        for (double& x : bad_re) x *= 1.001;
        auto res = verify_statevector(bad_re.data(), ref.im.data(), ref.dim, ref);
        check(!res.passed && res.norm_error > 1e-4, "03_sv_reject_unnormalized");
    }

    // 4. Adversarial: normalized but perturbed amplitude rejected
    {
        OracleStatevector ref(2);
        ref.apply_circuit({GateOp::h(0), GateOp::cnot(0, 1)});
        auto bad_re = ref.re;
        auto bad_im = ref.im;
        // Apply tiny phase rotation e^{i * 1e-9} to amplitude 3 only (keeps norm=1)
        const double eps = 1e-9;
        bad_re[3] = ref.re[3] * std::cos(eps);
        bad_im[3] = ref.re[3] * std::sin(eps);
        auto res = verify_statevector(bad_re.data(), bad_im.data(), ref.dim, ref);
        check(!res.passed && res.norm_error < 1e-12 && res.linf_error > 1e-10,
              "04_sv_reject_perturbed_amplitude");
    }

    // 5. Adversarial: NaN amplitude rejected
    {
        OracleStatevector ref(2);
        auto bad_re = ref.re;
        bad_re[0] = std::numeric_limits<double>::quiet_NaN();
        auto res = verify_statevector(bad_re.data(), ref.im.data(), ref.dim, ref);
        check(!res.passed && !res.all_finite, "05_sv_reject_nan");
    }

    // 6. Adversarial: Inf amplitude rejected
    {
        OracleStatevector ref(2);
        auto bad_im = ref.im;
        bad_im[1] = std::numeric_limits<double>::infinity();
        auto res = verify_statevector(ref.re.data(), bad_im.data(), ref.dim, ref);
        check(!res.passed && !res.all_finite, "06_sv_reject_inf");
    }

    // 7. Adversarial: dimension mismatch rejected
    {
        OracleStatevector ref(2);
        auto res = verify_statevector(ref.re.data(), ref.im.data(), 2, ref);
        check(!res.passed, "07_sv_reject_dim_mismatch");
    }

    // 8. Positive: VQE H2 exact ground state at R = 0.735 A accepted
    {
        std::vector<double> re, im;
        double e_gs = 0.0;
        make_exact_h2_ground_state(0.735, re, im, e_gs);
        auto res = verify_vqe_h2(re.data(), im.data(), e_gs, 0.735);
        check(res.passed && res.abs_error_ha < 1e-12 && res.exact_energy_ha < -1.137,
              "08_vqe_h2_valid_equilibrium_0735A");
    }

    // 9. Positive: VQE H2 exact ground state at stretched R = 1.500 A accepted
    {
        std::vector<double> re, im;
        double e_gs = 0.0;
        make_exact_h2_ground_state(1.500, re, im, e_gs);
        auto res = verify_vqe_h2(re.data(), im.data(), e_gs, 1.500);
        check(res.passed && res.abs_error_ha < 1e-12, "09_vqe_h2_valid_stretched_1500A");
    }

    // 10. Adversarial: variational bound violation (claimed E < E_exact) rejected
    {
        std::vector<double> re, im;
        double e_gs = 0.0;
        make_exact_h2_ground_state(0.735, re, im, e_gs);
        auto res = verify_vqe_h2(re.data(), im.data(), e_gs - 0.01, 0.735);
        check(!res.passed && !res.variational_bound_ok, "10_vqe_h2_reject_variational_violation");
    }

    // 11. Adversarial: forged claimed energy on Hartree-Fock state rejected
    {
        std::vector<double> re(16, 0.0), im(16, 0.0);
        re[3] = 1.0; // |1100> HF state
        const double e_exact = exact_h2_ground_energy(h2_jw_hamiltonian(0.735));
        auto res = verify_vqe_h2(re.data(), im.data(), e_exact, 0.735);
        check(!res.passed && !res.energy_matches_state, "11_vqe_h2_reject_forged_energy");
    }

    // 12. Adversarial: Hartree-Fock state with true HF energy fails chemical accuracy (<1e-6 Ha)
    {
        std::vector<double> re(16, 0.0), im(16, 0.0);
        re[3] = 1.0;
        const double e_hf = eval_h2_expectation(re.data(), im.data(), h2_jw_hamiltonian(0.735));
        auto res = verify_vqe_h2(re.data(), im.data(), e_hf, 0.735, 1e-6);
        check(!res.passed && res.variational_bound_ok && res.energy_matches_state && !res.accuracy_ok,
              "12_vqe_h2_reject_hf_inaccurate");
    }

    // 13. Adversarial: unnormalized VQE state rejected
    {
        std::vector<double> re(16, 0.0), im(16, 0.0);
        re[3] = 1.05;
        auto res = verify_vqe_h2(re.data(), im.data(), -1.137, 0.735);
        check(!res.passed && !res.state_valid, "13_vqe_h2_reject_unnormalized");
    }

    // 14. Positive: Surface code d=5 zero error and single-qubit error exact recovery
    {
        SurfaceCodeSpec code(5);
        std::vector<uint8_t> e(static_cast<size_t>(code.num_data), 0);
        e[static_cast<size_t>(code.h_idx(2, 2))] = 1;
        const auto s = code.compute_syndrome(e);
        int sw = 0;
        for (uint8_t b : s) sw += b;
        auto res = code.verify_correction(e, e);
        check(sw == 2 && res.codespace_recovered && !res.logical_error,
              "14_qec_d5_valid_single_error_recovery");
    }

    // 15. Positive: Surface code d=5 stabilizer-equivalent correction accepted (no logical error)
    {
        SurfaceCodeSpec code(5);
        // Apply an X-stabilizer around interior vertex (r=1, c=2):
        // touches h(1,2), h(2,2), v(1,1), v(1,2)
        std::vector<uint8_t> e(static_cast<size_t>(code.num_data), 0);
        std::vector<uint8_t> c(static_cast<size_t>(code.num_data), 0);
        e[static_cast<size_t>(code.h_idx(1, 2))] = 1;
        c[static_cast<size_t>(code.h_idx(2, 2))] = 1;
        c[static_cast<size_t>(code.v_idx(1, 1))] = 1;
        c[static_cast<size_t>(code.v_idx(1, 2))] = 1;
        auto res = code.verify_correction(e, c);
        check(res.codespace_recovered && !res.logical_error && res.residual_syndrome_weight == 0,
              "15_qec_d5_valid_stabilizer_equivalent");
    }

    // 16. Adversarial: Residual syndrome violation rejected
    {
        SurfaceCodeSpec code(5);
        std::vector<uint8_t> e(static_cast<size_t>(code.num_data), 0);
        std::vector<uint8_t> c(static_cast<size_t>(code.num_data), 0);
        e[static_cast<size_t>(code.h_idx(2, 2))] = 1;
        // Empty correction leaves 2 defects
        auto res = code.verify_correction(e, c);
        check(!res.codespace_recovered && res.residual_syndrome_weight == 2,
              "16_qec_d5_reject_residual_syndrome");
    }

    // 17. Adversarial: Undetected logical X error across row 0 flagged
    {
        SurfaceCodeSpec code(5);
        std::vector<uint8_t> e(static_cast<size_t>(code.num_data), 0);
        std::vector<uint8_t> c(static_cast<size_t>(code.num_data), 0);
        // Error on first 3 horizontal edges of row 0; decoder "closes" on last 2 edges -> logical X!
        e[static_cast<size_t>(code.h_idx(0, 0))] = 1;
        e[static_cast<size_t>(code.h_idx(0, 1))] = 1;
        e[static_cast<size_t>(code.h_idx(0, 2))] = 1;
        c[static_cast<size_t>(code.h_idx(0, 3))] = 1;
        c[static_cast<size_t>(code.h_idx(0, 4))] = 1;
        auto res = code.verify_correction(e, c);
        check(res.codespace_recovered && res.logical_error,
              "17_qec_d5_detect_logical_x_error");
    }

    // 18. Adversarial: Non-binary entry rejected
    {
        SurfaceCodeSpec code(5);
        std::vector<uint8_t> e(static_cast<size_t>(code.num_data), 0);
        std::vector<uint8_t> c(static_cast<size_t>(code.num_data), 0);
        c[0] = 2;
        auto res = code.verify_correction(e, c);
        check(!res.codespace_recovered, "18_qec_d5_reject_nonbinary");
    }

    std::cout << "\nOracle Test Summary: " << g_pass << " passed, " << g_fail << " failed.\n";
    return (g_fail == 0) ? 0 : 1;
}

#include "cabi/northstar_quantum_cabi.h"

#include "oracle/quantum_oracle.hpp"
#include "oracle/quantum_v2_oracle.hpp"
#include "oracle/quantum_v3_oracle.hpp"
#include "oracle/quantum_v4_oracle.hpp"
#include "oracle/quantum_v5_oracle.hpp"
#include "oracle/quantum_v6_oracle.hpp"
#include "oracle/quantum_v7_oracle.hpp"
#include "oracle/quantum_v8_oracle.hpp"
#include "oracle/quantum_v9_oracle.hpp"
#include "solvers/v1_avx2_omp_statevec.hpp"
#include "solvers/v2_stabilizer_chp.hpp"
#include "solvers/v3_vqe_and_qec.hpp"
#include "solvers/v4_noisy_density_matrix.hpp"
#include "solvers/v5_mps_50qubit.hpp"
#include "solvers/v6_qaoa_maxcut.hpp"
#include "solvers/v7_qpe_shor.hpp"
#include "solvers/v8_trotter_ising.hpp"
#include "solvers/v9_vqe_6qubit_lih.hpp"
#include "solvers/v10_qml_param_shift.hpp"
#include "solvers/v11_clifford_t_synth.hpp"
#include "solvers/v12_lindblad_rk4.hpp"
#include "solvers/v13_qldpc_bposd.hpp"
#include "solvers/v14_magic_state_distill.hpp"
#include "solvers/v15_qite_lanczos.hpp"
#include "solvers/v16_lattice_surgery_cnot.hpp"
#include "solvers/v17_qsp_qsvt.hpp"
#include "solvers/v18_quantum_gibbs_tfd.hpp"
#include "solvers/v19_hhl_linear_solver.hpp"
#include "solvers/v20_color_code_qec.hpp"
#include "solvers/v21_quantum_amplitude_estimation.hpp"
#include "solvers/v22_randomized_benchmarking.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <random>
#include <vector>

extern "C" {

const char* ns_quantum_version(void) {
    return "9.0.0";
}

int32_t ns_quantum_abi_version(void) {
    return 9;
}

int32_t ns_quantum_ghz_statevec(
    int32_t n_qubits,
    double* out_prob_0,
    double* out_prob_all1,
    double* out_norm_err,
    double* out_ms) {
    if (n_qubits < 2 || n_qubits > 22) return -1;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        ns_quantum::v1::Avx2OmpStatevector sv(n_qubits);
        std::vector<ns_quantum::oracle::GateOp> circ;
        circ.reserve(static_cast<size_t>(n_qubits));
        circ.push_back(ns_quantum::oracle::GateOp::h(0));
        for (int q = 0; q + 1 < n_qubits; ++q) {
            circ.push_back(ns_quantum::oracle::GateOp::cnot(q, q + 1));
        }
        sv.apply_circuit(circ);
        const auto t1 = std::chrono::steady_clock::now();

        const size_t dim = sv.dim();
        const double* r = sv.re();
        const double* m = sv.im();
        double norm_sum = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            norm_sum += r[i] * r[i] + m[i] * m[i];
        }
        const double p0 = r[0] * r[0] + m[0] * m[0];
        const double p1 = r[dim - 1] * r[dim - 1] + m[dim - 1] * m[dim - 1];
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (out_prob_0) *out_prob_0 = p0;
        if (out_prob_all1) *out_prob_all1 = p1;
        if (out_norm_err) *out_norm_err = std::abs(norm_sum - 1.0);
        if (out_ms) *out_ms = ms;
        return 0;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_stabilizer_1024(
    int32_t n_qubits,
    int32_t depth,
    uint64_t seed,
    int32_t* out_parity_ok,
    double* out_ms) {
    if (n_qubits < 2 || depth < 1) return -1;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        ns_quantum::v2::StabilizerCHP sim(n_qubits);

        sim.h(0);
        for (int q = 0; q + 1 < n_qubits; ++q) {
            sim.cnot(q, q + 1);
        }
        std::mt19937_64 rng(seed);
        const int first_bit = sim.measure_z(0, rng);
        int parity_ok = 1;
        for (int q = 1; q < n_qubits; ++q) {
            if (sim.measure_z(q, rng) != first_bit) {
                parity_ok = 0;
                break;
            }
        }

        sim.reset();
        for (int d = 0; d < depth; ++d) {
            for (int q = 0; q < n_qubits; ++q) {
                const uint64_t r = rng() % 3ULL;
                if (r == 0) sim.h(q);
                else if (r == 1) sim.s(q);
            }
            const int offset = d & 1;
            for (int q = offset; q + 1 < n_qubits; q += 2) {
                if (rng() & 1ULL) sim.cnot(q, q + 1);
                else sim.cz(q, q + 1);
            }
        }
        const int e0 = sim.expectation_z(0);
        if (e0 < -1 || e0 > 1) parity_ok = 0;

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (out_parity_ok) *out_parity_ok = parity_ok;
        if (out_ms) *out_ms = ms;
        return 0;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_vqe_h2(
    double bond_length_angstrom,
    double* out_energy_ha,
    double* out_exact_ha,
    double* out_err_ha,
    int32_t* out_oracle_passed) {
    try {
        const auto res = ns_quantum::v3::run_vqe_h2(bond_length_angstrom);
        if (out_energy_ha) *out_energy_ha = res.vqe_energy_ha;
        if (out_exact_ha) *out_exact_ha = res.exact_energy_ha;
        if (out_err_ha) *out_err_ha = res.abs_error_ha;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -1;
    }
}

int32_t ns_quantum_surface_code_qec(
    int32_t distance,
    double p_err,
    int32_t shots,
    uint64_t seed,
    double* out_logical_err_rate,
    double* out_codespace_recovery_rate,
    int32_t* out_oracle_passed) {
    if (distance < 3 || (distance % 2) == 0 || shots < 1 || p_err < 0.0 || p_err > 0.5) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v3::run_surface_code_qec(distance, p_err, shots, seed);
        if (out_logical_err_rate) *out_logical_err_rate = res.logical_error_rate;
        if (out_codespace_recovery_rate) *out_codespace_recovery_rate = res.codespace_recovery_rate;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_all_recovered ? 1 : 0;
        return res.oracle_all_recovered ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

// ----------------------------------------------------------------------------
// v2.0.0 C ABI Exports
// ----------------------------------------------------------------------------

int32_t ns_quantum_mps_ghz_50q(
    int32_t n_qubits,
    double* out_zz_0_last,
    double* out_norm_err,
    double* out_max_isometry_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (n_qubits < 2 || n_qubits > 200) return -1;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        ns_quantum::v5::MpsSimulator mps(n_qubits, 16);
        mps.apply_gate(ns_quantum::oracle::GateOp::h(0));
        for (int q = 0; q + 1 < n_qubits; ++q) {
            mps.apply_cnot(q, q + 1);
        }
        mps.canonicalize_left();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto vr = ns_quantum::oracle_v2::verify_mps(mps.sites(), nullptr, true, 1e-11);
        const double zz = ns_quantum::oracle_v2::mps_expectation_zz(mps.sites(), 0, n_qubits - 1);
        const bool ok = vr.passed && (std::abs(zz - 1.0) < 1e-11);

        if (out_zz_0_last) *out_zz_0_last = zz;
        if (out_norm_err) *out_norm_err = vr.norm_error;
        if (out_max_isometry_err) *out_max_isometry_err = vr.max_left_isometry_error;
        if (out_ms) *out_ms = ms;
        if (out_oracle_passed) *out_oracle_passed = ok ? 1 : 0;
        return ok ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_qaoa_maxcut(
    int32_t graph_id,
    int32_t p_layers,
    double* out_expected_cut,
    double* out_opt_cut,
    double* out_approx_ratio,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if ((graph_id != 0 && graph_id != 1) || p_layers < 1 || p_layers > 3) return -1;
    try {
        const auto graph = (graph_id == 0) ? ns_quantum::oracle_v2::petersen_graph_10()
                                           : ns_quantum::oracle_v2::regular3_graph_12();
        const auto res = ns_quantum::v6::run_qaoa_maxcut(graph, p_layers);
        if (out_expected_cut) *out_expected_cut = res.expected_cut;
        if (out_opt_cut) *out_opt_cut = res.exact_c_opt;
        if (out_approx_ratio) *out_approx_ratio = res.approx_ratio;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_noisy_bell_fidelity(
    double p_depol,
    double gamma_t1,
    double lambda_t2,
    double* out_fidelity,
    double* out_purity,
    double* out_trace_err,
    int32_t* out_oracle_passed) {
    if (p_depol < 0.0 || p_depol > 1.0 ||
        gamma_t1 < 0.0 || gamma_t1 > 1.0 ||
        lambda_t2 < 0.0 || lambda_t2 > 1.0) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v4::run_noisy_bell_fidelity(p_depol, gamma_t1, lambda_t2);
        if (out_fidelity) *out_fidelity = res.fidelity;
        if (out_purity) *out_purity = res.purity;
        if (out_trace_err) *out_trace_err = res.trace_error;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

// ----------------------------------------------------------------------------
// v3.0.0 C ABI Exports
// ----------------------------------------------------------------------------

int32_t ns_quantum_shor_factor(
    uint64_t N,
    int32_t t_ancilla,
    uint64_t* out_base_a,
    uint64_t* out_period_r,
    uint64_t* out_factor_p,
    uint64_t* out_factor_q,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (N < 9 || (N % 2ULL) == 0 || N > 63 || t_ancilla < 8 || t_ancilla > 12) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v7::run_shor_factor(N, t_ancilla);
        if (out_base_a) *out_base_a = res.a;
        if (out_period_r) *out_period_r = res.period_r;
        if (out_factor_p) *out_factor_p = res.factor_p;
        if (out_factor_q) *out_factor_q = res.factor_q;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_trotter_tfim(
    int32_t n_qubits,
    double J,
    double h,
    double total_time,
    int32_t steps,
    int32_t order,
    double* out_mag_z0,
    double* out_norm_err,
    double* out_l2_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (n_qubits < 2 || n_qubits > 20 || steps < 1 || (order != 2 && order != 4)) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v8::run_trotter_tfim(
            n_qubits, J, h, total_time, steps, order);
        if (out_mag_z0) *out_mag_z0 = res.mag_z0;
        if (out_norm_err) *out_norm_err = res.norm_error;
        if (out_l2_err) *out_l2_err = res.l2_vs_exact;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_vqe_6q_lih(
    double bond_length_angstrom,
    double* out_energy_ha,
    double* out_exact_ha,
    double* out_err_ha,
    double* out_ms,
    int32_t* out_oracle_passed) {
    try {
        const auto res = ns_quantum::v9::run_vqe_6q_lih(bond_length_angstrom);
        if (out_energy_ha) *out_energy_ha = res.vqe_energy_ha;
        if (out_exact_ha) *out_exact_ha = res.exact_energy_ha;
        if (out_err_ha) *out_err_ha = res.abs_error_ha;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -1;
    }
}

// ----------------------------------------------------------------------------
// v4.0.0 C ABI Exports
// ----------------------------------------------------------------------------

int32_t ns_quantum_qml_param_shift(
    int32_t n_layers,
    int32_t n_train,
    int32_t n_test,
    int32_t epochs,
    uint64_t seed,
    double* out_train_acc,
    double* out_test_acc,
    double* out_final_loss,
    double* out_max_grad_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (n_layers < 1 || n_layers > 6 || n_train < 4 || n_test < 4 || epochs < 1 || epochs > 500) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v10::run_qml_param_shift_classifier(
            n_layers, n_train, n_test, epochs, seed);
        if (out_train_acc) *out_train_acc = res.train_accuracy;
        if (out_test_acc) *out_test_acc = res.test_accuracy;
        if (out_final_loss) *out_final_loss = res.final_loss;
        if (out_max_grad_err) *out_max_grad_err = res.max_grad_err_vs_analytical;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_clifford_t_synth(
    double target_theta,
    double target_eps,
    int32_t* out_t_count,
    int32_t* out_total_gates,
    double* out_spectral_err,
    double* out_unitarity_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (!std::isfinite(target_theta) || !std::isfinite(target_eps) ||
        target_eps <= 1e-10 || target_eps > 1e-2) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v11::synthesize_rz(target_theta, target_eps);
        if (out_t_count) *out_t_count = res.opt_t_count;
        if (out_total_gates) *out_total_gates = res.opt_total_gates;
        if (out_spectral_err) *out_spectral_err = res.spectral_err;
        if (out_unitarity_err) *out_unitarity_err = res.unitarity_err;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_lindblad_rk4(
    int32_t n_qubits,
    double omega_z,
    double omega_x,
    double J,
    double gamma1,
    double gamma_phi,
    double total_time,
    int32_t steps,
    double* out_purity,
    double* out_fidelity,
    double* out_trace_err,
    double* out_ref_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (n_qubits < 1 || n_qubits > 5 || steps < 1 || total_time < 0.0 ||
        gamma1 < 0.0 || gamma_phi < 0.0) {
        return -1;
    }
    try {
        const auto res = (n_qubits == 1)
            ? ns_quantum::v12::run_lindblad_t1_t2_1q(omega_z, gamma1, gamma_phi, total_time, steps)
            : ns_quantum::v12::run_lindblad_multiqubit(
                  "cabi_lindblad", n_qubits, omega_z, omega_x, J, gamma1, gamma_phi,
                  total_time, steps, true);
        if (out_purity) *out_purity = res.purity;
        if (out_fidelity) *out_fidelity = res.target_fidelity;
        if (out_trace_err) *out_trace_err = res.trace_err;
        if (out_ref_err) {
            *out_ref_err = (n_qubits == 1) ? res.linf_vs_exact : res.linf_vs_scalar;
        }
        if (out_ms) *out_ms = res.avx2_omp_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

// ----------------------------------------------------------------------------
// v5.0.0 C ABI Exports
// ----------------------------------------------------------------------------

int32_t ns_quantum_qldpc_bposd(
    int32_t code_id,
    double p_phys,
    int32_t shots,
    uint64_t seed,
    int32_t* out_n,
    int32_t* out_k,
    int32_t* out_d,
    double* out_syndrome_rate,
    double* out_logical_err_rate,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if ((code_id != 0 && code_id != 1) || !std::isfinite(p_phys) ||
        p_phys <= 0.0 || p_phys >= 0.5 || shots < 1 || shots > 100000) {
        return -1;
    }
    try {
        const auto code = (code_id == 0)
            ? ns_quantum::v13::make_bb_72_12_6_code()
            : ns_quantum::v13::make_hgp_130_4_6_code();
        const auto res = ns_quantum::v13::run_qldpc_mc_omp(code, p_phys, shots, seed);
        if (out_n) *out_n = res.n;
        if (out_k) *out_k = res.k;
        if (out_d) *out_d = res.d;
        if (out_syndrome_rate) *out_syndrome_rate = res.syndrome_satisfaction_rate;
        if (out_logical_err_rate) *out_logical_err_rate = res.logical_error_rate;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_magic_state_distill(
    double p_in,
    int32_t mc_shots,
    uint64_t seed,
    double* out_p_acc_r1,
    double* out_p_out_r1,
    double* out_p_out_r2,
    double* out_overhead_r1,
    double* out_overhead_r2,
    double* out_err_vs_oracle,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (!std::isfinite(p_in) || p_in <= 0.0 || p_in >= 0.14 ||
        mc_shots < 1 || mc_shots > 10000000) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v14::run_magic_state_distill(p_in, mc_shots, seed, true);
        if (out_p_acc_r1) *out_p_acc_r1 = res.p_acc_r1;
        if (out_p_out_r1) *out_p_out_r1 = res.p_out_r1;
        if (out_p_out_r2) *out_p_out_r2 = res.p_out_r2;
        if (out_overhead_r1) *out_overhead_r1 = res.overhead_r1;
        if (out_overhead_r2) *out_overhead_r2 = res.overhead_r2;
        if (out_err_vs_oracle) *out_err_vs_oracle = res.p_out_err_vs_oracle;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

// ----------------------------------------------------------------------------
// v6.0.0 C ABI Exports
// ----------------------------------------------------------------------------

int32_t ns_quantum_qite_lanczos(
    int32_t model_id,
    int32_t n_qubits,
    double J,
    double h,
    double dtau,
    int32_t n_steps,
    double* out_final_energy,
    double* out_exact_energy,
    double* out_energy_err,
    double* out_residual,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if ((model_id != 0 && model_id != 1) || n_qubits < 2 || n_qubits > 14 ||
        !std::isfinite(J) || !std::isfinite(h) || !std::isfinite(dtau) ||
        dtau <= 0.0 || n_steps < 2 || n_steps > 500) {
        return -1;
    }
    try {
        const auto model = (model_id == 0)
            ? ns_quantum::oracle_v6::SpinModel::HeisenbergXXX
            : ns_quantum::oracle_v6::SpinModel::TFIM;
        const ns_quantum::oracle_v6::SpinChainSpec spec{model, n_qubits, J, h, false};
        const int stride = std::max(1, n_steps / 15);
        const auto res = ns_quantum::v15::run_qite_lanczos(spec, dtau, n_steps, stride, true);
        if (out_final_energy) *out_final_energy = res.final_energy;
        if (out_exact_energy) *out_exact_energy = res.exact_energy;
        if (out_energy_err) *out_energy_err = res.energy_error;
        if (out_residual) *out_residual = res.eigenstate_residual;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_lattice_surgery_cnot(
    int32_t distance,
    int32_t shots,
    uint64_t seed,
    int32_t* out_n_qubits,
    int32_t* out_basis_passed,
    int32_t* out_bell_z1z2,
    int32_t* out_bell_x1x2,
    double* out_stab_invariance_rate,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (distance < 3 || (distance % 2) == 0 || distance > 11 || shots < 1 || shots > 10000) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v16::run_lattice_surgery_suite(distance, shots, seed, true);
        if (out_n_qubits) *out_n_qubits = res.n_qubits;
        if (out_basis_passed) *out_basis_passed = res.basis_passed_count;
        if (out_bell_z1z2) *out_bell_z1z2 = res.bell_z1z2;
        if (out_bell_x1x2) *out_bell_x1x2 = res.bell_x1x2;
        if (out_stab_invariance_rate) *out_stab_invariance_rate = res.stabilizer_invariance_rate;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

// ----------------------------------------------------------------------------
// v7.0.0 C ABI Exports
// ----------------------------------------------------------------------------

int32_t ns_quantum_qsp_qsvt(
    int32_t target_id,
    double param,
    int32_t degree,
    double max_allowed_error,
    int32_t* out_degree,
    int32_t* out_iterations,
    double* out_max_approx_err,
    double* out_max_unitarity_err,
    double* out_max_pq_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (target_id < 0 || target_id > 2 || !std::isfinite(param) || param <= 0.0 ||
        degree < 0 || degree > 128 || !std::isfinite(max_allowed_error) ||
        max_allowed_error <= 0.0) {
        return -1;
    }
    if (target_id == 1 && param <= 1.0) {
        return -1;
    }
    try {
        const auto target = static_cast<ns_quantum::oracle_v7::QspTarget>(target_id);
        const auto res = ns_quantum::v17::synthesize_qsp_phases(
            target, param, degree, max_allowed_error);
        if (out_degree) *out_degree = res.degree;
        if (out_iterations) *out_iterations = res.iterations;
        if (out_max_approx_err) *out_max_approx_err = res.max_approx_err;
        if (out_max_unitarity_err) *out_max_unitarity_err = res.max_unitarity_err;
        if (out_max_pq_err) *out_max_pq_err = res.max_pq_err;
        if (out_ms) *out_ms = res.synth_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_gibbs_thermal(
    int32_t model_id,
    int32_t n_qubits,
    double J,
    double h,
    double beta,
    double* out_free_energy,
    double* out_internal_energy,
    double* out_entropy,
    double* out_specific_heat,
    double* out_frobenius_err,
    double* out_tfd_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if ((model_id != 0 && model_id != 1) || n_qubits < 2 || n_qubits > 8 ||
        !std::isfinite(J) || !std::isfinite(h) || !std::isfinite(beta) || beta <= 0.0) {
        return -1;
    }
    try {
        const auto model = (model_id == 0)
            ? ns_quantum::oracle_v7::SpinModel::HeisenbergXXX
            : ns_quantum::oracle_v7::SpinModel::TFIM;
        const ns_quantum::oracle_v7::SpinChainSpec spec{model, n_qubits, J, h, false};
        const bool build_dm = (n_qubits <= 6);
        const auto res = ns_quantum::v18::run_gibbs_thermalizer(spec, beta, true, build_dm);
        if (out_free_energy) *out_free_energy = res.free_energy;
        if (out_internal_energy) *out_internal_energy = res.internal_energy;
        if (out_entropy) *out_entropy = res.entropy;
        if (out_specific_heat) *out_specific_heat = res.specific_heat;
        if (out_frobenius_err) *out_frobenius_err = res.frobenius_err;
        if (out_tfd_err) *out_tfd_err = res.tfd_partial_trace_err;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

// ----------------------------------------------------------------------------
// v8.0.0 C ABI Exports
// ----------------------------------------------------------------------------

int32_t ns_quantum_hhl_solve(
    int32_t n_sys,
    int32_t n_clock,
    double diag_shift,
    int32_t rhs_mode,
    double* out_condition_number,
    double* out_fidelity,
    double* out_residual,
    double* out_unitarity_err,
    double* out_p_ancilla_1,
    double* out_ancilla_prob_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if (n_sys < 1 || n_sys > 3 || n_clock < 6 || n_clock > 10 ||
        !std::isfinite(diag_shift) || diag_shift <= 1.05 ||
        rhs_mode < 0 || rhs_mode > 2) {
        return -1;
    }
    try {
        const auto prob = ns_quantum::oracle_v8::make_poisson_1d_problem(
            n_sys, diag_shift, rhs_mode);
        const auto res = ns_quantum::v19::solve_hhl_exact(prob, n_clock, true);
        if (out_condition_number) *out_condition_number = res.condition_number;
        if (out_fidelity) *out_fidelity = res.fidelity;
        if (out_residual) *out_residual = res.normalized_residual;
        if (out_unitarity_err) *out_unitarity_err = res.max_unitarity_err;
        if (out_p_ancilla_1) *out_p_ancilla_1 = res.p_ancilla_1;
        if (out_ancilla_prob_err) *out_ancilla_prob_err = res.ancilla_prob_err;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_color_code_bench(
    int32_t distance,
    double p_phys,
    int32_t shots,
    uint64_t seed,
    int32_t* out_n_qubits,
    int32_t* out_k_logical,
    double* out_logical_err_rate,
    double* out_syndrome_rate,
    double* out_weight_t_recovery_rate,
    double* out_transversal_fid_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if ((distance != 3 && distance != 5) ||
        !std::isfinite(p_phys) || p_phys <= 0.0 || p_phys >= 0.5 ||
        shots < 100 || shots > 5000000) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v20::run_color_code_eval(
            distance, p_phys, shots, seed, true);
        if (out_n_qubits) *out_n_qubits = res.n_qubits;
        if (out_k_logical) *out_k_logical = res.k_logical;
        if (out_logical_err_rate) *out_logical_err_rate = res.logical_err_rate;
        if (out_syndrome_rate) *out_syndrome_rate = res.syndrome_satisfaction_rate;
        if (out_weight_t_recovery_rate) *out_weight_t_recovery_rate = res.weight_t_recovery_rate;
        if (out_transversal_fid_err) *out_transversal_fid_err = res.transversal_max_fid_err;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

// ----------------------------------------------------------------------------
// v9.0.0 C ABI Exports
// ----------------------------------------------------------------------------

int32_t ns_quantum_amplitude_estimation(
    int32_t problem_id,
    int32_t n_index_qubits,
    int32_t m_eval_qubits,
    double strike,
    double iqae_eps,
    uint64_t seed,
    double* out_exact_amplitude,
    double* out_qae_amplitude,
    double* out_qae_err,
    double* out_iqae_amplitude,
    double* out_iqae_err,
    double* out_unitarity_err,
    double* out_eigenvalue_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if ((problem_id != 0 && problem_id != 1) ||
        n_index_qubits < 1 || n_index_qubits > 6 ||
        m_eval_qubits < 4 || m_eval_qubits > 11 ||
        !std::isfinite(strike) || strike <= 0.0 ||
        !std::isfinite(iqae_eps) || iqae_eps <= 0.0 || iqae_eps > 0.2) {
        return -1;
    }
    try {
        const auto spec = (problem_id == 0)
            ? ns_quantum::oracle_v9::make_sin2_quadrature_problem(n_index_qubits)
            : ns_quantum::oracle_v9::make_european_call_problem(
                  n_index_qubits, 100.0, strike, 0.05, 0.20, 1.0);
        const auto res = ns_quantum::v21::run_canonical_qae(
            spec, m_eval_qubits, true, iqae_eps, seed, true);
        if (out_exact_amplitude) *out_exact_amplitude = res.exact_amplitude;
        if (out_qae_amplitude) *out_qae_amplitude = res.qae_amplitude;
        if (out_qae_err) *out_qae_err = res.qae_amplitude_err;
        if (out_iqae_amplitude) *out_iqae_amplitude = res.iqae_amplitude;
        if (out_iqae_err) *out_iqae_err = res.iqae_err;
        if (out_unitarity_err) *out_unitarity_err = res.grover_unitarity_err;
        if (out_eigenvalue_err) *out_eigenvalue_err = res.eigenvalue_err;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

int32_t ns_quantum_rb_ptm_bench(
    int32_t n_qubits,
    double p_depol,
    double gamma_amp,
    double over_rot_rad,
    int32_t n_sequences,
    uint64_t seed,
    double* out_fit_p,
    double* out_exact_p,
    double* out_fit_avg_fidelity,
    double* out_exact_avg_fidelity,
    double* out_avg_fidelity_err,
    double* out_choi_min_eig,
    double* out_choi_tp_err,
    double* out_ms,
    int32_t* out_oracle_passed) {
    if ((n_qubits != 1 && n_qubits != 2) ||
        !std::isfinite(p_depol) || p_depol < 0.0 || p_depol >= 0.5 ||
        !std::isfinite(gamma_amp) || gamma_amp < 0.0 || gamma_amp >= 0.5 ||
        !std::isfinite(over_rot_rad) ||
        n_sequences < 16 || n_sequences > 10000) {
        return -1;
    }
    try {
        const auto res = ns_quantum::v22::run_clifford_rb(
            n_qubits, p_depol, gamma_amp, over_rot_rad, n_sequences, seed, nullptr, true);
        if (out_fit_p) *out_fit_p = res.fit_p;
        if (out_exact_p) *out_exact_p = res.exact_p;
        if (out_fit_avg_fidelity) *out_fit_avg_fidelity = res.fit_avg_fidelity;
        if (out_exact_avg_fidelity) *out_exact_avg_fidelity = res.exact_avg_fidelity;
        if (out_avg_fidelity_err) *out_avg_fidelity_err = res.avg_fidelity_err;
        if (out_choi_min_eig) *out_choi_min_eig = res.choi_min_eigenvalue;
        if (out_choi_tp_err) *out_choi_tp_err = res.choi_tp_err;
        if (out_ms) *out_ms = res.elapsed_ms;
        if (out_oracle_passed) *out_oracle_passed = res.oracle_passed ? 1 : 0;
        return res.oracle_passed ? 0 : -3;
    } catch (const std::exception&) {
        return -2;
    }
}

} // extern "C"

#include "cabi/northstar_quantum_cabi.h"

#include "oracle/quantum_oracle.hpp"
#include "solvers/v1_avx2_omp_statevec.hpp"
#include "solvers/v2_stabilizer_chp.hpp"
#include "solvers/v3_vqe_and_qec.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <random>
#include <vector>

extern "C" {

const char* ns_quantum_version(void) {
    return "1.0.0";
}

int32_t ns_quantum_abi_version(void) {
    return 1;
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

        // Step 1: Prepare n-qubit GHZ state and verify exact Z-basis correlation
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

        // Step 2: Run depth layers of random Clifford gates (H, S, CNOT, CZ)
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
        // Sample expectation of qubit 0 to prevent dead-code elimination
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

} // extern "C"

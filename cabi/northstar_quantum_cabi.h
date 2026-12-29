#ifndef NORTHSTAR_QUANTUM_CABI_H
#define NORTHSTAR_QUANTUM_CABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Returns semantic version string ("1.0.0")
const char* ns_quantum_version(void);

// Returns ABI integer version (1)
int32_t ns_quantum_abi_version(void);

// Runs v1 AVX2+OpenMP GHZ statevector simulation on n_qubits (2..22).
// Writes P(|0...0>), P(|1...1>), |norm - 1|, and elapsed ms. Returns 0 on success.
int32_t ns_quantum_ghz_statevec(
    int32_t n_qubits,
    double* out_prob_0,
    double* out_prob_all1,
    double* out_norm_err,
    double* out_ms);

// Runs v2 bit-packed AVX2/uint64 CHP stabilizer simulation on n_qubits (e.g. 1024).
// Prepares GHZ state + checks Z-basis parity correlations, then runs depth layers
// of random Clifford gates. Writes out_parity_ok (1 if all GHZ qubits match) and elapsed ms.
int32_t ns_quantum_stabilizer_1024(
    int32_t n_qubits,
    int32_t depth,
    uint64_t seed,
    int32_t* out_parity_ok,
    double* out_ms);

// Runs v3 4-qubit H2 Jordan-Wigner VQE optimizer at bond_length_angstrom
// (supported: 0.735, 1.000, 1.500, 2.000) and validates against frozen oracle.
// Returns 0 on success.
int32_t ns_quantum_vqe_h2(
    double bond_length_angstrom,
    double* out_energy_ha,
    double* out_exact_ha,
    double* out_err_ha,
    int32_t* out_oracle_passed);

// Runs v3 planar surface-code QEC Monte Carlo at odd distance >= 3, physical X-error
// rate p_err, and shots trials, validating 100% of shots against frozen oracle.
// Returns 0 on success.
int32_t ns_quantum_surface_code_qec(
    int32_t distance,
    double p_err,
    int32_t shots,
    uint64_t seed,
    double* out_logical_err_rate,
    double* out_codespace_recovery_rate,
    int32_t* out_oracle_passed);

#ifdef __cplusplus
}
#endif

#endif // NORTHSTAR_QUANTUM_CABI_H

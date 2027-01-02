#ifndef NORTHSTAR_QUANTUM_CABI_H
#define NORTHSTAR_QUANTUM_CABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Returns semantic version string ("9.0.0")
const char* ns_quantum_version(void);

// Returns ABI integer version (9; 100% backwards-compatible with all v1-v8 symbols)
int32_t ns_quantum_abi_version(void);

// ----------------------------------------------------------------------------
// v1.0.0 Symbols (preserved 100% backwards-compatible)
// ----------------------------------------------------------------------------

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

// ----------------------------------------------------------------------------
// v2.0.0 Symbols
// ----------------------------------------------------------------------------

// Runs v5 50-qubit (or configurable n_qubits >= 2) MPS GHZ simulation,
// verifies left-canonical isometry, unit norm, and exact <Z_0 Z_{n-1}> = 1.0
// via the frozen v2 oracle. Returns 0 on success.
int32_t ns_quantum_mps_ghz_50q(
    int32_t n_qubits,
    double* out_zz_0_last,
    double* out_norm_err,
    double* out_max_isometry_err,
    double* out_ms,
    int32_t* out_oracle_passed);

// Runs v6 QAOA Max-Cut optimizer (p_layers in 1..3) on:
//   graph_id == 0: 10-node Petersen graph (exact C_opt = 12)
//   graph_id == 1: 12-node 3-regular Mobius ladder M_12 (exact C_opt = 16)
// Validates against the frozen v2 oracle. Returns 0 on success.
int32_t ns_quantum_qaoa_maxcut(
    int32_t graph_id,
    int32_t p_layers,
    double* out_expected_cut,
    double* out_opt_cut,
    double* out_approx_ratio,
    double* out_ms,
    int32_t* out_oracle_passed);

// Runs v4 AVX2+FMA+OpenMP noisy density-matrix Bell-state simulation under
// Depolarizing (p_depol), Amplitude-Damping T1 (gamma_t1), and Phase-Damping T2
// (lambda_t2) channels on both qubits, validated against frozen v2 CPTP/Kraus oracle.
// Returns 0 on success.
int32_t ns_quantum_noisy_bell_fidelity(
    double p_depol,
    double gamma_t1,
    double lambda_t2,
    double* out_fidelity,
    double* out_purity,
    double* out_trace_err,
    int32_t* out_oracle_passed);

// ----------------------------------------------------------------------------
// v3.0.0 Symbols
// ----------------------------------------------------------------------------

// Runs v7 Shor Quantum Period-Finding + Continued Fractions factorization for
// odd composite N (e.g. 15, 21, 35) with t_ancilla counting qubits (8..12).
// Validated against frozen v3 oracle. Returns 0 on success.
int32_t ns_quantum_shor_factor(
    uint64_t N,
    int32_t t_ancilla,
    uint64_t* out_base_a,
    uint64_t* out_period_r,
    uint64_t* out_factor_p,
    uint64_t* out_factor_q,
    double* out_ms,
    int32_t* out_oracle_passed);

// Runs v8 AVX2+FMA+OpenMP 2nd-order or 4th-order Suzuki-Trotter 1D TFIM
// spin-chain dynamics (n_qubits in 2..20, order in {2, 4}).
// For n_qubits <= 10, validates against exact Krylov/Taylor evolution in frozen
// v3 oracle. Returns 0 on success.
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
    int32_t* out_oracle_passed);

// Runs v9 6-qubit minimal-basis LiH VQE ground-state optimizer at
// bond_length_angstrom (supported: 1.60, 2.50 A) and validates against
// exact 64x64 diagonalization in frozen v3 oracle. Returns 0 on success.
int32_t ns_quantum_vqe_6q_lih(
    double bond_length_angstrom,
    double* out_energy_ha,
    double* out_exact_ha,
    double* out_err_ha,
    double* out_ms,
    int32_t* out_oracle_passed);

// ----------------------------------------------------------------------------
// v4.0.0 Symbols
// ----------------------------------------------------------------------------

// Runs v10 6-qubit QML exact parameter-shift Variational Quantum Classifier
// on synthetic nonlinear parity benchmark with AVX2+OpenMP batched gradients.
// Validates exact gradient (< 1e-12) against frozen v4 oracle. Returns 0 on success.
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
    int32_t* out_oracle_passed);

// Runs v11 Ross-Selinger Clifford+T fault-tolerant gate synthesis for Rz(target_theta)
// within spectral error target_eps (e.g. 1e-6), plus algebraic peephole T-cancellation.
// Validates spectral error & exact unitarity against frozen v4 oracle. Returns 0 on success.
int32_t ns_quantum_clifford_t_synth(
    double target_theta,
    double target_eps,
    int32_t* out_t_count,
    int32_t* out_total_gates,
    double* out_spectral_err,
    double* out_unitarity_err,
    double* out_ms,
    int32_t* out_oracle_passed);

// Runs v12 AVX2+OpenMP Lindblad open-system master equation RK4 solver for
// n_qubits in 1..5. For n_qubits == 1, validates against exact analytical T1/T2
// Bloch evolution (< 1e-11); for n_qubits >= 2, validates trace/Hermiticity/PSD
// (< 1e-14) and AVX2+OMP vs scalar match (< 1e-12). Returns 0 on success.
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
    int32_t* out_oracle_passed);

// ----------------------------------------------------------------------------
// v5.0.0 Symbols
// ----------------------------------------------------------------------------

// Runs v13 OpenMP Quantum LDPC BP+OSD Monte-Carlo decoder on:
//   code_id == 0: [[72, 12, 6]] Bivariate Bicycle code (Bravyi et al., Nature 2024)
//   code_id == 1: [[130, 4, 6]] Hypergraph Product code (Tillich-Zemor)
// Validates CSS orthogonality, 100% syndrome satisfaction, and p_L < p_phys
// against frozen v5 oracle. Returns 0 on success.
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
    int32_t* out_oracle_passed);

// Runs v14 15-to-1 Bravyi-Kitaev Magic-State Distillation ([[15, 1, 3]] Reed-Muller
// CSS stabilizer projector + 2-round 225-to-1 cascade + bit-packed MC).
// Validates exact P_acc, p_out_r1, p_out_r2 (< 1e-12) and T-factory overhead
// against frozen v5 oracle. Returns 0 on success.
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
    int32_t* out_oracle_passed);

// ----------------------------------------------------------------------------
// v6.0.0 Symbols
// ----------------------------------------------------------------------------

// Runs v15 AVX2+OpenMP Quantum Imaginary Time Evolution (QITE) & Quantum Lanczos
// ground-state solver on:
//   model_id == 0: 1D Heisenberg XXX spin chain (n_qubits in 2..14)
//   model_id == 1: 1D Transverse-Field Ising Model (TFIM, n_qubits in 2..14)
// For n_qubits <= 8, validates against exact 2^n x 2^n diagonalization, monotonic
// energy descent, Rayleigh-Ritz variational bound, and residual in frozen v6 oracle.
// Returns 0 on success.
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
    int32_t* out_oracle_passed);

// Runs v16 Fault-Tolerant Surface-Code Lattice-Surgery CNOT (XX/ZZ merge & split)
// in the symplectic CHP stabilizer formalism for odd distance >= 3 (e.g. d=3,5,7;
// N = 2*d^2 + d physical qubits). Verifies all 4 basis states, |+0> Bell creation
// (<Z_1 Z_2>=+1, <X_1 X_2>=+1), and 100% post-split stabilizer invariance against
// frozen v6 oracle across randomized OpenMP shots. Returns 0 on success.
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
    int32_t* out_oracle_passed);

// ----------------------------------------------------------------------------
// v7.0.0 Symbols
// ----------------------------------------------------------------------------

// Runs v17 Quantum Signal Processing (QSP) / QSVT symmetric phase-angle
// synthesizer & SU(2) verifier for:
//   target_id == 0: Jacobi-Anger Hamiltonian simulation f(x) = cos(param * x)
//   target_id == 1: QSVT / HHL matrix inversion f(x) = 1/(2*param*x) on [-1,-1/p]U[1/p,1]
//   target_id == 2: Eigenvalue sign/threshold filter f(x) = 0.9 * erf(param * x)
// Validates SU(2) unitarity (< 1e-13), |P|^2 + (1-x^2)|Q|^2 = 1 (< 1e-13),
// polynomial parity, and sup-norm approximation error against frozen v7 oracle.
// Returns 0 on success.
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
    int32_t* out_oracle_passed);

// Runs v18 AVX2+OpenMP Quantum Gibbs State (rho_beta = exp(-beta H) / Z) &
// Thermofield-Double (|TFD(beta)>) thermalizer on:
//   model_id == 0: 1D Heisenberg XXX spin chain (n_qubits in 2..8)
//   model_id == 1: 1D Transverse-Field Ising Model (TFIM, n_qubits in 2..8)
// For n_qubits <= 6, builds full rho_beta & |TFD(beta)> and verifies trace,
// Hermiticity, PSD, Helmholtz free energy, entropy, specific heat, Frobenius
// match (< 1e-11), and TFD partial trace against frozen v7 ED oracle.
// For n_qubits == 8, verifies exact Chebyshev thermal expectations against ED.
// Returns 0 on success.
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
    int32_t* out_oracle_passed);

// ----------------------------------------------------------------------------
// v8.0.0 Symbols
// ----------------------------------------------------------------------------

// Runs v19 Exact HHL Quantum Linear Solver on a 1D Poisson SPD system of
// dimension N = 2^n_sys (n_sys in 1..3 -> 2x2, 4x4, 8x8) with n_clock QPE
// qubits (6..10), diagonal shift diag_shift (> 1.0), and rhs_mode (0..2).
// Validates fidelity (> 0.999), normalized residual (< 1e-2), stage unitarity
// (< 1e-12), and exact ancilla |1> probability match (< 1e-12) against frozen
// v8 oracle. Returns 0 on success.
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
    int32_t* out_oracle_passed);

// Runs v20 Certified 2D Triangular Color-Code ([[7,1,3]] for distance==3,
// [[19,1,5]] for distance==5) QEC & Transversal Logic benchmark under
// depolarizing noise p_phys in (0, 0.5) for shots Monte-Carlo trials.
// Validates CSS orthogonality, exact distance, transversal H/S/CNOT & |T>
// injection (< 1e-14), exhaustive weight-t recovery (100%), and syndrome
// satisfaction (100%) against frozen v8 oracle. Returns 0 on success.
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
    int32_t* out_oracle_passed);

// ----------------------------------------------------------------------------
// v9.0.0 Symbols
// ----------------------------------------------------------------------------

// Runs v21 Certified Canonical & Iterative Quantum Amplitude Estimation (QAE/IQAE):
//   problem_id == 0: Numerical quadrature int_0^1 sin^2(x) dx
//   problem_id == 1: European Call Option payoff (S0=100, K=strike, r=0.05, sigma=0.20, T=1.0)
// Validates Grover unitarity (< 1e-13), eigenvalues (< 1e-13), Brassard bound, and IQAE
// against frozen v9 oracle. Returns 0 on success.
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
    int32_t* out_oracle_passed);

// Runs v22 Certified 1-Qubit or 2-Qubit Clifford Randomized Benchmarking (RB) +
// PTM/Choi CPTP Process Verification under depolarizing (p_depol), amplitude-damping
// (gamma_amp), and coherent over-rotation (over_rot_rad) noise.
// Validates Choi CP (lambda_min >= -1e-12), TP (< 1e-13), and RB decay rate match
// to analytical F_avg (< 5e-3) against frozen v9 oracle. Returns 0 on success.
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
    int32_t* out_oracle_passed);

#ifdef __cplusplus
}
#endif

#endif // NORTHSTAR_QUANTUM_CABI_H

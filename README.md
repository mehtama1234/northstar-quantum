# NorthStar-Quantum v3.0.0

Hardware-verified, self-contained C++20 Quantum Simulation, QPE & Shor Period-Finding, 1D TFIM Suzuki-Trotter Dynamics, 6-Qubit Molecular VQE, Noisy Kraus Decoherence, 50-Qubit MPS Tensor Networks, QAOA Max-Cut & Quantum Error Correction (QEC) library for x86_64 AVX2/FMA CPUs with **Triple Frozen FP64 Oracles ("No Self-Grading" Contract)**, unified backwards-compatible C ABI v3 (`libnorthstar_quantum.so`), zero-dependency Python `ctypes` SDK, and Zero-CDN SVG dashboard.

## Architecture & Strict "No Self-Grading" Contract

1. **Frozen v1 FP64 Quantum & QEC Oracle ([`oracle/quantum_oracle.hpp`](oracle/quantum_oracle.hpp), locked in [`ORACLE.sha256`](ORACLE.sha256) — untouched bit-exact from v1.0.0)**
   - **Exact Statevector Oracle:** verifies finiteness, exact normalization `|sum |psi_i|^2 - 1.0| < 1e-12`, and `||psi_solver - psi_oracle||_inf < 1e-12` against a scalar FP64 reference.
   - **Exact Quantum Chemistry Oracle (H2 4-Qubit Jordan-Wigner STO-3G):** evaluates `<psi|H_H2(R)|psi>` directly from the 15-term Pauli Hamiltonian, computes `E_exact` via an independent `16x16` Jacobi symmetric eigensolver, and enforces `E >= E_exact - 1e-12` and `|E - E_exact| < 1e-6 Ha`.
   - **Exact Planar Surface-Code QEC Oracle:** verifies 100% syndrome satisfaction `H_Z * (e ^ c) == 0 (mod 2)` and exact logical X parity `L_Z * (e ^ c) (mod 2)` on `d x d` planar lattices.
   - Validated by **18 adversarial & positive tests** in [`tests/test_oracle.cpp`](tests/test_oracle.cpp).

2. **Frozen v2 FP64 Noisy-Kraus, MPS & QAOA Oracle ([`oracle/quantum_v2_oracle.hpp`](oracle/quantum_v2_oracle.hpp), locked in [`ORACLE_V2.sha256`](ORACLE_V2.sha256) — untouched bit-exact from v2.0.0)**
   - **CPTP Density-Matrix & Kraus Decoherence Oracle:** verifies trace preservation (`|Tr(rho) - 1.0| < 1e-12`), Hermiticity (`||rho - rho^dagger||_inf < 1e-12`), Positive Semidefiniteness (`min_eig(rho) >= -1e-11`), purity bounds, and exact Kraus channel match (`||rho_solver - rho_oracle||_inf < 1e-12`) for Depolarizing, `T1`, and `T2`.
   - **50-Qubit MPS Tensor-Network Oracle:** verifies left-canonical isometry (`< 1e-11`), exact MPS norm (`< 1e-11`), exact `<Z_i Z_j>`, and exact dense-statevector cross-check on `n = 12` (`< 1e-11`).
   - **QAOA Max-Cut Oracle:** independently computes exact brute-force optimal Max-Cut `C_opt` (`n <= 12`) and exact expected cut `<C> = <psi|H_C|psi>`, rejecting overstated cuts (`<C> > C_opt + 1e-12`).
   - Validated by **18 adversarial & positive tests** in [`tests/test_v2_oracle.cpp`](tests/test_v2_oracle.cpp).

3. **Frozen v3 FP64 QPE/Shor, TFIM Dynamics & 6-Qubit VQE Oracle ([`oracle/quantum_v3_oracle.hpp`](oracle/quantum_v3_oracle.hpp), locked in [`ORACLE_V3.sha256`](ORACLE_V3.sha256))**
   - **QPE & Shor Period-Finding Verifier:** independently verifies minimal modular period `r > 0` (`a^r mod N == 1` and `a^k mod N != 1` for all `0 < k < r`), non-trivial prime factorization `p * q == N` (`1 < p, q < N`, both prime), and exact QPE eigenphase `|phi_est - phi_exact| < 1 / 2^(t-1)`.
   - **1D Transverse-Field Ising Model (TFIM) Exact Krylov/Taylor Dynamics Verifier:** independently computes exact `|psi_exact(t)> = exp(-i H_TFIM t) |psi(0)>` via substep-scaled Taylor matrix-vector propagation (`< 1e-13`), verifying `|norm - 1| < 1e-12`, energy conservation `|<H(t)> - <H(0)>| < 1e-11`, and exact Trotter-Suzuki convergence orders (`2nd-order O(dt^2)` and `4th-order Forest-Ruth/Yoshida O(dt^4)`).
   - **6-Qubit Molecular Chemistry VQE Oracle (`64x64` LiH Pauli Hamiltonian):** independently computes exact ground-state energy `E_exact` via `64x64` cyclic Jacobi symmetric eigensolver, verifying variational bound `E_vqe >= E_exact - 1e-12` and chemical accuracy `|E_vqe - E_exact| < 1e-5 Ha`.
   - Validated by **18 adversarial & positive tests** in [`tests/test_v3_oracle.cpp`](tests/test_v3_oracle.cpp).

4. **Evolved C++20 Solvers (`v0` – `v9`)**
   - `v0`–`v3` (v1.0.0): Scalar AoS statevector, AVX2+FMA+OpenMP statevector, 1,024-qubit CHP stabilizer, 4-qubit H2 VQE & Planar Surface-Code MWPM QEC.
   - `v4`–`v6` (v2.0.0): AVX2+FMA+OpenMP Noisy Density-Matrix Kraus simulator, 50-qubit Mixed-Canonical MPS simulator, QAOA (`p = 1..3`) Max-Cut optimizer.
   - [`solvers/v7_qpe_shor.hpp`](solvers/v7_qpe_shor.hpp): **QPE (`t = 8..10`) & Shor's Quantum Period-Finding** factoring `N = 15 (3x5)`, `N = 21 (3x7)`, and `N = 35 (5x7)` via exact gate-level Inverse QFT + continued-fractions post-processing.
   - [`solvers/v8_trotter_ising.hpp`](solvers/v8_trotter_ising.hpp): **AVX2+FMA+OpenMP 2nd-Order & 4th-Order Suzuki-Trotter 1D TFIM Spin-Chain Dynamics** (`n = 8, 12, 16`) with cache-blocked low-qubit `RX` fusion and precomputed diagonal `H_ZZ` tables.
   - [`solvers/v9_vqe_6qubit_lih.hpp`](solvers/v9_vqe_6qubit_lih.hpp): **6-Qubit Minimal-Basis `LiH` VQE Optimizer** using an exact symmetry-preserving Jordan-Wigner fermionic Givens / Natural-Orbital UCCSD circuit + BFGS (`|E_vqe - E_exact| <= 1.51e-14 Ha`).

5. **Unified C ABI v3 & Zero-Dependency Python SDK**
   - [`cabi/northstar_quantum_cabi.h`](cabi/northstar_quantum_cabi.h) / [`cabi/northstar_quantum_cabi.cpp`](cabi/northstar_quantum_cabi.cpp) compiled to `lib/libnorthstar_quantum.so` (`-std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror`, 0 warnings).
   - `ns_quantum_version()` -> `"3.0.0"`, `ns_quantum_abi_version()` -> `3` (100% backwards-compatible with all v1 & v2 symbols).
   - v1 exports: `ns_quantum_ghz_statevec`, `ns_quantum_stabilizer_1024`, `ns_quantum_vqe_h2`, `ns_quantum_surface_code_qec`.
   - v2 exports: `ns_quantum_mps_ghz_50q`, `ns_quantum_qaoa_maxcut`, `ns_quantum_noisy_bell_fidelity`.
   - v3 exports: `ns_quantum_shor_factor`, `ns_quantum_trotter_tfim`, `ns_quantum_vqe_6q_lih`.
   - Zero-dep Python `ctypes` wrapper in [`python/northstar_quantum/__init__.py`](python/northstar_quantum/__init__.py), verified by [`tests/test_cabi_v1.py`](tests/test_cabi_v1.py), [`tests/test_cabi_v2.py`](tests/test_cabi_v2.py), and [`tests/test_cabi_v3.py`](tests/test_cabi_v3.py).

## Measured Silicon Results (4-Core x86_64 AVX2/FMA, `gpu_measured: false`)

Full hardware-verified outputs are stored in [`results/quantum_v1_results.json`](results/quantum_v1_results.json), [`results/quantum_v2_results.json`](results/quantum_v2_results.json), and [`results/quantum_v3_results.json`](results/quantum_v3_results.json), and rendered in the Zero-CDN dashboard [`site/index.html`](site/index.html).

### v3.0.0 Benchmarks

#### 1. v7 QPE (`t = 8..10`) & Shor Quantum Period-Finding (`N = 15, 21, 35`)

| Composite `N` | Counting `t` (Total Qubits) | Base `a`, Period `r` | Prime Factors | Time | Oracle |
|---|---:|---|---|---:|---|
| `N = 15` | `t = 8` (`12q`) | `a = 2, r = 4` | **`3 x 5 = 15`** | `0.180 ms` | PASS |
| `N = 21` | `t = 9` (`14q`) | `a = 2, r = 6` | **`3 x 7 = 21`** | `1.274 ms` | PASS |
| `N = 35` | `t = 10` (`16q`) | `a = 2, r = 12` | **`5 x 7 = 35`** | `3.808 ms` | PASS |

#### 2. v8 1D TFIM Suzuki-Trotter Dynamics (`O(dt^2)` vs `O(dt^4)` & AVX2+OMP Scaling)

- **Exact Krylov Convergence (`n = 8, t = 1.0`):** 2nd-order measured slope = **`2.002`**, 4th-order Forest-Ruth/Yoshida measured slope = **`3.988`**, 4th-order min `L2` error = **`1.15e-08`** (`<< 1e-7` gate).

| Qubits (Amps) | Integrator | Scalar | `v8` AVX2+OMP | Speedup | `L_inf` vs Scalar | Oracle |
|---|---|---:|---:|---:|---:|---|
| `n = 8` (`256`) | S4 (100 steps) | `8.35 ms` | `0.82 ms` | **`10.15x`** | `3.10e-16` | PASS |
| `n = 12` (`4,096`) | S4 (40 steps) | `95.79 ms` | `4.73 ms` | **`20.26x`** | `2.17e-16` | PASS |
| `n = 16` (`65,536`) | S4 (20 steps) | `877.44 ms` | `80.97 ms` | **`10.84x`** | `1.99e-16` | PASS |

#### 3. v9 6-Qubit Minimal-Basis `LiH` VQE Optimizer (Exact `64x64` Diagonalization)

| Bond `R` | `E_HF` | `E_VQE` | Exact `64x64` | `|Error|` | Iterations / Time | Oracle |
|---|---:|---:|---:|---:|---:|---|
| `1.60 A` | `-7.862000 Ha` | `-7.8829683146 Ha` | `-7.8829683146 Ha` | **`1.24e-14 Ha`** | `39 iters` (`105.69 ms`) | PASS |
| `2.50 A` | `-7.715000 Ha` | `-7.7740077999 Ha` | `-7.7740077999 Ha` | **`1.51e-14 Ha`** | `20 iters` (`45.14 ms`) | PASS |

### v2.0.0 & v1.0.0 Benchmarks (Preserved & Continuously Verified)

- **v4 Noisy Density-Matrix Kraus (`n = 9`, `512x512` `rho`):** **`13.21x`** AVX2+OMP speedup (`59.45 ms` vs `785.31 ms`), `L_inf = 1.70e-16`.
- **v5 50-Qubit MPS Tensor Network:** `50q GHZ` (`0.088 ms`, `<Z0 Z49> = 1.0`), `50q Brick-Wall` (`chi = 8/16`, `12.52 ms`), `12q` dense cross-check (`L_inf = 2.93e-16`).
- **v6 QAOA Max-Cut (`p = 3`):** Petersen-10 **`0.9770`** (`11.7236 / 12.0`), 3-Regular-12 **`0.9508`** (`15.2130 / 16.0`).
- **v1 Statevector (`n = 20`, `1,048,576` amps, 16 MiB):** **`12.90x`** speedup, `L_inf = 1.11e-17`.
- **v2 1,024-Qubit CHP Stabilizer:** `12/12` exact cross-verification vs `v1`, `n = 1,024` Clifford(depth=10) `74.30 ms`.
- **v3 VQE H2 & Planar Surface-Code QEC:** `|Error| <= 4.44e-16 Ha`; **100.00% codespace recovery** across 30,000 MWPM shots (`d = 5, 7, 9`).

## Quick Start & 4-Gate Verification

```bash
./scripts/run_all_gates.sh
```

- **Gate 1:** `sha256sum -c ORACLE.sha256` + `sha256sum -c ORACLE_V2.sha256` + `sha256sum -c ORACLE_V3.sha256`
- **Gate 2:** `-Wall -Wextra -Werror` build & run of `test_oracle` (18 tests), `test_v2_oracle` (18 tests), `test_v3_oracle` (18 tests), `libnorthstar_quantum.so`, `tests/test_cabi_v1.py`, `tests/test_cabi_v2.py`, and `tests/test_cabi_v3.py`
- **Gate 3:** Full v1 + v2 + v3 silicon benchmarks (`results/quantum_v1_results.json`, `results/quantum_v2_results.json`, `results/quantum_v3_results.json`), JSON schema/threshold audit, and Zero-CDN dashboard (`site/index.html`)
- **Gate 4:** ASan + UBSan sanitizer audit on `test_oracle`, `test_v2_oracle`, `test_v3_oracle`, `bench_quantum --smoke`, `bench_quantum_v2 --smoke`, and `bench_quantum_v3 --smoke`

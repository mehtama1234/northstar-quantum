# NorthStar-Quantum v2.0.0

Hardware-verified, self-contained C++20 Quantum Simulation, Noisy Kraus Decoherence, 50-Qubit MPS Tensor Networks, QAOA Max-Cut & Quantum Error Correction (QEC) library for x86_64 AVX2/FMA CPUs with **Dual Frozen FP64 Oracles ("No Self-Grading" Contract)**, unified backwards-compatible C ABI v2 (`libnorthstar_quantum.so`), zero-dependency Python `ctypes` SDK, and Zero-CDN SVG dashboard.

## Architecture & Strict "No Self-Grading" Contract

1. **Frozen v1 FP64 Quantum & QEC Oracle ([`oracle/quantum_oracle.hpp`](oracle/quantum_oracle.hpp), locked in [`ORACLE.sha256`](ORACLE.sha256) — untouched bit-exact from v1.0.0)**
   - **Exact Statevector Oracle:** verifies finiteness, exact normalization `|sum |psi_i|^2 - 1.0| < 1e-12`, and `||psi_solver - psi_oracle||_inf < 1e-12` against a scalar FP64 reference.
   - **Exact Quantum Chemistry Oracle (H2 4-Qubit Jordan-Wigner STO-3G):** evaluates `<psi|H_H2(R)|psi>` directly from the 15-term Pauli Hamiltonian, computes `E_exact` via an independent `16x16` Jacobi symmetric eigensolver, and enforces `E >= E_exact - 1e-12` and `|E - E_exact| < 1e-6 Ha`.
   - **Exact Planar Surface-Code QEC Oracle:** verifies 100% syndrome satisfaction `H_Z * (e ^ c) == 0 (mod 2)` and exact logical X parity `L_Z * (e ^ c) (mod 2)` on `d x d` planar lattices.
   - Validated by **18 adversarial & positive tests** in [`tests/test_oracle.cpp`](tests/test_oracle.cpp).

2. **Frozen v2 FP64 Noisy-Kraus, MPS & QAOA Oracle ([`oracle/quantum_v2_oracle.hpp`](oracle/quantum_v2_oracle.hpp), locked in [`ORACLE_V2.sha256`](ORACLE_V2.sha256))**
   - **CPTP Density-Matrix & Kraus Decoherence Oracle:** verifies trace preservation (`|Tr(rho) - 1.0| < 1e-12`), Hermiticity (`||rho - rho^dagger||_inf < 1e-12`), Positive Semidefiniteness (`min_eig(rho) >= -1e-11` via exact complex Hermitian Householder tridiagonalization + Wilkinson-shifted implicit QL), purity bounds (`1/d - 1e-11 <= Tr(rho^2) <= 1 + 1e-11`), and exact Kraus channel match (`||rho_solver - rho_oracle||_inf < 1e-12`) for Depolarizing, Amplitude-Damping (`T1`), and Phase-Damping (`T2`).
   - **50-Qubit MPS Tensor-Network Oracle:** verifies left-canonical isometry (`||sum_s A_s^dagger A_s - I||_inf < 1e-11`), exact MPS norm `|<psi|psi> - 1.0| < 1e-11` via transfer-matrix contraction, exact `<Z_i Z_j>`, and exact dense-statevector cross-check on `n = 12` (`||psi_mps - psi_dense||_inf < 1e-11`).
   - **QAOA Max-Cut Oracle:** independently computes exact brute-force optimal Max-Cut `C_opt` (`n <= 12`) and exact expected cut `<C> = <psi|H_C|psi>`, rejecting overstated cuts (`<C> > C_opt + 1e-12`) and verifying `<C> / C_opt`.
   - Validated by **18 adversarial & positive tests** in [`tests/test_v2_oracle.cpp`](tests/test_v2_oracle.cpp).

3. **Evolved C++20 Solvers (`v0` – `v6`)**
   - [`solvers/v0_scalar_statevec.hpp`](solvers/v0_scalar_statevec.hpp): Scalar FP64 AoS statevector baseline.
   - [`solvers/v1_avx2_omp_statevec.hpp`](solvers/v1_avx2_omp_statevec.hpp): 64-byte aligned SoA **AVX2+FMA+OpenMP 4-Core** statevector simulator with L2 cache-blocked low-qubit gate fusion.
   - [`solvers/v2_stabilizer_chp.hpp`](solvers/v2_stabilizer_chp.hpp): Bit-packed `uint64_t` + AVX2 Aaronson-Gottesman CHP stabilizer simulator scaling to `n = 1,024+` qubits.
   - [`solvers/v3_vqe_and_qec.hpp`](solvers/v3_vqe_and_qec.hpp): 4-qubit H2 UCCSD VQE optimizer (`|E_vqe - E_exact| <= 4.44e-16 Ha`) + Planar Surface-Code Exact MWPM decoder (100% codespace recovery).
   - [`solvers/v4_noisy_density_matrix.hpp`](solvers/v4_noisy_density_matrix.hpp): **AVX2+FMA+OpenMP Noisy Density-Matrix Kraus Simulator** (`n = 6, 8, 9`, up to `512x512` complex `rho`) with exact in-place block-vectorized Depolarizing, `T1`, and `T2` Kraus channels.
   - [`solvers/v5_mps_50qubit.hpp`](solvers/v5_mps_50qubit.hpp): **50-Qubit Mixed-Canonical MPS Simulator** with exact one-sided Complex Hestenes-Jacobi SVD and two-site truncation (`chi_max = 16`).
   - [`solvers/v6_qaoa_maxcut.hpp`](solvers/v6_qaoa_maxcut.hpp): **QAOA (`p = 1, 2, 3`) Max-Cut Optimizer** with INTERP progressive warm-start, Nelder-Mead simplex, and Armijo gradient polish.

4. **Unified C ABI v2 & Zero-Dependency Python SDK**
   - [`cabi/northstar_quantum_cabi.h`](cabi/northstar_quantum_cabi.h) / [`cabi/northstar_quantum_cabi.cpp`](cabi/northstar_quantum_cabi.cpp) compiled to `lib/libnorthstar_quantum.so` (`-std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror`, 0 warnings).
   - `ns_quantum_version()` -> `"2.0.0"`, `ns_quantum_abi_version()` -> `2` (100% backwards-compatible with all v1 symbols).
   - v1 exports: `ns_quantum_ghz_statevec`, `ns_quantum_stabilizer_1024`, `ns_quantum_vqe_h2`, `ns_quantum_surface_code_qec`.
   - v2 exports: `ns_quantum_mps_ghz_50q`, `ns_quantum_qaoa_maxcut`, `ns_quantum_noisy_bell_fidelity`.
   - Zero-dep Python `ctypes` wrapper in [`python/northstar_quantum/__init__.py`](python/northstar_quantum/__init__.py), verified by [`tests/test_cabi_v1.py`](tests/test_cabi_v1.py) and [`tests/test_cabi_v2.py`](tests/test_cabi_v2.py).

## Measured Silicon Results (4-Core x86_64 AVX2/FMA, `gpu_measured: false`)

Full hardware-verified outputs are stored in [`results/quantum_v1_results.json`](results/quantum_v1_results.json) and [`results/quantum_v2_results.json`](results/quantum_v2_results.json), and rendered in the Zero-CDN dashboard [`site/index.html`](site/index.html).

### v2.0.0 Benchmarks

#### 1. v4 Noisy Density-Matrix Kraus Simulator (1Q/2Q Gates + Depolarizing/T1/T2)

| Qubits (`rho` Dim) | Scalar Kraus | `v4` AVX2+OMP | Speedup | `L_inf` vs Scalar | `min eig(rho)` | Purity | Oracle |
|---|---:|---:|---:|---:|---:|---:|---|
| `n = 6` (`64x64`) | 7.97 ms | 1.26 ms | **6.35x** | `1.95e-16` | `3.23e-06` | `0.6959` | PASS |
| `n = 8` (`256x256`) | 172.25 ms | 49.35 ms | **3.49x** | `2.09e-16` | `1.01e-08` | `0.6390` | PASS |
| `n = 9` (`512x512`) | 792.94 ms | 70.42 ms | **11.26x** | `1.70e-16` | `3.37e-10` | `0.6026` | PASS |

#### 2. v5 50-Qubit MPS Tensor-Network Simulator (Two-Site SVD)

| Benchmark | Qubits | Bond `chi / chi_max` | Time | `|Norm - 1|` | Max Isometry Err | Verification | Oracle |
|---|---:|---:|---:|---:|---:|---|---|
| `50q_GHZ` | 50 | `2 / 16` | **0.052 ms** | `2.22e-16` | `0.00e+00` | `<Z0 Z49> = 1.000000000000` | PASS |
| `50q_BrickWall_chi16` | 50 (6 layers) | `8 / 16` | **9.43 ms** | `1.11e-15` | `1.03e-15` | Left-canonical isometry | PASS |
| `12q_DenseCrossCheck` | 12 | `4 / 64` | **0.74 ms** | `2.22e-16` | `4.44e-16` | Dense `L_inf = 2.93e-16` | PASS |

#### 3. v6 QAOA Max-Cut Optimizer (`p = 1, 2, 3`, Exact Brute-Force Oracle)

| Graph | Exact `C_opt` | `p = 1` Ratio | `p = 2` Ratio | `p = 3` Ratio (`<C> / C_opt`) | Oracle |
|---|---:|---:|---:|---:|---|
| 10-Node Petersen (15 edges) | `12.0` | `0.8656` | `0.9254` | **`0.9770`** (`11.7236 / 12.0`) | PASS |
| 12-Node 3-Regular `M_12` (18 edges) | `16.0` | `0.7790` | `0.8908` | **`0.9508`** (`15.2130 / 16.0`) | PASS |

### v1.0.0 Benchmarks (Preserved & Continuously Verified)

- **v1 Statevector (20-Layer QFT/Entangling):** `n = 14` (`5.75x`), `n = 18` (`6.34x`), `n = 20` (`1,048,576` amps, 16 MiB: **8.14x**, `L_inf = 1.11e-17`).
- **v2 1,024-Qubit CHP Stabilizer:** `12/12` exact cross-verification vs `v1`, `n = 1,024` GHZ+Measure `44.68 ms`, Clifford(depth=10) `76.63 ms`.
- **v3 VQE H2 (`0.735–2.000 A`):** exact `16x16` match (`|Error| <= 4.44e-16 Ha`).
- **v3 Planar Surface-Code QEC (`d = 5, 7, 9`, 30,000 MWPM shots):** **100.00% codespace recovery** with strict sub-threshold exponential logical error suppression.

## Quick Start & 4-Gate Verification

```bash
./scripts/run_all_gates.sh
```

- **Gate 1:** `sha256sum -c ORACLE.sha256` + `sha256sum -c ORACLE_V2.sha256`
- **Gate 2:** `-Wall -Wextra -Werror` build & run of `test_oracle` (18 tests), `test_v2_oracle` (18 tests), `libnorthstar_quantum.so`, `tests/test_cabi_v1.py`, and `tests/test_cabi_v2.py`
- **Gate 3:** Full v1 + v2 silicon benchmarks (`results/quantum_v1_results.json`, `results/quantum_v2_results.json`), JSON schema/threshold audit, and Zero-CDN dashboard (`site/index.html`)
- **Gate 4:** ASan + UBSan sanitizer audit on `test_oracle`, `test_v2_oracle`, `bench_quantum --smoke`, and `bench_quantum_v2 --smoke`

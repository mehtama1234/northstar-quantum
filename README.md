# NorthStar-Quantum v4.0.0

Hardware-verified, self-contained C++20 Quantum Simulation, QML Parameter-Shift Variational Classifiers, Ross-Selinger Clifford+T Fault-Tolerant Synthesis, Open-System Lindblad Master Equation RK4, QPE & Shor Period-Finding, 1D TFIM Suzuki-Trotter Dynamics, 6-Qubit Molecular VQE, Noisy Kraus Decoherence, 50-Qubit MPS Tensor Networks, QAOA Max-Cut & Quantum Error Correction (QEC) library for x86_64 AVX2/FMA CPUs with **Quadruple Frozen FP64 Oracles ("No Self-Grading" Contract)**, unified backwards-compatible C ABI v4 (`libnorthstar_quantum.so`), zero-dependency Python `ctypes` SDK, and Zero-CDN SVG dashboard.

## Architecture & Strict "No Self-Grading" Contract

1. **Frozen v1 FP64 Quantum & QEC Oracle ([`oracle/quantum_oracle.hpp`](oracle/quantum_oracle.hpp), locked in [`ORACLE.sha256`](ORACLE.sha256) — untouched bit-exact from v1.0.0)**
   - Exact Statevector (`< 1e-12`), 4-Qubit H2 VQE (`< 1e-6 Ha`), and Planar Surface-Code QEC (100% syndrome recovery).
   - Validated by **18 adversarial & positive tests** in [`tests/test_oracle.cpp`](tests/test_oracle.cpp).

2. **Frozen v2 FP64 Noisy-Kraus, MPS & QAOA Oracle ([`oracle/quantum_v2_oracle.hpp`](oracle/quantum_v2_oracle.hpp), locked in [`ORACLE_V2.sha256`](ORACLE_V2.sha256) — untouched bit-exact from v2.0.0)**
   - CPTP Density-Matrix & Kraus Decoherence (`< 1e-12`), 50-Qubit MPS Tensor-Network (`< 1e-11`), and QAOA Max-Cut exact brute-force oracle.
   - Validated by **18 adversarial & positive tests** in [`tests/test_v2_oracle.cpp`](tests/test_v2_oracle.cpp).

3. **Frozen v3 FP64 QPE/Shor, TFIM Dynamics & 6-Qubit VQE Oracle ([`oracle/quantum_v3_oracle.hpp`](oracle/quantum_v3_oracle.hpp), locked in [`ORACLE_V3.sha256`](ORACLE_V3.sha256) — untouched bit-exact from v3.0.0)**
   - QPE & Shor Period-Finding, 1D TFIM Exact Krylov/Taylor Dynamics (`O(dt^2)` & `O(dt^4)`), and 6-Qubit `64x64` LiH VQE (`< 1e-5 Ha`).
   - Validated by **18 adversarial & positive tests** in [`tests/test_v3_oracle.cpp`](tests/test_v3_oracle.cpp).

4. **Frozen v4 FP64 QML, Clifford+T & Lindblad Oracle ([`oracle/quantum_v4_oracle.hpp`](oracle/quantum_v4_oracle.hpp), locked in [`ORACLE_V4.sha256`](ORACLE_V4.sha256))**
   - **Exact FP64 Parameter-Shift Gradient Checker:** independently compares parameter-shift $\frac{1}{2}[f(\theta+\frac{\pi}{2}) - f(\theta-\frac{\pi}{2})]$ against exact analytical statevector derivatives (`< 1e-12`) and 4th-order central finite differences (`< 1e-10`).
   - **Exact FP64 Clifford+T Unitary Verifier:** independently multiplies `{H, S, T}` 2x2 matrices in 80-bit extended precision, rejecting invalid gate symbols, enforcing exact unitarity `||U^\dagger U - I||_F < 1e-14` and global-phase-invariant spectral operator-norm distance vs $R_z(\theta)$ `< 1e-5`.
   - **Exact FP64 Lindblad Open-System Master Equation Verifier:** independently checks single-qubit closed-form analytical $T_1/T_2$ Bloch evolution (`< 1e-11`), trace preservation `|Tr(rho) - 1| < 1e-14`, Hermiticity `||rho - rho^\dagger||_F < 1e-14`, and positive semi-definiteness `min_eig(rho) >= -1e-14` via an independent `2d x 2d` real-symmetric cyclic Jacobi eigensolver.
   - Validated by **18 adversarial & positive tests** in [`tests/test_v4_oracle.cpp`](tests/test_v4_oracle.cpp) (**72/72** total oracle tests across v1–v4).

5. **Evolved C++20 Solvers (`v0` – `v12`)**
   - `v0`–`v9` (v1.0.0–v3.0.0): AVX2+OMP statevector, 1024q CHP stabilizer, H2 VQE & Surface-Code QEC, Noisy Density-Matrix Kraus, 50q MPS, QAOA Max-Cut, QPE & Shor (`N=15,21,35`), 1D TFIM 4th-Order Suzuki-Trotter, 6q LiH VQE.
   - [`solvers/v10_qml_param_shift.hpp`](solvers/v10_qml_param_shift.hpp): **6-Qubit Data-Reuploading QML Exact Parameter-Shift VQC** with 4-wide AVX2/FMA lockstep SIMD SoA kernel (L1-resident 4 KiB working set + precomputed $\pi/4$-shift trig identities) + OpenMP batching.
   - [`solvers/v11_clifford_t_synth.hpp`](solvers/v11_clifford_t_synth.hpp): **Ross-Selinger Algebraic Cyclotomic-Ring $\mathbb{Z}[\omega]$ Clifford+T Synthesizer** + Kliuchnikov-Maslov-Mosca exact `sde`-reduction + algebraic peephole T-cancellation ($T^8=I, H^2=I, T^2=S, THSSHT \to HSSH$).
   - [`solvers/v12_lindblad_rk4.hpp`](solvers/v12_lindblad_rk4.hpp): **AVX2/FMA + OpenMP Open-System Lindblad Master Equation RK4 Integrator** supporting 1-to-5 qubit open quantum dynamics ($T_1/T_2$ relaxation, Bell decoherence, GHZ super-decoherence, damped Rabi spin chains).

6. **Unified C ABI v4 & Zero-Dependency Python SDK**
   - [`cabi/northstar_quantum_cabi.h`](cabi/northstar_quantum_cabi.h) / [`cabi/northstar_quantum_cabi.cpp`](cabi/northstar_quantum_cabi.cpp) compiled to `lib/libnorthstar_quantum.so` (`-std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror`, 0 warnings).
   - `ns_quantum_version()` -> `"4.0.0"`, `ns_quantum_abi_version()` -> `4` (100% backwards-compatible with all v1, v2 & v3 symbols).
   - v4 exports: `ns_quantum_qml_param_shift`, `ns_quantum_clifford_t_synth`, `ns_quantum_lindblad_rk4`.
   - Zero-dep Python `ctypes` wrapper in [`python/northstar_quantum/__init__.py`](python/northstar_quantum/__init__.py), verified by [`tests/test_cabi_v1.py`](tests/test_cabi_v1.py), [`tests/test_cabi_v2.py`](tests/test_cabi_v2.py), [`tests/test_cabi_v3.py`](tests/test_cabi_v3.py), and [`tests/test_cabi_v4.py`](tests/test_cabi_v4.py).

## Measured Silicon Results (4-Core x86_64 AVX2/FMA, `gpu_measured: false`)

Full hardware-verified outputs are stored in [`results/quantum_v1_results.json`](results/quantum_v1_results.json), [`results/quantum_v2_results.json`](results/quantum_v2_results.json), [`results/quantum_v3_results.json`](results/quantum_v3_results.json), and [`results/quantum_v4_results.json`](results/quantum_v4_results.json), and rendered in the Zero-CDN dashboard [`site/index.html`](site/index.html).

### v4.0.0 Benchmarks

#### 1. v10 QML Exact Parameter-Shift VQC (6 Qubits, 3 Layers, 36 Parameters)

- **Nonlinear Parity VQC Training (35 Adam epochs):** Loss `0.5120 -> 0.1758`, **Train Accuracy = `100.0%`**, **Test Accuracy = `100.0%`**, exact gradient error vs analytical = **`2.22e-16`** (`<< 1e-12` gate), total time `141.8 ms`.

| Batch Size | Scalar | `v10` AVX2+OMP | Speedup | `L_inf` vs Scalar | Oracle |
|---|---:|---:|---:|---:|---|
| `N = 64` (36 params) | `27.62 ms` | `4.07 ms` | **`6.78x`** | `5.20e-17` | PASS |
| `N = 128` (36 params) | `54.16 ms` | `10.05 ms` | **`5.39x`** | `4.51e-17` | PASS |

#### 2. v11 Ross-Selinger Clifford+T Fault-Tolerant Synthesis ($\varepsilon < 10^{-6}$, Exact `{H, S, T}`)

| Target $R_z(\theta)$ | T-Count (Raw -> Opt) | Total Gates | Spectral Error | Unitarity Error | Time | Oracle |
|---|---:|---:|---:|---:|---:|---|
| `Rz(pi/7)` | `63 -> 61` | `276` | **`9.25e-07`** | `1.65e-17` | `2.46 ms` | PASS |
| `Rz(pi/12)` | `64 -> 64` | `284` | **`9.71e-07`** | `1.57e-16` | `7.46 ms` | PASS |
| `Rz(1.0)` | `63 -> 61` | `280` | **`6.96e-07`** | `1.12e-16` | `8.52 ms` | PASS |
| `Rz(sqrt(2))` | `64 -> 64` | `283` | **`6.81e-07`** | `3.04e-17` | `5.82 ms` | PASS |
| `Rz(0.123456)` | `60 -> 60` | `276` | **`8.52e-07`** | `2.80e-17` | `1.34 ms` | PASS |

- **Batch Synthesis Throughput (24 angles):** Scalar `109.10 ms` -> OpenMP `57.66 ms` (**`1.89x`** speedup, avg `T = 61.5`, `416.2 angles/s`).

#### 3. v12 Open-System Lindblad Master Equation RK4 (1–5 Qubits)

| Open System | Qubits ($\rho$ Dim) | Scalar | `v12` AVX2/OMP | Speedup | Ref Error | Trace / Herm Err | `min eig(rho)` | Oracle |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `1q_T1_T2_Relaxation` | `1q` (`2x2`) | `0.10 ms` | `0.10 ms` | `1.00x` | **`7.26e-12`** (exact) | `2.2e-16 / 4.1e-18` | `2.15e-01` | PASS |
| `2q_Bell_Decoherence` | `2q` (`4x4`) | `0.29 ms` | `0.23 ms` | **`1.24x`** | `5.55e-17` (scalar) | `0.0e+00 / 0.0e+00` | `5.99e-02` | PASS |
| `3q_GHZ_Dephasing` | `3q` (`8x8`) | `1.90 ms` | `0.67 ms` | **`2.85x`** | `0.00e+00` (scalar) | `2.2e-16 / 0.0e+00` | `0.00e+00` | PASS |
| `4q_Damped_Rabi` | `4q` (`16x16`) | `14.42 ms` | `12.20 ms` | **`1.18x`** | `6.21e-17` (scalar) | `6.7e-16 / 3.6e-17` | `9.19e-07` | PASS |
| `5q_Open_SpinChain` | `5q` (`32x32`) | `64.41 ms` | `32.03 ms` | **`2.01x`** | `4.16e-17` (scalar) | `4.4e-16 / 4.5e-17` | `3.42e-10` | PASS |

### v3.0.0, v2.0.0 & v1.0.0 Benchmarks (Preserved & Continuously Verified)

- **v7 QPE & Shor (`N = 15, 21, 35`):** Exact prime factorization (`3x5`, `3x7`, `5x7`) via gate-level IQFT in `0.18–3.53 ms`.
- **v8 1D TFIM Suzuki-Trotter (`n = 8, 12, 16`):** 4th-order slope `3.99`, `L2 = 1.15e-08`, **`20.28x`** speedup (`n=12`).
- **v9 6-Qubit LiH VQE (`64x64`):** `|E_vqe - E_exact| <= 1.51e-14 Ha` at `R = 1.60, 2.50 A`.
- **v4 Noisy Density-Matrix Kraus (`n = 9`, `512x512`):** **`13.21x`** AVX2+OMP speedup, `L_inf = 1.70e-16`.
- **v5 50-Qubit MPS & v6 QAOA Max-Cut (`p = 3`):** `50q GHZ` (`0.088 ms`), Petersen-10 **`0.9770`**, 3-Regular-12 **`0.9508`**.
- **v1–v3 Statevector / CHP / QEC:** `20q` SV **`12.90x`**, `1024q` CHP (`74.30 ms`), H2 VQE `<= 4.44e-16 Ha`, 100% Surface-Code recovery.

## Quick Start & 4-Gate Verification

```bash
./scripts/run_all_gates.sh
```

- **Gate 1:** `sha256sum -c ORACLE.sha256 ORACLE_V2.sha256 ORACLE_V3.sha256 ORACLE_V4.sha256`
- **Gate 2:** `-Wall -Wextra -Werror` build & run of `test_oracle` (18), `test_v2_oracle` (18), `test_v3_oracle` (18), `test_v4_oracle` (18) = **72/72 tests**, `libnorthstar_quantum.so`, and `tests/test_cabi_v1..v4.py`
- **Gate 3:** Full v1–v4 silicon benchmarks (`results/quantum_v1..v4_results.json`), JSON schema/threshold audit, and Zero-CDN dashboard (`site/index.html`)
- **Gate 4:** ASan + UBSan sanitizer audit on all 4 oracle test suites and all 4 benchmark smoke suites

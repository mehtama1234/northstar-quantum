# NorthStar-Quantum v7.0.0

Hardware-verified, self-contained C++20 Frontier Quantum Algorithms, Thermal Physics & Fault-Tolerant Quantum Error Correction library for x86_64 AVX2/FMA CPUs — featuring **Quantum Signal Processing (QSP) / QSVT Symmetric Phase-Angle Synthesis & AVX2+OpenMP Batched Evaluation (`v17`)**, **AVX2+OpenMP Quantum Gibbs State ($\rho_\beta$) & Thermofield-Double (TFD) Thermalizer (`v18`)**, QITE & Quantum Lanczos (`v15`), Rotated Surface-Code Lattice Surgery (`v16`), Quantum LDPC (`BP+OSD`) Decoders (`[[72,12,6]]` Bivariate Bicycle & `[[130,4,6]]` Hypergraph Product), 15-to-1 / 225-to-1 Bravyi-Kitaev Magic-State Distillation, QML Parameter-Shift VQC, Ross-Selinger Clifford+T Synthesis, Open-System Lindblad RK4, QPE & Shor Period-Finding, 1D TFIM Suzuki-Trotter Dynamics, 6-Qubit Molecular VQE, Noisy Kraus Decoherence, 50-Qubit MPS Tensor Networks, QAOA Max-Cut, and Surface-Code QEC — with **Septuple Frozen FP64 Oracles ("No Self-Grading" Contract, 126/126 tests)**, unified backwards-compatible C ABI v7 (`libnorthstar_quantum.so`), zero-dependency Python `ctypes` SDK, and Zero-CDN SVG dashboard.

## Architecture & Strict "No Self-Grading" Contract

1. **Frozen v1–v6 FP64 Quantum Oracles ([`ORACLE.sha256`](ORACLE.sha256) – [`ORACLE_V6.sha256`](ORACLE_V6.sha256) — untouched bit-exact)**
   - **v1** ([`oracle/quantum_oracle.hpp`](oracle/quantum_oracle.hpp), 18 tests): Exact Statevector (`< 1e-12`), 4-Qubit H2 VQE (`< 1e-6 Ha`), Planar Surface-Code QEC.
   - **v2** ([`oracle/quantum_v2_oracle.hpp`](oracle/quantum_v2_oracle.hpp), 18 tests): CPTP Density-Matrix & Kraus Decoherence (`< 1e-12`), 50-Qubit MPS (`< 1e-11`), QAOA Max-Cut brute-force.
   - **v3** ([`oracle/quantum_v3_oracle.hpp`](oracle/quantum_v3_oracle.hpp), 18 tests): QPE & Shor Period-Finding, 1D TFIM Exact Krylov/Taylor Dynamics, 6-Qubit `64x64` LiH VQE.
   - **v4** ([`oracle/quantum_v4_oracle.hpp`](oracle/quantum_v4_oracle.hpp), 18 tests): QML Parameter-Shift Exact Gradients (`< 1e-12`), Clifford+T 2x2 Unitary Verifier (`< 1e-5` spectral, `< 1e-14` unitarity), Lindblad RK4 `T1/T2` & Jacobi PSD Verifier.
   - **v5** ([`oracle/quantum_v5_oracle.hpp`](oracle/quantum_v5_oracle.hpp), 18 tests): Quantum LDPC CSS GF(2) & BP+OSD Verifier, 15-to-1 / 225-to-1 Bravyi-Kitaev Magic-State Distillation Verifier (`< 1e-12`, cubic slope `~3.0`).
   - **v6** ([`oracle/quantum_v6_oracle.hpp`](oracle/quantum_v6_oracle.hpp), 18 tests): QITE & Quantum Lanczos Exact `2^n x 2^n` Ground-State Verifier (`< 1e-10`), Fault-Tolerant Lattice-Surgery Logical CNOT Symplectic GF(2) Verifier (`d=3,5,7`).

2. **Frozen v7 FP64 QSP/QSVT & Quantum Gibbs/TFD Oracle ([`oracle/quantum_v7_oracle.hpp`](oracle/quantum_v7_oracle.hpp), locked in [`ORACLE_V7.sha256`](ORACLE_V7.sha256))**
   - **QSP / QSVT Oracle (`v17`):** Independently multiplies the exact $SU(2)$ QSP gate sequence $U_\Phi(x) = e^{i\phi_0 Z}\prod_{k=1}^d W(x) e^{i\phi_k Z}$ on dense grids $x \in [-1, 1]$, verifying $\|U_\Phi^\dagger U_\Phi - I\|_F < 10^{-13}$, $|\det U_\Phi - 1| < 10^{-13}$, $|P(x)|^2 + (1-x^2)|Q(x)|^2 = 1$ (`< 1e-13`), polynomial parity symmetry (`< 1e-12`), and $\max_x |\operatorname{Re} P(x) - f_{\text{target}}(x)| < 10^{-6}$ for Jacobi-Anger $\cos(\tau x)$ and HHL/QSVT matrix inversion $\frac{1}{2\kappa x}$ on $[-1, -1/\kappa]\cup[1/\kappa, 1]$. Adversarially rejects non-unitary sequences, wrong phase angles, broken parity, and NaN/empty inputs.
   - **Exact Quantum Gibbs State & Helmholtz Free-Energy Oracle (`v18`):** Independently builds and diagonalizes the exact $2^n \times 2^n$ Hamiltonian ($n = 4, 6, 8$) via Householder tridiagonalization + implicit Wilkinson-shift QL with full eigenvectors, constructs $\rho_\beta^{\text{exact}} = e^{-\beta H}/Z$, and verifies $\mathrm{Tr}(\rho) = 1$ (`< 1e-13`), Hermiticity (`< 1e-13`), PSD ($\lambda_{\min} \ge -10^{-13}$), Gibbs free-energy optimality $F(\rho) \ge F(\rho_\beta^{\text{exact}}) - 10^{-12}$, Frobenius match $\|\rho - \rho_\beta^{\text{exact}}\|_F < 10^{-11}$, TFD partial-trace match $\|\mathrm{Tr}_R(|\text{TFD}\rangle\langle\text{TFD}|) - \rho_\beta^{\text{exact}}\|_F < 10^{-11}$, and specific heat $C_v(\beta) = \beta^2(\langle H^2\rangle - \langle H\rangle^2) \ge 0$.
   - Validated by **18 adversarial & positive tests** in [`tests/test_v7_oracle.cpp`](tests/test_v7_oracle.cpp) (**126/126** total oracle tests across v1–v7).

3. **Evolved C++20 Solvers (`v0` – `v18`)**
   - `v0`–`v16` (v1.0.0–v6.0.0): AVX2+OMP statevector, 1024q CHP stabilizer, H2 VQE & Surface-Code QEC, Noisy Kraus DM, 50q MPS, QAOA Max-Cut, QPE & Shor, 1D TFIM Trotter S4, 6q LiH VQE, QML Param-Shift VQC, Ross-Selinger Clifford+T Synthesis, Lindblad RK4, qLDPC BP+OSD, 15-to-1 / 225-to-1 MSD, QITE & Quantum Lanczos, Rotated Surface-Code Lattice-Surgery CNOT.
   - [`solvers/v17_qsp_qsvt.hpp`](solvers/v17_qsp_qsvt.hpp): **Symmetric QSP / QSVT Phase-Angle Synthesizer & AVX2+OpenMP Batched Evaluator** using analytical $O(d)$ prefix/suffix gradients and damped Gauss-Newton (Levenberg-Marquardt) over positive Chebyshev nodes (Dong et al. 2021), plus 4-wide `__m256d` FMA batched $SU(2)$ evaluation.
   - [`solvers/v18_quantum_gibbs_tfd.hpp`](solvers/v18_quantum_gibbs_tfd.hpp): **Matrix-Free 4-Wide AVX2+OpenMP Quantum Gibbs ($\rho_\beta$) & Thermofield-Double ($|\text{TFD}(\beta)\rangle$) Thermalizer** using Lanczos spectral bounds + overflow-free Miller-scaled Bessel Chebyshev evolution $e^{-\beta H/2}|b\rangle$ (zero dense eigensolver in the solver — completely independent of the frozen ED oracle).

4. **Unified C ABI v7 & Zero-Dependency Python SDK**
   - [`cabi/northstar_quantum_cabi.h`](cabi/northstar_quantum_cabi.h) / [`cabi/northstar_quantum_cabi.cpp`](cabi/northstar_quantum_cabi.cpp) compiled to `lib/libnorthstar_quantum.so` (`-std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror`, 0 warnings).
   - `ns_quantum_version()` -> `"7.0.0"`, `ns_quantum_abi_version()` -> `7` (100% backwards-compatible with all v1–v6 symbols).
   - v7 exports: `ns_quantum_qsp_qsvt`, `ns_quantum_gibbs_thermal`.
   - Zero-dep Python `ctypes` wrapper in [`python/northstar_quantum/__init__.py`](python/northstar_quantum/__init__.py), verified by [`tests/test_cabi_v1.py`](tests/test_cabi_v1.py) – [`tests/test_cabi_v7.py`](tests/test_cabi_v7.py).

## Measured Silicon Results (4-Core x86_64 AVX2/FMA, `gpu_measured: false`)

Full hardware-verified outputs are stored in [`results/quantum_v1_results.json`](results/quantum_v1_results.json) – [`results/quantum_v7_results.json`](results/quantum_v7_results.json), and rendered in the Zero-CDN dashboard [`site/index.html`](site/index.html).

### v7.0.0 Benchmarks

#### 1. v17 Quantum Signal Processing (QSP) / QSVT Phase-Angle Synthesizer & Batched AVX2+OpenMP Evaluator

| Target Function | Degree | LM Iters | Max Approx Error | $SU(2)$ Unitarity | Batched 262k Scalar -> AVX2+OMP | Speedup | Oracle |
|---|---:|---:|---:|---:|---:|---:|---|
| `JacobiAnger_cos` ($\tau=2.0$) | `d=20` | `20` | **`1.06e-11`** | `4.24e-15` | `33.41 -> 6.73 ms` | **`4.97x`** | PASS |
| `JacobiAnger_cos` ($\tau=4.0$) | `d=26` | `21` | **`1.00e-11`** | `5.97e-15` | `43.15 -> 7.51 ms` | **`5.74x`** | PASS |
| `QSVT_MatrixInversion` ($\kappa=3.0$) | `d=45` | `6` | **`4.55e-07`** | `8.01e-15` | `74.14 -> 13.33 ms` | **`5.56x`** | PASS |
| `QSP_SignFilter` ($0.9\operatorname{erf}(6x)$) | `d=31` | `80` | **`4.25e-05`** | `5.65e-15` | `51.03 -> 7.33 ms` | **`6.96x`** | PASS |

#### 2. v18 AVX2+OpenMP Quantum Gibbs State ($\rho_\beta$) & Thermofield-Double (TFD) Thermalizer

| Model (Qubits, $\beta$) | Free Energy $F(\beta)$ | Entropy $S(\beta)$ | Specific Heat $C_v(\beta)$ | $\|\rho - \rho_\beta^{\text{exact}}\|_F$ / $F_{\text{err}}$ | Scalar -> AVX2+OMP | Speedup | Oracle |
|---|---:|---:|---:|---:|---:|---:|---|
| `Heisenberg_XXX` (`n=4, β=0.5..4.0`) | `-7.968 -> -6.464` | `1.745 -> 0.001` | `1.386 -> 0.009` | **`<= 1.05e-15`** | `0.08 -> 0.03 ms` | **`2.69x`** | PASS |
| `Heisenberg_XXX` (`n=6, β=1.0, 2.0`) | `-10.370, -10.003` | `1.171, 0.281` | `1.658, 0.855` | **`<= 2.28e-15`** | `2.47 -> 0.64 ms` | **`3.85x`** | PASS |
| `Heisenberg_XXX` (`n=8, β=1.0, 2.0`) | `-14.086, -13.562` | `1.563, 0.506` | `2.004, 1.146` | **`< 1e-13` (vs 256x256 ED)** | `103.45 -> 13.46 ms` | **`7.69x`** | PASS |
| `TFIM_1D` (`n=4, β=0.5..4.0`) | `-6.825 -> -4.192` | `2.229 -> 0.460` | `0.851 -> 1.218 -> 0.403` | **`<= 1.46e-15`** | `0.04 -> 0.02 ms` | **`2.33x`** | PASS |
| `TFIM_1D` (`n=6, β=1.0, 2.0`) | `-7.539, -6.740` | `2.111, 1.071` | `1.874, 1.004` | **`<= 1.40e-15`** | `0.71 -> 0.24 ms` | **`2.99x`** | PASS |
| `TFIM_1D` (`n=8, β=1.0, 2.0`) | `-10.166, -9.131` | `2.760, 1.354` | `2.530, 1.373` | **`< 1e-13` (vs 256x256 ED)** | `12.45 -> 3.65 ms` | **`3.41x`** | PASS |

### v6.0.0 – v1.0.0 Benchmarks (Preserved & Continuously Verified)

- **v15–v16 (QITE/QLanczos & Lattice-Surgery CNOT):** Heisenberg XXX `n=10` **`34.7x`** (`n=8` `1.78e-15`), `d=7` (`N=105q`) Lattice-Surgery CNOT `4/4` basis, Bell `(+1,+1)`, `100%` stabilizer invariance.
- **v13–v14 (qLDPC BP+OSD & 15-to-1 / 225-to-1 MSD):** BB `[[72,12,6]]` & HGP `[[130,4,6]]` `100%` syndrome satisfaction, `p_L < p_phys` (**`2.27x`** OMP); 15-to-1 cubic slope `3.0340`, 2-round `1.645e-12` at `p=0.01`, **`2.65x`** OMP sweep.
- **v10–v12 (QML / Clifford+T / Lindblad RK4):** 6q QML `100%` acc (`7.03x`), Ross-Selinger `T=60–64` (`<= 9.71e-7`), Lindblad 1q `7.26e-12` & 5q `2.37x`.
- **v7–v9 (Shor / TFIM / 6q LiH VQE):** Shor `N=15,21,35`, TFIM S4 slope `3.99` (**`20.28x`**), LiH VQE `<= 1.51e-14 Ha`.
- **v1–v6 (Statevec / CHP / Surface-Code QEC / Noisy DM / 50q MPS / QAOA):** `20q` SV **`12.90x`**, `1024q` CHP, `512x512` DM **`13.21x`**, `50q` MPS, Petersen-10 `0.9770`.

## Quick Start & 4-Gate Verification

```bash
./scripts/run_all_gates.sh
```

- **Gate 1:** `sha256sum -c ORACLE.sha256 ORACLE_V2.sha256 ORACLE_V3.sha256 ORACLE_V4.sha256 ORACLE_V5.sha256 ORACLE_V6.sha256 ORACLE_V7.sha256`
- **Gate 2:** `-Wall -Wextra -Werror` build & run of `test_oracle`..`test_v7_oracle` (**126/126 tests**), `libnorthstar_quantum.so`, and `tests/test_cabi_v1..v7.py`
- **Gate 3:** Full v1–v7 silicon benchmarks (`results/quantum_v1..v7_results.json`), JSON schema/threshold audit, and Zero-CDN dashboard (`site/index.html`)
- **Gate 4:** ASan + UBSan sanitizer audit on all 7 oracle test suites and all 7 benchmark smoke suites

# NorthStar-Quantum v8.0.0

Hardware-verified, self-contained C++20 Frontier Quantum Algorithms, Linear Algebra, Thermal Physics & Fault-Tolerant Quantum Error Correction library for x86_64 AVX2/FMA CPUs — featuring **Exact HHL Quantum Linear Solver (`v19`, 2x2–8x8 & 64-system OpenMP batch)**, **Certified 2D Triangular Color-Code (`[[7,1,3]]` & `[[19,1,5]]`) QEC & Transversal Logic Engine (`v20`)**, QSP/QSVT (`v17`), Quantum Gibbs & TFD Thermalizer (`v18`), QITE & Quantum Lanczos (`v15`), Rotated Surface-Code Lattice Surgery (`v16`), Quantum LDPC (`BP+OSD`), 15-to-1 / 225-to-1 Magic-State Distillation, QML Parameter-Shift VQC, Ross-Selinger Clifford+T Synthesis, Lindblad RK4, QPE & Shor Period-Finding, 1D TFIM Suzuki-Trotter Dynamics, 6-Qubit Molecular VQE, Noisy Kraus Decoherence, 50-Qubit MPS, QAOA Max-Cut, and Surface-Code QEC — with **Octuple Frozen FP64 Oracles ("No Self-Grading" Contract, 144/144 tests)**, unified backwards-compatible C ABI v8 (`libnorthstar_quantum.so`), zero-dependency Python `ctypes` SDK, and Zero-CDN SVG dashboard.

## Architecture & Strict "No Self-Grading" Contract

1. **Frozen v1–v7 FP64 Quantum Oracles ([`ORACLE.sha256`](ORACLE.sha256) – [`ORACLE_V7.sha256`](ORACLE_V7.sha256) — untouched bit-exact)**
   - **v1** ([`oracle/quantum_oracle.hpp`](oracle/quantum_oracle.hpp), 18 tests): Exact Statevector (`< 1e-12`), 4-Qubit H2 VQE (`< 1e-6 Ha`), Planar Surface-Code QEC.
   - **v2** ([`oracle/quantum_v2_oracle.hpp`](oracle/quantum_v2_oracle.hpp), 18 tests): CPTP Density-Matrix & Kraus Decoherence (`< 1e-12`), 50-Qubit MPS (`< 1e-11`), QAOA Max-Cut brute-force.
   - **v3** ([`oracle/quantum_v3_oracle.hpp`](oracle/quantum_v3_oracle.hpp), 18 tests): QPE & Shor Period-Finding, 1D TFIM Exact Krylov/Taylor Dynamics, 6-Qubit `64x64` LiH VQE.
   - **v4** ([`oracle/quantum_v4_oracle.hpp`](oracle/quantum_v4_oracle.hpp), 18 tests): QML Parameter-Shift Exact Gradients (`< 1e-12`), Clifford+T 2x2 Unitary Verifier (`< 1e-5` spectral, `< 1e-14` unitarity), Lindblad RK4 `T1/T2` & Jacobi PSD Verifier.
   - **v5** ([`oracle/quantum_v5_oracle.hpp`](oracle/quantum_v5_oracle.hpp), 18 tests): Quantum LDPC CSS GF(2) & BP+OSD Verifier, 15-to-1 / 225-to-1 Bravyi-Kitaev Magic-State Distillation Verifier (`< 1e-12`, cubic slope `~3.0`).
   - **v6** ([`oracle/quantum_v6_oracle.hpp`](oracle/quantum_v6_oracle.hpp), 18 tests): QITE & Quantum Lanczos Exact `2^n x 2^n` Ground-State Verifier (`< 1e-10`), Fault-Tolerant Lattice-Surgery Logical CNOT Symplectic GF(2) Verifier (`d=3,5,7`).
   - **v7** ([`oracle/quantum_v7_oracle.hpp`](oracle/quantum_v7_oracle.hpp), 18 tests): QSP/QSVT Exact $SU(2)$ Verifier (`< 1e-13` unitarity, `< 1e-6` approx), Exact Quantum Gibbs & TFD Verifier (`< 1e-12` Frobenius & TFD partial trace).

2. **Frozen v8 FP64 HHL & 2D Triangular Color-Code Oracle ([`oracle/quantum_v8_oracle.hpp`](oracle/quantum_v8_oracle.hpp), locked in [`ORACLE_V8.sha256`](ORACLE_V8.sha256))**
   - **Exact HHL Linear Solver Oracle (`v19`):** Independently solves $x_{\text{exact}} = A^{-1} b$ via Gaussian elimination with partial pivoting and diagonalizes $A$ via symmetric Jacobi eigensolver, verifying $|\langle \hat{x}_{\text{HHL}} | \hat{x}_{\text{exact}} \rangle|^2 > 0.999$, normalized linear residual $\|A \hat{x}_{\text{HHL}} - \alpha \hat{b}\|_2 < 10^{-2}$, QPE/controlled-rotation/uncomputation unitarity (`< 1e-12`), and exact closed-form ancilla $|1\rangle$ post-selection probability match (`< 1e-12`).
   - **2D Triangular Color-Code QEC & Transversal Logic Oracle (`v20`):** Independently verifies CSS orthogonality $H_X H_Z^T = 0 \pmod 2$, GF(2) rank, 3-coloring, exact code distance ($d=3$ for `[[7,1,3]]`, $d=5$ for `[[19,1,5]]`) via exhaustive $\ker(H)\setminus\mathrm{rowspace}(H)$ enumeration, transversal $H$, bipartite $S/S^\dagger$, CNOT, and `[[7,1,3]]` Magic-State $|T\rangle$ injection (`F = 1.0`, `< 1e-14`), exhaustive weight-$t$ syndrome recovery (`100%`), and monotonic logical error suppression $p_L(d=5) < p_L(d=3) < p_{\text{phys}}$ below threshold.
   - Validated by **18 adversarial & positive tests** in [`tests/test_v8_oracle.cpp`](tests/test_v8_oracle.cpp) (**144/144** total oracle tests across v1–v8).

3. **Evolved C++20 Solvers (`v0` – `v20`)**
   - `v0`–`v18` (v1.0.0–v7.0.0): Statevector, CHP, VQE, Surface-Code QEC, Noisy DM, 50q MPS, QAOA, QPE/Shor, TFIM Trotter S4, LiH VQE, QML Param-Shift, Clifford+T Synthesis, Lindblad RK4, qLDPC BP+OSD, 15-to-1/225-to-1 MSD, QITE/QLanczos, Lattice-Surgery CNOT, QSP/QSVT, Quantum Gibbs/TFD.
   - [`solvers/v19_hhl_linear_solver.hpp`](solvers/v19_hhl_linear_solver.hpp): **Exact Full-Statevector HHL Quantum Linear Solver** using independent scaling-and-squaring matrix exponential $U = e^{i A t_0}$ with Newton-Schulz polar re-unitarization, exact radix-2 IQFT/QFT, controlled-$R_y$ ancilla rotation, uncomputation, and OpenMP parallel batch solver over 64 SPD linear systems.
   - [`solvers/v20_color_code_qec.hpp`](solvers/v20_color_code_qec.hpp): **Certified 2D Triangular 6.6.6 Color-Code (`[[7,1,3]]` & `[[19,1,5]]`) QEC & Transversal Logic Engine** with exact minimum-weight syndrome lookup decoder and OpenMP parallel depolarizing-noise threshold sweep across $p \in [10^{-3}, 5\times 10^{-2}]$.

4. **Unified C ABI v8 & Zero-Dependency Python SDK**
   - [`cabi/northstar_quantum_cabi.h`](cabi/northstar_quantum_cabi.h) / [`cabi/northstar_quantum_cabi.cpp`](cabi/northstar_quantum_cabi.cpp) compiled to `lib/libnorthstar_quantum.so` (`-std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror`, 0 warnings).
   - `ns_quantum_version()` -> `"8.0.0"`, `ns_quantum_abi_version()` -> `8` (100% backwards-compatible with all v1–v7 symbols).
   - v8 exports: `ns_quantum_hhl_solve`, `ns_quantum_color_code_bench`.
   - Zero-dep Python `ctypes` wrapper in [`python/northstar_quantum/__init__.py`](python/northstar_quantum/__init__.py), verified by [`tests/test_cabi_v1.py`](tests/test_cabi_v1.py) – [`tests/test_cabi_v8.py`](tests/test_cabi_v8.py).

## Measured Silicon Results (4-Core x86_64 AVX2/FMA, `gpu_measured: false`)

Full hardware-verified outputs are stored in [`results/quantum_v1_results.json`](results/quantum_v1_results.json) – [`results/quantum_v8_results.json`](results/quantum_v8_results.json), and rendered in the Zero-CDN dashboard [`site/index.html`](site/index.html).

### v8.0.0 Benchmarks

#### 1. v19 Exact HHL Quantum Linear Solver (`n_clock=9`, 11–13 Qubits + 64-System OpenMP Batch)

| System | Dim / Qubits | $\kappa(A)$ | Fidelity $|\langle \hat{x}_{\text{HHL}} | \hat{x}_{\text{exact}} \rangle|^2$ | Normalized Residual | Stage Unitarity | Ancilla Prob Err / OMP | Oracle |
|---|---|---:|---:|---:|---:|---:|---|
| `Poisson1D_2x2` | `2x2 (11q)` | `1.500` | **`1.000000`** | `2.45e-06` | `8.88e-16` | `7.49e-16` | PASS |
| `Poisson1D_4x4` | `4x4 (12q)` | `1.957` | **`1.000000`** | `9.87e-16` | `1.30e-14` | `3.91e-15` | PASS |
| `Poisson1D_8x8` | `8x8 (13q)` | `2.204` | **`1.000000`** | `5.02e-04` | `8.17e-15` | `6.11e-16` | PASS |
| `Batch 64x 8x8` | `64 systems` | `1.7–2.9` | **`>= 0.999999`** | `<= 2.07e-03` | `<= 1.3e-14` | `254.0 -> 88.7 ms` (**`2.86x`**) | 64/64 PASS |

#### 2. v20 Certified 2D Triangular Color-Code (`[[7,1,3]]` & `[[19,1,5]]`) QEC & Threshold Sweep

- **Code Verification:** `[[7,1,3]]` (`d=3`, rank `3`, transversal $H/S/\text{CNOT}/|T\rangle$ err `8.88e-16`, `8/8` weight-$\le 1$ recovery); `[[19,1,5]]` (`d=5`, rank `9`, transversal $H$/bipartite-$S$/CNOT err `0.00e+00`, `191/191` weight-$\le 2$ recovery).
- **OpenMP Depolarizing Sweep (`250,000 shots/point`, `265.5 -> 93.6 ms`, `2.84x` speedup, `100%` syndrome satisfaction):**

| $p_{\text{phys}}$ | $p_L$ (`[[7,1,3]]`, $d=3$) | $p_L$ (`[[19,1,5]]`, $d=5$) | Suppression ($d=5$ vs $d=3$) | Monotonic Oracle |
|---:|---:|---:|---:|---|
| `0.0010` | `0.000020` | **`0.000000`** | `> 20x` | PASS |
| `0.0020` | `0.000068` | **`0.000000`** | `> 68x` | PASS |
| `0.0050` | `0.000440` | **`0.000024`** | `18.3x` | PASS |
| `0.0100` | `0.001512` | **`0.000160`** | `9.45x` | PASS |
| `0.0200` | `0.005912` | **`0.001180`** | `5.01x` | PASS |
| `0.0300` | `0.013012` | **`0.003748`** | `3.47x` | PASS |
| `0.0500` | `0.034140` | **`0.015084`** | `2.26x` | PASS |

### v7.0.0 – v1.0.0 Benchmarks (Preserved & Continuously Verified)

- **v17–v18 (QSP/QSVT & Quantum Gibbs/TFD):** `cos(4x)` `1.00e-11`, `1/(2κx)` `4.55e-07` (**`5.56x`** AVX2+OMP); Heisenberg XXX `n=8` Gibbs **`7.69x`** (`n=6` Frob `<= 2.28e-15`).
- **v15–v16 (QITE/QLanczos & Lattice-Surgery CNOT):** Heisenberg XXX `n=10` **`34.7x`** (`n=8` `1.78e-15`), `d=7` (`N=105q`) Lattice-Surgery CNOT `4/4` basis, Bell `(+1,+1)`, `100%` stabilizer invariance.
- **v13–v14 (qLDPC BP+OSD & 15-to-1 / 225-to-1 MSD):** BB `[[72,12,6]]` & HGP `[[130,4,6]]` `100%` syndrome satisfaction, `p_L < p_phys` (**`2.27x`** OMP); 15-to-1 cubic slope `3.0340`, 2-round `1.645e-12` at `p=0.01`, **`2.65x`** OMP sweep.
- **v10–v12 (QML / Clifford+T / Lindblad RK4):** 6q QML `100%` acc (`7.03x`), Ross-Selinger `T=60–64` (`<= 9.71e-7`), Lindblad 1q `7.26e-12` & 5q `2.37x`.
- **v7–v9 (Shor / TFIM / 6q LiH VQE):** Shor `N=15,21,35`, TFIM S4 slope `3.99` (**`20.28x`**), LiH VQE `<= 1.51e-14 Ha`.
- **v1–v6 (Statevec / CHP / Surface-Code QEC / Noisy DM / 50q MPS / QAOA):** `20q` SV **`12.90x`**, `1024q` CHP, `512x512` DM **`13.21x`**, `50q` MPS, Petersen-10 `0.9770`.

## Quick Start & 4-Gate Verification

```bash
./scripts/run_all_gates.sh
```

- **Gate 1:** `sha256sum -c ORACLE.sha256 ORACLE_V2.sha256 ... ORACLE_V8.sha256`
- **Gate 2:** `-Wall -Wextra -Werror` build & run of `test_oracle`..`test_v8_oracle` (**144/144 tests**), `libnorthstar_quantum.so`, and `tests/test_cabi_v1..v8.py`
- **Gate 3:** Full v1–v8 silicon benchmarks (`results/quantum_v1..v8_results.json`), JSON schema/threshold audit, and Zero-CDN dashboard (`site/index.html`)
- **Gate 4:** ASan + UBSan sanitizer audit on all 8 oracle test suites and all 8 benchmark smoke suites

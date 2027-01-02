# NorthStar-Quantum v9.0.0

Hardware-verified, self-contained C++20 Frontier Quantum Algorithms, Metrology, Characterization, Linear Algebra, Thermal Physics & Fault-Tolerant Quantum Error Correction library for x86_64 AVX2/FMA CPUs — featuring **Certified Canonical & Iterative Quantum Amplitude Estimation (`v21`, Numerical Integration & European Call Option Pricing, Heisenberg `O(1/M)` scaling & 64-payoff OpenMP batch)**, **Certified 1Q & 2Q Clifford Randomized Benchmarking + PTM/Choi CPTP Process Verifier (`v22`, `|C_1|=24`, uniform `|C_2|=11,520`, 64-noise-point OpenMP sweep)**, Exact HHL Linear Solver (`v19`), 2D Triangular Color-Code QEC (`v20`), QSP/QSVT (`v17`), Quantum Gibbs & TFD Thermalizer (`v18`), QITE & Quantum Lanczos (`v15`), Rotated Surface-Code Lattice Surgery (`v16`), Quantum LDPC (`BP+OSD`), 15-to-1 / 225-to-1 Magic-State Distillation, QML Parameter-Shift VQC, Ross-Selinger Clifford+T Synthesis, Lindblad RK4, QPE & Shor Period-Finding, 1D TFIM Suzuki-Trotter Dynamics, 6-Qubit Molecular VQE, Noisy Kraus Decoherence, 50-Qubit MPS, QAOA Max-Cut, and Surface-Code QEC — with **Nonuple Frozen FP64 Oracles ("No Self-Grading" Contract, 162/162 tests)**, unified backwards-compatible C ABI v9 (`libnorthstar_quantum.so`), zero-dependency Python `ctypes` SDK, and Zero-CDN SVG dashboard.

## Architecture & Strict "No Self-Grading" Contract

1. **Frozen v1–v8 FP64 Quantum Oracles ([`ORACLE.sha256`](ORACLE.sha256) – [`ORACLE_V8.sha256`](ORACLE_V8.sha256) — untouched bit-exact)**
   - **v1–v8** (144/144 tests): Statevector/H2-VQE/Surface-Code, CPTP-DM/50q-MPS/QAOA, QPE-Shor/TFIM-Krylov/6q-LiH-VQE, QML-Grad/Clifford+T/Lindblad-RK4, qLDPC-CSS/15-to-1-MSD, QITE-ED/Lattice-Surgery-CNOT, QSP-SU(2)/Gibbs-TFD, Exact-HHL/2D-Color-Code.

2. **Frozen v9 FP64 QAE & Clifford RB / PTM-Choi Oracle ([`oracle/quantum_v9_oracle.hpp`](oracle/quantum_v9_oracle.hpp), locked in [`ORACLE_V9.sha256`](ORACLE_V9.sha256))**
   - **Certified QAE / IQAE Oracle (`v21`):** Independently constructs exact Grover operator $Q = A S_0 A^\dagger S_\chi$, verifies unitarity (`< 1e-13`), exact invariant-subspace eigenvalues $e^{\pm 2i\theta_a}$ where $a = \sin^2\theta_a$ (`< 1e-13`), Brassard-Høyer-Mosca-Tapp bound $|\hat{a} - a_{\text{exact}}| \le \pi/M + \pi^2/M^2$, IQAE accuracy, and certified Heisenberg quadratic scaling (slope $\approx -1.0$ vs classical $-0.5$, `>= 10x` error reduction at equal oracle calls).
   - **Certified Clifford RB + PTM / Choi CPTP Oracle (`v22`):** Independently constructs exact normalized Choi matrix $\Lambda_{\mathcal{E}} = \frac{1}{d^2}\sum_{\alpha,\beta} R_{\alpha\beta}(\sigma_\beta^T \otimes \sigma_\alpha)$, verifies Complete Positivity ($\lambda_{\min}(\Lambda) \ge -10^{-12}$) via independent Hermitian Jacobi eigensolver and Trace Preservation ($\|\text{Tr}_2(\Lambda) - I_d/d\|_F < 10^{-13}$), verifies exact 1-qubit Clifford group closure (`|C_1| = 24`, Pauli conjugation `< 1e-13`), and verifies RB decay rate $p$ matches analytical $F_{\text{avg}} = \frac{d-1}{d}p + \frac{1}{d}$ within `< 5e-3`.
   - Validated by **18 adversarial & positive tests** in [`tests/test_v9_oracle.cpp`](tests/test_v9_oracle.cpp) (**162/162** total oracle tests across v1–v9).

3. **Evolved C++20 Solvers (`v0` – `v22`)**
   - `v0`–`v20` (v1.0.0–v8.0.0): Preserved and continuously verified.
   - [`solvers/v21_quantum_amplitude_estimation.hpp`](solvers/v21_quantum_amplitude_estimation.hpp): **Certified Canonical QAE (exact QPE + radix-2 IQFT on Grover $Q$) & Iterative QAE (IQAE)** for $\int_0^1 \sin^2(x)\,dx$ quadrature and European Call Option pricing, plus OpenMP 64-payoff parallel batch.
   - [`solvers/v22_randomized_benchmarking.hpp`](solvers/v22_randomized_benchmarking.hpp): **Certified 1Q (`|C_1|=24`) & 2Q (`|C_2|=11,520`) Clifford Randomized Benchmarking + PTM/Choi Verifier** under composite depolarizing + amplitude-damping + coherent over-rotation noise, with exact signed-permutation Clifford propagation, globally optimal profile least-squares decay fit, and OpenMP 64-noise-point sweep.

4. **Unified C ABI v9 & Zero-Dependency Python SDK**
   - [`cabi/northstar_quantum_cabi.h`](cabi/northstar_quantum_cabi.h) / [`cabi/northstar_quantum_cabi.cpp`](cabi/northstar_quantum_cabi.cpp) compiled to `lib/libnorthstar_quantum.so` (`-std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror`, 0 warnings).
   - `ns_quantum_version()` -> `"9.0.0"`, `ns_quantum_abi_version()` -> `9` (100% backwards-compatible with all v1–v8 symbols).
   - v9 exports: `ns_quantum_amplitude_estimation`, `ns_quantum_rb_ptm_bench`.
   - Zero-dep Python `ctypes` wrapper in [`python/northstar_quantum/__init__.py`](python/northstar_quantum/__init__.py), verified by [`tests/test_cabi_v1.py`](tests/test_cabi_v1.py) – [`tests/test_cabi_v9.py`](tests/test_cabi_v9.py).

## Measured Silicon Results (4-Core x86_64 AVX2/FMA, `gpu_measured: false`)

Full hardware-verified outputs are stored in [`results/quantum_v1_results.json`](results/quantum_v1_results.json) – [`results/quantum_v9_results.json`](results/quantum_v9_results.json), and rendered in the Zero-CDN dashboard [`site/index.html`](site/index.html).

### v9.0.0 Benchmarks

#### 1. v21 Certified Canonical & Iterative QAE (`M=1024`, Heisenberg Scaling & 64-Payoff OpenMP Batch)

| Problem | $a_{\text{exact}}$ | $\hat{a}_{\text{QAE}}$ | QAE Err ($\le 3.08\times 10^{-3}$) | IQAE Err | Grover Unitarity | Eigenvalue Err | Oracle |
|---|---:|---:|---:|---:|---:|---:|---|
| `Sin2_Quadrature_16pt` | `0.272528` | `0.272458` | **`6.94e-05`** | `5.09e-05` | `4.89e-15` | `2.78e-16` | PASS |
| `EuroCall_K100_16pt` | `0.110944` | `0.111556` | **`6.12e-04`** | `2.91e-04` | `2.13e-15` | `3.51e-16` | PASS |
| `EuroCall_K90_16pt` | `0.160792` | `0.159700` | **`1.09e-03`** | `1.57e-04` | `1.97e-15` | `1.11e-16` | PASS |

- **Heisenberg Quadratic Scaling (`M=16..2048`):** QAE log-log slope **`-1.043`** vs Classical Monte Carlo **`-0.500`** (`26.18x` error reduction at equal oracle calls `M=2048`).
- **64-Payoff OpenMP Batch (`n=4, m=10`):** `64/64 PASS`, max err `1.13e-03`, `279.16 -> 108.81 ms` (**`2.57x`** speedup).

#### 2. v22 Certified 1Q & 2Q Clifford RB + PTM/Choi CPTP Verification

- **Clifford Group $C_1$:** `|C_1| = 24`, unitarity `6.28e-16`, exact closure & Pauli conjugation `PASS`.
- **1-Qubit RB (`384 seqs`, `p_depol=0.015, gamma=0.008, rot=0.035`):** $p_{\text{fit}} = 0.979445$ ($p_{\text{exact}} = 0.979341$), $F_{\text{avg}} = 0.989722$ (err **`5.19e-05`**), $\lambda_{\min}(\Lambda) = 3.75\times 10^{-3}$, TP err `0.00e+00`.
- **2-Qubit RB (`384 seqs`, uniform `|C_2|=11,520`, `p_depol=0.025, gamma=0.008, rot=0.030`):** $p_{\text{fit}} = 0.966306$ ($p_{\text{exact}} = 0.966224$), $F_{\text{avg}} = 0.974729$ (err **`6.11e-05`**), $\lambda_{\min}(\Lambda) = 1.56\times 10^{-3}$, TP err `5.55e-17`.
- **64-Noise-Point OpenMP 2Q RB Sweep (`256 seqs/pt`):** `64/64 PASS`, max $F_{\text{avg}}$ err **`2.75e-04`**, $\lambda_{\min}(\Lambda) \ge 3.12\times 10^{-4}$, `1030.40 -> 369.13 ms` (**`2.79x`** speedup).

### v8.0.0 – v1.0.0 Benchmarks (Preserved & Continuously Verified)

- **v19–v20 (Exact HHL & 2D Triangular Color Code):** 2x2–8x8 HHL `F=1.000000` (64x **`2.86x`** OMP); `[[7,1,3]]` & `[[19,1,5]]` Color Code `2.84x` OMP sweep.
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

- **Gate 1:** `sha256sum -c ORACLE.sha256 ORACLE_V2.sha256 ... ORACLE_V9.sha256`
- **Gate 2:** `-Wall -Wextra -Werror` build & run of `test_oracle`..`test_v9_oracle` (**162/162 tests**), `libnorthstar_quantum.so`, and `tests/test_cabi_v1..v9.py`
- **Gate 3:** Full v1–v9 silicon benchmarks (`results/quantum_v1..v9_results.json`), JSON schema/threshold audit, and Zero-CDN dashboard (`site/index.html`)
- **Gate 4:** ASan + UBSan sanitizer audit on all 9 oracle test suites and all 9 benchmark smoke suites

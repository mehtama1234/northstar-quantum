# NorthStar-Quantum v5.0.0

Hardware-verified, self-contained C++20 Fault-Tolerant Quantum Error Correction & Simulation library for x86_64 AVX2/FMA CPUs — featuring **Quantum LDPC (`BP+OSD`) Decoders (`[[72,12,6]]` Bivariate Bicycle & `[[130,4,6]]` Hypergraph Product)**, **15-to-1 / 225-to-1 Bravyi-Kitaev Magic-State Distillation (`[[15,1,3]]` Reed-Muller T-Factory)**, QML Parameter-Shift Variational Classifiers, Ross-Selinger Clifford+T Synthesis, Open-System Lindblad RK4, QPE & Shor Period-Finding, 1D TFIM Suzuki-Trotter Dynamics, 6-Qubit Molecular VQE, Noisy Kraus Decoherence, 50-Qubit MPS Tensor Networks, QAOA Max-Cut, and Surface-Code QEC — with **Quintuple Frozen FP64 Oracles ("No Self-Grading" Contract, 90/90 tests)**, unified backwards-compatible C ABI v5 (`libnorthstar_quantum.so`), zero-dependency Python `ctypes` SDK, and Zero-CDN SVG dashboard.

## Architecture & Strict "No Self-Grading" Contract

1. **Frozen v1–v4 FP64 Quantum Oracles ([`ORACLE.sha256`](ORACLE.sha256) – [`ORACLE_V4.sha256`](ORACLE_V4.sha256) — untouched bit-exact)**
   - **v1** ([`oracle/quantum_oracle.hpp`](oracle/quantum_oracle.hpp), 18 tests): Exact Statevector (`< 1e-12`), 4-Qubit H2 VQE (`< 1e-6 Ha`), Planar Surface-Code QEC.
   - **v2** ([`oracle/quantum_v2_oracle.hpp`](oracle/quantum_v2_oracle.hpp), 18 tests): CPTP Density-Matrix & Kraus Decoherence (`< 1e-12`), 50-Qubit MPS (`< 1e-11`), QAOA Max-Cut brute-force.
   - **v3** ([`oracle/quantum_v3_oracle.hpp`](oracle/quantum_v3_oracle.hpp), 18 tests): QPE & Shor Period-Finding, 1D TFIM Exact Krylov/Taylor Dynamics, 6-Qubit `64x64` LiH VQE.
   - **v4** ([`oracle/quantum_v4_oracle.hpp`](oracle/quantum_v4_oracle.hpp), 18 tests): QML Parameter-Shift Exact Gradients (`< 1e-12`), Clifford+T 2x2 Unitary Verifier (`< 1e-5` spectral, `< 1e-14` unitarity), Lindblad RK4 `T1/T2` & Jacobi PSD Verifier.

2. **Frozen v5 FP64 / GF(2) Fault-Tolerant qLDPC & Magic-State Distillation Oracle ([`oracle/quantum_v5_oracle.hpp`](oracle/quantum_v5_oracle.hpp), locked in [`ORACLE_V5.sha256`](ORACLE_V5.sha256))**
   - **Quantum LDPC (`BP+OSD`) Verifier (`v13`):** Independently checks GF(2) CSS orthogonality $H_X H_Z^T \equiv 0 \pmod 2$, exact rank $n - \text{rank}(H_X) - \text{rank}(H_Z) = k$, canonical symplectic logical pairing $L_X L_Z^T \equiv I_k \pmod 2$, per-shot syndrome satisfaction $H_X e_Z \equiv s_X \equiv H_X \hat{e}_Z \pmod 2$, logical error check $L_X (e_Z \oplus \hat{e}_Z) \equiv 0 \pmod 2$, and sub-threshold suppression ($p_L < p_{\text{phys}}$).
   - **15-to-1 Bravyi-Kitaev Magic-State Distillation Verifier (`v14`):** Independently verifies `[[15, 1, 3]]` punctured Reed-Muller CSS stabilizers & brute-force $2^{15} = 32768$-state Hamming weight enumerator (`A_even`, `A_odd`), exact MacWilliams closed-form & polynomial $P_{\text{acc}}(p)$, $p_{\text{out}}(p)$, 2-round $p_{\text{out}}^{(2)}(p)$ (`< 1e-12`), T-factory overhead, and cubic scaling slope `~3.0` ($p_{\text{out}} \approx 35 p^3$).
   - Validated by **18 adversarial & positive tests** in [`tests/test_v5_oracle.cpp`](tests/test_v5_oracle.cpp) (**90/90** total oracle tests across v1–v5).

3. **Evolved C++20 Solvers (`v0` – `v14`)**
   - `v0`–`v12` (v1.0.0–v4.0.0): AVX2+OMP statevector, 1024q CHP stabilizer, H2 VQE & Surface-Code QEC, Noisy Kraus DM, 50q MPS, QAOA Max-Cut, QPE & Shor, 1D TFIM Trotter S4, 6q LiH VQE, QML Param-Shift VQC, Ross-Selinger Clifford+T Synthesis, Lindblad RK4.
   - [`solvers/v13_qldpc_bposd.hpp`](solvers/v13_qldpc_bposd.hpp): **Quantum LDPC `BP+OSD` Decoder** with exact `[[72, 12, 6]]` Bivariate Bicycle code (Bravyi et al., *Nature* 2024) and `[[130, 4, 6]]` Hypergraph Product code (Tillich-Zémor), normalized min-sum BP + bit-packed GF(2) OSD-0 / OSD-CS (Order-1 Combination Sweep), and deterministic SplitMix64 4-core OpenMP shot parallelism.
   - [`solvers/v14_magic_state_distill.hpp`](solvers/v14_magic_state_distill.hpp): **15-to-1 Bravyi-Kitaev Magic-State Distillation & Multi-Round T-Factory Verifier** with exact `[[15, 1, 3]]` Reed-Muller stabilizer projector (1-round 15-to-1 & 2-round 225-to-1 cascade), bit-packed `uint16_t` Monte-Carlo simulator, and OpenMP multi-round factory sweeps.

4. **Unified C ABI v5 & Zero-Dependency Python SDK**
   - [`cabi/northstar_quantum_cabi.h`](cabi/northstar_quantum_cabi.h) / [`cabi/northstar_quantum_cabi.cpp`](cabi/northstar_quantum_cabi.cpp) compiled to `lib/libnorthstar_quantum.so` (`-std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror`, 0 warnings).
   - `ns_quantum_version()` -> `"5.0.0"`, `ns_quantum_abi_version()` -> `5` (100% backwards-compatible with all v1–v4 symbols).
   - v5 exports: `ns_quantum_qldpc_bposd`, `ns_quantum_magic_state_distill`.
   - Zero-dep Python `ctypes` wrapper in [`python/northstar_quantum/__init__.py`](python/northstar_quantum/__init__.py), verified by [`tests/test_cabi_v1.py`](tests/test_cabi_v1.py) – [`tests/test_cabi_v5.py`](tests/test_cabi_v5.py).

## Measured Silicon Results (4-Core x86_64 AVX2/FMA, `gpu_measured: false`)

Full hardware-verified outputs are stored in [`results/quantum_v1_results.json`](results/quantum_v1_results.json) – [`results/quantum_v5_results.json`](results/quantum_v5_results.json), and rendered in the Zero-CDN dashboard [`site/index.html`](site/index.html).

### v5.0.0 Benchmarks

#### 1. v13 Quantum LDPC `BP+OSD` (3,000 Shots/Point, 100% GF(2) Syndrome Satisfaction)

| qLDPC Code | $p_{\text{phys}}$ | Syndrome OK | $p_L$ (Block) | BP / OSD Fallback | Scalar -> OMP | Speedup | Oracle |
|---|---:|---:|---:|---:|---:|---:|---|
| `BB_72_12_6` (`[[72, 12, 6]]`) | `0.005` | `100.0%` | **`0.00000`** | `99.97% / 0.03%` | `8.41 -> 8.14 ms` | `1.03x` | PASS |
| `BB_72_12_6` (`[[72, 12, 6]]`) | `0.010` | `100.0%` | **`0.00333`** | `99.73% / 0.27%` | `16.38 -> 11.25 ms` | **`1.46x`** | PASS |
| `BB_72_12_6` (`[[72, 12, 6]]`) | `0.020` | `100.0%` | **`0.01433`** | `98.73% / 1.27%` | `18.92 -> 12.72 ms` | **`1.49x`** | PASS |
| `HGP_130_4_6` (`[[130, 4, 6]]`) | `0.005` | `100.0%` | **`0.00000`** | `98.40% / 1.60%` | `20.87 -> 14.43 ms` | **`1.45x`** | PASS |
| `HGP_130_4_6` (`[[130, 4, 6]]`) | `0.010` | `100.0%` | **`0.00033`** | `95.17% / 4.83%` | `35.19 -> 15.78 ms` | **`2.23x`** | PASS |
| `HGP_130_4_6` (`[[130, 4, 6]]`) | `0.020` | `100.0%` | **`0.00167`** | `86.63% / 13.37%` | `68.68 -> 30.29 ms` | **`2.27x`** | PASS |

#### 2. v14 15-to-1 & 225-to-1 Bravyi-Kitaev Magic-State Distillation (`[[15, 1, 3]]` Reed-Muller)

| Input $p_{\text{in}}$ | $P_{\text{acc}}$ (1r) | $p_{\text{out}}$ (1-Round 15-to-1) | $p_{\text{out}}$ (2-Round 225-to-1) | T-Overhead (1r / 2r) | Oracle Error | Oracle |
|---:|---:|---:|---:|---:|---:|---|
| `0.005` | `0.927573` | **`4.442e-06`** | **`3.067e-15`** | `16.17 / 242.6` | `8.47e-22` | PASS |
| `0.010` | `0.860090` | **`3.609e-05`** | **`1.645e-12`** | `17.44 / 261.7` | `0.00e+00` | PASS |
| `0.020` | `0.738803` | **`2.980e-04`** | **`9.270e-10`** | `20.30 / 305.9` | `1.63e-19` | PASS |
| `0.050` | `0.466063` | **`5.140e-03`** | **`4.829e-06`** | `32.18 / 521.6` | `5.20e-18` | PASS |

- **Cubic Suppression Verification (`p = 0.005 -> 0.020`):** Measured slope = **`3.0340`** (target `~3.0`), leading coefficient = **`35.53`** (target `~35.0`, $p_{\text{out}} \approx 35 p^3$).
- **Multi-Round T-Factory OpenMP Sweep (128 grid points × 20,000 MC shots):** Scalar `145.70 ms` -> OpenMP `54.90 ms` (**`2.65x`** speedup, bit-exact match, max oracle error `5.20e-18`).

### v4.0.0 – v1.0.0 Benchmarks (Preserved & Continuously Verified)

- **v10 QML Parameter-Shift VQC (6q, 3L, 36 params):** `100.0%` train/test accuracy, grad err `<= 3.44e-16`, **`7.03x`** AVX2+OMP batch speedup.
- **v11 Ross-Selinger Clifford+T Synthesis:** 5 canonical angles, `T = 60–64`, spectral error `<= 9.71e-07`, unitarity `< 1e-14`, **`2.93x`** OMP batch speedup.
- **v12 Lindblad RK4 (1q–5q):** 1q `T1/T2` exact match `7.26e-12`, 5q (`32x32` $\rho$) **`2.37x`** AVX2+OMP speedup.
- **v7–v9 (Shor / TFIM / 6q LiH VQE):** Shor `N=15,21,35`, TFIM S4 slope `3.99` (**`20.28x`**), LiH VQE `<= 1.51e-14 Ha`.
- **v1–v6 (Statevec / CHP / Surface-Code QEC / Noisy DM / 50q MPS / QAOA):** `20q` SV **`12.90x`**, `1024q` CHP, `512x512` DM **`13.21x`**, `50q` MPS, Petersen-10 `0.9770`.

## Quick Start & 4-Gate Verification

```bash
./scripts/run_all_gates.sh
```

- **Gate 1:** `sha256sum -c ORACLE.sha256 ORACLE_V2.sha256 ORACLE_V3.sha256 ORACLE_V4.sha256 ORACLE_V5.sha256`
- **Gate 2:** `-Wall -Wextra -Werror` build & run of `test_oracle`..`test_v5_oracle` (**90/90 tests**), `libnorthstar_quantum.so`, and `tests/test_cabi_v1..v5.py`
- **Gate 3:** Full v1–v5 silicon benchmarks (`results/quantum_v1..v5_results.json`), JSON schema/threshold audit, and Zero-CDN dashboard (`site/index.html`)
- **Gate 4:** ASan + UBSan sanitizer audit on all 5 oracle test suites and all 5 benchmark smoke suites

# NorthStar-Quantum v1.0.0

Hardware-verified, self-contained C++20 Quantum Simulation & Quantum Error Correction (QEC) library for x86_64 AVX2/FMA CPUs with a **Frozen FP64 Oracle ("No Self-Grading" Contract)**, unified C ABI (`libnorthstar_quantum.so`), zero-dependency Python `ctypes` SDK, and Zero-CDN SVG dashboard.

## Architecture & Strict "No Self-Grading" Contract

1. **Frozen FP64 Quantum & QEC Oracle ([`oracle/quantum_oracle.hpp`](oracle/quantum_oracle.hpp), locked in [`ORACLE.sha256`](ORACLE.sha256))**
   - **Exact Statevector Oracle:** verifies finiteness, exact normalization `|sum |psi_i|^2 - 1.0| < 1e-12`, and `||psi_solver - psi_oracle||_inf < 1e-12` against a scalar FP64 reference.
   - **Exact Quantum Chemistry Oracle (H2 4-Qubit Jordan-Wigner STO-3G):** evaluates `<psi|H_H2(R)|psi>` directly from the 15-term Pauli Hamiltonian, computes `E_exact` via an independent `16x16` Jacobi symmetric eigensolver, and enforces both the variational bound `E >= E_exact - 1e-12` and `|E - E_exact| < 1e-6 Ha`.
   - **Exact Planar Surface-Code QEC Oracle:** verifies 100% syndrome satisfaction `H_Z * (e ^ c) == 0 (mod 2)` and exact logical X parity `L_Z * (e ^ c) (mod 2)` on `d x d` planar lattices (`N = d^2 + (d-1)^2` data qubits).
   - Validated by **18 adversarial & positive tests** in [`tests/test_oracle.cpp`](tests/test_oracle.cpp).

2. **Evolved C++20 Solvers**
   - [`solvers/v0_scalar_statevec.hpp`](solvers/v0_scalar_statevec.hpp): Scalar FP64 AoS baseline (`H, X, Y, Z, S, T, RX, RY, RZ, CNOT, CZ, CP`).
   - [`solvers/v1_avx2_omp_statevec.hpp`](solvers/v1_avx2_omp_statevec.hpp): 64-byte aligned SoA (`re[]`, `im[]`) **AVX2+FMA+OpenMP 4-Core** simulator with L2 cache-blocked low-qubit gate fusion (`q < 12`) and dual-stride branchless 2-qubit kernels.
   - [`solvers/v2_stabilizer_chp.hpp`](solvers/v2_stabilizer_chp.hpp): Bit-packed `uint64_t` + AVX2 (`_mm256_xor_si256`) Aaronson-Gottesman CHP stabilizer simulator scaling to `n = 1,024+` qubits in milliseconds.
   - [`solvers/v3_vqe_and_qec.hpp`](solvers/v3_vqe_and_qec.hpp):
     - **VQE H2 Optimizer:** 4-qubit UCCSD ansatz + exact parameter-shift Newton/Armijo optimization (`|E_vqe - E_exact| <= 4.44e-16 Ha`).
     - **Planar Surface-Code MWPM Decoder:** connected-component decomposition + exact bitmask DP (`k <= 14`) + exact Edmonds' Weighted Blossom MWPM (`k > 14`), guaranteeing 100% codespace recovery and sub-threshold exponential logical error suppression.

3. **Unified C ABI & Zero-Dependency Python SDK**
   - [`cabi/northstar_quantum_cabi.h`](cabi/northstar_quantum_cabi.h) / [`cabi/northstar_quantum_cabi.cpp`](cabi/northstar_quantum_cabi.cpp) compiled to `lib/libnorthstar_quantum.so` (`-std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror`, 0 warnings).
   - Exported C symbols: `ns_quantum_version` (`"1.0.0"`), `ns_quantum_abi_version` (`1`), `ns_quantum_ghz_statevec`, `ns_quantum_stabilizer_1024`, `ns_quantum_vqe_h2`, `ns_quantum_surface_code_qec`.
   - Zero-dep Python `ctypes` wrapper in [`python/northstar_quantum/__init__.py`](python/northstar_quantum/__init__.py) and E2E test in [`tests/test_cabi_v1.py`](tests/test_cabi_v1.py).

## Measured Silicon Results (4-Core x86_64 AVX2/FMA, `gpu_measured: false`)

Full hardware-verified output is stored in [`results/quantum_v1_results.json`](results/quantum_v1_results.json) and rendered in the Zero-CDN dashboard [`site/index.html`](site/index.html).

### 1. Statevector Scaling (20-Layer QFT / Entangling Circuit)

| Qubits (Amplitudes) | Gates | `v0` Scalar | `v1` AVX2+OMP | Speedup | `L_inf` vs `v0` | `\|Norm - 1\|` |
|---|---:|---:|---:|---:|---:|---:|
| `n = 14` (16,384) | 1,570 | 151.93 ms | 28.39 ms | **5.35x** | `6.80e-17` | `4.17e-14` |
| `n = 18` (262,144) | 1,690 | 2,533.84 ms | 709.30 ms | **3.57x** | `1.91e-17` | `3.64e-14` |
| `n = 20` (1,048,576, 16 MiB) | 1,750 | 11,289.06 ms | 1,176.29 ms | **9.60x** | `1.11e-17` | `6.02e-14` |

### 2. Bit-Packed AVX2/uint64 CHP Stabilizer

- **Cross-Verification vs `v1` Statevector (`n = 12`, 20-layer random Clifford):** `12/12` (`100%` exact `<Z_q>` match).
- **`n = 64`:** GHZ+Measure `0.070 ms`, Clifford(depth=10) `0.418 ms` (PASS).
- **`n = 256`:** GHZ+Measure `1.295 ms`, Clifford(depth=10) `4.397 ms` (PASS).
- **`n = 1,024`:** GHZ+Measure `49.167 ms`, Clifford(depth=10) `82.529 ms` (PASS).

### 3. VQE H2 Molecule (4-Qubit Jordan-Wigner STO-3G)

| Bond Length `R` | VQE Energy (Ha) | Exact 16x16 (Ha) | `\|Error\|` (Ha) | Oracle |
|---:|---:|---:|---:|---|
| `0.735 A` | `-1.1372701747` | `-1.1372701747` | `4.44e-16` | PASS |
| `1.000 A` | `-1.3154045984` | `-1.3154045984` | `2.22e-16` | PASS |
| `1.500 A` | `-1.2534069271` | `-1.2534069271` | `4.44e-16` | PASS |
| `2.000 A` | `-1.1911665712` | `-1.1911665712` | `4.44e-16` | PASS |

### 4. Planar Surface-Code QEC (Exact MWPM, 2,000 Shots / Point)

**100.00% codespace recovery** (`H_Z * (e ^ c) == 0`) verified by the frozen oracle across all 30,000 shots:

| Physical `p` | `d = 5` (41q) | `d = 7` (85q) | `d = 9` (145q) |
|---:|---:|---:|---:|
| `0.01` | `0.00000` (0/2000) | `0.00000` (0/2000) | `0.00000` (0/2000) |
| `0.02` | `0.00300` (6/2000) | `0.00050` (1/2000) | `0.00000` (0/2000) |
| `0.03` | `0.01000` (20/2000) | `0.00550` (11/2000) | `0.00150` (3/2000) |
| `0.04` | `0.01500` (30/2000) | `0.00700` (14/2000) | `0.00350` (7/2000) |
| `0.05` | `0.03050` (61/2000) | `0.01750` (35/2000) | `0.00800` (16/2000) |

## Quick Start & 4-Gate Verification

```bash
./scripts/run_all_gates.sh
```

- **Gate 1:** `sha256sum -c ORACLE.sha256`
- **Gate 2:** `-Wall -Wextra -Werror` build of `test_oracle` (18 tests), `libnorthstar_quantum.so`, and Python SDK E2E test (`tests/test_cabi_v1.py`)
- **Gate 3:** Full silicon benchmark (`results/quantum_v1_results.json`), JSON schema/threshold audit, and Zero-CDN dashboard (`site/index.html`)
- **Gate 4:** ASan + UBSan audit on `test_oracle` and `bench_quantum --smoke`

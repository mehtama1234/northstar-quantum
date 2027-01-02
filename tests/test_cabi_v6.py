#!/usr/bin/env python3
"""End-to-end verification of NorthStar-Quantum v6.0.0 C ABI & Python SDK."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_quantum import NorthStarQuantum


def main() -> int:
    ns = NorthStarQuantum()

    assert ns.version in ("6.0.0", "7.0.0", "8.0.0", "9.0.0"), f"Unexpected version: {ns.version}"
    assert ns.abi_version >= 6, f"Expected ABI version >= 6, got {ns.abi_version}"
    print(f"[PASS] ABI version={ns.abi_version}, version={ns.version} (v6 backwards-compat)")

    # 1. v15 QITE & Quantum Lanczos (Heisenberg XXX & 1D TFIM, n=4, 6, 8)
    for model_id, label, j_val, h_val in (
        (0, "Heisenberg_XXX", 1.0, 0.0),
        (1, "TFIM_1D", 1.0, 0.8),
    ):
        for n in (4, 6, 8):
            res = ns.qite_lanczos(
                model_id=model_id,
                n_qubits=n,
                j=j_val,
                h=h_val,
                dtau=0.08,
                n_steps=70 if n < 8 else 80,
            )
            assert res.oracle_passed, f"Oracle rejected v15 {label} n={n}"
            assert res.energy_error < 1e-10, f"Energy error too large: {res.energy_error}"
            assert res.eigenstate_residual < 1e-5, f"Residual too large: {res.eigenstate_residual}"
            print(
                f"[PASS] QITE+QLanczos {label} n={n}: E0={res.final_energy:.10f}, "
                f"err={res.energy_error:.2e}, res={res.eigenstate_residual:.2e}, "
                f"{res.elapsed_ms:.2f} ms"
            )

    # 2. v16 Fault-Tolerant Lattice-Surgery CNOT (d=3, 5, 7 -> N=21, 55, 105)
    for d, expected_n, shots in ((3, 21, 16), (5, 55, 8), (7, 105, 4)):
        res = ns.lattice_surgery_cnot(distance=d, shots=shots, seed=6000 + d)
        assert res.oracle_passed, f"Oracle rejected v16 lattice surgery d={d}"
        assert res.n_qubits == expected_n, f"Expected N={expected_n}, got {res.n_qubits}"
        assert res.basis_passed_count == 4, f"Expected 4/4 basis states, got {res.basis_passed_count}"
        assert res.bell_z1z2 == 1 and res.bell_x1x2 == 1, (
            f"Expected Bell (+1,+1), got ({res.bell_z1z2},{res.bell_x1x2})"
        )
        assert res.stabilizer_invariance_rate == 1.0, (
            f"Expected 100% stabilizer invariance, got {res.stabilizer_invariance_rate}"
        )
        print(
            f"[PASS] Lattice Surgery CNOT d={d} (N={res.n_qubits}q, {res.shots} shots): "
            f"basis={res.basis_passed_count}/4, Bell=(+1,+1), "
            f"stab_inv={100*res.stabilizer_invariance_rate:.1f}%, {res.elapsed_ms:.2f} ms"
        )

    print("\nC ABI v6 + Python SDK E2E Verification: ALL PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

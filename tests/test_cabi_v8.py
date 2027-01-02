#!/usr/bin/env python3
"""End-to-end verification of NorthStar-Quantum v8.0.0 C ABI & Python SDK."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_quantum import NorthStarQuantum


def main() -> int:
    ns = NorthStarQuantum()

    assert ns.version in ("8.0.0", "9.0.0"), f"Unexpected version: {ns.version}"
    assert ns.abi_version >= 8, f"Expected ABI version >= 8, got {ns.abi_version}"
    print(f"[PASS] ABI version={ns.abi_version}, version={ns.version} (v8 backwards-compat)")

    # 1. v19 Exact HHL Quantum Linear Solver (2x2, 4x4, 8x8)
    for n_sys, rhs_mode in ((1, 0), (2, 1), (3, 0)):
        res = ns.hhl_solve(n_sys=n_sys, n_clock=9, diag_shift=2.5, rhs_mode=rhs_mode)
        assert res.oracle_passed, f"Oracle rejected v19 HHL {res.matrix_dim}x{res.matrix_dim}"
        assert res.fidelity > 0.999, f"Fidelity too low: {res.fidelity}"
        assert res.normalized_residual < 1e-2, f"Residual too high: {res.normalized_residual}"
        assert res.max_unitarity_err < 1e-12, f"Unitarity err too high: {res.max_unitarity_err}"
        assert res.ancilla_prob_err < 1e-12, f"Ancilla prob err too high: {res.ancilla_prob_err}"
        print(
            f"[PASS] v19 HHL {res.matrix_dim}x{res.matrix_dim}: kappa={res.condition_number:.3f}, "
            f"F={res.fidelity:.6f}, res={res.normalized_residual:.2e}, "
            f"unit={res.max_unitarity_err:.2e}, anc_err={res.ancilla_prob_err:.2e}, "
            f"{res.elapsed_ms:.2f} ms"
        )

    # 2. v20 Certified 2D Triangular Color-Code ([[7,1,3]] & [[19,1,5]])
    r3 = ns.color_code_bench(distance=3, p_phys=0.01, shots=100000, seed=0x20270800)
    r5 = ns.color_code_bench(distance=5, p_phys=0.01, shots=100000, seed=0x20270801)
    assert r3.oracle_passed and r3.n_qubits == 7 and r3.k_logical == 1
    assert r5.oracle_passed and r5.n_qubits == 19 and r5.k_logical == 1
    assert abs(r3.syndrome_satisfaction_rate - 1.0) < 1e-12
    assert abs(r5.syndrome_satisfaction_rate - 1.0) < 1e-12
    assert abs(r3.weight_t_recovery_rate - 1.0) < 1e-12
    assert abs(r5.weight_t_recovery_rate - 1.0) < 1e-12
    assert r3.transversal_max_fid_err < 1e-14 and r5.transversal_max_fid_err < 1e-14
    assert r5.logical_err_rate < r3.logical_err_rate < 0.01, (
        f"Expected p_L(d=5) < p_L(d=3) < 0.01, got {r5.logical_err_rate} vs {r3.logical_err_rate}"
    )
    print(
        f"[PASS] v20 [[7,1,3]] p=0.01: p_L={r3.logical_err_rate:.6f}, "
        f"w<=1={r3.weight_t_recovery_rate:.3f}, trans_err={r3.transversal_max_fid_err:.2e}"
    )
    print(
        f"[PASS] v20 [[19,1,5]] p=0.01: p_L={r5.logical_err_rate:.6f}, "
        f"w<=2={r5.weight_t_recovery_rate:.3f}, trans_err={r5.transversal_max_fid_err:.2e}"
    )

    print("\nC ABI v8 + Python SDK E2E Verification: ALL PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

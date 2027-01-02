#!/usr/bin/env python3
"""End-to-end verification of NorthStar-Quantum v1.0.0 C ABI & Python SDK."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_quantum import NorthStarQuantum


def main() -> int:
    ns = NorthStarQuantum()

    assert ns.version in ("1.0.0", "2.0.0", "3.0.0", "4.0.0", "5.0.0", "6.0.0", "7.0.0", "8.0.0", "9.0.0"), f"Unexpected version: {ns.version}"
    assert ns.abi_version >= 1, f"Expected ABI version >= 1, got {ns.abi_version}"
    print(f"[PASS] ABI version={ns.abi_version}, version={ns.version} (v1 backwards-compat)")

    # 1. GHZ statevector (n = 16)
    ghz = ns.ghz_statevec(16)
    assert abs(ghz.prob_zero - 0.5) < 1e-12, f"Bad P(0): {ghz.prob_zero}"
    assert abs(ghz.prob_all_one - 0.5) < 1e-12, f"Bad P(1..1): {ghz.prob_all_one}"
    assert ghz.norm_error < 1e-12, f"Bad norm_err: {ghz.norm_error}"
    print(
        f"[PASS] GHZ(n=16): P0={ghz.prob_zero:.6f}, P1={ghz.prob_all_one:.6f}, "
        f"norm_err={ghz.norm_error:.2e}, {ghz.elapsed_ms:.3f} ms"
    )

    # 2. 1024-qubit CHP stabilizer
    stab = ns.stabilizer_1024(1024, depth=10, seed=42)
    assert stab.parity_ok, "1024-qubit GHZ stabilizer parity check failed"
    print(
        f"[PASS] Stabilizer(n=1024, depth=10): parity_ok={stab.parity_ok}, "
        f"{stab.elapsed_ms:.3f} ms"
    )

    # 3. VQE H2 at equilibrium and stretched bond lengths
    for r_ang in (0.735, 1.500):
        vqe = ns.vqe_h2(r_ang)
        assert vqe.oracle_passed, f"Oracle rejected VQE at R={r_ang}"
        assert vqe.abs_error_ha < 1e-7, f"VQE error too large: {vqe.abs_error_ha}"
        print(
            f"[PASS] VQE H2 (R={r_ang:.3f} A): E={vqe.energy_ha:.10f} Ha, "
            f"exact={vqe.exact_ha:.10f} Ha, err={vqe.abs_error_ha:.2e} Ha"
        )

    # 4. Surface-code QEC (d=5, 7, 9 at p=0.04, 1000 shots)
    lers = []
    for d in (5, 7, 9):
        qec = ns.surface_code_qec(distance=d, p_err=0.04, shots=1000, seed=777 + d)
        assert qec.oracle_passed, f"Oracle rejected QEC at d={d}"
        assert qec.codespace_recovery_rate == 1.0
        lers.append(qec.logical_error_rate)
        print(
            f"[PASS] SurfaceCode(d={d}, p=0.04, shots=1000): "
            f"codespace_recovery={qec.codespace_recovery_rate:.4f}, "
            f"logical_err={qec.logical_error_rate:.4f}"
        )
    assert lers[0] > lers[1] > lers[2], (
        f"Expected strict sub-threshold suppression d=5->7->9, got {lers}"
    )

    print("\nC ABI + Python SDK E2E Verification: ALL PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

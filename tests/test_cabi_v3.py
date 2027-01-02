#!/usr/bin/env python3
"""End-to-end verification of NorthStar-Quantum v3.0.0 C ABI & Python SDK."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_quantum import NorthStarQuantum


def main() -> int:
    ns = NorthStarQuantum()

    assert ns.version in ("3.0.0", "4.0.0", "5.0.0", "6.0.0", "7.0.0", "8.0.0", "9.0.0"), f"Unexpected version: {ns.version}"
    assert ns.abi_version >= 3, f"Expected ABI version >= 3, got {ns.abi_version}"
    print(f"[PASS] ABI version={ns.abi_version}, version={ns.version} (v3 backwards-compat)")

    # 1. Shor quantum period-finding factorization for N = 15, 21, 35
    for n, t_anc, exp_p, exp_q in ((15, 8, 3, 5), (21, 9, 3, 7), (35, 10, 5, 7)):
        sh = ns.shor_factor(n=n, t_ancilla=t_anc)
        assert sh.oracle_passed, f"Oracle rejected Shor(N={n})"
        assert (sh.factor_p, sh.factor_q) == (exp_p, exp_q), (
            f"Bad factors for N={n}: got ({sh.factor_p}, {sh.factor_q})"
        )
        print(
            f"[PASS] Shor(N={n}, t={t_anc}): a={sh.base_a}, r={sh.period_r}, "
            f"{sh.factor_p} x {sh.factor_q} = {n}, {sh.elapsed_ms:.3f} ms"
        )

    # 2. 4th-order Suzuki-Trotter TFIM on n = 8 (exact Krylov oracle checked) & n = 16
    tf8 = ns.trotter_tfim(n_qubits=8, j=1.0, h=0.7, total_time=1.0, steps=100, order=4)
    assert tf8.oracle_passed, "Oracle rejected 4th-order Trotter TFIM (n=8)"
    assert tf8.l2_error < 1e-7, f"4th-order L2 error too large: {tf8.l2_error}"
    assert tf8.norm_error < 1e-12, f"Norm error too large: {tf8.norm_error}"
    print(
        f"[PASS] Trotter-TFIM(n=8, order=4, steps=100): <Z0>={tf8.mag_z0:.6f}, "
        f"L2={tf8.l2_error:.2e}, norm_err={tf8.norm_error:.2e}, {tf8.elapsed_ms:.3f} ms"
    )

    tf16 = ns.trotter_tfim(n_qubits=16, j=1.0, h=0.7, total_time=0.5, steps=10, order=4)
    assert tf16.oracle_passed, "Oracle rejected 4th-order Trotter TFIM (n=16)"
    assert tf16.norm_error < 1e-12, f"Norm error too large: {tf16.norm_error}"
    print(
        f"[PASS] Trotter-TFIM(n=16, order=4, steps=10): <Z0>={tf16.mag_z0:.6f}, "
        f"norm_err={tf16.norm_error:.2e}, {tf16.elapsed_ms:.3f} ms"
    )

    # 3. 6-Qubit Minimal-Basis LiH VQE (R = 1.60 A & 2.50 A)
    for r_ang in (1.60, 2.50):
        vqe = ns.vqe_6q_lih(r_ang)
        assert vqe.oracle_passed, f"Oracle rejected 6q LiH VQE at R={r_ang}"
        assert vqe.abs_error_ha < 1e-6, f"6q LiH VQE error too large: {vqe.abs_error_ha}"
        print(
            f"[PASS] VQE-6q-LiH(R={r_ang:.2f} A): E={vqe.energy_ha:.10f} Ha, "
            f"exact={vqe.exact_ha:.10f} Ha, err={vqe.abs_error_ha:.2e} Ha, "
            f"{vqe.elapsed_ms:.2f} ms"
        )

    print("\nC ABI v3 + Python SDK E2E Verification: ALL PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""End-to-end verification of NorthStar-Quantum v7.0.0 C ABI & Python SDK."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_quantum import NorthStarQuantum


def main() -> int:
    ns = NorthStarQuantum()

    assert ns.version in ("7.0.0", "8.0.0", "9.0.0"), f"Unexpected version: {ns.version}"
    assert ns.abi_version >= 7, f"Expected ABI version >= 7, got {ns.abi_version}"
    print(f"[PASS] ABI version={ns.abi_version}, version={ns.version} (v7 backwards-compat)")

    # 1. v17 QSP / QSVT Phase-Angle Synthesizer
    qsp_cases = (
        (0, 2.0, 20, 1e-6, 1e-8, "Jacobi-Anger cos(2x)"),
        (0, 4.0, 26, 1e-6, 1e-8, "Jacobi-Anger cos(4x)"),
        (1, 3.0, 45, 1e-6, 1e-6, "QSVT Matrix Inversion kappa=3"),
        (2, 6.0, 31, 1e-4, 1e-4, "QSP Sign Filter 0.9*erf(6x)"),
    )
    for target_id, param, deg, max_err, strict_err, label in qsp_cases:
        res = ns.qsp_qsvt(
            target_id=target_id,
            param=param,
            degree=deg,
            max_allowed_error=max_err,
        )
        assert res.oracle_passed, f"Oracle rejected v17 {label}"
        assert res.max_approx_err < strict_err, f"{label} approx err too high: {res.max_approx_err}"
        assert res.max_unitarity_err < 1e-13, f"{label} SU(2) unitarity err: {res.max_unitarity_err}"
        assert res.max_pq_err < 1e-13, f"{label} |P|^2+(1-x^2)|Q|^2 err: {res.max_pq_err}"
        print(
            f"[PASS] v17 {label}: deg={res.degree}, iters={res.iterations}, "
            f"approx={res.max_approx_err:.2e}, unit={res.max_unitarity_err:.2e}, "
            f"{res.elapsed_ms:.2f} ms"
        )

    # 2. v18 AVX2+OpenMP Quantum Gibbs State & TFD Thermalizer
    gibbs_cases = (
        (0, "Heisenberg_XXX", 4, 1.0, 0.0, 1.0),
        (0, "Heisenberg_XXX", 6, 1.0, 0.0, 2.0),
        (0, "Heisenberg_XXX", 8, 1.0, 0.0, 1.0),
        (1, "TFIM_1D", 4, 1.0, 0.8, 1.0),
        (1, "TFIM_1D", 6, 1.0, 0.8, 2.0),
        (1, "TFIM_1D", 8, 1.0, 0.8, 1.0),
    )
    for model_id, label, n, j_val, h_val, beta in gibbs_cases:
        res = ns.gibbs_thermal(model_id=model_id, n_qubits=n, j=j_val, h=h_val, beta=beta)
        assert res.oracle_passed, f"Oracle rejected v18 {label} n={n} beta={beta}"
        assert res.specific_heat >= 0.0, f"Negative specific heat: {res.specific_heat}"
        if n <= 6:
            assert res.frobenius_err < 1e-12, f"Frobenius err too large: {res.frobenius_err}"
            assert res.tfd_err < 1e-12, f"TFD partial-trace err too large: {res.tfd_err}"
        print(
            f"[PASS] v18 Gibbs/TFD {label} n={n} beta={beta}: "
            f"F={res.free_energy:.8f}, S={res.entropy:.6f}, Cv={res.specific_heat:.6f}, "
            f"frob={res.frobenius_err:.2e}, tfd={res.tfd_err:.2e}, {res.elapsed_ms:.2f} ms"
        )

    print("\nC ABI v7 + Python SDK E2E Verification: ALL PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

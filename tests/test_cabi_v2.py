#!/usr/bin/env python3
"""End-to-end verification of NorthStar-Quantum v2.0.0 C ABI & Python SDK."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_quantum import NorthStarQuantum


def main() -> int:
    ns = NorthStarQuantum()

    assert ns.version in ("2.0.0", "3.0.0", "4.0.0", "5.0.0", "6.0.0", "7.0.0", "8.0.0", "9.0.0"), f"Unexpected version: {ns.version}"
    assert ns.abi_version >= 2, f"Expected ABI version >= 2, got {ns.abi_version}"
    print(f"[PASS] ABI version={ns.abi_version}, version={ns.version} (v2 backwards-compat)")

    # 1. 50-qubit MPS GHZ
    mps = ns.mps_ghz_50q(50)
    assert mps.oracle_passed, "50q MPS GHZ oracle check failed"
    assert abs(mps.zz_0_last - 1.0) < 1e-12, f"Bad <Z_0 Z_49>: {mps.zz_0_last}"
    assert mps.norm_error < 1e-12, f"Bad norm_err: {mps.norm_error}"
    assert mps.max_isometry_error < 1e-11, f"Bad isometry_err: {mps.max_isometry_error}"
    print(
        f"[PASS] MPS GHZ(n=50): <Z0 Z49>={mps.zz_0_last:.12f}, "
        f"norm_err={mps.norm_error:.2e}, iso_err={mps.max_isometry_error:.2e}, "
        f"{mps.elapsed_ms:.3f} ms"
    )

    # 2. QAOA Max-Cut (p=3) on 10-node Petersen (id=0) & 12-node 3-regular (id=1)
    for gid, name in ((0, "Petersen-10"), (1, "3-Regular-12")):
        qaoa = ns.qaoa_maxcut(graph_id=gid, p_layers=3)
        assert qaoa.oracle_passed, f"Oracle rejected QAOA on {name}"
        assert qaoa.approx_ratio >= 0.85, (
            f"QAOA {name} ratio {qaoa.approx_ratio:.4f} < 0.85"
        )
        assert qaoa.expected_cut <= qaoa.opt_cut + 1e-12
        print(
            f"[PASS] QAOA({name}, p=3): <C>={qaoa.expected_cut:.4f} / {qaoa.opt_cut:.1f} "
            f"(ratio={qaoa.approx_ratio:.4f}), {qaoa.elapsed_ms:.2f} ms"
        )

    # 3. Noisy Bell-state fidelity (Depolarizing + T1 + T2)
    ideal = ns.noisy_bell_fidelity(0.0, 0.0, 0.0)
    assert ideal.oracle_passed and abs(ideal.fidelity - 1.0) < 1e-12 and abs(ideal.purity - 1.0) < 1e-12
    noisy = ns.noisy_bell_fidelity(0.05, 0.04, 0.03)
    assert noisy.oracle_passed
    assert 0.5 < noisy.fidelity < 1.0, f"Unexpected noisy Bell fidelity: {noisy.fidelity}"
    assert 0.25 < noisy.purity < 1.0, f"Unexpected noisy Bell purity: {noisy.purity}"
    assert noisy.trace_error < 1e-12
    print(
        f"[PASS] NoisyBell(p=0.05, T1=0.04, T2=0.03): F={noisy.fidelity:.6f}, "
        f"purity={noisy.purity:.6f}, trace_err={noisy.trace_error:.2e}"
    )

    print("\nC ABI v2 + Python SDK E2E Verification: ALL PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

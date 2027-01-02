#!/usr/bin/env python3
"""End-to-end verification of NorthStar-Quantum v5.0.0 C ABI & Python SDK."""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_quantum import NorthStarQuantum


def main() -> int:
    ns = NorthStarQuantum()

    assert ns.version in ("5.0.0", "6.0.0", "7.0.0", "8.0.0", "9.0.0"), f"Unexpected version: {ns.version}"
    assert ns.abi_version >= 5, f"Expected ABI version >= 5, got {ns.abi_version}"
    print(f"[PASS] ABI version={ns.abi_version}, version={ns.version} (v5 backwards-compat)")

    # 1. v13 Quantum LDPC BP+OSD (BB [[72,12,6]] & HGP [[130,4,6]])
    for code_id, expected_n, expected_k, expected_d, label in (
        (0, 72, 12, 6, "BB_72_12_6"),
        (1, 130, 4, 6, "HGP_130_4_6"),
    ):
        res = ns.qldpc_bposd(code_id=code_id, p_phys=0.01, shots=1000, seed=5555 + code_id)
        assert res.oracle_passed, f"Oracle rejected v13 qLDPC {label}"
        assert (res.n, res.k, res.d) == (expected_n, expected_k, expected_d)
        assert res.syndrome_satisfaction_rate == 1.0, (
            f"{label} syndrome rate {res.syndrome_satisfaction_rate} != 1.0"
        )
        assert res.logical_error_rate < res.p_phys, (
            f"{label} p_L={res.logical_error_rate} >= p_phys={res.p_phys}"
        )
        print(
            f"[PASS] qLDPC {label} [[{res.n},{res.k},{res.d}]]: "
            f"p_phys={res.p_phys:.3f} -> p_L={res.logical_error_rate:.5f}, "
            f"syn={100*res.syndrome_satisfaction_rate:.1f}%, {res.elapsed_ms:.2f} ms"
        )

    # 2. v14 15-to-1 Bravyi-Kitaev Magic-State Distillation (1-round & 2-round 225-to-1)
    msd_lo = ns.magic_state_distill(p_in=0.005, mc_shots=50000, seed=9001)
    msd_mid = ns.magic_state_distill(p_in=0.01, mc_shots=50000, seed=9002)
    msd_hi = ns.magic_state_distill(p_in=0.02, mc_shots=50000, seed=9003)

    for m in (msd_lo, msd_mid, msd_hi):
        assert m.oracle_passed, f"Oracle rejected v14 distillation at p={m.p_in}"
        assert m.err_vs_oracle < 1e-12, f"Distillation error too large: {m.err_vs_oracle}"
        assert m.p_out_r1 < m.p_in and m.p_out_r2 < m.p_out_r1
        print(
            f"[PASS] 15-to-1 MSD (p={m.p_in:.3f}): P_acc={m.p_acc_r1:.6f}, "
            f"p_out_r1={m.p_out_r1:.3e}, p_out_r2={m.p_out_r2:.3e}, "
            f"oh1={m.overhead_r1:.2f}, oh2={m.overhead_r2:.1f}, err={m.err_vs_oracle:.2e}"
        )

    # Verify cubic scaling slope ~ 3.0
    slope = math.log(msd_hi.p_out_r1 / msd_lo.p_out_r1) / math.log(msd_hi.p_in / msd_lo.p_in)
    assert 2.85 <= slope <= 3.15, f"Cubic slope out of range: {slope}"
    print(f"[PASS] Cubic suppression slope = {slope:.4f} (expected ~3.0)")

    print("\nC ABI v5 + Python SDK E2E Verification: ALL PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""End-to-end verification of NorthStar-Quantum v9.0.0 C ABI & Python SDK."""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_quantum import NorthStarQuantum


def main() -> int:
    ns = NorthStarQuantum()

    assert ns.version == "9.0.0", f"Expected version 9.0.0, got {ns.version}"
    assert ns.abi_version == 9, f"Expected ABI version 9, got {ns.abi_version}"
    print(f"[PASS] ABI version={ns.abi_version}, version={ns.version}")

    # 1. v21 Certified Canonical & Iterative QAE (Quadrature + European Call)
    for problem_id, strike, label in (
        (0, 100.0, "Sin2 Quadrature"),
        (1, 100.0, "EuroCall ATM K=100"),
        (1, 90.0, "EuroCall ITM K=90"),
    ):
        res = ns.amplitude_estimation(
            problem_id=problem_id,
            n_index_qubits=4,
            m_eval_qubits=10,
            strike=strike,
            iqae_eps=2e-3,
            seed=0x20270900 + problem_id,
        )
        m_calls = 1 << res.m_eval_qubits
        brassard = math.pi / m_calls + (math.pi ** 2) / (m_calls ** 2)
        assert res.oracle_passed, f"Oracle rejected v21 QAE {label}"
        assert res.qae_err <= brassard, f"QAE err {res.qae_err} > Brassard {brassard}"
        assert res.iqae_err <= 2e-3, f"IQAE err too high: {res.iqae_err}"
        assert res.unitarity_err < 1e-13, f"Grover unitarity err too high: {res.unitarity_err}"
        assert res.eigenvalue_err < 1e-13, f"Eigenvalue err too high: {res.eigenvalue_err}"
        print(
            f"[PASS] v21 QAE {label}: a_ex={res.exact_amplitude:.6f}, "
            f"a_qae={res.qae_amplitude:.6f} (err={res.qae_err:.2e}), "
            f"iqae_err={res.iqae_err:.2e}, unit={res.unitarity_err:.2e}, "
            f"eig={res.eigenvalue_err:.2e}, {res.elapsed_ms:.2f} ms"
        )

    # 2. v22 Certified 1Q & 2Q Clifford RB + PTM/Choi CPTP
    for n_q, p_dep, g_amp, rot in (
        (1, 0.015, 0.008, 0.035),
        (2, 0.025, 0.008, 0.030),
    ):
        res = ns.rb_ptm_bench(
            n_qubits=n_q,
            p_depol=p_dep,
            gamma_amp=g_amp,
            over_rot_rad=rot,
            n_sequences=256,
            seed=0x20270920 + n_q,
        )
        assert res.oracle_passed, f"Oracle rejected v22 {n_q}Q RB"
        assert res.avg_fidelity_err < 5e-3, f"F_avg err too high: {res.avg_fidelity_err}"
        assert res.choi_min_eig >= -1e-12, f"Choi non-CP: {res.choi_min_eig}"
        assert res.choi_tp_err < 1e-13, f"Choi non-TP: {res.choi_tp_err}"
        print(
            f"[PASS] v22 {n_q}Q RB: p_fit={res.fit_p:.6f} (ex={res.exact_p:.6f}), "
            f"F_avg={res.fit_avg_fidelity:.6f} (err={res.avg_fidelity_err:.2e}), "
            f"choi_min={res.choi_min_eig:.2e}, tp={res.choi_tp_err:.2e}, {res.elapsed_ms:.2f} ms"
        )

    print("\nC ABI v9 + Python SDK E2E Verification: ALL PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

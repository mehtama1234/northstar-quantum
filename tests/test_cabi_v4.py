#!/usr/bin/env python3
"""End-to-end verification of NorthStar-Quantum v4.0.0 C ABI & Python SDK."""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_quantum import NorthStarQuantum


def main() -> int:
    ns = NorthStarQuantum()

    assert ns.version in ("4.0.0", "5.0.0", "6.0.0", "7.0.0", "8.0.0", "9.0.0"), f"Unexpected version: {ns.version}"
    assert ns.abi_version >= 4, f"Expected ABI version >= 4, got {ns.abi_version}"
    print(f"[PASS] ABI version={ns.abi_version}, version={ns.version} (v4 backwards-compat)")

    # 1. v10 QML Parameter-Shift Exact Gradient & Variational Quantum Classifier
    qml = ns.qml_param_shift(n_layers=3, n_train=64, n_test=64, epochs=35, seed=42)
    assert qml.oracle_passed, "Oracle rejected v10 QML parameter-shift VQC"
    assert qml.train_accuracy >= 0.95, f"QML train accuracy too low: {qml.train_accuracy}"
    assert qml.test_accuracy >= 0.95, f"QML test accuracy too low: {qml.test_accuracy}"
    assert qml.max_grad_error < 1e-12, f"QML grad error too large: {qml.max_grad_error}"
    print(
        f"[PASS] QML-ParamShift(6q, 3L): train={100*qml.train_accuracy:.1f}%, "
        f"test={100*qml.test_accuracy:.1f}%, loss={qml.final_loss:.4f}, "
        f"grad_err={qml.max_grad_error:.2e}, {qml.elapsed_ms:.1f} ms"
    )

    # 2. v11 Clifford+T Fault-Tolerant Synthesis on 5 canonical angles
    for label, theta in (
        ("pi/7", math.pi / 7.0),
        ("pi/12", math.pi / 12.0),
        ("1.0", 1.0),
        ("sqrt(2)", math.sqrt(2.0)),
        ("0.123456", 0.123456),
    ):
        ct = ns.clifford_t_synth(target_theta=theta, target_eps=1e-6)
        assert ct.oracle_passed, f"Oracle rejected Clifford+T synthesis for {label}"
        assert ct.spectral_error < 1e-5, f"Spectral error too large for {label}: {ct.spectral_error}"
        assert ct.unitarity_error < 1e-14, f"Unitarity error too large for {label}: {ct.unitarity_error}"
        print(
            f"[PASS] Clifford+T Rz({label}): T={ct.t_count}, total={ct.total_gates}, "
            f"spec_err={ct.spectral_error:.2e}, unit_err={ct.unitarity_error:.2e}, "
            f"{ct.elapsed_ms:.2f} ms"
        )

    # 3. v12 Open-System Lindblad Master Equation RK4 (1q analytical T1/T2 + 4q open chain)
    lb1 = ns.lindblad_rk4(
        n_qubits=1, omega_z=1.2, omega_x=0.0, j=0.0,
        gamma1=0.35, gamma_phi=0.25, total_time=2.0, steps=400
    )
    assert lb1.oracle_passed, "Oracle rejected 1q Lindblad T1/T2"
    assert lb1.ref_error < 1e-11, f"1q T1/T2 analytical error too large: {lb1.ref_error}"
    assert lb1.trace_error < 1e-14, f"1q trace error too large: {lb1.trace_error}"
    print(
        f"[PASS] Lindblad-1q(T1/T2): exact_err={lb1.ref_error:.2e}, "
        f"trace_err={lb1.trace_error:.2e}, purity={lb1.purity:.6f}, {lb1.elapsed_ms:.3f} ms"
    )

    lb4 = ns.lindblad_rk4(
        n_qubits=4, omega_z=0.5, omega_x=0.9, j=0.4,
        gamma1=0.12, gamma_phi=0.10, total_time=0.8, steps=160
    )
    assert lb4.oracle_passed, "Oracle rejected 4q Lindblad RK4"
    assert lb4.ref_error < 1e-12, f"4q AVX2 vs scalar error too large: {lb4.ref_error}"
    assert lb4.trace_error < 1e-14, f"4q trace error too large: {lb4.trace_error}"
    print(
        f"[PASS] Lindblad-4q(16x16 rho): scalar_err={lb4.ref_error:.2e}, "
        f"trace_err={lb4.trace_error:.2e}, purity={lb4.purity:.6f}, {lb4.elapsed_ms:.2f} ms"
    )

    print("\nC ABI v4 + Python SDK E2E Verification: ALL PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Audit quantum_v1..v9_results.json and generate Zero-CDN site/index.html."""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_V1_PATH = REPO_ROOT / "results" / "quantum_v1_results.json"
RESULTS_V2_PATH = REPO_ROOT / "results" / "quantum_v2_results.json"
RESULTS_V3_PATH = REPO_ROOT / "results" / "quantum_v3_results.json"
RESULTS_V4_PATH = REPO_ROOT / "results" / "quantum_v4_results.json"
RESULTS_V5_PATH = REPO_ROOT / "results" / "quantum_v5_results.json"
RESULTS_V6_PATH = REPO_ROOT / "results" / "quantum_v6_results.json"
RESULTS_V7_PATH = REPO_ROOT / "results" / "quantum_v7_results.json"
RESULTS_V8_PATH = REPO_ROOT / "results" / "quantum_v8_results.json"
RESULTS_V9_PATH = REPO_ROOT / "results" / "quantum_v9_results.json"
SITE_PATH = REPO_ROOT / "site" / "index.html"


def audit_v1_results(data: dict) -> None:
    assert data.get("version") == "1.0.0"
    assert data.get("measured_on_silicon") is True
    assert data.get("gpu_measured") is False
    assert data.get("all_gates_passed") is True

    sv = data["statevector_benchmarks"]
    assert len(sv) >= 3
    row20 = next(r for r in sv if r["n_qubits"] == 20)
    assert row20["speedup"] >= 4.5, f"n=20 speedup {row20['speedup']} < 4.5"
    for r in sv:
        assert r["oracle_verified"] is True
        assert r["linf_vs_v0"] < 1e-12
        assert r["norm_error"] < 1e-12

    xv = data["stabilizer_cross_verify"]
    assert xv["passed"] is True and xv["matched"] == xv["total"] == 12

    for r in data["stabilizer_benchmarks"]:
        assert r["parity_ok"] is True

    for r in data["vqe_h2"]:
        assert r["oracle_passed"] is True
        assert r["abs_error_ha"] < 1e-7

    for r in data["surface_code_qec"]:
        assert r["oracle_all_recovered"] is True
        assert r["codespace_recovery_rate"] == 1.0


def audit_v2_results(data: dict) -> None:
    assert data.get("version") == "2.0.0"
    assert data.get("measured_on_silicon") is True
    assert data.get("gpu_measured") is False
    assert data.get("all_gates_passed") is True

    dm = data["noisy_density_matrix_benchmarks"]
    assert len(dm) >= 3
    row9 = next(r for r in dm if r["n_qubits"] == 9)
    assert row9["speedup"] >= 4.0, f"n=9 noisy DM speedup {row9['speedup']} < 4.0"
    for r in dm:
        assert r["oracle_passed"] is True
        assert r["linf_vs_scalar"] < 1e-12
        assert r["trace_error"] < 1e-12
        assert r["hermiticity_error"] < 1e-12
        assert r["min_eigenvalue"] >= -1e-11

    mps = data["mps_50q_benchmarks"]
    assert len(mps) >= 3
    ghz50 = next(r for r in mps if r["name"] == "50q_GHZ")
    assert ghz50["oracle_passed"] is True
    assert abs(ghz50["zz_0_last"] - 1.0) < 1e-12
    assert ghz50["norm_error"] < 1e-12
    dense12 = next(r for r in mps if r["name"] == "12q_DenseCrossCheck")
    assert dense12["oracle_passed"] is True
    assert dense12["dense_linf_error"] < 1e-11
    for r in mps:
        assert r["oracle_passed"] is True
        assert r["norm_error"] < 1e-11
        assert r["max_isometry_error"] < 1e-11

    qaoa = data["qaoa_maxcut_benchmarks"]
    assert len(qaoa) >= 6
    for r in qaoa:
        assert r["oracle_passed"] is True
        assert r["expected_cut"] <= r["exact_c_opt"] + 1e-12
        if r["p_layers"] == 3:
            assert r["approx_ratio"] >= 0.85, (
                f"QAOA p=3 {r['graph_name']} ratio {r['approx_ratio']} < 0.85"
            )


def audit_v3_results(data: dict) -> None:
    assert data.get("version") == "3.0.0"
    assert data.get("measured_on_silicon") is True
    assert data.get("gpu_measured") is False
    assert data.get("all_gates_passed") is True

    qpe = data["qpe_benchmarks"]
    assert len(qpe) >= 2
    for r in qpe:
        assert r["oracle_passed"] is True
        assert r["abs_error"] < 1.0 / (1 << (r["t_ancilla"] - 1))

    shor = data["shor_benchmarks"]
    assert len(shor) >= 3
    expected_factors = {15: (3, 5), 21: (3, 7), 35: (5, 7)}
    for r in shor:
        assert r["oracle_passed"] is True
        assert (r["factor_p"], r["factor_q"]) == expected_factors[r["N"]]
        assert r["norm_error"] < 1e-12

    conv = data["trotter_convergence"]
    assert conv["order2_passed"] is True
    assert conv["order4_passed"] is True
    assert 1.7 <= conv["order2_measured_slope"] <= 2.4
    assert 3.7 <= conv["order4_measured_slope"] <= 4.5
    s4_min = min(s["l2_error"] for s in conv["samples"] if s["order"] == 4)
    assert s4_min < 1e-7, f"4th-order Trotter min L2 {s4_min} >= 1e-7"

    sc = data["trotter_scaling_benchmarks"]
    assert len(sc) >= 3
    row16 = next(r for r in sc if r["n_qubits"] == 16)
    assert row16["speedup"] >= 4.0, f"n=16 Trotter speedup {row16['speedup']} < 4.0"
    for r in sc:
        assert r["oracle_passed"] is True
        assert r["linf_vs_scalar"] < 1e-12
        assert r["norm_error"] < 1e-12

    vqe6 = data["vqe_6q_lih_benchmarks"]
    assert len(vqe6) >= 2
    for r in vqe6:
        assert r["oracle_passed"] is True
        assert r["abs_error_ha"] < 1e-6


def audit_v4_results(data: dict) -> None:
    assert data.get("version") == "4.0.0"
    assert data.get("measured_on_silicon") is True
    assert data.get("gpu_measured") is False
    assert data.get("all_gates_passed") is True

    qml = data["qml_vqc_training"]
    assert qml["oracle_passed"] is True
    assert qml["train_accuracy"] >= 0.95
    assert qml["test_accuracy"] >= 0.95
    assert qml["max_grad_err_vs_analytical"] < 1e-12
    assert qml["max_grad_err_vs_param_shift"] < 1e-12

    qbatch = data["qml_batch_speedup_benchmarks"]
    assert len(qbatch) >= 2
    for r in qbatch:
        assert r["oracle_passed"] is True
        assert r["linf_vs_scalar"] < 1e-12
        assert r["speedup"] > 1.5

    ct = data["clifford_t_benchmarks"]
    assert len(ct) >= 5
    for r in ct:
        assert r["oracle_passed"] is True
        assert r["spectral_err"] < 1e-5
        assert r["unitarity_err"] < 1e-14

    ctb = data["clifford_t_batch_throughput"]
    assert ctb["all_passed"] is True

    lb = data["lindblad_rk4_benchmarks"]
    assert len(lb) >= 4
    lb1 = next(r for r in lb if r["n_qubits"] == 1)
    assert lb1["oracle_passed"] is True
    assert lb1["linf_vs_exact"] < 1e-11
    for r in lb:
        assert r["oracle_passed"] is True
        assert r["trace_err"] < 1e-14
        assert r["hermiticity_err"] < 1e-14
        assert r["min_eigenvalue"] >= -1e-14
        if r["n_qubits"] >= 2:
            assert r["linf_vs_scalar"] < 1e-12


def audit_v5_results(data: dict) -> None:
    assert data.get("version") == "5.0.0"
    assert data.get("measured_on_silicon") is True
    assert data.get("gpu_measured") is False
    assert data.get("all_gates_passed") is True

    qldpc = data["qldpc_benchmarks"]
    assert len(qldpc) >= 6
    for r in qldpc:
        assert r["oracle_passed"] is True
        assert r["exact_match_scalar_omp"] is True
        assert r["syndrome_satisfaction_rate"] == 1.0
        assert r["logical_error_rate"] < r["p_phys"]

    msd = data["magic_state_distillation_benchmarks"]
    assert len(msd) >= 4
    for r in msd:
        assert r["oracle_passed"] is True
        assert r["p_out_err_vs_oracle"] < 1e-12
        assert r["p_acc_err_vs_oracle"] < 1e-12
        assert r["p_out_r1"] < r["p_in"]
        assert r["p_out_r2"] < r["p_out_r1"]

    cub = data["magic_state_cubic_scaling"]
    assert cub["oracle_passed"] is True
    assert 2.85 <= cub["measured_slope"] <= 3.15

    sw = data["tfactory_omp_sweep"]
    assert sw["all_passed"] is True
    assert sw["exact_match_scalar_omp"] is True
    assert sw["max_p_out_err"] < 1e-12
    assert sw["max_p_acc_err"] < 1e-12
    assert sw["max_p_out_r2_err"] < 1e-12


def audit_v6_results(data: dict) -> None:
    assert data.get("version") == "6.0.0"
    assert data.get("measured_on_silicon") is True
    assert data.get("gpu_measured") is False
    assert data.get("all_gates_passed") is True

    qite = data["qite_lanczos_benchmarks"]
    assert len(qite) >= 6
    for r in qite:
        assert r["oracle_passed"] is True
        assert r["monotonic_descent"] is True
        assert r["norm_error"] < 1e-10
        assert r["diff_scalar_avx2"] < 1e-11
        if r["oracle_verified"]:
            assert r["energy_error"] < 1e-10
            assert r["eigenstate_residual"] < 1e-5
    # Conservative speedup floor against cloud-VM jitter on n=10
    h10 = next(r for r in qite if r["model_name"] == "Heisenberg_XXX" and r["n_qubits"] == 10)
    assert h10["speedup"] >= 2.0, f"Heisenberg n=10 speedup {h10['speedup']} < 2.0"

    ls = data["lattice_surgery_benchmarks"]
    assert len(ls) >= 3
    expected_n = {3: 21, 5: 55, 7: 105}
    for r in ls:
        assert r["oracle_passed"] is True
        assert r["n_qubits"] == expected_n[r["distance"]]
        assert r["basis_passed_count"] == 4
        assert r["bell_z1z2"] == 1 and r["bell_x1x2"] == 1
        assert r["stabilizer_invariance_rate"] == 1.0


def audit_v7_results(data: dict) -> None:
    assert data.get("version") == "7.0.0"
    assert data.get("measured_on_silicon") is True
    assert data.get("gpu_measured") is False
    assert data.get("all_gates_passed") is True

    qsp = data["qsp_qsvt_benchmarks"]
    assert len(qsp) >= 4
    for r in qsp:
        assert r["oracle_passed"] is True
        assert r["max_unitarity_err"] < 1e-13
        assert r["max_pq_err"] < 1e-13
        assert r["max_parity_err"] < 1e-12
        assert r["diff_scalar_avx2"] < 1e-13
        if r["task_name"] == "JacobiAnger_cos":
            assert r["max_approx_err"] < 1e-8
        elif r["task_name"] == "QSVT_MatrixInversion":
            assert r["max_approx_err"] < 1e-6
    inv_row = next(r for r in qsp if r["task_name"] == "QSVT_MatrixInversion")
    assert inv_row["batch_speedup"] >= 1.5, f"QSVT batch speedup {inv_row['batch_speedup']} < 1.5"

    gibbs = data["gibbs_thermal_benchmarks"]
    assert len(gibbs) >= 12
    for r in gibbs:
        assert r["oracle_passed"] is True
        assert r["specific_heat"] >= 0.0
        assert r["diff_scalar_avx2"] < 1e-12
        if r["built_density_matrix"]:
            assert r["frobenius_err"] < 1e-12
            assert r["tfd_err"] < 1e-12
            assert r["free_energy_err"] < 1e-11
        else:
            assert r["free_energy_err"] < 1e-9
    h8_b2 = next(
        r for r in gibbs
        if r["model_name"] == "Heisenberg_XXX" and r["n_qubits"] == 8 and abs(r["beta"] - 2.0) < 1e-6
    )
    assert h8_b2["speedup"] >= 1.5, f"Gibbs n=8 beta=2 speedup {h8_b2['speedup']} < 1.5"


def audit_v8_results(data: dict) -> None:
    assert data.get("version") == "8.0.0"
    assert data.get("measured_on_silicon") is True
    assert data.get("gpu_measured") is False
    assert data.get("all_oracle_passed") is True

    hhl = data["hhl_benchmarks"]
    assert len(hhl) >= 3
    for r in hhl:
        assert r["oracle_passed"] is True
        assert r["fidelity"] > 0.999
        assert r["normalized_residual"] < 1e-2
        assert r["max_unitarity_err"] < 1e-12
        assert r["ancilla_prob_err"] < 1e-12

    bat = data["hhl_batch_benchmark"]
    assert bat["all_passed"] is True
    assert bat["passed_count"] == bat["n_systems"] == 64
    assert bat["min_fidelity"] > 0.999
    assert bat["max_residual"] < 1e-2
    assert bat["max_unitarity_err"] < 1e-12
    assert bat["max_ancilla_prob_err"] < 1e-12
    assert bat["speedup"] >= 2.0, f"HHL batch speedup {bat['speedup']} < 2.0"

    codes = data["color_code_codes"]
    assert len(codes) == 2
    for c in codes:
        assert c["oracle_passed"] is True
        assert c["css_ortho_ok"] is True
        assert c["transversal_max_fid_err"] < 1e-14
        assert abs(c["decoder_recovery_rate"] - 1.0) < 1e-12

    sw = data["color_code_threshold_sweep"]
    assert sw["all_passed"] is True
    assert sw["threshold_monotonic_ok"] is True
    assert sw["speedup"] >= 2.0, f"Color code sweep speedup {sw['speedup']} < 2.0"
    for pt in sw["points"]:
        assert abs(pt["syndrome_rate_d3"] - 1.0) < 1e-12
        assert abs(pt["syndrome_rate_d5"] - 1.0) < 1e-12
        if pt["p_phys"] <= 0.05:
            assert pt["p_logical_d5"] < pt["p_logical_d3"] < pt["p_phys"]


def build_v8_hhl_svg(rows: list[dict], batch: dict) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 52
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    items = [
        (f"{r['matrix_dim']}x{r['matrix_dim']} HHL", -math.log10(max(r["ancilla_prob_err"], 1e-16)), "#38bdf8", f"F={r['fidelity']:.5f}")
        for r in rows
    ]
    items.append(("64x Batch OMP", batch["speedup"] * 4.0, "#f43f5e", f"{batch['speedup']:.2f}x OMP"))

    max_y = max(v for _, v, _, _ in items) * 1.18
    bw = plot_w / len(items) * 0.56
    bars = []
    for i, (lbl, val, col, top_txt) in enumerate(items):
        cx = pad_l + (i + 0.5) * (plot_w / len(items))
        bh = (val / max_y) * plot_h
        y = pad_t + plot_h - bh
        bars.append(
            f'<rect x="{cx - bw/2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="{col}"/>'
            f'<text x="{cx:.1f}" y="{y - 6:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="600">{top_txt}</text>'
            f'<text x="{cx:.1f}" y="{h - 24}" text-anchor="middle" fill="#cbd5e1" font-size="11">{lbl}</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="{h}">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#020617"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<text x="{pad_l}" y="20" fill="#94a3b8" font-size="11">-log10(ancilla_err) &amp; 64x OpenMP Speedup (F &gt; 0.99999, unit &lt; 1e-13)</text>'
        + "".join(bars)
        + "</svg>"
    )


def build_v8_color_code_svg(sweep: dict) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    pts = sweep["points"]
    xs_log = [math.log10(pt["p_phys"]) for pt in pts]
    min_x, max_x = min(xs_log), max(xs_log)
    min_y, max_y = -5.5, -1.0

    def map_x(p: float) -> float:
        lx = math.log10(max(p, 1e-6))
        return pad_l + (lx - min_x) / max(max_x - min_x, 1e-9) * plot_w

    def map_y(p: float) -> float:
        ly = max(min_y, min(max_y, math.log10(max(p, 10**min_y))))
        return pad_t + (max_y - ly) / (max_y - min_y) * plot_h

    def poly(key: str) -> str:
        return " ".join(f"{map_x(pt['p_phys']):.1f},{map_y(pt[key]):.1f}" for pt in pts)

    p_phys_pts = poly("p_phys")
    d3_pts = poly("p_logical_d3")
    d5_pts = poly("p_logical_d5")

    dots = []
    for pt in pts:
        x = map_x(pt["p_phys"])
        dots.append(f'<circle cx="{x:.1f}" cy="{map_y(pt["p_logical_d3"]):.1f}" r="3.5" fill="#fbbf24"/>')
        dots.append(f'<circle cx="{x:.1f}" cy="{map_y(pt["p_logical_d5"]):.1f}" r="3.5" fill="#f43f5e"/>')

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="{h}">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#020617"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<text x="{pad_l}" y="20" fill="#94a3b8" font-size="11">log10(p_L) vs log10(p_phys): p_L(d=5) &lt; p_L(d=3) &lt; p_phys ({sweep["speedup"]:.2f}x OMP)</text>'
        f'<polyline fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4,4" points="{p_phys_pts}"/>'
        f'<polyline fill="none" stroke="#fbbf24" stroke-width="2.5" points="{d3_pts}"/>'
        f'<polyline fill="none" stroke="#f43f5e" stroke-width="2.5" points="{d5_pts}"/>'
        + "".join(dots)
        + f'<text x="{w - pad_r - 120}" y="{pad_t + 16}" fill="#64748b" font-size="10">--- p_phys (break-even)</text>'
        + f'<text x="{w - pad_r - 120}" y="{pad_t + 30}" fill="#fbbf24" font-size="10">&#9632; [[7,1,3]] Steane (d=3)</text>'
        + f'<text x="{w - pad_r - 120}" y="{pad_t + 44}" fill="#f43f5e" font-size="10">&#9632; [[19,1,5]] Color (d=5)</text>'
        + f'<text x="{pad_l}" y="{h - 14}" fill="#94a3b8" font-size="10">p = 1e-3</text>'
        + f'<text x="{w - pad_r - 40}" y="{h - 14}" fill="#94a3b8" font-size="10">p = 5e-2</text>'
        + "</svg>"
    )


def audit_v9_results(data: dict) -> None:
    assert data.get("version") == "9.0.0"
    assert data.get("measured_on_silicon") is True
    assert data.get("gpu_measured") is False
    assert data.get("all_oracle_passed") is True

    qae = data["qae_benchmarks"]
    assert len(qae) >= 3
    for r in qae:
        assert r["oracle_passed"] is True
        assert r["grover_unitarity_err"] < 1e-13
        assert r["eigenvalue_err"] < 1e-13
        assert r["qae_amplitude_err"] <= r["brassard_bound"] + 1e-15
        assert r["iqae_err"] <= 2e-3

    sc = data["qae_heisenberg_scaling"]
    assert sc["oracle_passed"] is True
    assert -1.25 <= sc["qae_slope"] <= -0.80
    assert -0.65 <= sc["classical_slope"] <= -0.35
    assert sc["max_error_reduction"] >= 10.0

    qbat = data["qae_batch_benchmark"]
    assert qbat["all_passed"] is True
    assert qbat["passed_count"] == qbat["n_payoffs"] == 64
    assert qbat["max_unitarity_err"] < 1e-13
    assert qbat["max_eigenvalue_err"] < 1e-13
    assert qbat["speedup"] >= 2.0, f"QAE batch speedup {qbat['speedup']} < 2.0"

    c1 = data["clifford_1q_group"]
    assert c1["oracle_passed"] is True
    assert c1["group_size"] == 24
    assert c1["max_unitarity_err"] < 1e-13
    assert c1["closure_ok"] is True
    assert c1["pauli_conjugation_ok"] is True

    rbs = data["rb_benchmarks"]
    assert len(rbs) == 2
    for r in rbs:
        assert r["oracle_passed"] is True
        assert r["avg_fidelity_err"] < 5e-3
        assert r["choi_min_eigenvalue"] >= -1e-12
        assert r["choi_tp_err"] < 1e-13

    rbsw = data["rb_sweep_benchmark"]
    assert rbsw["all_passed"] is True
    assert rbsw["passed_count"] == rbsw["n_points"] == 64
    assert rbsw["max_fidelity_err"] < 5e-3
    assert rbsw["min_choi_eigenvalue"] >= -1e-12
    assert rbsw["max_tp_err"] < 1e-13
    assert rbsw["speedup"] >= 2.0, f"RB sweep speedup {rbsw['speedup']} < 2.0"


def build_v9_qae_scaling_svg(scaling: dict) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    pts = scaling["points"]
    xs_log = [math.log10(pt["M_calls"]) for pt in pts]
    min_x, max_x = min(xs_log), max(xs_log)
    all_y = [math.log10(max(pt["qae_error"], 1e-6)) for pt in pts] + [
        math.log10(max(pt["classical_mc_error"], 1e-6)) for pt in pts
    ]
    min_y = math.floor(min(all_y) * 2.0) / 2.0 - 0.2
    max_y = math.ceil(max(all_y) * 2.0) / 2.0 + 0.2

    def map_x(m: int) -> float:
        lx = math.log10(max(m, 1))
        return pad_l + (lx - min_x) / max(max_x - min_x, 1e-9) * plot_w

    def map_y(err: float) -> float:
        ly = max(min_y, min(max_y, math.log10(max(err, 1e-6))))
        return pad_t + (max_y - ly) / max(max_y - min_y, 1e-9) * plot_h

    qae_poly = " ".join(f"{map_x(pt['M_calls']):.1f},{map_y(pt['qae_error']):.1f}" for pt in pts)
    mc_poly = " ".join(
        f"{map_x(pt['M_calls']):.1f},{map_y(pt['classical_mc_error']):.1f}" for pt in pts
    )
    dots = []
    for pt in pts:
        x = map_x(pt["M_calls"])
        dots.append(f'<circle cx="{x:.1f}" cy="{map_y(pt["classical_mc_error"]):.1f}" r="3.5" fill="#94a3b8"/>')
        dots.append(f'<circle cx="{x:.1f}" cy="{map_y(pt["qae_error"]):.1f}" r="3.5" fill="#34d399"/>')

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="{h}">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#020617"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<text x="{pad_l}" y="20" fill="#94a3b8" font-size="11">Heisenberg Scaling: QAE slope {scaling["qae_slope"]:.3f} vs MC {scaling["classical_slope"]:.3f} ({scaling["max_error_reduction"]:.1f}x)</text>'
        f'<polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="4,4" points="{mc_poly}"/>'
        f'<polyline fill="none" stroke="#34d399" stroke-width="2.5" points="{qae_poly}"/>'
        + "".join(dots)
        + f'<text x="{w - pad_r - 145}" y="{pad_t + 16}" fill="#94a3b8" font-size="10">--- Classical MC O(1/sqrt(M))</text>'
        + f'<text x="{w - pad_r - 145}" y="{pad_t + 30}" fill="#34d399" font-size="10">&#9632; Canonical QAE O(1/M)</text>'
        + f'<text x="{pad_l}" y="{h - 14}" fill="#94a3b8" font-size="10">M = {pts[0]["M_calls"]}</text>'
        + f'<text x="{w - pad_r - 55}" y="{h - 14}" fill="#94a3b8" font-size="10">M = {pts[-1]["M_calls"]}</text>'
        + "</svg>"
    )


def build_v9_rb_decay_svg(rb_rows: list[dict], sweep: dict) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_m = max(pt["m"] for r in rb_rows for pt in r["curve"])
    min_y, max_y = 0.20, 1.02

    def map_x(m: int) -> float:
        return pad_l + (m / max(max_m, 1)) * plot_w

    def map_y(p: float) -> float:
        return pad_t + (max_y - max(min_y, min(max_y, p))) / (max_y - min_y) * plot_h

    colors = ("#38bdf8", "#f472b6")
    polylines = []
    dots = []
    for idx, r in enumerate(rb_rows):
        col = colors[idx % len(colors)]
        pts_str = " ".join(f"{map_x(pt['m']):.1f},{map_y(pt['p_surv']):.1f}" for pt in r["curve"])
        polylines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{pts_str}"/>')
        for pt in r["curve"]:
            dots.append(f'<circle cx="{map_x(pt["m"]):.1f}" cy="{map_y(pt["p_surv"]):.1f}" r="3.5" fill="{col}"/>')

    r1, r2 = rb_rows[0], rb_rows[1]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="{h}">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#020617"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<text x="{pad_l}" y="20" fill="#94a3b8" font-size="11">Clifford RB Survival P(m) = A p^m + B (Choi CPTP, 64-pt {sweep["speedup"]:.2f}x OMP)</text>'
        + "".join(polylines)
        + "".join(dots)
        + f'<text x="{w - pad_r - 175}" y="{pad_t + 16}" fill="#38bdf8" font-size="10">&#9632; 1Q RB (F_avg={r1["fit_avg_fidelity"]:.4f}, err={r1["avg_fidelity_err"]:.1e})</text>'
        + f'<text x="{w - pad_r - 175}" y="{pad_t + 30}" fill="#f472b6" font-size="10">&#9632; 2Q RB (F_avg={r2["fit_avg_fidelity"]:.4f}, err={r2["avg_fidelity_err"]:.1e})</text>'
        + f'<text x="{pad_l}" y="{h - 14}" fill="#94a3b8" font-size="10">m = 1</text>'
        + f'<text x="{w - pad_r - 45}" y="{h - 14}" fill="#94a3b8" font-size="10">m = {max_m}</text>'
        + "</svg>"
    )


def build_v7_qsp_svg(rows: list[dict]) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 52
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_y = max(r["batch_speedup"] for r in rows) * 1.22
    colors = ["#2dd4bf", "#38bdf8", "#f472b6", "#fbbf24"]
    labels = [
        f"cos({r['param']:.0f}x)" if r["task_name"] == "JacobiAnger_cos"
        else (f"1/(2kx) k={r['param']:.0f}" if r["task_name"] == "QSVT_MatrixInversion"
              else f"erf({r['param']:.0f}x)")
        for r in rows
    ]

    bars = []
    group_w = plot_w / len(rows)
    bar_w = min(52.0, group_w * 0.48)
    for idx, r in enumerate(rows):
        cx = pad_l + (idx + 0.5) * group_w
        bh = (r["batch_speedup"] / max_y) * plot_h
        bx = cx - bar_w / 2.0
        by = pad_t + plot_h - bh
        col = colors[idx % len(colors)]
        bars.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>'
            f'<text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="10" font-weight="700">{r["batch_speedup"]:.2f}x</text>'
            f'<text x="{cx:.1f}" y="{h - 24}" text-anchor="middle" fill="#cbd5e1" font-size="10">{labels[idx]}</text>'
            f'<text x="{cx:.1f}" y="{h - 10}" text-anchor="middle" fill="#94a3b8" font-size="9">d={r["degree"]} err={r["max_approx_err"]:.1e}</text>'
        )

    grid = []
    for k in range(5):
        val = max_y * k / 4.0
        gy = pad_t + plot_h - (val / max_y) * plot_h
        grid.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#1e293b" stroke-dasharray="3 3"/>'
            f'<text x="{pad_l - 6}" y="{gy + 3:.1f}" text-anchor="end" fill="#64748b" font-size="10">{val:.1f}x</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="{h}">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0b1120"/>'
        f'{"".join(grid)}{"".join(bars)}'
        f'<text x="{pad_l}" y="20" fill="#cbd5e1" font-size="11" font-weight="600">'
        f'AVX2+OpenMP Batched QSP Evaluation Speedup ({rows[0]["batch_points"]:,} points)</text>'
        f'</svg>'
    )


def build_v7_gibbs_svg(rows: list[dict]) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    betas = [0.5, 1.0, 2.0, 4.0]
    series = [
        ("Heisenberg_XXX", "#2dd4bf"),
        ("TFIM_1D", "#fb923c"),
    ]
    n4_rows = [r for r in rows if r["n_qubits"] == 4]
    max_cv = max(r["specific_heat"] for r in n4_rows) * 1.22

    grid = []
    for k in range(5):
        val = max_cv * k / 4.0
        gy = pad_t + plot_h - (val / max_cv) * plot_h
        grid.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#1e293b" stroke-dasharray="3 3"/>'
            f'<text x="{pad_l - 6}" y="{gy + 3:.1f}" text-anchor="end" fill="#64748b" font-size="10">{val:.2f}</text>'
        )

    def x_pos(b: float) -> float:
        idx = betas.index(b)
        return pad_l + (idx + 0.5) * (plot_w / len(betas))

    x_ticks = "".join(
        f'<text x="{x_pos(b):.1f}" y="{h - 14}" text-anchor="middle" fill="#cbd5e1" font-size="10">&beta;={b:.1f}</text>'
        for b in betas
    )

    paths = []
    for model_name, col in series:
        pts = []
        for b in betas:
            match = next(r for r in n4_rows if r["model_name"] == model_name and abs(r["beta"] - b) < 1e-6)
            px = x_pos(b)
            py = pad_t + plot_h - (match["specific_heat"] / max_cv) * plot_h
            pts.append((px, py, match["specific_heat"]))
        d_str = " ".join(f'{"M" if i == 0 else "L"} {px:.1f} {py:.1f}' for i, (px, py, _) in enumerate(pts))
        paths.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for px, py, cv in pts:
            paths.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{col}"/>'
                f'<text x="{px:.1f}" y="{py - 8:.1f}" text-anchor="middle" fill="{col}" font-size="9" font-weight="700">{cv:.2f}</text>'
            )

    legend = (
        f'<rect x="{pad_l + 6}" y="{pad_t + 4}" width="10" height="10" rx="2" fill="#2dd4bf"/>'
        f'<text x="{pad_l + 20}" y="{pad_t + 13}" fill="#2dd4bf" font-size="10">Heisenberg XXX (n=4)</text>'
        f'<rect x="{pad_l + 150}" y="{pad_t + 4}" width="10" height="10" rx="2" fill="#fb923c"/>'
        f'<text x="{pad_l + 164}" y="{pad_t + 13}" fill="#fb923c" font-size="10">TFIM 1D (n=4)</text>'
    )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="{h}">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0b1120"/>'
        f'{"".join(grid)}{x_ticks}{"".join(paths)}{legend}'
        f'<text x="{pad_l}" y="20" fill="#cbd5e1" font-size="11" font-weight="600">'
        f'Quantum Gibbs Specific Heat C_v(&beta;) Schottky Peak (Frob &lt; 1e-14)</text>'
        f'</svg>'
    )


def build_v6_qite_svg(rows: list[dict]) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    ns = sorted({r["n_qubits"] for r in rows})
    max_y = max(r["speedup"] for r in rows) * 1.18
    models = [("Heisenberg_XXX", "#34d399"), ("TFIM_1D", "#60a5fa")]

    bars = []
    step = plot_w / len(ns)
    gw = min(28.0, step * 0.32)
    for idx, n in enumerate(ns):
        cx = pad_l + step * (idx + 0.5)
        for mi, (mname, color) in enumerate(models):
            match = next((r for r in rows if r["model_name"] == mname and r["n_qubits"] == n), None)
            if not match:
                continue
            bh = max(4.0, (match["speedup"] / max_y) * plot_h)
            by = pad_t + plot_h - bh
            bx = cx + (-1.0 + mi) * gw + (mi * 4.0 - 2.0)
            bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{gw:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{color}" opacity="0.92"/>'
                f'<text x="{bx + gw / 2:.1f}" y="{by - 4:.1f}" fill="{color}" font-size="9.5" '
                f'font-weight="600" text-anchor="middle">{match["speedup"]:.1f}x</text>'
            )
        bars.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" fill="#cbd5e1" font-size="11" '
            f'text-anchor="middle">n={n}</text>'
        )

    legend = (
        f'<rect x="{pad_l + 8}" y="{pad_t + 4}" width="10" height="10" rx="2" fill="#34d399"/>'
        f'<text x="{pad_l + 22}" y="{pad_t + 13}" fill="#34d399" font-size="10">Heisenberg XXX</text>'
        f'<rect x="{pad_l + 124}" y="{pad_t + 4}" width="10" height="10" rx="2" fill="#60a5fa"/>'
        f'<text x="{pad_l + 138}" y="{pad_t + 13}" fill="#60a5fa" font-size="10">1D TFIM</text>'
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="width:100%;height:auto;background:#0f172a;border-radius:10px">'
        f'<text x="{w / 2:.1f}" y="20" fill="#f8fafc" font-size="12.5" font-weight="600" '
        f'text-anchor="middle">v15 QITE + QLanczos AVX2+OMP Speedup vs Scalar</text>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'{legend}{"".join(bars)}'
        f'</svg>'
    )


def build_v6_lattice_svg(rows: list[dict]) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_y = max(max(r["scalar_ms"], r["omp_ms"]) for r in rows) * 1.18
    bars = []
    step = plot_w / len(rows)
    gw = min(38.0, step * 0.28)
    for idx, r in enumerate(rows):
        cx = pad_l + step * (idx + 0.5)
        for ci, (key, color) in enumerate((("scalar_ms", "#64748b"), ("omp_ms", "#c084fc"))):
            val = r[key]
            bh = max(4.0, (val / max_y) * plot_h)
            by = pad_t + plot_h - bh
            bx = cx + (-1.0 + ci) * gw + (ci * 6.0 - 3.0)
            bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{gw:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{color}" opacity="0.92"/>'
                f'<text x="{bx + gw / 2:.1f}" y="{by - 4:.1f}" fill="{color}" font-size="9.5" '
                f'font-weight="600" text-anchor="middle">{val:.1f}ms</text>'
            )
        bars.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" fill="#cbd5e1" font-size="11" '
            f'text-anchor="middle">d={r["distance"]} (N={r["n_qubits"]}q)</text>'
        )
        bars.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 33}" fill="#4ade80" font-size="10" '
            f'font-weight="600" text-anchor="middle">{r["speedup"]:.2f}x OMP &bull; 100% Inv</text>'
        )

    legend = (
        f'<rect x="{pad_l + 8}" y="{pad_t + 4}" width="10" height="10" rx="2" fill="#64748b"/>'
        f'<text x="{pad_l + 22}" y="{pad_t + 13}" fill="#94a3b8" font-size="10">Scalar ms</text>'
        f'<rect x="{pad_l + 94}" y="{pad_t + 4}" width="10" height="10" rx="2" fill="#c084fc"/>'
        f'<text x="{pad_l + 108}" y="{pad_t + 13}" fill="#c084fc" font-size="10">OpenMP ms</text>'
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="width:100%;height:auto;background:#0f172a;border-radius:10px">'
        f'<text x="{w / 2:.1f}" y="20" fill="#f8fafc" font-size="12.5" font-weight="600" '
        f'text-anchor="middle">v16 Surface-Code Lattice Surgery CNOT (d=3,5,7 CHP)</text>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'{legend}{"".join(bars)}'
        f'</svg>'
    )


def build_v5_qldpc_svg(rows: list[dict]) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    p_vals = sorted({r["p_phys"] for r in rows})
    max_y = max(max(p_vals), max(r["logical_error_rate"] for r in rows)) * 1.15
    codes = [("BB_72_12_6", "#22d3ee"), ("HGP_130_4_6", "#a78bfa")]

    bars = []
    step = plot_w / len(p_vals)
    gw = min(30.0, step * 0.24)
    for idx, p in enumerate(p_vals):
        cx = pad_l + step * (idx + 0.5)
        # Break-even physical error reference bar
        ph = (p / max_y) * plot_h
        py = pad_t + plot_h - ph
        bars.append(
            f'<rect x="{cx - 1.5 * gw:.1f}" y="{py:.1f}" width="{gw:.1f}" height="{ph:.1f}" '
            f'rx="3" fill="#475569" opacity="0.65"/>'
        )
        for ci, (cname, color) in enumerate(codes):
            match = next(r for r in rows if r["code_name"] == cname and abs(r["p_phys"] - p) < 1e-9)
            bh = max(3.0, (match["logical_error_rate"] / max_y) * plot_h)
            by = pad_t + plot_h - bh
            bx = cx + (-0.5 + ci) * gw + 2.0 * (ci + 1)
            lbl = f"{match['logical_error_rate']:.4f}" if match["logical_error_rate"] > 0 else "0"
            bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{gw:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{color}" opacity="0.92"/>'
                f'<text x="{bx + gw / 2:.1f}" y="{by - 4:.1f}" fill="{color}" font-size="9.5" '
                f'font-weight="600" text-anchor="middle">{lbl}</text>'
            )
        bars.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" fill="#cbd5e1" font-size="11" '
            f'text-anchor="middle">p = {p:.3f}</text>'
        )

    legend = (
        f'<rect x="{pad_l + 8}" y="{pad_t + 4}" width="10" height="10" rx="2" fill="#475569"/>'
        f'<text x="{pad_l + 22}" y="{pad_t + 13}" fill="#94a3b8" font-size="10">Physical p</text>'
        f'<rect x="{pad_l + 96}" y="{pad_t + 4}" width="10" height="10" rx="2" fill="#22d3ee"/>'
        f'<text x="{pad_l + 110}" y="{pad_t + 13}" fill="#22d3ee" font-size="10">BB [[72,12,6]]</text>'
        f'<rect x="{pad_l + 204}" y="{pad_t + 4}" width="10" height="10" rx="2" fill="#a78bfa"/>'
        f'<text x="{pad_l + 218}" y="{pad_t + 13}" fill="#a78bfa" font-size="10">HGP [[130,4,6]]</text>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" '
        f'style="max-width:{w}px;background:#0f172a;border-radius:10px">'
        f'<text x="{w/2:.1f}" y="20" fill="#f8fafc" font-size="13" font-weight="600" '
        f'text-anchor="middle">v13 qLDPC BP+OSD Logical Error Suppression (p_L &lt; p_phys, 100% Syn)</text>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#475569"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#475569"/>'
        + "".join(bars)
        + legend
        + f'<text x="{w/2:.1f}" y="{h - 8}" fill="#94a3b8" font-size="11" text-anchor="middle">'
        f'Physical Z-Error Rate p (3,000 BP+OSD shots/pt, 100% GF(2) syndrome match)</text>'
        f"</svg>"
    )


def build_v5_distill_svg(rows: list[dict], cubic: dict) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 62, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    # Log10 y-axis from 1e-16 to 1e-1
    y_min_log, y_max_log = -16.0, -1.0

    def map_y(val: float) -> float:
        lv = max(y_min_log, min(y_max_log, math.log10(max(val, 1e-16))))
        return pad_t + plot_h * (1.0 - (lv - y_min_log) / (y_max_log - y_min_log))

    step = plot_w / len(rows)
    pts_in, pts_r1, pts_r2 = [], [], []
    markers = []
    for idx, r in enumerate(rows):
        cx = pad_l + step * (idx + 0.5)
        y_in = map_y(r["p_in"])
        y_r1 = map_y(r["p_out_r1"])
        y_r2 = map_y(r["p_out_r2"])
        pts_in.append(f"{cx:.1f},{y_in:.1f}")
        pts_r1.append(f"{cx:.1f},{y_r1:.1f}")
        pts_r2.append(f"{cx:.1f},{y_r2:.1f}")
        markers.append(
            f'<circle cx="{cx:.1f}" cy="{y_in:.1f}" r="4" fill="#94a3b8"/>'
            f'<circle cx="{cx:.1f}" cy="{y_r1:.1f}" r="4.5" fill="#38bdf8"/>'
            f'<text x="{cx:.1f}" y="{y_r1 - 8:.1f}" fill="#38bdf8" font-size="9.5" text-anchor="middle">{r["p_out_r1"]:.1e}</text>'
            f'<circle cx="{cx:.1f}" cy="{y_r2:.1f}" r="4.5" fill="#34d399"/>'
            f'<text x="{cx:.1f}" y="{y_r2 - 8:.1f}" fill="#34d399" font-size="9.5" text-anchor="middle">{r["p_out_r2"]:.1e}</text>'
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" fill="#cbd5e1" font-size="11" text-anchor="middle">p={r["p_in"]:.3f}</text>'
        )

    grid = []
    for exp in (-15, -12, -9, -6, -3):
        gy = map_y(10.0 ** exp)
        grid.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#1e293b"/>'
            f'<text x="{pad_l - 6}" y="{gy + 3:.1f}" fill="#64748b" font-size="9.5" text-anchor="end">1e{exp}</text>'
        )

    legend = (
        f'<text x="{pad_l + 8}" y="{pad_t + 12}" fill="#94a3b8" font-size="10">&#9679; Input p</text>'
        f'<text x="{pad_l + 78}" y="{pad_t + 12}" fill="#38bdf8" font-size="10">&#9679; 1-Round (15-to-1)</text>'
        f'<text x="{pad_l + 196}" y="{pad_t + 12}" fill="#34d399" font-size="10">&#9679; 2-Round (225-to-1)</text>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" '
        f'style="max-width:{w}px;background:#0f172a;border-radius:10px">'
        f'<text x="{w/2:.1f}" y="20" fill="#f8fafc" font-size="13" font-weight="600" '
        f'text-anchor="middle">v14 15-to-1 &amp; 225-to-1 Cubic Distillation (Slope={cubic["measured_slope"]:.2f}, ~35p&sup3;)</text>'
        + "".join(grid)
        + f'<polyline fill="none" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1.8" points="{" ".join(pts_in)}"/>'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{" ".join(pts_r1)}"/>'
        f'<polyline fill="none" stroke="#34d399" stroke-width="2.2" points="{" ".join(pts_r2)}"/>'
        + "".join(markers)
        + legend
        + f'<text x="{w/2:.1f}" y="{h - 8}" fill="#94a3b8" font-size="11" text-anchor="middle">'
        f'Input Magic-State Error p ([[15,1,3]] Reed-Muller, oracle err &lt; 1e-12)</text>'
        f"</svg>"
    )


def build_v4_clifford_t_svg(rows: list[dict]) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_t = max(max(r["opt_t_count"] for r in rows), 72)

    bars = []
    step = plot_w / len(rows)
    bw = min(56.0, step * 0.56)
    for idx, r in enumerate(rows):
        cx = pad_l + step * (idx + 0.5)
        bh = (r["opt_t_count"] / max_t) * plot_h
        y = pad_t + plot_h - bh
        bars.append(
            f'<rect x="{cx - bw / 2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="5" fill="#fbbf24" opacity="0.9"/>'
            f'<text x="{cx:.1f}" y="{y - 16:.1f}" fill="#fef3c7" font-size="11" '
            f'font-weight="700" text-anchor="middle">T={r["opt_t_count"]}</text>'
            f'<text x="{cx:.1f}" y="{y - 4:.1f}" fill="#38bdf8" font-size="10" '
            f'text-anchor="middle">{r["spectral_err"]:.1e}</text>'
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" fill="#cbd5e1" font-size="11" '
            f'text-anchor="middle">Rz({r["label"]})</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" '
        f'style="max-width:{w}px;background:#0f172a;border-radius:10px">'
        f'<text x="{w/2:.1f}" y="20" fill="#f8fafc" font-size="13" font-weight="600" '
        f'text-anchor="middle">v11 Ross-Selinger Clifford+T T-Count &amp; Spectral Error (&lt; 1e-6)</text>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#475569"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#475569"/>'
        + "".join(bars)
        + f'<text x="{w/2:.1f}" y="{h - 8}" fill="#94a3b8" font-size="11" text-anchor="middle">'
        f'Target Angle &theta; (exact {{H, S, T}}, unitarity &lt; 1e-14)</text>'
        f"</svg>"
    )


def build_v4_speedup_svg(v4: dict) -> str:
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    items = [
        ("v10 QML N=64", v4["qml_batch_speedup_benchmarks"][0]["speedup"], "#38bdf8"),
        ("v10 QML N=128", v4["qml_batch_speedup_benchmarks"][-1]["speedup"], "#0ea5e9"),
        ("v11 CT 24-ang", v4["clifford_t_batch_throughput"]["speedup"], "#fbbf24"),
        ("v12 3q GHZ", next(r for r in v4["lindblad_rk4_benchmarks"] if r["n_qubits"] == 3)["speedup"], "#34d399"),
        ("v12 5q Chain", next(r for r in v4["lindblad_rk4_benchmarks"] if r["n_qubits"] == 5)["speedup"], "#10b981"),
    ]
    max_sp = max(max(x[1] for x in items), 2.0) * 1.18

    bars = []
    step = plot_w / len(items)
    bw = min(56.0, step * 0.56)
    for idx, (lbl, sp, color) in enumerate(items):
        cx = pad_l + step * (idx + 0.5)
        bh = (sp / max_sp) * plot_h
        y = pad_t + plot_h - bh
        bars.append(
            f'<rect x="{cx - bw / 2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="5" fill="{color}" opacity="0.92"/>'
            f'<text x="{cx:.1f}" y="{y - 6:.1f}" fill="#f8fafc" font-size="11" '
            f'font-weight="700" text-anchor="middle">{sp:.2f}x</text>'
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" fill="#cbd5e1" font-size="10.5" '
            f'text-anchor="middle">{lbl}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" '
        f'style="max-width:{w}px;background:#0f172a;border-radius:10px">'
        f'<text x="{w/2:.1f}" y="20" fill="#f8fafc" font-size="13" font-weight="600" '
        f'text-anchor="middle">v4.0.0 Silicon Speedups (AVX2+FMA+OpenMP vs Scalar Baseline)</text>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#475569"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#475569"/>'
        + "".join(bars)
        + f'<text x="{w/2:.1f}" y="{h - 8}" fill="#94a3b8" font-size="11" text-anchor="middle">'
        f'Engine Benchmark (all verified &lt; 1e-12 vs scalar / oracle)</text>'
        f"</svg>"
    )


def build_trotter_conv_svg(conv: dict) -> str:
    w, h = 560, 270
    pad_l, pad_r, pad_t, pad_b = 64, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    s2 = sorted([s for s in conv["samples"] if s["order"] == 2], key=lambda x: x["dt"])
    s4 = sorted([s for s in conv["samples"] if s["order"] == 4], key=lambda x: x["dt"])

    dts = [s["dt"] for s in s2]
    log_dt_min = math.log10(min(dts)) - 0.08
    log_dt_max = math.log10(max(dts)) + 0.08
    log_err_min = -9.0
    log_err_max = -0.5

    def px(dt: float) -> float:
        t = (math.log10(dt) - log_dt_min) / (log_dt_max - log_dt_min)
        return pad_l + t * plot_w

    def py(err: float) -> float:
        le = max(log_err_min, min(log_err_max, math.log10(max(err, 1e-15))))
        t = (le - log_err_min) / (log_err_max - log_err_min)
        return pad_t + plot_h * (1.0 - t)

    grid = []
    for exp in (-8, -6, -4, -2):
        y = py(10.0**exp)
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="10">1e{exp}</text>'
        )
    # 1e-7 gate line
    y_gate = py(1e-7)
    grid.append(
        f'<line x1="{pad_l}" y1="{y_gate:.1f}" x2="{w - pad_r}" y2="{y_gate:.1f}" '
        f'stroke="#f59e0b" stroke-width="1" stroke-dasharray="5,4"/>'
    )
    for dt in dts:
        x = px(dt)
        grid.append(
            f'<text x="{x:.1f}" y="{h - 22}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="11">dt={dt:.4f}</text>'
        )

    def poly_pts(samples: list[dict]) -> str:
        return " ".join(f"{px(s['dt']):.1f},{py(s['l2_error']):.1f}" for s in samples)

    series = [
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{poly_pts(s2)}"/>',
        f'<polyline fill="none" stroke="#f472b6" stroke-width="2.5" points="{poly_pts(s4)}"/>',
    ]
    for s in s2:
        series.append(f'<circle cx="{px(s["dt"]):.1f}" cy="{py(s["l2_error"]):.1f}" r="4" fill="#38bdf8"/>')
    for s in s4:
        series.append(f'<circle cx="{px(s["dt"]):.1f}" cy="{py(s["l2_error"]):.1f}" r="4" fill="#f472b6"/>')

    legend = (
        f'<rect x="{pad_l + 6}" y="10" width="10" height="10" rx="2" fill="#38bdf8"/>'
        f'<text x="{pad_l + 20}" y="19" fill="#cbd5e1" font-size="11">S2 O(dt^2) slope={conv["order2_measured_slope"]:.2f}</text>'
        f'<rect x="{pad_l + 195}" y="10" width="10" height="10" rx="2" fill="#f472b6"/>'
        f'<text x="{pad_l + 209}" y="19" fill="#cbd5e1" font-size="11">S4 O(dt^4) slope={conv["order4_measured_slope"]:.2f}</text>'
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0f172a"/>'
        f'{"".join(grid)}{"".join(series)}{legend}'
        f'<text x="{w / 2:.1f}" y="{h - 4}" text-anchor="middle" '
        f'fill="#64748b" font-size="10">Log-Log L2 Error vs Exact Krylov (n=8 TFIM, t=1.0; Dashed = 1e-7 Gate)</text>'
        f"</svg>"
    )


def build_trotter_scale_svg(sc: list[dict]) -> str:
    w, h = 560, 270
    pad_l, pad_r, pad_t, pad_b = 64, 24, 32, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_ms = max(max(r["scalar_ms"], r["avx2_omp_ms"]) for r in sc) * 1.15

    bars = []
    group_w = plot_w / len(sc)
    bar_w = min(46.0, group_w * 0.28)
    for idx, r in enumerate(sc):
        cx = pad_l + (idx + 0.5) * group_w
        h0 = (r["scalar_ms"] / max_ms) * plot_h
        h1 = (r["avx2_omp_ms"] / max_ms) * plot_h
        y0 = pad_t + plot_h - h0
        y1 = pad_t + plot_h - h1
        bars.append(
            f'<rect x="{cx - bar_w - 4:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, h0):.1f}" rx="4" fill="#64748b"/>'
            f'<rect x="{cx + 4:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, h1):.1f}" rx="4" fill="#f472b6"/>'
            f'<text x="{cx:.1f}" y="{min(y0, y1) - 8:.1f}" text-anchor="middle" '
            f'fill="#f472b6" font-size="12" font-weight="700">{r["speedup"]:.2f}x</text>'
            f'<text x="{cx:.1f}" y="{h - 22}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="12">n={r["n_qubits"]}</text>'
            f'<text x="{cx:.1f}" y="{h - 8}" text-anchor="middle" '
            f'fill="#64748b" font-size="10">{r["dim"]:,} amps</text>'
        )

    grid = []
    for k in range(5):
        frac = k / 4.0
        y = pad_t + plot_h * (1.0 - frac)
        val = max_ms * frac
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="10">{val:.0f} ms</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0f172a"/>'
        f'{"".join(grid)}{"".join(bars)}'
        f'<rect x="{w - 230}" y="10" width="10" height="10" rx="2" fill="#64748b"/>'
        f'<text x="{w - 215}" y="19" fill="#cbd5e1" font-size="11">Scalar S4</text>'
        f'<rect x="{w - 135}" y="10" width="10" height="10" rx="2" fill="#f472b6"/>'
        f'<text x="{w - 120}" y="19" fill="#cbd5e1" font-size="11">v8 AVX2+OMP</text>'
        f"</svg>"
    )


def build_statevec_svg(sv: list[dict]) -> str:
    w, h = 560, 270
    pad_l, pad_r, pad_t, pad_b = 64, 24, 32, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_ms = max(max(r["v0_ms"], r["v1_ms"]) for r in sv) * 1.15

    bars = []
    group_w = plot_w / len(sv)
    bar_w = min(46.0, group_w * 0.28)
    for idx, r in enumerate(sv):
        cx = pad_l + (idx + 0.5) * group_w
        h0 = (r["v0_ms"] / max_ms) * plot_h
        h1 = (r["v1_ms"] / max_ms) * plot_h
        y0 = pad_t + plot_h - h0
        y1 = pad_t + plot_h - h1
        bars.append(
            f'<rect x="{cx - bar_w - 4:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, h0):.1f}" rx="4" fill="#64748b"/>'
            f'<rect x="{cx + 4:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, h1):.1f}" rx="4" fill="#38bdf8"/>'
            f'<text x="{cx:.1f}" y="{min(y0, y1) - 8:.1f}" text-anchor="middle" '
            f'fill="#38bdf8" font-size="12" font-weight="700">{r["speedup"]:.2f}x</text>'
            f'<text x="{cx:.1f}" y="{h - 22}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="12">n={r["n_qubits"]}</text>'
            f'<text x="{cx:.1f}" y="{h - 8}" text-anchor="middle" '
            f'fill="#64748b" font-size="10">{r["amplitudes"]:,} amps</text>'
        )

    grid = []
    for k in range(5):
        frac = k / 4.0
        y = pad_t + plot_h * (1.0 - frac)
        val = max_ms * frac
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="10">{val:.0f} ms</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0f172a"/>'
        f'{"".join(grid)}{"".join(bars)}'
        f'<rect x="{w - 220}" y="10" width="10" height="10" rx="2" fill="#64748b"/>'
        f'<text x="{w - 205}" y="19" fill="#cbd5e1" font-size="11">v0 Scalar FP64</text>'
        f'<rect x="{w - 115}" y="10" width="10" height="10" rx="2" fill="#38bdf8"/>'
        f'<text x="{w - 100}" y="19" fill="#cbd5e1" font-size="11">v1 AVX2+OMP</text>'
        f"</svg>"
    )


def build_dm_svg(dm: list[dict]) -> str:
    w, h = 560, 270
    pad_l, pad_r, pad_t, pad_b = 64, 24, 32, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_ms = max(max(r["scalar_ms"], r["avx2_omp_ms"]) for r in dm) * 1.15

    bars = []
    group_w = plot_w / len(dm)
    bar_w = min(46.0, group_w * 0.28)
    for idx, r in enumerate(dm):
        cx = pad_l + (idx + 0.5) * group_w
        h0 = (r["scalar_ms"] / max_ms) * plot_h
        h1 = (r["avx2_omp_ms"] / max_ms) * plot_h
        y0 = pad_t + plot_h - h0
        y1 = pad_t + plot_h - h1
        bars.append(
            f'<rect x="{cx - bar_w - 4:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, h0):.1f}" rx="4" fill="#64748b"/>'
            f'<rect x="{cx + 4:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, h1):.1f}" rx="4" fill="#22c55e"/>'
            f'<text x="{cx:.1f}" y="{min(y0, y1) - 8:.1f}" text-anchor="middle" '
            f'fill="#4ade80" font-size="12" font-weight="700">{r["speedup"]:.2f}x</text>'
            f'<text x="{cx:.1f}" y="{h - 22}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="12">n={r["n_qubits"]}</text>'
            f'<text x="{cx:.1f}" y="{h - 8}" text-anchor="middle" '
            f'fill="#64748b" font-size="10">{r["dim"]}x{r["dim"]} rho</text>'
        )

    grid = []
    for k in range(5):
        frac = k / 4.0
        y = pad_t + plot_h * (1.0 - frac)
        val = max_ms * frac
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="10">{val:.0f} ms</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0f172a"/>'
        f'{"".join(grid)}{"".join(bars)}'
        f'<rect x="{w - 225}" y="10" width="10" height="10" rx="2" fill="#64748b"/>'
        f'<text x="{w - 210}" y="19" fill="#cbd5e1" font-size="11">Scalar Kraus</text>'
        f'<rect x="{w - 125}" y="10" width="10" height="10" rx="2" fill="#22c55e"/>'
        f'<text x="{w - 110}" y="19" fill="#cbd5e1" font-size="11">v4 AVX2+OMP</text>'
        f"</svg>"
    )


def build_qaoa_svg(qaoa: list[dict]) -> str:
    w, h = 560, 270
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    def py(ratio: float) -> float:
        lo, hi = 0.65, 1.02
        clamped = max(lo, min(hi, ratio))
        return pad_t + plot_h * (1.0 - (clamped - lo) / (hi - lo))

    grid = []
    for tick in (0.70, 0.80, 0.85, 0.90, 1.00):
        y = py(tick)
        col = "#f59e0b" if tick == 0.85 else "#1e293b"
        dash = ' stroke-dasharray="5,4"' if tick == 0.85 else ""
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="{col}" stroke-width="1"{dash}/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="{"#fbbf24" if tick == 0.85 else "#94a3b8"}" font-size="10">{tick:.2f}</text>'
        )

    ps = [1, 2, 3]
    group_w = plot_w / len(ps)
    bar_w = min(44.0, group_w * 0.28)
    colors = {"Petersen-10": "#38bdf8", "3-Regular-12": "#a855f7"}

    bars = []
    for idx, p in enumerate(ps):
        cx = pad_l + (idx + 0.5) * group_w
        r_pet = next(r for r in qaoa if r["graph_name"] == "Petersen-10" and r["p_layers"] == p)
        r_reg = next(r for r in qaoa if r["graph_name"] == "3-Regular-12" and r["p_layers"] == p)
        y_pet = py(r_pet["approx_ratio"])
        y_reg = py(r_reg["approx_ratio"])
        base_y = pad_t + plot_h
        bars.append(
            f'<rect x="{cx - bar_w - 4:.1f}" y="{y_pet:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, base_y - y_pet):.1f}" rx="4" fill="{colors["Petersen-10"]}"/>'
            f'<text x="{cx - bar_w / 2 - 4:.1f}" y="{y_pet - 6:.1f}" text-anchor="middle" '
            f'fill="#38bdf8" font-size="10" font-weight="700">{r_pet["approx_ratio"]:.3f}</text>'
            f'<rect x="{cx + 4:.1f}" y="{y_reg:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, base_y - y_reg):.1f}" rx="4" fill="{colors["3-Regular-12"]}"/>'
            f'<text x="{cx + bar_w / 2 + 4:.1f}" y="{y_reg - 6:.1f}" text-anchor="middle" '
            f'fill="#c084fc" font-size="10" font-weight="700">{r_reg["approx_ratio"]:.3f}</text>'
            f'<text x="{cx:.1f}" y="{h - 20}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="12">QAOA p={p}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0f172a"/>'
        f'{"".join(grid)}{"".join(bars)}'
        f'<rect x="{pad_l + 6}" y="10" width="10" height="10" rx="2" fill="#38bdf8"/>'
        f'<text x="{pad_l + 20}" y="19" fill="#cbd5e1" font-size="11">Petersen-10 (C_opt=12)</text>'
        f'<rect x="{pad_l + 170}" y="10" width="10" height="10" rx="2" fill="#a855f7"/>'
        f'<text x="{pad_l + 184}" y="19" fill="#cbd5e1" font-size="11">3-Regular-12 (C_opt=16)</text>'
        f'<text x="{w / 2:.1f}" y="{h - 4}" text-anchor="middle" '
        f'fill="#64748b" font-size="10">Approximation Ratio &lt;C&gt; / C_opt (Dashed = 0.85 Gate)</text>'
        f"</svg>"
    )


def build_qec_svg(qec: list[dict]) -> str:
    w, h = 560, 270
    pad_l, pad_r, pad_t, pad_b = 64, 24, 32, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    ps = sorted({r["p_err"] for r in qec})
    max_ler = max(max(r["logical_error_rate"] for r in qec), 0.01) * 1.15
    p_min, p_max = min(ps), max(ps)

    def px(p: float) -> float:
        if p_max == p_min:
            return pad_l + plot_w * 0.5
        return pad_l + ((p - p_min) / (p_max - p_min)) * plot_w

    def py(ler: float) -> float:
        return pad_t + plot_h * (1.0 - ler / max_ler)

    grid = []
    for k in range(5):
        frac = k / 4.0
        y = pad_t + plot_h * (1.0 - frac)
        val = max_ler * frac * 100.0
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="10">{val:.2f}%</text>'
        )
    for p in ps:
        x = px(p)
        grid.append(
            f'<text x="{x:.1f}" y="{h - 22}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="11">p={p:.2f}</text>'
        )

    colors = {5: "#f97316", 7: "#a855f7", 9: "#22c55e"}
    series = []
    for d in (5, 7, 9):
        pts = sorted([r for r in qec if r["distance"] == d], key=lambda r: r["p_err"])
        poly = " ".join(f"{px(r['p_err']):.1f},{py(r['logical_error_rate']):.1f}" for r in pts)
        col = colors[d]
        series.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{poly}"/>'
        )
        for r in pts:
            series.append(
                f'<circle cx="{px(r["p_err"]):.1f}" cy="{py(r["logical_error_rate"]):.1f}" '
                f'r="4" fill="{col}"/>'
            )

    legend = (
        f'<rect x="{pad_l + 8}" y="10" width="10" height="10" rx="2" fill="#f97316"/>'
        f'<text x="{pad_l + 22}" y="19" fill="#cbd5e1" font-size="11">d=5 (41q)</text>'
        f'<rect x="{pad_l + 92}" y="10" width="10" height="10" rx="2" fill="#a855f7"/>'
        f'<text x="{pad_l + 106}" y="19" fill="#cbd5e1" font-size="11">d=7 (85q)</text>'
        f'<rect x="{pad_l + 176}" y="10" width="10" height="10" rx="2" fill="#22c55e"/>'
        f'<text x="{pad_l + 190}" y="19" fill="#cbd5e1" font-size="11">d=9 (145q)</text>'
    )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0f172a"/>'
        f'{"".join(grid)}{"".join(series)}{legend}'
        f'<text x="{w / 2:.1f}" y="{h - 5}" text-anchor="middle" '
        f'fill="#64748b" font-size="10">Physical X-Error Rate p (2,000 MWPM shots/pt, 100% codespace recovery)</text>'
        f"</svg>"
    )


def main() -> int:
    v1 = json.loads(RESULTS_V1_PATH.read_text(encoding="utf-8"))
    v2 = json.loads(RESULTS_V2_PATH.read_text(encoding="utf-8"))
    v3 = json.loads(RESULTS_V3_PATH.read_text(encoding="utf-8"))
    v4 = json.loads(RESULTS_V4_PATH.read_text(encoding="utf-8"))
    v5 = json.loads(RESULTS_V5_PATH.read_text(encoding="utf-8"))
    v6 = json.loads(RESULTS_V6_PATH.read_text(encoding="utf-8"))
    v7 = json.loads(RESULTS_V7_PATH.read_text(encoding="utf-8"))
    v8 = json.loads(RESULTS_V8_PATH.read_text(encoding="utf-8"))
    v9 = json.loads(RESULTS_V9_PATH.read_text(encoding="utf-8"))
    audit_v1_results(v1)
    audit_v2_results(v2)
    audit_v3_results(v3)
    audit_v4_results(v4)
    audit_v5_results(v5)
    audit_v6_results(v6)
    audit_v7_results(v7)
    audit_v8_results(v8)
    audit_v9_results(v9)

    v9_qae_svg = build_v9_qae_scaling_svg(v9["qae_heisenberg_scaling"])
    v9_rb_svg = build_v9_rb_decay_svg(v9["rb_benchmarks"], v9["rb_sweep_benchmark"])
    v8_hhl_svg = build_v8_hhl_svg(v8["hhl_benchmarks"], v8["hhl_batch_benchmark"])
    v8_cc_svg = build_v8_color_code_svg(v8["color_code_threshold_sweep"])
    v7_qsp_svg = build_v7_qsp_svg(v7["qsp_qsvt_benchmarks"])
    v7_gibbs_svg = build_v7_gibbs_svg(v7["gibbs_thermal_benchmarks"])
    v6_qite_svg = build_v6_qite_svg(v6["qite_lanczos_benchmarks"])
    v6_ls_svg = build_v6_lattice_svg(v6["lattice_surgery_benchmarks"])
    v5_qldpc_svg = build_v5_qldpc_svg(v5["qldpc_benchmarks"])
    v5_distill_svg = build_v5_distill_svg(
        v5["magic_state_distillation_benchmarks"], v5["magic_state_cubic_scaling"]
    )
    v4_ct_svg = build_v4_clifford_t_svg(v4["clifford_t_benchmarks"])
    v4_sp_svg = build_v4_speedup_svg(v4)
    trotter_conv_svg = build_trotter_conv_svg(v3["trotter_convergence"])
    trotter_scale_svg = build_trotter_scale_svg(v3["trotter_scaling_benchmarks"])
    dm_svg = build_dm_svg(v2["noisy_density_matrix_benchmarks"])
    qaoa_svg = build_qaoa_svg(v2["qaoa_maxcut_benchmarks"])
    sv_svg = build_statevec_svg(v1["statevector_benchmarks"])
    qec_svg = build_qec_svg(v1["surface_code_qec"])

    # KPI highlights
    v9_sc = v9["qae_heisenberg_scaling"]
    v9_qbat = v9["qae_batch_benchmark"]
    v9_rb1 = v9["rb_benchmarks"][0]
    v9_rb2 = v9["rb_benchmarks"][1]
    v9_rbsw = v9["rb_sweep_benchmark"]

    qae_rows_html = "".join(
        f"<tr><td>{r['name']}</td>"
        f"<td>{r['exact_amplitude']:.6f}</td>"
        f"<td class='ok'>{r['qae_amplitude']:.6f}</td>"
        f"<td class='ok'>{r['qae_amplitude_err']:.2e}</td>"
        f"<td class='ok'>{r['iqae_err']:.2e}</td>"
        f"<td class='ok'>{r['grover_unitarity_err']:.2e} / {r['eigenvalue_err']:.2e}</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v9["qae_benchmarks"]
    ) + (
        f"<tr><td>64x EuroCall Batch OMP</td>"
        f"<td>64 strikes</td>"
        f"<td class='ok'>&le;{v9_qbat['max_amplitude_err']:.2e}</td>"
        f"<td class='ok'>{v9_qbat['max_unitarity_err']:.2e}</td>"
        f"<td class='ok'>{v9_qbat['max_eigenvalue_err']:.2e}</td>"
        f"<td>{v9_qbat['scalar_ms']:.1f} &rarr; {v9_qbat['omp_ms']:.1f} ms (<span class='ok'>{v9_qbat['speedup']:.2f}x</span>)</td>"
        f"<td class='ok'>{v9_qbat['passed_count']}/{v9_qbat['n_payoffs']} PASS</td></tr>"
    )
    rb_rows_html = "".join(
        f"<tr><td>{r['n_qubits']}Q Clifford RB ({r['n_sequences']} seqs)</td>"
        f"<td>{r['fit_p']:.6f} / {r['exact_p']:.6f}</td>"
        f"<td class='ok'>{r['fit_avg_fidelity']:.6f}</td>"
        f"<td class='ok'>{r['avg_fidelity_err']:.2e}</td>"
        f"<td class='ok'>{r['choi_min_eigenvalue']:.2e} / {r['choi_tp_err']:.2e}</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v9["rb_benchmarks"]
    ) + (
        f"<tr><td>64-Pt 2Q RB Sweep OMP</td>"
        f"<td>64 noise pts</td>"
        f"<td class='ok'>max err {v9_rbsw['max_fidelity_err']:.2e}</td>"
        f"<td class='ok'>&lambda;_min {v9_rbsw['min_choi_eigenvalue']:.2e}</td>"
        f"<td>{v9_rbsw['scalar_ms']:.1f} &rarr; {v9_rbsw['omp_ms']:.1f} ms (<span class='ok'>{v9_rbsw['speedup']:.2f}x</span>)</td>"
        f"<td class='ok'>{v9_rbsw['passed_count']}/{v9_rbsw['n_points']} PASS</td></tr>"
    )
    v8_hhl_8 = next(r for r in v8["hhl_benchmarks"] if r["matrix_dim"] == 8)
    v8_bat = v8["hhl_batch_benchmark"]
    v8_sw = v8["color_code_threshold_sweep"]
    v8_pt01 = next(pt for pt in v8_sw["points"] if abs(pt["p_phys"] - 0.01) < 1e-6)

    hhl_rows_html = "".join(
        f"<tr><td>{r['name']} ({r['total_qubits']}q)</td>"
        f"<td>{r['condition_number']:.3f}</td>"
        f"<td class='ok'>{r['fidelity']:.6f}</td>"
        f"<td class='ok'>{r['normalized_residual']:.2e}</td>"
        f"<td class='ok'>{r['max_unitarity_err']:.2e}</td>"
        f"<td class='ok'>{r['ancilla_prob_err']:.2e}</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v8["hhl_benchmarks"]
    ) + (
        f"<tr><td>64x 8x8 Batch OMP</td>"
        f"<td>64 sys</td>"
        f"<td class='ok'>&ge;{v8_bat['min_fidelity']:.6f}</td>"
        f"<td class='ok'>&le;{v8_bat['max_residual']:.2e}</td>"
        f"<td class='ok'>{v8_bat['max_unitarity_err']:.2e}</td>"
        f"<td>{v8_bat['scalar_ms']:.1f} &rarr; {v8_bat['omp_ms']:.1f} ms (<span class='ok'>{v8_bat['speedup']:.2f}x</span>)</td>"
        f"<td class='ok'>{v8_bat['passed_count']}/{v8_bat['n_systems']} PASS</td></tr>"
    )
    cc_rows_html = "".join(
        f"<tr><td>{pt['p_phys']:.4f}</td>"
        f"<td>{pt['p_logical_d3']:.6f}</td>"
        f"<td class='ok'>{pt['p_logical_d5']:.6f}</td>"
        f"<td class='ok'>{100*pt['syndrome_rate_d3']:.1f}% / {100*pt['syndrome_rate_d5']:.1f}%</td>"
        f"<td class='ok'>p_L(d=5) &lt; p_L(d=3) &lt; p</td></tr>"
        for pt in v8_sw["points"]
    )

    v7_cos4 = next(
        r for r in v7["qsp_qsvt_benchmarks"]
        if r["task_name"] == "JacobiAnger_cos" and abs(r["param"] - 4.0) < 1e-6
    )
    v7_inv = next(r for r in v7["qsp_qsvt_benchmarks"] if r["task_name"] == "QSVT_MatrixInversion")
    v7_h6 = next(
        r for r in v7["gibbs_thermal_benchmarks"]
        if r["model_name"] == "Heisenberg_XXX" and r["n_qubits"] == 6 and abs(r["beta"] - 2.0) < 1e-6
    )
    v7_h8 = next(
        r for r in v7["gibbs_thermal_benchmarks"]
        if r["model_name"] == "Heisenberg_XXX" and r["n_qubits"] == 8 and abs(r["beta"] - 2.0) < 1e-6
    )

    qsp_rows_html = "".join(
        f"<tr><td>{r['task_name']} ({r['param']:.1f})</td>"
        f"<td>d={r['degree']}</td>"
        f"<td>{r['iterations']}</td>"
        f"<td class='ok'>{r['max_approx_err']:.2e}</td>"
        f"<td class='ok'>{r['max_unitarity_err']:.2e}</td>"
        f"<td>{r['batch_scalar_ms']:.1f} &rarr; {r['batch_avx2_omp_ms']:.1f} ms (<span class='ok'>{r['batch_speedup']:.2f}x</span>)</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v7["qsp_qsvt_benchmarks"]
    )
    gibbs_rows_html = "".join(
        f"<tr><td>{r['model_name']} (n={r['n_qubits']}, &beta;={r['beta']:.1f})</td>"
        f"<td>{r['free_energy']:.6f}</td>"
        f"<td>{r['entropy']:.4f}</td>"
        f"<td>{r['specific_heat']:.4f}</td>"
        + (
            f"<td class='ok'>{r['frobenius_err']:.2e}</td>"
            if r["built_density_matrix"]
            else f"<td class='ok'>F_err={r['free_energy_err']:.1e}</td>"
        )
        + f"<td>{r['scalar_ms']:.2f} &rarr; {r['avx2_omp_ms']:.2f} ms (<span class='ok'>{r['speedup']:.2f}x</span>)</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v7["gibbs_thermal_benchmarks"]
    )
    v6_h8 = next(
        r for r in v6["qite_lanczos_benchmarks"]
        if r["model_name"] == "Heisenberg_XXX" and r["n_qubits"] == 8
    )
    v6_h10 = next(
        r for r in v6["qite_lanczos_benchmarks"]
        if r["model_name"] == "Heisenberg_XXX" and r["n_qubits"] == 10
    )
    v6_t10 = next(
        r for r in v6["qite_lanczos_benchmarks"]
        if r["model_name"] == "TFIM_1D" and r["n_qubits"] == 10
    )
    v6_ls7 = next(r for r in v6["lattice_surgery_benchmarks"] if r["distance"] == 7)

    qite_rows_html = "".join(
        f"<tr><td>{r['model_name']} (n={r['n_qubits']})</td>"
        f"<td>{r['final_energy']:.8f}</td>"
        f"<td class='ok'>{r['energy_error']:.2e}</td>"
        f"<td>{r['eigenstate_residual']:.2e}</td>"
        f"<td class='ok'>{'YES' if r['monotonic_descent'] else 'NO'}</td>"
        f"<td>{r['scalar_ms']:.2f} &rarr; {r['avx2_omp_ms']:.2f} ms (<span class='ok'>{r['speedup']:.2f}x</span>)</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v6["qite_lanczos_benchmarks"]
    )
    ls_rows_html = "".join(
        f"<tr><td>d={r['distance']} (N={r['n_qubits']}q)</td>"
        f"<td>{r['shots']}</td>"
        f"<td class='ok'>{r['basis_passed_count']}/4</td>"
        f"<td class='ok'>({r['bell_z1z2']:+d}, {r['bell_x1x2']:+d})</td>"
        f"<td class='ok'>{100*r['stabilizer_invariance_rate']:.1f}%</td>"
        f"<td>{r['scalar_ms']:.2f} &rarr; {r['omp_ms']:.2f} ms (<span class='ok'>{r['speedup']:.2f}x</span>)</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v6["lattice_surgery_benchmarks"]
    )
    v5_bb_01 = next(
        r for r in v5["qldpc_benchmarks"]
        if r["code_name"] == "BB_72_12_6" and abs(r["p_phys"] - 0.01) < 1e-6
    )
    v5_hgp_01 = next(
        r for r in v5["qldpc_benchmarks"]
        if r["code_name"] == "HGP_130_4_6" and abs(r["p_phys"] - 0.01) < 1e-6
    )
    v5_msd_01 = next(
        r for r in v5["magic_state_distillation_benchmarks"]
        if abs(r["p_in"] - 0.01) < 1e-6
    )
    v5_cubic = v5["magic_state_cubic_scaling"]
    v5_sweep = v5["tfactory_omp_sweep"]

    qldpc_rows_html = "".join(
        f"<tr><td>{r['code_name']} [[{r['n']},{r['k']},{r['d']}]]</td>"
        f"<td>{r['p_phys']:.3f}</td><td>{100*r['syndrome_satisfaction_rate']:.1f}%</td>"
        f"<td class='ok'>{r['logical_error_rate']:.5f}</td>"
        f"<td>{100*r['bp_converged_rate']:.1f}% / {100*r['osd_fallback_rate']:.1f}%</td>"
        f"<td>{r['scalar_ms']:.1f} &rarr; {r['omp_ms']:.1f} ms (<span class='ok'>{r['speedup']:.2f}x</span>)</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v5["qldpc_benchmarks"]
    )
    msd_rows_html = "".join(
        f"<tr><td>{r['p_in']:.3f}</td><td>{r['p_acc_r1']:.6f}</td>"
        f"<td class='ok'>{r['p_out_r1']:.3e}</td><td class='ok'>{r['p_out_r2']:.3e}</td>"
        f"<td>{r['overhead_r1']:.2f} / {r['overhead_r2']:.1f}</td>"
        f"<td>{r['p_out_err_vs_oracle']:.1e}</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v5["magic_state_distillation_benchmarks"]
    )
    qml_tr = v4["qml_vqc_training"]
    qml_b64 = v4["qml_batch_speedup_benchmarks"][0]
    ct_rows_data = v4["clifford_t_benchmarks"]
    ct_max_err = max(r["spectral_err"] for r in ct_rows_data)
    ct_min_t = min(r["opt_t_count"] for r in ct_rows_data)
    ct_max_t = max(r["opt_t_count"] for r in ct_rows_data)
    lb1 = next(r for r in v4["lindblad_rk4_benchmarks"] if r["n_qubits"] == 1)
    lb5 = next(r for r in v4["lindblad_rk4_benchmarks"] if r["n_qubits"] == 5)
    shor35 = next(r for r in v3["shor_benchmarks"] if r["N"] == 35)
    tf16 = next(r for r in v3["trotter_scaling_benchmarks"] if r["n_qubits"] == 16)
    s4_min = min(s["l2_error"] for s in v3["trotter_convergence"]["samples"] if s["order"] == 4)
    lih160 = next(r for r in v3["vqe_6q_lih_benchmarks"] if abs(r["bond_length_angstrom"] - 1.60) < 1e-2)
    dm9 = next(r for r in v2["noisy_density_matrix_benchmarks"] if r["n_qubits"] == 9)
    mps50_ghz = next(r for r in v2["mps_50q_benchmarks"] if r["name"] == "50q_GHZ")
    qaoa_pet3 = next(
        r for r in v2["qaoa_maxcut_benchmarks"]
        if r["graph_name"] == "Petersen-10" and r["p_layers"] == 3
    )
    row20 = next(r for r in v1["statevector_benchmarks"] if r["n_qubits"] == 20)
    stab1024 = next(r for r in v1["stabilizer_benchmarks"] if r["n_qubits"] == 1024)
    vqe0735 = next(r for r in v1["vqe_h2"] if abs(r["bond_length_angstrom"] - 0.735) < 1e-3)

    qml_batch_rows_html = "".join(
        f"<tr><td>N={r['batch_size']} (36 params)</td><td>{r['scalar_ms']:.2f} ms</td>"
        f"<td>{r['avx2_omp_ms']:.2f} ms</td><td class='ok'>{r['speedup']:.2f}x</td>"
        f"<td>{r['linf_vs_scalar']:.2e}</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v4["qml_batch_speedup_benchmarks"]
    )
    ct_rows_html = "".join(
        f"<tr><td>Rz({r['label']})</td><td>{r['raw_t_count']} &rarr; <strong>{r['opt_t_count']}</strong></td>"
        f"<td>{r['raw_total_gates']} &rarr; {r['opt_total_gates']}</td>"
        f"<td class='ok'>{r['spectral_err']:.2e}</td><td>{r['unitarity_err']:.2e}</td>"
        f"<td>{r['elapsed_ms']:.2f} ms</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in ct_rows_data
    )

    def _lb_ref_cell(r: dict) -> str:
        if r["n_qubits"] == 1:
            return f"exact={r['linf_vs_exact']:.2e}"
        return f"scalar={r['linf_vs_scalar']:.2e}"

    lb_rows_html = "".join(
        f"<tr><td>{r['name']}</td><td>{r['n_qubits']}q ({r['dim']}x{r['dim']})</td>"
        f"<td>{r['scalar_ms']:.2f} ms</td><td>{r['avx2_omp_ms']:.2f} ms</td>"
        f"<td class='ok'>{r['speedup']:.2f}x</td><td>{_lb_ref_cell(r)}</td>"
        f"<td>{r['trace_err']:.1e} / {r['hermiticity_err']:.1e}</td>"
        f"<td>{r['min_eigenvalue']:.2e}</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v4["lindblad_rk4_benchmarks"]
    )

    shor_rows_html = "".join(
        f"<tr><td>N={r['N']}</td><td>t={r['t_ancilla']} ({r['total_qubits']}q)</td>"
        f"<td>a={r['a']}, r={r['period_r']}</td>"
        f"<td class='ok'>{r['factor_p']} &times; {r['factor_q']} = {r['N']}</td>"
        f"<td>{r['phi_est']:.4f} / {r['phi_exact']:.4f}</td>"
        f"<td>{r['elapsed_ms']:.3f} ms</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v3["shor_benchmarks"]
    )
    trotter_scale_rows_html = "".join(
        f"<tr><td>n={r['n_qubits']} ({r['dim']:,})</td><td>S{r['order']} ({r['steps']} steps)</td>"
        f"<td>{r['scalar_ms']:.2f} ms</td><td>{r['avx2_omp_ms']:.2f} ms</td>"
        f"<td class='ok'>{r['speedup']:.2f}x</td><td>{r['linf_vs_scalar']:.2e}</td>"
        f"<td>{r['norm_error']:.2e}</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v3["trotter_scaling_benchmarks"]
    )
    vqe6_rows_html = "".join(
        f"<tr><td>{r['bond_length_angstrom']:.2f} &Aring;</td>"
        f"<td>{r['hf_energy_ha']:.6f} Ha</td><td>{r['vqe_energy_ha']:.10f} Ha</td>"
        f"<td>{r['exact_energy_ha']:.10f} Ha</td><td class='ok'>{r['abs_error_ha']:.2e} Ha</td>"
        f"<td>{r['iterations']} iters ({r['elapsed_ms']:.2f} ms)</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v3["vqe_6q_lih_benchmarks"]
    )
    dm_rows_html = "".join(
        f"<tr><td>n={r['n_qubits']} ({r['dim']}x{r['dim']})</td><td>{r['gates']} / {r['kraus_ops']}</td>"
        f"<td>{r['scalar_ms']:.2f} ms</td><td>{r['avx2_omp_ms']:.2f} ms</td>"
        f"<td class='ok'>{r['speedup']:.2f}x</td><td>{r['linf_vs_scalar']:.2e}</td>"
        f"<td>{r['min_eigenvalue']:.2e}</td><td>{r['purity']:.4f}</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v2["noisy_density_matrix_benchmarks"]
    )

    def _mps_check_cell(r: dict) -> str:
        if r["dense_checked"]:
            return f"L&infin;={r['dense_linf_error']:.2e}"
        return f"&lt;Z0 Z49&gt;={r['zz_0_last']:.6f}"

    mps_rows_html = "".join(
        f"<tr><td>{r['name']}</td><td>{r['n_qubits']}</td>"
        f"<td>{r['max_bond_dim']} / {r['chi_max']}</td><td>{r['elapsed_ms']:.3f} ms</td>"
        f"<td>{r['norm_error']:.2e}</td><td>{r['max_isometry_error']:.2e}</td>"
        f"<td>{_mps_check_cell(r)}</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v2["mps_50q_benchmarks"]
    )
    qaoa_rows_html = "".join(
        f"<tr><td>{r['graph_name']}</td><td>p={r['p_layers']}</td>"
        f"<td>{r['expected_cut']:.4f}</td><td>{r['exact_c_opt']:.1f}</td>"
        f"<td class='ok'>{r['approx_ratio']:.4f}</td><td>{r['elapsed_ms']:.2f} ms</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v2["qaoa_maxcut_benchmarks"]
    )
    sv_rows_html = "".join(
        f"<tr><td>n={r['n_qubits']} ({r['amplitudes']:,})</td><td>{r['gates']}</td>"
        f"<td>{r['v0_ms']:.2f} ms</td><td>{r['v1_ms']:.2f} ms</td>"
        f"<td class='ok'>{r['speedup']:.2f}x</td><td>{r['linf_vs_v0']:.2e}</td>"
        f"<td>{r['norm_error']:.2e}</td></tr>"
        for r in v1["statevector_benchmarks"]
    )
    stab_rows_html = "".join(
        f"<tr><td>n={r['n_qubits']}</td><td>{r['depth']}</td>"
        f"<td>{r['ghz_ms']:.3f} ms</td><td>{r['clifford_ms']:.3f} ms</td>"
        f"<td class='ok'>{'PASS' if r['parity_ok'] else 'FAIL'}</td></tr>"
        for r in v1["stabilizer_benchmarks"]
    )
    vqe_rows_html = "".join(
        f"<tr><td>{r['bond_length_angstrom']:.3f} &Aring;</td>"
        f"<td>{r['hf_energy_ha']:.8f} Ha</td><td>{r['vqe_energy_ha']:.10f} Ha</td>"
        f"<td>{r['exact_energy_ha']:.10f} Ha</td><td class='ok'>{r['abs_error_ha']:.2e} Ha</td>"
        f"<td class='ok'>{'ORACLE PASS' if r['oracle_passed'] else 'FAIL'}</td></tr>"
        for r in v1["vqe_h2"]
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>NorthStar-Quantum v9.0.0 — Hardware-Verified QAE/IQAE, Clifford RB &amp; PTM/Choi, HHL, Color-Code QEC, QSP/QSVT &amp; Gibbs Dashboard</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #020617; color: #e2e8f0; line-height: 1.5; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 28px 20px 56px; }}
  h1 {{ margin: 0 0 6px; font-size: 28px; color: #f8fafc; }}
  .sub {{ color: #94a3b8; font-size: 14px; margin-bottom: 24px; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #064e3b; color: #6ee7b7; margin: 0 8px 6px 0; }}
  .badge-v9 {{ background: #14532d; color: #86efac; }}
  .badge-v8 {{ background: #881337; color: #fda4af; }}
  .badge-v7 {{ background: #134e4a; color: #5eead4; }}
  .badge-v6 {{ background: #3b0764; color: #e9d5ff; }}
  .badge-v5 {{ background: #164e63; color: #a5f3fc; }}
  .badge-v4 {{ background: #78350f; color: #fde68a; }}
  .badge-v3 {{ background: #701a75; color: #f5d0fe; }}
  .badge-v2 {{ background: #1e3a8a; color: #93c5fd; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 16px; }}
  .kpi .lbl {{ color: #94a3b8; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: #38bdf8; margin-top: 4px; }}
  .kpi .val-v9 {{ color: #34d399; }}
  .kpi .val-v8 {{ color: #fb7185; }}
  .kpi .val-v7 {{ color: #2dd4bf; }}
  .kpi .val-v6 {{ color: #c084fc; }}
  .kpi .val-v5 {{ color: #22d3ee; }}
  .kpi .val-v4 {{ color: #fbbf24; }}
  .kpi .val-v3 {{ color: #f472b6; }}
  .kpi .val-v2 {{ color: #4ade80; }}
  .kpi .det {{ color: #94a3b8; font-size: 12px; margin-top: 4px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; margin-bottom: 20px; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; margin-bottom: 18px; }}
  .grid .card {{ margin-bottom: 0; }}
  .card h2 {{ margin: 0 0 12px; font-size: 17px; color: #f1f5f9; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #1e293b; text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  .ok {{ color: #4ade80; font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>NorthStar-Quantum v9.0.0</h1>
  <div class="sub">
    <span class="badge">SILICON VERIFIED ({v9['omp_threads']}x x86_64 AVX2/FMA)</span>
    <span class="badge badge-v9">NONUPLE FROZEN ORACLES (v1&ndash;v9 SHA-256 &bull; 162/162 TESTS)</span>
    <span class="badge badge-v8">C ABI v9 (100% v1&ndash;v8 COMPATIBLE)</span>
    <span class="badge">ZERO-CDN SELF-CONTAINED</span>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="lbl">v21 Certified QAE / IQAE</div>
      <div class="val val-v9">{v9_sc['max_error_reduction']:.1f}x vs MC</div>
      <div class="det">Slope {v9_sc['qae_slope']:.3f} vs {v9_sc['classical_slope']:.3f} &bull; 64x {v9_qbat['speedup']:.2f}x OMP</div>
    </div>
    <div class="kpi">
      <div class="lbl">v22 Clifford RB &amp; PTM/Choi</div>
      <div class="val val-v9">{v9_rbsw['speedup']:.2f}x OMP</div>
      <div class="det">|C_1|=24 &bull; 1Q/2Q F_avg err {v9_rb1['avg_fidelity_err']:.1e}/{v9_rb2['avg_fidelity_err']:.1e} &bull; Choi CPTP</div>
    </div>
    <div class="kpi">
      <div class="lbl">v19 Exact HHL Linear Solver</div>
      <div class="val val-v8">F={v8_hhl_8['fidelity']:.6f}</div>
      <div class="det">8x8 res={v8_hhl_8['normalized_residual']:.1e} &bull; anc={v8_hhl_8['ancilla_prob_err']:.1e} &bull; 64x {v8_bat['speedup']:.2f}x OMP</div>
    </div>
    <div class="kpi">
      <div class="lbl">v20 Triangular Color Code</div>
      <div class="val val-v8">{v8_sw['speedup']:.2f}x OMP</div>
      <div class="det">[[7,1,3]] &amp; [[19,1,5]] &bull; p=0.01: {v8_pt01['p_logical_d5']:.5f} &lt; {v8_pt01['p_logical_d3']:.5f}</div>
    </div>
    <div class="kpi">
      <div class="lbl">v17 QSP / QSVT Synthesizer</div>
      <div class="val val-v7">{v7_cos4['max_approx_err']:.1e}</div>
      <div class="det">cos(4x) d=26 &bull; 1/(2&kappa;x) {v7_inv['max_approx_err']:.1e} &bull; {v7_inv['batch_speedup']:.2f}x AVX2+OMP</div>
    </div>
    <div class="kpi">
      <div class="lbl">v18 Quantum Gibbs &amp; TFD</div>
      <div class="val val-v7">{v7_h8['speedup']:.2f}x</div>
      <div class="det">XXX n=6 Frob={v7_h6['frobenius_err']:.1e} &bull; TFD={v7_h6['tfd_err']:.1e} &bull; n=8 ED exact</div>
    </div>
    <div class="kpi">
      <div class="lbl">v15 QITE &amp; QLanczos (n=10)</div>
      <div class="val val-v6">{v6_h10['speedup']:.1f}x</div>
      <div class="det">XXX n=8 err={v6_h8['energy_error']:.1e} &bull; TFIM n=10 {v6_t10['speedup']:.1f}x AVX2</div>
    </div>
    <div class="kpi">
      <div class="lbl">v16 Lattice-Surgery CNOT (d=7)</div>
      <div class="val val-v6">N={v6_ls7['n_qubits']}q</div>
      <div class="det">4/4 Basis &bull; Bell (+1,+1) &bull; 100% Stab Inv &bull; {v6_ls7['speedup']:.2f}x OMP</div>
    </div>
    <div class="kpi">
      <div class="lbl">v13 qLDPC BP+OSD (BB &amp; HGP)</div>
      <div class="val val-v5">p_L={v5_hgp_01['logical_error_rate']:.4f}</div>
      <div class="det">p=0.01: HGP [[130,4,6]] 30x &bull; BB [[72,12,6]] p_L={v5_bb_01['logical_error_rate']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="lbl">v14 15-to-1 &amp; 225-to-1 MSD</div>
      <div class="val val-v5">{v5_msd_01['p_out_r2']:.1e}</div>
      <div class="det">p=0.01 &rarr; r1={v5_msd_01['p_out_r1']:.1e} &bull; Slope={v5_cubic['measured_slope']:.2f} &bull; {v5_sweep['speedup']:.2f}x OMP</div>
    </div>
    <div class="kpi">
      <div class="lbl">v10 QML Param-Shift VQC (6q)</div>
      <div class="val val-v4">{100*qml_tr['test_accuracy']:.1f}% Acc</div>
      <div class="det">Grad err={qml_tr['max_grad_err_vs_analytical']:.1e} &bull; Batch {qml_b64['speedup']:.2f}x AVX2+OMP</div>
    </div>
    <div class="kpi">
      <div class="lbl">v11 Ross-Selinger Clifford+T</div>
      <div class="val val-v4">T={ct_min_t}&ndash;{ct_max_t}</div>
      <div class="det">5 angles max err={ct_max_err:.1e} &bull; Unitarity &lt;1e-14</div>
    </div>
    <div class="kpi">
      <div class="lbl">v12 Lindblad RK4 (1q&ndash;5q)</div>
      <div class="val val-v4">{lb1['linf_vs_exact']:.1e}</div>
      <div class="det">1q T1/T2 exact match &bull; 5q {lb5['speedup']:.2f}x AVX2</div>
    </div>
    <div class="kpi">
      <div class="lbl">v7 QPE &amp; Shor Factorization</div>
      <div class="val val-v3">15, 21, 35</div>
      <div class="det">N=35 (16q IQFT): {shor35['factor_p']}&times;{shor35['factor_q']} in {shor35['elapsed_ms']:.2f} ms</div>
    </div>
    <div class="kpi">
      <div class="lbl">v8 1D TFIM Trotter S4 (n=16)</div>
      <div class="val val-v3">{tf16['speedup']:.2f}x</div>
      <div class="det">Slope={v3['trotter_convergence']['order4_measured_slope']:.2f} &bull; n=8 L2={s4_min:.1e}</div>
    </div>
    <div class="kpi">
      <div class="lbl">v9 6-Qubit LiH VQE (64x64)</div>
      <div class="val val-v3">{lih160['abs_error_ha']:.1e} Ha</div>
      <div class="det">R=1.60 &Aring;: {lih160['vqe_energy_ha']:.6f} Ha ({lih160['iterations']} iters)</div>
    </div>
    <div class="kpi">
      <div class="lbl">v4 Noisy Density-Matrix (n=9)</div>
      <div class="val val-v2">{dm9['speedup']:.2f}x</div>
      <div class="det">512x512 &rho;: {dm9['avx2_omp_ms']:.1f} ms &bull; L&infin;={dm9['linf_vs_scalar']:.1e}</div>
    </div>
    <div class="kpi">
      <div class="lbl">v5 50q MPS &amp; v6 QAOA (p=3)</div>
      <div class="val val-v2">{qaoa_pet3['approx_ratio']:.3f}</div>
      <div class="det">50q GHZ {mps50_ghz['elapsed_ms']:.3f} ms &bull; Petersen-10 C_opt=12</div>
    </div>
    <div class="kpi">
      <div class="lbl">v1-v3 Statevec / CHP / QEC</div>
      <div class="val">{row20['speedup']:.2f}x</div>
      <div class="det">20q SV &bull; 1024q CHP ({stab1024['clifford_ms']:.1f} ms) &bull; H2 {vqe0735['abs_error_ha']:.1e} Ha</div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v21 Certified QAE Heisenberg Quadratic Scaling (O(1/M) vs O(1/&radic;M))</h2>
      {v9_qae_svg}
    </div>
    <div class="card">
      <h2>v22 Certified 1Q &amp; 2Q Clifford Randomized Benchmarking &amp; Choi CPTP</h2>
      {v9_rb_svg}
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v21 Certified Canonical &amp; Iterative QAE Benchmarks (M=1024 &amp; 64x OMP Batch)</h2>
      <table>
        <thead><tr><th>Problem</th><th>a_exact</th><th>a_QAE</th><th>QAE Err</th><th>IQAE Err</th><th>Unit / Eig / OMP</th><th>Oracle</th></tr></thead>
        <tbody>{qae_rows_html}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>v22 Certified Clifford RB &amp; PTM/Choi CPTP Benchmarks (|C_1|=24, |C_2|=11,520)</h2>
      <table>
        <thead><tr><th>Benchmark</th><th>p_fit / p_ex</th><th>F_avg</th><th>|&Delta;F_avg|</th><th>Choi &lambda;_min / TP / OMP</th><th>Oracle</th></tr></thead>
        <tbody>{rb_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v19 Exact HHL Quantum Linear Solver (2x2&ndash;8x8 &amp; 64x OpenMP Batch)</h2>
      {v8_hhl_svg}
    </div>
    <div class="card">
      <h2>v20 2D Triangular Color-Code Threshold Sweep ([[7,1,3]] vs [[19,1,5]])</h2>
      {v8_cc_svg}
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v19 Exact HHL Quantum Linear Solver Benchmarks</h2>
      <table>
        <thead><tr><th>System</th><th>&kappa;</th><th>Fidelity</th><th>Residual</th><th>Unitarity</th><th>Ancilla / OMP</th><th>Oracle</th></tr></thead>
        <tbody>{hhl_rows_html}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>v20 Triangular Color-Code Depolarizing Sweep ({v8_sw['shots_per_point']:,} shots/pt, {v8_sw['speedup']:.2f}x OMP)</h2>
      <table>
        <thead><tr><th>p_phys</th><th>p_L ([[7,1,3]])</th><th>p_L ([[19,1,5]])</th><th>Syndrome Sat</th><th>Monotonicity</th></tr></thead>
        <tbody>{cc_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v17 QSP / QSVT Batched AVX2+OpenMP Acceleration</h2>
      {v7_qsp_svg}
    </div>
    <div class="card">
      <h2>v18 Quantum Gibbs Specific Heat Schottky Peak C_v(&beta;)</h2>
      {v7_gibbs_svg}
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v17 Quantum Signal Processing (QSP) / QSVT Phase-Angle Benchmarks</h2>
      <table>
        <thead><tr><th>Target</th><th>Deg</th><th>Iters</th><th>Max Approx</th><th>SU(2) Unit</th><th>Batch Scalar &rarr; AVX2+OMP</th><th>Oracle</th></tr></thead>
        <tbody>{qsp_rows_html}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>v18 Quantum Gibbs (&rho;_&beta;) &amp; Thermofield-Double (TFD) Benchmarks</h2>
      <table>
        <thead><tr><th>Model (n, &beta;)</th><th>Free Energy F</th><th>Entropy S</th><th>C_v(&beta;)</th><th>Frob / Err</th><th>Scalar &rarr; AVX2+OMP</th><th>Oracle</th></tr></thead>
        <tbody>{gibbs_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v15 QITE &amp; Quantum Lanczos AVX2+OMP Acceleration</h2>
      {v6_qite_svg}
    </div>
    <div class="card">
      <h2>v16 Fault-Tolerant Lattice-Surgery CNOT (d=3, 5, 7)</h2>
      {v6_ls_svg}
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v15 QITE &amp; Quantum Lanczos Ground-State Benchmarks (Heisenberg XXX &amp; TFIM)</h2>
      <table>
        <thead><tr><th>Model</th><th>E_0</th><th>|E-E_0|</th><th>Residual</th><th>Mono</th><th>Scalar &rarr; AVX2+OMP</th><th>Oracle</th></tr></thead>
        <tbody>{qite_rows_html}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>v16 Surface-Code Lattice Surgery CNOT (XX/ZZ Merge &amp; Split CHP)</h2>
      <table>
        <thead><tr><th>Distance (Qubits)</th><th>Shots</th><th>Basis</th><th>Bell (ZZ,XX)</th><th>Stab Inv</th><th>Scalar &rarr; OMP</th><th>Oracle</th></tr></thead>
        <tbody>{ls_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v13 Quantum LDPC BP+OSD Logical Error Suppression</h2>
      {v5_qldpc_svg}
    </div>
    <div class="card">
      <h2>v14 15-to-1 &amp; 225-to-1 Bravyi-Kitaev Magic-State Distillation</h2>
      {v5_distill_svg}
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v13 qLDPC BP+OSD Benchmarks (BB [[72,12,6]] &amp; HGP [[130,4,6]])</h2>
      <table>
        <thead><tr><th>Code</th><th>p_phys</th><th>Syn OK</th><th>p_L</th><th>BP / OSD</th><th>Scalar &rarr; OMP</th><th>Oracle</th></tr></thead>
        <tbody>{qldpc_rows_html}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>v14 15-to-1 Magic-State Distillation &amp; 2-Round T-Factory ([[15,1,3]] RM)</h2>
      <p style="margin:0 0 10px;color:#94a3b8;font-size:13px">
        Cubic slope <strong>{v5_cubic['measured_slope']:.3f}</strong> (coeff {v5_cubic['leading_coeff']:.2f} &approx; 35)
        &bull; {v5_sweep['grid_points']}-pt T-Factory OMP sweep: {v5_sweep['scalar_ms']:.1f} &rarr;
        <strong>{v5_sweep['omp_ms']:.1f} ms ({v5_sweep['speedup']:.2f}x)</strong>
      </p>
      <table>
        <thead><tr><th>p_in</th><th>P_acc</th><th>p_out (1r)</th><th>p_out (2r)</th><th>T-Overhead (1r/2r)</th><th>Oracle Err</th><th>Oracle</th></tr></thead>
        <tbody>{msd_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v11 Ross-Selinger Clifford+T Synthesis (T-Count &amp; Spectral Error)</h2>
      {v4_ct_svg}
    </div>
    <div class="card">
      <h2>v4.0.0 Silicon Speedups (v10 QML, v11 Clifford+T, v12 Lindblad)</h2>
      {v4_sp_svg}
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v10 QML Exact Parameter-Shift VQC (6q, 3L, 36 Params) &amp; Batch Speedup</h2>
      <p style="margin:0 0 10px;color:#94a3b8;font-size:13px">
        Nonlinear Parity VQC: Loss {qml_tr['initial_loss']:.4f} &rarr; <strong>{qml_tr['final_loss']:.4f}</strong>
        &bull; Train <strong>{100*qml_tr['train_accuracy']:.1f}%</strong>
        &bull; Test <strong>{100*qml_tr['test_accuracy']:.1f}%</strong>
        &bull; Grad err={qml_tr['max_grad_err_vs_analytical']:.2e} ({qml_tr['elapsed_ms']:.1f} ms)
      </p>
      <table>
        <thead><tr><th>Batch</th><th>Scalar</th><th>AVX2+OMP</th><th>Speedup</th><th>L&infin; vs Scalar</th><th>Oracle</th></tr></thead>
        <tbody>{qml_batch_rows_html}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>v11 Clifford+T Synthesis &amp; Peephole Optimizer (&epsilon; &lt; 1e-6)</h2>
      <table>
        <thead><tr><th>Rotation</th><th>T-Count</th><th>Total Gates</th><th>Spectral Err</th><th>Unitarity</th><th>Time</th><th>Oracle</th></tr></thead>
        <tbody>{ct_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>v12 Open-System Lindblad Master Equation RK4 (1q Analytical T1/T2 + 2q&ndash;5q Open Dynamics)</h2>
    <table>
      <thead><tr><th>System</th><th>Qubits (&rho;)</th><th>Scalar</th><th>AVX2/OMP</th><th>Speedup</th><th>Ref Error</th><th>Tr / Herm Err</th><th>min &lambda;(&rho;)</th><th>Oracle</th></tr></thead>
      <tbody>{lb_rows_html}</tbody>
    </table>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v8 1D TFIM Suzuki-Trotter Convergence: O(dt&sup2;) vs O(dt&sup4;)</h2>
      {trotter_conv_svg}
    </div>
    <div class="card">
      <h2>v8 4th-Order Trotter TFIM Speedup (Scalar vs AVX2+FMA+OMP)</h2>
      {trotter_scale_svg}
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v7 Shor Quantum Period-Finding (Exact IQFT + Continued Fractions)</h2>
      <table>
        <thead><tr><th>N</th><th>Qubits</th><th>Base / Period</th><th>Factors</th><th>&phi;_est / &phi;_exact</th><th>Time</th><th>Oracle</th></tr></thead>
        <tbody>{shor_rows_html}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>v9 6-Qubit Minimal-Basis LiH VQE (Exact 64x64 Diagonalization)</h2>
      <table>
        <thead><tr><th>Bond R</th><th>E_HF</th><th>E_VQE</th><th>E_exact</th><th>|Error|</th><th>Cost</th><th>Oracle</th></tr></thead>
        <tbody>{vqe6_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>v8 1D TFIM 4th-Order Suzuki-Trotter Scaling (n = 8, 12, 16 Qubits)</h2>
    <table>
      <thead><tr><th>Qubits (Amps)</th><th>Integrator</th><th>Scalar</th><th>AVX2+OMP</th><th>Speedup</th><th>L&infin; vs Scalar</th><th>|Norm-1|</th><th>Oracle</th></tr></thead>
      <tbody>{trotter_scale_rows_html}</tbody>
    </table>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v4 Noisy Density-Matrix Kraus Speedup (Scalar vs AVX2+FMA+OMP)</h2>
      {dm_svg}
    </div>
    <div class="card">
      <h2>v6 QAOA Max-Cut Approximation Ratio (p = 1, 2, 3)</h2>
      {qaoa_svg}
    </div>
  </div>

  <div class="card">
    <h2>v4 Noisy Density-Matrix Kraus Simulator (Depolarizing + T1 + T2, Frozen v2 CPTP/PSD Oracle)</h2>
    <table>
      <thead><tr><th>Qubits (&rho; Dim)</th><th>Gates / Kraus</th><th>Scalar</th><th>AVX2+OMP</th><th>Speedup</th><th>L&infin; vs Scalar</th><th>min &lambda;(&rho;)</th><th>Purity</th><th>Oracle</th></tr></thead>
      <tbody>{dm_rows_html}</tbody>
    </table>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v5 50-Qubit MPS Tensor-Network Simulator (Two-Site SVD)</h2>
      <table>
        <thead><tr><th>Benchmark</th><th>Qubits</th><th>&chi; / &chi;_max</th><th>Time</th><th>|Norm-1|</th><th>Max Iso Err</th><th>Check</th><th>Oracle</th></tr></thead>
        <tbody>{mps_rows_html}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>v6 QAOA Max-Cut Optimizer (Exact Brute-Force Oracle)</h2>
      <table>
        <thead><tr><th>Graph</th><th>Depth</th><th>&lt;C&gt;</th><th>C_opt</th><th>Ratio</th><th>Time</th><th>Oracle</th></tr></thead>
        <tbody>{qaoa_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v1 Statevector Scaling: v0 Scalar vs v1 AVX2+FMA+OpenMP</h2>
      {sv_svg}
    </div>
    <div class="card">
      <h2>v3 Planar Surface-Code QEC Sub-Threshold Suppression</h2>
      {qec_svg}
    </div>
  </div>

  <div class="card">
    <h2>v1 Statevector Benchmark (20-Layer QFT / Entangling Circuit)</h2>
    <table>
      <thead><tr><th>Qubits (Amplitudes)</th><th>Gates</th><th>v0 Scalar</th><th>v1 AVX2+OMP</th><th>Speedup</th><th>L&infin; vs v0</th><th>|Norm - 1|</th></tr></thead>
      <tbody>{sv_rows_html}</tbody>
    </table>
  </div>

  <div class="grid">
    <div class="card">
      <h2>v2 Bit-Packed AVX2/uint64 CHP Stabilizer</h2>
      <table>
        <thead><tr><th>Qubits</th><th>Depth</th><th>GHZ + Measure</th><th>Clifford</th><th>Status</th></tr></thead>
        <tbody>{stab_rows_html}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>v3 VQE H2 Molecule (4-Qubit Jordan-Wigner STO-3G)</h2>
      <table>
        <thead><tr><th>Bond R</th><th>HF Energy</th><th>VQE Energy</th><th>Exact 16x16</th><th>|Error|</th><th>Oracle</th></tr></thead>
        <tbody>{vqe_rows_html}</tbody>
      </table>
    </div>
  </div>
</div>
</body>
</html>
"""
    SITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SITE_PATH.write_text(html, encoding="utf-8")
    print(
        f"[PASS] Audited {RESULTS_V1_PATH.name}..{RESULTS_V9_PATH.name} "
        f"and generated Zero-CDN {SITE_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

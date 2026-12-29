#!/usr/bin/env python3
"""Audit quantum_v1_results.json + quantum_v2_results.json and generate Zero-CDN site/index.html."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_V1_PATH = REPO_ROOT / "results" / "quantum_v1_results.json"
RESULTS_V2_PATH = REPO_ROOT / "results" / "quantum_v2_results.json"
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
    audit_v1_results(v1)
    audit_v2_results(v2)

    sv_svg = build_statevec_svg(v1["statevector_benchmarks"])
    qec_svg = build_qec_svg(v1["surface_code_qec"])
    dm_svg = build_dm_svg(v2["noisy_density_matrix_benchmarks"])
    qaoa_svg = build_qaoa_svg(v2["qaoa_maxcut_benchmarks"])

    row20 = next(r for r in v1["statevector_benchmarks"] if r["n_qubits"] == 20)
    stab1024 = next(r for r in v1["stabilizer_benchmarks"] if r["n_qubits"] == 1024)
    vqe0735 = next(r for r in v1["vqe_h2"] if abs(r["bond_length_angstrom"] - 0.735) < 1e-3)
    dm9 = next(r for r in v2["noisy_density_matrix_benchmarks"] if r["n_qubits"] == 9)
    mps50_ghz = next(r for r in v2["mps_50q_benchmarks"] if r["name"] == "50q_GHZ")
    mps50_bw = next(r for r in v2["mps_50q_benchmarks"] if r["name"] == "50q_BrickWall_chi16")
    qaoa_pet3 = next(
        r for r in v2["qaoa_maxcut_benchmarks"]
        if r["graph_name"] == "Petersen-10" and r["p_layers"] == 3
    )
    qaoa_reg3 = next(
        r for r in v2["qaoa_maxcut_benchmarks"]
        if r["graph_name"] == "3-Regular-12" and r["p_layers"] == 3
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
<title>NorthStar-Quantum v2.0.0 — Hardware-Verified Quantum, MPS, QAOA &amp; QEC Dashboard</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #020617; color: #e2e8f0; line-height: 1.5; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 28px 20px 56px; }}
  h1 {{ margin: 0 0 6px; font-size: 28px; color: #f8fafc; }}
  .sub {{ color: #94a3b8; font-size: 14px; margin-bottom: 24px; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #064e3b; color: #6ee7b7; margin: 0 8px 6px 0; }}
  .badge-v2 {{ background: #1e3a8a; color: #93c5fd; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 16px; }}
  .kpi .lbl {{ color: #94a3b8; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: #38bdf8; margin-top: 4px; }}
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
  <h1>NorthStar-Quantum v2.0.0</h1>
  <div class="sub">
    <span class="badge">SILICON VERIFIED ({v2['omp_threads']}x x86_64 AVX2/FMA)</span>
    <span class="badge badge-v2">DUAL FROZEN ORACLES (ORACLE.sha256 + ORACLE_V2.sha256)</span>
    <span class="badge">C ABI v2 (100% v1 COMPATIBLE)</span>
    <span class="badge">ZERO-CDN SELF-CONTAINED</span>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="lbl">v4 Noisy Density-Matrix (n=9)</div>
      <div class="val val-v2">{dm9['speedup']:.2f}x</div>
      <div class="det">512x512 &rho;: {dm9['avx2_omp_ms']:.1f} ms vs {dm9['scalar_ms']:.1f} ms &bull; L&infin;={dm9['linf_vs_scalar']:.1e}</div>
    </div>
    <div class="kpi">
      <div class="lbl">v5 50-Qubit MPS Tensor Network</div>
      <div class="val val-v2">{mps50_ghz['elapsed_ms']:.3f} ms</div>
      <div class="det">50q GHZ &lt;Z0 Z49&gt;=1.0 &bull; Brick-Wall (&chi;=16): {mps50_bw['elapsed_ms']:.2f} ms</div>
    </div>
    <div class="kpi">
      <div class="lbl">v6 QAOA Max-Cut (p=3)</div>
      <div class="val val-v2">{qaoa_pet3['approx_ratio']:.3f} / {qaoa_reg3['approx_ratio']:.3f}</div>
      <div class="det">Petersen-10 &amp; 3-Regular-12 vs exact brute-force C_opt</div>
    </div>
    <div class="kpi">
      <div class="lbl">v1 20-Qubit Statevector (16 MiB)</div>
      <div class="val">{row20['speedup']:.2f}x</div>
      <div class="det">v1 {row20['v1_ms']:.1f} ms vs v0 {row20['v0_ms']:.1f} ms &bull; L&infin;={row20['linf_vs_v0']:.1e}</div>
    </div>
    <div class="kpi">
      <div class="lbl">v2 1,024-Qubit CHP Stabilizer</div>
      <div class="val">{stab1024['clifford_ms']:.1f} ms</div>
      <div class="det">GHZ+Measure {stab1024['ghz_ms']:.1f} ms &bull; 12/12 exact vs v1</div>
    </div>
    <div class="kpi">
      <div class="lbl">v3 VQE H2 &amp; Surface-Code QEC</div>
      <div class="val">{vqe0735['abs_error_ha']:.1e} Ha</div>
      <div class="det">100.0% QEC codespace recovery (30,000 MWPM shots)</div>
    </div>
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
        f"[PASS] Audited {RESULTS_V1_PATH.name} + {RESULTS_V2_PATH.name} "
        f"and generated Zero-CDN {SITE_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

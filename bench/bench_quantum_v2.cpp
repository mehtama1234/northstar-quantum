#include "oracle/quantum_oracle.hpp"
#include "oracle/quantum_v2_oracle.hpp"
#include "solvers/v4_noisy_density_matrix.hpp"
#include "solvers/v5_mps_50qubit.hpp"
#include "solvers/v6_qaoa_maxcut.hpp"

#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace ns_quantum;

namespace {

struct DmBenchRow {
    int n_qubits = 0;
    size_t dim = 0;
    int layers = 0;
    int gates = 0;
    int kraus_ops = 0;
    double scalar_ms = 0.0;
    double avx2_omp_ms = 0.0;
    double speedup = 0.0;
    double linf_vs_scalar = 0.0;
    double trace_error = 0.0;
    double hermiticity_error = 0.0;
    double min_eigenvalue = 0.0;
    double purity = 0.0;
    bool oracle_passed = false;
};

struct MpsBenchRow {
    std::string name;
    int n_qubits = 0;
    int layers = 0;
    size_t chi_max = 0;
    size_t max_bond_dim = 0;
    double elapsed_ms = 0.0;
    double norm_error = 0.0;
    double max_isometry_error = 0.0;
    double zz_0_last = 0.0;
    double dense_linf_error = 0.0;
    bool dense_checked = false;
    bool oracle_passed = false;
};

struct QaoaBenchRow {
    std::string graph_name;
    int n_nodes = 0;
    int n_edges = 0;
    int p_layers = 0;
    double expected_cut = 0.0;
    double exact_c_opt = 0.0;
    double approx_ratio = 0.0;
    double norm_error = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

// Apply a realistic noisy entangling circuit (1Q/2Q gates + Depol/T1/T2 Kraus)
template <typename DmSim>
void run_noisy_circuit(DmSim& dm, int n, int layers, int& out_gates, int& out_kraus) {
    out_gates = 0;
    out_kraus = 0;
    for (int l = 0; l < layers; ++l) {
        for (int q = 0; q < n; ++q) {
            dm.apply_gate(oracle::GateOp::h(q));
            dm.apply_gate(oracle::GateOp::ry(q, 0.17 * static_cast<double>(q + l + 1)));
            dm.apply_gate(oracle::GateOp::rz(q, 0.11 * static_cast<double>(q + 1)));
            out_gates += 3;
        }
        const int parity = l & 1;
        for (int q = parity; q + 1 < n; q += 2) {
            if ((l + q) & 1) {
                dm.apply_gate(oracle::GateOp::cnot(q, q + 1));
            } else {
                dm.apply_gate(oracle::GateOp::cz(q, q + 1));
            }
            ++out_gates;
        }
        for (int q = 0; q < n; ++q) {
            const int ch = (l + q) % 3;
            if (ch == 0) dm.apply_depolarizing(q, 0.015);
            else if (ch == 1) dm.apply_amplitude_damping(q, 0.02);
            else dm.apply_phase_damping(q, 0.025);
            ++out_kraus;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    std::string out_json = "results/quantum_v2_results.json";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke") {
            smoke = true;
        } else if (arg == "--out" && i + 1 < argc) {
            out_json = argv[++i];
        }
    }

    const int omp_threads = omp_get_max_threads();
    std::cout << "=== NorthStar-Quantum v2.0.0 Silicon Benchmark ("
              << (smoke ? "SMOKE" : "FULL") << ", OpenMP threads=" << omp_threads << ") ===\n\n";

    bool all_ok = true;

    // Warm up OpenMP thread pool
    {
        v4::Avx2OmpDensityMatrix warm(6);
        int g = 0, k = 0;
        run_noisy_circuit(warm, 6, 1, g, k);
    }

    // ------------------------------------------------------------------------
    // 1. v4 Noisy Density-Matrix Kraus Benchmark (n = 6, 8, 9)
    // ------------------------------------------------------------------------
    const std::vector<int> dm_sizes = smoke ? std::vector<int>{4, 6} : std::vector<int>{6, 8, 9};
    const int dm_layers = smoke ? 2 : 3;
    std::vector<DmBenchRow> dm_rows;

    std::cout << "[1/3] v4 Noisy Density-Matrix Kraus Simulator (Scalar vs AVX2+FMA+OMP)\n";
    for (int n : dm_sizes) {
        int gates = 0, kraus_ops = 0;

        const auto t0 = std::chrono::steady_clock::now();
        v4::ScalarDensityMatrix dm_sc(n);
        run_noisy_circuit(dm_sc, n, dm_layers, gates, kraus_ops);
        const auto t1 = std::chrono::steady_clock::now();

        const auto t2 = std::chrono::steady_clock::now();
        v4::Avx2OmpDensityMatrix dm_opt(n);
        run_noisy_circuit(dm_opt, n, dm_layers, gates, kraus_ops);
        const auto t3 = std::chrono::steady_clock::now();

        const double scalar_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double avx2_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        const double speedup = scalar_ms / std::max(avx2_ms, 1e-9);

        std::vector<double> sc_re, sc_im;
        dm_sc.export_soa(sc_re, sc_im);
        double linf = 0.0;
        const size_t elems = dm_opt.dim() * dm_opt.dim();
        for (size_t i = 0; i < elems; ++i) {
            linf = std::max(linf, std::hypot(dm_opt.re()[i] - sc_re[i], dm_opt.im()[i] - sc_im[i]));
        }

        // Full frozen v2 CPTP + PSD + trace + Hermiticity oracle check
        const auto vr = oracle_v2::verify_density_matrix(dm_opt.re(), dm_opt.im(), dm_opt.dim(), nullptr);
        const bool ok = vr.passed && (linf < 1e-12) && (!smoke && n == 9 ? speedup >= 4.0 : true);
        if (!ok) all_ok = false;

        DmBenchRow row;
        row.n_qubits = n;
        row.dim = dm_opt.dim();
        row.layers = dm_layers;
        row.gates = gates;
        row.kraus_ops = kraus_ops;
        row.scalar_ms = scalar_ms;
        row.avx2_omp_ms = avx2_ms;
        row.speedup = speedup;
        row.linf_vs_scalar = linf;
        row.trace_error = vr.trace_error;
        row.hermiticity_error = vr.hermiticity_error;
        row.min_eigenvalue = vr.min_eigenvalue;
        row.purity = vr.purity;
        row.oracle_passed = vr.passed && (linf < 1e-12);
        dm_rows.push_back(row);

        std::cout << "  n=" << n << " (" << row.dim << "x" << row.dim << " rho): "
                  << "scalar=" << std::fixed << std::setprecision(2) << scalar_ms << " ms, "
                  << "avx2+omp=" << avx2_ms << " ms, "
                  << "speedup=" << speedup << "x, "
                  << "linf=" << std::scientific << std::setprecision(2) << linf << ", "
                  << "min_eig=" << vr.min_eigenvalue << ", "
                  << "purity=" << std::fixed << std::setprecision(4) << vr.purity
                  << " [" << (ok ? "PASS" : "FAIL") << "]\n";
    }

    // ------------------------------------------------------------------------
    // 2. v5 50-Qubit MPS Tensor-Network Simulator
    // ------------------------------------------------------------------------
    std::cout << "\n[2/3] v5 50-Qubit MPS Tensor-Network Simulator (Two-Site SVD)\n";
    std::vector<MpsBenchRow> mps_rows;

    // 2a. 50-qubit GHZ (chi = 2)
    {
        const auto t0 = std::chrono::steady_clock::now();
        v5::MpsSimulator mps(50, 16);
        mps.apply_gate(oracle::GateOp::h(0));
        for (int q = 0; q < 49; ++q) mps.apply_cnot(q, q + 1);
        mps.canonicalize_left();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto vr = oracle_v2::verify_mps(mps.sites(), nullptr, true, 1e-11);
        const double zz = oracle_v2::mps_expectation_zz(mps.sites(), 0, 49);
        const bool ok = vr.passed && vr.norm_error < 1e-12 && std::abs(zz - 1.0) < 1e-12 && mps.max_bond_dim() == 2;
        if (!ok) all_ok = false;

        mps_rows.push_back({"50q_GHZ", 50, 1, 16, mps.max_bond_dim(), ms, vr.norm_error,
                            vr.max_left_isometry_error, zz, 0.0, false, ok});
        std::cout << "  50q GHZ (chi=" << mps.max_bond_dim() << "): "
                  << std::fixed << std::setprecision(3) << ms << " ms, "
                  << "<Z0 Z49>=" << std::setprecision(12) << zz << ", "
                  << "norm_err=" << std::scientific << std::setprecision(2) << vr.norm_error << ", "
                  << "iso_err=" << vr.max_left_isometry_error
                  << " [" << (ok ? "PASS" : "FAIL") << "]\n";
    }

    // 2b. 50-qubit 1D brick-wall entangling circuit (chi_max = 16)
    {
        const int bw_layers = smoke ? 2 : 6;
        const auto t0 = std::chrono::steady_clock::now();
        v5::MpsSimulator mps(50, 16);
        for (int l = 0; l < bw_layers; ++l) {
            for (int q = 0; q < 50; ++q) {
                mps.apply_gate(oracle::GateOp::ry(q, 0.23 * static_cast<double>((q + l) % 7 + 1)));
                mps.apply_gate(oracle::GateOp::rz(q, 0.17 * static_cast<double>((q * 3 + l) % 5 + 1)));
            }
            const int start = l & 1;
            for (int q = start; q + 1 < 50; q += 2) {
                if ((q + l) & 1) mps.apply_cnot(q, q + 1);
                else mps.apply_cz(q, q + 1);
            }
        }
        mps.canonicalize_left();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto vr = oracle_v2::verify_mps(mps.sites(), nullptr, true, 1e-11);
        const double zz = oracle_v2::mps_expectation_zz(mps.sites(), 0, 49);
        const bool ok = vr.passed && vr.norm_error < 1e-12 && vr.max_left_isometry_error < 1e-11;
        if (!ok) all_ok = false;

        mps_rows.push_back({"50q_BrickWall_chi16", 50, bw_layers, 16, mps.max_bond_dim(), ms,
                            vr.norm_error, vr.max_left_isometry_error, zz, 0.0, false, ok});
        std::cout << "  50q Brick-Wall (" << bw_layers << " layers, chi=" << mps.max_bond_dim() << "/16): "
                  << std::fixed << std::setprecision(2) << ms << " ms, "
                  << "norm_err=" << std::scientific << std::setprecision(2) << vr.norm_error << ", "
                  << "iso_err=" << vr.max_left_isometry_error
                  << " [" << (ok ? "PASS" : "FAIL") << "]\n";
    }

    // 2c. n = 12 dense statevector cross-check (< 1e-11)
    {
        constexpr int n = 12;
        const auto t0 = std::chrono::steady_clock::now();
        v5::MpsSimulator mps(n, 64);
        oracle::OracleStatevector dense(n);
        std::vector<oracle::GateOp> circ;
        for (int q = 0; q < n; ++q) {
            circ.push_back(oracle::GateOp::h(q));
            circ.push_back(oracle::GateOp::ry(q, 0.19 * static_cast<double>(q + 1)));
            circ.push_back(oracle::GateOp::rz(q, 0.11 * static_cast<double>(q + 1)));
        }
        for (int q = 0; q + 1 < n; q += 2) circ.push_back(oracle::GateOp::cnot(q, q + 1));
        for (int q = 1; q + 1 < n; q += 2) circ.push_back(oracle::GateOp::cz(q, q + 1));
        for (int q = 0; q < n; ++q) circ.push_back(oracle::GateOp::rx(q, 0.29 * static_cast<double>(q + 1)));
        for (int q = 0; q + 1 < n; q += 2) circ.push_back(oracle::GateOp::cp(q, q + 1, 0.55));
        for (const auto& g : circ) {
            mps.apply_gate(g);
            dense.apply_gate(g);
        }
        mps.canonicalize_left();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto vr = oracle_v2::verify_mps(mps.sites(), &dense, true, 1e-11);
        const bool ok = vr.passed && vr.dense_linf_error < 1e-11;
        if (!ok) all_ok = false;

        mps_rows.push_back({"12q_DenseCrossCheck", 12, 3, 64, mps.max_bond_dim(), ms,
                            vr.norm_error, vr.max_left_isometry_error, 0.0, vr.dense_linf_error,
                            true, ok});
        std::cout << "  12q Dense Cross-Check (chi=" << mps.max_bond_dim() << "): "
                  << std::fixed << std::setprecision(2) << ms << " ms, "
                  << "dense_linf=" << std::scientific << std::setprecision(2) << vr.dense_linf_error
                  << " [" << (ok ? "PASS" : "FAIL") << "]\n";
    }

    // ------------------------------------------------------------------------
    // 3. v6 QAOA Max-Cut Benchmark (p = 1, 2, 3)
    // ------------------------------------------------------------------------
    std::cout << "\n[3/3] v6 QAOA Max-Cut Optimizer (Petersen-10 & 3-Regular-12)\n";
    std::vector<QaoaBenchRow> qaoa_rows;
    const std::vector<std::pair<std::string, oracle_v2::MaxCutGraph>> graphs =
        smoke ? std::vector<std::pair<std::string, oracle_v2::MaxCutGraph>>{
                    {"Petersen-10", oracle_v2::petersen_graph_10()}}
              : std::vector<std::pair<std::string, oracle_v2::MaxCutGraph>>{
                    {"Petersen-10", oracle_v2::petersen_graph_10()},
                    {"3-Regular-12", oracle_v2::regular3_graph_12()}};
    const int max_p = smoke ? 2 : 3;

    for (const auto& [gname, graph] : graphs) {
        for (int p = 1; p <= max_p; ++p) {
            const auto res = v6::run_qaoa_maxcut(graph, p);
            const bool ratio_ok = (p == 3) ? (res.approx_ratio >= 0.85) : (res.approx_ratio >= 0.70);
            const bool ok = res.oracle_passed && ratio_ok;
            if (!ok) all_ok = false;

            qaoa_rows.push_back({gname, res.n_nodes, res.n_edges, p, res.expected_cut,
                                 res.exact_c_opt, res.approx_ratio, res.norm_error,
                                 res.elapsed_ms, res.oracle_passed});
            std::cout << "  " << gname << " (p=" << p << "): "
                      << "<C>=" << std::fixed << std::setprecision(4) << res.expected_cut
                      << " / " << std::setprecision(1) << res.exact_c_opt
                      << " (ratio=" << std::setprecision(4) << res.approx_ratio << "), "
                      << std::setprecision(2) << res.elapsed_ms << " ms"
                      << " [" << (ok ? "PASS" : "FAIL") << "]\n";
        }
    }

    // Write JSON (full mode only, unless --out explicitly given)
    if (!smoke) {
        std::ofstream ofs(out_json);
        if (!ofs) {
            std::cerr << "[FAIL] Could not open " << out_json << " for writing\n";
            return 1;
        }
        ofs << "{\n";
        ofs << "  \"version\": \"2.0.0\",\n";
        ofs << "  \"measured_on_silicon\": true,\n";
        ofs << "  \"gpu_measured\": false,\n";
        ofs << "  \"omp_threads\": " << omp_threads << ",\n";
        ofs << "  \"all_gates_passed\": " << (all_ok ? "true" : "false") << ",\n";

        ofs << "  \"noisy_density_matrix_benchmarks\": [\n";
        for (size_t i = 0; i < dm_rows.size(); ++i) {
            const auto& r = dm_rows[i];
            ofs << "    {\"n_qubits\": " << r.n_qubits
                << ", \"dim\": " << r.dim
                << ", \"layers\": " << r.layers
                << ", \"gates\": " << r.gates
                << ", \"kraus_ops\": " << r.kraus_ops
                << ", \"scalar_ms\": " << std::fixed << std::setprecision(3) << r.scalar_ms
                << ", \"avx2_omp_ms\": " << r.avx2_omp_ms
                << ", \"speedup\": " << r.speedup
                << ", \"linf_vs_scalar\": " << std::scientific << std::setprecision(3) << r.linf_vs_scalar
                << ", \"trace_error\": " << r.trace_error
                << ", \"hermiticity_error\": " << r.hermiticity_error
                << ", \"min_eigenvalue\": " << r.min_eigenvalue
                << ", \"purity\": " << std::fixed << std::setprecision(6) << r.purity
                << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
                << (i + 1 < dm_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";

        ofs << "  \"mps_50q_benchmarks\": [\n";
        for (size_t i = 0; i < mps_rows.size(); ++i) {
            const auto& r = mps_rows[i];
            ofs << "    {\"name\": \"" << r.name << "\""
                << ", \"n_qubits\": " << r.n_qubits
                << ", \"layers\": " << r.layers
                << ", \"chi_max\": " << r.chi_max
                << ", \"max_bond_dim\": " << r.max_bond_dim
                << ", \"elapsed_ms\": " << std::fixed << std::setprecision(3) << r.elapsed_ms
                << ", \"norm_error\": " << std::scientific << std::setprecision(3) << r.norm_error
                << ", \"max_isometry_error\": " << r.max_isometry_error
                << ", \"zz_0_last\": " << std::fixed << std::setprecision(12) << r.zz_0_last
                << ", \"dense_linf_error\": " << std::scientific << std::setprecision(3) << r.dense_linf_error
                << ", \"dense_checked\": " << (r.dense_checked ? "true" : "false")
                << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
                << (i + 1 < mps_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";

        ofs << "  \"qaoa_maxcut_benchmarks\": [\n";
        for (size_t i = 0; i < qaoa_rows.size(); ++i) {
            const auto& r = qaoa_rows[i];
            ofs << "    {\"graph_name\": \"" << r.graph_name << "\""
                << ", \"n_nodes\": " << r.n_nodes
                << ", \"n_edges\": " << r.n_edges
                << ", \"p_layers\": " << r.p_layers
                << ", \"expected_cut\": " << std::fixed << std::setprecision(6) << r.expected_cut
                << ", \"exact_c_opt\": " << std::setprecision(1) << r.exact_c_opt
                << ", \"approx_ratio\": " << std::setprecision(6) << r.approx_ratio
                << ", \"norm_error\": " << std::scientific << std::setprecision(3) << r.norm_error
                << ", \"elapsed_ms\": " << std::fixed << std::setprecision(3) << r.elapsed_ms
                << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
                << (i + 1 < qaoa_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n";
        ofs << "}\n";
        std::cout << "\nWrote " << out_json << "\n";
    }

    std::cout << "\nNorthStar-Quantum v2.0.0 Benchmark: " << (all_ok ? "ALL PASSED" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}

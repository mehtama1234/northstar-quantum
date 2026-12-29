// ============================================================================
// NorthStar-Quantum v4.0.0 — Silicon Benchmark Suite (v10, v11, v12)
// ============================================================================
// Emits hardware-measured JSON (measured_on_silicon: true, gpu_measured: false)
// verified against the frozen v4 FP64 oracle.
// Supports:
//   --out <path>   Write JSON report (default: results/quantum_v4_results.json)
//   --smoke        Fast sanitizer smoke mode (for ASan + UBSan)
// ============================================================================

#include "oracle/quantum_v4_oracle.hpp"
#include "solvers/v10_qml_param_shift.hpp"
#include "solvers/v11_clifford_t_synth.hpp"
#include "solvers/v12_lindblad_rk4.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

double elapsed_ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

} // namespace

int main(int argc, char** argv) {
    using namespace ns_quantum;

    std::string out_path = "results/quantum_v4_results.json";
    bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--smoke") == 0) {
            smoke = true;
        }
    }

    const int omp_threads = omp_get_max_threads();
    bool all_passed = true;

    // ------------------------------------------------------------------------
    // 1. v10 QML Parameter-Shift Exact Gradient & VQC Benchmarks
    // ------------------------------------------------------------------------
    const int qml_epochs = smoke ? 6 : 35;
    const int qml_n_train = smoke ? 16 : 64;
    const int qml_n_test = smoke ? 16 : 64;
    const auto qml_train = v10::run_qml_param_shift_classifier(
        3, qml_n_train, qml_n_test, qml_epochs, 42ULL);
    if (!smoke && !qml_train.oracle_passed) all_passed = false;
    if (smoke && qml_train.max_grad_err_vs_analytical >= 1e-12) all_passed = false;

    std::printf("[v10 QML VQC] train=%.1f%% test=%.1f%% loss=%.4f grad_err=%.2e (%.1f ms) %s\n",
                100.0 * qml_train.train_accuracy, 100.0 * qml_train.test_accuracy,
                qml_train.final_loss, qml_train.max_grad_err_vs_analytical,
                qml_train.elapsed_ms,
                (qml_train.max_grad_err_vs_analytical < 1e-12 ? "PASS" : "FAIL"));

    struct QmlBatchRow {
        int batch_size;
        double scalar_ms;
        double avx2_omp_ms;
        double speedup;
        double linf_vs_scalar;
        bool oracle_passed;
    };
    std::vector<QmlBatchRow> qml_batch_rows;
    const std::vector<int> batch_sizes = smoke ? std::vector<int>{8} : std::vector<int>{64, 128};
    for (int bs : batch_sizes) {
        const auto ds = v10::make_nonlinear_parity_dataset(bs, 777ULL);
        std::vector<double> g_sc, g_avx;

        const auto ts0 = std::chrono::steady_clock::now();
        v10::eval_batch_loss_and_grad_scalar(3, ds, qml_train.trained_params, g_sc);
        const double sc_ms = elapsed_ms_since(ts0);

        const auto ta0 = std::chrono::steady_clock::now();
        v10::eval_batch_loss_and_grad_avx2_omp(3, ds, qml_train.trained_params, g_avx);
        const double avx_ms = elapsed_ms_since(ta0);

        double max_diff = 0.0;
        for (std::size_t k = 0; k < g_sc.size(); ++k) {
            max_diff = std::max(max_diff, std::abs(g_sc[k] - g_avx[k]));
        }
        const bool ok = (max_diff < 1e-12);
        if (!ok) all_passed = false;
        const double sp = (avx_ms > 1e-9) ? (sc_ms / avx_ms) : 1.0;
        qml_batch_rows.push_back({bs, sc_ms, avx_ms, sp, max_diff, ok});
        std::printf("[v10 Batch N=%d] scalar=%.2f ms avx2+omp=%.2f ms speedup=%.2fx linf=%.2e %s\n",
                    bs, sc_ms, avx_ms, sp, max_diff, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // 2. v11 Clifford+T Fault-Tolerant Synthesis Benchmarks
    // ------------------------------------------------------------------------
    struct AngleSpec {
        const char* label;
        double theta;
    };
    const std::vector<AngleSpec> canon_angles = {
        {"pi/7", oracle_v4::kPi / 7.0},
        {"pi/12", oracle_v4::kPi / 12.0},
        {"1.0", 1.0},
        {"sqrt(2)", std::sqrt(2.0)},
        {"0.123456", 0.123456}
    };

    std::vector<std::pair<std::string, v11::SynthResult>> ct_rows;
    const std::size_t n_canon = smoke ? 2 : canon_angles.size();
    for (std::size_t i = 0; i < n_canon; ++i) {
        const auto sr = v11::synthesize_rz(canon_angles[i].theta, 1e-6);
        if (!sr.oracle_passed) all_passed = false;
        ct_rows.push_back({canon_angles[i].label, sr});
        std::printf("[v11 Rz(%s)] T=%d->%d gates=%d->%d spec_err=%.2e unit_err=%.2e (%.2f ms) %s\n",
                    canon_angles[i].label, sr.raw_t_count, sr.opt_t_count,
                    sr.raw_total_gates, sr.opt_total_gates, sr.spectral_err,
                    sr.unitarity_err, sr.elapsed_ms, sr.oracle_passed ? "PASS" : "FAIL");
    }

    // Batch synthesis throughput (scalar vs OpenMP)
    const int n_batch_angles = smoke ? 4 : 24;
    std::vector<double> batch_angles;
    batch_angles.reserve(static_cast<std::size_t>(n_batch_angles));
    for (int i = 0; i < n_batch_angles; ++i) {
        batch_angles.push_back(0.11 + 0.23 * static_cast<double>(i));
    }
    const auto tct_s0 = std::chrono::steady_clock::now();
    const auto ct_sc = v11::synthesize_batch_scalar(batch_angles, 1e-6);
    const double ct_sc_ms = elapsed_ms_since(tct_s0);

    const auto tct_o0 = std::chrono::steady_clock::now();
    const auto ct_omp = v11::synthesize_batch_omp(batch_angles, 1e-6);
    const double ct_omp_ms = elapsed_ms_since(tct_o0);

    bool ct_batch_ok = true;
    int ct_batch_t_sum = 0;
    for (const auto& r : ct_omp) {
        if (!r.oracle_passed) ct_batch_ok = false;
        ct_batch_t_sum += r.opt_t_count;
    }
    if (!ct_batch_ok) all_passed = false;
    const double ct_speedup = (ct_omp_ms > 1e-9) ? (ct_sc_ms / ct_omp_ms) : 1.0;
    const double ct_avg_t = static_cast<double>(ct_batch_t_sum) / static_cast<double>(n_batch_angles);
    std::printf("[v11 Batch %d angles] scalar=%.2f ms omp=%.2f ms speedup=%.2fx avg_T=%.1f %s\n",
                n_batch_angles, ct_sc_ms, ct_omp_ms, ct_speedup, ct_avg_t,
                ct_batch_ok ? "PASS" : "FAIL");

    // ------------------------------------------------------------------------
    // 3. v12 Open-System Lindblad Master Equation RK4 Benchmarks
    // ------------------------------------------------------------------------
    std::vector<v12::LindbladRunResult> lb_rows;
    lb_rows.push_back(v12::run_lindblad_t1_t2_1q(1.2, 0.35, 0.25, 2.0, 400));
    lb_rows.push_back(v12::run_lindblad_multiqubit(
        "2q_Bell_Decoherence", 2, 0.8, 0.0, 0.3, 0.15, 0.20, 1.0, smoke ? 50 : 200, true));
    lb_rows.push_back(v12::run_lindblad_multiqubit(
        "3q_GHZ_Dephasing", 3, 0.0, 0.0, 0.0, 0.0, 0.25, 1.2, smoke ? 60 : 240, true));
    lb_rows.push_back(v12::run_lindblad_multiqubit(
        "4q_Damped_Rabi", 4, 0.5, 0.9, 0.4, 0.12, 0.10, 0.8, smoke ? 30 : 200, false));
    if (!smoke) {
        lb_rows.push_back(v12::run_lindblad_multiqubit(
            "5q_Open_SpinChain", 5, 0.5, 0.8, 0.35, 0.10, 0.08, 0.5, 120, false));
    }

    for (const auto& r : lb_rows) {
        if (!r.oracle_passed) all_passed = false;
        std::printf("[v12 %s (%dq, %zux%zu)] sc=%.2f ms avx=%.2f ms sp=%.2fx tr=%.2e herm=%.2e min_eig=%.2e %s\n",
                    r.name.c_str(), r.n_qubits, r.dim, r.dim, r.scalar_ms, r.avx2_omp_ms,
                    r.speedup, r.trace_err, r.hermiticity_err, r.min_eigenvalue,
                    r.oracle_passed ? "PASS" : "FAIL");
    }

    if (smoke) {
        std::printf("\nNorthStar-Quantum v4.0.0 Smoke Benchmark: %s\n",
                    all_passed ? "ALL PASSED" : "FAILED");
        return all_passed ? 0 : 1;
    }

    // ------------------------------------------------------------------------
    // Emit JSON report
    // ------------------------------------------------------------------------
    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "Failed to open output path: " << out_path << "\n";
        return 1;
    }

    ofs << "{\n";
    ofs << "  \"version\": \"4.0.0\",\n";
    ofs << "  \"measured_on_silicon\": true,\n";
    ofs << "  \"gpu_measured\": false,\n";
    ofs << "  \"omp_threads\": " << omp_threads << ",\n";
    ofs << "  \"all_gates_passed\": " << (all_passed ? "true" : "false") << ",\n";

    ofs << "  \"qml_vqc_training\": {\n";
    ofs << std::fixed << std::setprecision(6);
    ofs << "    \"n_qubits\": " << qml_train.n_qubits << ",\n";
    ofs << "    \"n_layers\": " << qml_train.n_layers << ",\n";
    ofs << "    \"n_params\": " << qml_train.n_params << ",\n";
    ofs << "    \"n_train\": " << qml_train.n_train << ",\n";
    ofs << "    \"n_test\": " << qml_train.n_test << ",\n";
    ofs << "    \"epochs\": " << qml_train.epochs << ",\n";
    ofs << "    \"initial_loss\": " << qml_train.initial_loss << ",\n";
    ofs << "    \"final_loss\": " << qml_train.final_loss << ",\n";
    ofs << "    \"train_accuracy\": " << qml_train.train_accuracy << ",\n";
    ofs << "    \"test_accuracy\": " << qml_train.test_accuracy << ",\n";
    ofs << std::scientific << std::setprecision(3);
    ofs << "    \"max_grad_err_vs_analytical\": " << qml_train.max_grad_err_vs_analytical << ",\n";
    ofs << "    \"max_grad_err_vs_param_shift\": " << qml_train.max_grad_err_vs_param_shift << ",\n";
    ofs << "    \"max_grad_err_vs_fd4\": " << qml_train.max_grad_err_vs_fd4 << ",\n";
    ofs << std::fixed << std::setprecision(3);
    ofs << "    \"elapsed_ms\": " << qml_train.elapsed_ms << ",\n";
    ofs << "    \"oracle_passed\": " << (qml_train.oracle_passed ? "true" : "false") << "\n";
    ofs << "  },\n";

    ofs << "  \"qml_batch_speedup_benchmarks\": [\n";
    for (std::size_t i = 0; i < qml_batch_rows.size(); ++i) {
        const auto& r = qml_batch_rows[i];
        ofs << "    {\"batch_size\": " << r.batch_size
            << ", \"scalar_ms\": " << std::fixed << std::setprecision(3) << r.scalar_ms
            << ", \"avx2_omp_ms\": " << r.avx2_omp_ms
            << ", \"speedup\": " << r.speedup
            << ", \"linf_vs_scalar\": " << std::scientific << std::setprecision(3) << r.linf_vs_scalar
            << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
            << (i + 1 < qml_batch_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    ofs << "  \"clifford_t_benchmarks\": [\n";
    for (std::size_t i = 0; i < ct_rows.size(); ++i) {
        const auto& [lbl, r] = ct_rows[i];
        ofs << "    {\"label\": \"" << lbl << "\""
            << ", \"target_theta\": " << std::fixed << std::setprecision(8) << r.target_theta
            << ", \"raw_t_count\": " << r.raw_t_count
            << ", \"opt_t_count\": " << r.opt_t_count
            << ", \"raw_total_gates\": " << r.raw_total_gates
            << ", \"opt_total_gates\": " << r.opt_total_gates
            << ", \"spectral_err\": " << std::scientific << std::setprecision(3) << r.spectral_err
            << ", \"unitarity_err\": " << r.unitarity_err
            << ", \"elapsed_ms\": " << std::fixed << std::setprecision(3) << r.elapsed_ms
            << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
            << (i + 1 < ct_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    ofs << "  \"clifford_t_batch_throughput\": {\n";
    ofs << "    \"n_angles\": " << n_batch_angles << ",\n";
    ofs << std::fixed << std::setprecision(3);
    ofs << "    \"scalar_ms\": " << ct_sc_ms << ",\n";
    ofs << "    \"omp_ms\": " << ct_omp_ms << ",\n";
    ofs << "    \"speedup\": " << ct_speedup << ",\n";
    ofs << "    \"avg_t_count\": " << std::setprecision(2) << ct_avg_t << ",\n";
    ofs << "    \"angles_per_sec_omp\": " << std::setprecision(1) << (1000.0 * n_batch_angles / std::max(ct_omp_ms, 1e-6)) << ",\n";
    ofs << "    \"all_passed\": " << (ct_batch_ok ? "true" : "false") << "\n";
    ofs << "  },\n";

    ofs << "  \"lindblad_rk4_benchmarks\": [\n";
    for (std::size_t i = 0; i < lb_rows.size(); ++i) {
        const auto& r = lb_rows[i];
        ofs << "    {\"name\": \"" << r.name << "\""
            << ", \"n_qubits\": " << r.n_qubits
            << ", \"dim\": " << r.dim
            << ", \"total_time\": " << std::fixed << std::setprecision(3) << r.total_time
            << ", \"steps\": " << r.steps
            << ", \"scalar_ms\": " << r.scalar_ms
            << ", \"avx2_omp_ms\": " << r.avx2_omp_ms
            << ", \"speedup\": " << r.speedup
            << ", \"linf_vs_scalar\": " << std::scientific << std::setprecision(3) << r.linf_vs_scalar
            << ", \"linf_vs_exact\": " << r.linf_vs_exact
            << ", \"trace_err\": " << r.trace_err
            << ", \"hermiticity_err\": " << r.hermiticity_err
            << ", \"min_eigenvalue\": " << r.min_eigenvalue
            << ", \"purity\": " << std::fixed << std::setprecision(6) << r.purity
            << ", \"target_fidelity\": " << r.target_fidelity
            << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
            << (i + 1 < lb_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";

    std::printf("\nWrote %s (all_gates_passed=%s)\n", out_path.c_str(), all_passed ? "true" : "false");
    return all_passed ? 0 : 1;
}

// ============================================================================
// NorthStar-Quantum v7.0.0 — Silicon Benchmark Suite (v17 QSP/QSVT, v18 Gibbs/TFD)
// ============================================================================
// Emits hardware-measured JSON (measured_on_silicon: true, gpu_measured: false)
// verified against the frozen v7 FP64 oracle.
// Supports:
//   --out <path>   Write JSON report (default: results/quantum_v7_results.json)
//   --smoke        Fast sanitizer smoke mode (for ASan + UBSan)
// ============================================================================

#include "oracle/quantum_v7_oracle.hpp"
#include "solvers/v17_qsp_qsvt.hpp"
#include "solvers/v18_quantum_gibbs_tfd.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace ns_quantum;

    std::string out_path = "results/quantum_v7_results.json";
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
    // 1. v17 QSP / QSVT Phase-Angle Synthesis & Batched AVX2+OMP Benchmarks
    // ------------------------------------------------------------------------
    struct QspBenchSpec {
        oracle_v7::QspTarget target;
        double param;
        int degree;
        double max_allowed_err;
    };

    const std::vector<QspBenchSpec> qsp_specs = {
        {oracle_v7::QspTarget::JacobiAngerCos, 2.0, 20, 1e-6},
        {oracle_v7::QspTarget::JacobiAngerCos, 4.0, 26, 1e-6},
        {oracle_v7::QspTarget::MatrixInversion, 3.0, 45, 1e-6},
        {oracle_v7::QspTarget::SignFilter, 6.0, 31, 1e-4},
    };

    struct QspBenchRow {
        std::string task_name;
        double param;
        int degree;
        int iterations;
        double max_approx_err;
        double max_unitarity_err;
        double max_pq_err;
        double max_parity_err;
        double synth_ms;
        int batch_points;
        double batch_scalar_ms;
        double batch_avx2_omp_ms;
        double batch_speedup;
        double diff_scalar_avx2;
        bool oracle_passed;
    };
    std::vector<QspBenchRow> qsp_rows;

    const int batch_pts = smoke ? 2048 : 262144;
    const int batch_reps = smoke ? 1 : 3;

    for (const auto& qs : qsp_specs) {
        const auto syn = v17::synthesize_qsp_phases(
            qs.target, qs.param, qs.degree, qs.max_allowed_err);
        const auto bat = v17::benchmark_qsp_batch(syn.phases, batch_pts, batch_reps);
        const bool ok = syn.oracle_passed && (bat.max_diff_scalar_avx2 < 1e-13) &&
                        (bat.max_unitarity_err < 1e-13);
        if (!ok) all_passed = false;

        qsp_rows.push_back({
            syn.task_name,
            syn.param,
            syn.degree,
            syn.iterations,
            syn.max_approx_err,
            syn.max_unitarity_err,
            syn.max_pq_err,
            syn.max_parity_err,
            syn.synth_ms,
            bat.n_points,
            bat.scalar_ms,
            bat.avx2_omp_ms,
            bat.speedup,
            bat.max_diff_scalar_avx2,
            ok,
        });

        std::printf("[v17 QSP] %-20s param=%.1f deg=%2d iters=%2d approx=%.2e unit=%.2e "
                    "batch(%d): %.2f->%.2f ms (%.2fx) [%s]\n",
                    syn.task_name.c_str(), syn.param, syn.degree, syn.iterations,
                    syn.max_approx_err, syn.max_unitarity_err, bat.n_points,
                    bat.scalar_ms, bat.avx2_omp_ms, bat.speedup, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // 2. v18 AVX2+OpenMP Quantum Gibbs State & TFD Thermalizer Benchmarks
    // ------------------------------------------------------------------------
    struct GibbsBenchSpec {
        oracle_v7::SpinModel model;
        int n_qubits;
        double J;
        double h;
        double beta;
        bool build_dm;
    };

    const std::vector<GibbsBenchSpec> gibbs_specs = smoke
        ? std::vector<GibbsBenchSpec>{
              {oracle_v7::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, 1.0, true},
              {oracle_v7::SpinModel::HeisenbergXXX, 6, 1.0, 0.0, 2.0, true},
              {oracle_v7::SpinModel::TFIM, 4, 1.0, 0.8, 1.0, true},
              {oracle_v7::SpinModel::TFIM, 6, 1.0, 0.8, 2.0, true},
          }
        : std::vector<GibbsBenchSpec>{
              {oracle_v7::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, 0.5, true},
              {oracle_v7::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, 1.0, true},
              {oracle_v7::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, 2.0, true},
              {oracle_v7::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, 4.0, true},
              {oracle_v7::SpinModel::HeisenbergXXX, 6, 1.0, 0.0, 1.0, true},
              {oracle_v7::SpinModel::HeisenbergXXX, 6, 1.0, 0.0, 2.0, true},
              {oracle_v7::SpinModel::HeisenbergXXX, 8, 1.0, 0.0, 1.0, false},
              {oracle_v7::SpinModel::HeisenbergXXX, 8, 1.0, 0.0, 2.0, false},
              {oracle_v7::SpinModel::TFIM, 4, 1.0, 0.8, 0.5, true},
              {oracle_v7::SpinModel::TFIM, 4, 1.0, 0.8, 1.0, true},
              {oracle_v7::SpinModel::TFIM, 4, 1.0, 0.8, 2.0, true},
              {oracle_v7::SpinModel::TFIM, 4, 1.0, 0.8, 4.0, true},
              {oracle_v7::SpinModel::TFIM, 6, 1.0, 0.8, 1.0, true},
              {oracle_v7::SpinModel::TFIM, 6, 1.0, 0.8, 2.0, true},
              {oracle_v7::SpinModel::TFIM, 8, 1.0, 0.8, 1.0, false},
              {oracle_v7::SpinModel::TFIM, 8, 1.0, 0.8, 2.0, false},
          };

    struct GibbsBenchRow {
        std::string model_name;
        int n_qubits;
        double J;
        double h;
        double beta;
        int chebyshev_order;
        double free_energy;
        double internal_energy;
        double entropy;
        double specific_heat;
        double free_energy_err;
        double frobenius_err;
        double tfd_err;
        double scalar_ms;
        double avx2_omp_ms;
        double speedup;
        double diff_scalar_avx2;
        bool built_density_matrix;
        bool oracle_passed;
    };
    std::vector<GibbsBenchRow> gibbs_rows;

    for (const auto& gs : gibbs_specs) {
        const oracle_v7::SpinChainSpec spec{gs.model, gs.n_qubits, gs.J, gs.h, false};
        if (!smoke && gs.n_qubits >= 6) {
            (void)v18::run_gibbs_thermalizer(spec, gs.beta, true, gs.build_dm);
        }
        const auto sc = v18::run_gibbs_thermalizer(spec, gs.beta, false, gs.build_dm);
        const auto avx = v18::run_gibbs_thermalizer(spec, gs.beta, true, gs.build_dm);

        const double diff = std::abs(sc.free_energy - avx.free_energy);
        const bool ok = sc.oracle_passed && avx.oracle_passed && (diff < 1e-12);
        if (!ok) all_passed = false;

        const double sp = (avx.elapsed_ms > 0.0) ? (sc.elapsed_ms / avx.elapsed_ms) : 1.0;
        gibbs_rows.push_back({
            avx.model_name,
            avx.n_qubits,
            avx.J,
            avx.h,
            avx.beta,
            avx.chebyshev_order,
            avx.free_energy,
            avx.internal_energy,
            avx.entropy,
            avx.specific_heat,
            avx.free_energy_err,
            avx.frobenius_err,
            avx.tfd_partial_trace_err,
            sc.elapsed_ms,
            avx.elapsed_ms,
            sp,
            diff,
            avx.built_density_matrix,
            ok,
        });

        std::printf("[v18 Gibbs] %-14s n=%d beta=%.1f F=%10.6f S=%.4f Cv=%.4f "
                    "frob=%.2e %.2f->%.2f ms (%.2fx) [%s]\n",
                    avx.model_name.c_str(), avx.n_qubits, avx.beta, avx.free_energy,
                    avx.entropy, avx.specific_heat, avx.frobenius_err,
                    sc.elapsed_ms, avx.elapsed_ms, sp, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // 3. Emit JSON report (skip file write in --smoke mode)
    // ------------------------------------------------------------------------
    if (!smoke) {
        std::ostringstream oss;
        oss << "{\n";
        oss << "  \"version\": \"7.0.0\",\n";
        oss << "  \"measured_on_silicon\": true,\n";
        oss << "  \"gpu_measured\": false,\n";
        oss << "  \"omp_threads\": " << omp_threads << ",\n";
        oss << "  \"all_gates_passed\": " << (all_passed ? "true" : "false") << ",\n";

        oss << "  \"qsp_qsvt_benchmarks\": [\n";
        for (std::size_t i = 0; i < qsp_rows.size(); ++i) {
            const auto& r = qsp_rows[i];
            oss << "    {"
                << "\"task_name\": \"" << r.task_name << "\", "
                << std::fixed << std::setprecision(2)
                << "\"param\": " << r.param << ", "
                << "\"degree\": " << r.degree << ", "
                << "\"iterations\": " << r.iterations << ", "
                << std::scientific << std::setprecision(3)
                << "\"max_approx_err\": " << r.max_approx_err << ", "
                << "\"max_unitarity_err\": " << r.max_unitarity_err << ", "
                << "\"max_pq_err\": " << r.max_pq_err << ", "
                << "\"max_parity_err\": " << r.max_parity_err << ", "
                << std::fixed << std::setprecision(3)
                << "\"synth_ms\": " << r.synth_ms << ", "
                << "\"batch_points\": " << r.batch_points << ", "
                << "\"batch_scalar_ms\": " << r.batch_scalar_ms << ", "
                << "\"batch_avx2_omp_ms\": " << r.batch_avx2_omp_ms << ", "
                << "\"batch_speedup\": " << r.batch_speedup << ", "
                << std::scientific << std::setprecision(3)
                << "\"diff_scalar_avx2\": " << r.diff_scalar_avx2 << ", "
                << "\"oracle_passed\": " << (r.oracle_passed ? "true" : "false")
                << "}" << (i + 1 < qsp_rows.size() ? "," : "") << "\n";
        }
        oss << "  ],\n";

        oss << "  \"gibbs_thermal_benchmarks\": [\n";
        for (std::size_t i = 0; i < gibbs_rows.size(); ++i) {
            const auto& r = gibbs_rows[i];
            oss << "    {"
                << "\"model_name\": \"" << r.model_name << "\", "
                << "\"n_qubits\": " << r.n_qubits << ", "
                << std::fixed << std::setprecision(2)
                << "\"J\": " << r.J << ", "
                << "\"h\": " << r.h << ", "
                << "\"beta\": " << r.beta << ", "
                << "\"chebyshev_order\": " << r.chebyshev_order << ", "
                << std::fixed << std::setprecision(10)
                << "\"free_energy\": " << r.free_energy << ", "
                << "\"internal_energy\": " << r.internal_energy << ", "
                << "\"entropy\": " << r.entropy << ", "
                << "\"specific_heat\": " << r.specific_heat << ", "
                << std::scientific << std::setprecision(3)
                << "\"free_energy_err\": " << r.free_energy_err << ", "
                << "\"frobenius_err\": " << r.frobenius_err << ", "
                << "\"tfd_err\": " << r.tfd_err << ", "
                << std::fixed << std::setprecision(3)
                << "\"scalar_ms\": " << r.scalar_ms << ", "
                << "\"avx2_omp_ms\": " << r.avx2_omp_ms << ", "
                << "\"speedup\": " << r.speedup << ", "
                << std::scientific << std::setprecision(3)
                << "\"diff_scalar_avx2\": " << r.diff_scalar_avx2 << ", "
                << "\"built_density_matrix\": " << (r.built_density_matrix ? "true" : "false") << ", "
                << "\"oracle_passed\": " << (r.oracle_passed ? "true" : "false")
                << "}" << (i + 1 < gibbs_rows.size() ? "," : "") << "\n";
        }
        oss << "  ]\n";
        oss << "}\n";

        std::ofstream ofs(out_path);
        if (!ofs) {
            std::fprintf(stderr, "Failed to open output JSON: %s\n", out_path.c_str());
            return 2;
        }
        ofs << oss.str();
        std::printf("\nWrote %s (all_gates_passed=%s)\n", out_path.c_str(),
                    all_passed ? "true" : "false");
    } else {
        std::printf("\n[SMOKE] bench_quantum_v7 smoke passed=%s\n",
                    all_passed ? "true" : "false");
    }

    return all_passed ? 0 : 1;
}

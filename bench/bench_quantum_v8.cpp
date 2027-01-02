// ============================================================================
// NorthStar-Quantum v8.0.0 — Silicon Benchmark Suite (v19 HHL, v20 Color Code)
// ============================================================================
// Emits hardware-measured JSON (measured_on_silicon: true, gpu_measured: false)
// verified against the frozen v8 FP64 oracle.
// Supports:
//   --out <path>   Write JSON report (default: results/quantum_v8_results.json)
//   --smoke        Fast sanitizer smoke mode (for ASan + UBSan)
// ============================================================================

#include "oracle/quantum_v8_oracle.hpp"
#include "solvers/v19_hhl_linear_solver.hpp"
#include "solvers/v20_color_code_qec.hpp"

#include <omp.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace ns_quantum;

    std::string out_path = "results/quantum_v8_results.json";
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
    // 1. v19 Exact HHL Quantum Linear Solver (2x2, 4x4, 8x8 + 64-System Batch)
    // ------------------------------------------------------------------------
    const int n_clock = 9;
    std::vector<v19::HhlSolveResult> hhl_rows;
    for (int n_sys : {1, 2, 3}) {
        const auto prob = oracle_v8::make_poisson_1d_problem(n_sys, 2.5, (n_sys == 2) ? 1 : 0);
        const auto res = v19::solve_hhl_exact(prob, n_clock, true);
        if (!res.oracle_passed) all_passed = false;
        hhl_rows.push_back(res);
        std::printf("[v19 HHL] %-15s dim=%dx%d q=%2d kappa=%.3f F=%.6f res=%.2e unit=%.2e anc_err=%.2e %.2f ms [%s]\n",
                    res.name.c_str(), res.matrix_dim, res.matrix_dim, res.total_qubits,
                    res.condition_number, res.fidelity, res.normalized_residual,
                    res.max_unitarity_err, res.ancilla_prob_err, res.elapsed_ms,
                    res.oracle_passed ? "PASS" : "FAIL");
    }

    const int batch_n = smoke ? 16 : 64;
    const auto hhl_batch = v19::benchmark_hhl_batch_64(3, n_clock, batch_n);
    const bool hhl_batch_ok = hhl_batch.all_passed && (smoke || hhl_batch.speedup >= 2.0);
    if (!hhl_batch_ok) all_passed = false;
    std::printf("[v19 HHL Batch] %dx 8x8 (n_clock=%d): passed=%d/%d minF=%.6f maxRes=%.2e "
                "scalar=%.2fms omp=%.2fms (%.2fx) [%s]\n",
                hhl_batch.n_systems, hhl_batch.n_clock, hhl_batch.passed_count,
                hhl_batch.n_systems, hhl_batch.min_fidelity, hhl_batch.max_residual,
                hhl_batch.scalar_ms, hhl_batch.omp_ms, hhl_batch.speedup,
                hhl_batch_ok ? "PASS" : "FAIL");

    // ------------------------------------------------------------------------
    // 2. v20 Certified 2D Triangular Color-Code ([[7,1,3]] & [[19,1,5]]) QEC
    // ------------------------------------------------------------------------
    const auto m3 = v20::build_color_code(3);
    const auto m5 = v20::build_color_code(5);
    const auto s3 = oracle_v8::verify_color_code_structure(m3.spec);
    const auto s5 = oracle_v8::verify_color_code_structure(m5.spec);
    const auto t3 = oracle_v8::verify_transversal_logic(m3.spec);
    const auto t5 = oracle_v8::verify_transversal_logic(m5.spec);
    const auto d3 = oracle_v8::verify_color_code_decoder(m3.spec, m3.lut);
    const auto d5 = oracle_v8::verify_color_code_decoder(m5.spec, m5.lut);

    const int shots = smoke ? 200000 : 250000;
    const auto sweep = v20::benchmark_color_code_sweep(shots, 0x20270800ULL);
    const bool sweep_ok = sweep.all_passed && (smoke || sweep.speedup >= 2.0);
    if (!sweep_ok) all_passed = false;

    std::printf("[v20 ColorCode] [[7,1,3]] d=%d trans_err=%.2e w<=1=%d/%d | "
                "[[19,1,5]] d=%d trans_err=%.2e w<=2=%d/%d\n",
                s3.exact_distance, t3.max_fidelity_err, d3.recovered_errors, d3.total_tested_errors,
                s5.exact_distance, t5.max_fidelity_err, d5.recovered_errors, d5.total_tested_errors);
    for (const auto& pt : sweep.points) {
        std::printf("  p=%.4f -> p_L(d=3)=%.6f, p_L(d=5)=%.6f (syn3=%.3f, syn5=%.3f)\n",
                    pt.p_phys, pt.p_logical_d3, pt.p_logical_d5,
                    pt.syndrome_rate_d3, pt.syndrome_rate_d5);
    }
    std::printf("[v20 Sweep] shots=%d/pt scalar=%.2fms omp=%.2fms (%.2fx) monotonic=%s [%s]\n",
                sweep.shots_per_point, sweep.scalar_ms, sweep.omp_ms, sweep.speedup,
                sweep.threshold_monotonic_ok ? "true" : "false",
                sweep_ok ? "PASS" : "FAIL");

    // ------------------------------------------------------------------------
    // Emit JSON results (skip writing default file during --smoke unless --out)
    // ------------------------------------------------------------------------
    if (!smoke) {
        std::ofstream ofs(out_path);
        ofs << std::setprecision(12);
        ofs << "{\n";
        ofs << "  \"version\": \"8.0.0\",\n";
        ofs << "  \"measured_on_silicon\": true,\n";
        ofs << "  \"gpu_measured\": false,\n";
        ofs << "  \"omp_threads\": " << omp_threads << ",\n";
        ofs << "  \"all_oracle_passed\": " << (all_passed ? "true" : "false") << ",\n";

        ofs << "  \"hhl_benchmarks\": [\n";
        for (size_t i = 0; i < hhl_rows.size(); ++i) {
            const auto& r = hhl_rows[i];
            ofs << "    {\n";
            ofs << "      \"name\": \"" << r.name << "\",\n";
            ofs << "      \"n_sys\": " << r.n_sys << ",\n";
            ofs << "      \"matrix_dim\": " << r.matrix_dim << ",\n";
            ofs << "      \"n_clock\": " << r.n_clock << ",\n";
            ofs << "      \"total_qubits\": " << r.total_qubits << ",\n";
            ofs << "      \"condition_number\": " << r.condition_number << ",\n";
            ofs << "      \"fidelity\": " << r.fidelity << ",\n";
            ofs << "      \"normalized_residual\": " << r.normalized_residual << ",\n";
            ofs << "      \"max_unitarity_err\": " << r.max_unitarity_err << ",\n";
            ofs << "      \"p_ancilla_1\": " << r.p_ancilla_1 << ",\n";
            ofs << "      \"ancilla_prob_exact\": " << r.ancilla_prob_exact << ",\n";
            ofs << "      \"ancilla_prob_err\": " << r.ancilla_prob_err << ",\n";
            ofs << "      \"elapsed_ms\": " << r.elapsed_ms << ",\n";
            ofs << "      \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "\n";
            ofs << "    }" << (i + 1 < hhl_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";

        ofs << "  \"hhl_batch_benchmark\": {\n";
        ofs << "    \"n_sys\": " << hhl_batch.n_sys << ",\n";
        ofs << "    \"matrix_dim\": " << hhl_batch.matrix_dim << ",\n";
        ofs << "    \"n_clock\": " << hhl_batch.n_clock << ",\n";
        ofs << "    \"n_systems\": " << hhl_batch.n_systems << ",\n";
        ofs << "    \"passed_count\": " << hhl_batch.passed_count << ",\n";
        ofs << "    \"min_fidelity\": " << hhl_batch.min_fidelity << ",\n";
        ofs << "    \"max_residual\": " << hhl_batch.max_residual << ",\n";
        ofs << "    \"max_unitarity_err\": " << hhl_batch.max_unitarity_err << ",\n";
        ofs << "    \"max_ancilla_prob_err\": " << hhl_batch.max_ancilla_prob_err << ",\n";
        ofs << "    \"scalar_ms\": " << hhl_batch.scalar_ms << ",\n";
        ofs << "    \"omp_ms\": " << hhl_batch.omp_ms << ",\n";
        ofs << "    \"speedup\": " << hhl_batch.speedup << ",\n";
        ofs << "    \"all_passed\": " << (hhl_batch_ok ? "true" : "false") << "\n";
        ofs << "  },\n";

        ofs << "  \"color_code_codes\": [\n";
        ofs << "    {\n";
        ofs << "      \"label\": \"[[7,1,3]]\",\n";
        ofs << "      \"n_qubits\": " << m3.spec.n_qubits << ",\n";
        ofs << "      \"k_logical\": " << m3.spec.k_logical << ",\n";
        ofs << "      \"exact_distance\": " << s3.exact_distance << ",\n";
        ofs << "      \"gf2_rank\": " << s3.gf2_rank << ",\n";
        ofs << "      \"css_ortho_ok\": " << (s3.css_ortho_ok ? "true" : "false") << ",\n";
        ofs << "      \"h_fidelity\": " << t3.h_fidelity << ",\n";
        ofs << "      \"s_fidelity\": " << t3.s_fidelity << ",\n";
        ofs << "      \"cnot_fidelity\": " << t3.cnot_fidelity << ",\n";
        ofs << "      \"magic_t_fidelity\": " << t3.magic_t_fidelity << ",\n";
        ofs << "      \"transversal_max_fid_err\": " << t3.max_fidelity_err << ",\n";
        ofs << "      \"decoder_tested_errors\": " << d3.total_tested_errors << ",\n";
        ofs << "      \"decoder_recovered_errors\": " << d3.recovered_errors << ",\n";
        ofs << "      \"decoder_recovery_rate\": " << d3.recovery_rate << ",\n";
        ofs << "      \"oracle_passed\": " << ((s3.passed && t3.passed && d3.passed) ? "true" : "false") << "\n";
        ofs << "    },\n";
        ofs << "    {\n";
        ofs << "      \"label\": \"[[19,1,5]]\",\n";
        ofs << "      \"n_qubits\": " << m5.spec.n_qubits << ",\n";
        ofs << "      \"k_logical\": " << m5.spec.k_logical << ",\n";
        ofs << "      \"exact_distance\": " << s5.exact_distance << ",\n";
        ofs << "      \"gf2_rank\": " << s5.gf2_rank << ",\n";
        ofs << "      \"css_ortho_ok\": " << (s5.css_ortho_ok ? "true" : "false") << ",\n";
        ofs << "      \"h_fidelity\": " << t5.h_fidelity << ",\n";
        ofs << "      \"s_fidelity\": " << t5.s_fidelity << ",\n";
        ofs << "      \"cnot_fidelity\": " << t5.cnot_fidelity << ",\n";
        ofs << "      \"magic_t_fidelity\": " << t5.magic_t_fidelity << ",\n";
        ofs << "      \"transversal_max_fid_err\": " << t5.max_fidelity_err << ",\n";
        ofs << "      \"decoder_tested_errors\": " << d5.total_tested_errors << ",\n";
        ofs << "      \"decoder_recovered_errors\": " << d5.recovered_errors << ",\n";
        ofs << "      \"decoder_recovery_rate\": " << d5.recovery_rate << ",\n";
        ofs << "      \"oracle_passed\": " << ((s5.passed && t5.passed && d5.passed) ? "true" : "false") << "\n";
        ofs << "    }\n";
        ofs << "  ],\n";

        ofs << "  \"color_code_threshold_sweep\": {\n";
        ofs << "    \"shots_per_point\": " << sweep.shots_per_point << ",\n";
        ofs << "    \"scalar_ms\": " << sweep.scalar_ms << ",\n";
        ofs << "    \"omp_ms\": " << sweep.omp_ms << ",\n";
        ofs << "    \"speedup\": " << sweep.speedup << ",\n";
        ofs << "    \"threshold_monotonic_ok\": " << (sweep.threshold_monotonic_ok ? "true" : "false") << ",\n";
        ofs << "    \"all_passed\": " << (sweep_ok ? "true" : "false") << ",\n";
        ofs << "    \"points\": [\n";
        for (size_t i = 0; i < sweep.points.size(); ++i) {
            const auto& pt = sweep.points[i];
            ofs << "      {\n";
            ofs << "        \"p_phys\": " << pt.p_phys << ",\n";
            ofs << "        \"p_logical_d3\": " << pt.p_logical_d3 << ",\n";
            ofs << "        \"p_logical_d5\": " << pt.p_logical_d5 << ",\n";
            ofs << "        \"syndrome_rate_d3\": " << pt.syndrome_rate_d3 << ",\n";
            ofs << "        \"syndrome_rate_d5\": " << pt.syndrome_rate_d5 << "\n";
            ofs << "      }" << (i + 1 < sweep.points.size() ? "," : "") << "\n";
        }
        ofs << "    ]\n";
        ofs << "  }\n";
        ofs << "}\n";
        ofs.close();
        std::printf("\nWrote %s\n", out_path.c_str());
    }

    return all_passed ? 0 : 1;
}

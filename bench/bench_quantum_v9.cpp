// ============================================================================
// NorthStar-Quantum v9.0.0 — Silicon Benchmark Suite (v21 QAE, v22 RB/PTM)
// ============================================================================
// Emits hardware-measured JSON (measured_on_silicon: true, gpu_measured: false)
// verified against the frozen v9 FP64 oracle.
// Supports:
//   --out <path>   Write JSON report (default: results/quantum_v9_results.json)
//   --smoke        Fast sanitizer smoke mode (for ASan + UBSan)
// ============================================================================

#include "oracle/quantum_v9_oracle.hpp"
#include "solvers/v21_quantum_amplitude_estimation.hpp"
#include "solvers/v22_randomized_benchmarking.hpp"

#include <omp.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace ns_quantum;

    std::string out_path = "results/quantum_v9_results.json";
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
    // 1. v21 Certified Canonical & Iterative QAE + Heisenberg Scaling + Batch
    // ------------------------------------------------------------------------
    const auto sin2_spec = oracle_v9::make_sin2_quadrature_problem(4);
    const auto call_atm = oracle_v9::make_european_call_problem(4, 100.0, 100.0, 0.05, 0.20, 1.0);
    const auto call_itm = oracle_v9::make_european_call_problem(4, 100.0, 90.0, 0.05, 0.20, 1.0);

    std::vector<v21::QaeSolveResult> qae_rows;
    const int m_eval = smoke ? 8 : 10;
    for (const auto& spec : {sin2_spec, call_atm, call_itm}) {
        const auto res = v21::run_canonical_qae(spec, m_eval, true, 2e-3, 0x20270900ULL, true);
        if (!res.oracle_passed) all_passed = false;
        qae_rows.push_back(res);
        std::printf("[v21 QAE] %-22s M=%4d a_ex=%.6f a_qae=%.6f err=%.2e (bnd=%.2e) "
                    "iqae_err=%.2e unit=%.2e eig=%.2e %.2f ms [%s]\n",
                    res.name.c_str(), res.M_oracle_calls, res.exact_amplitude, res.qae_amplitude,
                    res.qae_amplitude_err, res.brassard_bound, res.iqae_err,
                    res.grover_unitarity_err, res.eigenvalue_err, res.elapsed_ms,
                    res.oracle_passed ? "PASS" : "FAIL");
    }

    const auto scaling_spec = oracle_v9::make_sin2_quadrature_problem(3);
    const std::vector<int> m_vals = smoke ? std::vector<int>{4, 5, 6, 7, 8, 9, 10}
                                          : std::vector<int>{4, 5, 6, 7, 8, 9, 10, 11};
    const auto scaling = v21::run_heisenberg_scaling_sweep(scaling_spec, m_vals);
    if (!scaling.oracle_passed) all_passed = false;
    std::printf("[v21 Scaling] QAE slope=%.3f vs Classical slope=%.3f | Max Reduction=%.2fx [%s]\n",
                scaling.qae_slope, scaling.classical_slope, scaling.max_error_reduction,
                scaling.oracle_passed ? "PASS" : "FAIL");

    const int qae_batch_n = smoke ? 16 : 64;
    const int qae_batch_m = smoke ? 8 : 10;
    const auto qae_batch = v21::benchmark_qae_batch_64(4, qae_batch_m, qae_batch_n);
    const bool qae_batch_ok = qae_batch.all_passed && (smoke || qae_batch.speedup >= 2.0);
    if (!qae_batch_ok) all_passed = false;
    std::printf("[v21 Batch] %dx EuroCall (n=4, m=%d): passed=%d/%d maxErr=%.2e "
                "scalar=%.2fms omp=%.2fms (%.2fx) [%s]\n",
                qae_batch.n_payoffs, qae_batch.m_eval_qubits, qae_batch.passed_count,
                qae_batch.n_payoffs, qae_batch.max_amplitude_err, qae_batch.scalar_ms,
                qae_batch.omp_ms, qae_batch.speedup, qae_batch_ok ? "PASS" : "FAIL");

    // ------------------------------------------------------------------------
    // 2. v22 Certified 1Q & 2Q Clifford RB + PTM/Choi CPTP + 64-Point Sweep
    // ------------------------------------------------------------------------
    const auto c1_group = v22::generate_clifford_1q_group();
    const auto c1_rep = oracle_v9::verify_clifford_1q_group(c1_group);
    if (!c1_rep.passed) all_passed = false;
    std::printf("[v22 C_1] |C_1|=%d unit=%.2e closure=%s pauli_conj=%s [%s]\n",
                c1_rep.group_size, c1_rep.max_unitarity_err,
                c1_rep.closure_ok ? "true" : "false",
                c1_rep.pauli_conjugation_ok ? "true" : "false",
                c1_rep.passed ? "PASS" : "FAIL");

    const int rb_seqs = smoke ? 128 : 384;
    const auto rb_1q = v22::run_clifford_rb(1, 0.015, 0.008, 0.035, rb_seqs, 0x20270921ULL);
    const auto rb_2q = v22::run_clifford_rb(2, 0.025, 0.008, 0.030, rb_seqs, 0x20270922ULL);
    if (!rb_1q.oracle_passed || !rb_2q.oracle_passed) all_passed = false;

    for (const auto& r : {rb_1q, rb_2q}) {
        std::printf("[v22 RB %dQ] p_fit=%.6f (ex=%.6f) F_avg=%.6f (ex=%.6f, err=%.2e) "
                    "choi_min=%.2e tp=%.2e %.2f ms [%s]\n",
                    r.n_qubits, r.fit_p, r.exact_p, r.fit_avg_fidelity, r.exact_avg_fidelity,
                    r.avg_fidelity_err, r.choi_min_eigenvalue, r.choi_tp_err, r.elapsed_ms,
                    r.oracle_passed ? "PASS" : "FAIL");
    }

    const int rb_pts = smoke ? 16 : 64;
    const int rb_sweep_seqs = smoke ? 96 : 256;
    const auto rb_sweep = v22::benchmark_rb_sweep_64(2, rb_sweep_seqs, rb_pts);
    const bool rb_sweep_ok = rb_sweep.all_passed && (smoke || rb_sweep.speedup >= 2.0);
    if (!rb_sweep_ok) all_passed = false;
    std::printf("[v22 Sweep] %dx 2Q RB (seqs=%d): passed=%d/%d maxFerr=%.2e choi_min=%.2e "
                "scalar=%.2fms omp=%.2fms (%.2fx) [%s]\n",
                rb_sweep.n_points, rb_sweep.n_sequences, rb_sweep.passed_count, rb_sweep.n_points,
                rb_sweep.max_fidelity_err, rb_sweep.min_choi_eigenvalue,
                rb_sweep.scalar_ms, rb_sweep.omp_ms, rb_sweep.speedup,
                rb_sweep_ok ? "PASS" : "FAIL");

    // ------------------------------------------------------------------------
    // Emit JSON results (skip writing default file during --smoke)
    // ------------------------------------------------------------------------
    if (!smoke) {
        std::ofstream ofs(out_path);
        ofs << std::setprecision(12);
        ofs << "{\n";
        ofs << "  \"version\": \"9.0.0\",\n";
        ofs << "  \"measured_on_silicon\": true,\n";
        ofs << "  \"gpu_measured\": false,\n";
        ofs << "  \"omp_threads\": " << omp_threads << ",\n";
        ofs << "  \"all_oracle_passed\": " << (all_passed ? "true" : "false") << ",\n";

        ofs << "  \"qae_benchmarks\": [\n";
        for (size_t i = 0; i < qae_rows.size(); ++i) {
            const auto& r = qae_rows[i];
            ofs << "    {\n";
            ofs << "      \"name\": \"" << r.name << "\",\n";
            ofs << "      \"n_index_qubits\": " << r.n_index_qubits << ",\n";
            ofs << "      \"m_eval_qubits\": " << r.m_eval_qubits << ",\n";
            ofs << "      \"M_oracle_calls\": " << r.M_oracle_calls << ",\n";
            ofs << "      \"total_qubits\": " << r.total_qubits << ",\n";
            ofs << "      \"exact_amplitude\": " << r.exact_amplitude << ",\n";
            ofs << "      \"qae_amplitude\": " << r.qae_amplitude << ",\n";
            ofs << "      \"qae_amplitude_err\": " << r.qae_amplitude_err << ",\n";
            ofs << "      \"brassard_bound\": " << r.brassard_bound << ",\n";
            ofs << "      \"exact_price\": " << r.exact_price << ",\n";
            ofs << "      \"qae_price\": " << r.qae_price << ",\n";
            ofs << "      \"iqae_amplitude\": " << r.iqae_amplitude << ",\n";
            ofs << "      \"iqae_err\": " << r.iqae_err << ",\n";
            ofs << "      \"iqae_oracle_calls\": " << r.iqae_oracle_calls << ",\n";
            ofs << "      \"grover_unitarity_err\": " << r.grover_unitarity_err << ",\n";
            ofs << "      \"eigenvalue_err\": " << r.eigenvalue_err << ",\n";
            ofs << "      \"elapsed_ms\": " << r.elapsed_ms << ",\n";
            ofs << "      \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "\n";
            ofs << "    }" << (i + 1 < qae_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";

        ofs << "  \"qae_heisenberg_scaling\": {\n";
        ofs << "    \"problem_name\": \"" << scaling.problem_name << "\",\n";
        ofs << "    \"qae_slope\": " << scaling.qae_slope << ",\n";
        ofs << "    \"classical_slope\": " << scaling.classical_slope << ",\n";
        ofs << "    \"max_error_reduction\": " << scaling.max_error_reduction << ",\n";
        ofs << "    \"oracle_passed\": " << (scaling.oracle_passed ? "true" : "false") << ",\n";
        ofs << "    \"points\": [\n";
        for (size_t i = 0; i < scaling.points.size(); ++i) {
            const auto& pt = scaling.points[i];
            ofs << "      {\n";
            ofs << "        \"M_calls\": " << pt.M_calls << ",\n";
            ofs << "        \"qae_error\": " << pt.qae_error << ",\n";
            ofs << "        \"classical_mc_error\": " << pt.classical_mc_error << "\n";
            ofs << "      }" << (i + 1 < scaling.points.size() ? "," : "") << "\n";
        }
        ofs << "    ]\n";
        ofs << "  },\n";

        ofs << "  \"qae_batch_benchmark\": {\n";
        ofs << "    \"n_payoffs\": " << qae_batch.n_payoffs << ",\n";
        ofs << "    \"n_index_qubits\": " << qae_batch.n_index_qubits << ",\n";
        ofs << "    \"m_eval_qubits\": " << qae_batch.m_eval_qubits << ",\n";
        ofs << "    \"passed_count\": " << qae_batch.passed_count << ",\n";
        ofs << "    \"max_amplitude_err\": " << qae_batch.max_amplitude_err << ",\n";
        ofs << "    \"max_unitarity_err\": " << qae_batch.max_unitarity_err << ",\n";
        ofs << "    \"max_eigenvalue_err\": " << qae_batch.max_eigenvalue_err << ",\n";
        ofs << "    \"scalar_ms\": " << qae_batch.scalar_ms << ",\n";
        ofs << "    \"omp_ms\": " << qae_batch.omp_ms << ",\n";
        ofs << "    \"speedup\": " << qae_batch.speedup << ",\n";
        ofs << "    \"all_passed\": " << (qae_batch_ok ? "true" : "false") << "\n";
        ofs << "  },\n";

        ofs << "  \"clifford_1q_group\": {\n";
        ofs << "    \"group_size\": " << c1_rep.group_size << ",\n";
        ofs << "    \"max_unitarity_err\": " << c1_rep.max_unitarity_err << ",\n";
        ofs << "    \"closure_ok\": " << (c1_rep.closure_ok ? "true" : "false") << ",\n";
        ofs << "    \"pauli_conjugation_ok\": " << (c1_rep.pauli_conjugation_ok ? "true" : "false") << ",\n";
        ofs << "    \"oracle_passed\": " << (c1_rep.passed ? "true" : "false") << "\n";
        ofs << "  },\n";

        ofs << "  \"rb_benchmarks\": [\n";
        const std::vector<v22::RbBenchResult> rb_rows = {rb_1q, rb_2q};
        for (size_t i = 0; i < rb_rows.size(); ++i) {
            const auto& r = rb_rows[i];
            ofs << "    {\n";
            ofs << "      \"n_qubits\": " << r.n_qubits << ",\n";
            ofs << "      \"p_depol\": " << r.p_depol << ",\n";
            ofs << "      \"gamma_amp\": " << r.gamma_amp << ",\n";
            ofs << "      \"over_rot_rad\": " << r.over_rot_rad << ",\n";
            ofs << "      \"n_sequences\": " << r.n_sequences << ",\n";
            ofs << "      \"fit_A\": " << r.fit_A << ",\n";
            ofs << "      \"fit_B\": " << r.fit_B << ",\n";
            ofs << "      \"fit_p\": " << r.fit_p << ",\n";
            ofs << "      \"exact_p\": " << r.exact_p << ",\n";
            ofs << "      \"fit_avg_fidelity\": " << r.fit_avg_fidelity << ",\n";
            ofs << "      \"exact_avg_fidelity\": " << r.exact_avg_fidelity << ",\n";
            ofs << "      \"avg_fidelity_err\": " << r.avg_fidelity_err << ",\n";
            ofs << "      \"choi_min_eigenvalue\": " << r.choi_min_eigenvalue << ",\n";
            ofs << "      \"choi_tp_err\": " << r.choi_tp_err << ",\n";
            ofs << "      \"max_fit_residual\": " << r.max_fit_residual << ",\n";
            ofs << "      \"elapsed_ms\": " << r.elapsed_ms << ",\n";
            ofs << "      \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << ",\n";
            ofs << "      \"curve\": [\n";
            for (size_t k = 0; k < r.seq_lengths.size(); ++k) {
                ofs << "        {\"m\": " << r.seq_lengths[k]
                    << ", \"p_surv\": " << r.survival_probs[k] << "}"
                    << (k + 1 < r.seq_lengths.size() ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (i + 1 < rb_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";

        ofs << "  \"rb_sweep_benchmark\": {\n";
        ofs << "    \"n_points\": " << rb_sweep.n_points << ",\n";
        ofs << "    \"n_qubits\": " << rb_sweep.n_qubits << ",\n";
        ofs << "    \"n_sequences\": " << rb_sweep.n_sequences << ",\n";
        ofs << "    \"passed_count\": " << rb_sweep.passed_count << ",\n";
        ofs << "    \"max_fidelity_err\": " << rb_sweep.max_fidelity_err << ",\n";
        ofs << "    \"min_choi_eigenvalue\": " << rb_sweep.min_choi_eigenvalue << ",\n";
        ofs << "    \"max_tp_err\": " << rb_sweep.max_tp_err << ",\n";
        ofs << "    \"scalar_ms\": " << rb_sweep.scalar_ms << ",\n";
        ofs << "    \"omp_ms\": " << rb_sweep.omp_ms << ",\n";
        ofs << "    \"speedup\": " << rb_sweep.speedup << ",\n";
        ofs << "    \"all_passed\": " << (rb_sweep_ok ? "true" : "false") << "\n";
        ofs << "  }\n";

        ofs << "}\n";
        ofs.close();
        std::printf("\nWrote %s\n", out_path.c_str());
    }

    return all_passed ? 0 : 1;
}

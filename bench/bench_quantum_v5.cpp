// ============================================================================
// NorthStar-Quantum v5.0.0 — Silicon Benchmark Suite (v13 qLDPC, v14 Distillation)
// ============================================================================
// Emits hardware-measured JSON (measured_on_silicon: true, gpu_measured: false)
// verified against the frozen v5 FP64 / GF(2) oracle.
// Supports:
//   --out <path>   Write JSON report (default: results/quantum_v5_results.json)
//   --smoke        Fast sanitizer smoke mode (for ASan + UBSan)
// ============================================================================

#include "oracle/quantum_v5_oracle.hpp"
#include "solvers/v13_qldpc_bposd.hpp"
#include "solvers/v14_magic_state_distill.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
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

    std::string out_path = "results/quantum_v5_results.json";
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
    // 1. v13 Quantum LDPC (BP+OSD) Benchmarks: BB [[72,12,6]] & HGP [[130,4,6]]
    // ------------------------------------------------------------------------
    const auto bb72 = v13::make_bb_72_12_6_code();
    const auto hgp130 = v13::make_hgp_130_4_6_code();
    const std::vector<oracle_v5::CssCode> codes = {bb72, hgp130};
    const std::vector<double> p_grid = smoke ? std::vector<double>{0.01}
                                             : std::vector<double>{0.005, 0.01, 0.02};
    const int qldpc_shots = smoke ? 250 : 3000;

    struct QldpcBenchRow {
        std::string code_name;
        int n;
        int k;
        int d;
        double p_phys;
        int shots;
        double syndrome_satisfaction_rate;
        double logical_error_rate;
        double bp_converged_rate;
        double osd_fallback_rate;
        double scalar_ms;
        double omp_ms;
        double speedup;
        bool exact_match_scalar_omp;
        bool oracle_passed;
    };
    std::vector<QldpcBenchRow> qldpc_rows;

    for (std::size_t ci = 0; ci < codes.size(); ++ci) {
        for (std::size_t pi = 0; pi < p_grid.size(); ++pi) {
            const double p_phys = p_grid[pi];
            const uint64_t seed = 5000ULL + ci * 100ULL + pi * 17ULL;
            const auto sc = v13::run_qldpc_mc_scalar(codes[ci], p_phys, qldpc_shots, seed);
            const auto mp = v13::run_qldpc_mc_omp(codes[ci], p_phys, qldpc_shots, seed);

            const bool exact_match = (sc.logical_fail_shots == mp.logical_fail_shots &&
                                      sc.syndrome_ok_shots == mp.syndrome_ok_shots);
            const bool ok = sc.oracle_passed && mp.oracle_passed && exact_match;
            if (!ok) all_passed = false;

            const double sp = (mp.elapsed_ms > 0.0) ? (sc.elapsed_ms / mp.elapsed_ms) : 1.0;
            qldpc_rows.push_back({
                codes[ci].name,
                codes[ci].n,
                codes[ci].k,
                codes[ci].d,
                p_phys,
                qldpc_shots,
                mp.syndrome_satisfaction_rate,
                mp.logical_error_rate,
                static_cast<double>(mp.bp_converged_shots) / qldpc_shots,
                static_cast<double>(mp.osd_fallback_shots) / qldpc_shots,
                sc.elapsed_ms,
                mp.elapsed_ms,
                sp,
                exact_match,
                ok
            });

            std::printf("[v13 qLDPC %s] p=%.3f shots=%d syn=%.1f%% p_L=%.5f (%.2fx suppr) "
                        "BP=%.1f%% OSD=%.1f%% scalar=%.2fms omp=%.2fms (%.2fx) %s\n",
                        codes[ci].name.c_str(), p_phys, qldpc_shots,
                        100.0 * mp.syndrome_satisfaction_rate,
                        mp.logical_error_rate,
                        (mp.logical_error_rate > 0.0 ? p_phys / mp.logical_error_rate : 9999.0),
                        100.0 * static_cast<double>(mp.bp_converged_shots) / qldpc_shots,
                        100.0 * static_cast<double>(mp.osd_fallback_shots) / qldpc_shots,
                        sc.elapsed_ms, mp.elapsed_ms, sp,
                        ok ? "PASS" : "FAIL");
        }
    }

    // ------------------------------------------------------------------------
    // 2. v14 15-to-1 Bravyi-Kitaev Magic-State Distillation & 2-Round T-Factory
    // ------------------------------------------------------------------------
    const std::vector<double> msd_p_grid = smoke
        ? std::vector<double>{0.005, 0.01, 0.02}
        : std::vector<double>{0.005, 0.01, 0.02, 0.05};
    const int msd_shots = smoke ? 2000 : 100000;

    std::vector<v14::MagicStateDistillResult> msd_rows;
    for (std::size_t i = 0; i < msd_p_grid.size(); ++i) {
        const auto d = v14::run_magic_state_distill(
            msd_p_grid[i], msd_shots, 9001ULL + i * 37ULL, true);
        if (!d.oracle_passed) all_passed = false;
        msd_rows.push_back(d);
        std::printf("[v14 15-to-1] p=%.3f P_acc=%.6f p_out_r1=%.3e p_out_r2=%.3e "
                    "oh1=%.2f oh2=%.1f err=%.2e %s\n",
                    d.p_in, d.p_acc_r1, d.p_out_r1, d.p_out_r2,
                    d.overhead_r1, d.overhead_r2, d.p_out_err_vs_oracle,
                    d.oracle_passed ? "PASS" : "FAIL");
    }

    // Cubic scaling check across p = 0.005 -> p = 0.02
    const auto cubic_rep = oracle_v5::verify_cubic_scaling(
        msd_rows[0].p_in, msd_rows[0].p_out_r1,
        msd_rows[2].p_in, msd_rows[2].p_out_r1);
    if (!cubic_rep.passed) all_passed = false;
    std::printf("[v14 Cubic Scaling] slope=%.4f (target ~3.0) coeff=%.2f (target ~35.0) %s\n",
                cubic_rep.measured_slope, cubic_rep.leading_coeff,
                cubic_rep.passed ? "PASS" : "FAIL");

    // Multi-round T-factory OpenMP parameter-sweep benchmark
    const int sweep_pts = smoke ? 16 : 128;
    const int sweep_mc = smoke ? 500 : 20000;
    const auto sw_sc = v14::run_tfactory_sweep(sweep_pts, sweep_mc, 0.001, 0.05, 7777ULL, false);
    const auto sw_mp = v14::run_tfactory_sweep(sweep_pts, sweep_mc, 0.001, 0.05, 7777ULL, true);
    const bool sw_exact = (sw_sc.total_mc_accepted == sw_mp.total_mc_accepted &&
                           sw_sc.total_mc_fails == sw_mp.total_mc_fails);
    const bool sw_ok = sw_sc.all_passed && sw_mp.all_passed && sw_exact;
    if (!sw_ok) all_passed = false;
    const double sw_sp = (sw_mp.elapsed_ms > 0.0) ? (sw_sc.elapsed_ms / sw_mp.elapsed_ms) : 1.0;

    std::printf("[v14 T-Factory Sweep] %d pts x %d shots: scalar=%.2fms omp=%.2fms (%.2fx) "
                "max_err=%.2e %s\n",
                sweep_pts, sweep_mc, sw_sc.elapsed_ms, sw_mp.elapsed_ms, sw_sp,
                sw_mp.max_p_out_err, sw_ok ? "PASS" : "FAIL");

    if (smoke) {
        std::printf("\nNorthStar-Quantum v5 Smoke Benchmark: %s\n",
                    all_passed ? "ALL PASSED" : "FAILED");
        return all_passed ? 0 : 1;
    }

    // ------------------------------------------------------------------------
    // Emit JSON results (measured_on_silicon: true, gpu_measured: false)
    // ------------------------------------------------------------------------
    std::ostringstream oss;
    oss << std::fixed;
    oss << "{\n";
    oss << "  \"version\": \"5.0.0\",\n";
    oss << "  \"measured_on_silicon\": true,\n";
    oss << "  \"gpu_measured\": false,\n";
    oss << "  \"omp_threads\": " << omp_threads << ",\n";
    oss << "  \"all_gates_passed\": " << (all_passed ? "true" : "false") << ",\n";

    oss << "  \"qldpc_benchmarks\": [\n";
    for (std::size_t i = 0; i < qldpc_rows.size(); ++i) {
        const auto& r = qldpc_rows[i];
        oss << "    {"
            << "\"code_name\": \"" << r.code_name << "\", "
            << "\"n\": " << r.n << ", "
            << "\"k\": " << r.k << ", "
            << "\"d\": " << r.d << ", "
            << "\"p_phys\": " << std::setprecision(4) << r.p_phys << ", "
            << "\"shots\": " << r.shots << ", "
            << "\"syndrome_satisfaction_rate\": " << std::setprecision(6) << r.syndrome_satisfaction_rate << ", "
            << "\"logical_error_rate\": " << std::setprecision(6) << r.logical_error_rate << ", "
            << "\"bp_converged_rate\": " << std::setprecision(6) << r.bp_converged_rate << ", "
            << "\"osd_fallback_rate\": " << std::setprecision(6) << r.osd_fallback_rate << ", "
            << "\"scalar_ms\": " << std::setprecision(3) << r.scalar_ms << ", "
            << "\"omp_ms\": " << std::setprecision(3) << r.omp_ms << ", "
            << "\"speedup\": " << std::setprecision(3) << r.speedup << ", "
            << "\"exact_match_scalar_omp\": " << (r.exact_match_scalar_omp ? "true" : "false") << ", "
            << "\"oracle_passed\": " << (r.oracle_passed ? "true" : "false")
            << "}" << (i + 1 < qldpc_rows.size() ? "," : "") << "\n";
    }
    oss << "  ],\n";

    oss << "  \"magic_state_distillation_benchmarks\": [\n";
    for (std::size_t i = 0; i < msd_rows.size(); ++i) {
        const auto& d = msd_rows[i];
        oss << "    {"
            << "\"p_in\": " << std::setprecision(4) << d.p_in << ", "
            << "\"p_acc_r1\": " << std::setprecision(8) << d.p_acc_r1 << ", "
            << "\"p_out_r1\": " << std::scientific << std::setprecision(6) << d.p_out_r1 << ", "
            << "\"p_out_r2\": " << std::scientific << std::setprecision(6) << d.p_out_r2 << ", "
            << "\"overhead_r1\": " << std::fixed << std::setprecision(4) << d.overhead_r1 << ", "
            << "\"overhead_r2\": " << std::fixed << std::setprecision(3) << d.overhead_r2 << ", "
            << "\"suppression_r1\": " << std::fixed << std::setprecision(2) << d.suppression_r1 << ", "
            << "\"suppression_r2\": " << std::scientific << std::setprecision(4) << d.suppression_r2 << ", "
            << "\"mc_shots\": " << d.mc_shots << ", "
            << "\"mc_p_acc\": " << std::fixed << std::setprecision(6) << d.mc_p_acc << ", "
            << "\"mc_p_out\": " << std::scientific << std::setprecision(4) << d.mc_p_out << ", "
            << "\"p_out_err_vs_oracle\": " << std::scientific << std::setprecision(3) << d.p_out_err_vs_oracle << ", "
            << "\"p_acc_err_vs_oracle\": " << std::scientific << std::setprecision(3) << d.p_acc_err_vs_oracle << ", "
            << "\"elapsed_ms\": " << std::fixed << std::setprecision(3) << d.elapsed_ms << ", "
            << "\"oracle_passed\": " << (d.oracle_passed ? "true" : "false")
            << "}" << (i + 1 < msd_rows.size() ? "," : "") << "\n";
    }
    oss << "  ],\n";

    oss << "  \"magic_state_cubic_scaling\": {\n";
    oss << "    \"p_lo\": " << std::fixed << std::setprecision(4) << msd_rows[0].p_in << ",\n";
    oss << "    \"p_hi\": " << std::fixed << std::setprecision(4) << msd_rows[2].p_in << ",\n";
    oss << "    \"measured_slope\": " << std::fixed << std::setprecision(4) << cubic_rep.measured_slope << ",\n";
    oss << "    \"leading_coeff\": " << std::fixed << std::setprecision(3) << cubic_rep.leading_coeff << ",\n";
    oss << "    \"oracle_passed\": " << (cubic_rep.passed ? "true" : "false") << "\n";
    oss << "  },\n";

    oss << "  \"tfactory_omp_sweep\": {\n";
    oss << "    \"grid_points\": " << sweep_pts << ",\n";
    oss << "    \"mc_shots_per_point\": " << sweep_mc << ",\n";
    oss << "    \"scalar_ms\": " << std::fixed << std::setprecision(3) << sw_sc.elapsed_ms << ",\n";
    oss << "    \"omp_ms\": " << std::fixed << std::setprecision(3) << sw_mp.elapsed_ms << ",\n";
    oss << "    \"speedup\": " << std::fixed << std::setprecision(3) << sw_sp << ",\n";
    oss << "    \"max_p_out_err\": " << std::scientific << std::setprecision(3) << sw_mp.max_p_out_err << ",\n";
    oss << "    \"max_p_acc_err\": " << std::scientific << std::setprecision(3) << sw_mp.max_p_acc_err << ",\n";
    oss << "    \"max_p_out_r2_err\": " << std::scientific << std::setprecision(3) << sw_mp.max_p_out_r2_err << ",\n";
    oss << "    \"exact_match_scalar_omp\": " << (sw_exact ? "true" : "false") << ",\n";
    oss << "    \"all_passed\": " << (sw_ok ? "true" : "false") << "\n";
    oss << "  }\n";
    oss << "}\n";

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::fprintf(stderr, "Failed to write %s\n", out_path.c_str());
        return 1;
    }
    ofs << oss.str();
    std::printf("\nWrote %s (all_gates_passed=%s)\n", out_path.c_str(), all_passed ? "true" : "false");
    return all_passed ? 0 : 1;
}

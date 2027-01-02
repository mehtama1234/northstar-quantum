// ============================================================================
// NorthStar-Quantum v6.0.0 — Silicon Benchmark Suite (v15 QITE/Lanczos, v16 Lattice Surgery)
// ============================================================================
// Emits hardware-measured JSON (measured_on_silicon: true, gpu_measured: false)
// verified against the frozen v6 FP64 / symplectic GF(2) oracle.
// Supports:
//   --out <path>   Write JSON report (default: results/quantum_v6_results.json)
//   --smoke        Fast sanitizer smoke mode (for ASan + UBSan)
// ============================================================================

#include "oracle/quantum_v6_oracle.hpp"
#include "solvers/v15_qite_lanczos.hpp"
#include "solvers/v16_lattice_surgery_cnot.hpp"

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

    std::string out_path = "results/quantum_v6_results.json";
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
    // 1. v15 QITE & Quantum Lanczos Benchmarks (Heisenberg XXX & 1D TFIM)
    // ------------------------------------------------------------------------
    struct QiteBenchSpec {
        oracle_v6::SpinModel model;
        int n_qubits;
        double J;
        double h;
        double dtau;
        int n_steps;
        int stride;
    };

    const std::vector<QiteBenchSpec> qite_specs = smoke
        ? std::vector<QiteBenchSpec>{
              {oracle_v6::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, 0.08, 60, 4},
              {oracle_v6::SpinModel::HeisenbergXXX, 6, 1.0, 0.0, 0.08, 70, 4},
              {oracle_v6::SpinModel::TFIM, 4, 1.0, 0.8, 0.08, 60, 4},
              {oracle_v6::SpinModel::TFIM, 6, 1.0, 0.8, 0.08, 70, 4},
          }
        : std::vector<QiteBenchSpec>{
              {oracle_v6::SpinModel::HeisenbergXXX, 4, 1.0, 0.0, 0.08, 60, 4},
              {oracle_v6::SpinModel::HeisenbergXXX, 6, 1.0, 0.0, 0.08, 70, 4},
              {oracle_v6::SpinModel::HeisenbergXXX, 8, 1.0, 0.0, 0.08, 80, 5},
              {oracle_v6::SpinModel::HeisenbergXXX, 10, 1.0, 0.0, 0.08, 90, 5},
              {oracle_v6::SpinModel::HeisenbergXXX, 12, 1.0, 0.0, 0.08, 90, 5},
              {oracle_v6::SpinModel::TFIM, 4, 1.0, 0.8, 0.08, 60, 4},
              {oracle_v6::SpinModel::TFIM, 6, 1.0, 0.8, 0.08, 70, 4},
              {oracle_v6::SpinModel::TFIM, 8, 1.0, 0.8, 0.08, 80, 5},
              {oracle_v6::SpinModel::TFIM, 10, 1.0, 0.8, 0.08, 90, 5},
              {oracle_v6::SpinModel::TFIM, 12, 1.0, 0.8, 0.08, 90, 5},
          };

    struct QiteBenchRow {
        std::string model_name;
        int n_qubits;
        double J;
        double h;
        int n_steps;
        int lanczos_dim;
        double initial_energy;
        double final_energy;
        double exact_energy;
        double energy_error;
        double eigenstate_residual;
        double norm_error;
        bool monotonic_descent;
        double scalar_ms;
        double avx2_omp_ms;
        double speedup;
        double diff_scalar_avx2;
        bool oracle_verified;
        bool oracle_passed;
    };
    std::vector<QiteBenchRow> qite_rows;

    for (const auto& qs : qite_specs) {
        const oracle_v6::SpinChainSpec spec{qs.model, qs.n_qubits, qs.J, qs.h, false};
        // Warmup for large n to stabilize OpenMP thread pool
        if (!smoke && qs.n_qubits >= 10) {
            (void)v15::run_qite_lanczos(spec, qs.dtau, 10, 5, true);
        }
        const auto sc = v15::run_qite_lanczos(spec, qs.dtau, qs.n_steps, qs.stride, false);
        const auto avx = v15::run_qite_lanczos(spec, qs.dtau, qs.n_steps, qs.stride, true);

        const double diff = std::abs(sc.final_energy - avx.final_energy);
        const bool ok = sc.oracle_passed && avx.oracle_passed && (diff < 1e-11);
        if (!ok) all_passed = false;

        const double sp = (avx.elapsed_ms > 0.0) ? (sc.elapsed_ms / avx.elapsed_ms) : 1.0;
        qite_rows.push_back({
            avx.model_name,
            avx.n_qubits,
            avx.J,
            avx.h,
            avx.n_steps,
            avx.lanczos_dim,
            avx.initial_energy,
            avx.final_energy,
            avx.exact_energy,
            avx.energy_error,
            avx.eigenstate_residual,
            avx.norm_error,
            avx.monotonic_descent,
            sc.elapsed_ms,
            avx.elapsed_ms,
            sp,
            diff,
            avx.oracle_verified,
            ok
        });

        std::printf("[v15 QITE+QLanczos %s n=%d] E0=%.10f err=%.2e res=%.2e mono=%s "
                    "scalar=%.2fms avx2_omp=%.2fms (%.2fx) %s\n",
                    avx.model_name.c_str(), avx.n_qubits, avx.final_energy,
                    avx.energy_error, avx.eigenstate_residual,
                    avx.monotonic_descent ? "YES" : "NO",
                    sc.elapsed_ms, avx.elapsed_ms, sp,
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // 2. v16 Fault-Tolerant Surface-Code Lattice Surgery CNOT Benchmarks
    // ------------------------------------------------------------------------
    struct LsBenchSpec {
        int distance;
        int shots;
    };
    const std::vector<LsBenchSpec> ls_specs = smoke
        ? std::vector<LsBenchSpec>{{3, 4}, {5, 2}, {7, 1}}
        : std::vector<LsBenchSpec>{{3, 64}, {5, 32}, {7, 16}};

    struct LsBenchRow {
        int distance;
        int n_qubits;
        int shots;
        int basis_passed_count;
        int bell_z1z2;
        int bell_x1x2;
        double stabilizer_invariance_rate;
        double scalar_ms;
        double omp_ms;
        double speedup;
        bool oracle_passed;
    };
    std::vector<LsBenchRow> ls_rows;

    for (std::size_t i = 0; i < ls_specs.size(); ++i) {
        const int d = ls_specs[i].distance;
        const int shots = ls_specs[i].shots;
        const uint64_t seed = 6000ULL + static_cast<uint64_t>(d) * 101ULL;

        const auto sc = v16::run_lattice_surgery_suite(d, shots, seed, false);
        const auto mp = v16::run_lattice_surgery_suite(d, shots, seed, true);

        const bool ok = sc.oracle_passed && mp.oracle_passed &&
                        (sc.passed_shots == shots) && (mp.passed_shots == shots);
        if (!ok) all_passed = false;

        const double sp = (mp.elapsed_ms > 0.0) ? (sc.elapsed_ms / mp.elapsed_ms) : 1.0;
        ls_rows.push_back({
            d,
            mp.n_qubits,
            shots,
            mp.basis_passed_count,
            mp.bell_z1z2,
            mp.bell_x1x2,
            mp.stabilizer_invariance_rate,
            sc.elapsed_ms,
            mp.elapsed_ms,
            sp,
            ok
        });

        std::printf("[v16 Lattice Surgery d=%d N=%dq] shots=%d basis=%d/4 Bell=(%+d,%+d) "
                    "stab_inv=%.1f%% scalar=%.2fms omp=%.2fms (%.2fx) %s\n",
                    d, mp.n_qubits, shots, mp.basis_passed_count,
                    mp.bell_z1z2, mp.bell_x1x2,
                    100.0 * mp.stabilizer_invariance_rate,
                    sc.elapsed_ms, mp.elapsed_ms, sp,
                    ok ? "PASS" : "FAIL");
    }

    if (smoke) {
        std::printf("\nNorthStar-Quantum v6 Smoke Benchmark: %s\n",
                    all_passed ? "ALL PASSED" : "FAILED");
        return all_passed ? 0 : 1;
    }

    // ------------------------------------------------------------------------
    // Emit JSON results (measured_on_silicon: true, gpu_measured: false)
    // ------------------------------------------------------------------------
    std::ostringstream oss;
    oss << std::fixed;
    oss << "{\n";
    oss << "  \"version\": \"6.0.0\",\n";
    oss << "  \"measured_on_silicon\": true,\n";
    oss << "  \"gpu_measured\": false,\n";
    oss << "  \"omp_threads\": " << omp_threads << ",\n";
    oss << "  \"all_gates_passed\": " << (all_passed ? "true" : "false") << ",\n";

    oss << "  \"qite_lanczos_benchmarks\": [\n";
    for (std::size_t i = 0; i < qite_rows.size(); ++i) {
        const auto& r = qite_rows[i];
        oss << "    {"
            << "\"model_name\": \"" << r.model_name << "\", "
            << "\"n_qubits\": " << r.n_qubits << ", "
            << "\"J\": " << std::fixed << std::setprecision(2) << r.J << ", "
            << "\"h\": " << std::fixed << std::setprecision(2) << r.h << ", "
            << "\"n_steps\": " << r.n_steps << ", "
            << "\"lanczos_dim\": " << r.lanczos_dim << ", "
            << "\"initial_energy\": " << std::fixed << std::setprecision(8) << r.initial_energy << ", "
            << "\"final_energy\": " << std::fixed << std::setprecision(12) << r.final_energy << ", "
            << "\"exact_energy\": " << std::fixed << std::setprecision(12) << r.exact_energy << ", "
            << "\"energy_error\": " << std::scientific << std::setprecision(3) << r.energy_error << ", "
            << "\"eigenstate_residual\": " << std::scientific << std::setprecision(3) << r.eigenstate_residual << ", "
            << "\"norm_error\": " << std::scientific << std::setprecision(3) << r.norm_error << ", "
            << "\"monotonic_descent\": " << (r.monotonic_descent ? "true" : "false") << ", "
            << "\"scalar_ms\": " << std::fixed << std::setprecision(3) << r.scalar_ms << ", "
            << "\"avx2_omp_ms\": " << std::fixed << std::setprecision(3) << r.avx2_omp_ms << ", "
            << "\"speedup\": " << std::fixed << std::setprecision(3) << r.speedup << ", "
            << "\"diff_scalar_avx2\": " << std::scientific << std::setprecision(3) << r.diff_scalar_avx2 << ", "
            << "\"oracle_verified\": " << (r.oracle_verified ? "true" : "false") << ", "
            << "\"oracle_passed\": " << (r.oracle_passed ? "true" : "false")
            << "}" << (i + 1 < qite_rows.size() ? "," : "") << "\n";
    }
    oss << "  ],\n";

    oss << "  \"lattice_surgery_benchmarks\": [\n";
    for (std::size_t i = 0; i < ls_rows.size(); ++i) {
        const auto& r = ls_rows[i];
        oss << "    {"
            << "\"distance\": " << r.distance << ", "
            << "\"n_qubits\": " << r.n_qubits << ", "
            << "\"shots\": " << r.shots << ", "
            << "\"basis_passed_count\": " << r.basis_passed_count << ", "
            << "\"bell_z1z2\": " << r.bell_z1z2 << ", "
            << "\"bell_x1x2\": " << r.bell_x1x2 << ", "
            << "\"stabilizer_invariance_rate\": " << std::fixed << std::setprecision(6) << r.stabilizer_invariance_rate << ", "
            << "\"scalar_ms\": " << std::fixed << std::setprecision(3) << r.scalar_ms << ", "
            << "\"omp_ms\": " << std::fixed << std::setprecision(3) << r.omp_ms << ", "
            << "\"speedup\": " << std::fixed << std::setprecision(3) << r.speedup << ", "
            << "\"oracle_passed\": " << (r.oracle_passed ? "true" : "false")
            << "}" << (i + 1 < ls_rows.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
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

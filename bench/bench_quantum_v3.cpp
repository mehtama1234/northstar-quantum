#include "oracle/quantum_v3_oracle.hpp"
#include "solvers/v7_qpe_shor.hpp"
#include "solvers/v8_trotter_ising.hpp"
#include "solvers/v9_vqe_6qubit_lih.hpp"

#include <omp.h>

#include <algorithm>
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

struct QpeBenchRow {
    int t_ancilla = 0;
    double phi_exact = 0.0;
    double phi_est = 0.0;
    double abs_error = 0.0;
    double peak_prob = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

struct ShorBenchRow {
    uint64_t N = 0;
    int t_ancilla = 0;
    int total_qubits = 0;
    uint64_t a = 0;
    uint64_t period_r = 0;
    uint64_t factor_p = 0;
    uint64_t factor_q = 0;
    double phi_est = 0.0;
    double phi_exact = 0.0;
    double norm_error = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

struct TrotterConvRow {
    int order = 0;
    int steps = 0;
    double dt = 0.0;
    double l2_error = 0.0;
    double norm_error = 0.0;
};

struct TrotterScaleRow {
    int n_qubits = 0;
    size_t dim = 0;
    int steps = 0;
    int order = 4;
    double scalar_ms = 0.0;
    double avx2_omp_ms = 0.0;
    double speedup = 0.0;
    double linf_vs_scalar = 0.0;
    double norm_error = 0.0;
    double mag_z0 = 0.0;
    bool oracle_passed = false;
};

struct Vqe6QBenchRow {
    double bond_length_angstrom = 0.0;
    double hf_energy_ha = 0.0;
    double vqe_energy_ha = 0.0;
    double exact_energy_ha = 0.0;
    double abs_error_ha = 0.0;
    int iterations = 0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

} // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    std::string out_json = "results/quantum_v3_results.json";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke") {
            smoke = true;
        } else if (arg == "--out" && i + 1 < argc) {
            out_json = argv[++i];
        }
    }

    const int omp_threads = omp_get_max_threads();
    std::cout << "=== NorthStar-Quantum v3.0.0 Silicon Benchmark ("
              << (smoke ? "SMOKE" : "FULL") << ", OpenMP threads=" << omp_threads << ") ===\n\n";

    bool all_ok = true;

    // Warm up OpenMP thread pool
    {
        v8::Avx2OmpTrotterIsing warm({12, 1.0, 0.7});
        warm.evolve(0.2, 2, 4);
    }

    // ------------------------------------------------------------------------
    // 1. v7 QPE (t = 8..10) & Shor Quantum Period-Finding (N = 15, 21, 35)
    // ------------------------------------------------------------------------
    std::cout << "[1/3] v7 QPE (t = 8..10) & Shor Period-Finding (N = 15, 21, 35)\n";
    std::vector<QpeBenchRow> qpe_rows;
    for (const auto& [phi, t_anc] : std::vector<std::pair<double, int>>{{0.375, 8}, {1.0 / 3.0, 10}}) {
        const auto res = v7::run_qpe_eigenphase(phi, t_anc);
        if (!res.oracle_passed) all_ok = false;
        qpe_rows.push_back({res.t_ancilla, res.phi_exact, res.phi_est, res.abs_error,
                            res.peak_prob, res.elapsed_ms, res.oracle_passed});
        std::cout << "  QPE(t=" << t_anc << ", phi=" << std::fixed << std::setprecision(6) << phi
                  << "): est=" << res.phi_est << ", err=" << std::scientific << std::setprecision(2)
                  << res.abs_error << ", P_peak=" << std::fixed << std::setprecision(4)
                  << res.peak_prob << ", " << std::setprecision(3) << res.elapsed_ms << " ms"
                  << " [" << (res.oracle_passed ? "PASS" : "FAIL") << "]\n";
    }

    std::vector<ShorBenchRow> shor_rows;
    const std::vector<std::pair<uint64_t, int>> shor_cases =
        smoke ? std::vector<std::pair<uint64_t, int>>{{15, 8}, {21, 9}}
              : std::vector<std::pair<uint64_t, int>>{{15, 8}, {21, 9}, {35, 10}};
    for (const auto& [N, t_anc] : shor_cases) {
        const auto res = v7::run_shor_factor(N, t_anc);
        if (!res.oracle_passed) all_ok = false;
        shor_rows.push_back({res.N, res.t_ancilla, res.total_qubits, res.a, res.period_r,
                             res.factor_p, res.factor_q, res.phi_est, res.phi_exact,
                             res.norm_error, res.elapsed_ms, res.oracle_passed});
        std::cout << "  Shor(N=" << N << ", t=" << t_anc << ", " << res.total_qubits << "q): "
                  << "a=" << res.a << ", r=" << res.period_r << " => "
                  << res.factor_p << " x " << res.factor_q << " = " << N << ", "
                  << std::fixed << std::setprecision(3) << res.elapsed_ms << " ms"
                  << " [" << (res.oracle_passed ? "PASS" : "FAIL") << "]\n";
    }

    // ------------------------------------------------------------------------
    // 2. v8 AVX2+FMA+OpenMP 1D TFIM Trotter-Suzuki Convergence & Scaling
    // ------------------------------------------------------------------------
    std::cout << "\n[2/3] v8 1D TFIM Suzuki-Trotter Dynamics (Convergence & AVX2+OMP Scaling)\n";
    const oracle_v3::TfimParams conv_p{8, 1.0, 0.7};
    const size_t dim8 = size_t{1} << 8;
    std::vector<double> psi0_8_re(dim8, 0.0), psi0_8_im(dim8, 0.0);
    psi0_8_re[0] = 1.0;

    const std::vector<int> conv_steps =
        smoke ? std::vector<int>{10, 20, 40} : std::vector<int>{10, 20, 40, 80, 160};
    std::vector<oracle_v3::TrotterOrderSample> s2_samples, s4_samples;
    for (int steps : conv_steps) {
        v8::Avx2OmpTrotterIsing sim2(conv_p);
        sim2.evolve(1.0, steps, 2);
        oracle_v3::TrotterOrderSample smp2;
        smp2.dt = 1.0 / static_cast<double>(steps);
        sim2.export_soa(smp2.re, smp2.im);
        s2_samples.push_back(std::move(smp2));

        v8::Avx2OmpTrotterIsing sim4(conv_p);
        sim4.evolve(1.0, steps, 4);
        oracle_v3::TrotterOrderSample smp4;
        smp4.dt = 1.0 / static_cast<double>(steps);
        sim4.export_soa(smp4.re, smp4.im);
        s4_samples.push_back(std::move(smp4));
    }

    const auto vr_ord2 = oracle_v3::verify_trotter_order(conv_p, psi0_8_re, psi0_8_im, 1.0, s2_samples, 2);
    const auto vr_ord4 = oracle_v3::verify_trotter_order(conv_p, psi0_8_re, psi0_8_im, 1.0, s4_samples, 4);
    const double s4_best_l2 = vr_ord4.l2_errors.empty() ? 1.0 : vr_ord4.l2_errors.back();
    const bool conv_ok = vr_ord2.passed && vr_ord4.passed && (smoke ? true : (s4_best_l2 < 1e-7));
    if (!conv_ok) all_ok = false;

    std::vector<TrotterConvRow> conv_rows;
    for (size_t i = 0; i < conv_steps.size(); ++i) {
        conv_rows.push_back({2, conv_steps[i], s2_samples[i].dt, vr_ord2.l2_errors[i], vr_ord2.max_norm_error});
    }
    for (size_t i = 0; i < conv_steps.size(); ++i) {
        conv_rows.push_back({4, conv_steps[i], s4_samples[i].dt, vr_ord4.l2_errors[i], vr_ord4.max_norm_error});
    }
    std::cout << "  n=8 Convergence vs Exact Krylov (t=1.0): "
              << "2nd-order slope=" << std::fixed << std::setprecision(3) << vr_ord2.measured_order
              << ", 4th-order slope=" << vr_ord4.measured_order
              << ", 4th-order min L2=" << std::scientific << std::setprecision(2) << s4_best_l2
              << " [" << (conv_ok ? "PASS" : "FAIL") << "]\n";

    // Scaling: n = 8, 12, 16 (Scalar vs AVX2+FMA+OMP, 4th-order Trotter)
    const std::vector<std::pair<int, int>> scale_cases =
        smoke ? std::vector<std::pair<int, int>>{{8, 40}, {12, 20}}
              : std::vector<std::pair<int, int>>{{8, 100}, {12, 40}, {16, 20}};
    std::vector<TrotterScaleRow> scale_rows;

    for (const auto& [n, steps] : scale_cases) {
        const oracle_v3::TfimParams tp{n, 1.0, 0.7};

        const auto t0 = std::chrono::steady_clock::now();
        v8::ScalarTrotterIsing sc(tp);
        sc.evolve(1.0, steps, 4);
        const auto t1 = std::chrono::steady_clock::now();

        const auto t2 = std::chrono::steady_clock::now();
        v8::Avx2OmpTrotterIsing opt(tp);
        opt.evolve(1.0, steps, 4);
        const auto t3 = std::chrono::steady_clock::now();

        const double sc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double opt_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        const double speedup = sc_ms / std::max(opt_ms, 1e-9);

        std::vector<double> sc_re, sc_im;
        sc.export_soa(sc_re, sc_im);
        double linf = 0.0;
        double norm2 = 0.0;
        const size_t dim = opt.dim();
        for (size_t i = 0; i < dim; ++i) {
            linf = std::max(linf, std::hypot(opt.re()[i] - sc_re[i], opt.im()[i] - sc_im[i]));
            norm2 += opt.re()[i] * opt.re()[i] + opt.im()[i] * opt.im()[i];
        }
        const double norm_err = std::abs(norm2 - 1.0);
        const double mag_z0 = opt.expectation_z(0);
        const bool ok = (linf < 1e-12) && (norm_err < 1e-12) &&
                        ((!smoke && n == 16) ? (speedup >= 4.0) : true);
        if (!ok) all_ok = false;

        scale_rows.push_back({n, dim, steps, 4, sc_ms, opt_ms, speedup, linf, norm_err, mag_z0, ok});
        std::cout << "  n=" << n << " (" << dim << " amps, " << steps << " steps S4): "
                  << "scalar=" << std::fixed << std::setprecision(2) << sc_ms << " ms, "
                  << "avx2+omp=" << opt_ms << " ms, speedup=" << speedup << "x, "
                  << "linf=" << std::scientific << std::setprecision(2) << linf
                  << " [" << (ok ? "PASS" : "FAIL") << "]\n";
    }

    // ------------------------------------------------------------------------
    // 3. v9 6-Qubit Minimal-Basis LiH VQE Optimizer
    // ------------------------------------------------------------------------
    std::cout << "\n[3/3] v9 6-Qubit Minimal-Basis LiH VQE Optimizer (Exact 64x64 Oracle)\n";
    std::vector<Vqe6QBenchRow> vqe_rows;
    const std::vector<double> r_list = smoke ? std::vector<double>{1.60} : std::vector<double>{1.60, 2.50};
    for (double r_ang : r_list) {
        const auto res = v9::run_vqe_6q_lih(r_ang);
        const bool ok = res.oracle_passed && (res.abs_error_ha < 1e-6);
        if (!ok) all_ok = false;
        vqe_rows.push_back({res.bond_length_angstrom, res.hf_energy_ha, res.vqe_energy_ha,
                            res.exact_energy_ha, res.abs_error_ha, res.iterations,
                            res.elapsed_ms, ok});
        std::cout << "  LiH 6q (R=" << std::fixed << std::setprecision(2) << r_ang << " A): "
                  << "E_HF=" << std::setprecision(6) << res.hf_energy_ha
                  << ", E_VQE=" << std::setprecision(10) << res.vqe_energy_ha
                  << ", E_exact=" << res.exact_energy_ha
                  << ", |err|=" << std::scientific << std::setprecision(2) << res.abs_error_ha
                  << " Ha (" << res.iterations << " iters, " << std::fixed << std::setprecision(2)
                  << res.elapsed_ms << " ms) [" << (ok ? "PASS" : "FAIL") << "]\n";
    }

    // Write JSON (full mode only)
    if (!smoke) {
        std::ofstream ofs(out_json);
        if (!ofs) {
            std::cerr << "[FAIL] Could not open " << out_json << " for writing\n";
            return 1;
        }
        ofs << "{\n";
        ofs << "  \"version\": \"3.0.0\",\n";
        ofs << "  \"measured_on_silicon\": true,\n";
        ofs << "  \"gpu_measured\": false,\n";
        ofs << "  \"omp_threads\": " << omp_threads << ",\n";
        ofs << "  \"all_gates_passed\": " << (all_ok ? "true" : "false") << ",\n";

        ofs << "  \"qpe_benchmarks\": [\n";
        for (size_t i = 0; i < qpe_rows.size(); ++i) {
            const auto& r = qpe_rows[i];
            ofs << "    {\"t_ancilla\": " << r.t_ancilla
                << ", \"phi_exact\": " << std::fixed << std::setprecision(10) << r.phi_exact
                << ", \"phi_est\": " << r.phi_est
                << ", \"abs_error\": " << std::scientific << std::setprecision(3) << r.abs_error
                << ", \"peak_prob\": " << std::fixed << std::setprecision(6) << r.peak_prob
                << ", \"elapsed_ms\": " << std::setprecision(3) << r.elapsed_ms
                << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
                << (i + 1 < qpe_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";

        ofs << "  \"shor_benchmarks\": [\n";
        for (size_t i = 0; i < shor_rows.size(); ++i) {
            const auto& r = shor_rows[i];
            ofs << "    {\"N\": " << r.N
                << ", \"t_ancilla\": " << r.t_ancilla
                << ", \"total_qubits\": " << r.total_qubits
                << ", \"a\": " << r.a
                << ", \"period_r\": " << r.period_r
                << ", \"factor_p\": " << r.factor_p
                << ", \"factor_q\": " << r.factor_q
                << ", \"phi_est\": " << std::fixed << std::setprecision(6) << r.phi_est
                << ", \"phi_exact\": " << r.phi_exact
                << ", \"norm_error\": " << std::scientific << std::setprecision(3) << r.norm_error
                << ", \"elapsed_ms\": " << std::fixed << std::setprecision(3) << r.elapsed_ms
                << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
                << (i + 1 < shor_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";

        ofs << "  \"trotter_convergence\": {\n";
        ofs << "    \"n_qubits\": 8,\n";
        ofs << "    \"total_time\": 1.0,\n";
        ofs << "    \"order2_measured_slope\": " << std::fixed << std::setprecision(4) << vr_ord2.measured_order << ",\n";
        ofs << "    \"order4_measured_slope\": " << vr_ord4.measured_order << ",\n";
        ofs << "    \"order2_passed\": " << (vr_ord2.passed ? "true" : "false") << ",\n";
        ofs << "    \"order4_passed\": " << (vr_ord4.passed ? "true" : "false") << ",\n";
        ofs << "    \"samples\": [\n";
        for (size_t i = 0; i < conv_rows.size(); ++i) {
            const auto& r = conv_rows[i];
            ofs << "      {\"order\": " << r.order
                << ", \"steps\": " << r.steps
                << ", \"dt\": " << std::fixed << std::setprecision(6) << r.dt
                << ", \"l2_error\": " << std::scientific << std::setprecision(3) << r.l2_error
                << ", \"norm_error\": " << r.norm_error << "}"
                << (i + 1 < conv_rows.size() ? "," : "") << "\n";
        }
        ofs << "    ]\n";
        ofs << "  },\n";

        ofs << "  \"trotter_scaling_benchmarks\": [\n";
        for (size_t i = 0; i < scale_rows.size(); ++i) {
            const auto& r = scale_rows[i];
            ofs << "    {\"n_qubits\": " << r.n_qubits
                << ", \"dim\": " << r.dim
                << ", \"steps\": " << r.steps
                << ", \"order\": " << r.order
                << ", \"scalar_ms\": " << std::fixed << std::setprecision(3) << r.scalar_ms
                << ", \"avx2_omp_ms\": " << r.avx2_omp_ms
                << ", \"speedup\": " << r.speedup
                << ", \"linf_vs_scalar\": " << std::scientific << std::setprecision(3) << r.linf_vs_scalar
                << ", \"norm_error\": " << r.norm_error
                << ", \"mag_z0\": " << std::fixed << std::setprecision(6) << r.mag_z0
                << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
                << (i + 1 < scale_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";

        ofs << "  \"vqe_6q_lih_benchmarks\": [\n";
        for (size_t i = 0; i < vqe_rows.size(); ++i) {
            const auto& r = vqe_rows[i];
            ofs << "    {\"bond_length_angstrom\": " << std::fixed << std::setprecision(2) << r.bond_length_angstrom
                << ", \"hf_energy_ha\": " << std::setprecision(8) << r.hf_energy_ha
                << ", \"vqe_energy_ha\": " << std::setprecision(10) << r.vqe_energy_ha
                << ", \"exact_energy_ha\": " << r.exact_energy_ha
                << ", \"abs_error_ha\": " << std::scientific << std::setprecision(3) << r.abs_error_ha
                << ", \"iterations\": " << r.iterations
                << ", \"elapsed_ms\": " << std::fixed << std::setprecision(3) << r.elapsed_ms
                << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false") << "}"
                << (i + 1 < vqe_rows.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n";
        ofs << "}\n";
        std::cout << "\nWrote " << out_json << "\n";
    }

    std::cout << "\nNorthStar-Quantum v3.0.0 Benchmark: " << (all_ok ? "ALL PASSED" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}

#include "oracle/quantum_oracle.hpp"
#include "solvers/v0_scalar_statevec.hpp"
#include "solvers/v1_avx2_omp_statevec.hpp"
#include "solvers/v2_stabilizer_chp.hpp"
#include "solvers/v3_vqe_and_qec.hpp"

#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ns_quantum;

namespace {

// Build a 20-layer QFT / entangling circuit over n qubits.
// Mixes H, RY, RZ, RX, T, CNOT, CZ, and controlled-phase (QFT) rotations.
std::vector<oracle::GateOp> build_qft_entangling_circuit(int n, int layers) {
    constexpr double kPi = 3.141592653589793238462643383279502884;
    std::vector<oracle::GateOp> circ;
    circ.reserve(static_cast<size_t>(layers * n * 4));
    for (int l = 0; l < layers; ++l) {
        // Low-qubit QFT/entangling block (q < min(n, 12)) + full-register entangling
        const int low_n = std::min(n, 12);
        for (int q = 0; q < low_n; ++q) {
            circ.push_back(oracle::GateOp::h(q));
            circ.push_back(oracle::GateOp::ry(q, 0.13 * static_cast<double>((l + 1) * (q + 1))));
            circ.push_back(oracle::GateOp::rz(q, 0.07 * static_cast<double>(l + q + 1)));
            if (q + 1 < low_n) {
                circ.push_back(oracle::GateOp::cp(q, q + 1, kPi / static_cast<double>(1 << ((q % 4) + 1))));
                circ.push_back(oracle::GateOp::cnot(q, q + 1));
            }
        }
        // High-qubit & cross-register entangling layer
        for (int q = 0; q < n; ++q) {
            if ((l + q) % 3 == 0) {
                circ.push_back(oracle::GateOp::rx(q, 0.19 * static_cast<double>(q + 1)));
            } else if ((l + q) % 3 == 1) {
                circ.push_back(oracle::GateOp::t(q));
            } else {
                circ.push_back(oracle::GateOp::h(q));
            }
        }
        const int parity = l & 1;
        for (int q = parity; q + 1 < n; q += 2) {
            if ((l + q) & 1) {
                circ.push_back(oracle::GateOp::cnot(q, q + 1));
            } else {
                circ.push_back(oracle::GateOp::cz(q, q + 1));
            }
        }
    }
    return circ;
}

struct SvBenchRow {
    int n_qubits = 0;
    size_t amplitudes = 0;
    int gates = 0;
    double v0_ms = 0.0;
    double v1_ms = 0.0;
    double speedup = 0.0;
    double linf_vs_v0 = 0.0;
    double norm_error = 0.0;
    bool oracle_verified = false;
};

struct StabBenchRow {
    int n_qubits = 0;
    int depth = 0;
    double ghz_ms = 0.0;
    double clifford_ms = 0.0;
    bool parity_ok = false;
};

} // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    std::string out_json = "results/quantum_v1_results.json";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke") {
            smoke = true;
        } else if (arg == "--out" && i + 1 < argc) {
            out_json = argv[++i];
        }
    }

    const int omp_threads = omp_get_max_threads();
    std::cout << "=== NorthStar-Quantum v1.0.0 Silicon Benchmark ("
              << (smoke ? "SMOKE" : "FULL") << ", OpenMP threads=" << omp_threads << ") ===\n\n";

    bool all_ok = true;

    // ------------------------------------------------------------------------
    // 1. Statevector Benchmark: v0 Scalar vs v1 AVX2+FMA+OpenMP SoA
    // ------------------------------------------------------------------------
    const std::vector<int> sv_sizes = smoke ? std::vector<int>{10, 14} : std::vector<int>{14, 18, 20};
    const int sv_layers = smoke ? 6 : 20;
    std::vector<SvBenchRow> sv_rows;

    // Warm up OpenMP thread pool
    {
        v1::Avx2OmpStatevector warm(14);
        warm.apply_circuit(build_qft_entangling_circuit(14, 2));
    }

    for (int n : sv_sizes) {
        const auto circ = build_qft_entangling_circuit(n, sv_layers);

        const auto t0 = std::chrono::steady_clock::now();
        v0::ScalarStatevector sv0(n);
        sv0.apply_circuit(circ);
        const auto t1 = std::chrono::steady_clock::now();
        const double v0_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto t2 = std::chrono::steady_clock::now();
        v1::Avx2OmpStatevector sv1(n);
        sv1.apply_circuit(circ);
        const auto t3 = std::chrono::steady_clock::now();
        const double v1_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        // Compare v1 vs v0 (L_inf and norm)
        const size_t dim = sv1.dim();
        const auto& d0 = sv0.data();
        const double* r1 = sv1.re();
        const double* m1 = sv1.im();
        double norm_sum = 0.0;
        double linf = 0.0;
        bool finite = true;
        for (size_t i = 0; i < dim; ++i) {
            if (!std::isfinite(r1[i]) || !std::isfinite(m1[i])) {
                finite = false;
                break;
            }
            norm_sum += r1[i] * r1[i] + m1[i] * m1[i];
            const double diff = std::hypot(r1[i] - d0[i].real(), m1[i] - d0[i].imag());
            if (diff > linf) linf = diff;
        }
        const double norm_err = std::abs(norm_sum - 1.0);
        bool oracle_ok = finite && (norm_err < 1e-12) && (linf < 1e-12);

        // Full frozen-oracle cross-check on n <= 14
        if (n <= 14) {
            oracle::OracleStatevector oref(n);
            oref.apply_circuit(circ);
            const auto chk = oracle::verify_statevector(r1, m1, dim, oref, 1e-12);
            oracle_ok = oracle_ok && chk.passed;
        }

        const double speedup = v0_ms / std::max(v1_ms, 1e-9);
        sv_rows.push_back({n, dim, static_cast<int>(circ.size()), v0_ms, v1_ms,
                           speedup, linf, norm_err, oracle_ok});
        std::cout << "[StateVec n=" << n << " (" << dim << " amps, " << circ.size() << " gates)] "
                  << "v0=" << std::fixed << std::setprecision(2) << v0_ms << " ms, "
                  << "v1=" << v1_ms << " ms, speedup=" << speedup << "x, "
                  << "L_inf=" << std::scientific << std::setprecision(2) << linf
                  << ", |norm-1|=" << norm_err
                  << " -> " << (oracle_ok ? "PASS" : "FAIL") << "\n";
        if (!oracle_ok) all_ok = false;
        if (!smoke && n == 20 && speedup < 4.5) {
            std::cerr << "[FAIL] Expected >= 4.5x speedup at n=20, got " << speedup << "x\n";
            all_ok = false;
        }
    }

    // ------------------------------------------------------------------------
    // 2. Stabilizer CHP Cross-Verify (n=12 vs v1) & Scaling (64, 256, 1024)
    // ------------------------------------------------------------------------
    bool stab_xverify_ok = true;
    int stab_xverify_matched = 0;
    {
        constexpr int kN = 12;
        std::mt19937_64 rng(20261229ULL);
        v1::Avx2OmpStatevector sv(kN);
        v2::StabilizerCHP chp(kN);
        std::vector<oracle::GateOp> cliff;
        for (int layer = 0; layer < 20; ++layer) {
            for (int q = 0; q < kN; ++q) {
                const uint64_t r = rng() % 4ULL;
                if (r == 0) { cliff.push_back(oracle::GateOp::h(q)); chp.h(q); }
                else if (r == 1) { cliff.push_back(oracle::GateOp::s(q)); chp.s(q); }
                else if (r == 2) { cliff.push_back(oracle::GateOp::x(q)); chp.x(q); }
            }
            for (int q = (layer & 1); q + 1 < kN; q += 2) {
                if (rng() & 1ULL) {
                    cliff.push_back(oracle::GateOp::cnot(q, q + 1));
                    chp.cnot(q, q + 1);
                } else {
                    cliff.push_back(oracle::GateOp::cz(q, q + 1));
                    chp.cz(q, q + 1);
                }
            }
        }
        sv.apply_circuit(cliff);
        for (int q = 0; q < kN; ++q) {
            const double ev1 = sv.expectation_z(q);
            const double ev2 = static_cast<double>(chp.expectation_z(q));
            if (std::abs(ev1 - ev2) < 1e-12) {
                ++stab_xverify_matched;
            } else {
                stab_xverify_ok = false;
            }
        }
        std::cout << "\n[Stabilizer Cross-Verify n=12 vs v1] matched="
                  << stab_xverify_matched << "/" << kN << " -> "
                  << (stab_xverify_ok ? "PASS" : "FAIL") << "\n";
        if (!stab_xverify_ok) all_ok = false;
    }

    const std::vector<int> stab_sizes = smoke ? std::vector<int>{64, 256}
                                              : std::vector<int>{64, 256, 1024};
    std::vector<StabBenchRow> stab_rows;
    for (int n : stab_sizes) {
        const int depth = smoke ? 4 : 10;
        std::mt19937_64 rng(1000ULL + static_cast<uint64_t>(n));
        v2::StabilizerCHP sim(n);

        const auto t0 = std::chrono::steady_clock::now();
        sim.h(0);
        for (int q = 0; q + 1 < n; ++q) sim.cnot(q, q + 1);
        const int first = sim.measure_z(0, rng);
        bool parity_ok = true;
        for (int q = 1; q < n; ++q) {
            if (sim.measure_z(q, rng) != first) parity_ok = false;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ghz_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        sim.reset();
        const auto t2 = std::chrono::steady_clock::now();
        for (int d = 0; d < depth; ++d) {
            for (int q = 0; q < n; ++q) {
                const uint64_t r = rng() % 3ULL;
                if (r == 0) sim.h(q);
                else if (r == 1) sim.s(q);
            }
            for (int q = (d & 1); q + 1 < n; q += 2) {
                if (rng() & 1ULL) sim.cnot(q, q + 1);
                else sim.cz(q, q + 1);
            }
        }
        const int ez = sim.expectation_z(0);
        if (ez < -1 || ez > 1) parity_ok = false;
        const auto t3 = std::chrono::steady_clock::now();
        const double clif_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        stab_rows.push_back({n, depth, ghz_ms, clif_ms, parity_ok});
        std::cout << "[Stabilizer CHP n=" << n << "] GHZ+measure="
                  << std::fixed << std::setprecision(3) << ghz_ms
                  << " ms, Clifford(depth=" << depth << ")=" << clif_ms
                  << " ms, parity=" << (parity_ok ? "PASS" : "FAIL") << "\n";
        if (!parity_ok) all_ok = false;
    }

    // ------------------------------------------------------------------------
    // 3. VQE H2 Molecule Ground-State Optimization (4 Bond Lengths)
    // ------------------------------------------------------------------------
    const std::vector<double> bond_lengths = smoke
        ? std::vector<double>{0.735, 1.500}
        : std::vector<double>{0.735, 1.000, 1.500, 2.000};
    std::vector<v3::VqeH2Result> vqe_rows;
    std::cout << "\n";
    for (double R : bond_lengths) {
        const auto r = v3::run_vqe_h2(R);
        vqe_rows.push_back(r);
        const bool ok = r.oracle_passed && (r.abs_error_ha < 1e-7);
        std::cout << "[VQE H2 R=" << std::fixed << std::setprecision(3) << R << " A] "
                  << "E_vqe=" << std::setprecision(10) << r.vqe_energy_ha
                  << " Ha, E_exact=" << r.exact_energy_ha
                  << " Ha, err=" << std::scientific << std::setprecision(2) << r.abs_error_ha
                  << " Ha (iters=" << r.iterations << ") -> "
                  << (ok ? "PASS" : "FAIL") << "\n";
        if (!ok) all_ok = false;
    }

    // ------------------------------------------------------------------------
    // 4. Surface-Code QEC (d = 5, 7, 9 across p = 0.01, 0.02, 0.03, 0.04, 0.05)
    // ------------------------------------------------------------------------
    const std::vector<int> qec_ds = {5, 7, 9};
    const std::vector<double> qec_ps = smoke
        ? std::vector<double>{0.01, 0.03}
        : std::vector<double>{0.01, 0.02, 0.03, 0.04, 0.05};
    const int qec_shots = smoke ? 100 : 2000;
    std::vector<v3::SurfaceCodeRunResult> qec_rows;
    std::cout << "\n";
    for (double p : qec_ps) {
        double ler_d5 = 0.0, ler_d7 = 0.0, ler_d9 = 0.0;
        for (int d : qec_ds) {
            const uint64_t seed = 90000ULL + static_cast<uint64_t>(d) * 1000ULL +
                                  static_cast<uint64_t>(std::llround(p * 1000.0));
            const auto r = v3::run_surface_code_qec(d, p, qec_shots, seed);
            qec_rows.push_back(r);
            if (d == 5) ler_d5 = r.logical_error_rate;
            if (d == 7) ler_d7 = r.logical_error_rate;
            if (d == 9) ler_d9 = r.logical_error_rate;
            std::cout << "[QEC SurfaceCode d=" << d << " (N=" << r.num_data_qubits
                      << "), p=" << std::fixed << std::setprecision(2) << p
                      << ", shots=" << qec_shots << "] "
                      << "recovery=" << std::setprecision(4) << r.codespace_recovery_rate
                      << ", logical_err=" << std::setprecision(5) << r.logical_error_rate
                      << " (" << r.logical_error_count << "/" << qec_shots << ") -> "
                      << (r.oracle_all_recovered ? "PASS" : "FAIL") << "\n";
            if (!r.oracle_all_recovered) all_ok = false;
        }
        // In full mode, verify sub-threshold suppression d=5 > d=9 at p >= 0.02
        if (!smoke && p >= 0.02 && !(ler_d5 > ler_d9)) {
            std::cerr << "[FAIL] Expected L(d=5) > L(d=9) at p=" << p
                      << ", got d5=" << ler_d5 << " d7=" << ler_d7 << " d9=" << ler_d9 << "\n";
            all_ok = false;
        }
        if (!smoke && p >= 0.04 && !(ler_d5 > ler_d7 && ler_d7 > ler_d9)) {
            std::cerr << "[FAIL] Expected strict L(d=5) > L(d=7) > L(d=9) at p=" << p << "\n";
            all_ok = false;
        }
    }

    // ------------------------------------------------------------------------
    // 5. Emit JSON Report (skip overwriting main results in --smoke mode)
    // ------------------------------------------------------------------------
    if (!smoke) {
        std::ofstream os(out_json);
        os << std::fixed << std::setprecision(6);
        os << "{\n";
        os << "  \"project\": \"NorthStar-Quantum\",\n";
        os << "  \"version\": \"1.0.0\",\n";
        os << "  \"measured_on_silicon\": true,\n";
        os << "  \"gpu_measured\": false,\n";
        os << "  \"cpu_threads\": " << omp_threads << ",\n";
        os << "  \"all_gates_passed\": " << (all_ok ? "true" : "false") << ",\n";

        os << "  \"statevector_benchmarks\": [\n";
        for (size_t i = 0; i < sv_rows.size(); ++i) {
            const auto& r = sv_rows[i];
            os << "    {\"n_qubits\": " << r.n_qubits
               << ", \"amplitudes\": " << r.amplitudes
               << ", \"gates\": " << r.gates
               << ", \"v0_ms\": " << r.v0_ms
               << ", \"v1_ms\": " << r.v1_ms
               << ", \"speedup\": " << r.speedup
               << ", \"linf_vs_v0\": " << std::scientific << std::setprecision(3) << r.linf_vs_v0
               << ", \"norm_error\": " << r.norm_error << std::fixed << std::setprecision(6)
               << ", \"oracle_verified\": " << (r.oracle_verified ? "true" : "false")
               << "}" << (i + 1 < sv_rows.size() ? "," : "") << "\n";
        }
        os << "  ],\n";

        os << "  \"stabilizer_cross_verify\": {\n";
        os << "    \"n_qubits\": 12,\n";
        os << "    \"matched\": " << stab_xverify_matched << ",\n";
        os << "    \"total\": 12,\n";
        os << "    \"passed\": " << (stab_xverify_ok ? "true" : "false") << "\n";
        os << "  },\n";

        os << "  \"stabilizer_benchmarks\": [\n";
        for (size_t i = 0; i < stab_rows.size(); ++i) {
            const auto& r = stab_rows[i];
            os << "    {\"n_qubits\": " << r.n_qubits
               << ", \"depth\": " << r.depth
               << ", \"ghz_ms\": " << r.ghz_ms
               << ", \"clifford_ms\": " << r.clifford_ms
               << ", \"parity_ok\": " << (r.parity_ok ? "true" : "false")
               << "}" << (i + 1 < stab_rows.size() ? "," : "") << "\n";
        }
        os << "  ],\n";

        os << "  \"vqe_h2\": [\n";
        for (size_t i = 0; i < vqe_rows.size(); ++i) {
            const auto& r = vqe_rows[i];
            os << "    {\"bond_length_angstrom\": " << std::fixed << std::setprecision(3) << r.bond_length_angstrom
               << ", \"hf_energy_ha\": " << std::setprecision(10) << r.hf_energy_ha
               << ", \"vqe_energy_ha\": " << r.vqe_energy_ha
               << ", \"exact_energy_ha\": " << r.exact_energy_ha
               << ", \"abs_error_ha\": " << std::scientific << std::setprecision(3) << r.abs_error_ha
               << ", \"iterations\": " << r.iterations
               << ", \"oracle_passed\": " << (r.oracle_passed ? "true" : "false")
               << "}" << (i + 1 < vqe_rows.size() ? "," : "") << "\n";
        }
        os << "  ],\n";

        os << "  \"surface_code_qec\": [\n";
        for (size_t i = 0; i < qec_rows.size(); ++i) {
            const auto& r = qec_rows[i];
            os << "    {\"distance\": " << r.distance
               << ", \"num_data_qubits\": " << r.num_data_qubits
               << ", \"num_z_checks\": " << r.num_z_checks
               << ", \"p_err\": " << std::fixed << std::setprecision(3) << r.p_err
               << ", \"shots\": " << r.shots
               << ", \"codespace_recovery_rate\": " << std::setprecision(6) << r.codespace_recovery_rate
               << ", \"logical_error_rate\": " << r.logical_error_rate
               << ", \"logical_error_count\": " << r.logical_error_count
               << ", \"oracle_all_recovered\": " << (r.oracle_all_recovered ? "true" : "false")
               << "}" << (i + 1 < qec_rows.size() ? "," : "") << "\n";
        }
        os << "  ]\n";
        os << "}\n";
        std::cout << "\nWrote silicon results to " << out_json << "\n";
    }

    std::cout << "\nBenchmark Gate Status: " << (all_ok ? "ALL PASSED" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}

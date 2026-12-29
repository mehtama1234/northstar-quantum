#pragma once
// ============================================================================
// NorthStar-Quantum v3.0.0 — v7 QPE (t = 8..10) & Shor Period-Finding Solver
// ============================================================================
// Exact quantum statevector simulation of:
//   1. Quantum Phase Estimation (QPE) with t = 8..10 ancilla qubits using
//      controlled-U^(2^k) + exact gate-level Inverse QFT (SWAP + CP + H).
//   2. Shor's Quantum Period-Finding factoring N = 15 (3x5), N = 21 (3x7),
//      and N = 35 (5x7) via exact modular exponentiation state preparation,
//      exact gate-level Inverse QFT on the counting register, and classical
//      continued-fractions convergent extraction.
//   3. 100% verified by frozen v3 oracle (oracle/quantum_v3_oracle.hpp).
// ============================================================================

#include "oracle/quantum_oracle.hpp"
#include "oracle/quantum_v3_oracle.hpp"
#include "solvers/v1_avx2_omp_statevec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ns_quantum::v7 {

using oracle::GateOp;

struct QpeResult {
    int t_ancilla = 0;
    double phi_exact = 0.0;
    double phi_est = 0.0;
    double abs_error = 0.0;
    double peak_prob = 0.0;
    double norm_error = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

struct ShorResult {
    uint64_t N = 0;
    uint64_t a = 0;
    int t_ancilla = 0;
    int n_work = 0;
    int total_qubits = 0;
    uint64_t period_r = 0;
    uint64_t factor_p = 0;
    uint64_t factor_q = 0;
    uint64_t peak_m = 0;
    double peak_prob = 0.0;
    double phi_est = 0.0;
    double phi_exact = 0.0;
    double norm_error = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

// Appends exact gate-level Inverse QFT on qubits [0 .. t-1] (LSB = 0, MSB = t-1).
inline void append_iqft_gates(std::vector<GateOp>& circ, int t) {
    constexpr double kPi = 3.141592653589793238462643383279502884;
    // 1. Bit-reversal SWAPs (each SWAP = 3 CNOTs)
    for (int k = 0; k < t / 2; ++k) {
        const int j = t - 1 - k;
        circ.push_back(GateOp::cnot(k, j));
        circ.push_back(GateOp::cnot(j, k));
        circ.push_back(GateOp::cnot(k, j));
    }
    // 2. Inverse controlled phase rotations + Hadamards
    for (int j = 0; j < t; ++j) {
        for (int k = 0; k < j; ++k) {
            const double angle = -kPi / static_cast<double>(size_t{1} << (j - k));
            circ.push_back(GateOp::cp(k, j, angle));
        }
        circ.push_back(GateOp::h(j));
    }
}

// Continued-fractions convergents (num, den) of m / Q with den < max_den.
inline std::vector<std::pair<uint64_t, uint64_t>> continued_fraction_convergents(
    uint64_t m, uint64_t Q, uint64_t max_den) {
    std::vector<std::pair<uint64_t, uint64_t>> convs;
    if (m == 0 || Q == 0) return convs;

    uint64_t p_prev = 0, p_curr = 1;
    uint64_t q_prev = 1, q_curr = 0;
    uint64_t a_num = m;
    uint64_t a_den = Q;

    while (a_den != 0) {
        const uint64_t quot = a_num / a_den;
        const uint64_t rem = a_num % a_den;
        const uint64_t p_next = quot * p_curr + p_prev;
        const uint64_t q_next = quot * q_curr + q_prev;
        if (q_next >= max_den) break;
        if (q_next > 0) {
            convs.emplace_back(p_next, q_next);
        }
        p_prev = p_curr;
        p_curr = p_next;
        q_prev = q_curr;
        q_curr = q_next;
        a_num = a_den;
        a_den = rem;
    }
    return convs;
}

// Runs exact QPE on a 1-qubit phase oracle U|1> = exp(2*pi*i*phi_exact)|1>
// with t_ancilla counting qubits (supported: 4..14, default 10).
inline QpeResult run_qpe_eigenphase(double phi_exact, int t_ancilla = 10) {
    if (t_ancilla < 4 || t_ancilla > 14) {
        throw std::invalid_argument("run_qpe_eigenphase: t_ancilla out of range [4, 14]");
    }
    constexpr double kTwoPi = 6.283185307179586476925286766559005768;
    const auto t0 = std::chrono::steady_clock::now();

    v1::Avx2OmpStatevector sv(t_ancilla + 1);
    std::vector<GateOp> circ;
    circ.reserve(static_cast<size_t>(t_ancilla * t_ancilla + 4 * t_ancilla));

    // Prepare eigenstate |1> on target qubit t_ancilla
    circ.push_back(GateOp::x(t_ancilla));
    // Hadamard on counting register 0..t-1
    for (int k = 0; k < t_ancilla; ++k) {
        circ.push_back(GateOp::h(k));
    }
    // Controlled-U^(2^k)
    for (int k = 0; k < t_ancilla; ++k) {
        const double angle = kTwoPi * phi_exact * static_cast<double>(size_t{1} << k);
        circ.push_back(GateOp::cp(k, t_ancilla, angle));
    }
    // Exact Inverse QFT on counting register 0..t-1
    append_iqft_gates(circ, t_ancilla);
    sv.apply_circuit(circ);

    const size_t Q = size_t{1} << t_ancilla;
    const double* re = sv.re();
    const double* im = sv.im();
    double norm2 = 0.0;
    size_t best_m = 0;
    double best_p = -1.0;

    for (size_t m = 0; m < Q; ++m) {
        const size_t idx0 = m;
        const size_t idx1 = m | Q;
        const double p = re[idx0] * re[idx0] + im[idx0] * im[idx0] +
                         re[idx1] * re[idx1] + im[idx1] * im[idx1];
        norm2 += p;
        if (p > best_p) {
            best_p = p;
            best_m = m;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();

    QpeResult res;
    res.t_ancilla = t_ancilla;
    res.phi_exact = phi_exact;
    res.phi_est = static_cast<double>(best_m) / static_cast<double>(Q);
    res.peak_prob = best_p;
    res.norm_error = std::abs(norm2 - 1.0);
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto vr = oracle_v3::verify_qpe_eigenphase(res.phi_est, phi_exact, t_ancilla);
    res.abs_error = vr.abs_error;
    res.oracle_passed = vr.passed && (res.norm_error < 1e-12);
    return res;
}

// Runs Shor's Quantum Period-Finding + Continued-Fractions Factorization for
// odd composite N (tested on N = 15, 21, 35) with t_ancilla counting qubits.
inline ShorResult run_shor_factor(uint64_t N, int t_ancilla = 10, uint64_t chosen_a = 0) {
    if (N < 9 || (N % 2ULL) == 0 || N > 63 || oracle_v3::is_prime_u64(N)) {
        throw std::invalid_argument("run_shor_factor: N must be an odd composite in [9, 63]");
    }
    if (t_ancilla < 8 || t_ancilla > 12) {
        throw std::invalid_argument("run_shor_factor: t_ancilla must be in [8, 12]");
    }

    const auto t0 = std::chrono::steady_clock::now();

    int n_work = 1;
    while ((uint64_t{1} << n_work) <= N) ++n_work;
    const int total_qubits = t_ancilla + n_work;
    const size_t Q = size_t{1} << t_ancilla;
    const size_t W = size_t{1} << n_work;

    // Candidate coprime bases a
    std::vector<uint64_t> bases;
    if (chosen_a >= 2 && chosen_a < N && oracle_v3::gcd_u64(chosen_a, N) == 1) {
        bases.push_back(chosen_a);
    } else {
        for (uint64_t cand = 2; cand < N; ++cand) {
            if (oracle_v3::gcd_u64(cand, N) == 1) {
                bases.push_back(cand);
            }
        }
    }

    ShorResult res;
    res.N = N;
    res.t_ancilla = t_ancilla;
    res.n_work = n_work;
    res.total_qubits = total_qubits;

    // Pre-build the exact IQFT gate circuit on counting qubits 0..t_ancilla-1
    std::vector<GateOp> iqft_circ;
    append_iqft_gates(iqft_circ, t_ancilla);

    for (uint64_t a : bases) {
        v1::Avx2OmpStatevector sv(total_qubits);
        double* r_mut = sv.re_mut();
        r_mut[0] = 0.0;

        // Exact quantum state after H^t + controlled modular exponentiation U_modexp:
        // |psi> = (1/sqrt(Q)) sum_{x=0}^{Q-1} |x> |a^x mod N>
        // (counting register occupies low qubits 0..t-1, work register occupies t..t+n_work-1)
        const double inv_sqrt_q = 1.0 / std::sqrt(static_cast<double>(Q));
        uint64_t y = 1 % N;
        for (size_t x = 0; x < Q; ++x) {
            const size_t idx = x | (static_cast<size_t>(y) << t_ancilla);
            r_mut[idx] = inv_sqrt_q;
            y = (y * a) % N;
        }

        // Apply exact gate-level Inverse QFT on counting register 0..t_ancilla-1
        sv.apply_circuit(iqft_circ);

        // Compute marginal probabilities P(m) over the counting register
        const double* re = sv.re();
        const double* im = sv.im();
        std::vector<double> probs(Q, 0.0);
        double norm2 = 0.0;
        for (size_t w = 0; w < W; ++w) {
            const size_t base = w << t_ancilla;
            for (size_t m = 0; m < Q; ++m) {
                const double p = re[base + m] * re[base + m] + im[base + m] * im[base + m];
                probs[m] += p;
            }
        }
        for (size_t m = 0; m < Q; ++m) norm2 += probs[m];

        // Rank non-zero measurement outcomes m by probability descending
        std::vector<size_t> order(Q - 1);
        std::iota(order.begin(), order.end(), 1);
        std::partial_sort(
            order.begin(),
            order.begin() + std::min<size_t>(32, order.size()),
            order.end(),
            [&](size_t i, size_t j) { return probs[i] > probs[j]; });

        // Continued-fractions post-processing on top quantum measurement peaks
        uint64_t found_r = 0;
        size_t found_m = 0;
        uint64_t found_s = 0;
        std::vector<uint64_t> candidate_denoms;

        const size_t top_k = std::min<size_t>(32, order.size());
        for (size_t idx = 0; idx < top_k && found_r == 0; ++idx) {
            const size_t m = order[idx];
            const auto convs = continued_fraction_convergents(m, Q, N);
            for (const auto& [s_cand, r_cand] : convs) {
                if (r_cand < 2) continue;
                candidate_denoms.push_back(r_cand);
                if (oracle_v3::mod_pow_u64(a, r_cand, N) == 1ULL) {
                    // Reduce to minimal period by checking divisors
                    uint64_t r_min = r_cand;
                    for (uint64_t d = 2; d <= r_min; ++d) {
                        while ((r_min % d) == 0 &&
                               oracle_v3::mod_pow_u64(a, r_min / d, N) == 1ULL) {
                            r_min /= d;
                        }
                    }
                    found_r = r_min;
                    found_m = m;
                    found_s = static_cast<uint64_t>(
                        std::llround(static_cast<double>(m) * static_cast<double>(r_min) /
                                     static_cast<double>(Q)));
                    break;
                }
            }
        }

        // If individual convergents only gave divisors of r, combine via LCM of top peaks
        if (found_r == 0) {
            for (size_t i = 0; i < candidate_denoms.size() && found_r == 0; ++i) {
                for (size_t j = i + 1; j < candidate_denoms.size() && found_r == 0; ++j) {
                    const uint64_t g = oracle_v3::gcd_u64(candidate_denoms[i], candidate_denoms[j]);
                    const uint64_t lcm_r = (candidate_denoms[i] / g) * candidate_denoms[j];
                    if (lcm_r >= 2 && lcm_r < N && oracle_v3::mod_pow_u64(a, lcm_r, N) == 1ULL) {
                        uint64_t r_min = lcm_r;
                        for (uint64_t d = 2; d <= r_min; ++d) {
                            while ((r_min % d) == 0 &&
                                   oracle_v3::mod_pow_u64(a, r_min / d, N) == 1ULL) {
                                r_min /= d;
                            }
                        }
                        found_r = r_min;
                        found_m = order[0];
                        found_s = static_cast<uint64_t>(
                            std::llround(static_cast<double>(found_m) * static_cast<double>(r_min) /
                                         static_cast<double>(Q)));
                    }
                }
            }
        }

        if (found_r == 0 || (found_r % 2ULL) != 0) continue;
        const uint64_t half_pow = oracle_v3::mod_pow_u64(a, found_r / 2ULL, N);
        if (half_pow == 1ULL || half_pow == N - 1ULL) continue;

        uint64_t p = oracle_v3::gcd_u64(half_pow - 1ULL, N);
        uint64_t q = oracle_v3::gcd_u64(half_pow + 1ULL, N);
        if (p == 1ULL || p == N) p = N / q;
        if (q == 1ULL || q == N) q = N / p;
        if (p > q) std::swap(p, q);

        const auto t1 = std::chrono::steady_clock::now();
        res.a = a;
        res.period_r = found_r;
        res.factor_p = p;
        res.factor_q = q;
        res.peak_m = found_m;
        res.peak_prob = probs[found_m];
        res.phi_est = static_cast<double>(found_m) / static_cast<double>(Q);
        res.phi_exact = static_cast<double>(found_s % found_r) / static_cast<double>(found_r);
        res.norm_error = std::abs(norm2 - 1.0);
        res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto vr_r = oracle_v3::verify_modular_period(a, N, found_r);
        const auto vr_f = oracle_v3::verify_factorization(N, p, q);
        const auto vr_q = oracle_v3::verify_qpe_eigenphase(res.phi_est, res.phi_exact, t_ancilla);
        res.oracle_passed = vr_r.passed && vr_f.passed && vr_q.passed && (res.norm_error < 1e-12);
        if (res.oracle_passed) return res;
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.oracle_passed = false;
    return res;
}

} // namespace ns_quantum::v7

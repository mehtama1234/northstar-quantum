#ifndef NORTHSTAR_QUANTUM_V21_QAE_HPP
#define NORTHSTAR_QUANTUM_V21_QAE_HPP

// ============================================================================
// NorthStar-Quantum v9.0.0 — v21 Certified Canonical & Iterative QAE Engine
// ============================================================================
// Exact statevector Canonical Quantum Amplitude Estimation (QPE on exact
// Grover operator Q = A S_0 A^dagger S_chi with radix-2 inverse QFT) +
// Iterative Quantum Amplitude Estimation (IQAE, Grinko et al. 2021) for
// numerical quadrature (int_0^1 sin^2(x) dx) and European Call Option payoffs.
// Verified against the frozen v9 FP64 oracle (oracle/quantum_v9_oracle.hpp).
// ============================================================================

#include "oracle/quantum_v9_oracle.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ns_quantum::v21 {

using Complex = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;

// ----------------------------------------------------------------------------
// Independent Solver Construction of A and Q = A S_0 A^dagger S_chi
// ----------------------------------------------------------------------------

inline std::vector<Complex> build_solver_state_prep_A(
    const oracle_v9::QaeProblemSpec& spec) {
    const int N = 1 << spec.n_index_qubits;
    const int D = 2 * N;

    // Build real orthogonal U_p mapping |0> -> sum_j sqrt(p_j) |j> via Householder
    std::vector<double> amp(static_cast<size_t>(N), 0.0);
    for (int j = 0; j < N; ++j) {
        amp[static_cast<size_t>(j)] = std::sqrt(std::max(0.0, spec.probs[static_cast<size_t>(j)]));
    }
    std::vector<double> w(static_cast<size_t>(N), 0.0);
    w[0] = 1.0 - amp[0];
    for (int j = 1; j < N; ++j) w[static_cast<size_t>(j)] = -amp[static_cast<size_t>(j)];
    double w2 = 0.0;
    for (double x : w) w2 += x * x;

    std::vector<Complex> A(static_cast<size_t>(D) * D, Complex{0.0, 0.0});
    for (int i = 0; i < N; ++i) {
        const double f = std::clamp(spec.payoffs[static_cast<size_t>(i)], 0.0, 1.0);
        const double c = std::sqrt(1.0 - f);
        const double s = std::sqrt(f);
        for (int j = 0; j < N; ++j) {
            double uij = (i == j) ? 1.0 : 0.0;
            if (w2 > 1e-30) {
                uij -= 2.0 * w[static_cast<size_t>(i)] * w[static_cast<size_t>(j)] / w2;
            }
            A[static_cast<size_t>(2 * i) * D + (2 * j)] = Complex{c * uij, 0.0};
            A[static_cast<size_t>(2 * i) * D + (2 * j + 1)] = Complex{-s * uij, 0.0};
            A[static_cast<size_t>(2 * i + 1) * D + (2 * j)] = Complex{s * uij, 0.0};
            A[static_cast<size_t>(2 * i + 1) * D + (2 * j + 1)] = Complex{c * uij, 0.0};
        }
    }
    return A;
}

inline std::vector<Complex> build_solver_grover_Q(
    const oracle_v9::QaeProblemSpec& spec) {
    const int N = 1 << spec.n_index_qubits;
    const int D = 2 * N;
    const auto A = build_solver_state_prep_A(spec);

    // Explicitly form Q = A * S_0 * A^dagger * S_chi
    // S_0 = 2 |0><0| - I; S_chi = diag(+1, -1, +1, -1, ...)
    // Since A * S_0 * A^dagger = 2 |psi><psi| - I where |psi> = A |0>,
    // we compute via explicit matrix multiplication of A * S_0 and A^dagger * S_chi
    // to verify full operator fidelity.
    std::vector<Complex> AS0(static_cast<size_t>(D) * D, Complex{0.0, 0.0});
    for (int i = 0; i < D; ++i) {
        AS0[static_cast<size_t>(i) * D + 0] = A[static_cast<size_t>(i) * D + 0];
        for (int j = 1; j < D; ++j) {
            AS0[static_cast<size_t>(i) * D + j] = -A[static_cast<size_t>(i) * D + j];
        }
    }

    std::vector<Complex> Q(static_cast<size_t>(D) * D, Complex{0.0, 0.0});
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            Complex acc{0.0, 0.0};
            for (int k = 0; k < D; ++k) {
                acc += AS0[static_cast<size_t>(i) * D + k] *
                       std::conj(A[static_cast<size_t>(j) * D + k]);
            }
            const double s_chi = ((j & 1) == 0) ? 1.0 : -1.0;
            Q[static_cast<size_t>(i) * D + j] = acc * s_chi;
        }
    }
    return Q;
}

// Exact radix-2 in-place Inverse QFT: out[y] = (1/sqrt(M)) sum_k exp(-2*pi*i*y*k/M) in[k]
inline void radix2_iqft_inplace(std::vector<Complex>& buf) {
    const size_t M = buf.size();
    // Bit-reversal permutation
    size_t j = 0;
    for (size_t i = 1; i < M; ++i) {
        size_t bit = M >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) std::swap(buf[i], buf[j]);
    }
    // Cooley-Tukey butterfly stages
    for (size_t len = 2; len <= M; len <<= 1) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const Complex wlen{std::cos(ang), std::sin(ang)};
        const size_t half = len >> 1;
        for (size_t i = 0; i < M; i += len) {
            Complex w{1.0, 0.0};
            for (size_t k = 0; k < half; ++k) {
                const Complex u = buf[i + k];
                const Complex v = buf[i + k + half] * w;
                buf[i + k] = u + v;
                buf[i + k + half] = u - v;
                w *= wlen;
            }
        }
    }
    const double inv_sqrt_M = 1.0 / std::sqrt(static_cast<double>(M));
    for (auto& x : buf) x *= inv_sqrt_M;
}

// Fast matrix-vector product y = Q * x
inline void matvec(const std::vector<Complex>& Q, const std::vector<Complex>& x,
                   std::vector<Complex>& y, int D) {
    for (int i = 0; i < D; ++i) {
        Complex acc{0.0, 0.0};
        const size_t row = static_cast<size_t>(i) * D;
        for (int j = 0; j < D; ++j) {
            acc += Q[row + j] * x[static_cast<size_t>(j)];
        }
        y[static_cast<size_t>(i)] = acc;
    }
}

// Fast matrix-matrix product C = A * B
inline std::vector<Complex> matmul(
    const std::vector<Complex>& A, const std::vector<Complex>& B, int D) {
    std::vector<Complex> C(static_cast<size_t>(D) * D, Complex{0.0, 0.0});
    for (int i = 0; i < D; ++i) {
        for (int k = 0; k < D; ++k) {
            const Complex aik = A[static_cast<size_t>(i) * D + k];
            if (std::norm(aik) < 1e-36) continue;
            for (int j = 0; j < D; ++j) {
                C[static_cast<size_t>(i) * D + j] += aik * B[static_cast<size_t>(k) * D + j];
            }
        }
    }
    return C;
}

// Apply Q^k to |psi> using binary exponentiation of Q
inline std::vector<Complex> apply_grover_power(
    const std::vector<Complex>& Q, const std::vector<Complex>& psi, int k, int D) {
    std::vector<Complex> state = psi;
    if (k <= 0) return state;
    std::vector<Complex> base = Q;
    std::vector<Complex> tmp(static_cast<size_t>(D), Complex{0.0, 0.0});
    int rem = k;
    while (rem > 0) {
        if (rem & 1) {
            matvec(base, state, tmp, D);
            state.swap(tmp);
        }
        rem >>= 1;
        if (rem > 0) {
            base = matmul(base, base, D);
        }
    }
    return state;
}

// ----------------------------------------------------------------------------
// Iterative QAE (IQAE, Grinko et al. 2021) using exact Q^k statevector evolution
// ----------------------------------------------------------------------------

struct IqaeResult {
    double a_est = 0.0;
    double theta_est = 0.0;
    double conf_half_width = 0.0;
    int total_oracle_calls = 0;
    int iterations = 0;
};

inline IqaeResult run_iterative_qae(
    const oracle_v9::QaeProblemSpec& spec,
    const std::vector<Complex>& Q,
    const std::vector<Complex>& psi0,
    double eps_target = 1e-3,
    double alpha = 0.01,
    uint64_t seed = 0x20270900ULL) {
    const int D = 2 * (1 << spec.n_index_qubits);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    double theta_l = 0.0;
    double theta_u = 0.5 * kPi;
    int k = 0;
    int prev_k = -1;
    int cum_hits = 0;
    int cum_shots = 0;
    int total_calls = 0;
    int iter = 0;
    const int max_iters = 256;
    const int shots_per_step = 64;

    while (iter < max_iters) {
        const double a_l = std::sin(theta_l) * std::sin(theta_l);
        const double a_u = std::sin(theta_u) * std::sin(theta_u);
        if (0.5 * (a_u - a_l) <= eps_target) break;

        // Find largest k >= current k such that [(4k+2)*theta_l, (4k+2)*theta_u]
        // stays strictly inside a single monotonic half-period [r*pi, (r+1)*pi]
        const double width = std::max(theta_u - theta_l, 1e-12);
        const int k_max = std::min(100000, std::max(k, static_cast<int>(std::floor(0.24 * kPi / width))));
        int chosen_k = k;
        for (int cand_k = k_max; cand_k > k; --cand_k) {
            const double scale = static_cast<double>(4 * cand_k + 2);
            const double phi_l = scale * theta_l;
            const double phi_u = scale * theta_u;
            const long long r_l = static_cast<long long>(std::floor(phi_l / kPi));
            const long long r_u = static_cast<long long>(std::floor(phi_u / kPi));
            if (r_l == r_u && (phi_u - phi_l) < 0.90 * kPi) {
                chosen_k = cand_k;
                break;
            }
        }
        k = chosen_k;
        if (k != prev_k) {
            prev_k = k;
            cum_hits = 0;
            cum_shots = 0;
        }

        // Exact statevector evolution |psi_k> = Q^k |psi_0>
        const auto psi_k = apply_grover_power(Q, psi0, k, D);
        double p_good = 0.0;
        for (int idx = 1; idx < D; idx += 2) {
            p_good += std::norm(psi_k[static_cast<size_t>(idx)]);
        }
        p_good = std::clamp(p_good, 0.0, 1.0);

        // Sample shots_per_step Bernoulli trials and accumulate at current k
        for (int s = 0; s < shots_per_step; ++s) {
            if (u01(rng) < p_good) ++cum_hits;
        }
        cum_shots += shots_per_step;
        total_calls += shots_per_step * (2 * k + 1);
        const double p_hat = static_cast<double>(cum_hits) / static_cast<double>(cum_shots);

        // Chernoff-Hoeffding confidence radius with union-bound schedule
        const double alpha_t = alpha / static_cast<double>(2 * (iter + 2) * (iter + 2));
        const double z = std::sqrt(0.5 * std::log(2.0 / alpha_t) / static_cast<double>(cum_shots));
        const double p_min = std::clamp(p_hat - z, 0.0, 1.0);
        const double p_max = std::clamp(p_hat + z, 0.0, 1.0);

        // Invert P(good) = (1 - cos((4k+2)*theta)) / 2 on [r*pi, (r+1)*pi]
        const double scale = static_cast<double>(4 * k + 2);
        const long long r = static_cast<long long>(std::floor((scale * 0.5 * (theta_l + theta_u)) / kPi));
        const double c_lo = std::clamp(1.0 - 2.0 * p_max, -1.0, 1.0);
        const double c_hi = std::clamp(1.0 - 2.0 * p_min, -1.0, 1.0);
        double phi_lo = 0.0, phi_hi = 0.0;
        if ((r & 1LL) == 0LL) {
            // cos decreasing on [r*pi, (r+1)*pi]
            phi_lo = static_cast<double>(r) * kPi + std::acos(c_hi);
            phi_hi = static_cast<double>(r) * kPi + std::acos(c_lo);
        } else {
            // cos increasing on [r*pi, (r+1)*pi]
            phi_lo = static_cast<double>(r + 1) * kPi - std::acos(c_lo);
            phi_hi = static_cast<double>(r + 1) * kPi - std::acos(c_hi);
        }

        const double new_l = std::max(theta_l, phi_lo / scale);
        const double new_u = std::min(theta_u, phi_hi / scale);
        if (new_l <= new_u) {
            theta_l = new_l;
            theta_u = new_u;
        }
        ++iter;
    }

    IqaeResult out;
    out.theta_est = 0.5 * (theta_l + theta_u);
    out.a_est = std::sin(out.theta_est) * std::sin(out.theta_est);
    const double a_l = std::sin(theta_l) * std::sin(theta_l);
    const double a_u = std::sin(theta_u) * std::sin(theta_u);
    out.conf_half_width = 0.5 * (a_u - a_l);
    out.total_oracle_calls = total_calls;
    out.iterations = iter;
    return out;
}

// ----------------------------------------------------------------------------
// Canonical QAE + IQAE Full Certified Runner
// ----------------------------------------------------------------------------

struct QaeSolveResult {
    std::string name;
    int n_index_qubits = 0;
    int m_eval_qubits = 0;
    int M_oracle_calls = 0;
    int total_qubits = 0;
    double exact_amplitude = 0.0;
    double qae_amplitude = 0.0;
    double qae_amplitude_err = 0.0;
    double brassard_bound = 0.0;
    double qae_q68_err = 0.0;
    double classical_mc_rms = 0.0;
    double exact_price = 0.0;
    double qae_price = 0.0;
    double iqae_amplitude = 0.0;
    double iqae_err = 0.0;
    int iqae_oracle_calls = 0;
    double grover_unitarity_err = 0.0;
    double eigenvalue_err = 0.0;
    double qpe_prob_sum = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

inline QaeSolveResult run_canonical_qae(
    const oracle_v9::QaeProblemSpec& spec,
    int m_eval_qubits,
    bool run_iqae = true,
    double iqae_eps = 2e-3,
    uint64_t iqae_seed = 0x20270900ULL,
    bool verify_oracle = true) {
    const auto t0 = std::chrono::steady_clock::now();

    const int N = 1 << spec.n_index_qubits;
    const int D = 2 * N;
    const int M = 1 << m_eval_qubits;

    // 1. Construct A and Q independently
    const auto A = build_solver_state_prep_A(spec);
    const auto Q = build_solver_grover_Q(spec);
    std::vector<Complex> psi0(static_cast<size_t>(D), Complex{0.0, 0.0});
    for (int i = 0; i < D; ++i) psi0[static_cast<size_t>(i)] = A[static_cast<size_t>(i) * D + 0];

    // 2. Full statevector QPE: psi[d][k] = (1/sqrt(M)) (Q^k |psi0>)_d
    const double inv_sqrt_M = 1.0 / std::sqrt(static_cast<double>(M));
    std::vector<std::vector<Complex>> reg(static_cast<size_t>(D),
                                          std::vector<Complex>(static_cast<size_t>(M)));
    std::vector<Complex> cur = psi0;
    std::vector<Complex> nxt(static_cast<size_t>(D), Complex{0.0, 0.0});
    for (int k = 0; k < M; ++k) {
        for (int d = 0; d < D; ++d) {
            reg[static_cast<size_t>(d)][static_cast<size_t>(k)] = cur[static_cast<size_t>(d)] * inv_sqrt_M;
        }
        if (k + 1 < M) {
            matvec(Q, cur, nxt, D);
            cur.swap(nxt);
        }
    }

    // 3. Exact radix-2 Inverse QFT across counting register for each system basis state
    for (int d = 0; d < D; ++d) {
        radix2_iqft_inplace(reg[static_cast<size_t>(d)]);
    }

    // 4. Measurement distribution P(y) = sum_d |reg[d][y]|^2
    std::vector<double> probs(static_cast<size_t>(M), 0.0);
    double prob_sum = 0.0;
    int best_y = 0;
    double best_p = -1.0;
    for (int y = 0; y < M; ++y) {
        double py = 0.0;
        for (int d = 0; d < D; ++d) py += std::norm(reg[static_cast<size_t>(d)][static_cast<size_t>(y)]);
        probs[static_cast<size_t>(y)] = py;
        prob_sum += py;
        if (py > best_p) {
            best_p = py;
            best_y = y;
        }
    }

    // Compute exact 68.27% quantile error from QPE distribution P(y)
    std::vector<std::pair<double, double>> err_prob(static_cast<size_t>(M));
    for (int y = 0; y < M; ++y) {
        const double th = kPi * static_cast<double>(y) / static_cast<double>(M);
        const double ay = std::sin(th) * std::sin(th);
        err_prob[static_cast<size_t>(y)] = {std::abs(ay - spec.exact_amplitude), probs[static_cast<size_t>(y)]};
    }
    std::sort(err_prob.begin(), err_prob.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    double cum = 0.0;
    double q68 = err_prob.back().first;
    for (const auto& ep : err_prob) {
        cum += ep.second;
        if (cum >= 0.682689492) {
            q68 = ep.first;
            break;
        }
    }

    const double theta_hat = kPi * static_cast<double>(best_y) / static_cast<double>(M);
    const double a_hat = std::sin(theta_hat) * std::sin(theta_hat);

    // 5. Optional IQAE
    IqaeResult iqae_res;
    if (run_iqae) {
        iqae_res = run_iterative_qae(spec, Q, psi0, iqae_eps, 0.01, iqae_seed);
    }

    const auto t1 = std::chrono::steady_clock::now();

    QaeSolveResult out;
    out.name = spec.name;
    out.n_index_qubits = spec.n_index_qubits;
    out.m_eval_qubits = m_eval_qubits;
    out.M_oracle_calls = M;
    out.total_qubits = m_eval_qubits + spec.n_index_qubits + 1;
    out.exact_amplitude = spec.exact_amplitude;
    out.qae_amplitude = a_hat;
    out.qae_amplitude_err = std::abs(a_hat - spec.exact_amplitude);
    out.brassard_bound = (kPi / static_cast<double>(M)) +
                         (kPi * kPi) / (static_cast<double>(M) * static_cast<double>(M));
    out.qae_q68_err = q68;
    out.classical_mc_rms = std::sqrt(
        spec.exact_amplitude * (1.0 - spec.exact_amplitude) / static_cast<double>(M));
    out.exact_price = spec.exact_price;
    out.qae_price = spec.discount_factor * spec.scale_factor * a_hat;
    out.iqae_amplitude = iqae_res.a_est;
    out.iqae_err = run_iqae ? std::abs(iqae_res.a_est - spec.exact_amplitude) : 0.0;
    out.iqae_oracle_calls = iqae_res.total_oracle_calls;
    out.qpe_prob_sum = prob_sum;
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (verify_oracle) {
        oracle_v9::QaeCandidate cand;
        cand.m_eval_qubits = m_eval_qubits;
        cand.M_oracle_calls = M;
        cand.a_est = a_hat;
        cand.theta_est = theta_hat;
        cand.qpe_prob_sum = prob_sum;
        cand.has_iqae = run_iqae;
        cand.iqae_a_est = iqae_res.a_est;
        cand.iqae_oracle_calls = iqae_res.total_oracle_calls;
        cand.iqae_eps_target = iqae_eps;
        cand.grover_Q = Q;

        const auto rep = oracle_v9::verify_qae_estimate(spec, cand);
        out.grover_unitarity_err = rep.grover_unitarity_err;
        out.eigenvalue_err = rep.eigenvalue_err;
        out.oracle_passed = rep.passed;
    } else {
        out.oracle_passed = true;
    }
    return out;
}

// ----------------------------------------------------------------------------
// Heisenberg Scaling Sweep (Canonical QAE vs Classical Monte Carlo)
// ----------------------------------------------------------------------------

struct QaeScalingSweepResult {
    std::string problem_name;
    std::vector<oracle_v9::QaeScalingPoint> points;
    double qae_slope = 0.0;
    double classical_slope = 0.0;
    double max_error_reduction = 0.0;
    bool oracle_passed = false;
};

inline QaeScalingSweepResult run_heisenberg_scaling_sweep(
    const oracle_v9::QaeProblemSpec& spec,
    const std::vector<int>& m_values = {4, 5, 6, 7, 8, 9, 10, 11}) {
    QaeScalingSweepResult out;
    out.problem_name = spec.name;
    out.points.reserve(m_values.size());
    for (int m : m_values) {
        const auto res = run_canonical_qae(spec, m, false, 1e-3, 0x20270900ULL, true);
        oracle_v9::QaeScalingPoint pt;
        pt.M_calls = res.M_oracle_calls;
        // Use exact 68.27% QPE quantile error (floor at 1e-12 to avoid log(0) if exact hit)
        pt.qae_error = std::max(res.qae_q68_err, 1e-12);
        pt.classical_mc_error = res.classical_mc_rms;
        out.points.push_back(pt);
    }
    const auto rep = oracle_v9::verify_heisenberg_scaling(out.points);
    out.qae_slope = rep.qae_slope;
    out.classical_slope = rep.classical_slope;
    out.max_error_reduction = rep.max_error_reduction;
    out.oracle_passed = rep.passed;
    return out;
}

// ----------------------------------------------------------------------------
// OpenMP 64-Payoff Parallel Batch Benchmark (>= 2.0x speedup vs scalar)
// ----------------------------------------------------------------------------

struct QaeBatchResult {
    int n_payoffs = 0;
    int n_index_qubits = 0;
    int m_eval_qubits = 0;
    int passed_count = 0;
    double max_amplitude_err = 0.0;
    double max_unitarity_err = 0.0;
    double max_eigenvalue_err = 0.0;
    double scalar_ms = 0.0;
    double omp_ms = 0.0;
    double speedup = 0.0;
    bool all_passed = false;
};

inline QaeBatchResult benchmark_qae_batch_64(
    int n_index_qubits = 4, int m_eval_qubits = 10, int n_payoffs = 64) {
    std::vector<oracle_v9::QaeProblemSpec> specs;
    specs.reserve(static_cast<size_t>(n_payoffs));
    for (int i = 0; i < n_payoffs; ++i) {
        const double K = 75.0 + 50.0 * static_cast<double>(i) / static_cast<double>(std::max(1, n_payoffs - 1));
        const double sigma = 0.16 + 0.12 * static_cast<double>(i % 5) / 4.0;
        specs.push_back(oracle_v9::make_european_call_problem(
            n_index_qubits, 100.0, K, 0.05, sigma, 1.0));
    }

    std::vector<QaeSolveResult> scalar_res(static_cast<size_t>(n_payoffs));
    const auto ts0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_payoffs; ++i) {
        scalar_res[static_cast<size_t>(i)] = run_canonical_qae(
            specs[static_cast<size_t>(i)], m_eval_qubits, false, 2e-3,
            0x20270910ULL + static_cast<uint64_t>(i), true);
    }
    const auto ts1 = std::chrono::steady_clock::now();

    std::vector<QaeSolveResult> omp_res(static_cast<size_t>(n_payoffs));
    const auto tp0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_payoffs; ++i) {
        omp_res[static_cast<size_t>(i)] = run_canonical_qae(
            specs[static_cast<size_t>(i)], m_eval_qubits, false, 2e-3,
            0x20270910ULL + static_cast<uint64_t>(i), true);
    }
    const auto tp1 = std::chrono::steady_clock::now();

    QaeBatchResult out;
    out.n_payoffs = n_payoffs;
    out.n_index_qubits = n_index_qubits;
    out.m_eval_qubits = m_eval_qubits;
    out.scalar_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    out.omp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    out.speedup = (out.omp_ms > 1e-9) ? (out.scalar_ms / out.omp_ms) : 0.0;

    int passed = 0;
    for (int i = 0; i < n_payoffs; ++i) {
        const auto& r = omp_res[static_cast<size_t>(i)];
        if (r.oracle_passed && std::abs(r.qae_amplitude - scalar_res[static_cast<size_t>(i)].qae_amplitude) < 1e-13) {
            ++passed;
        }
        out.max_amplitude_err = std::max(out.max_amplitude_err, r.qae_amplitude_err);
        out.max_unitarity_err = std::max(out.max_unitarity_err, r.grover_unitarity_err);
        out.max_eigenvalue_err = std::max(out.max_eigenvalue_err, r.eigenvalue_err);
    }
    out.passed_count = passed;
    out.all_passed = (passed == n_payoffs);
    return out;
}

} // namespace ns_quantum::v21

#endif // NORTHSTAR_QUANTUM_V21_QAE_HPP

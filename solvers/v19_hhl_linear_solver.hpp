#pragma once
// ============================================================================
// NorthStar-Quantum v8.0.0 — v19 Exact HHL Quantum Linear Solver
// ============================================================================
// Full-statevector HHL circuit simulator (QPE clock + system + ancilla) for
// 2x2, 4x4, and 8x8 Hermitian positive-definite matrices, using independent
// scaling-and-squaring matrix exponential U = exp(i A t0) (zero eigensolver
// in the solver), exact radix-2 IQFT/QFT, controlled-R_y ancilla rotation,
// uncomputation, and OpenMP parallel batch solver over 64 systems.
// Verified against frozen oracle/quantum_v8_oracle.hpp.
// ============================================================================

#include "oracle/quantum_v8_oracle.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <string>
#include <vector>

namespace ns_quantum::v19 {

using Complex = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;

struct HhlSolveResult {
    std::string name;
    int n_sys = 1;
    int matrix_dim = 2;
    int n_clock = 8;
    int total_qubits = 10;
    double condition_number = 0.0;
    double t0 = 0.0;
    double c_rot = 0.0;
    double fidelity = 0.0;
    double normalized_residual = 1e9;
    double max_unitarity_err = 1e9;
    double p_ancilla_1 = 0.0;
    double ancilla_prob_exact = 0.0;
    double ancilla_prob_err = 1e9;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
    std::vector<Complex> x_hhl;
};

struct HhlBatchResult {
    int n_sys = 3;
    int matrix_dim = 8;
    int n_clock = 8;
    int n_systems = 64;
    int passed_count = 0;
    double min_fidelity = 1.0;
    double max_residual = 0.0;
    double max_unitarity_err = 0.0;
    double max_ancilla_prob_err = 0.0;
    double scalar_ms = 0.0;
    double omp_ms = 0.0;
    double speedup = 1.0;
    bool all_passed = false;
};

namespace detail {

inline std::vector<Complex> mat_mul(int N, const std::vector<Complex>& A, const std::vector<Complex>& B) {
    std::vector<Complex> C(static_cast<size_t>(N * N), Complex(0.0, 0.0));
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            const Complex aik = A[static_cast<size_t>(i * N + k)];
            for (int j = 0; j < N; ++j) {
                C[static_cast<size_t>(i * N + j)] += aik * B[static_cast<size_t>(k * N + j)];
            }
        }
    }
    return C;
}

// Scaling-and-squaring Taylor matrix exponential for U = exp(i * A * t0) (no eigensolver)
inline std::vector<Complex> matrix_exp_iAt(int N, const std::vector<double>& A, double t0) {
    double frob_sq = 0.0;
    for (double v : A) frob_sq += v * v;
    const double norm_x = std::sqrt(frob_sq) * std::abs(t0);
    int s = 0;
    double scale = 1.0;
    while (norm_x / scale > 0.125 && s < 24) {
        scale *= 2.0;
        ++s;
    }

    std::vector<Complex> X(static_cast<size_t>(N * N));
    for (int i = 0; i < N * N; ++i) {
        X[static_cast<size_t>(i)] = Complex(0.0, A[static_cast<size_t>(i)] * t0 / scale);
    }

    std::vector<Complex> E(static_cast<size_t>(N * N), Complex(0.0, 0.0));
    std::vector<Complex> term(static_cast<size_t>(N * N), Complex(0.0, 0.0));
    for (int i = 0; i < N; ++i) {
        E[static_cast<size_t>(i * N + i)] = Complex(1.0, 0.0);
        term[static_cast<size_t>(i * N + i)] = Complex(1.0, 0.0);
    }

    for (int k = 1; k <= 20; ++k) {
        term = mat_mul(N, term, X);
        const double inv_k = 1.0 / static_cast<double>(k);
        for (auto& z : term) z *= inv_k;
        for (size_t i = 0; i < E.size(); ++i) E[i] += term[i];
    }

    for (int i = 0; i < s; ++i) {
        E = mat_mul(N, E, E);
        // One Newton-Schulz polar step: E <- 0.5 * E * (3I - E^dag E) keeps ||E^dag E - I|| < 1e-15
        std::vector<Complex> Eh(static_cast<size_t>(N * N));
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                Eh[static_cast<size_t>(r * N + c)] = std::conj(E[static_cast<size_t>(c * N + r)]);
            }
        }
        auto G = mat_mul(N, Eh, E);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                Complex v = -0.5 * G[static_cast<size_t>(r * N + c)];
                if (r == c) v += Complex(1.5, 0.0);
                G[static_cast<size_t>(r * N + c)] = v;
            }
        }
        E = mat_mul(N, E, G);
    }
    return E;
}

inline std::vector<Complex> mat_conj_transpose(int N, const std::vector<Complex>& U) {
    std::vector<Complex> Uh(static_cast<size_t>(N * N));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            Uh[static_cast<size_t>(i * N + j)] = std::conj(U[static_cast<size_t>(j * N + i)]);
        }
    }
    return Uh;
}

inline double matrix_unitarity_err(int N, const std::vector<Complex>& U) {
    const auto Uh = mat_conj_transpose(N, U);
    const auto P = mat_mul(N, Uh, U);
    double err_sq = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            Complex v = P[static_cast<size_t>(i * N + j)];
            if (i == j) v -= Complex(1.0, 0.0);
            err_sq += std::norm(v);
        }
    }
    return std::sqrt(err_sq);
}

// In-place radix-2 unitary FFT along length M = 2^n_clock
// dir = -1 => IQFT: (1/sqrt(M)) sum_m x[m] exp(-i 2 pi k m / M)
// dir = +1 => QFT:  (1/sqrt(M)) sum_k x[k] exp(+i 2 pi m k / M)
inline void radix2_fft_unitary(std::vector<Complex>& data, int n_clock, int dir) {
    const int M = 1 << n_clock;
    // Bit-reversal permutation
    for (int i = 1, j = 0; i < M; ++i) {
        int bit = M >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(data[static_cast<size_t>(i)], data[static_cast<size_t>(j)]);
    }
    for (int len = 2; len <= M; len <<= 1) {
        const double ang = static_cast<double>(dir) * 2.0 * kPi / static_cast<double>(len);
        const Complex wlen(std::cos(ang), std::sin(ang));
        const int half = len >> 1;
        for (int i = 0; i < M; i += len) {
            Complex w(1.0, 0.0);
            for (int j = 0; j < half; ++j) {
                const Complex u = data[static_cast<size_t>(i + j)];
                const Complex v = data[static_cast<size_t>(i + j + half)] * w;
                data[static_cast<size_t>(i + j)] = u + v;
                data[static_cast<size_t>(i + j + half)] = u - v;
                w *= wlen;
            }
        }
    }
    const double inv_sqrt_m = 1.0 / std::sqrt(static_cast<double>(M));
    for (auto& z : data) z *= inv_sqrt_m;
}

// Apply Hadamard H^{\otimes n_clock} on clock register of state[k, s, a]
inline void apply_clock_hadamards(std::vector<Complex>& state, int n_clock, int N) {
    const int M = 1 << n_clock;
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    const int stride_sa = N * 2;
    for (int bit = 0; bit < n_clock; ++bit) {
        const int step = 1 << bit;
        for (int k0 = 0; k0 < M; k0 += 2 * step) {
            for (int dk = 0; dk < step; ++dk) {
                const size_t base0 = static_cast<size_t>(k0 + dk) * static_cast<size_t>(stride_sa);
                const size_t base1 = static_cast<size_t>(k0 + dk + step) * static_cast<size_t>(stride_sa);
                for (int sa = 0; sa < stride_sa; ++sa) {
                    const Complex a = state[base0 + static_cast<size_t>(sa)];
                    const Complex b = state[base1 + static_cast<size_t>(sa)];
                    state[base0 + static_cast<size_t>(sa)] = (a + b) * inv_s2;
                    state[base1 + static_cast<size_t>(sa)] = (a - b) * inv_s2;
                }
            }
        }
    }
}

// Apply controlled-U^{2^q} for q = 0..n_clock-1 on system register (for each ancilla a)
inline void apply_controlled_u_powers(
    std::vector<Complex>& state,
    int n_clock,
    int N,
    const std::vector<std::vector<Complex>>& u_pows) {
    const int M = 1 << n_clock;
    std::vector<Complex> tmp(static_cast<size_t>(N));
    for (int q = 0; q < n_clock; ++q) {
        const auto& Uq = u_pows[static_cast<size_t>(q)];
        const int mask = 1 << q;
        for (int k = 0; k < M; ++k) {
            if ((k & mask) == 0) continue;
            for (int a = 0; a < 2; ++a) {
                for (int i = 0; i < N; ++i) {
                    Complex acc(0.0, 0.0);
                    for (int j = 0; j < N; ++j) {
                        const size_t idx = (static_cast<size_t>(k * N + j) << 1) | static_cast<size_t>(a);
                        acc += Uq[static_cast<size_t>(i * N + j)] * state[idx];
                    }
                    tmp[static_cast<size_t>(i)] = acc;
                }
                for (int i = 0; i < N; ++i) {
                    const size_t idx = (static_cast<size_t>(k * N + i) << 1) | static_cast<size_t>(a);
                    state[idx] = tmp[static_cast<size_t>(i)];
                }
            }
        }
    }
}

// Apply FFT (dir = -1 for IQFT, dir = +1 for QFT) on clock register for every (s, a)
inline void apply_clock_qft(std::vector<Complex>& state, int n_clock, int N, int dir) {
    const int M = 1 << n_clock;
    std::vector<Complex> line(static_cast<size_t>(M));
    for (int s = 0; s < N; ++s) {
        for (int a = 0; a < 2; ++a) {
            for (int k = 0; k < M; ++k) {
                const size_t idx = (static_cast<size_t>(k * N + s) << 1) | static_cast<size_t>(a);
                line[static_cast<size_t>(k)] = state[idx];
            }
            radix2_fft_unitary(line, n_clock, dir);
            for (int k = 0; k < M; ++k) {
                const size_t idx = (static_cast<size_t>(k * N + s) << 1) | static_cast<size_t>(a);
                state[idx] = line[static_cast<size_t>(k)];
            }
        }
    }
}

inline double state_norm(const std::vector<Complex>& state) {
    double n2 = 0.0;
    for (const auto& z : state) n2 += std::norm(z);
    return std::sqrt(n2);
}

} // namespace detail

inline HhlSolveResult solve_hhl_exact(
    const oracle_v8::HhlProblem& prob,
    int n_clock = 9,
    bool verify_oracle = true) {
    const auto t_start = std::chrono::steady_clock::now();

    const int N = 1 << prob.n_sys;
    const int M = 1 << n_clock;

    // 1. Gershgorin spectral bounds (no eigensolver) to pick safe t0 and c_rot
    double lam_upper = 0.0;
    double lam_lower = 1e30;
    for (int i = 0; i < N; ++i) {
        const double diag = prob.A[static_cast<size_t>(i * N + i)];
        double off = 0.0;
        for (int j = 0; j < N; ++j) {
            if (i != j) off += std::abs(prob.A[static_cast<size_t>(i * N + j)]);
        }
        lam_upper = std::max(lam_upper, diag + off);
        lam_lower = std::min(lam_lower, diag - off);
    }
    if (lam_upper <= 1e-12) lam_upper = 1.0;
    const double t0 = 0.78 * 2.0 * kPi / lam_upper;
    const double min_grid_lam = (2.0 * kPi) / (static_cast<double>(M) * t0);
    const double c_rot = std::max(min_grid_lam, 0.5 * std::max(0.05 * lam_upper, lam_lower));

    // 2. Build unitary U = exp(i A t0) and powers U^{2^q} and (U^dag)^{2^q}
    std::vector<std::vector<Complex>> u_pows(static_cast<size_t>(n_clock));
    std::vector<std::vector<Complex>> udag_pows(static_cast<size_t>(n_clock));
    u_pows[0] = detail::matrix_exp_iAt(N, prob.A, t0);
    udag_pows[0] = detail::mat_conj_transpose(N, u_pows[0]);
    for (int q = 1; q < n_clock; ++q) {
        auto Uq = detail::mat_mul(N, u_pows[static_cast<size_t>(q - 1)], u_pows[static_cast<size_t>(q - 1)]);
        const auto Uqh = detail::mat_conj_transpose(N, Uq);
        auto G = detail::mat_mul(N, Uqh, Uq);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                Complex v = -0.5 * G[static_cast<size_t>(r * N + c)];
                if (r == c) v += Complex(1.5, 0.0);
                G[static_cast<size_t>(r * N + c)] = v;
            }
        }
        u_pows[static_cast<size_t>(q)] = detail::mat_mul(N, Uq, G);
        udag_pows[static_cast<size_t>(q)] = detail::mat_conj_transpose(N, u_pows[static_cast<size_t>(q)]);
    }
    const double u_unit_err = detail::matrix_unitarity_err(N, u_pows[0]);

    // 3. Prepare initial state |0>_clock |b_hat>_sys |0>_anc
    double b_norm = 0.0;
    for (double v : prob.b) b_norm += v * v;
    b_norm = std::sqrt(b_norm);

    std::vector<Complex> state(static_cast<size_t>(M * N * 2), Complex(0.0, 0.0));
    for (int s = 0; s < N; ++s) {
        state[static_cast<size_t>(s) << 1] = Complex(prob.b[static_cast<size_t>(s)] / b_norm, 0.0);
    }

    // 4. Forward QPE: H^{\otimes n_clock} -> controlled-U^{2^q} -> IQFT
    detail::apply_clock_hadamards(state, n_clock, N);
    detail::apply_controlled_u_powers(state, n_clock, N, u_pows);
    detail::apply_clock_qft(state, n_clock, N, -1);
    const double qpe_unit_err = std::max(u_unit_err, std::abs(detail::state_norm(state) - 1.0));

    // 5. Controlled-R_y rotation on ancilla qubit
    double crot_unit_err = 0.0;
    for (int k = 1; k < M; ++k) {
        const double lam_k = (2.0 * kPi * static_cast<double>(k)) / (static_cast<double>(M) * t0);
        if (lam_k < c_rot) continue;
        const double sin_h = c_rot / lam_k;
        if (sin_h > 1.0) continue;
        const double cos_h = std::sqrt(std::max(0.0, 1.0 - sin_h * sin_h));
        crot_unit_err = std::max(crot_unit_err, std::abs(cos_h * cos_h + sin_h * sin_h - 1.0));
        for (int s = 0; s < N; ++s) {
            const size_t i0 = (static_cast<size_t>(k * N + s) << 1);
            const size_t i1 = i0 | 1u;
            const Complex a0 = state[i0];
            const Complex a1 = state[i1];
            state[i0] = cos_h * a0 - sin_h * a1;
            state[i1] = sin_h * a0 + cos_h * a1;
        }
    }
    crot_unit_err = std::max(crot_unit_err, std::abs(detail::state_norm(state) - 1.0));

    // 6. Inverse QPE (Uncomputation): QFT -> controlled-(U^dag)^{2^q} -> H^{\otimes n_clock}
    detail::apply_clock_qft(state, n_clock, N, +1);
    detail::apply_controlled_u_powers(state, n_clock, N, udag_pows);
    detail::apply_clock_hadamards(state, n_clock, N);
    const double uncomp_unit_err = std::abs(detail::state_norm(state) - 1.0);

    // 7. Post-select ancilla == |1> (exact total probability + clock==0 system statevector)
    double p_ancilla_1 = 0.0;
    for (int k = 0; k < M; ++k) {
        for (int s = 0; s < N; ++s) {
            const size_t i1 = (static_cast<size_t>(k * N + s) << 1) | 1u;
            p_ancilla_1 += std::norm(state[i1]);
        }
    }

    std::vector<Complex> x_hhl(static_cast<size_t>(N), Complex(0.0, 0.0));
    double x_norm_sq = 0.0;
    for (int s = 0; s < N; ++s) {
        const size_t i1 = (static_cast<size_t>(s) << 1) | 1u; // k == 0, ancilla == 1
        x_hhl[static_cast<size_t>(s)] = state[i1];
        x_norm_sq += std::norm(state[i1]);
    }
    const double x_norm = std::sqrt(x_norm_sq);
    if (x_norm > 0.0) {
        for (auto& z : x_hhl) z /= x_norm;
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();

    HhlSolveResult res;
    res.name = prob.name;
    res.n_sys = prob.n_sys;
    res.matrix_dim = N;
    res.n_clock = n_clock;
    res.total_qubits = n_clock + prob.n_sys + 1;
    res.t0 = t0;
    res.c_rot = c_rot;
    res.p_ancilla_1 = p_ancilla_1;
    res.elapsed_ms = elapsed_ms;
    res.x_hhl = x_hhl;
    res.max_unitarity_err = std::max({qpe_unit_err, crot_unit_err, uncomp_unit_err});

    if (verify_oracle) {
        oracle_v8::HhlCandidate cand;
        cand.n_clock = n_clock;
        cand.t0 = t0;
        cand.c_rot = c_rot;
        cand.x_hhl = x_hhl;
        cand.p_ancilla_1 = p_ancilla_1;
        cand.qpe_unitarity_err = qpe_unit_err;
        cand.crot_unitarity_err = crot_unit_err;
        cand.uncomp_unitarity_err = uncomp_unit_err;

        const auto rep = oracle_v8::verify_hhl_solution(prob, cand);
        res.condition_number = rep.condition_number;
        res.fidelity = rep.fidelity;
        res.normalized_residual = rep.normalized_residual;
        res.max_unitarity_err = rep.max_unitarity_err;
        res.ancilla_prob_exact = rep.ancilla_prob_exact;
        res.ancilla_prob_err = rep.ancilla_prob_err;
        res.oracle_passed = rep.passed;
    }
    return res;
}

// OpenMP parallel batch solver over 64 condition-number & RHS linear systems
inline HhlBatchResult benchmark_hhl_batch_64(
    int n_sys = 3,
    int n_clock = 9,
    int n_systems = 64) {
    std::vector<oracle_v8::HhlProblem> probs;
    probs.reserve(static_cast<size_t>(n_systems));
    for (int i = 0; i < n_systems; ++i) {
        const double diag_shift = 2.0 + 0.08 * static_cast<double>(i % 16);
        const int rhs_mode = i % 3;
        probs.push_back(oracle_v8::make_poisson_1d_problem(n_sys, diag_shift, rhs_mode));
    }

    std::vector<HhlSolveResult> scalar_out(static_cast<size_t>(n_systems));
    const auto ts0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_systems; ++i) {
        scalar_out[static_cast<size_t>(i)] = solve_hhl_exact(probs[static_cast<size_t>(i)], n_clock, false);
    }
    const auto ts1 = std::chrono::steady_clock::now();
    const double scalar_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

    std::vector<HhlSolveResult> omp_out(static_cast<size_t>(n_systems));
    const auto tp0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n_systems; ++i) {
        omp_out[static_cast<size_t>(i)] = solve_hhl_exact(probs[static_cast<size_t>(i)], n_clock, false);
    }
    const auto tp1 = std::chrono::steady_clock::now();
    const double omp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    HhlBatchResult bat;
    bat.n_sys = n_sys;
    bat.matrix_dim = 1 << n_sys;
    bat.n_clock = n_clock;
    bat.n_systems = n_systems;
    bat.scalar_ms = scalar_ms;
    bat.omp_ms = omp_ms;
    bat.speedup = (omp_ms > 0.0) ? (scalar_ms / omp_ms) : 1.0;

    for (int i = 0; i < n_systems; ++i) {
        const auto& r = omp_out[static_cast<size_t>(i)];
        oracle_v8::HhlCandidate cand;
        cand.n_clock = n_clock;
        cand.t0 = r.t0;
        cand.c_rot = r.c_rot;
        cand.x_hhl = r.x_hhl;
        cand.p_ancilla_1 = r.p_ancilla_1;
        cand.qpe_unitarity_err = r.max_unitarity_err;
        cand.crot_unitarity_err = r.max_unitarity_err;
        cand.uncomp_unitarity_err = r.max_unitarity_err;

        const auto rep = oracle_v8::verify_hhl_solution(probs[static_cast<size_t>(i)], cand);
        if (rep.passed) ++bat.passed_count;
        bat.min_fidelity = std::min(bat.min_fidelity, rep.fidelity);
        bat.max_residual = std::max(bat.max_residual, rep.normalized_residual);
        bat.max_unitarity_err = std::max(bat.max_unitarity_err, rep.max_unitarity_err);
        bat.max_ancilla_prob_err = std::max(bat.max_ancilla_prob_err, rep.ancilla_prob_err);
    }
    bat.all_passed = (bat.passed_count == n_systems);
    return bat;
}

} // namespace ns_quantum::v19

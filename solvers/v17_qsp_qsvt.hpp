#pragma once
// ============================================================================
// NorthStar-Quantum v7.0.0 — v17 QSP / QSVT Phase-Angle Synthesizer & Evaluator
// ============================================================================
// Synthesizes exact symmetric Quantum Signal Processing (QSP) phase angles
// Phi = (phi_0, ..., phi_d) with phi_k = phi_{d-k} via damped Gauss-Newton /
// Levenberg-Marquardt over Chebyshev nodes (Dong, Meng, Whaley, Lin 2021) for:
//   1. Jacobi-Anger Hamiltonian simulation: f(x) = cos(tau * x), tau = 2.0, 4.0
//   2. QSVT / HHL matrix inversion:         f(x) = 1 / (2 * kappa * x) on
//                                           [-1, -1/kappa] U [1/kappa, 1]
//   3. Eigenvalue sign/threshold filter:    f(x) = 0.9 * erf(beta * x)
// Includes AVX2+FMA+OpenMP batched multi-point SU(2) QSP evaluator (4 points
// per __m256d register using exact SU(2) symmetry u10 = -u01*, u11 = u00*).
// ============================================================================

#include "oracle/quantum_v7_oracle.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ns_quantum::v17 {

struct QspSynthesisResult {
    std::string task_name;
    oracle_v7::QspTarget target = oracle_v7::QspTarget::JacobiAngerCos;
    double param = 2.0;
    int degree = 0;
    int iterations = 0;
    std::vector<double> phases;
    double max_approx_err = 0.0;
    double max_unitarity_err = 0.0;
    double max_pq_err = 0.0;
    double max_parity_err = 0.0;
    double synth_ms = 0.0;
    bool oracle_passed = false;
};

struct QspBatchBenchResult {
    int n_points = 0;
    int degree = 0;
    double scalar_ms = 0.0;
    double avx2_omp_ms = 0.0;
    double speedup = 1.0;
    double max_diff_scalar_avx2 = 0.0;
    double max_unitarity_err = 0.0;
};

namespace detail {

constexpr double kPi = 3.141592653589793238462643383279502884;

inline double chebyshev_t(int n, double x) {
    if (n == 0) return 1.0;
    if (n == 1) return x;
    double t0 = 1.0;
    double t1 = x;
    for (int k = 2; k <= n; ++k) {
        const double t2 = 2.0 * x * t1 - t0;
        t0 = t1;
        t1 = t2;
    }
    return t1;
}

// Gaussian elimination with partial pivoting for small dense linear systems A x = b.
inline bool solve_linear_system(std::vector<double> A, std::vector<double> b,
                                int n, std::vector<double>& x) {
    x.assign(static_cast<std::size_t>(n), 0.0);
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_abs = std::abs(A[static_cast<std::size_t>(col) * n + col]);
        for (int r = col + 1; r < n; ++r) {
            const double v = std::abs(A[static_cast<std::size_t>(r) * n + col]);
            if (v > max_abs) {
                max_abs = v;
                piv = r;
            }
        }
        if (max_abs < 1e-18 || !std::isfinite(max_abs)) {
            return false;
        }
        if (piv != col) {
            for (int c = col; c < n; ++c) {
                std::swap(A[static_cast<std::size_t>(col) * n + c],
                          A[static_cast<std::size_t>(piv) * n + c]);
            }
            std::swap(b[static_cast<std::size_t>(col)], b[static_cast<std::size_t>(piv)]);
        }
        const double diag = A[static_cast<std::size_t>(col) * n + col];
        for (int r = col + 1; r < n; ++r) {
            const double factor = A[static_cast<std::size_t>(r) * n + col] / diag;
            A[static_cast<std::size_t>(r) * n + col] = 0.0;
            for (int c = col + 1; c < n; ++c) {
                A[static_cast<std::size_t>(r) * n + c] -=
                    factor * A[static_cast<std::size_t>(col) * n + c];
            }
            b[static_cast<std::size_t>(r)] -= factor * b[static_cast<std::size_t>(col)];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double sum = b[static_cast<std::size_t>(r)];
        for (int c = r + 1; c < n; ++c) {
            sum -= A[static_cast<std::size_t>(r) * n + c] * x[static_cast<std::size_t>(c)];
        }
        x[static_cast<std::size_t>(r)] = sum / A[static_cast<std::size_t>(r) * n + r];
        if (!std::isfinite(x[static_cast<std::size_t>(r)])) {
            return false;
        }
    }
    return true;
}

inline std::vector<double> expand_symmetric_phases(const std::vector<double>& red, int degree) {
    std::vector<double> full(static_cast<std::size_t>(degree + 1), 0.0);
    for (int k = 0; k <= degree; ++k) {
        const int idx = std::min(k, degree - k);
        full[static_cast<std::size_t>(k)] = red[static_cast<std::size_t>(idx)];
    }
    return full;
}

inline oracle_v7::Mat2c mul2(const oracle_v7::Mat2c& A, const oracle_v7::Mat2c& B) {
    return oracle_v7::Mat2c{
        A[0] * B[0] + A[1] * B[2],
        A[0] * B[1] + A[1] * B[3],
        A[2] * B[0] + A[3] * B[2],
        A[2] * B[1] + A[3] * B[3]
    };
}

// Evaluates Re P(x) and exact analytical gradient d(Re P(x))/d(red_phi) in O(d).
inline double eval_re_p_and_grad(
    const std::vector<double>& full_phases,
    int degree,
    int n_red,
    double x,
    double* grad_out) {
    const double s = std::sqrt(std::max(0.0, 1.0 - x * x));
    const oracle_v7::Mat2c W{
        std::complex<double>(x, 0.0), std::complex<double>(0.0, s),
        std::complex<double>(0.0, s), std::complex<double>(x, 0.0)
    };
    const int n_p = degree + 1;
    std::vector<std::complex<double>> ez(static_cast<std::size_t>(n_p));
    for (int k = 0; k < n_p; ++k) {
        ez[static_cast<std::size_t>(k)] =
            std::complex<double>(std::cos(full_phases[static_cast<std::size_t>(k)]),
                                 std::sin(full_phases[static_cast<std::size_t>(k)]));
    }

    // Prefix products: L[k] = exp(i phi_0 Z) W ... W (before exp(i phi_k Z))
    std::vector<oracle_v7::Mat2c> L(static_cast<std::size_t>(n_p));
    L[0] = oracle_v7::Mat2c{
        std::complex<double>(1.0, 0.0), std::complex<double>(0.0, 0.0),
        std::complex<double>(0.0, 0.0), std::complex<double>(1.0, 0.0)};
    for (int k = 0; k < degree; ++k) {
        const auto ek = ez[static_cast<std::size_t>(k)];
        const oracle_v7::Mat2c Rz{ek, {0.0, 0.0}, {0.0, 0.0}, std::conj(ek)};
        L[static_cast<std::size_t>(k + 1)] = mul2(mul2(L[static_cast<std::size_t>(k)], Rz), W);
    }

    // Suffix products: R[k] = W exp(i phi_{k+1} Z) ... exp(i phi_d Z) (after exp(i phi_k Z))
    std::vector<oracle_v7::Mat2c> R(static_cast<std::size_t>(n_p));
    R[static_cast<std::size_t>(degree)] = oracle_v7::Mat2c{
        std::complex<double>(1.0, 0.0), std::complex<double>(0.0, 0.0),
        std::complex<double>(0.0, 0.0), std::complex<double>(1.0, 0.0)};
    for (int k = degree - 1; k >= 0; --k) {
        const auto ek1 = ez[static_cast<std::size_t>(k + 1)];
        const oracle_v7::Mat2c Rz1{ek1, {0.0, 0.0}, {0.0, 0.0}, std::conj(ek1)};
        R[static_cast<std::size_t>(k)] = mul2(W, mul2(Rz1, R[static_cast<std::size_t>(k + 1)]));
    }

    // Full unitary U = L[d] * exp(i phi_d Z)
    const auto ed = ez[static_cast<std::size_t>(degree)];
    const oracle_v7::Mat2c Rzd{ed, {0.0, 0.0}, {0.0, 0.0}, std::conj(ed)};
    const oracle_v7::Mat2c U = mul2(L[static_cast<std::size_t>(degree)], Rzd);

    if (grad_out != nullptr) {
        for (int j = 0; j < n_red; ++j) {
            grad_out[j] = 0.0;
        }
        for (int k = 0; k < n_p; ++k) {
            // d/dphi_k exp(i phi_k Z) = diag(i * e^{i phi_k}, -i * e^{-i phi_k})
            const auto ek = ez[static_cast<std::size_t>(k)];
            const std::complex<double> d0(-ek.imag(), ek.real());
            const std::complex<double> d1(-ek.imag(), -ek.real());
            // (L[k] * diag(d0, d1) * R[k])_{00} = L00 * d0 * R00 + L01 * d1 * R10
            const auto& Lk = L[static_cast<std::size_t>(k)];
            const auto& Rk = R[static_cast<std::size_t>(k)];
            const std::complex<double> du00 = Lk[0] * d0 * Rk[0] + Lk[1] * d1 * Rk[2];
            const int red_idx = std::min(k, degree - k);
            grad_out[red_idx] += du00.real();
        }
    }
    return U[0].real();
}

// Fits an odd Chebyshev polynomial p(x) = sum_{j=0}^{m-1} c_j T_{2j+1}(x)
// approximating 1/(2*kappa*x) on [1/kappa, 1] while remaining bounded (< 0.90)
// on [0, 1].
inline std::vector<double> fit_inversion_chebyshev_coeffs(double kappa, int degree) {
    const int m = (degree + 1) / 2; // odd degree: 2*m - 1 == degree
    const double x_min = 1.0 / kappa;

    // Sample points on [1/kappa, 1] (Chebyshev-clustered for minimax-like error)
    const int n_dom = 180;
    const int n_gap = 48;
    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<double> base_w;
    xs.reserve(static_cast<std::size_t>(n_dom + n_gap));
    ys.reserve(static_cast<std::size_t>(n_dom + n_gap));
    base_w.reserve(static_cast<std::size_t>(n_dom + n_gap));

    for (int i = 0; i < n_dom; ++i) {
        const double u = std::cos(kPi * (2.0 * i + 1.0) / (2.0 * n_dom));
        const double x = 0.5 * (1.0 + x_min) + 0.5 * (1.0 - x_min) * u;
        xs.push_back(x);
        ys.push_back(1.0 / (2.0 * kappa * x));
        base_w.push_back(1.0);
    }
    for (int i = 0; i < n_gap; ++i) {
        const double x = x_min * (static_cast<double>(i) + 0.5) / static_cast<double>(n_gap);
        xs.push_back(x);
        ys.push_back(0.0); // gentle amplitude damping in the excluded gap (0, 1/kappa)
        base_w.push_back(0.0);
    }

    std::vector<double> coeffs(static_cast<std::size_t>(m), 0.0);
    double gap_weight = 1e-12;
    for (int attempt = 0; attempt < 40; ++attempt) {
        std::vector<double> AtA(static_cast<std::size_t>(m) * m, 0.0);
        std::vector<double> Aty(static_cast<std::size_t>(m), 0.0);
        std::vector<double> row(static_cast<std::size_t>(m), 0.0);

        for (std::size_t p = 0; p < xs.size(); ++p) {
            const double w = (p < static_cast<std::size_t>(n_dom)) ? 1.0 : gap_weight;
            const double x = xs[p];
            for (int j = 0; j < m; ++j) {
                row[static_cast<std::size_t>(j)] = chebyshev_t(2 * j + 1, x);
            }
            for (int r = 0; r < m; ++r) {
                const double wr = w * row[static_cast<std::size_t>(r)];
                Aty[static_cast<std::size_t>(r)] += wr * ys[p];
                for (int c = r; c < m; ++c) {
                    AtA[static_cast<std::size_t>(r) * m + c] += wr * row[static_cast<std::size_t>(c)];
                }
            }
        }
        for (int r = 0; r < m; ++r) {
            AtA[static_cast<std::size_t>(r) * m + r] += 1e-16;
            for (int c = 0; c < r; ++c) {
                AtA[static_cast<std::size_t>(r) * m + c] = AtA[static_cast<std::size_t>(c) * m + r];
            }
        }
        solve_linear_system(AtA, Aty, m, coeffs);

        // Check sup-norm on [0, 1]
        double max_abs = 0.0;
        for (int i = 0; i <= 400; ++i) {
            const double x = static_cast<double>(i) / 400.0;
            double val = 0.0;
            for (int j = 0; j < m; ++j) {
                val += coeffs[static_cast<std::size_t>(j)] * chebyshev_t(2 * j + 1, x);
            }
            max_abs = std::max(max_abs, std::abs(val));
        }
        if (max_abs <= 0.88) {
            break;
        }
        gap_weight *= 2.0;
    }
    return coeffs;
}

inline double eval_odd_chebyshev(const std::vector<double>& coeffs, double x) {
    double val = 0.0;
    for (std::size_t j = 0; j < coeffs.size(); ++j) {
        val += coeffs[j] * chebyshev_t(static_cast<int>(2 * j + 1), x);
    }
    return val;
}

} // namespace detail

// Synthesizes symmetric QSP phase angles for a target function and verifies
// them against the frozen v7 oracle.
inline QspSynthesisResult synthesize_qsp_phases(
    oracle_v7::QspTarget target,
    double param,
    int degree = 0,
    double max_allowed_error = 1e-6) {
    const auto t0 = std::chrono::steady_clock::now();

    if (degree <= 0) {
        if (target == oracle_v7::QspTarget::JacobiAngerCos) {
            degree = std::max(16, 2 * static_cast<int>(std::ceil(2.5 * param + 6.0)));
            if ((degree % 2) != 0) ++degree;
        } else if (target == oracle_v7::QspTarget::MatrixInversion) {
            degree = std::max(45, 2 * static_cast<int>(std::ceil(8.0 * param)) + 1);
            if ((degree % 2) == 0) ++degree;
        } else {
            degree = 31;
        }
    }

    const int n_red = (degree / 2) + 1;
    const int n_nodes = std::max(n_red, 2 * n_red);

    std::vector<double> inv_coeffs;
    if (target == oracle_v7::QspTarget::MatrixInversion) {
        inv_coeffs = detail::fit_inversion_chebyshev_coeffs(param, degree);
    }

    // Positive Chebyshev nodes on (0, 1)
    std::vector<double> nodes(static_cast<std::size_t>(n_nodes));
    std::vector<double> targets(static_cast<std::size_t>(n_nodes));
    for (int i = 0; i < n_nodes; ++i) {
        const double x = std::cos(detail::kPi * (2.0 * i + 1.0) / (4.0 * n_nodes));
        nodes[static_cast<std::size_t>(i)] = x;
        if (target == oracle_v7::QspTarget::JacobiAngerCos) {
            // Slight 1 - 1e-11 headroom keeps |f(x)| < 1 strictly for quadratic LM convergence
            // while changing cos(tau*x) by at most 1e-11 (<< 1e-8).
            targets[static_cast<std::size_t>(i)] = (1.0 - 1e-11) * std::cos(param * x);
        } else if (target == oracle_v7::QspTarget::MatrixInversion) {
            targets[static_cast<std::size_t>(i)] = detail::eval_odd_chebyshev(inv_coeffs, x);
        } else {
            targets[static_cast<std::size_t>(i)] = 0.9 * std::erf(param * x);
        }
    }

    // Dong-Meng-Whaley-Lin symmetric initialization: phi_0 = phi_d = pi/4, interior = 0
    std::vector<double> red(static_cast<std::size_t>(n_red), 0.0);
    red[0] = detail::kPi * 0.25;

    std::vector<double> r(static_cast<std::size_t>(n_nodes), 0.0);
    std::vector<double> J(static_cast<std::size_t>(n_nodes) * n_red, 0.0);
    std::vector<double> JtJ(static_cast<std::size_t>(n_red) * n_red, 0.0);
    std::vector<double> Jtr(static_cast<std::size_t>(n_red), 0.0);
    std::vector<double> delta(static_cast<std::size_t>(n_red), 0.0);

    auto eval_loss = [&](const std::vector<double>& cand_red) -> double {
        const auto full = detail::expand_symmetric_phases(cand_red, degree);
        double loss = 0.0;
        for (int i = 0; i < n_nodes; ++i) {
            const double val = detail::eval_re_p_and_grad(full, degree, n_red, nodes[static_cast<std::size_t>(i)], nullptr);
            const double d = val - targets[static_cast<std::size_t>(i)];
            loss += 0.5 * d * d;
        }
        return loss;
    };

    double lambda = 1e-6;
    double cur_loss = eval_loss(red);
    int iter_used = 0;
    constexpr int kMaxIter = 80;

    for (int iter = 0; iter < kMaxIter; ++iter) {
        iter_used = iter + 1;
        const auto full = detail::expand_symmetric_phases(red, degree);
        double max_res = 0.0;

        for (int i = 0; i < n_nodes; ++i) {
            double* g_row = &J[static_cast<std::size_t>(i) * n_red];
            const double val = detail::eval_re_p_and_grad(full, degree, n_red, nodes[static_cast<std::size_t>(i)], g_row);
            const double ri = val - targets[static_cast<std::size_t>(i)];
            r[static_cast<std::size_t>(i)] = ri;
            max_res = std::max(max_res, std::abs(ri));
        }

        if (max_res < 1e-12) {
            break;
        }

        std::fill(JtJ.begin(), JtJ.end(), 0.0);
        std::fill(Jtr.begin(), Jtr.end(), 0.0);
        for (int i = 0; i < n_nodes; ++i) {
            const double ri = r[static_cast<std::size_t>(i)];
            const double* gi = &J[static_cast<std::size_t>(i) * n_red];
            for (int a = 0; a < n_red; ++a) {
                Jtr[static_cast<std::size_t>(a)] -= gi[a] * ri;
                for (int b = a; b < n_red; ++b) {
                    JtJ[static_cast<std::size_t>(a) * n_red + b] += gi[a] * gi[b];
                }
            }
        }
        for (int a = 0; a < n_red; ++a) {
            for (int b = 0; b < a; ++b) {
                JtJ[static_cast<std::size_t>(a) * n_red + b] =
                    JtJ[static_cast<std::size_t>(b) * n_red + a];
            }
        }

        bool accepted = false;
        for (int tries = 0; tries < 10; ++tries) {
            std::vector<double> A = JtJ;
            for (int a = 0; a < n_red; ++a) {
                A[static_cast<std::size_t>(a) * n_red + a] += lambda;
            }
            if (detail::solve_linear_system(A, Jtr, n_red, delta)) {
                std::vector<double> cand = red;
                for (int a = 0; a < n_red; ++a) {
                    cand[static_cast<std::size_t>(a)] += delta[static_cast<std::size_t>(a)];
                }
                const double cand_loss = eval_loss(cand);
                if (cand_loss < cur_loss) {
                    red = std::move(cand);
                    cur_loss = cand_loss;
                    lambda = std::max(1e-14, lambda * 0.25);
                    accepted = true;
                    break;
                }
            }
            lambda = std::min(1e4, lambda * 10.0);
        }
        if (!accepted && max_res < 1e-10) {
            break;
        }
    }

    const auto full_phases = detail::expand_symmetric_phases(red, degree);
    const auto t1 = std::chrono::steady_clock::now();

    const oracle_v7::QspTaskSpec spec{target, param, max_allowed_error, 257};
    const auto rep = oracle_v7::verify_qsp_sequence(spec, full_phases);

    QspSynthesisResult res{};
    if (target == oracle_v7::QspTarget::JacobiAngerCos) {
        res.task_name = "JacobiAnger_cos";
    } else if (target == oracle_v7::QspTarget::MatrixInversion) {
        res.task_name = "QSVT_MatrixInversion";
    } else {
        res.task_name = "QSP_SignFilter";
    }
    res.target = target;
    res.param = param;
    res.degree = degree;
    res.iterations = iter_used;
    res.phases = full_phases;
    res.max_approx_err = rep.max_approx_err;
    res.max_unitarity_err = rep.max_unitarity_err;
    res.max_pq_err = rep.max_pq_err;
    res.max_parity_err = rep.max_parity_err;
    res.synth_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.oracle_passed = rep.passed;
    return res;
}

// Scalar single-threaded batched QSP evaluation: computes Re P(x_i) for all x_i.
inline void eval_qsp_batch_scalar(
    const std::vector<double>& phases,
    const std::vector<double>& xs,
    std::vector<double>& out_re_p,
    double* out_max_unitarity_err = nullptr) {
    const std::size_t n = xs.size();
    const std::size_t np = phases.size();
    out_re_p.resize(n);

    std::vector<double> cphi(np), sphi(np);
    for (std::size_t k = 0; k < np; ++k) {
        cphi[k] = std::cos(phases[k]);
        sphi[k] = std::sin(phases[k]);
    }

    double max_u_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = xs[i];
        const double s = std::sqrt(std::max(0.0, 1.0 - x * x));
        double ar = cphi[0];
        double ai = sphi[0];
        double br = 0.0;
        double bi = 0.0;

        for (std::size_t k = 1; k < np; ++k) {
            // Multiply by W(x) = [[x, i s], [i s, x]]
            const double tar = ar * x - bi * s;
            const double tai = ai * x + br * s;
            const double tbr = br * x - ai * s;
            const double tbi = bi * x + ar * s;

            // Multiply by exp(i phi_k Z)
            const double ck = cphi[k];
            const double sk = sphi[k];
            ar = tar * ck - tai * sk;
            ai = tar * sk + tai * ck;
            br = tbr * ck + tbi * sk;
            bi = tbi * ck - tbr * sk;
        }
        out_re_p[i] = ar;
        if (out_max_unitarity_err != nullptr) {
            const double nrm = ar * ar + ai * ai + br * br + bi * bi;
            max_u_err = std::max(max_u_err, std::abs(nrm - 1.0));
        }
    }
    if (out_max_unitarity_err != nullptr) {
        *out_max_unitarity_err = max_u_err;
    }
}

// AVX2+FMA+OpenMP batched QSP evaluation: processes 4 eigenvalues per __m256d.
inline void eval_qsp_batch_avx2_omp(
    const std::vector<double>& phases,
    const std::vector<double>& xs,
    std::vector<double>& out_re_p,
    double* out_max_unitarity_err = nullptr) {
    const std::size_t n = xs.size();
    const std::size_t np = phases.size();
    out_re_p.resize(n);

    std::vector<double> cphi(np), sphi(np);
    for (std::size_t k = 0; k < np; ++k) {
        cphi[k] = std::cos(phases[k]);
        sphi[k] = std::sin(phases[k]);
    }

    const std::size_t n4 = n / 4;
    double global_max_u = 0.0;

#pragma omp parallel reduction(max : global_max_u)
    {
        const __m256d vzero = _mm256_setzero_pd();
        const __m256d vone = _mm256_set1_pd(1.0);
        const __m256d vc0 = _mm256_set1_pd(cphi[0]);
        const __m256d vs0 = _mm256_set1_pd(sphi[0]);

#pragma omp for schedule(static)
        for (std::size_t blk = 0; blk < n4; ++blk) {
            const std::size_t base = blk * 4;
            const __m256d vx = _mm256_loadu_pd(&xs[base]);
            const __m256d vs = _mm256_sqrt_pd(_mm256_max_pd(vzero, _mm256_fnmadd_pd(vx, vx, vone)));

            __m256d ar = vc0;
            __m256d ai = vs0;
            __m256d br = vzero;
            __m256d bi = vzero;

            for (std::size_t k = 1; k < np; ++k) {
                const __m256d tar = _mm256_fnmadd_pd(bi, vs, _mm256_mul_pd(ar, vx));
                const __m256d tai = _mm256_fmadd_pd(br, vs, _mm256_mul_pd(ai, vx));
                const __m256d tbr = _mm256_fnmadd_pd(ai, vs, _mm256_mul_pd(br, vx));
                const __m256d tbi = _mm256_fmadd_pd(ar, vs, _mm256_mul_pd(bi, vx));

                const __m256d ck = _mm256_set1_pd(cphi[k]);
                const __m256d sk = _mm256_set1_pd(sphi[k]);

                ar = _mm256_fnmadd_pd(tai, sk, _mm256_mul_pd(tar, ck));
                ai = _mm256_fmadd_pd(tar, sk, _mm256_mul_pd(tai, ck));
                br = _mm256_fmadd_pd(tbi, sk, _mm256_mul_pd(tbr, ck));
                bi = _mm256_fnmadd_pd(tbr, sk, _mm256_mul_pd(tbi, ck));
            }
            _mm256_storeu_pd(&out_re_p[base], ar);

            if (out_max_unitarity_err != nullptr) {
                const __m256d nrm = _mm256_fmadd_pd(
                    bi, bi,
                    _mm256_fmadd_pd(br, br, _mm256_fmadd_pd(ai, ai, _mm256_mul_pd(ar, ar))));
                alignas(32) double buf[4];
                _mm256_store_pd(buf, nrm);
                for (int t = 0; t < 4; ++t) {
                    global_max_u = std::max(global_max_u, std::abs(buf[t] - 1.0));
                }
            }
        }
    }

    // Scalar tail if n not divisible by 4
    for (std::size_t i = n4 * 4; i < n; ++i) {
        const double x = xs[i];
        const double s = std::sqrt(std::max(0.0, 1.0 - x * x));
        double ar = cphi[0], ai = sphi[0], br = 0.0, bi = 0.0;
        for (std::size_t k = 1; k < np; ++k) {
            const double tar = ar * x - bi * s;
            const double tai = ai * x + br * s;
            const double tbr = br * x - ai * s;
            const double tbi = bi * x + ar * s;
            const double ck = cphi[k], sk = sphi[k];
            ar = tar * ck - tai * sk;
            ai = tar * sk + tai * ck;
            br = tbr * ck + tbi * sk;
            bi = tbi * ck - tbr * sk;
        }
        out_re_p[i] = ar;
        if (out_max_unitarity_err != nullptr) {
            global_max_u = std::max(global_max_u, std::abs(ar * ar + ai * ai + br * br + bi * bi - 1.0));
        }
    }

    if (out_max_unitarity_err != nullptr) {
        *out_max_unitarity_err = global_max_u;
    }
}

inline QspBatchBenchResult benchmark_qsp_batch(
    const std::vector<double>& phases,
    int n_points,
    int repeats = 3) {
    std::vector<double> xs(static_cast<std::size_t>(n_points));
    for (int i = 0; i < n_points; ++i) {
        xs[static_cast<std::size_t>(i)] =
            -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(std::max(1, n_points - 1));
    }
    std::vector<double> out_sc, out_avx;
    double u_sc = 0.0, u_avx = 0.0;

    // Warmup OpenMP pool
    eval_qsp_batch_avx2_omp(phases, xs, out_avx, &u_avx);

    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < repeats; ++r) {
        eval_qsp_batch_scalar(phases, xs, out_sc, &u_sc);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < repeats; ++r) {
        eval_qsp_batch_avx2_omp(phases, xs, out_avx, &u_avx);
    }
    const auto t2 = std::chrono::steady_clock::now();

    double max_diff = 0.0;
    for (int i = 0; i < n_points; ++i) {
        max_diff = std::max(max_diff, std::abs(out_sc[static_cast<std::size_t>(i)] -
                                               out_avx[static_cast<std::size_t>(i)]));
    }

    const double sc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / repeats;
    const double avx_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / repeats;

    QspBatchBenchResult res{};
    res.n_points = n_points;
    res.degree = static_cast<int>(phases.size()) - 1;
    res.scalar_ms = sc_ms;
    res.avx2_omp_ms = avx_ms;
    res.speedup = (avx_ms > 0.0) ? (sc_ms / avx_ms) : 1.0;
    res.max_diff_scalar_avx2 = max_diff;
    res.max_unitarity_err = std::max(u_sc, u_avx);
    return res;
}

} // namespace ns_quantum::v17

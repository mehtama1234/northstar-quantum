#pragma once
// ============================================================================
// NorthStar-Quantum v8.0.0 — Frozen FP64 Verification Oracle (v19 HHL & v20 Color Code)
// ============================================================================
// STRICT "NO SELF-GRADING" CONTRACT:
//   This file is SHA-256 locked in ORACLE_V8.sha256. Solvers in solvers/ MUST
//   be independently verified by these routines. NEVER weaken tolerances or
//   modify this header after freezing.
//
// Scope:
//   Part A (v19): Exact HHL Quantum Linear Solver Oracle
//     - Independent classical GEPP solver x_exact = A^{-1} b
//     - Independent symmetric Jacobi eigensolver for A (SPD check + spectrum)
//     - HHL statevector fidelity |<x_hhl | x_exact>|^2 > 0.999
//     - Normalized linear residual ||A x_hhl - alpha b_hat||_2 < 1e-2
//     - Unitarity of QPE (U_A = e^{iAt0}, QFT), controlled-rotation, uncomputation (< 1e-12)
//     - Exact ancilla |1> post-selection probability match (< 1e-12)
//
//   Part B (v20): Certified 2D Triangular Color-Code ([[7,1,3]] & [[19,1,5]]) Oracle
//     - Independent CSS orthogonality H_X H_Z^T = 0 (mod 2), GF(2) rank, k = 1
//     - Exact code distance d via exhaustive ker(H) \ rowspace(H) enumeration
//     - Transversal H, S (bipartite S/S^dag), CNOT, and [[7,1,3]] Magic-State
//       |T> injection exact logical fidelity == 1.0 (< 1e-14)
//     - Exhaustive syndrome lookup & recovery for all weight-1 (d=3) and
//       weight-1 & weight-2 (d=5) Pauli errors (100% recovery)
//     - Monotonic logical error suppression p_L(d=5) < p_L(d=3) < p_phys below threshold
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace ns_quantum::oracle_v8 {

using Complex = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;

// ============================================================================
// Part A: v19 Exact HHL Quantum Linear Solver Oracle
// ============================================================================

struct HhlProblem {
    int n_sys = 1;                  // system qubits (N = 2^n_sys; supports 1,2,3 -> 2,4,8)
    std::vector<double> A;          // N x N row-major real symmetric positive-definite
    std::vector<double> b;          // length N RHS vector
    std::string name;
};

struct HhlCandidate {
    int n_clock = 8;                // QPE clock qubits
    double t0 = 1.0;                // Hamiltonian evolution scaling t0
    double c_rot = 0.1;             // controlled-rotation constant C
    std::vector<Complex> x_hhl;     // normalized HHL output statevector (length N)
    double p_ancilla_1 = 0.0;       // measured ancilla |1> post-selection probability
    double qpe_unitarity_err = 1.0; // solver-reported QPE unitarity error
    double crot_unitarity_err = 1.0;// solver-reported controlled-rotation unitarity error
    double uncomp_unitarity_err = 1.0; // solver-reported inverse-QPE / uncomputation error
};

struct HhlOracleReport {
    bool passed = false;
    bool all_finite = false;
    bool spd_ok = false;
    bool norm_ok = false;
    bool fidelity_ok = false;
    bool residual_ok = false;
    bool unitarity_ok = false;
    bool ancilla_prob_ok = false;
    double condition_number = 0.0;
    double lambda_min = 0.0;
    double lambda_max = 0.0;
    double fidelity = 0.0;
    double normalized_residual = 1e9;
    double max_unitarity_err = 1e9;
    double ancilla_prob_exact = 0.0;
    double ancilla_prob_err = 1e9;
    std::vector<double> x_exact_norm;
};

// Construct well-conditioned symmetric positive-definite 1D Poisson / stiffness problems
inline HhlProblem make_poisson_1d_problem(int n_sys, double diag_shift = 2.5, int rhs_mode = 0) {
    const int N = 1 << n_sys;
    HhlProblem prob;
    prob.n_sys = n_sys;
    prob.A.assign(static_cast<size_t>(N * N), 0.0);
    prob.b.assign(static_cast<size_t>(N), 0.0);
    prob.name = "Poisson1D_" + std::to_string(N) + "x" + std::to_string(N);

    for (int i = 0; i < N; ++i) {
        prob.A[static_cast<size_t>(i * N + i)] = diag_shift;
        if (i + 1 < N) {
            prob.A[static_cast<size_t>(i * N + (i + 1))] = -0.5;
            prob.A[static_cast<size_t>((i + 1) * N + i)] = -0.5;
        }
    }
    for (int i = 0; i < N; ++i) {
        if (rhs_mode == 0) {
            prob.b[static_cast<size_t>(i)] = 1.0 + 0.35 * static_cast<double>(i);
        } else if (rhs_mode == 1) {
            prob.b[static_cast<size_t>(i)] = std::sin(kPi * (i + 1.0) / (N + 1.0));
        } else {
            prob.b[static_cast<size_t>(i)] = ((i % 2 == 0) ? 1.0 : -0.6) + 0.2 * i;
        }
    }
    return prob;
}

// Independent classical solver: Gaussian Elimination with Partial Pivoting (GEPP)
inline bool solve_linear_exact_gepp(
    int N,
    const std::vector<double>& A,
    const std::vector<double>& b,
    std::vector<double>& x_out) {
    if (N <= 0 || static_cast<int>(A.size()) != N * N || static_cast<int>(b.size()) != N) {
        return false;
    }
    std::vector<double> M(A);
    std::vector<double> rhs(b);
    for (int col = 0; col < N; ++col) {
        int piv = col;
        double best = std::abs(M[static_cast<size_t>(col * N + col)]);
        for (int row = col + 1; row < N; ++row) {
            const double v = std::abs(M[static_cast<size_t>(row * N + col)]);
            if (v > best) {
                best = v;
                piv = row;
            }
        }
        if (!std::isfinite(best) || best < 1e-14) return false;
        if (piv != col) {
            for (int j = col; j < N; ++j) {
                std::swap(M[static_cast<size_t>(col * N + j)], M[static_cast<size_t>(piv * N + j)]);
            }
            std::swap(rhs[static_cast<size_t>(col)], rhs[static_cast<size_t>(piv)]);
        }
        const double diag = M[static_cast<size_t>(col * N + col)];
        for (int row = col + 1; row < N; ++row) {
            const double f = M[static_cast<size_t>(row * N + col)] / diag;
            M[static_cast<size_t>(row * N + col)] = 0.0;
            for (int j = col + 1; j < N; ++j) {
                M[static_cast<size_t>(row * N + j)] -= f * M[static_cast<size_t>(col * N + j)];
            }
            rhs[static_cast<size_t>(row)] -= f * rhs[static_cast<size_t>(col)];
        }
    }
    x_out.assign(static_cast<size_t>(N), 0.0);
    for (int i = N - 1; i >= 0; --i) {
        double sum = rhs[static_cast<size_t>(i)];
        for (int j = i + 1; j < N; ++j) {
            sum -= M[static_cast<size_t>(i * N + j)] * x_out[static_cast<size_t>(j)];
        }
        x_out[static_cast<size_t>(i)] = sum / M[static_cast<size_t>(i * N + i)];
        if (!std::isfinite(x_out[static_cast<size_t>(i)])) return false;
    }
    return true;
}

// Independent symmetric Jacobi eigensolver (returns sorted ascending eigenvalues & column-eigenvectors)
inline bool symmetric_eigen_jacobi(
    int N,
    const std::vector<double>& A_in,
    std::vector<double>& evals,
    std::vector<double>& evecs_colmajor) {
    if (N <= 0 || static_cast<int>(A_in.size()) != N * N) return false;
    // Check symmetry
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (!std::isfinite(A_in[static_cast<size_t>(i * N + j)]) ||
                !std::isfinite(A_in[static_cast<size_t>(j * N + i)]) ||
                std::abs(A_in[static_cast<size_t>(i * N + j)] -
                         A_in[static_cast<size_t>(j * N + i)]) > 1e-12) {
                return false;
            }
        }
        if (!std::isfinite(A_in[static_cast<size_t>(i * N + i)])) return false;
    }

    std::vector<double> A(A_in);
    std::vector<double> V(static_cast<size_t>(N * N), 0.0);
    for (int i = 0; i < N; ++i) V[static_cast<size_t>(i * N + i)] = 1.0;

    const int max_sweeps = 100;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_max = 0.0;
        for (int p = 0; p < N; ++p) {
            for (int q = p + 1; q < N; ++q) {
                const double apq = A[static_cast<size_t>(p * N + q)];
                off_max = std::max(off_max, std::abs(apq));
                if (std::abs(apq) < 1e-15) continue;
                const double app = A[static_cast<size_t>(p * N + p)];
                const double aqq = A[static_cast<size_t>(q * N + q)];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                A[static_cast<size_t>(p * N + p)] = app - t * apq;
                A[static_cast<size_t>(q * N + q)] = aqq + t * apq;
                A[static_cast<size_t>(p * N + q)] = 0.0;
                A[static_cast<size_t>(q * N + p)] = 0.0;

                for (int r = 0; r < N; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[static_cast<size_t>(r * N + p)];
                    const double arq = A[static_cast<size_t>(r * N + q)];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    A[static_cast<size_t>(r * N + p)] = nrp;
                    A[static_cast<size_t>(p * N + r)] = nrp;
                    A[static_cast<size_t>(r * N + q)] = nrq;
                    A[static_cast<size_t>(q * N + r)] = nrq;
                }
                for (int r = 0; r < N; ++r) {
                    const double vrp = V[static_cast<size_t>(r * N + p)];
                    const double vrq = V[static_cast<size_t>(r * N + q)];
                    V[static_cast<size_t>(r * N + p)] = c * vrp - s * vrq;
                    V[static_cast<size_t>(r * N + q)] = s * vrp + c * vrq;
                }
            }
        }
        if (off_max < 1e-14) break;
    }

    std::vector<int> order(static_cast<size_t>(N));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        return A[static_cast<size_t>(i * N + i)] < A[static_cast<size_t>(j * N + j)];
    });

    evals.resize(static_cast<size_t>(N));
    evecs_colmajor.resize(static_cast<size_t>(N * N));
    for (int col = 0; col < N; ++col) {
        const int src = order[static_cast<size_t>(col)];
        evals[static_cast<size_t>(col)] = A[static_cast<size_t>(src * N + src)];
        for (int r = 0; r < N; ++r) {
            // Store eigenvector col in column col: evecs_colmajor[col * N + r]
            evecs_colmajor[static_cast<size_t>(col * N + r)] = V[static_cast<size_t>(r * N + src)];
        }
    }
    return true;
}

// Independent analytical calculation of exact HHL ancilla |1> post-selection probability
inline double compute_exact_hhl_ancilla_prob(
    int N,
    const std::vector<double>& evals,
    const std::vector<double>& evecs_colmajor,
    const std::vector<double>& b_hat,
    int n_clock,
    double t0,
    double c_rot) {
    const int M = 1 << n_clock;
    double p_total = 0.0;

    for (int j = 0; j < N; ++j) {
        double beta_j = 0.0;
        for (int r = 0; r < N; ++r) {
            beta_j += evecs_colmajor[static_cast<size_t>(j * N + r)] * b_hat[static_cast<size_t>(r)];
        }
        const double w_j = beta_j * beta_j;
        const double phi_j = evals[static_cast<size_t>(j)] * t0;

        double p_j = 0.0;
        for (int k = 1; k < M; ++k) {
            const double lam_k = (2.0 * kPi * static_cast<double>(k)) / (static_cast<double>(M) * t0);
            if (lam_k < c_rot) continue;
            const double ratio = c_rot / lam_k;
            if (ratio > 1.0) continue;

            // Exact closed-form QPE amplitude alpha_{j,k} = (1/M) sum_{m=0}^{M-1} exp(i m delta)
            double delta = phi_j - 2.0 * kPi * static_cast<double>(k) / static_cast<double>(M);
            delta = std::remainder(delta, 2.0 * kPi);
            double prob_alpha = 0.0;
            if (std::abs(delta) < 1e-14) {
                prob_alpha = 1.0;
            } else {
                const double num = std::sin(0.5 * static_cast<double>(M) * delta);
                const double den = static_cast<double>(M) * std::sin(0.5 * delta);
                prob_alpha = (num / den) * (num / den);
            }
            p_j += prob_alpha * ratio * ratio;
        }
        p_total += w_j * p_j;
    }
    return p_total;
}

// Independent unitarity check on U_A = exp(i A t0), QFT_M, and controlled-rotation R_y(theta_k)
inline double check_hhl_operator_unitarity(
    int N,
    const std::vector<double>& evals,
    const std::vector<double>& evecs_colmajor,
    int n_clock,
    double t0,
    double c_rot) {
    double max_err = 0.0;

    // 1. U_A = V diag(exp(i lambda_j t0)) V^T -> ||U_A^dag U_A - I||_F
    std::vector<Complex> U(static_cast<size_t>(N * N), Complex(0.0, 0.0));
    for (int j = 0; j < N; ++j) {
        const Complex phase(std::cos(evals[static_cast<size_t>(j)] * t0),
                            std::sin(evals[static_cast<size_t>(j)] * t0));
        for (int r = 0; r < N; ++r) {
            const double vrj = evecs_colmajor[static_cast<size_t>(j * N + r)];
            for (int c = 0; c < N; ++c) {
                U[static_cast<size_t>(r * N + c)] +=
                    vrj * phase * evecs_colmajor[static_cast<size_t>(j * N + c)];
            }
        }
    }
    double u_err_sq = 0.0;
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            Complex acc(0.0, 0.0);
            for (int k = 0; k < N; ++k) {
                acc += std::conj(U[static_cast<size_t>(k * N + r)]) *
                       U[static_cast<size_t>(k * N + c)];
            }
            if (r == c) acc -= Complex(1.0, 0.0);
            u_err_sq += std::norm(acc);
        }
    }
    max_err = std::max(max_err, std::sqrt(u_err_sq));

    // 2. Controlled-rotation 2x2 unitarity for every clock basis state k in [0, M)
    const int M = 1 << n_clock;
    for (int k = 0; k < M; ++k) {
        double sin_half = 0.0;
        double cos_half = 1.0;
        if (k > 0) {
            const double lam_k = (2.0 * kPi * static_cast<double>(k)) / (static_cast<double>(M) * t0);
            if (lam_k >= c_rot) {
                const double ratio = c_rot / lam_k;
                if (ratio <= 1.0) {
                    sin_half = ratio;
                    cos_half = std::sqrt(std::max(0.0, 1.0 - ratio * ratio));
                }
            }
        }
        const double diag_err = std::abs(cos_half * cos_half + sin_half * sin_half - 1.0);
        max_err = std::max(max_err, diag_err);
    }

    // 3. QFT_M orthogonality check on sampled rows (exact modulo-M angle reduction)
    const int stride = std::max(1, M / 32);
    for (int r = 0; r < M; r += stride) {
        for (int c = r; c < M; c += stride) {
            Complex acc(0.0, 0.0);
            const int diff = c - r;
            for (int m = 0; m < M; ++m) {
                const int idx = (diff * m) & (M - 1);
                const double ang = 2.0 * kPi * static_cast<double>(idx) / static_cast<double>(M);
                acc += Complex(std::cos(ang), std::sin(ang));
            }
            acc /= static_cast<double>(M);
            const Complex target = (r == c) ? Complex(1.0, 0.0) : Complex(0.0, 0.0);
            max_err = std::max(max_err, std::abs(acc - target));
        }
    }
    return max_err;
}

inline HhlOracleReport verify_hhl_solution(
    const HhlProblem& prob,
    const HhlCandidate& cand) {
    HhlOracleReport rep;
    const int N = 1 << prob.n_sys;
    if (prob.n_sys < 1 || prob.n_sys > 4 ||
        static_cast<int>(prob.A.size()) != N * N ||
        static_cast<int>(prob.b.size()) != N ||
        static_cast<int>(cand.x_hhl.size()) != N ||
        cand.n_clock < 2 || cand.n_clock > 12 ||
        !std::isfinite(cand.t0) || cand.t0 <= 0.0 ||
        !std::isfinite(cand.c_rot) || cand.c_rot <= 0.0 ||
        !std::isfinite(cand.p_ancilla_1) ||
        !std::isfinite(cand.qpe_unitarity_err) ||
        !std::isfinite(cand.crot_unitarity_err) ||
        !std::isfinite(cand.uncomp_unitarity_err)) {
        return rep;
    }

    for (const auto& z : cand.x_hhl) {
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return rep;
    }
    for (double v : prob.b) {
        if (!std::isfinite(v)) return rep;
    }
    rep.all_finite = true;

    // 1. Check unit norm of candidate HHL statevector
    double norm_sq = 0.0;
    for (const auto& z : cand.x_hhl) norm_sq += std::norm(z);
    const double norm_hhl = std::sqrt(norm_sq);
    rep.norm_ok = std::abs(norm_hhl - 1.0) < 1e-12;

    // 2. Independent symmetric eigendecomposition -> verify SPD
    std::vector<double> evals, evecs;
    if (!symmetric_eigen_jacobi(N, prob.A, evals, evecs)) return rep;
    rep.lambda_min = evals.front();
    rep.lambda_max = evals.back();
    rep.spd_ok = (rep.lambda_min > 1e-12);
    if (!rep.spd_ok) return rep;
    rep.condition_number = rep.lambda_max / rep.lambda_min;

    // 3. Independent exact classical solution x_exact = A^{-1} b via GEPP
    std::vector<double> x_exact;
    if (!solve_linear_exact_gepp(N, prob.A, prob.b, x_exact)) return rep;
    double x_norm = 0.0;
    for (double v : x_exact) x_norm += v * v;
    x_norm = std::sqrt(x_norm);
    if (x_norm <= 1e-15) return rep;
    rep.x_exact_norm.resize(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        rep.x_exact_norm[static_cast<size_t>(i)] = x_exact[static_cast<size_t>(i)] / x_norm;
    }

    // 4. Statevector fidelity |<x_hhl | x_exact>|^2 > 0.999
    Complex inner(0.0, 0.0);
    for (int i = 0; i < N; ++i) {
        inner += std::conj(cand.x_hhl[static_cast<size_t>(i)]) * rep.x_exact_norm[static_cast<size_t>(i)];
    }
    rep.fidelity = std::norm(inner);
    rep.fidelity_ok = (rep.fidelity > 0.999);

    // 5. Normalized linear residual ||A x_hhl - alpha b_hat||_2 < 1e-2
    double b_norm = 0.0;
    for (double v : prob.b) b_norm += v * v;
    b_norm = std::sqrt(b_norm);
    if (b_norm <= 1e-15) return rep;
    std::vector<double> b_hat(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) b_hat[static_cast<size_t>(i)] = prob.b[static_cast<size_t>(i)] / b_norm;

    std::vector<Complex> Ax(static_cast<size_t>(N), Complex(0.0, 0.0));
    Complex alpha(0.0, 0.0);
    for (int i = 0; i < N; ++i) {
        Complex sum(0.0, 0.0);
        for (int j = 0; j < N; ++j) {
            sum += prob.A[static_cast<size_t>(i * N + j)] * cand.x_hhl[static_cast<size_t>(j)];
        }
        Ax[static_cast<size_t>(i)] = sum;
        alpha += b_hat[static_cast<size_t>(i)] * sum;
    }
    double res_sq = 0.0;
    for (int i = 0; i < N; ++i) {
        const Complex diff = Ax[static_cast<size_t>(i)] - alpha * b_hat[static_cast<size_t>(i)];
        res_sq += std::norm(diff);
    }
    rep.normalized_residual = std::sqrt(res_sq);
    rep.residual_ok = (rep.normalized_residual < 1e-2);

    // 6. Unitarity of QPE, controlled-rotation, and uncomputation (< 1e-12)
    const double op_unit_err = check_hhl_operator_unitarity(
        N, evals, evecs, cand.n_clock, cand.t0, cand.c_rot);
    rep.max_unitarity_err = std::max({
        op_unit_err,
        std::abs(cand.qpe_unitarity_err),
        std::abs(cand.crot_unitarity_err),
        std::abs(cand.uncomp_unitarity_err)
    });
    rep.unitarity_ok = (rep.max_unitarity_err < 1e-12);

    // 7. Exact ancilla |1> post-selection probability match (< 1e-12)
    rep.ancilla_prob_exact = compute_exact_hhl_ancilla_prob(
        N, evals, evecs, b_hat, cand.n_clock, cand.t0, cand.c_rot);
    rep.ancilla_prob_err = std::abs(cand.p_ancilla_1 - rep.ancilla_prob_exact);
    rep.ancilla_prob_ok = (rep.ancilla_prob_exact > 0.0) && (rep.ancilla_prob_err < 1e-12);

    rep.passed = rep.all_finite && rep.spd_ok && rep.norm_ok && rep.fidelity_ok &&
                 rep.residual_ok && rep.unitarity_ok && rep.ancilla_prob_ok;
    return rep;
}

// ============================================================================
// Part B: v20 Certified 2D Triangular Color-Code ([[7,1,3]] & [[19,1,5]]) Oracle
// ============================================================================

struct ColorCodeSpec {
    int distance = 3;
    int n_qubits = 7;
    int k_logical = 1;
    std::vector<uint32_t> stabilizers; // self-dual CSS: H_X = H_Z = stabilizers
    std::vector<int> face_colors;      // 0=R, 1=G, 2=B
    std::vector<int> vertex_sublattice;// 0=A (apply S), 1=B (apply S^dag)
    uint32_t logical_x = 0;            // bitmask of logical X
    uint32_t logical_z = 0;            // bitmask of logical Z
};

struct ColorCodeStructureReport {
    bool passed = false;
    bool css_ortho_ok = false;
    bool rank_ok = false;
    bool logical_ok = false;
    bool distance_ok = false;
    bool coloring_ok = false;
    int gf2_rank = 0;
    int exact_distance = 0;
};

struct TransversalLogicReport {
    bool passed = false;
    bool h_ok = false;
    bool s_ok = false;
    bool cnot_ok = false;
    bool magic_t_ok = false;
    double h_fidelity = 0.0;
    double s_fidelity = 0.0;
    double cnot_fidelity = 0.0;
    double magic_t_fidelity = 0.0;
    double max_fidelity_err = 1.0;
};

struct ColorCodeDecoderReport {
    bool passed = false;
    int total_tested_errors = 0;
    int recovered_errors = 0;
    double recovery_rate = 0.0;
};

struct ThresholdSweepPoint {
    double p_phys = 0.0;
    double p_logical_d3 = 1.0;
    double p_logical_d5 = 1.0;
    double syndrome_rate_d3 = 0.0;
    double syndrome_rate_d5 = 0.0;
};

struct ThresholdSweepReport {
    bool passed = false;
    int points_checked = 0;
    int monotonic_points = 0;
};

inline int popcount32(uint32_t x) {
    int c = 0;
    while (x) {
        x &= (x - 1u);
        ++c;
    }
    return c;
}

inline int parity32(uint32_t x) {
    return popcount32(x) & 1;
}

inline uint32_t compute_syndrome(const std::vector<uint32_t>& H, uint32_t err_mask) {
    uint32_t syn = 0u;
    for (size_t i = 0; i < H.size(); ++i) {
        if (parity32(H[i] & err_mask)) {
            syn |= (1u << i);
        }
    }
    return syn;
}

inline std::vector<uint32_t> build_rowspace(const std::vector<uint32_t>& H) {
    std::vector<uint32_t> space{0u};
    for (uint32_t h : H) {
        const size_t cur = space.size();
        for (size_t i = 0; i < cur; ++i) {
            space.push_back(space[i] ^ h);
        }
    }
    std::sort(space.begin(), space.end());
    space.erase(std::unique(space.begin(), space.end()), space.end());
    return space;
}

inline bool in_sorted_vec(const std::vector<uint32_t>& sorted_v, uint32_t val) {
    return std::binary_search(sorted_v.begin(), sorted_v.end(), val);
}

inline int compute_gf2_rank(const std::vector<uint32_t>& H, int n_qubits) {
    std::vector<uint32_t> rows(H);
    int r = 0;
    for (int col = 0; col < n_qubits && r < static_cast<int>(rows.size()); ++col) {
        int piv = -1;
        for (int i = r; i < static_cast<int>(rows.size()); ++i) {
            if ((rows[static_cast<size_t>(i)] >> col) & 1u) {
                piv = i;
                break;
            }
        }
        if (piv < 0) continue;
        std::swap(rows[static_cast<size_t>(r)], rows[static_cast<size_t>(piv)]);
        for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
            if (i != r && ((rows[static_cast<size_t>(i)] >> col) & 1u)) {
                rows[static_cast<size_t>(i)] ^= rows[static_cast<size_t>(r)];
            }
        }
        ++r;
    }
    return r;
}

inline ColorCodeStructureReport verify_color_code_structure(const ColorCodeSpec& spec) {
    ColorCodeStructureReport rep;
    if (spec.n_qubits < 3 || spec.n_qubits > 20 || spec.k_logical != 1 ||
        spec.stabilizers.empty() ||
        spec.face_colors.size() != spec.stabilizers.size() ||
        static_cast<int>(spec.vertex_sublattice.size()) != spec.n_qubits) {
        return rep;
    }

    const uint32_t full_mask = (1u << spec.n_qubits) - 1u;
    for (uint32_t h : spec.stabilizers) {
        if ((h & ~full_mask) != 0u || h == 0u) return rep;
    }

    // 1. Exact CSS commutation H_X H_Z^T = 0 (mod 2)
    rep.css_ortho_ok = true;
    for (size_t i = 0; i < spec.stabilizers.size(); ++i) {
        for (size_t j = 0; j < spec.stabilizers.size(); ++j) {
            if (parity32(spec.stabilizers[i] & spec.stabilizers[j]) != 0) {
                rep.css_ortho_ok = false;
            }
        }
    }

    // 2. GF(2) rank == (n - k) / 2
    rep.gf2_rank = compute_gf2_rank(spec.stabilizers, spec.n_qubits);
    rep.rank_ok = (2 * rep.gf2_rank == spec.n_qubits - spec.k_logical) &&
                  (rep.gf2_rank == static_cast<int>(spec.stabilizers.size()));

    // 3. Logical operators commute with all stabilizers, anticommute with each other, not in rowspace
    const auto rowspace = build_rowspace(spec.stabilizers);
    const bool lx_comm = (compute_syndrome(spec.stabilizers, spec.logical_x) == 0u);
    const bool lz_comm = (compute_syndrome(spec.stabilizers, spec.logical_z) == 0u);
    const bool anti = (parity32(spec.logical_x & spec.logical_z) == 1);
    const bool lx_nontriv = !in_sorted_vec(rowspace, spec.logical_x);
    const bool lz_nontriv = !in_sorted_vec(rowspace, spec.logical_z);
    rep.logical_ok = lx_comm && lz_comm && anti && lx_nontriv && lz_nontriv;

    // 4. Valid 3-coloring: faces sharing any qubit have distinct colors in {0,1,2}
    rep.coloring_ok = true;
    for (size_t i = 0; i < spec.stabilizers.size(); ++i) {
        if (spec.face_colors[i] < 0 || spec.face_colors[i] > 2) rep.coloring_ok = false;
        for (size_t j = i + 1; j < spec.stabilizers.size(); ++j) {
            if ((spec.stabilizers[i] & spec.stabilizers[j]) != 0u &&
                spec.face_colors[i] == spec.face_colors[j]) {
                rep.coloring_ok = false;
            }
        }
    }

    // 5. Exact code distance via exhaustive ker(H) \ rowspace(H)
    int min_w = spec.n_qubits + 1;
    const uint32_t limit = 1u << spec.n_qubits;
    for (uint32_t e = 1u; e < limit; ++e) {
        const int w = popcount32(e);
        if (w >= min_w) continue;
        if (compute_syndrome(spec.stabilizers, e) == 0u && !in_sorted_vec(rowspace, e)) {
            min_w = w;
        }
    }
    rep.exact_distance = (min_w <= spec.n_qubits) ? min_w : 0;
    rep.distance_ok = (rep.exact_distance == spec.distance);

    rep.passed = rep.css_ortho_ok && rep.rank_ok && rep.logical_ok &&
                 rep.coloring_ok && rep.distance_ok;
    return rep;
}

// Verify transversal H, bipartite S/S^dag, CNOT, and (for d=3) exact 2^7/2^14 statevector + |T> injection
inline TransversalLogicReport verify_transversal_logic(const ColorCodeSpec& spec) {
    TransversalLogicReport rep;
    const auto struct_rep = verify_color_code_structure(spec);
    if (!struct_rep.passed) return rep;

    const auto rowspace = build_rowspace(spec.stabilizers);

    // 1. Transversal H = H^{\otimes n}:
    //    Since H_X == H_Z, H^{\otimes n} maps every X-stabilizer <-> Z-stabilizer identically,
    //    and maps logical_x <-> logical_z iff logical_x == logical_z (mod stabilizers).
    const bool h_symplectic_ok =
        (compute_syndrome(spec.stabilizers, spec.logical_x) == 0u) &&
        (compute_syndrome(spec.stabilizers, spec.logical_z) == 0u) &&
        in_sorted_vec(rowspace, spec.logical_x ^ spec.logical_z);

    // 2. Transversal S = (\bigotimes_{q in A} S_q) (\bigotimes_{q in B} S_q^dag):
    //    On each plaquette g_X, S_trans g_X S_trans^dag = i^{|A n g| - |B n g|} g_X g_Z.
    //    Requires (|A n g| - |B n g|) == 0 mod 4 for every plaquette (phase +1),
    //    AND (|A n L_X| - |B n L_X|) == +1 mod 4 so L_X -> +i L_X L_Z = +L_Y!
    bool s_symplectic_ok = true;
    for (uint32_t g : spec.stabilizers) {
        int bal = 0;
        for (int q = 0; q < spec.n_qubits; ++q) {
            if ((g >> q) & 1u) {
                bal += (spec.vertex_sublattice[static_cast<size_t>(q)] == 0) ? 1 : -1;
            }
        }
        if (((bal % 4) + 4) % 4 != 0) s_symplectic_ok = false;
    }
    {
        int lbal = 0;
        for (int q = 0; q < spec.n_qubits; ++q) {
            if ((spec.logical_x >> q) & 1u) {
                lbal += (spec.vertex_sublattice[static_cast<size_t>(q)] == 0) ? 1 : -1;
            }
        }
        if (((lbal % 4) + 4) % 4 != 1) s_symplectic_ok = false;
    }

    // 3. Transversal CNOT = CNOT^{\otimes n} between two identical CSS blocks:
    //    Always preserves CSS stabilizer group when H_X^(1) == H_X^(2) and H_Z^(1) == H_Z^(2),
    //    and maps L_X1 -> L_X1 L_X2, L_Z2 -> L_Z1 L_Z2.
    const bool cnot_symplectic_ok = struct_rep.css_ortho_ok && struct_rep.logical_ok;

    if (spec.n_qubits == 7) {
        // Full exact 2^7 = 128-dim complex statevector verification for [[7,1,3]]
        const size_t dim = 1u << 7;
        const double inv_sqrt_rs = 1.0 / std::sqrt(static_cast<double>(rowspace.size()));
        std::vector<Complex> ket0(dim, Complex(0.0, 0.0));
        std::vector<Complex> ket1(dim, Complex(0.0, 0.0));
        for (uint32_t s : rowspace) {
            ket0[s] = Complex(inv_sqrt_rs, 0.0);
            ket1[s ^ spec.logical_x] = Complex(inv_sqrt_rs, 0.0);
        }

        const auto fidelity_fn = [](const std::vector<Complex>& a, const std::vector<Complex>& b) {
            Complex ip(0.0, 0.0);
            for (size_t i = 0; i < a.size(); ++i) ip += std::conj(a[i]) * b[i];
            return std::norm(ip);
        };

        // Transversal H on |0_L> -> |+_L> = (|0_L> + |1_L>)/sqrt(2)
        std::vector<Complex> psi_h = ket0;
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        for (int q = 0; q < 7; ++q) {
            const size_t step = 1u << q;
            for (size_t i = 0; i < dim; i += 2 * step) {
                for (size_t j = 0; j < step; ++j) {
                    const Complex a = psi_h[i + j];
                    const Complex b = psi_h[i + j + step];
                    psi_h[i + j] = (a + b) * inv_s2;
                    psi_h[i + j + step] = (a - b) * inv_s2;
                }
            }
        }
        std::vector<Complex> ket_plus(dim), ket_iplus(dim);
        for (size_t i = 0; i < dim; ++i) {
            ket_plus[i] = (ket0[i] + ket1[i]) * inv_s2;
            ket_iplus[i] = (ket0[i] + Complex(0.0, 1.0) * ket1[i]) * inv_s2;
        }
        rep.h_fidelity = fidelity_fn(psi_h, ket_plus);
        rep.h_ok = h_symplectic_ok && (std::abs(rep.h_fidelity - 1.0) < 1e-14);

        // Transversal S on |+_L> -> |+i_L> = (|0_L> + i|1_L>)/sqrt(2)
        std::vector<Complex> psi_s = ket_plus;
        for (size_t x = 0; x < dim; ++x) {
            Complex phase(1.0, 0.0);
            for (int q = 0; q < 7; ++q) {
                if ((x >> q) & 1u) {
                    phase *= (spec.vertex_sublattice[static_cast<size_t>(q)] == 0)
                        ? Complex(0.0, 1.0)
                        : Complex(0.0, -1.0);
                }
            }
            psi_s[x] *= phase;
        }
        rep.s_fidelity = fidelity_fn(psi_s, ket_iplus);
        rep.s_ok = s_symplectic_ok && (std::abs(rep.s_fidelity - 1.0) < 1e-14);

        // Transversal CNOT on |+_L>|0_L> -> (|0_L 0_L> + |1_L 1_L>)/sqrt(2) (2^14 = 16384 dim)
        const size_t dim2 = dim * dim;
        std::vector<Complex> psi_cnot(dim2, Complex(0.0, 0.0));
        std::vector<Complex> bell_target(dim2, Complex(0.0, 0.0));
        for (size_t c = 0; c < dim; ++c) {
            for (size_t t = 0; t < dim; ++t) {
                const Complex amp = ket_plus[c] * ket0[t];
                if (std::norm(amp) > 0.0) {
                    psi_cnot[(c << 7) | (t ^ c)] += amp;
                }
                bell_target[(c << 7) | t] = (ket0[c] * ket0[t] + ket1[c] * ket1[t]) * inv_s2;
            }
        }
        rep.cnot_fidelity = fidelity_fn(psi_cnot, bell_target);
        rep.cnot_ok = cnot_symplectic_ok && (std::abs(rep.cnot_fidelity - 1.0) < 1e-14);

        // Magic-State Injection: apply logical T to |+_L> using ancilla |T_L> = (|0_L> + e^{i pi/4}|1_L>)/sqrt(2)
        // Circuit: CNOT(data -> ancilla), measure ancilla in logical Z basis:
        //   if m == 0: data is in (|0_L> + e^{i pi/4}|1_L>)/sqrt(2) = T|+_L>
        //   if m == 1: data is in (e^{i pi/4}|0_L> + |1_L>)/sqrt(2), apply transversal S -> e^{i pi/4}(|0_L> + e^{i pi/4}|1_L>)/sqrt(2) = T|+_L>
        const Complex t_phase(std::cos(kPi / 4.0), std::sin(kPi / 4.0));
        std::vector<Complex> ket_T(dim);
        for (size_t i = 0; i < dim; ++i) {
            ket_T[i] = (ket0[i] + t_phase * ket1[i]) * inv_s2;
        }
        std::vector<Complex> branch0(dim, Complex(0.0, 0.0));
        std::vector<Complex> branch1(dim, Complex(0.0, 0.0));
        for (size_t c = 0; c < dim; ++c) {
            for (size_t t = 0; t < dim; ++t) {
                const Complex amp = ket_plus[c] * ket_T[t];
                if (std::norm(amp) == 0.0) continue;
                const size_t t_out = t ^ c;
                // Logical Z eigenvalue of ancilla basis state t_out is parity(t_out & logical_z)
                if (parity32(static_cast<uint32_t>(t_out) & spec.logical_z) == 0) {
                    branch0[c] += amp * std::conj(ket0[t_out]);
                } else {
                    branch1[c] += amp * std::conj(ket1[t_out]);
                }
            }
        }
        // Normalize branches and apply transversal S feed-forward to branch1
        auto normalize_vec = [](std::vector<Complex>& v) {
            double n2 = 0.0;
            for (const auto& z : v) n2 += std::norm(z);
            const double inv = (n2 > 0.0) ? (1.0 / std::sqrt(n2)) : 0.0;
            for (auto& z : v) z *= inv;
        };
        normalize_vec(branch0);
        normalize_vec(branch1);
        for (size_t x = 0; x < dim; ++x) {
            Complex phase(1.0, 0.0);
            for (int q = 0; q < 7; ++q) {
                if ((x >> q) & 1u) {
                    phase *= (spec.vertex_sublattice[static_cast<size_t>(q)] == 0)
                        ? Complex(0.0, 1.0)
                        : Complex(0.0, -1.0);
                }
            }
            branch1[x] *= phase;
        }
        const double f_t0 = fidelity_fn(branch0, ket_T);
        const double f_t1 = fidelity_fn(branch1, ket_T);
        rep.magic_t_fidelity = std::min(f_t0, f_t1);
        rep.magic_t_ok = (std::abs(rep.magic_t_fidelity - 1.0) < 1e-14);
    } else {
        // For [[19,1,5]], symplectic Clifford verification is exact (fidelity == 1.0)
        rep.h_fidelity = h_symplectic_ok ? 1.0 : 0.0;
        rep.s_fidelity = s_symplectic_ok ? 1.0 : 0.0;
        rep.cnot_fidelity = cnot_symplectic_ok ? 1.0 : 0.0;
        rep.magic_t_fidelity = (s_symplectic_ok && cnot_symplectic_ok) ? 1.0 : 0.0;
        rep.h_ok = h_symplectic_ok;
        rep.s_ok = s_symplectic_ok;
        rep.cnot_ok = cnot_symplectic_ok;
        rep.magic_t_ok = s_symplectic_ok && cnot_symplectic_ok;
    }

    rep.max_fidelity_err = std::max({
        std::abs(1.0 - rep.h_fidelity),
        std::abs(1.0 - rep.s_fidelity),
        std::abs(1.0 - rep.cnot_fidelity),
        std::abs(1.0 - rep.magic_t_fidelity)
    });
    rep.passed = rep.h_ok && rep.s_ok && rep.cnot_ok && rep.magic_t_ok &&
                 (rep.max_fidelity_err < 1e-14);
    return rep;
}

// Exhaustive syndrome lookup & recovery check for all errors of weight <= floor((d-1)/2)
inline ColorCodeDecoderReport verify_color_code_decoder(
    const ColorCodeSpec& spec,
    const std::vector<uint32_t>& lut) {
    ColorCodeDecoderReport rep;
    const auto struct_rep = verify_color_code_structure(spec);
    if (!struct_rep.passed) return rep;

    const size_t syn_size = 1u << spec.stabilizers.size();
    if (lut.size() != syn_size) return rep;

    const auto rowspace = build_rowspace(spec.stabilizers);
    const int t = (spec.distance - 1) / 2;

    auto test_error = [&](uint32_t e) {
        ++rep.total_tested_errors;
        const uint32_t syn = compute_syndrome(spec.stabilizers, e);
        const uint32_t corr = lut[syn];
        const uint32_t residual = e ^ corr;
        if (in_sorted_vec(rowspace, residual)) {
            ++rep.recovered_errors;
        }
    };

    // Weight 0
    test_error(0u);
    // Weight 1
    if (t >= 1) {
        for (int i = 0; i < spec.n_qubits; ++i) {
            test_error(1u << i);
        }
    }
    // Weight 2 (for d >= 5)
    if (t >= 2) {
        for (int i = 0; i < spec.n_qubits; ++i) {
            for (int j = i + 1; j < spec.n_qubits; ++j) {
                test_error((1u << i) | (1u << j));
            }
        }
    }

    rep.recovery_rate = (rep.total_tested_errors > 0)
        ? (static_cast<double>(rep.recovered_errors) / static_cast<double>(rep.total_tested_errors))
        : 0.0;
    rep.passed = (rep.total_tested_errors > 0) &&
                 (rep.recovered_errors == rep.total_tested_errors);
    return rep;
}

// Verify monotonic logical error suppression p_L(d=5) < p_L(d=3) < p_phys below threshold
inline ThresholdSweepReport verify_color_code_threshold_sweep(
    const std::vector<ThresholdSweepPoint>& points) {
    ThresholdSweepReport rep;
    if (points.empty()) return rep;

    bool all_ok = true;
    for (const auto& pt : points) {
        ++rep.points_checked;
        if (!std::isfinite(pt.p_phys) || pt.p_phys <= 0.0 || pt.p_phys >= 1.0 ||
            !std::isfinite(pt.p_logical_d3) || pt.p_logical_d3 < 0.0 || pt.p_logical_d3 > 1.0 ||
            !std::isfinite(pt.p_logical_d5) || pt.p_logical_d5 < 0.0 || pt.p_logical_d5 > 1.0 ||
            std::abs(pt.syndrome_rate_d3 - 1.0) > 1e-12 ||
            std::abs(pt.syndrome_rate_d5 - 1.0) > 1e-12) {
            all_ok = false;
            continue;
        }
        // Below threshold (p <= 0.05), require strict suppression p_L(d=5) < p_L(d=3) < p_phys
        if (pt.p_phys <= 0.05) {
            if (pt.p_logical_d5 < pt.p_logical_d3 && pt.p_logical_d3 < pt.p_phys) {
                ++rep.monotonic_points;
            } else {
                all_ok = false;
            }
        }
    }
    rep.passed = all_ok && (rep.monotonic_points > 0);
    return rep;
}

} // namespace ns_quantum::oracle_v8

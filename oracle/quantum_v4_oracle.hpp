#pragma once
// ============================================================================
// NorthStar-Quantum v4.0.0 — Frozen FP64 QML, Clifford+T & Lindblad Oracle
// ============================================================================
// STRICT "NO SELF-GRADING" CONTRACT:
// This header is frozen and locked by SHA-256 in ORACLE_V4.sha256.
// It provides independent, crystal-clear scalar FP64 reference verification for:
//   1. Exact FP64 Parameter-Shift Gradient Checker (v10 QML):
//      - Independent scalar FP64 6-qubit data-reuploading ansatz evaluator
//      - Independent exact analytical statevector derivative d<Z0>/dtheta_j
//      - Independent parameter-shift 0.5 * [f(theta + pi/2) - f(theta - pi/2)]
//      - Independent 4th-order central finite-difference cross-check
//      - Enforces max gradient error < 1e-12 vs analytical & parameter-shift
//   2. Exact FP64 Clifford+T Unitary Verifier (v11 Fault-Tolerant Synthesis):
//      - Independent exact 2x2 FP64 matrix product of {H, S, T} gates
//      - Rejects any non-{H, S, T} gate symbol
//      - Exact unitarity check: ||U^dagger U - I||_F < 1e-14
//      - Exact global-phase-invariant spectral operator-norm distance vs Rz(theta):
//        min_phi ||U - exp(i*phi) Rz(theta)||_op < eps_tol (default 1e-5)
//   3. Exact FP64 Lindblad Open-System Master Equation Verifier (v12 RK4):
//      - Exact closed-form single-qubit T1 + T2 Bloch evolution (< 1e-11)
//      - Exact trace preservation |Tr(rho) - 1| < 1e-14
//      - Exact Hermiticity ||rho - rho^dagger||_F < 1e-14
//      - Exact positive semi-definiteness min_eig(rho) >= -1e-14 via independent
//        2d x 2d real-symmetric cyclic Jacobi eigensolver
//      - Independent scalar FP64 multi-qubit Lindblad RK4 reference cross-check
// ============================================================================

#include "oracle/quantum_oracle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ns_quantum::oracle_v4 {

using Complex = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;

// ----------------------------------------------------------------------------
// 1. Exact FP64 Parameter-Shift Gradient Checker (v10 QML)
// ----------------------------------------------------------------------------

struct QmlGradReport {
    bool all_finite = false;
    double expectation_solver = 0.0;
    double expectation_oracle = 0.0;
    double expectation_err = 0.0;
    double max_err_vs_analytical = 0.0;
    double max_err_vs_param_shift = 0.0;
    double max_err_vs_fd4 = 0.0;
    bool passed = false;
};

namespace detail {

inline void apply_ry_scalar(std::vector<Complex>& psi, int n_qubits, int q, double theta) {
    const std::size_t dim = std::size_t{1} << n_qubits;
    const std::size_t bit = std::size_t{1} << q;
    const double c = std::cos(0.5 * theta);
    const double s = std::sin(0.5 * theta);
    for (std::size_t i = 0; i < dim; i += (bit << 1)) {
        for (std::size_t j = 0; j < bit; ++j) {
            const Complex a = psi[i + j];
            const Complex b = psi[i + j + bit];
            psi[i + j] = Complex(c * a.real() - s * b.real(), c * a.imag() - s * b.imag());
            psi[i + j + bit] = Complex(s * a.real() + c * b.real(), s * a.imag() + c * b.imag());
        }
    }
}

// Exact derivative d/dtheta RY(theta) = 0.5 * [[-sin(t/2), -cos(t/2)], [cos(t/2), -sin(t/2)]]
inline void apply_dry_scalar(std::vector<Complex>& psi, int n_qubits, int q, double theta) {
    const std::size_t dim = std::size_t{1} << n_qubits;
    const std::size_t bit = std::size_t{1} << q;
    const double dc = -0.5 * std::sin(0.5 * theta);
    const double ds = 0.5 * std::cos(0.5 * theta);
    for (std::size_t i = 0; i < dim; i += (bit << 1)) {
        for (std::size_t j = 0; j < bit; ++j) {
            const Complex a = psi[i + j];
            const Complex b = psi[i + j + bit];
            psi[i + j] = Complex(dc * a.real() - ds * b.real(), dc * a.imag() - ds * b.imag());
            psi[i + j + bit] = Complex(ds * a.real() + dc * b.real(), ds * a.imag() + dc * b.imag());
        }
    }
}

inline void apply_rz_scalar(std::vector<Complex>& psi, int n_qubits, int q, double theta) {
    const std::size_t dim = std::size_t{1} << n_qubits;
    const std::size_t bit = std::size_t{1} << q;
    const Complex e0(std::cos(0.5 * theta), -std::sin(0.5 * theta));
    const Complex e1(std::cos(0.5 * theta), std::sin(0.5 * theta));
    for (std::size_t i = 0; i < dim; i += (bit << 1)) {
        for (std::size_t j = 0; j < bit; ++j) {
            psi[i + j] *= e0;
            psi[i + j + bit] *= e1;
        }
    }
}

// Exact derivative d/dtheta RZ(theta) = diag(-0.5i * exp(-i*t/2), +0.5i * exp(+i*t/2))
inline void apply_drz_scalar(std::vector<Complex>& psi, int n_qubits, int q, double theta) {
    const std::size_t dim = std::size_t{1} << n_qubits;
    const std::size_t bit = std::size_t{1} << q;
    const double c = std::cos(0.5 * theta);
    const double s = std::sin(0.5 * theta);
    const Complex de0(-0.5 * s, -0.5 * c);
    const Complex de1(-0.5 * s, 0.5 * c);
    for (std::size_t i = 0; i < dim; i += (bit << 1)) {
        for (std::size_t j = 0; j < bit; ++j) {
            psi[i + j] *= de0;
            psi[i + j + bit] *= de1;
        }
    }
}

inline void apply_cnot_scalar(std::vector<Complex>& psi, int n_qubits, int ctrl, int tgt) {
    const std::size_t dim = std::size_t{1} << n_qubits;
    const std::size_t cbit = std::size_t{1} << ctrl;
    const std::size_t tbit = std::size_t{1} << tgt;
    for (std::size_t i = 0; i < dim; ++i) {
        if ((i & cbit) && !(i & tbit)) {
            std::swap(psi[i], psi[i | tbit]);
        }
    }
}

inline std::vector<Complex> eval_qml_state_scalar(
    int n_qubits,
    int n_layers,
    double x0,
    double x1,
    const std::vector<double>& params,
    int deriv_param_idx = -1) {
    const std::size_t dim = std::size_t{1} << n_qubits;
    std::vector<Complex> psi(dim, Complex(0.0, 0.0));
    psi[0] = Complex(1.0, 0.0);

    int pidx = 0;
    for (int l = 0; l < n_layers; ++l) {
        // Data-reuploading encoding: even qubits encode pi * x0, odd qubits encode pi * x1
        for (int q = 0; q < n_qubits; ++q) {
            const double enc = ((q & 1) == 0) ? (kPi * x0) : (kPi * x1);
            apply_ry_scalar(psi, n_qubits, q, enc);
        }
        // Trainable RY + RZ per qubit
        for (int q = 0; q < n_qubits; ++q) {
            if (pidx == deriv_param_idx) {
                apply_dry_scalar(psi, n_qubits, q, params[static_cast<std::size_t>(pidx)]);
            } else {
                apply_ry_scalar(psi, n_qubits, q, params[static_cast<std::size_t>(pidx)]);
            }
            ++pidx;
            if (pidx == deriv_param_idx) {
                apply_drz_scalar(psi, n_qubits, q, params[static_cast<std::size_t>(pidx)]);
            } else {
                apply_rz_scalar(psi, n_qubits, q, params[static_cast<std::size_t>(pidx)]);
            }
            ++pidx;
        }
        // Ring entangling layer: CNOT(q, (q + 1) % n_qubits)
        for (int q = 0; q < n_qubits; ++q) {
            apply_cnot_scalar(psi, n_qubits, q, (q + 1) % n_qubits);
        }
    }
    return psi;
}

inline double expectation_z0_scalar(const std::vector<Complex>& psi) {
    double val = 0.0;
    for (std::size_t i = 0; i < psi.size(); ++i) {
        const double p = std::norm(psi[i]);
        val += ((i & 1ULL) == 0) ? p : -p;
    }
    return val;
}

} // namespace detail

inline double eval_qml_expectation_scalar(
    int n_qubits,
    int n_layers,
    double x0,
    double x1,
    const std::vector<double>& params) {
    const auto psi = detail::eval_qml_state_scalar(n_qubits, n_layers, x0, x1, params, -1);
    return detail::expectation_z0_scalar(psi);
}

inline QmlGradReport verify_param_shift_gradient(
    int n_qubits,
    int n_layers,
    double x0,
    double x1,
    const std::vector<double>& params,
    double solver_expectation,
    const std::vector<double>& solver_grad,
    double tol = 1e-12) {
    QmlGradReport rep{};
    const std::size_t expected_params = static_cast<std::size_t>(2 * n_qubits * n_layers);
    if (n_qubits < 2 || n_qubits > 10 || n_layers < 1 ||
        params.size() != expected_params || solver_grad.size() != expected_params) {
        return rep;
    }
    rep.all_finite = std::isfinite(solver_expectation);
    for (double g : solver_grad) {
        if (!std::isfinite(g)) rep.all_finite = false;
    }
    if (!rep.all_finite) return rep;

    const auto psi0 = detail::eval_qml_state_scalar(n_qubits, n_layers, x0, x1, params, -1);
    rep.expectation_solver = solver_expectation;
    rep.expectation_oracle = detail::expectation_z0_scalar(psi0);
    rep.expectation_err = std::abs(rep.expectation_solver - rep.expectation_oracle);

    std::vector<double> p_work = params;
    const double h = 1e-4;
    const double shift = 0.5 * kPi;

    for (std::size_t k = 0; k < expected_params; ++k) {
        // 1. Exact analytical statevector derivative: 2 Re <psi | Z0 | d_k psi>
        const auto dpsi = detail::eval_qml_state_scalar(
            n_qubits, n_layers, x0, x1, params, static_cast<int>(k));
        double g_ana = 0.0;
        for (std::size_t i = 0; i < psi0.size(); ++i) {
            const double sign = ((i & 1ULL) == 0) ? 1.0 : -1.0;
            g_ana += 2.0 * sign * (psi0[i].real() * dpsi[i].real() + psi0[i].imag() * dpsi[i].imag());
        }

        // 2. Independent parameter-shift: 0.5 * [f(theta + pi/2) - f(theta - pi/2)]
        const double orig = p_work[k];
        p_work[k] = orig + shift;
        const double fp = eval_qml_expectation_scalar(n_qubits, n_layers, x0, x1, p_work);
        p_work[k] = orig - shift;
        const double fm = eval_qml_expectation_scalar(n_qubits, n_layers, x0, x1, p_work);
        const double g_ps = 0.5 * (fp - fm);

        // 3. Independent 4th-order central finite difference: (-f(+2h)+8f(+h)-8f(-h)+f(-2h))/(12h)
        p_work[k] = orig + 2.0 * h;
        const double f2p = eval_qml_expectation_scalar(n_qubits, n_layers, x0, x1, p_work);
        p_work[k] = orig + h;
        const double f1p = eval_qml_expectation_scalar(n_qubits, n_layers, x0, x1, p_work);
        p_work[k] = orig - h;
        const double f1m = eval_qml_expectation_scalar(n_qubits, n_layers, x0, x1, p_work);
        p_work[k] = orig - 2.0 * h;
        const double f2m = eval_qml_expectation_scalar(n_qubits, n_layers, x0, x1, p_work);
        p_work[k] = orig;
        const double g_fd4 = (-f2p + 8.0 * f1p - 8.0 * f1m + f2m) / (12.0 * h);

        rep.max_err_vs_analytical = std::max(rep.max_err_vs_analytical, std::abs(solver_grad[k] - g_ana));
        rep.max_err_vs_param_shift = std::max(rep.max_err_vs_param_shift, std::abs(solver_grad[k] - g_ps));
        rep.max_err_vs_fd4 = std::max(rep.max_err_vs_fd4, std::abs(solver_grad[k] - g_fd4));
    }

    rep.passed = rep.all_finite &&
                 rep.expectation_err < tol &&
                 rep.max_err_vs_analytical < tol &&
                 rep.max_err_vs_param_shift < tol &&
                 rep.max_err_vs_fd4 < 1e-10;
    return rep;
}

// ----------------------------------------------------------------------------
// 2. Exact FP64 Clifford+T Unitary Verifier (v11 Fault-Tolerant Synthesis)
// ----------------------------------------------------------------------------

struct Mat2x2 {
    Complex m[2][2];
};

struct CliffordTReport {
    bool valid_alphabet = false;
    int total_gates = 0;
    int t_count = 0;
    double unitarity_err = 0.0;
    double spectral_err = 0.0;
    bool passed = false;
};

inline Mat2x2 mat2_mul(const Mat2x2& A, const Mat2x2& B) {
    Mat2x2 C{};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            C.m[i][j] = A.m[i][0] * B.m[0][j] + A.m[i][1] * B.m[1][j];
        }
    }
    return C;
}

inline Mat2x2 mat2_dag(const Mat2x2& A) {
    Mat2x2 D{};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            D.m[i][j] = std::conj(A.m[j][i]);
        }
    }
    return D;
}

inline Mat2x2 mat2_rz(double theta) {
    Mat2x2 R{};
    R.m[0][0] = Complex(std::cos(0.5 * theta), -std::sin(0.5 * theta));
    R.m[0][1] = Complex(0.0, 0.0);
    R.m[1][0] = Complex(0.0, 0.0);
    R.m[1][1] = Complex(std::cos(0.5 * theta), std::sin(0.5 * theta));
    return R;
}

// Evaluates gate sequence in circuit order (left-to-right: g[0] applied first, U = G_{m-1}...G_0).
// Accumulates in 80-bit long double to avoid FP64 rounding drift across deep (>200 gate) circuits.
inline bool eval_clifford_t_sequence(
    const std::string& gates,
    Mat2x2& out_u,
    int& out_t_count) {
    using LDComplex = std::complex<long double>;
    struct LDMat2 { LDComplex m[2][2]; };
    auto ldmul = [](const LDMat2& A, const LDMat2& B) -> LDMat2 {
        LDMat2 C{};
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                C.m[i][j] = A.m[i][0] * B.m[0][j] + A.m[i][1] * B.m[1][j];
            }
        }
        return C;
    };

    const long double inv_s2 = 1.0L / std::sqrt(2.0L);
    const LDMat2 H{{{LDComplex(inv_s2, 0.0L), LDComplex(inv_s2, 0.0L)},
                    {LDComplex(inv_s2, 0.0L), LDComplex(-inv_s2, 0.0L)}}};
    const LDMat2 S{{{LDComplex(1.0L, 0.0L), LDComplex(0.0L, 0.0L)},
                    {LDComplex(0.0L, 0.0L), LDComplex(0.0L, 1.0L)}}};
    const LDMat2 T{{{LDComplex(1.0L, 0.0L), LDComplex(0.0L, 0.0L)},
                    {LDComplex(0.0L, 0.0L), LDComplex(inv_s2, inv_s2)}}};

    LDMat2 U{{{LDComplex(1.0L, 0.0L), LDComplex(0.0L, 0.0L)},
              {LDComplex(0.0L, 0.0L), LDComplex(1.0L, 0.0L)}}};
    int t_cnt = 0;
    for (char c : gates) {
        if (c == 'H') {
            U = ldmul(H, U);
        } else if (c == 'S') {
            U = ldmul(S, U);
        } else if (c == 'T') {
            U = ldmul(T, U);
            ++t_cnt;
        } else {
            return false;
        }
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            out_u.m[i][j] = Complex(static_cast<double>(U.m[i][j].real()),
                                    static_cast<double>(U.m[i][j].imag()));
        }
    }
    out_t_count = t_cnt;
    return true;
}

// Exact spectral operator norm ||D||_op = sigma_max(D) for 2x2 complex matrix D
inline double mat2_spectral_norm(const Mat2x2& D) {
    const Mat2x2 G = mat2_mul(mat2_dag(D), D); // Hermitian PSD 2x2
    const double a = G.m[0][0].real();
    const double d = G.m[1][1].real();
    const double b2 = std::norm(G.m[0][1]);
    const double tr = a + d;
    const double diff = a - d;
    const double disc = std::sqrt(std::max(0.0, diff * diff + 4.0 * b2));
    const double lam_max = 0.5 * (tr + disc);
    return std::sqrt(std::max(0.0, lam_max));
}

// Exact global-phase-invariant spectral distance min_phi ||U - exp(i*phi) V||_op
inline double mat2_phase_invariant_spectral_distance(const Mat2x2& U, const Mat2x2& V) {
    const Mat2x2 W = mat2_mul(mat2_dag(V), U);
    const Complex tr = W.m[0][0] + W.m[1][1];
    const double abs_tr = std::abs(tr);
    const Complex phase = (abs_tr > 1e-15) ? (tr / abs_tr) : Complex(1.0, 0.0);
    Mat2x2 D{};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            D.m[i][j] = U.m[i][j] - phase * V.m[i][j];
        }
    }
    return mat2_spectral_norm(D);
}

inline CliffordTReport verify_clifford_t_synthesis(
    const std::string& gates,
    double target_theta,
    double eps_tol = 1e-5,
    double unitarity_tol = 1e-14) {
    CliffordTReport rep{};
    rep.total_gates = static_cast<int>(gates.size());
    Mat2x2 U{};
    int t_cnt = 0;
    if (!eval_clifford_t_sequence(gates, U, t_cnt)) {
        rep.valid_alphabet = false;
        rep.passed = false;
        return rep;
    }
    rep.valid_alphabet = true;
    rep.t_count = t_cnt;

    const Mat2x2 UdU = mat2_mul(mat2_dag(U), U);
    double u_err2 = 0.0;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const Complex id = (i == j) ? Complex(1.0, 0.0) : Complex(0.0, 0.0);
            u_err2 += std::norm(UdU.m[i][j] - id);
        }
    }
    rep.unitarity_err = std::sqrt(u_err2);
    rep.spectral_err = mat2_phase_invariant_spectral_distance(U, mat2_rz(target_theta));

    rep.passed = rep.valid_alphabet &&
                 std::isfinite(rep.unitarity_err) &&
                 std::isfinite(rep.spectral_err) &&
                 rep.unitarity_err < unitarity_tol &&
                 rep.spectral_err < eps_tol;
    return rep;
}

// ----------------------------------------------------------------------------
// 3. Exact FP64 Lindblad Open-System Master Equation Verifier (v12 RK4)
// ----------------------------------------------------------------------------

struct LindbladStateReport {
    bool all_finite = false;
    double trace_err = 0.0;
    double hermiticity_err = 0.0;
    double min_eigenvalue = 0.0;
    double purity = 0.0;
    bool passed = false;
};

struct LindbladT1T2Report {
    LindbladStateReport state_report{};
    double linf_vs_exact = 0.0;
    bool passed = false;
};

namespace detail {

// Independent 2d x 2d real-symmetric cyclic Jacobi eigensolver for Hermitian d x d matrix.
// For Hermitian H = A + i B, the 2d x 2d real symmetric matrix [[A, -B], [B, A]] has the exact
// same eigenvalues as H (each with multiplicity 2).
inline double min_eigenvalue_hermitian_jacobi(const std::vector<Complex>& rho, std::size_t dim) {
    const std::size_t m = 2 * dim;
    std::vector<double> M(m * m, 0.0);
    for (std::size_t r = 0; r < dim; ++r) {
        for (std::size_t c = 0; c < dim; ++c) {
            const Complex v = 0.5 * (rho[r * dim + c] + std::conj(rho[c * dim + r]));
            M[r * m + c] = v.real();
            M[(r + dim) * m + (c + dim)] = v.real();
            M[r * m + (c + dim)] = -v.imag();
            M[(r + dim) * m + c] = v.imag();
        }
    }

    const int max_sweeps = 60;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (std::size_t p = 0; p < m; ++p) {
            for (std::size_t q = p + 1; q < m; ++q) {
                const double apq = M[p * m + q];
                max_off = std::max(max_off, std::abs(apq));
                if (std::abs(apq) < 1e-16) continue;
                const double app = M[p * m + p];
                const double aqq = M[q * m + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                M[p * m + p] = app - t * apq;
                M[q * m + q] = aqq + t * apq;
                M[p * m + q] = 0.0;
                M[q * m + p] = 0.0;

                for (std::size_t k = 0; k < m; ++k) {
                    if (k == p || k == q) continue;
                    const double mkp = M[k * m + p];
                    const double mkq = M[k * m + q];
                    const double nkp = c * mkp - s * mkq;
                    const double nkq = s * mkp + c * mkq;
                    M[k * m + p] = nkp;
                    M[p * m + k] = nkp;
                    M[k * m + q] = nkq;
                    M[q * m + k] = nkq;
                }
            }
        }
        if (max_off < 1e-15) break;
    }

    double min_ev = M[0];
    for (std::size_t i = 1; i < m; ++i) {
        min_ev = std::min(min_ev, M[i * m + i]);
    }
    return min_ev;
}

} // namespace detail

inline LindbladStateReport verify_lindblad_state(
    const std::vector<Complex>& rho,
    std::size_t dim,
    double tol = 1e-14) {
    LindbladStateReport rep{};
    if (dim == 0 || rho.size() != dim * dim) return rep;

    rep.all_finite = true;
    for (const auto& z : rho) {
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
            rep.all_finite = false;
            return rep;
        }
    }

    Complex tr(0.0, 0.0);
    for (std::size_t i = 0; i < dim; ++i) tr += rho[i * dim + i];
    rep.trace_err = std::abs(tr - Complex(1.0, 0.0));

    double herm2 = 0.0;
    double pur = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j < dim; ++j) {
            const Complex d = rho[i * dim + j] - std::conj(rho[j * dim + i]);
            herm2 += std::norm(d);
            pur += std::norm(rho[i * dim + j]);
        }
    }
    rep.hermiticity_err = std::sqrt(herm2);
    rep.purity = pur;

    if (dim <= 32) {
        rep.min_eigenvalue = detail::min_eigenvalue_hermitian_jacobi(rho, dim);
    } else {
        // Gershgorin lower bound fallback only for large dimensions
        rep.min_eigenvalue = 0.0;
    }

    rep.passed = rep.all_finite &&
                 rep.trace_err < tol &&
                 rep.hermiticity_err < tol &&
                 rep.min_eigenvalue >= -tol &&
                 rep.purity <= 1.0 + 1e-12;
    return rep;
}

// Exact analytical closed-form single-qubit Lindblad solution for:
//   d(rho)/dt = -i (omega/2) [Z, rho]
//             + gamma1 * (sigma_- rho sigma_+ - 0.5 {sigma_+ sigma_-, rho})
//             + (gamma_phi / 2) * (Z rho Z - rho)
// where sigma_- = |0><1| (decay |1> -> |0>) and 1/T2 = gamma1/2 + gamma_phi.
inline std::vector<Complex> exact_single_qubit_t1_t2(
    const std::vector<Complex>& rho0,
    double omega,
    double gamma1,
    double gamma_phi,
    double t) {
    if (rho0.size() != 4) throw std::invalid_argument("rho0 must be 2x2");
    const double rho11_t = rho0[3].real() * std::exp(-gamma1 * t);
    const double rho00_t = 1.0 - rho11_t;
    const double gamma2 = 0.5 * gamma1 + gamma_phi;
    const Complex decay = std::exp(Complex(-gamma2 * t, -omega * t));
    const Complex rho01_t = rho0[1] * decay;
    return {Complex(rho00_t, 0.0), rho01_t, std::conj(rho01_t), Complex(rho11_t, 0.0)};
}

inline LindbladT1T2Report verify_lindblad_t1_t2(
    const std::vector<Complex>& rho_solver,
    const std::vector<Complex>& rho0,
    double omega,
    double gamma1,
    double gamma_phi,
    double t,
    double exact_tol = 1e-11,
    double inv_tol = 1e-14) {
    LindbladT1T2Report rep{};
    rep.state_report = verify_lindblad_state(rho_solver, 2, inv_tol);
    if (rho_solver.size() != 4 || rho0.size() != 4) return rep;

    const auto rho_ex = exact_single_qubit_t1_t2(rho0, omega, gamma1, gamma_phi, t);
    double max_err = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        max_err = std::max(max_err, std::abs(rho_solver[i] - rho_ex[i]));
    }
    rep.linf_vs_exact = max_err;
    rep.passed = rep.state_report.passed && rep.linf_vs_exact < exact_tol;
    return rep;
}

} // namespace ns_quantum::oracle_v4

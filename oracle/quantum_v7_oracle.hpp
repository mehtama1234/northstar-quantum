#pragma once
// ============================================================================
// NorthStar-Quantum v7.0.0 — Frozen FP64 QSP/QSVT & Quantum Gibbs/TFD Oracle
// ============================================================================
// STRICT "NO SELF-GRADING" CONTRACT:
// This header is frozen and locked by SHA-256 in ORACLE_V7.sha256.
// It provides independent, crystal-clear scalar FP64 verification:
//   1. Quantum Signal Processing (QSP) / QSVT Oracle (v17):
//      - Independently multiplies the exact SU(2) QSP gate sequence:
//          U_Phi(x) = exp(i*phi_0*Z) * prod_{k=1}^d [ W(x) * exp(i*phi_k*Z) ]
//        where W(x) = [[x, i*sqrt(1-x^2)], [i*sqrt(1-x^2), x]], on dense grid
//        points x in [-1, 1].
//      - Verifies exact SU(2) unitarity ||U^dagger U - I||_F < 1e-13 and
//        |det(U) - 1| < 1e-13.
//      - Verifies exact QSP normalization |P(x)|^2 + (1-x^2)|Q(x)|^2 = 1 (< 1e-13).
//      - Verifies polynomial parity symmetry Re P(-x) == (-1)^d Re P(x) (< 1e-12).
//      - Verifies max_x |Re P(x) - f_target(x)| < max_allowed_error (default 1e-6)
//        for:
//          * Jacobi-Anger Hamiltonian simulation: f(x) = cos(tau * x)
//          * HHL/QSVT matrix inversion: f(x) = 1 / (2 * kappa * x) on
//            [-1, -1/kappa] U [1/kappa, 1]
//          * Eigenvalue sign/threshold filter: f(x) = 0.9 * erf(beta * x)
//      - Also provides verify_qsp_unitary_grid() to adversarially reject
//        non-unitary 2x2 sequences.
//   2. Exact Quantum Gibbs State & Helmholtz Free-Energy Oracle (v18):
//      - Independently constructs the exact 2^n x 2^n real symmetric Hamiltonian
//        for 1D Heisenberg XXX and TFIM spin chains (n = 2..8).
//      - Independently diagonalizes H = V Lambda V^T via Householder
//        tridiagonalization + implicit Wilkinson-shift QL with full eigenvectors.
//      - Constructs exact thermal Gibbs state rho_beta = exp(-beta H) / Z.
//      - Verifies Tr(rho) = 1 (< 1e-13), Hermiticity ||rho - rho^T||_F < 1e-13,
//        PSD lambda_min(rho) >= -1e-13, exact Gibbs free-energy optimality
//        F(rho) >= F(rho_exact) - 1e-12, exact Hilbert-Schmidt match
//        ||rho - rho_exact||_F < 1e-11, exact Helmholtz free energy, von Neumann
//        entropy, and exact specific heat C_v(beta) = beta^2 (<H^2> - <H>^2) >= 0.
//      - Verifies Thermofield-Double (TFD) purification Tr_R(|TFD><TFD|) == rho_exact.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ns_quantum::oracle_v7 {

// ----------------------------------------------------------------------------
// 1. Quantum Signal Processing (QSP) / QSVT Oracle (v17)
// ----------------------------------------------------------------------------

enum class QspTarget : int {
    JacobiAngerCos = 0,   // f(x) = cos(param * x) on [-1, 1]
    MatrixInversion = 1,  // f(x) = 1 / (2 * param * x) on [-1, -1/param] U [1/param, 1]
    SignFilter = 2        // f(x) = 0.9 * erf(param * x) on [-1, 1]
};

struct QspTaskSpec {
    QspTarget target = QspTarget::JacobiAngerCos;
    double param = 2.0;               // tau, kappa, or sharpness beta
    double max_allowed_error = 1e-6;  // sup-norm approximation bound
    int n_grid = 257;                 // dense evaluation grid on [-1, 1]
};

using Mat2c = std::array<std::complex<double>, 4>; // row-major: [u00, u01, u10, u11]

struct QspOracleReport {
    bool phases_valid = false;
    bool all_finite = false;
    bool unitarity_ok = false;
    bool pq_identity_ok = false;
    bool parity_ok = false;
    bool approx_ok = false;
    int degree = 0;
    double max_unitarity_err = 0.0;
    double max_det_err = 0.0;
    double max_pq_err = 0.0;
    double max_parity_err = 0.0;
    double max_approx_err = 0.0;
    bool passed = false;
};

namespace detail {

inline double target_value(const QspTaskSpec& spec, double x) {
    if (spec.target == QspTarget::JacobiAngerCos) {
        return std::cos(spec.param * x);
    }
    if (spec.target == QspTarget::MatrixInversion) {
        return 1.0 / (2.0 * spec.param * x);
    }
    return 0.9 * std::erf(spec.param * x);
}

inline bool in_target_domain(const QspTaskSpec& spec, double x) {
    if (spec.target == QspTarget::MatrixInversion) {
        return std::abs(x) >= (1.0 / spec.param) - 1e-12;
    }
    return true;
}

inline int expected_parity(const QspTaskSpec& spec) {
    if (spec.target == QspTarget::JacobiAngerCos) {
        return 0; // even
    }
    return 1; // odd (MatrixInversion, SignFilter)
}

inline Mat2c mul2(const Mat2c& A, const Mat2c& B) {
    return Mat2c{
        A[0] * B[0] + A[1] * B[2],
        A[0] * B[1] + A[1] * B[3],
        A[2] * B[0] + A[3] * B[2],
        A[2] * B[1] + A[3] * B[3]
    };
}

inline Mat2c eval_qsp_unitary_scalar(const std::vector<double>& phases, double x) {
    const double xc = std::clamp(x, -1.0, 1.0);
    const double s = std::sqrt(std::max(0.0, 1.0 - xc * xc));
    const Mat2c W{
        std::complex<double>(xc, 0.0), std::complex<double>(0.0, s),
        std::complex<double>(0.0, s),  std::complex<double>(xc, 0.0)
    };

    const std::complex<double> e0(std::cos(phases[0]), std::sin(phases[0]));
    Mat2c U{e0, {0.0, 0.0}, {0.0, 0.0}, std::conj(e0)};

    for (std::size_t k = 1; k < phases.size(); ++k) {
        U = mul2(U, W);
        const std::complex<double> ek(std::cos(phases[k]), std::sin(phases[k]));
        const Mat2c Rz{ek, {0.0, 0.0}, {0.0, 0.0}, std::conj(ek)};
        U = mul2(U, Rz);
    }
    return U;
}

inline double su2_unitarity_error(const Mat2c& U) {
    // ||U^dagger U - I||_F
    const std::complex<double> g00 = std::conj(U[0]) * U[0] + std::conj(U[2]) * U[2] - 1.0;
    const std::complex<double> g01 = std::conj(U[0]) * U[1] + std::conj(U[2]) * U[3];
    const std::complex<double> g10 = std::conj(U[1]) * U[0] + std::conj(U[3]) * U[2];
    const std::complex<double> g11 = std::conj(U[1]) * U[1] + std::conj(U[3]) * U[3] - 1.0;
    return std::sqrt(std::norm(g00) + std::norm(g01) + std::norm(g10) + std::norm(g11));
}

inline double su2_det_error(const Mat2c& U) {
    const std::complex<double> det = U[0] * U[3] - U[1] * U[2];
    return std::abs(det - std::complex<double>(1.0, 0.0));
}

} // namespace detail

// Independent verification of an SU(2) QSP phase sequence on a dense grid.
inline QspOracleReport verify_qsp_sequence(
    const QspTaskSpec& spec,
    const std::vector<double>& phases) {
    QspOracleReport rep{};
    if (phases.size() < 2 || spec.n_grid < 17 || !std::isfinite(spec.param) ||
        spec.param <= 0.0 || !std::isfinite(spec.max_allowed_error) ||
        spec.max_allowed_error <= 0.0) {
        return rep;
    }
    if (spec.target == QspTarget::MatrixInversion && spec.param <= 1.0) {
        return rep;
    }
    rep.phases_valid = true;
    rep.degree = static_cast<int>(phases.size()) - 1;

    rep.all_finite = true;
    for (double p : phases) {
        if (!std::isfinite(p)) {
            rep.all_finite = false;
            return rep;
        }
    }

    const int n_pts = (spec.n_grid % 2 == 0) ? (spec.n_grid + 1) : spec.n_grid;
    const int parity_sign = (detail::expected_parity(spec) == 0) ? 1 : -1;
    const bool degree_parity_matches = ((rep.degree % 2) == detail::expected_parity(spec));

    double max_u_err = 0.0;
    double max_d_err = 0.0;
    double max_pq_err = 0.0;
    double max_par_err = 0.0;
    double max_app_err = 0.0;
    int domain_count = 0;

    for (int i = 0; i < n_pts; ++i) {
        const double x = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n_pts - 1);
        const Mat2c U = detail::eval_qsp_unitary_scalar(phases, x);
        const Mat2c Um = detail::eval_qsp_unitary_scalar(phases, -x);

        max_u_err = std::max(max_u_err, detail::su2_unitarity_error(U));
        max_d_err = std::max(max_d_err, detail::su2_det_error(U));

        // |P(x)|^2 + (1 - x^2)|Q(x)|^2 = |U_00|^2 + |U_01|^2 = 1
        const double pq_sum = std::norm(U[0]) + std::norm(U[1]);
        max_pq_err = std::max(max_pq_err, std::abs(pq_sum - 1.0));

        // Parity symmetry: Re P(-x) == (-1)^d Re P(x)
        const double par_err = std::abs(Um[0].real() - static_cast<double>(parity_sign) * U[0].real());
        max_par_err = std::max(max_par_err, par_err);

        if (detail::in_target_domain(spec, x)) {
            const double target_val = detail::target_value(spec, x);
            const double app_err = std::abs(U[0].real() - target_val);
            max_app_err = std::max(max_app_err, app_err);
            ++domain_count;
        }
    }

    rep.max_unitarity_err = max_u_err;
    rep.max_det_err = max_d_err;
    rep.max_pq_err = max_pq_err;
    rep.max_parity_err = max_par_err;
    rep.max_approx_err = max_app_err;

    rep.unitarity_ok = (max_u_err < 1e-13) && (max_d_err < 1e-13);
    rep.pq_identity_ok = (max_pq_err < 1e-13);
    rep.parity_ok = degree_parity_matches && (max_par_err < 1e-12);
    rep.approx_ok = (domain_count > 0) && (max_app_err < spec.max_allowed_error);

    rep.passed = rep.phases_valid && rep.all_finite && rep.unitarity_ok &&
                 rep.pq_identity_ok && rep.parity_ok && rep.approx_ok;
    return rep;
}

// Independent verification of externally supplied SU(2) QSP matrices on a grid
// (allows adversarial testing of non-unitary sequences).
inline QspOracleReport verify_qsp_unitary_grid(
    const QspTaskSpec& spec,
    int degree,
    const std::vector<double>& xs,
    const std::vector<Mat2c>& mats) {
    QspOracleReport rep{};
    if (degree < 1 || xs.empty() || xs.size() != mats.size()) {
        return rep;
    }
    rep.phases_valid = true;
    rep.degree = degree;
    rep.all_finite = true;

    double max_u_err = 0.0;
    double max_d_err = 0.0;
    double max_pq_err = 0.0;
    double max_app_err = 0.0;
    int domain_count = 0;

    for (std::size_t i = 0; i < xs.size(); ++i) {
        if (!std::isfinite(xs[i])) {
            rep.all_finite = false;
            return rep;
        }
        const Mat2c& U = mats[i];
        for (int k = 0; k < 4; ++k) {
            if (!std::isfinite(U[k].real()) || !std::isfinite(U[k].imag())) {
                rep.all_finite = false;
                return rep;
            }
        }
        max_u_err = std::max(max_u_err, detail::su2_unitarity_error(U));
        max_d_err = std::max(max_d_err, detail::su2_det_error(U));
        max_pq_err = std::max(max_pq_err, std::abs(std::norm(U[0]) + std::norm(U[1]) - 1.0));
        if (detail::in_target_domain(spec, xs[i])) {
            max_app_err = std::max(max_app_err, std::abs(U[0].real() - detail::target_value(spec, xs[i])));
            ++domain_count;
        }
    }

    rep.max_unitarity_err = max_u_err;
    rep.max_det_err = max_d_err;
    rep.max_pq_err = max_pq_err;
    rep.max_approx_err = max_app_err;

    rep.unitarity_ok = (max_u_err < 1e-13) && (max_d_err < 1e-13);
    rep.pq_identity_ok = (max_pq_err < 1e-13);
    rep.parity_ok = ((degree % 2) == detail::expected_parity(spec));
    rep.approx_ok = (domain_count > 0) && (max_app_err < spec.max_allowed_error);

    rep.passed = rep.phases_valid && rep.all_finite && rep.unitarity_ok &&
                 rep.pq_identity_ok && rep.parity_ok && rep.approx_ok;
    return rep;
}

// ----------------------------------------------------------------------------
// 2. Exact Quantum Gibbs State & Helmholtz Free-Energy Oracle (v18)
// ----------------------------------------------------------------------------

enum class SpinModel : int {
    HeisenbergXXX = 0,
    TFIM = 1
};

struct SpinChainSpec {
    SpinModel model = SpinModel::HeisenbergXXX;
    int n_qubits = 4;
    double J = 1.0;
    double h = 0.0;
    bool periodic = false;
};

struct ExactThermalReference {
    int dim = 0;
    double beta = 0.0;
    double ground_energy = 0.0;
    double log_Z = 0.0;
    double free_energy = 0.0;     // F = -(1/beta) ln Z
    double internal_energy = 0.0; // U = <H>
    double entropy = 0.0;         // S = -Tr(rho ln rho) = beta * (U - F)
    double specific_heat = 0.0;   // C_v = beta^2 (<H^2> - <H>^2)
    std::vector<double> eigenvalues;
    std::vector<double> rho_exact; // dim x dim row-major
};

struct GibbsOracleReport {
    bool dims_valid = false;
    bool all_finite = false;
    bool trace_ok = false;
    bool hermitian_ok = false;
    bool psd_ok = false;
    bool free_energy_bound_ok = false;
    bool free_energy_match_ok = false;
    bool entropy_match_ok = false;
    bool specific_heat_ok = false;
    bool density_match_ok = false;
    double trace_err = 0.0;
    double hermiticity_err = 0.0;
    double min_eigenvalue = 0.0;
    double candidate_free_energy = 0.0;
    double exact_free_energy = 0.0;
    double free_energy_err = 0.0;
    double entropy_err = 0.0;
    double specific_heat_err = 0.0;
    double frobenius_err = 0.0;
    bool passed = false;
};

struct TfdOracleReport {
    bool dims_valid = false;
    bool all_finite = false;
    bool norm_ok = false;
    bool partial_trace_ok = false;
    double norm_err = 0.0;
    double partial_trace_frob_err = 0.0;
    bool passed = false;
};

struct ThermalExpectationReport {
    bool dims_valid = false;
    bool all_finite = false;
    bool energy_ok = false;
    bool free_energy_ok = false;
    bool specific_heat_ok = false;
    double exact_energy = 0.0;
    double exact_free_energy = 0.0;
    double exact_specific_heat = 0.0;
    double energy_err = 0.0;
    double free_energy_err = 0.0;
    double specific_heat_err = 0.0;
    bool passed = false;
};

namespace detail {

inline std::vector<double> build_spin_hamiltonian_dense(const SpinChainSpec& spec) {
    const int n = spec.n_qubits;
    const std::size_t dim = std::size_t{1} << n;
    std::vector<double> H(dim * dim, 0.0);
    const int n_bonds = spec.periodic ? n : (n - 1);

    if (spec.model == SpinModel::HeisenbergXXX) {
        // H = J * sum_{<i,j>} (X_i X_j + Y_i Y_j + Z_i Z_j) + h * sum_i Z_i
        for (std::size_t s = 0; s < dim; ++s) {
            double diag = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                diag += (bi == bj) ? spec.J : -spec.J;
                if (bi != bj) {
                    const std::size_t t = s ^ (std::size_t{1} << i) ^ (std::size_t{1} << j);
                    H[s * dim + t] += 2.0 * spec.J;
                }
            }
            if (spec.h != 0.0) {
                for (int i = 0; i < n; ++i) {
                    const std::size_t bi = (s >> i) & 1u;
                    diag += (bi == 0) ? spec.h : -spec.h;
                }
            }
            H[s * dim + s] += diag;
        }
    } else {
        // TFIM: H = -J * sum_{<i,j>} Z_i Z_j - h * sum_i X_i
        for (std::size_t s = 0; s < dim; ++s) {
            double diag = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                diag += (bi == bj) ? -spec.J : spec.J;
            }
            H[s * dim + s] += diag;
            for (int i = 0; i < n; ++i) {
                const std::size_t t = s ^ (std::size_t{1} << i);
                H[s * dim + t] += -spec.h;
            }
        }
    }
    return H;
}

// Householder tridiagonalization + implicit Wilkinson-shift QL for real symmetric
// matrix A (n x n row-major). Computes eigenvalues d[0..n-1] (sorted ascending)
// and optionally orthonormal eigenvectors Z (columns of Z: Z[row * n + col]).
inline bool symmetric_eigen_full(
    std::vector<double>& Z,
    int n,
    std::vector<double>& evals,
    bool compute_vectors) {
    if (n <= 0 || static_cast<int>(Z.size()) != n * n) {
        return false;
    }
    evals.assign(static_cast<std::size_t>(n), 0.0);
    std::vector<double> e(static_cast<std::size_t>(n), 0.0);

    // 1. Householder tridiagonalization (tred2)
    for (int i = n - 1; i > 0; --i) {
        const int l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) {
                scale += std::abs(Z[static_cast<std::size_t>(i) * n + k]);
            }
            if (scale == 0.0) {
                e[static_cast<std::size_t>(i)] = Z[static_cast<std::size_t>(i) * n + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    Z[static_cast<std::size_t>(i) * n + k] /= scale;
                    const double v = Z[static_cast<std::size_t>(i) * n + k];
                    h += v * v;
                }
                double f = Z[static_cast<std::size_t>(i) * n + l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[static_cast<std::size_t>(i)] = scale * g;
                h -= f * g;
                Z[static_cast<std::size_t>(i) * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    if (compute_vectors) {
                        Z[static_cast<std::size_t>(j) * n + i] =
                            Z[static_cast<std::size_t>(i) * n + j] / h;
                    }
                    g = 0.0;
                    for (int k = 0; k <= j; ++k) {
                        g += Z[static_cast<std::size_t>(j) * n + k] *
                             Z[static_cast<std::size_t>(i) * n + k];
                    }
                    for (int k = j + 1; k <= l; ++k) {
                        g += Z[static_cast<std::size_t>(k) * n + j] *
                             Z[static_cast<std::size_t>(i) * n + k];
                    }
                    e[static_cast<std::size_t>(j)] = g / h;
                    f += e[static_cast<std::size_t>(j)] * Z[static_cast<std::size_t>(i) * n + j];
                }
                const double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    f = Z[static_cast<std::size_t>(i) * n + j];
                    g = e[static_cast<std::size_t>(j)] - hh * f;
                    e[static_cast<std::size_t>(j)] = g;
                    for (int k = 0; k <= j; ++k) {
                        Z[static_cast<std::size_t>(j) * n + k] -=
                            (f * e[static_cast<std::size_t>(k)] +
                             g * Z[static_cast<std::size_t>(i) * n + k]);
                    }
                }
            }
        } else {
            e[static_cast<std::size_t>(i)] = Z[static_cast<std::size_t>(i) * n + l];
        }
        evals[static_cast<std::size_t>(i)] = h;
    }
    evals[0] = 0.0;
    e[0] = 0.0;

    if (compute_vectors) {
        for (int i = 0; i < n; ++i) {
            const int l = i - 1;
            if (evals[static_cast<std::size_t>(i)] != 0.0) {
                for (int j = 0; j <= l; ++j) {
                    double g = 0.0;
                    for (int k = 0; k <= l; ++k) {
                        g += Z[static_cast<std::size_t>(i) * n + k] *
                             Z[static_cast<std::size_t>(k) * n + j];
                    }
                    for (int k = 0; k <= l; ++k) {
                        Z[static_cast<std::size_t>(k) * n + j] -=
                            g * Z[static_cast<std::size_t>(k) * n + i];
                    }
                }
            }
            evals[static_cast<std::size_t>(i)] = Z[static_cast<std::size_t>(i) * n + i];
            Z[static_cast<std::size_t>(i) * n + i] = 1.0;
            for (int j = 0; j <= l; ++j) {
                Z[static_cast<std::size_t>(j) * n + i] = 0.0;
                Z[static_cast<std::size_t>(i) * n + j] = 0.0;
            }
        }
    } else {
        for (int i = 0; i < n; ++i) {
            evals[static_cast<std::size_t>(i)] = Z[static_cast<std::size_t>(i) * n + i];
        }
    }

    // 2. Implicit Wilkinson-shift QL algorithm (tqli)
    for (int i = 1; i < n; ++i) {
        e[static_cast<std::size_t>(i - 1)] = e[static_cast<std::size_t>(i)];
    }
    e[static_cast<std::size_t>(n - 1)] = 0.0;

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m = l;
        do {
            for (m = l; m < n - 1; ++m) {
                const double dd = std::abs(evals[static_cast<std::size_t>(m)]) +
                                  std::abs(evals[static_cast<std::size_t>(m + 1)]);
                if (std::abs(e[static_cast<std::size_t>(m)]) <=
                    std::numeric_limits<double>::epsilon() * dd) {
                    break;
                }
            }
            if (m != l) {
                if (++iter > 120) {
                    return false;
                }
                double g = (evals[static_cast<std::size_t>(l + 1)] -
                            evals[static_cast<std::size_t>(l)]) /
                           (2.0 * e[static_cast<std::size_t>(l)]);
                double r = std::hypot(g, 1.0);
                g = evals[static_cast<std::size_t>(m)] - evals[static_cast<std::size_t>(l)] +
                    e[static_cast<std::size_t>(l)] / (g + std::copysign(r, g));
                double s = 1.0;
                double c = 1.0;
                double p = 0.0;
                int i = m - 1;
                for (; i >= l; --i) {
                    const double f = s * e[static_cast<std::size_t>(i)];
                    const double b = c * e[static_cast<std::size_t>(i)];
                    r = std::hypot(f, g);
                    e[static_cast<std::size_t>(i + 1)] = r;
                    if (r == 0.0) {
                        evals[static_cast<std::size_t>(i + 1)] -= p;
                        e[static_cast<std::size_t>(m)] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = evals[static_cast<std::size_t>(i + 1)] - p;
                    r = (evals[static_cast<std::size_t>(i)] - g) * s + 2.0 * c * b;
                    p = s * r;
                    evals[static_cast<std::size_t>(i + 1)] = g + p;
                    g = c * r - b;
                    if (compute_vectors) {
                        for (int k = 0; k < n; ++k) {
                            const double z1 = Z[static_cast<std::size_t>(k) * n + i + 1];
                            const double z0 = Z[static_cast<std::size_t>(k) * n + i];
                            Z[static_cast<std::size_t>(k) * n + i + 1] = s * z0 + c * z1;
                            Z[static_cast<std::size_t>(k) * n + i] = c * z0 - s * z1;
                        }
                    }
                }
                if (r == 0.0 && i >= l) {
                    continue;
                }
                evals[static_cast<std::size_t>(l)] -= p;
                e[static_cast<std::size_t>(l)] = g;
                e[static_cast<std::size_t>(m)] = 0.0;
            }
        } while (m != l);
    }

    // Sort eigenvalues ascending (and permute eigenvector columns if computed)
    for (int i = 0; i < n - 1; ++i) {
        int k = i;
        double p = evals[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < n; ++j) {
            if (evals[static_cast<std::size_t>(j)] < p) {
                k = j;
                p = evals[static_cast<std::size_t>(j)];
            }
        }
        if (k != i) {
            evals[static_cast<std::size_t>(k)] = evals[static_cast<std::size_t>(i)];
            evals[static_cast<std::size_t>(i)] = p;
            if (compute_vectors) {
                for (int r = 0; r < n; ++r) {
                    std::swap(Z[static_cast<std::size_t>(r) * n + i],
                              Z[static_cast<std::size_t>(r) * n + k]);
                }
            }
        }
    }
    return true;
}

} // namespace detail

// Computes exact thermal Gibbs state and thermodynamic quantities via dense ED.
inline ExactThermalReference exact_thermal_reference(
    const SpinChainSpec& spec,
    double beta,
    bool build_density_matrix = true) {
    ExactThermalReference ref{};
    if (spec.n_qubits < 2 || spec.n_qubits > 8 || !std::isfinite(beta) || beta <= 0.0) {
        return ref;
    }
    const int dim = 1 << spec.n_qubits;
    std::vector<double> H = detail::build_spin_hamiltonian_dense(spec);
    std::vector<double> evals;
    if (!detail::symmetric_eigen_full(H, dim, evals, build_density_matrix)) {
        return ref;
    }

    ref.dim = dim;
    ref.beta = beta;
    ref.eigenvalues = evals;
    ref.ground_energy = evals[0];

    std::vector<double> w(static_cast<std::size_t>(dim), 0.0);
    double z_shift = 0.0;
    for (int k = 0; k < dim; ++k) {
        w[static_cast<std::size_t>(k)] = std::exp(-beta * (evals[static_cast<std::size_t>(k)] - ref.ground_energy));
        z_shift += w[static_cast<std::size_t>(k)];
    }

    ref.log_Z = -beta * ref.ground_energy + std::log(z_shift);
    ref.free_energy = -ref.log_Z / beta;

    double u = 0.0;
    double e2 = 0.0;
    double s = 0.0;
    std::vector<double> probs(static_cast<std::size_t>(dim), 0.0);
    for (int k = 0; k < dim; ++k) {
        const double pk = w[static_cast<std::size_t>(k)] / z_shift;
        probs[static_cast<std::size_t>(k)] = pk;
        const double ek = evals[static_cast<std::size_t>(k)];
        u += pk * ek;
        e2 += pk * ek * ek;
        if (pk > 0.0) {
            s -= pk * std::log(pk);
        }
    }
    ref.internal_energy = u;
    ref.entropy = s;
    ref.specific_heat = beta * beta * std::max(0.0, e2 - u * u);

    if (build_density_matrix) {
        ref.rho_exact.assign(static_cast<std::size_t>(dim) * dim, 0.0);
        for (int i = 0; i < dim; ++i) {
            for (int j = i; j < dim; ++j) {
                double acc = 0.0;
                for (int k = 0; k < dim; ++k) {
                    acc += probs[static_cast<std::size_t>(k)] *
                           H[static_cast<std::size_t>(i) * dim + k] *
                           H[static_cast<std::size_t>(j) * dim + k];
                }
                ref.rho_exact[static_cast<std::size_t>(i) * dim + j] = acc;
                ref.rho_exact[static_cast<std::size_t>(j) * dim + i] = acc;
            }
        }
    }
    return ref;
}

// Independently verifies a candidate thermal Gibbs density matrix rho (dim x dim).
inline GibbsOracleReport verify_gibbs_state(
    const SpinChainSpec& spec,
    double beta,
    const std::vector<double>& rho,
    double reported_free_energy,
    double reported_entropy,
    double reported_specific_heat) {
    GibbsOracleReport rep{};
    if (spec.n_qubits < 2 || spec.n_qubits > 8 || !std::isfinite(beta) || beta <= 0.0) {
        return rep;
    }
    const int dim = 1 << spec.n_qubits;
    if (static_cast<int>(rho.size()) != dim * dim) {
        return rep;
    }
    rep.dims_valid = true;

    rep.all_finite = std::isfinite(reported_free_energy) &&
                     std::isfinite(reported_entropy) &&
                     std::isfinite(reported_specific_heat);
    for (double v : rho) {
        if (!std::isfinite(v)) {
            rep.all_finite = false;
            return rep;
        }
    }
    if (!rep.all_finite) {
        return rep;
    }

    // 1. Trace == 1
    double tr = 0.0;
    for (int i = 0; i < dim; ++i) {
        tr += rho[static_cast<std::size_t>(i) * dim + i];
    }
    rep.trace_err = std::abs(tr - 1.0);
    rep.trace_ok = (rep.trace_err < 1e-13);

    // 2. Hermiticity (real symmetry)
    double herm_sq = 0.0;
    for (int i = 0; i < dim; ++i) {
        for (int j = i + 1; j < dim; ++j) {
            const double d = rho[static_cast<std::size_t>(i) * dim + j] -
                             rho[static_cast<std::size_t>(j) * dim + i];
            herm_sq += 2.0 * d * d;
        }
    }
    rep.hermiticity_err = std::sqrt(herm_sq);
    rep.hermitian_ok = (rep.hermiticity_err < 1e-13);

    // 3. Independent PSD check via eigendecomposition of symmetrized candidate rho
    std::vector<double> rho_sym(static_cast<std::size_t>(dim) * dim, 0.0);
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            rho_sym[static_cast<std::size_t>(i) * dim + j] =
                0.5 * (rho[static_cast<std::size_t>(i) * dim + j] +
                       rho[static_cast<std::size_t>(j) * dim + i]);
        }
    }
    std::vector<double> rho_evals;
    if (!detail::symmetric_eigen_full(rho_sym, dim, rho_evals, false)) {
        return rep;
    }
    rep.min_eigenvalue = rho_evals[0];
    rep.psd_ok = (rep.min_eigenvalue >= -1e-13);

    // 4. Independent exact thermal reference
    const ExactThermalReference ref = exact_thermal_reference(spec, beta, true);
    if (ref.dim != dim) {
        return rep;
    }
    rep.exact_free_energy = ref.free_energy;

    // Candidate energy U(rho) = Tr(H rho) and entropy S(rho)
    const std::vector<double> H = detail::build_spin_hamiltonian_dense(spec);
    double u_cand = 0.0;
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            u_cand += H[static_cast<std::size_t>(i) * dim + j] *
                      rho[static_cast<std::size_t>(j) * dim + i];
        }
    }
    double s_cand = 0.0;
    for (double lam : rho_evals) {
        if (lam > 1e-15) {
            s_cand -= lam * std::log(lam);
        }
    }
    rep.candidate_free_energy = u_cand - s_cand / beta;

    // Variational bound F(rho) >= F(rho_exact) - 1e-12 (only valid for PSD trace-1 states)
    rep.free_energy_bound_ok = rep.psd_ok && rep.trace_ok &&
                               (rep.candidate_free_energy >= ref.free_energy - 1e-12);

    rep.free_energy_err = std::max(
        std::abs(rep.candidate_free_energy - ref.free_energy),
        std::abs(reported_free_energy - ref.free_energy));
    rep.free_energy_match_ok = (rep.free_energy_err < 1e-11);

    rep.entropy_err = std::max(
        std::abs(s_cand - ref.entropy),
        std::abs(reported_entropy - ref.entropy));
    rep.entropy_match_ok = (rep.entropy_err < 1e-11);

    rep.specific_heat_err = std::abs(reported_specific_heat - ref.specific_heat);
    rep.specific_heat_ok = (reported_specific_heat >= -1e-13) && (rep.specific_heat_err < 1e-10);

    // 5. Exact Hilbert-Schmidt / Frobenius match ||rho - rho_exact||_F < 1e-11
    double frob_sq = 0.0;
    for (std::size_t idx = 0; idx < rho.size(); ++idx) {
        const double d = rho[idx] - ref.rho_exact[idx];
        frob_sq += d * d;
    }
    rep.frobenius_err = std::sqrt(frob_sq);
    rep.density_match_ok = (rep.frobenius_err < 1e-11);

    rep.passed = rep.dims_valid && rep.all_finite && rep.trace_ok && rep.hermitian_ok &&
                 rep.psd_ok && rep.free_energy_bound_ok && rep.free_energy_match_ok &&
                 rep.entropy_match_ok && rep.specific_heat_ok && rep.density_match_ok;
    return rep;
}

// Independently verifies a purified Thermofield-Double state |TFD(beta)>
// of length dim*dim (row-major M[a*dim + b] = <a_L, b_R | TFD>).
inline TfdOracleReport verify_tfd_purification(
    const SpinChainSpec& spec,
    double beta,
    const std::vector<double>& tfd_state) {
    TfdOracleReport rep{};
    if (spec.n_qubits < 2 || spec.n_qubits > 6 || !std::isfinite(beta) || beta <= 0.0) {
        return rep;
    }
    const int dim = 1 << spec.n_qubits;
    if (static_cast<int>(tfd_state.size()) != dim * dim) {
        return rep;
    }
    rep.dims_valid = true;
    rep.all_finite = true;

    double norm_sq = 0.0;
    for (double v : tfd_state) {
        if (!std::isfinite(v)) {
            rep.all_finite = false;
            return rep;
        }
        norm_sq += v * v;
    }
    rep.norm_err = std::abs(std::sqrt(norm_sq) - 1.0);
    rep.norm_ok = (rep.norm_err < 1e-13);

    const ExactThermalReference ref = exact_thermal_reference(spec, beta, true);
    if (ref.dim != dim) {
        return rep;
    }

    // Partial trace over right copy: rho_L[a, a'] = sum_b M[a, b] * M[a', b]
    double frob_sq = 0.0;
    for (int a = 0; a < dim; ++a) {
        for (int ap = 0; ap < dim; ++ap) {
            double acc = 0.0;
            for (int b = 0; b < dim; ++b) {
                acc += tfd_state[static_cast<std::size_t>(a) * dim + b] *
                       tfd_state[static_cast<std::size_t>(ap) * dim + b];
            }
            const double d = acc - ref.rho_exact[static_cast<std::size_t>(a) * dim + ap];
            frob_sq += d * d;
        }
    }
    rep.partial_trace_frob_err = std::sqrt(frob_sq);
    rep.partial_trace_ok = (rep.partial_trace_frob_err < 1e-11);

    rep.passed = rep.dims_valid && rep.all_finite && rep.norm_ok && rep.partial_trace_ok;
    return rep;
}

// Independently verifies thermal observables (U, F, C_v) for n = 2..8 against exact ED.
inline ThermalExpectationReport verify_thermal_expectations(
    const SpinChainSpec& spec,
    double beta,
    double reported_energy,
    double reported_free_energy,
    double reported_specific_heat,
    double tol = 1e-9) {
    ThermalExpectationReport rep{};
    if (spec.n_qubits < 2 || spec.n_qubits > 8 || !std::isfinite(beta) || beta <= 0.0) {
        return rep;
    }
    rep.dims_valid = true;
    rep.all_finite = std::isfinite(reported_energy) &&
                     std::isfinite(reported_free_energy) &&
                     std::isfinite(reported_specific_heat);
    if (!rep.all_finite) {
        return rep;
    }

    const ExactThermalReference ref = exact_thermal_reference(spec, beta, false);
    if (ref.dim == 0) {
        return rep;
    }
    rep.exact_energy = ref.internal_energy;
    rep.exact_free_energy = ref.free_energy;
    rep.exact_specific_heat = ref.specific_heat;

    rep.energy_err = std::abs(reported_energy - ref.internal_energy);
    rep.free_energy_err = std::abs(reported_free_energy - ref.free_energy);
    rep.specific_heat_err = std::abs(reported_specific_heat - ref.specific_heat);

    rep.energy_ok = (rep.energy_err < tol);
    rep.free_energy_ok = (rep.free_energy_err < tol);
    rep.specific_heat_ok = (reported_specific_heat >= -1e-13) && (rep.specific_heat_err < tol * 10.0);

    rep.passed = rep.dims_valid && rep.all_finite &&
                 rep.energy_ok && rep.free_energy_ok && rep.specific_heat_ok;
    return rep;
}

} // namespace ns_quantum::oracle_v7

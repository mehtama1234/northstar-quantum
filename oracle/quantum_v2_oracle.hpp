#pragma once
// ============================================================================
// NorthStar-Quantum v2.0.0 — Frozen FP64 v2 Quantum Oracle
// ============================================================================
// STRICT "NO SELF-GRADING" CONTRACT:
// This header is frozen and locked by SHA-256 in ORACLE_V2.sha256.
// The v1 oracle (oracle/quantum_oracle.hpp, locked in ORACLE.sha256) remains
// untouched and bit-exact.
//
// This v2 oracle provides independent, scalar FP64 reference verification for:
//   1. CPTP Density-Matrix & Kraus Decoherence Channels:
//      - Trace preservation: |Tr(rho) - 1.0| < 1e-12
//      - Hermiticity: ||rho - rho^dagger||_inf < 1e-12
//      - Positive Semidefiniteness (PSD): min_eig(rho) >= -1e-11
//        (via exact complex Hermitian Householder tridiagonalization + QL)
//      - Purity bounds: 1/d - 1e-11 <= Tr(rho^2) <= 1 + 1e-11
//      - Exact Kraus channel match: ||rho_solver - rho_oracle||_inf < 1e-12
//        for Depolarizing, Amplitude-Damping (T1), and Phase-Damping (T2).
//   2. 50-Qubit MPS Tensor-Network Oracle:
//      - Left-canonical isometry: ||sum_s A_s^dagger A_s - I||_inf < 1e-11
//      - Exact MPS norm via transfer-matrix contraction: |<psi|psi> - 1| < 1e-11
//      - Exact <Z_i Z_j> two-point correlation via transfer-matrix contraction
//      - Exact dense-statevector cross-check on n <= 12:
//        ||psi_mps - psi_dense||_inf < 1e-11
//   3. QAOA Max-Cut Oracle:
//      - Independent brute-force exact optimal Max-Cut C_opt (n <= 12)
//      - Exact expected cut <C> = <psi|H_C|psi>
//      - Enforces <C> <= C_opt + 1e-12 and approximation ratio <C> / C_opt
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
#include <utility>
#include <vector>

namespace ns_quantum::oracle_v2 {

using Complex = std::complex<double>;

// ============================================================================
// 1. CPTP Density-Matrix & Kraus Decoherence Oracle
// ============================================================================

struct Mat2x2 {
    Complex a00{0.0, 0.0};
    Complex a01{0.0, 0.0};
    Complex a10{0.0, 0.0};
    Complex a11{0.0, 0.0};
};

// Exact Kraus operators for the three standard noise channels.
// Depolarizing(p): E(rho) = (1 - p) rho + (p/3)(X rho X + Y rho Y + Z rho Z)
inline std::vector<Mat2x2> kraus_depolarizing(double p) {
    if (!(p >= 0.0 && p <= 1.0)) {
        throw std::invalid_argument("kraus_depolarizing: p must be in [0, 1]");
    }
    const double s0 = std::sqrt(std::max(0.0, 1.0 - p));
    const double s1 = std::sqrt(std::max(0.0, p / 3.0));
    return {
        {{s0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {s0, 0.0}},   // sqrt(1-p) I
        {{0.0, 0.0}, {s1, 0.0}, {s1, 0.0}, {0.0, 0.0}},   // sqrt(p/3) X
        {{0.0, 0.0}, {0.0, -s1}, {0.0, s1}, {0.0, 0.0}},  // sqrt(p/3) Y
        {{s1, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-s1, 0.0}},  // sqrt(p/3) Z
    };
}

// Amplitude-Damping (T1, gamma):
//   K0 = [[1, 0], [0, sqrt(1-gamma)]], K1 = [[0, sqrt(gamma)], [0, 0]]
inline std::vector<Mat2x2> kraus_amplitude_damping(double gamma) {
    if (!(gamma >= 0.0 && gamma <= 1.0)) {
        throw std::invalid_argument("kraus_amplitude_damping: gamma must be in [0, 1]");
    }
    const double s0 = std::sqrt(std::max(0.0, 1.0 - gamma));
    const double s1 = std::sqrt(std::max(0.0, gamma));
    return {
        {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {s0, 0.0}},
        {{0.0, 0.0}, {s1, 0.0}, {0.0, 0.0}, {0.0, 0.0}},
    };
}

// Phase-Damping (T2, lambda):
//   K0 = [[1, 0], [0, sqrt(1-lambda)]], K1 = [[0, 0], [0, sqrt(lambda)]]
inline std::vector<Mat2x2> kraus_phase_damping(double lambda) {
    if (!(lambda >= 0.0 && lambda <= 1.0)) {
        throw std::invalid_argument("kraus_phase_damping: lambda must be in [0, 1]");
    }
    const double s0 = std::sqrt(std::max(0.0, 1.0 - lambda));
    const double s1 = std::sqrt(std::max(0.0, lambda));
    return {
        {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {s0, 0.0}},
        {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {s1, 0.0}},
    };
}

// Verify Kraus completeness: ||sum_k K_k^dagger K_k - I_2||_inf < 1e-12
inline bool verify_kraus_completeness(const std::vector<Mat2x2>& ops, double tol = 1e-12) {
    Complex s00{0.0, 0.0}, s01{0.0, 0.0}, s10{0.0, 0.0}, s11{0.0, 0.0};
    for (const auto& k : ops) {
        s00 += std::conj(k.a00) * k.a00 + std::conj(k.a10) * k.a10;
        s01 += std::conj(k.a00) * k.a01 + std::conj(k.a10) * k.a11;
        s10 += std::conj(k.a01) * k.a00 + std::conj(k.a11) * k.a10;
        s11 += std::conj(k.a01) * k.a01 + std::conj(k.a11) * k.a11;
    }
    const double err = std::max({
        std::abs(s00 - Complex(1.0, 0.0)),
        std::abs(s01),
        std::abs(s10),
        std::abs(s11 - Complex(1.0, 0.0))
    });
    return std::isfinite(err) && err < tol;
}

// Independent scalar FP64 Density Matrix reference simulator
struct OracleDensityMatrix {
    int n_qubits = 0;
    size_t dim = 0;
    std::vector<double> re;
    std::vector<double> im;

    explicit OracleDensityMatrix(int n)
        : n_qubits(n), dim(size_t{1} << n), re(dim * dim, 0.0), im(dim * dim, 0.0) {
        if (n < 1 || n > 10) {
            throw std::invalid_argument("OracleDensityMatrix: n_qubits out of range [1,10]");
        }
        re[0] = 1.0; // |0...0><0...0|
    }

    // Apply rho <- M * rho * M^dagger for a 1-qubit operator M on qubit q
    void apply_op_1q_inplace(int q, const Mat2x2& m) {
        const size_t stride = size_t{1} << q;
        const size_t step = stride << 1;

        // Step 1: Left multiply: rho <- M * rho
        for (size_t base = 0; base < dim; base += step) {
            for (size_t k = 0; k < stride; ++k) {
                const size_t r0 = base + k;
                const size_t r1 = r0 + stride;
                const size_t off0 = r0 * dim;
                const size_t off1 = r1 * dim;
                for (size_t c = 0; c < dim; ++c) {
                    const Complex a(re[off0 + c], im[off0 + c]);
                    const Complex b(re[off1 + c], im[off1 + c]);
                    const Complex na = m.a00 * a + m.a01 * b;
                    const Complex nb = m.a10 * a + m.a11 * b;
                    re[off0 + c] = na.real();
                    im[off0 + c] = na.imag();
                    re[off1 + c] = nb.real();
                    im[off1 + c] = nb.imag();
                }
            }
        }

        // Step 2: Right multiply: rho <- rho * M^dagger
        const Complex d00 = std::conj(m.a00);
        const Complex d01 = std::conj(m.a10);
        const Complex d10 = std::conj(m.a01);
        const Complex d11 = std::conj(m.a11);
        for (size_t r = 0; r < dim; ++r) {
            const size_t off = r * dim;
            for (size_t base = 0; base < dim; base += step) {
                for (size_t k = 0; k < stride; ++k) {
                    const size_t c0 = base + k;
                    const size_t c1 = c0 + stride;
                    const Complex a(re[off + c0], im[off + c0]);
                    const Complex b(re[off + c1], im[off + c1]);
                    const Complex na = a * d00 + b * d10;
                    const Complex nb = a * d01 + b * d11;
                    re[off + c0] = na.real();
                    im[off + c0] = na.imag();
                    re[off + c1] = nb.real();
                    im[off + c1] = nb.imag();
                }
            }
        }
    }

    void apply_gate(const ns_quantum::oracle::GateOp& g) {
        using ns_quantum::oracle::GateType;
        constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
        constexpr double kPi = 3.141592653589793238462643383279502884;
        switch (g.type) {
            case GateType::H:
                apply_op_1q_inplace(g.q0, {{kInvSqrt2, 0.0}, {kInvSqrt2, 0.0},
                                           {kInvSqrt2, 0.0}, {-kInvSqrt2, 0.0}});
                break;
            case GateType::X:
                apply_op_1q_inplace(g.q0, {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}});
                break;
            case GateType::Y:
                apply_op_1q_inplace(g.q0, {{0.0, 0.0}, {0.0, -1.0}, {0.0, 1.0}, {0.0, 0.0}});
                break;
            case GateType::Z:
                apply_op_1q_inplace(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0}});
                break;
            case GateType::S:
                apply_op_1q_inplace(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 1.0}});
                break;
            case GateType::T: {
                const Complex p(std::cos(kPi * 0.25), std::sin(kPi * 0.25));
                apply_op_1q_inplace(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, p});
                break;
            }
            case GateType::RX: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_op_1q_inplace(g.q0, {{c, 0.0}, {0.0, -s}, {0.0, -s}, {c, 0.0}});
                break;
            }
            case GateType::RY: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_op_1q_inplace(g.q0, {{c, 0.0}, {-s, 0.0}, {s, 0.0}, {c, 0.0}});
                break;
            }
            case GateType::RZ: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_op_1q_inplace(g.q0, {{c, -s}, {0.0, 0.0}, {0.0, 0.0}, {c, s}});
                break;
            }
            case GateType::CNOT: {
                const size_t cmask = size_t{1} << g.q0;
                const size_t tmask = size_t{1} << g.q1;
                // Left multiply: swap rows r and r^tmask when r has cmask
                for (size_t r = 0; r < dim; ++r) {
                    if ((r & cmask) && !(r & tmask)) {
                        const size_t r2 = r | tmask;
                        for (size_t c = 0; c < dim; ++c) {
                            std::swap(re[r * dim + c], re[r2 * dim + c]);
                            std::swap(im[r * dim + c], im[r2 * dim + c]);
                        }
                    }
                }
                // Right multiply: swap cols c and c^tmask when c has cmask
                for (size_t r = 0; r < dim; ++r) {
                    const size_t off = r * dim;
                    for (size_t c = 0; c < dim; ++c) {
                        if ((c & cmask) && !(c & tmask)) {
                            const size_t c2 = c | tmask;
                            std::swap(re[off + c], re[off + c2]);
                            std::swap(im[off + c], im[off + c2]);
                        }
                    }
                }
                break;
            }
            case GateType::CZ: {
                const size_t mask = (size_t{1} << g.q0) | (size_t{1} << g.q1);
                for (size_t r = 0; r < dim; ++r) {
                    const bool r_hit = (r & mask) == mask;
                    const size_t off = r * dim;
                    for (size_t c = 0; c < dim; ++c) {
                        const bool c_hit = (c & mask) == mask;
                        if (r_hit != c_hit) {
                            re[off + c] = -re[off + c];
                            im[off + c] = -im[off + c];
                        }
                    }
                }
                break;
            }
            case GateType::CP: {
                const size_t mask = (size_t{1} << g.q0) | (size_t{1} << g.q1);
                const Complex ph(std::cos(g.angle), std::sin(g.angle));
                const Complex ph_conj = std::conj(ph);
                for (size_t r = 0; r < dim; ++r) {
                    const bool r_hit = (r & mask) == mask;
                    const size_t off = r * dim;
                    for (size_t c = 0; c < dim; ++c) {
                        const bool c_hit = (c & mask) == mask;
                        if (r_hit && !c_hit) {
                            const Complex v(re[off + c], im[off + c]);
                            const Complex nv = v * ph;
                            re[off + c] = nv.real();
                            im[off + c] = nv.imag();
                        } else if (!r_hit && c_hit) {
                            const Complex v(re[off + c], im[off + c]);
                            const Complex nv = v * ph_conj;
                            re[off + c] = nv.real();
                            im[off + c] = nv.imag();
                        }
                    }
                }
                break;
            }
        }
    }

    // Independent Kraus channel application: rho <- sum_k K_k rho K_k^dagger
    void apply_kraus_1q(int q, const std::vector<Mat2x2>& ops) {
        if (!verify_kraus_completeness(ops)) {
            throw std::invalid_argument("apply_kraus_1q: Kraus operators are not trace-preserving");
        }
        std::vector<double> acc_re(dim * dim, 0.0);
        std::vector<double> acc_im(dim * dim, 0.0);
        for (const auto& k : ops) {
            OracleDensityMatrix branch = *this;
            branch.apply_op_1q_inplace(q, k);
            for (size_t i = 0; i < dim * dim; ++i) {
                acc_re[i] += branch.re[i];
                acc_im[i] += branch.im[i];
            }
        }
        re.swap(acc_re);
        im.swap(acc_im);
    }

    void apply_depolarizing(int q, double p) { apply_kraus_1q(q, kraus_depolarizing(p)); }
    void apply_amplitude_damping(int q, double gamma) {
        apply_kraus_1q(q, kraus_amplitude_damping(gamma));
    }
    void apply_phase_damping(int q, double lambda) {
        apply_kraus_1q(q, kraus_phase_damping(lambda));
    }
};

// Exact eigenvalues of a Hermitian d x d matrix via complex Householder
// tridiagonalization + Wilkinson-shifted implicit QL algorithm (tql1).
// Returns all d real eigenvalues sorted in ascending order.
inline std::vector<double> hermitian_eigenvalues(
    const double* rho_re, const double* rho_im, size_t d) {
    if (d == 0) return {};
    if (d == 1) return {rho_re[0]};

    std::vector<Complex> a(d * d);
    for (size_t i = 0; i < d; ++i) {
        a[i * d + i] = Complex(rho_re[i * d + i], 0.0);
        for (size_t j = i + 1; j < d; ++j) {
            // Symmetrize Hermitian part for stable tridiagonalization
            const Complex v = 0.5 * (Complex(rho_re[i * d + j], rho_im[i * d + j]) +
                                     std::conj(Complex(rho_re[j * d + i], rho_im[j * d + i])));
            a[i * d + j] = v;
            a[j * d + i] = std::conj(v);
        }
    }

    std::vector<double> diag(d, 0.0);
    std::vector<double> subdiag(d, 0.0); // subdiag[0..d-2] active, subdiag[d-1] = 0

    std::vector<Complex> u(d);
    std::vector<Complex> p(d);
    std::vector<Complex> qv(d);

    for (size_t k = 0; k + 2 < d; ++k) {
        const size_t start = k + 1;
        double norm2 = 0.0;
        for (size_t i = start; i < d; ++i) {
            norm2 += std::norm(a[i * d + k]);
        }
        const double sigma = std::sqrt(norm2);
        if (sigma == 0.0) {
            subdiag[k] = 0.0;
            continue;
        }
        const Complex alpha = a[start * d + k];
        const double abs_alpha = std::abs(alpha);
        const Complex phase = (abs_alpha > 0.0) ? (alpha / abs_alpha) : Complex(1.0, 0.0);

        u[start] = alpha + phase * sigma;
        for (size_t i = start + 1; i < d; ++i) {
            u[i] = a[i * d + k];
        }
        double u_norm2 = 0.0;
        for (size_t i = start; i < d; ++i) {
            u_norm2 += std::norm(u[i]);
        }
        if (u_norm2 == 0.0) {
            subdiag[k] = 0.0;
            continue;
        }
        const double beta = 2.0 / u_norm2;

        // p = beta * H_sub * u
        for (size_t i = start; i < d; ++i) {
            Complex sum{0.0, 0.0};
            const Complex* row = &a[i * d];
            for (size_t j = start; j < d; ++j) {
                sum += row[j] * u[j];
            }
            p[i] = beta * sum;
        }

        // K = 0.5 * beta * Re(u^dagger * p)
        double u_dot_p = 0.0;
        for (size_t i = start; i < d; ++i) {
            u_dot_p += (std::conj(u[i]) * p[i]).real();
        }
        const double K = 0.5 * beta * u_dot_p;

        for (size_t i = start; i < d; ++i) {
            qv[i] = p[i] - K * u[i];
        }

        // H_sub <- H_sub - u * q^dagger - q * u^dagger
        for (size_t i = start; i < d; ++i) {
            const Complex ui = u[i];
            const Complex qi = qv[i];
            Complex* row = &a[i * d];
            for (size_t j = i; j < d; ++j) {
                const Complex upd = row[j] - ui * std::conj(qv[j]) - qi * std::conj(u[j]);
                row[j] = upd;
                if (i != j) {
                    a[j * d + i] = std::conj(upd);
                } else {
                    row[j] = Complex(upd.real(), 0.0);
                }
            }
        }
        subdiag[k] = sigma;
    }

    if (d >= 2) {
        subdiag[d - 2] = std::abs(a[(d - 1) * d + (d - 2)]);
    }
    for (size_t i = 0; i < d; ++i) {
        diag[i] = a[i * d + i].real();
    }
    subdiag[d - 1] = 0.0;

    // Implicit QL algorithm with Wilkinson shifts on real symmetric tridiagonal (diag, subdiag)
    constexpr int kMaxIter = 60;
    for (size_t l = 0; l < d; ++l) {
        int iter = 0;
        while (true) {
            size_t m = l;
            for (; m + 1 < d; ++m) {
                const double dd = std::abs(diag[m]) + std::abs(diag[m + 1]);
                if (std::abs(subdiag[m]) <= 1e-15 * dd || std::abs(subdiag[m]) == 0.0) {
                    break;
                }
            }
            if (m == l) break;
            if (++iter > kMaxIter) {
                throw std::runtime_error("hermitian_eigenvalues: QL did not converge");
            }
            double g = (diag[l + 1] - diag[l]) / (2.0 * subdiag[l]);
            double r = std::hypot(g, 1.0);
            g = diag[m] - diag[l] + subdiag[l] / (g + std::copysign(r, g));
            double s = 1.0;
            double c = 1.0;
            double p_shift = 0.0;

            for (size_t ii = m; ii > l; --ii) {
                const size_t i = ii - 1;
                double f = s * subdiag[i];
                const double b = c * subdiag[i];
                r = std::hypot(f, g);
                subdiag[i + 1] = r;
                if (r == 0.0) {
                    diag[i + 1] -= p_shift;
                    subdiag[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = diag[i + 1] - p_shift;
                r = (diag[i] - g) * s + 2.0 * c * b;
                p_shift = s * r;
                diag[i + 1] = g + p_shift;
                g = c * r - b;
            }
            diag[l] -= p_shift;
            subdiag[l] = g;
            subdiag[m] = 0.0;
        }
    }

    std::sort(diag.begin(), diag.end());
    return diag;
}

struct DensityMatrixVerifyResult {
    bool all_finite = false;
    double trace_re = 0.0;
    double trace_im = 0.0;
    double trace_error = 0.0;
    double hermiticity_error = 0.0;
    double min_eigenvalue = 0.0;
    double purity = 0.0;
    double purity_im = 0.0;
    bool purity_valid = false;
    double linf_vs_oracle = 0.0;
    bool passed = false;
};

inline DensityMatrixVerifyResult verify_density_matrix(
    const double* rho_re,
    const double* rho_im,
    size_t dim,
    const OracleDensityMatrix* ref_opt = nullptr,
    double tol_cptp = 1e-12,
    double tol_eig = 1e-11) {
    DensityMatrixVerifyResult res{};
    if (dim == 0 || !rho_re || !rho_im) return res;

    res.all_finite = true;
    for (size_t i = 0; i < dim * dim; ++i) {
        if (!std::isfinite(rho_re[i]) || !std::isfinite(rho_im[i])) {
            res.all_finite = false;
            return res;
        }
    }

    // 1. Trace preservation: |Tr(rho) - 1.0| < 1e-12
    double tr_re = 0.0;
    double tr_im = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        tr_re += rho_re[i * dim + i];
        tr_im += rho_im[i * dim + i];
    }
    res.trace_re = tr_re;
    res.trace_im = tr_im;
    res.trace_error = std::hypot(tr_re - 1.0, tr_im);

    // 2. Hermiticity: ||rho - rho^dagger||_inf < 1e-12
    double herm_err = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        herm_err = std::max(herm_err, std::abs(rho_im[i * dim + i]));
        for (size_t j = i + 1; j < dim; ++j) {
            const double dr = rho_re[i * dim + j] - rho_re[j * dim + i];
            const double di = rho_im[i * dim + j] + rho_im[j * dim + i];
            herm_err = std::max(herm_err, std::hypot(dr, di));
        }
    }
    res.hermiticity_error = herm_err;

    // 3. Purity: Tr(rho^2) = sum_{i,j} rho_{ij} rho_{ji}
    double pur_re = 0.0;
    double pur_im = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            const Complex a(rho_re[i * dim + j], rho_im[i * dim + j]);
            const Complex b(rho_re[j * dim + i], rho_im[j * dim + i]);
            const Complex p = a * b;
            pur_re += p.real();
            pur_im += p.imag();
        }
    }
    res.purity = pur_re;
    res.purity_im = pur_im;
    const double min_purity = 1.0 / static_cast<double>(dim);
    res.purity_valid = (pur_re >= min_purity - tol_eig) &&
                       (pur_re <= 1.0 + tol_eig) &&
                       (std::abs(pur_im) < tol_eig);

    // 4. Positive Semidefiniteness: all eigenvalues >= -1e-11
    const auto eigs = hermitian_eigenvalues(rho_re, rho_im, dim);
    res.min_eigenvalue = eigs.empty() ? 0.0 : eigs.front();

    // 5. Optional exact Kraus / oracle matrix comparison
    double linf = 0.0;
    if (ref_opt != nullptr) {
        if (ref_opt->dim != dim) return res;
        for (size_t i = 0; i < dim * dim; ++i) {
            const double err = std::hypot(rho_re[i] - ref_opt->re[i],
                                          rho_im[i] - ref_opt->im[i]);
            if (err > linf) linf = err;
        }
    }
    res.linf_vs_oracle = linf;

    res.passed = res.all_finite &&
                 (res.trace_error < tol_cptp) &&
                 (res.hermiticity_error < tol_cptp) &&
                 (res.min_eigenvalue >= -tol_eig) &&
                 res.purity_valid &&
                 (ref_opt == nullptr || res.linf_vs_oracle < tol_cptp);
    return res;
}

// ============================================================================
// 2. 50-Qubit MPS Tensor-Network Oracle
// ============================================================================

struct MpsSite {
    size_t chi_l = 1;
    size_t chi_r = 1;
    // a[s] has size chi_l * chi_r (row-major: l * chi_r + r) for s in {0, 1}
    std::array<std::vector<Complex>, 2> a;
};

struct MpsVerifyResult {
    bool structure_valid = false;
    bool all_finite = false;
    double max_left_isometry_error = 0.0;
    double norm_error = 0.0;
    double dense_linf_error = 0.0;
    bool dense_checked = false;
    bool passed = false;
};

// Exact MPS norm <psi|psi> via left-to-right transfer-matrix contraction
inline Complex mps_overlap_self(const std::vector<MpsSite>& sites) {
    if (sites.empty()) return {0.0, 0.0};
    // Environment E has shape (chi_l, chi_l)
    std::vector<Complex> env(1, Complex(1.0, 0.0));
    size_t cur_dim = 1;
    for (const auto& site : sites) {
        const size_t cl = site.chi_l;
        const size_t cr = site.chi_r;
        if (cl != cur_dim) return {std::numeric_limits<double>::quiet_NaN(), 0.0};
        std::vector<Complex> next_env(cr * cr, Complex(0.0, 0.0));
        // temp[l', r] = sum_l E[l', l] * A_s[l, r]
        // next_env[r', r] += sum_{l'} conj(A_s[l', r']) * temp[l', r]
        std::vector<Complex> temp(cl * cr, Complex(0.0, 0.0));
        for (int s = 0; s < 2; ++s) {
            std::fill(temp.begin(), temp.end(), Complex(0.0, 0.0));
            const auto& As = site.a[s];
            for (size_t lp = 0; lp < cl; ++lp) {
                for (size_t l = 0; l < cl; ++l) {
                    const Complex e_val = env[lp * cl + l];
                    if (e_val == Complex(0.0, 0.0)) continue;
                    for (size_t r = 0; r < cr; ++r) {
                        temp[lp * cr + r] += e_val * As[l * cr + r];
                    }
                }
            }
            for (size_t rp = 0; rp < cr; ++rp) {
                for (size_t lp = 0; lp < cl; ++lp) {
                    const Complex ac = std::conj(As[lp * cr + rp]);
                    if (ac == Complex(0.0, 0.0)) continue;
                    for (size_t r = 0; r < cr; ++r) {
                        next_env[rp * cr + r] += ac * temp[lp * cr + r];
                    }
                }
            }
        }
        env.swap(next_env);
        cur_dim = cr;
    }
    if (cur_dim != 1) return {std::numeric_limits<double>::quiet_NaN(), 0.0};
    return env[0];
}

// Exact <psi|Z_q0 Z_q1|psi> via transfer-matrix contraction
inline double mps_expectation_zz(const std::vector<MpsSite>& sites, int q0, int q1) {
    const int n = static_cast<int>(sites.size());
    if (q0 < 0 || q0 >= n || q1 < 0 || q1 >= n) {
        throw std::invalid_argument("mps_expectation_zz: qubit index out of range");
    }
    std::vector<Complex> env(1, Complex(1.0, 0.0));
    for (int idx = 0; idx < n; ++idx) {
        const auto& site = sites[static_cast<size_t>(idx)];
        const size_t cl = site.chi_l;
        const size_t cr = site.chi_r;
        std::vector<Complex> next_env(cr * cr, Complex(0.0, 0.0));
        std::vector<Complex> temp(cl * cr, Complex(0.0, 0.0));
        const bool has_z = (idx == q0) != (idx == q1);
        for (int s = 0; s < 2; ++s) {
            const double sign = (has_z && s == 1) ? -1.0 : 1.0;
            std::fill(temp.begin(), temp.end(), Complex(0.0, 0.0));
            const auto& As = site.a[s];
            for (size_t lp = 0; lp < cl; ++lp) {
                for (size_t l = 0; l < cl; ++l) {
                    const Complex e_val = env[lp * cl + l];
                    if (e_val == Complex(0.0, 0.0)) continue;
                    for (size_t r = 0; r < cr; ++r) {
                        temp[lp * cr + r] += e_val * As[l * cr + r];
                    }
                }
            }
            for (size_t rp = 0; rp < cr; ++rp) {
                for (size_t lp = 0; lp < cl; ++lp) {
                    const Complex ac = std::conj(As[lp * cr + rp]) * sign;
                    if (ac == Complex(0.0, 0.0)) continue;
                    for (size_t r = 0; r < cr; ++r) {
                        next_env[rp * cr + r] += ac * temp[lp * cr + r];
                    }
                }
            }
        }
        env.swap(next_env);
    }
    return env[0].real();
}

// Contract an MPS (n <= 14) into a dense statevector (q0 = LSB, matching OracleStatevector)
inline std::vector<Complex> mps_to_dense(const std::vector<MpsSite>& sites) {
    const int n = static_cast<int>(sites.size());
    if (n < 1 || n > 14) {
        throw std::invalid_argument("mps_to_dense: n must be in [1, 14]");
    }
    // Current contracted tensor: (2^k, chi_r)
    std::vector<Complex> cur(1, Complex(1.0, 0.0));
    size_t num_states = 1;
    size_t cur_chi = 1;
    for (int q = 0; q < n; ++q) {
        const auto& site = sites[static_cast<size_t>(q)];
        const size_t cr = site.chi_r;
        const size_t next_states = num_states * 2;
        std::vector<Complex> next(next_states * cr, Complex(0.0, 0.0));
        for (size_t basis = 0; basis < num_states; ++basis) {
            for (int s = 0; s < 2; ++s) {
                // Qubit q is bit q (LSB convention matching OracleStatevector)
                const size_t out_basis = basis | (static_cast<size_t>(s) << q);
                const auto& As = site.a[s];
                for (size_t l = 0; l < cur_chi; ++l) {
                    const Complex c_val = cur[basis * cur_chi + l];
                    if (c_val == Complex(0.0, 0.0)) continue;
                    for (size_t r = 0; r < cr; ++r) {
                        next[out_basis * cr + r] += c_val * As[l * cr + r];
                    }
                }
            }
        }
        cur.swap(next);
        num_states = next_states;
        cur_chi = cr;
    }
    return cur;
}

inline MpsVerifyResult verify_mps(
    const std::vector<MpsSite>& sites,
    const ns_quantum::oracle::OracleStatevector* dense_ref_opt = nullptr,
    bool check_left_canonical = true,
    double tol = 1e-11) {
    MpsVerifyResult res{};
    if (sites.empty()) return res;

    // 1. Structural & finiteness check
    res.structure_valid = true;
    res.all_finite = true;
    if (sites.front().chi_l != 1 || sites.back().chi_r != 1) {
        res.structure_valid = false;
        return res;
    }
    for (size_t i = 0; i < sites.size(); ++i) {
        const auto& st = sites[i];
        if (st.chi_l == 0 || st.chi_r == 0) {
            res.structure_valid = false;
            return res;
        }
        if (i + 1 < sites.size() && st.chi_r != sites[i + 1].chi_l) {
            res.structure_valid = false;
            return res;
        }
        const size_t expected = st.chi_l * st.chi_r;
        if (st.a[0].size() != expected || st.a[1].size() != expected) {
            res.structure_valid = false;
            return res;
        }
        for (int s = 0; s < 2; ++s) {
            for (const auto& v : st.a[s]) {
                if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
                    res.all_finite = false;
                    return res;
                }
            }
        }
    }

    // 2. Left-canonical isometry check on sites 0 .. N-2:
    //    ||sum_s A_s^dagger A_s - I_{chi_r}||_inf < tol
    double max_iso = 0.0;
    if (check_left_canonical) {
        for (size_t i = 0; i + 1 < sites.size(); ++i) {
            const auto& st = sites[i];
            const size_t cl = st.chi_l;
            const size_t cr = st.chi_r;
            for (size_t r1 = 0; r1 < cr; ++r1) {
                for (size_t r2 = 0; r2 < cr; ++r2) {
                    Complex sum{0.0, 0.0};
                    for (int s = 0; s < 2; ++s) {
                        const auto& As = st.a[s];
                        for (size_t l = 0; l < cl; ++l) {
                            sum += std::conj(As[l * cr + r1]) * As[l * cr + r2];
                        }
                    }
                    const Complex target = (r1 == r2) ? Complex(1.0, 0.0) : Complex(0.0, 0.0);
                    max_iso = std::max(max_iso, std::abs(sum - target));
                }
            }
        }
    }
    res.max_left_isometry_error = max_iso;

    // 3. Exact MPS norm <psi|psi> == 1.0
    const Complex ov = mps_overlap_self(sites);
    res.norm_error = std::abs(ov - Complex(1.0, 0.0));

    // 4. Optional exact dense statevector cross-check (n <= 12)
    if (dense_ref_opt != nullptr) {
        res.dense_checked = true;
        if (static_cast<int>(sites.size()) != dense_ref_opt->n_qubits) {
            res.dense_linf_error = std::numeric_limits<double>::infinity();
            return res;
        }
        const auto dense = mps_to_dense(sites);
        double linf = 0.0;
        for (size_t idx = 0; idx < dense.size(); ++idx) {
            const Complex ref(dense_ref_opt->re[idx], dense_ref_opt->im[idx]);
            linf = std::max(linf, std::abs(dense[idx] - ref));
        }
        res.dense_linf_error = linf;
    }

    res.passed = res.structure_valid &&
                 res.all_finite &&
                 (!check_left_canonical || res.max_left_isometry_error < tol) &&
                 (res.norm_error < tol) &&
                 (!res.dense_checked || res.dense_linf_error < tol);
    return res;
}

// ============================================================================
// 3. QAOA Max-Cut Oracle
// ============================================================================

struct MaxCutGraph {
    int n_nodes = 0;
    std::vector<std::pair<int, int>> edges;
};

// 10-node Petersen graph (15 edges, 3-regular, exact C_opt = 12)
inline MaxCutGraph petersen_graph_10() {
    return {
        10,
        {
            {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 0},
            {5, 7}, {7, 9}, {9, 6}, {6, 8}, {8, 5},
            {0, 5}, {1, 6}, {2, 7}, {3, 8}, {4, 9},
        }
    };
}

// 12-node 3-regular Mobius ladder M_12 (18 edges, exact C_opt = 16)
inline MaxCutGraph regular3_graph_12() {
    std::vector<std::pair<int, int>> e;
    for (int i = 0; i < 12; ++i) {
        e.emplace_back(i, (i + 1) % 12);
    }
    for (int i = 0; i < 6; ++i) {
        e.emplace_back(i, i + 6);
    }
    return {12, e};
}

struct ExactMaxCutResult {
    int c_opt = 0;
    uint32_t opt_bitstring = 0;
};

inline ExactMaxCutResult exact_bruteforce_maxcut(const MaxCutGraph& g) {
    if (g.n_nodes < 2 || g.n_nodes > 16) {
        throw std::invalid_argument("exact_bruteforce_maxcut: n_nodes out of range [2, 16]");
    }
    const uint32_t total = uint32_t{1} << g.n_nodes;
    int best = -1;
    uint32_t best_x = 0;
    for (uint32_t x = 0; x < total; ++x) {
        int cut = 0;
        for (const auto& [u, v] : g.edges) {
            const uint32_t bu = (x >> u) & 1U;
            const uint32_t bv = (x >> v) & 1U;
            cut += static_cast<int>(bu ^ bv);
        }
        if (cut > best) {
            best = cut;
            best_x = x;
        }
    }
    return {best, best_x};
}

inline double eval_maxcut_expectation(
    const MaxCutGraph& g, const double* psi_re, const double* psi_im) {
    const size_t dim = size_t{1} << g.n_nodes;
    double expected = 0.0;
    for (size_t x = 0; x < dim; ++x) {
        const double prob = psi_re[x] * psi_re[x] + psi_im[x] * psi_im[x];
        if (prob == 0.0) continue;
        int cut = 0;
        for (const auto& [u, v] : g.edges) {
            cut += static_cast<int>(((x >> u) ^ (x >> v)) & 1U);
        }
        expected += prob * static_cast<double>(cut);
    }
    return expected;
}

struct QaoaVerifyResult {
    bool all_finite = false;
    double norm_error = 0.0;
    double exact_c_opt = 0.0;
    double oracle_expected_cut = 0.0;
    double claimed_expected_cut = 0.0;
    double cut_match_error = 0.0;
    double approx_ratio = 0.0;
    bool within_opt_bound = false;
    bool passed = false;
};

inline QaoaVerifyResult verify_qaoa_maxcut(
    const MaxCutGraph& g,
    const double* psi_re,
    const double* psi_im,
    double claimed_cut,
    double min_approx_ratio = 0.0) {
    QaoaVerifyResult res{};
    res.claimed_expected_cut = claimed_cut;
    if (!psi_re || !psi_im || g.n_nodes < 2 || g.n_nodes > 16 || !std::isfinite(claimed_cut)) {
        return res;
    }
    const size_t dim = size_t{1} << g.n_nodes;
    res.all_finite = true;
    double norm_sum = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        if (!std::isfinite(psi_re[i]) || !std::isfinite(psi_im[i])) {
            res.all_finite = false;
            return res;
        }
        norm_sum += psi_re[i] * psi_re[i] + psi_im[i] * psi_im[i];
    }
    res.norm_error = std::abs(norm_sum - 1.0);

    const auto opt = exact_bruteforce_maxcut(g);
    res.exact_c_opt = static_cast<double>(opt.c_opt);
    res.oracle_expected_cut = eval_maxcut_expectation(g, psi_re, psi_im);
    res.cut_match_error = std::abs(claimed_cut - res.oracle_expected_cut);
    res.within_opt_bound = (res.oracle_expected_cut <= res.exact_c_opt + 1e-12) &&
                           (claimed_cut <= res.exact_c_opt + 1e-12);
    res.approx_ratio = (res.exact_c_opt > 0.0)
                           ? (res.oracle_expected_cut / res.exact_c_opt)
                           : 0.0;

    res.passed = res.all_finite &&
                 (res.norm_error < 1e-12) &&
                 (res.cut_match_error < 1e-11) &&
                 res.within_opt_bound &&
                 (res.approx_ratio >= min_approx_ratio - 1e-12);
    return res;
}

} // namespace ns_quantum::oracle_v2

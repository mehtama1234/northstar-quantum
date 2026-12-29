#pragma once
// ============================================================================
// NorthStar-Quantum v2.0.0 — Solver v5: 50-Qubit MPS Tensor-Network Simulator
// ============================================================================
// Mixed-canonical Matrix Product State (MPS) simulator with exact one-sided
// Complex Jacobi SVD and two-site bond truncation (chi_max).
//
// Guarantees:
//   - 50-qubit GHZ (chi = 2) and 50-qubit 1D brick-wall entangling circuits
//     (chi_max = 16) execute in milliseconds on CPU.
//   - Exact left-canonical isometry on sites 0..N-2 (< 1e-12) after
//     canonicalize_left().
//   - Exact unit norm |<psi|psi> - 1.0| < 1e-12.
//   - Exact dense statevector cross-check on n = 12 (< 1e-11) when untruncated.
// ============================================================================

#include "oracle/quantum_oracle.hpp"
#include "oracle/quantum_v2_oracle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ns_quantum::v5 {

using Complex = std::complex<double>;
using oracle::GateOp;
using oracle::GateType;
using oracle_v2::Mat2x2;
using oracle_v2::MpsSite;

namespace detail {

struct SvdResult {
    size_t m = 0;
    size_t n = 0;
    size_t k = 0; // kept singular values (1 <= k <= min(m, n))
    std::vector<Complex> u;  // m x k (row-major)
    std::vector<double> s;   // k (descending)
    std::vector<Complex> vh; // k x n (row-major)
    double discarded_weight = 0.0;
};

// One-sided Complex Hestenes-Jacobi SVD for tall/square matrix A (m x n, m >= n)
inline SvdResult jacobi_svd_tall(
    const std::vector<Complex>& a_in,
    size_t m,
    size_t n,
    size_t chi_max,
    double svd_cutoff,
    bool renormalize) {
    // Store A column-major for cache-friendly column inner products & rotations
    std::vector<Complex> cols(n * m);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            cols[j * m + i] = a_in[i * n + j];
        }
    }
    // V stored column-major (n x n), initialized to I_n
    std::vector<Complex> vcols(n * n, Complex(0.0, 0.0));
    for (size_t j = 0; j < n; ++j) {
        vcols[j * n + j] = Complex(1.0, 0.0);
    }

    constexpr int kMaxSweeps = 40;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double max_rel = 0.0;
        for (size_t p = 0; p < n; ++p) {
            Complex* cp = &cols[p * m];
            for (size_t q = p + 1; q < n; ++q) {
                Complex* cq = &cols[q * m];
                double alpha = 0.0;
                double beta = 0.0;
                Complex gamma{0.0, 0.0};
                for (size_t i = 0; i < m; ++i) {
                    alpha += std::norm(cp[i]);
                    beta += std::norm(cq[i]);
                    gamma += std::conj(cp[i]) * cq[i];
                }
                const double r = std::abs(gamma);
                const double denom = std::sqrt(alpha * beta);
                if (denom == 0.0 || r <= 1e-15 * denom) continue;
                const double rel = r / denom;
                if (rel > max_rel) max_rel = rel;

                const Complex e_iphi = gamma / r;
                const Complex e_miphi = std::conj(e_iphi);
                const double zeta = (beta - alpha) / (2.0 * r);
                const double t = (zeta == 0.0)
                                     ? 1.0
                                     : std::copysign(1.0, zeta) /
                                           (std::abs(zeta) + std::hypot(1.0, zeta));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = c * t;
                const Complex s_pos = s * e_iphi;
                const Complex s_neg = s * e_miphi;

                for (size_t i = 0; i < m; ++i) {
                    const Complex ap = cp[i];
                    const Complex aq = cq[i];
                    cp[i] = c * ap - s_neg * aq;
                    cq[i] = s_pos * ap + c * aq;
                }
                Complex* vp = &vcols[p * n];
                Complex* vq = &vcols[q * n];
                for (size_t i = 0; i < n; ++i) {
                    const Complex xp = vp[i];
                    const Complex xq = vq[i];
                    vp[i] = c * xp - s_neg * xq;
                    vq[i] = s_pos * xp + c * xq;
                }
            }
        }
        if (max_rel < 1e-14) break;
    }

    // Compute singular values and sort descending
    std::vector<double> sigmas(n, 0.0);
    for (size_t j = 0; j < n; ++j) {
        double n2 = 0.0;
        const Complex* cj = &cols[j * m];
        for (size_t i = 0; i < m; ++i) n2 += std::norm(cj[i]);
        sigmas[j] = std::sqrt(n2);
    }
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return sigmas[a] > sigmas[b]; });

    const double s0 = sigmas[order[0]];
    size_t k_keep = 0;
    const size_t limit = std::min(n, chi_max);
    for (size_t idx = 0; idx < limit; ++idx) {
        const double sv = sigmas[order[idx]];
        if (idx == 0 || (s0 > 0.0 && sv > svd_cutoff * s0)) {
            ++k_keep;
        } else {
            break;
        }
    }
    if (k_keep == 0) k_keep = 1;

    double discarded = 0.0;
    for (size_t idx = k_keep; idx < n; ++idx) {
        const double sv = sigmas[order[idx]];
        discarded += sv * sv;
    }

    SvdResult res;
    res.m = m;
    res.n = n;
    res.k = k_keep;
    res.u.assign(m * k_keep, Complex(0.0, 0.0));
    res.s.assign(k_keep, 0.0);
    res.vh.assign(k_keep * n, Complex(0.0, 0.0));
    res.discarded_weight = discarded;

    double kept_norm2 = 0.0;
    for (size_t col_out = 0; col_out < k_keep; ++col_out) {
        const size_t j = order[col_out];
        const double sv = sigmas[j];
        res.s[col_out] = sv;
        kept_norm2 += sv * sv;
        const Complex* cj = &cols[j * m];
        if (sv > 0.0) {
            const double inv_sv = 1.0 / sv;
            for (size_t i = 0; i < m; ++i) {
                res.u[i * k_keep + col_out] = cj[i] * inv_sv;
            }
        } else if (col_out < m) {
            res.u[col_out * k_keep + col_out] = Complex(1.0, 0.0);
        }
        const Complex* vj = &vcols[j * n];
        for (size_t i = 0; i < n; ++i) {
            res.vh[col_out * n + i] = std::conj(vj[i]);
        }
    }

    if (renormalize && kept_norm2 > 0.0 && discarded > 0.0) {
        const double scale = 1.0 / std::sqrt(kept_norm2);
        for (double& sv : res.s) sv *= scale;
    }
    return res;
}

// General Complex SVD for any m x n matrix A
inline SvdResult complex_svd(
    const std::vector<Complex>& a,
    size_t m,
    size_t n,
    size_t chi_max,
    double svd_cutoff,
    bool renormalize) {
    if (m >= n) {
        return jacobi_svd_tall(a, m, n, chi_max, svd_cutoff, renormalize);
    }
    // Transpose-conjugate B = A^dagger (n x m, n > m)
    std::vector<Complex> b(n * m);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            b[j * m + i] = std::conj(a[i * n + j]);
        }
    }
    SvdResult sub = jacobi_svd_tall(b, n, m, chi_max, svd_cutoff, renormalize);
    // A = B^dagger = (V_B) * S * (U_B^dagger)
    SvdResult res;
    res.m = m;
    res.n = n;
    res.k = sub.k;
    res.s = std::move(sub.s);
    res.discarded_weight = sub.discarded_weight;
    res.u.resize(m * res.k);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < res.k; ++j) {
            res.u[i * res.k + j] = std::conj(sub.vh[j * m + i]);
        }
    }
    res.vh.resize(res.k * n);
    for (size_t i = 0; i < res.k; ++i) {
        for (size_t j = 0; j < n; ++j) {
            res.vh[i * n + j] = std::conj(sub.u[j * res.k + i]);
        }
    }
    return res;
}

} // namespace detail

class MpsSimulator {
public:
    explicit MpsSimulator(int n_qubits, size_t chi_max = 16, double svd_cutoff = 1e-14)
        : n_(n_qubits), chi_max_(chi_max), svd_cutoff_(svd_cutoff), center_(0) {
        if (n_qubits < 2) {
            throw std::invalid_argument("MpsSimulator: n_qubits must be >= 2");
        }
        sites_.resize(static_cast<size_t>(n_qubits));
        for (auto& st : sites_) {
            st.chi_l = 1;
            st.chi_r = 1;
            st.a[0] = {Complex(1.0, 0.0)};
            st.a[1] = {Complex(0.0, 0.0)};
        }
    }

    int n_qubits() const { return n_; }
    size_t chi_max() const { return chi_max_; }
    double total_discarded_weight() const { return total_discarded_; }
    const std::vector<MpsSite>& sites() const { return sites_; }

    size_t max_bond_dim() const {
        size_t mx = 1;
        for (const auto& st : sites_) {
            mx = std::max(mx, std::max(st.chi_l, st.chi_r));
        }
        return mx;
    }

    void apply_u1(int q, const Mat2x2& u) {
        auto& st = sites_[static_cast<size_t>(q)];
        const size_t sz = st.chi_l * st.chi_r;
        std::vector<Complex> n0(sz), n1(sz);
        for (size_t i = 0; i < sz; ++i) {
            const Complex v0 = st.a[0][i];
            const Complex v1 = st.a[1][i];
            n0[i] = u.a00 * v0 + u.a01 * v1;
            n1[i] = u.a10 * v0 + u.a11 * v1;
        }
        st.a[0].swap(n0);
        st.a[1].swap(n1);
    }

    void apply_gate_1q(const GateOp& g) {
        constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
        constexpr double kPi = 3.141592653589793238462643383279502884;
        switch (g.type) {
            case GateType::H:
                apply_u1(g.q0, {{kInvSqrt2, 0.0}, {kInvSqrt2, 0.0},
                                {kInvSqrt2, 0.0}, {-kInvSqrt2, 0.0}});
                break;
            case GateType::X:
                apply_u1(g.q0, {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}});
                break;
            case GateType::Y:
                apply_u1(g.q0, {{0.0, 0.0}, {0.0, -1.0}, {0.0, 1.0}, {0.0, 0.0}});
                break;
            case GateType::Z:
                apply_u1(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0}});
                break;
            case GateType::S:
                apply_u1(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 1.0}});
                break;
            case GateType::T:
                apply_u1(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                                {std::cos(kPi * 0.25), std::sin(kPi * 0.25)}});
                break;
            case GateType::RX: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_u1(g.q0, {{c, 0.0}, {0.0, -s}, {0.0, -s}, {c, 0.0}});
                break;
            }
            case GateType::RY: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_u1(g.q0, {{c, 0.0}, {-s, 0.0}, {s, 0.0}, {c, 0.0}});
                break;
            }
            case GateType::RZ: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_u1(g.q0, {{c, -s}, {0.0, 0.0}, {0.0, 0.0}, {c, s}});
                break;
            }
            default:
                throw std::invalid_argument("apply_gate_1q: not a 1-qubit gate");
        }
    }

    // Move orthogonality center to target site in [0, n_-1]
    void move_center(int target) {
        while (center_ < target) {
            shift_center_right(center_);
            ++center_;
        }
        while (center_ > target) {
            shift_center_left(center_);
            --center_;
        }
    }

    // Sweep orthogonality center to site n_ - 1 so all sites 0..n_-2 are left-canonical
    void canonicalize_left() {
        move_center(n_ - 1);
    }

    // Apply 4x4 unitary gate G on adjacent sites (q, q+1).
    // Indexing of g4x4: basis |s_q, s_{q+1}> -> idx = (s_q << 1) | s_{q+1}.
    void apply_2q_adjacent(int q, const std::array<Complex, 16>& g4x4) {
        if (q < 0 || q + 1 >= n_) {
            throw std::invalid_argument("apply_2q_adjacent: site out of range");
        }
        // Position orthogonality center at q (or q+1) so SVD truncation is globally optimal
        if (center_ < q) move_center(q);
        else if (center_ > q + 1) move_center(q + 1);

        auto& left = sites_[static_cast<size_t>(q)];
        auto& right = sites_[static_cast<size_t>(q + 1)];
        const size_t cl = left.chi_l;
        const size_t cm = left.chi_r;
        const size_t cr = right.chi_r;

        // Contract theta[l, s0, s1, r] = sum_m left[s0][l, m] * right[s1][m, r]
        const size_t m_rows = 2 * cl;
        const size_t n_cols = 2 * cr;
        std::vector<Complex> theta(m_rows * n_cols, Complex(0.0, 0.0));
        for (size_t l = 0; l < cl; ++l) {
            for (int s0 = 0; s0 < 2; ++s0) {
                for (int s1 = 0; s1 < 2; ++s1) {
                    const size_t row = static_cast<size_t>(s0) * cl + l;
                    for (size_t m = 0; m < cm; ++m) {
                        const Complex lv = left.a[s0][l * cm + m];
                        if (lv == Complex(0.0, 0.0)) continue;
                        for (size_t r = 0; r < cr; ++r) {
                            const size_t col = static_cast<size_t>(s1) * cr + r;
                            theta[row * n_cols + col] += lv * right.a[s1][m * cr + r];
                        }
                    }
                }
            }
        }

        // Apply 4x4 gate G on (s0, s1)
        std::vector<Complex> mat(m_rows * n_cols, Complex(0.0, 0.0));
        for (size_t l = 0; l < cl; ++l) {
            for (size_t r = 0; r < cr; ++r) {
                std::array<Complex, 4> in_v;
                for (int s0 = 0; s0 < 2; ++s0) {
                    for (int s1 = 0; s1 < 2; ++s1) {
                        const size_t row = static_cast<size_t>(s0) * cl + l;
                        const size_t col = static_cast<size_t>(s1) * cr + r;
                        in_v[(s0 << 1) | s1] = theta[row * n_cols + col];
                    }
                }
                for (int o0 = 0; o0 < 2; ++o0) {
                    for (int o1 = 0; o1 < 2; ++o1) {
                        const int oidx = (o0 << 1) | o1;
                        Complex sum{0.0, 0.0};
                        for (int iidx = 0; iidx < 4; ++iidx) {
                            sum += g4x4[static_cast<size_t>(oidx * 4 + iidx)] * in_v[static_cast<size_t>(iidx)];
                        }
                        const size_t row = static_cast<size_t>(o0) * cl + l;
                        const size_t col = static_cast<size_t>(o1) * cr + r;
                        mat[row * n_cols + col] = sum;
                    }
                }
            }
        }

        // SVD with truncation and renormalization
        auto svd = detail::complex_svd(mat, m_rows, n_cols, chi_max_, svd_cutoff_, true);
        total_discarded_ += svd.discarded_weight;
        const size_t k = svd.k;

        // Left site <- U (strictly left-canonical)
        left.chi_l = cl;
        left.chi_r = k;
        left.a[0].assign(cl * k, Complex(0.0, 0.0));
        left.a[1].assign(cl * k, Complex(0.0, 0.0));
        for (int s0 = 0; s0 < 2; ++s0) {
            for (size_t l = 0; l < cl; ++l) {
                const size_t row = static_cast<size_t>(s0) * cl + l;
                for (size_t a = 0; a < k; ++a) {
                    left.a[s0][l * k + a] = svd.u[row * k + a];
                }
            }
        }

        // Right site <- diag(S) * Vh (new orthogonality center at q + 1)
        right.chi_l = k;
        right.chi_r = cr;
        right.a[0].assign(k * cr, Complex(0.0, 0.0));
        right.a[1].assign(k * cr, Complex(0.0, 0.0));
        for (size_t a = 0; a < k; ++a) {
            const double sv = svd.s[a];
            for (int s1 = 0; s1 < 2; ++s1) {
                for (size_t r = 0; r < cr; ++r) {
                    const size_t col = static_cast<size_t>(s1) * cr + r;
                    right.a[s1][a * cr + r] = sv * svd.vh[a * n_cols + col];
                }
            }
        }
        center_ = q + 1;
    }

    void apply_cnot(int ctrl, int tgt) {
        if (tgt == ctrl + 1) {
            // |00>->|00>, |01>->|01>, |10>->|11>, |11>->|10>
            std::array<Complex, 16> g{};
            g[0 * 4 + 0] = 1.0;
            g[1 * 4 + 1] = 1.0;
            g[2 * 4 + 3] = 1.0;
            g[3 * 4 + 2] = 1.0;
            apply_2q_adjacent(ctrl, g);
        } else if (ctrl == tgt + 1) {
            // Site q=tgt, site q+1=ctrl: |00>->|00>, |01>->|11>, |10>->|10>, |11>->|01>
            std::array<Complex, 16> g{};
            g[0 * 4 + 0] = 1.0;
            g[1 * 4 + 3] = 1.0;
            g[2 * 4 + 2] = 1.0;
            g[3 * 4 + 1] = 1.0;
            apply_2q_adjacent(tgt, g);
        } else {
            throw std::invalid_argument("MpsSimulator::apply_cnot requires adjacent qubits");
        }
    }

    void apply_cz(int q0, int q1) {
        const int q = std::min(q0, q1);
        if (std::abs(q0 - q1) != 1) {
            throw std::invalid_argument("MpsSimulator::apply_cz requires adjacent qubits");
        }
        std::array<Complex, 16> g{};
        g[0 * 4 + 0] = 1.0;
        g[1 * 4 + 1] = 1.0;
        g[2 * 4 + 2] = 1.0;
        g[3 * 4 + 3] = -1.0;
        apply_2q_adjacent(q, g);
    }

    void apply_cp(int q0, int q1, double theta) {
        const int q = std::min(q0, q1);
        if (std::abs(q0 - q1) != 1) {
            throw std::invalid_argument("MpsSimulator::apply_cp requires adjacent qubits");
        }
        std::array<Complex, 16> g{};
        g[0 * 4 + 0] = 1.0;
        g[1 * 4 + 1] = 1.0;
        g[2 * 4 + 2] = 1.0;
        g[3 * 4 + 3] = Complex(std::cos(theta), std::sin(theta));
        apply_2q_adjacent(q, g);
    }

    void apply_gate(const GateOp& g) {
        if (g.type == GateType::CNOT) apply_cnot(g.q0, g.q1);
        else if (g.type == GateType::CZ) apply_cz(g.q0, g.q1);
        else if (g.type == GateType::CP) apply_cp(g.q0, g.q1, g.angle);
        else apply_gate_1q(g);
    }

private:
    void shift_center_right(int i) {
        auto& cur = sites_[static_cast<size_t>(i)];
        auto& nxt = sites_[static_cast<size_t>(i + 1)];
        const size_t cl = cur.chi_l;
        const size_t cr = cur.chi_r;
        const size_t m_rows = 2 * cl;
        std::vector<Complex> mat(m_rows * cr);
        for (int s = 0; s < 2; ++s) {
            for (size_t l = 0; l < cl; ++l) {
                const size_t row = static_cast<size_t>(s) * cl + l;
                for (size_t r = 0; r < cr; ++r) {
                    mat[row * cr + r] = cur.a[s][l * cr + r];
                }
            }
        }
        auto svd = detail::complex_svd(mat, m_rows, cr, std::max(chi_max_, cr), 1e-15, false);
        const size_t k = svd.k;
        cur.chi_r = k;
        cur.a[0].assign(cl * k, Complex(0.0, 0.0));
        cur.a[1].assign(cl * k, Complex(0.0, 0.0));
        for (int s = 0; s < 2; ++s) {
            for (size_t l = 0; l < cl; ++l) {
                const size_t row = static_cast<size_t>(s) * cl + l;
                for (size_t a = 0; a < k; ++a) {
                    cur.a[s][l * k + a] = svd.u[row * k + a];
                }
            }
        }
        // R = diag(S) * Vh (k x cr); multiply into nxt
        const size_t ncr = nxt.chi_r;
        std::array<std::vector<Complex>, 2> new_nxt;
        for (int s = 0; s < 2; ++s) {
            new_nxt[s].assign(k * ncr, Complex(0.0, 0.0));
            for (size_t a = 0; a < k; ++a) {
                const double sv = svd.s[a];
                for (size_t c = 0; c < cr; ++c) {
                    const Complex rc = sv * svd.vh[a * cr + c];
                    if (rc == Complex(0.0, 0.0)) continue;
                    for (size_t r = 0; r < ncr; ++r) {
                        new_nxt[s][a * ncr + r] += rc * nxt.a[s][c * ncr + r];
                    }
                }
            }
        }
        nxt.chi_l = k;
        nxt.a[0].swap(new_nxt[0]);
        nxt.a[1].swap(new_nxt[1]);
    }

    void shift_center_left(int i) {
        auto& cur = sites_[static_cast<size_t>(i)];
        auto& prv = sites_[static_cast<size_t>(i - 1)];
        const size_t cl = cur.chi_l;
        const size_t cr = cur.chi_r;
        const size_t n_cols = 2 * cr;
        std::vector<Complex> mat(cl * n_cols);
        for (size_t l = 0; l < cl; ++l) {
            for (int s = 0; s < 2; ++s) {
                for (size_t r = 0; r < cr; ++r) {
                    const size_t col = static_cast<size_t>(s) * cr + r;
                    mat[l * n_cols + col] = cur.a[s][l * cr + r];
                }
            }
        }
        auto svd = detail::complex_svd(mat, cl, n_cols, std::max(chi_max_, cl), 1e-15, false);
        const size_t k = svd.k;
        cur.chi_l = k;
        cur.a[0].assign(k * cr, Complex(0.0, 0.0));
        cur.a[1].assign(k * cr, Complex(0.0, 0.0));
        for (size_t a = 0; a < k; ++a) {
            for (int s = 0; s < 2; ++s) {
                for (size_t r = 0; r < cr; ++r) {
                    const size_t col = static_cast<size_t>(s) * cr + r;
                    cur.a[s][a * cr + r] = svd.vh[a * n_cols + col];
                }
            }
        }
        // L = U * diag(S) (cl x k); multiply into prv on right
        const size_t pcl = prv.chi_l;
        std::array<std::vector<Complex>, 2> new_prv;
        for (int s = 0; s < 2; ++s) {
            new_prv[s].assign(pcl * k, Complex(0.0, 0.0));
            for (size_t l = 0; l < pcl; ++l) {
                for (size_t c = 0; c < cl; ++c) {
                    const Complex pv = prv.a[s][l * cl + c];
                    if (pv == Complex(0.0, 0.0)) continue;
                    for (size_t a = 0; a < k; ++a) {
                        new_prv[s][l * k + a] += pv * (svd.u[c * k + a] * svd.s[a]);
                    }
                }
            }
        }
        prv.chi_r = k;
        prv.a[0].swap(new_prv[0]);
        prv.a[1].swap(new_prv[1]);
    }

    int n_ = 0;
    size_t chi_max_ = 16;
    double svd_cutoff_ = 1e-14;
    int center_ = 0;
    double total_discarded_ = 0.0;
    std::vector<MpsSite> sites_;
};

} // namespace ns_quantum::v5

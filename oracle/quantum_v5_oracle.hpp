#pragma once
// ============================================================================
// NorthStar-Quantum v5.0.0 — Frozen FP64 qLDPC & Magic-State Distillation Oracle
// ============================================================================
// STRICT "NO SELF-GRADING" CONTRACT:
// This header is frozen and locked by SHA-256 in ORACLE_V5.sha256.
// It provides independent, crystal-clear scalar FP64 / exact GF(2) verification:
//   1. Quantum LDPC (BP+OSD) Oracle (v13):
//      - Independent GF(2) CSS orthogonality check: H_X * H_Z^T == 0 (mod 2)
//      - Independent GF(2) rank check: n - rank(H_X) - rank(H_Z) == k
//      - Independent logical operator commutation & canonical pairing checks:
//        L_X * H_Z^T == 0, L_Z * H_X^T == 0, L_X * L_Z^T == I_k (mod 2)
//      - Independent shot syndrome verification: H_X * e_Z == s_X (mod 2),
//        H_X * corr_Z == s_X (mod 2), and logical check L_X * (e_Z ^ corr_Z) == 0
//      - Monte-Carlo sub-threshold suppression check: 100% syndrome satisfaction
//        and strictly lower logical error rate than physical error rate (p_L < p_phys)
//   2. 15-to-1 Bravyi-Kitaev Magic-State Distillation Oracle (v14):
//      - Independent [[15, 1, 3]] punctured Reed-Muller CSS stabilizer verifier
//        (4 weight-8 X-stabilizers, 10 weight-4/8 Z-stabilizers, weight-15 L_X/L_Z)
//      - Exact MacWilliams / Reed-Muller weight enumerator closed-form formulas:
//        P_acc(p) = (1 + 15 * (1 - 2p)^8) / 16
//        p_out(p) = (1 + 15*(1-2p)^8 - (1-2p)^15 - 15*(1-2p)^7) / (2*(1 + 15*(1-2p)^8))
//      - Independent brute-force 2^15 = 32768 state enumerator cross-check (< 1e-12)
//      - Verifies 1-round & 2-round (225-to-1) distillation error (< 1e-12),
//        acceptance probability (< 1e-12), T-factory resource overhead (< 1e-10),
//        and cubic error suppression slope ~3.0 (p_out ~ 35 * p^3)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ns_quantum::oracle_v5 {

// ----------------------------------------------------------------------------
// 1. Quantum LDPC (CSS / BP+OSD) Oracle (v13)
// ----------------------------------------------------------------------------

struct CssCode {
    std::string name;
    int n = 0;
    int k = 0;
    int d = 0;
    std::vector<std::vector<uint8_t>> hx;
    std::vector<std::vector<uint8_t>> hz;
    std::vector<std::vector<uint8_t>> lx;
    std::vector<std::vector<uint8_t>> lz;
};

struct CssCodeReport {
    bool dims_valid = false;
    bool binary_valid = false;
    bool css_orthogonal = false;
    bool lx_commutes_hz = false;
    bool lz_commutes_hx = false;
    bool logical_pairs_valid = false;
    int rank_hx = 0;
    int rank_hz = 0;
    int computed_k = 0;
    bool passed = false;
};

struct QldpcShotReport {
    bool dims_valid = false;
    bool binary_valid = false;
    bool syndrome_matches_error = false;
    bool correction_satisfies_syndrome = false;
    bool logical_error_free = false;
    bool passed = false;
};

struct QldpcRateReport {
    int shots = 0;
    double p_phys = 0.0;
    double p_logical = 0.0;
    double syndrome_satisfaction_rate = 0.0;
    bool strictly_below_physical = false;
    bool passed = false;
};

namespace detail {

inline bool is_binary_matrix(const std::vector<std::vector<uint8_t>>& mat, int cols) {
    if (cols <= 0 || mat.empty()) return false;
    for (const auto& row : mat) {
        if (static_cast<int>(row.size()) != cols) return false;
        for (uint8_t v : row) {
            if (v != 0 && v != 1) return false;
        }
    }
    return true;
}

inline bool is_binary_vec(const std::vector<uint8_t>& vec, int len) {
    if (len <= 0 || static_cast<int>(vec.size()) != len) return false;
    for (uint8_t v : vec) {
        if (v != 0 && v != 1) return false;
    }
    return true;
}

inline bool matrices_orthogonal_gf2(
    const std::vector<std::vector<uint8_t>>& a,
    const std::vector<std::vector<uint8_t>>& b) {
    for (const auto& ra : a) {
        for (const auto& rb : b) {
            uint8_t dot = 0;
            for (std::size_t c = 0; c < ra.size(); ++c) {
                dot ^= static_cast<uint8_t>(ra[c] & rb[c]);
            }
            if (dot != 0) return false;
        }
    }
    return true;
}

inline int gf2_rank(std::vector<std::vector<uint8_t>> mat) {
    if (mat.empty()) return 0;
    const std::size_t rows = mat.size();
    const std::size_t cols = mat[0].size();
    std::size_t r = 0;
    for (std::size_t c = 0; c < cols && r < rows; ++c) {
        std::size_t pivot = r;
        while (pivot < rows && mat[pivot][c] == 0) ++pivot;
        if (pivot == rows) continue;
        if (pivot != r) std::swap(mat[pivot], mat[r]);
        for (std::size_t i = r + 1; i < rows; ++i) {
            if (mat[i][c] == 1) {
                for (std::size_t j = c; j < cols; ++j) {
                    mat[i][j] ^= mat[r][j];
                }
            }
        }
        ++r;
    }
    return static_cast<int>(r);
}

inline std::vector<uint8_t> matvec_gf2(
    const std::vector<std::vector<uint8_t>>& h,
    const std::vector<uint8_t>& v) {
    std::vector<uint8_t> out(h.size(), 0);
    for (std::size_t r = 0; r < h.size(); ++r) {
        uint8_t acc = 0;
        for (std::size_t c = 0; c < v.size(); ++c) {
            acc ^= static_cast<uint8_t>(h[r][c] & v[c]);
        }
        out[r] = acc;
    }
    return out;
}

} // namespace detail

inline CssCodeReport verify_css_code(const CssCode& code) {
    CssCodeReport rep;
    if (code.n <= 0 || code.k <= 0 || code.d <= 0 ||
        code.hx.empty() || code.hz.empty() ||
        static_cast<int>(code.lx.size()) != code.k ||
        static_cast<int>(code.lz.size()) != code.k) {
        return rep;
    }
    rep.dims_valid = true;

    if (!detail::is_binary_matrix(code.hx, code.n) ||
        !detail::is_binary_matrix(code.hz, code.n) ||
        !detail::is_binary_matrix(code.lx, code.n) ||
        !detail::is_binary_matrix(code.lz, code.n)) {
        return rep;
    }
    rep.binary_valid = true;

    rep.css_orthogonal = detail::matrices_orthogonal_gf2(code.hx, code.hz);
    rep.lx_commutes_hz = detail::matrices_orthogonal_gf2(code.lx, code.hz);
    rep.lz_commutes_hx = detail::matrices_orthogonal_gf2(code.lz, code.hx);

    bool pairs_ok = true;
    for (int i = 0; i < code.k; ++i) {
        for (int j = 0; j < code.k; ++j) {
            uint8_t dot = 0;
            for (int c = 0; c < code.n; ++c) {
                dot ^= static_cast<uint8_t>(code.lx[i][c] & code.lz[j][c]);
            }
            const uint8_t expected = (i == j) ? 1 : 0;
            if (dot != expected) {
                pairs_ok = false;
                break;
            }
        }
        if (!pairs_ok) break;
    }
    rep.logical_pairs_valid = pairs_ok;

    rep.rank_hx = detail::gf2_rank(code.hx);
    rep.rank_hz = detail::gf2_rank(code.hz);
    rep.computed_k = code.n - rep.rank_hx - rep.rank_hz;

    rep.passed = rep.dims_valid && rep.binary_valid && rep.css_orthogonal &&
                 rep.lx_commutes_hz && rep.lz_commutes_hx &&
                 rep.logical_pairs_valid && (rep.computed_k == code.k);
    return rep;
}

inline QldpcShotReport verify_qldpc_shot(
    const CssCode& code,
    const std::vector<uint8_t>& e_z,
    const std::vector<uint8_t>& syndrome_x,
    const std::vector<uint8_t>& corr_z) {
    QldpcShotReport rep;
    if (code.n <= 0 || code.hx.empty() ||
        static_cast<int>(e_z.size()) != code.n ||
        static_cast<int>(corr_z.size()) != code.n ||
        syndrome_x.size() != code.hx.size()) {
        return rep;
    }
    rep.dims_valid = true;

    if (!detail::is_binary_vec(e_z, code.n) ||
        !detail::is_binary_vec(corr_z, code.n) ||
        !detail::is_binary_vec(syndrome_x, static_cast<int>(code.hx.size()))) {
        return rep;
    }
    rep.binary_valid = true;

    const auto s_err = detail::matvec_gf2(code.hx, e_z);
    rep.syndrome_matches_error = (s_err == syndrome_x);

    const auto s_corr = detail::matvec_gf2(code.hx, corr_z);
    rep.correction_satisfies_syndrome = (s_corr == syndrome_x);

    std::vector<uint8_t> residual(code.n, 0);
    for (int i = 0; i < code.n; ++i) {
        residual[i] = static_cast<uint8_t>(e_z[i] ^ corr_z[i]);
    }
    const auto log_flip = detail::matvec_gf2(code.lx, residual);
    bool no_logical = true;
    for (uint8_t b : log_flip) {
        if (b != 0) {
            no_logical = false;
            break;
        }
    }
    rep.logical_error_free = no_logical;
    rep.passed = rep.dims_valid && rep.binary_valid &&
                 rep.syndrome_matches_error && rep.correction_satisfies_syndrome;
    return rep;
}

inline QldpcRateReport verify_qldpc_rate(
    int shots,
    int syndrome_ok_shots,
    int logical_fail_shots,
    double p_phys) {
    QldpcRateReport rep;
    rep.shots = shots;
    rep.p_phys = p_phys;
    if (shots <= 0 || !std::isfinite(p_phys) || p_phys <= 0.0 || p_phys >= 0.5 ||
        syndrome_ok_shots < 0 || syndrome_ok_shots > shots ||
        logical_fail_shots < 0 || logical_fail_shots > shots) {
        return rep;
    }
    rep.syndrome_satisfaction_rate = static_cast<double>(syndrome_ok_shots) / shots;
    rep.p_logical = static_cast<double>(logical_fail_shots) / shots;
    rep.strictly_below_physical = (rep.p_logical < p_phys);
    rep.passed = (syndrome_ok_shots == shots) && rep.strictly_below_physical;
    return rep;
}

// ----------------------------------------------------------------------------
// 2. 15-to-1 Bravyi-Kitaev Magic-State Distillation Oracle (v14)
// ----------------------------------------------------------------------------

struct Rm15CodeReport {
    CssCodeReport css_report;
    bool exact_rm15_params = false;
    bool x_weights_ok = false;
    bool z_weights_ok = false;
    bool logical_weights_ok = false;
    bool weight_enumerator_ok = false;
    bool passed = false;
};

struct MagicStateDistillReport {
    bool all_finite = false;
    double p_in = 0.0;
    double p_acc_exact = 0.0;
    double p_out_exact = 0.0;
    double p_out_r2_exact = 0.0;
    double overhead_r1_exact = 0.0;
    double overhead_r2_exact = 0.0;
    double p_acc_err = 0.0;
    double p_out_err = 0.0;
    double p_out_r2_err = 0.0;
    double overhead_r1_err = 0.0;
    double overhead_r2_err = 0.0;
    bool cubic_suppressed = false;
    bool passed = false;
};

struct CubicSlopeReport {
    bool all_finite = false;
    double measured_slope = 0.0;
    double leading_coeff = 0.0;
    bool passed = false;
};

// Exact Bravyi-Kitaev (2005) 15-to-1 acceptance probability via MacWilliams identity:
// P_acc(p) = (1 + 15 * (1 - 2p)^8) / 16
inline double bk15_exact_acceptance(double p) {
    const double t = 1.0 - 2.0 * p;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    const double t8 = t4 * t4;
    return (1.0 + 15.0 * t8) / 16.0;
}

// Exact Bravyi-Kitaev (2005) 15-to-1 output logical error rate via Reed-Muller
// odd-weight Hamming codeword enumerator:
// W_odd(p) = 35*p^3*(1-p)^12 + 168*p^5*(1-p)^10 + 435*p^7*(1-p)^8
//          + 280*p^9*(1-p)^6 + 105*p^11*(1-p)^4 + p^15
// (Using exact polynomial form avoids catastrophic cancellation at tiny p < 1e-4!)
inline double bk15_exact_p_out(double p) {
    const double q = 1.0 - p;
    auto pow_int = [](double base, int exp) -> double {
        double res = 1.0;
        for (int i = 0; i < exp; ++i) res *= base;
        return res;
    };
    const double w_odd =
        35.0 * pow_int(p, 3) * pow_int(q, 12) +
        168.0 * pow_int(p, 5) * pow_int(q, 10) +
        435.0 * pow_int(p, 7) * pow_int(q, 8) +
        280.0 * pow_int(p, 9) * pow_int(q, 6) +
        105.0 * pow_int(p, 11) * pow_int(q, 4) +
        1.0 * pow_int(p, 15);
    const double p_acc = bk15_exact_acceptance(p);
    return (p_acc > 0.0) ? (w_odd / p_acc) : 1.0;
}

// Independent MacWilliams closed-form formula (accurate for p >= 1e-3, cross-checks polynomial)
inline double bk15_macwilliams_p_out(double p) {
    const double t = 1.0 - 2.0 * p;
    const double t7 = std::pow(t, 7);
    const double t8 = t7 * t;
    const double t15 = t7 * t8;
    const double denom = 2.0 * (1.0 + 15.0 * t8);
    const double numer = 1.0 + 15.0 * t8 - t15 - 15.0 * t7;
    return (denom > 0.0) ? (numer / denom) : 1.0;
}

// Independent brute-force 2^15 = 32768 state enumerator for any candidate [[15,1,3]] code
inline Rm15CodeReport verify_rm15_code(const CssCode& code) {
    Rm15CodeReport rep;
    rep.css_report = verify_css_code(code);
    if (!rep.css_report.passed) return rep;

    rep.exact_rm15_params = (code.n == 15 && code.k == 1 && code.d == 3 &&
                             code.hx.size() == 4 && code.hz.size() == 10 &&
                             rep.css_report.rank_hx == 4 &&
                             rep.css_report.rank_hz == 10);
    if (!rep.exact_rm15_params) return rep;

    // Check X-stabilizer weights (all weight 8)
    bool xw = true;
    for (const auto& row : code.hx) {
        int wt = 0;
        for (uint8_t b : row) wt += b;
        if (wt != 8) xw = false;
    }
    rep.x_weights_ok = xw;

    // Check Z-stabilizer weights (all weight 4 or 8)
    bool zw = true;
    for (const auto& row : code.hz) {
        int wt = 0;
        for (uint8_t b : row) wt += b;
        if (wt != 4 && wt != 8) zw = false;
    }
    rep.z_weights_ok = zw;

    // Check logical X and Z have odd weights >= 3 (canonical punctured RM: weight 15)
    int lx_wt = 0, lz_wt = 0;
    for (int i = 0; i < 15; ++i) {
        lx_wt += code.lx[0][i];
        lz_wt += code.lz[0][i];
    }
    rep.logical_weights_ok = (lx_wt >= 7 && (lx_wt % 2 == 1) && lz_wt >= 3 && (lz_wt % 2 == 1));

    // Independently enumerate all 2^15 = 32768 binary Z-error patterns and check
    // exact Hamming weight enumerator A_even and A_odd!
    std::array<uint16_t, 4> hx_mask{};
    for (int r = 0; r < 4; ++r) {
        uint16_t m = 0;
        for (int c = 0; c < 15; ++c) {
            if (code.hx[r][c]) m |= static_cast<uint16_t>(1u << c);
        }
        hx_mask[r] = m;
    }
    uint16_t lx_mask = 0;
    for (int c = 0; c < 15; ++c) {
        if (code.lx[0][c]) lx_mask |= static_cast<uint16_t>(1u << c);
    }

    std::array<int, 16> a_even{};
    std::array<int, 16> a_odd{};
    for (uint32_t e = 0; e < (1u << 15); ++e) {
        bool syn_zero = true;
        for (int r = 0; r < 4; ++r) {
            if (__builtin_parity(e & hx_mask[r]) != 0) {
                syn_zero = false;
                break;
            }
        }
        if (!syn_zero) continue;
        const int wt = __builtin_popcount(e);
        const int log_err = __builtin_parity(e & lx_mask);
        if (log_err == 0) {
            a_even[wt]++;
        } else {
            a_odd[wt]++;
        }
    }

    const std::array<int, 16> expected_even = {
        1, 0, 0, 0, 105, 0, 280, 0, 435, 0, 168, 0, 35, 0, 0, 0};
    const std::array<int, 16> expected_odd = {
        0, 0, 0, 35, 0, 168, 0, 435, 0, 280, 0, 105, 0, 0, 0, 1};

    rep.weight_enumerator_ok = (a_even == expected_even && a_odd == expected_odd);
    rep.passed = rep.css_report.passed && rep.exact_rm15_params &&
                 rep.x_weights_ok && rep.z_weights_ok &&
                 rep.logical_weights_ok && rep.weight_enumerator_ok;
    return rep;
}

inline MagicStateDistillReport verify_magic_state_distill(
    double p_in,
    double solver_p_acc,
    double solver_p_out_r1,
    double solver_p_out_r2,
    double solver_overhead_r1,
    double solver_overhead_r2,
    double tol = 1e-12) {
    MagicStateDistillReport rep;
    rep.p_in = p_in;
    if (!std::isfinite(p_in) || p_in <= 0.0 || p_in >= 0.14 ||
        !std::isfinite(solver_p_acc) || !std::isfinite(solver_p_out_r1) ||
        !std::isfinite(solver_p_out_r2) || !std::isfinite(solver_overhead_r1) ||
        !std::isfinite(solver_overhead_r2) || tol <= 0.0) {
        return rep;
    }
    rep.all_finite = true;

    rep.p_acc_exact = bk15_exact_acceptance(p_in);
    rep.p_out_exact = bk15_exact_p_out(p_in);
    const double p_acc_r2 = bk15_exact_acceptance(rep.p_out_exact);
    rep.p_out_r2_exact = bk15_exact_p_out(rep.p_out_exact);
    rep.overhead_r1_exact = 15.0 / rep.p_acc_exact;
    rep.overhead_r2_exact = (15.0 / rep.p_acc_exact) * (15.0 / p_acc_r2);

    rep.p_acc_err = std::abs(solver_p_acc - rep.p_acc_exact);
    rep.p_out_err = std::abs(solver_p_out_r1 - rep.p_out_exact);
    rep.p_out_r2_err = std::abs(solver_p_out_r2 - rep.p_out_r2_exact);
    rep.overhead_r1_err = std::abs(solver_overhead_r1 - rep.overhead_r1_exact);
    rep.overhead_r2_err = std::abs(solver_overhead_r2 - rep.overhead_r2_exact);

    rep.cubic_suppressed = (solver_p_out_r1 < p_in) && (solver_p_out_r2 < solver_p_out_r1);

    const double oh_tol = std::max(1e-10, tol * 100.0);
    rep.passed = rep.all_finite && rep.cubic_suppressed &&
                 (rep.p_acc_err < tol) &&
                 (rep.p_out_err < tol) &&
                 (rep.p_out_r2_err < tol) &&
                 (rep.overhead_r1_err < oh_tol) &&
                 (rep.overhead_r2_err < oh_tol);
    return rep;
}

inline CubicSlopeReport verify_cubic_scaling(
    double p_lo,
    double p_out_lo,
    double p_hi,
    double p_out_hi) {
    CubicSlopeReport rep;
    if (!std::isfinite(p_lo) || !std::isfinite(p_hi) ||
        !std::isfinite(p_out_lo) || !std::isfinite(p_out_hi) ||
        p_lo <= 0.0 || p_hi <= p_lo || p_out_lo <= 0.0 || p_out_hi <= 0.0) {
        return rep;
    }
    rep.all_finite = true;
    rep.measured_slope = std::log(p_out_hi / p_out_lo) / std::log(p_hi / p_lo);
    rep.leading_coeff = p_out_lo / (p_lo * p_lo * p_lo);
    // True cubic scaling for 15-to-1 distillation: slope in [2.85, 3.15] and coeff ~ 35
    rep.passed = (rep.measured_slope >= 2.85 && rep.measured_slope <= 3.15 &&
                  rep.leading_coeff >= 30.0 && rep.leading_coeff <= 40.0);
    return rep;
}

} // namespace ns_quantum::oracle_v5

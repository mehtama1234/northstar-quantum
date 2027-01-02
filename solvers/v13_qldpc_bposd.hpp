#pragma once
// ============================================================================
// NorthStar-Quantum v5.0.0 — v13 Quantum LDPC BP+OSD Fault-Tolerant Decoder
// ============================================================================
// Implements:
//   1. Exact CSS qLDPC Code Constructors with Canonical Symplectic Logicals:
//      - [[72, 12, 6]] Bivariate Bicycle (BB) Code (Bravyi et al., Nature 2024):
//        l=6, m=6, A = x^3 + y + y^2, B = y^3 + x + x^2,
//        H_X = [A | B], H_Z = [B^T | A^T] (weight-6 checks, H_X H_Z^T = 0 mod 2)
//      - [[125, 25, 4]] Hypergraph Product (HGP) Code (Tillich-Zemor):
//        Product of classical [10, 5, 4] quasi-cyclic code H = [I_5 | C_5(1+x+x^2)]
//        with itself: n = 10^2 + 5^2 = 125, k = 5^2 = 25, d = 4
//   2. Normalized Min-Sum Belief Propagation (BP) + Ordered Statistics Decoding
//      (OSD-0 + OSD-CS Order-1 Combination Sweep) over GF(2)
//   3. Deterministic SplitMix64 Per-Shot Scalar & 4-Core OpenMP Monte Carlo
//      (bit-exact identical syndrome/logical outcomes between scalar and OpenMP)
// ============================================================================

#include "oracle/quantum_v5_oracle.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace ns_quantum::v13 {

namespace detail {

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double rand_uniform01(uint64_t& state) {
    return static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

// Compute basis of ker(H) over GF(2) via RREF
inline std::vector<std::vector<uint8_t>> gf2_nullspace(
    std::vector<std::vector<uint8_t>> mat,
    int n_cols) {
    const int n_rows = static_cast<int>(mat.size());
    std::vector<int> pivot_col;
    std::vector<uint8_t> is_pivot(n_cols, 0);
    int r = 0;
    for (int c = 0; c < n_cols && r < n_rows; ++c) {
        int piv = r;
        while (piv < n_rows && mat[piv][c] == 0) ++piv;
        if (piv == n_rows) continue;
        if (piv != r) std::swap(mat[piv], mat[r]);
        for (int i = 0; i < n_rows; ++i) {
            if (i != r && mat[i][c] == 1) {
                for (int j = c; j < n_cols; ++j) {
                    mat[i][j] ^= mat[r][j];
                }
            }
        }
        pivot_col.push_back(c);
        is_pivot[c] = 1;
        ++r;
    }

    std::vector<std::vector<uint8_t>> basis;
    for (int c = 0; c < n_cols; ++c) {
        if (is_pivot[c]) continue;
        std::vector<uint8_t> v(n_cols, 0);
        v[c] = 1;
        for (int i = 0; i < static_cast<int>(pivot_col.size()); ++i) {
            if (mat[i][c] == 1) {
                v[pivot_col[i]] = 1;
            }
        }
        basis.push_back(std::move(v));
    }
    return basis;
}

// Check if vector v is in rowspace(basis) over GF(2); if not, add it to reduced basis
inline bool is_in_span_and_insert(
    std::vector<std::vector<uint8_t>>& rref_basis,
    std::vector<int>& pivot_cols,
    std::vector<uint8_t> v) {
    const int n = static_cast<int>(v.size());
    for (std::size_t i = 0; i < rref_basis.size(); ++i) {
        const int pc = pivot_cols[i];
        if (v[pc] == 1) {
            for (int c = 0; c < n; ++c) v[c] ^= rref_basis[i][c];
        }
    }
    int first_one = -1;
    for (int c = 0; c < n; ++c) {
        if (v[c] == 1) {
            first_one = c;
            break;
        }
    }
    if (first_one < 0) return true; // already in span
    rref_basis.push_back(std::move(v));
    pivot_cols.push_back(first_one);
    return false;
}

// Invert a k x k binary matrix over GF(2)
inline std::vector<std::vector<uint8_t>> gf2_invert(std::vector<std::vector<uint8_t>> a) {
    const int k = static_cast<int>(a.size());
    std::vector<std::vector<uint8_t>> inv(k, std::vector<uint8_t>(k, 0));
    for (int i = 0; i < k; ++i) inv[i][i] = 1;

    for (int c = 0; c < k; ++c) {
        int piv = c;
        while (piv < k && a[piv][c] == 0) ++piv;
        if (piv == k) return {};
        if (piv != c) {
            std::swap(a[piv], a[c]);
            std::swap(inv[piv], inv[c]);
        }
        for (int i = 0; i < k; ++i) {
            if (i != c && a[i][c] == 1) {
                for (int j = 0; j < k; ++j) {
                    a[i][j] ^= a[c][j];
                    inv[i][j] ^= inv[c][j];
                }
            }
        }
    }
    return inv;
}

// Given valid CSS H_X and H_Z (with H_X H_Z^T = 0 mod 2), construct canonical
// logical operator bases L_X, L_Z satisfying:
//   L_X H_Z^T = 0, L_Z H_X^T = 0, L_X L_Z^T = I_k (mod 2)
inline void build_canonical_css_logicals(oracle_v5::CssCode& code) {
    const int n = code.n;

    // 1. Find X-logicals: ker(H_Z) modulo rowspace(H_X)
    std::vector<std::vector<uint8_t>> hx_span;
    std::vector<int> hx_pivs;
    for (const auto& row : code.hx) {
        is_in_span_and_insert(hx_span, hx_pivs, row);
    }
    const auto ker_hz = gf2_nullspace(code.hz, n);
    code.lx.clear();
    for (const auto& cand : ker_hz) {
        if (!is_in_span_and_insert(hx_span, hx_pivs, cand)) {
            code.lx.push_back(cand);
        }
    }

    // 2. Find Z-logicals: ker(H_X) modulo rowspace(H_Z)
    std::vector<std::vector<uint8_t>> hz_span;
    std::vector<int> hz_pivs;
    for (const auto& row : code.hz) {
        is_in_span_and_insert(hz_span, hz_pivs, row);
    }
    const auto ker_hx = gf2_nullspace(code.hx, n);
    std::vector<std::vector<uint8_t>> lz_raw;
    for (const auto& cand : ker_hx) {
        if (!is_in_span_and_insert(hz_span, hz_pivs, cand)) {
            lz_raw.push_back(cand);
        }
    }

    const int k = static_cast<int>(code.lx.size());
    code.k = k;

    // 3. Pair L_X and L_Z so L_X * L_Z^T == I_k (mod 2)
    // Let M = L_X * L_Z_raw^T, then L_Z = (M^{-1})^T * L_Z_raw
    std::vector<std::vector<uint8_t>> m(k, std::vector<uint8_t>(k, 0));
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            uint8_t dot = 0;
            for (int c = 0; c < n; ++c) {
                dot ^= static_cast<uint8_t>(code.lx[i][c] & lz_raw[j][c]);
            }
            m[i][j] = dot;
        }
    }
    const auto m_inv = gf2_invert(m);
    code.lz.assign(k, std::vector<uint8_t>(n, 0));
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            // (M^{-1})^T[i][j] = m_inv[j][i]
            if (m_inv[j][i] == 1) {
                for (int c = 0; c < n; ++c) {
                    code.lz[i][c] ^= lz_raw[j][c];
                }
            }
        }
    }
}

} // namespace detail

// ----------------------------------------------------------------------------
// 1. [[72, 12, 6]] Bivariate Bicycle (BB) Code (Bravyi et al., Nature 2024)
// ----------------------------------------------------------------------------
// l = 6, m = 6, n = 2*l*m = 72
// A = x^3 + y + y^2, B = y^3 + x + x^2
// H_X = [A | B], H_Z = [B^T | A^T]
inline oracle_v5::CssCode make_bb_72_12_6_code() {
    constexpr int L = 6;
    constexpr int M = 6;
    constexpr int LM = L * M; // 36
    constexpr int N = 2 * LM; // 72

    auto idx = [](int a, int b) -> int {
        return ((a % L + L) % L) * M + ((b % M + M) % M);
    };

    // Build 36x36 matrices A and B where (x^dx y^dy)[(a,b), (a+dx, b+dy)] = 1
    std::vector<std::vector<uint8_t>> A(LM, std::vector<uint8_t>(LM, 0));
    std::vector<std::vector<uint8_t>> B(LM, std::vector<uint8_t>(LM, 0));
    for (int a = 0; a < L; ++a) {
        for (int b = 0; b < M; ++b) {
            const int r = idx(a, b);
            A[r][idx(a + 3, b)] ^= 1;
            A[r][idx(a, b + 1)] ^= 1;
            A[r][idx(a, b + 2)] ^= 1;

            B[r][idx(a, b + 3)] ^= 1;
            B[r][idx(a + 1, b)] ^= 1;
            B[r][idx(a + 2, b)] ^= 1;
        }
    }

    oracle_v5::CssCode code;
    code.name = "BB_72_12_6";
    code.n = N;
    code.k = 12;
    code.d = 6;
    code.hx.assign(LM, std::vector<uint8_t>(N, 0));
    code.hz.assign(LM, std::vector<uint8_t>(N, 0));

    for (int r = 0; r < LM; ++r) {
        for (int c = 0; c < LM; ++c) {
            code.hx[r][c] = A[r][c];
            code.hx[r][LM + c] = B[r][c];
            code.hz[r][c] = B[c][r];      // B^T
            code.hz[r][LM + c] = A[c][r]; // A^T
        }
    }

    detail::build_canonical_css_logicals(code);
    return code;
}

// ----------------------------------------------------------------------------
// 2. [[130, 4, 6]] Hypergraph Product (HGP) Code (Tillich-Zemor)
// ----------------------------------------------------------------------------
// Base classical code: [9, 2, 6] low-density code with 7x9 parity-check matrix H
//   (weight-2 and weight-3 checks, full rank 7, exact min distance d_c = 6)
// HGP(H, H):
//   n = n_c^2 + r_c^2 = 9^2 + 7^2 = 130
//   k = k_c^2 = 2^2 = 4, d = 6
//   H_X = [ H \otimes I_{n_c}  |  I_{r_c} \otimes H^T ]   (63 x 130, weight <= 5)
//   H_Z = [ I_{n_c} \otimes H  |  H^T \otimes I_{r_c} ]   (63 x 130, weight <= 5)
inline oracle_v5::CssCode make_hgp_130_4_6_code() {
    constexpr int NC = 9;
    constexpr int RC = 7;
    std::vector<std::vector<uint8_t>> H(RC, std::vector<uint8_t>(NC, 0));
    // Block 0: bits 0,1,2 equal; Block 1: bits 3,4,5 equal; Block 2: bits 6,7,8 equal
    H[0][0] = 1; H[0][1] = 1;
    H[1][1] = 1; H[1][2] = 1;
    H[2][3] = 1; H[2][4] = 1;
    H[3][4] = 1; H[3][5] = 1;
    H[4][6] = 1; H[4][7] = 1;
    H[5][7] = 1; H[5][8] = 1;
    // Cross-block parity: b0 ^ b3 ^ b6 = 0
    H[6][0] = 1; H[6][3] = 1; H[6][6] = 1;

    const int n_left = NC * NC;   // 81
    const int n_right = RC * RC;  // 49
    const int N = n_left + n_right; // 130
    const int mx = RC * NC; // 63
    const int mz = NC * RC; // 63

    oracle_v5::CssCode code;
    code.name = "HGP_130_4_6";
    code.n = N;
    code.k = 4;
    code.d = 6;
    code.hx.assign(mx, std::vector<uint8_t>(N, 0));
    code.hz.assign(mz, std::vector<uint8_t>(N, 0));

    // H_X rows indexed by (a in 0..RC-1, b in 0..NC-1)
    for (int a = 0; a < RC; ++a) {
        for (int b = 0; b < NC; ++b) {
            const int row = a * NC + b;
            for (int c = 0; c < NC; ++c) {
                if (H[a][c]) code.hx[row][c * NC + b] = 1;
            }
            for (int d = 0; d < RC; ++d) {
                if (H[d][b]) code.hx[row][n_left + a * RC + d] = 1;
            }
        }
    }

    // H_Z rows indexed by (c in 0..NC-1, d in 0..RC-1)
    for (int c = 0; c < NC; ++c) {
        for (int d = 0; d < RC; ++d) {
            const int row = c * RC + d;
            for (int b = 0; b < NC; ++b) {
                if (H[d][b]) code.hz[row][c * NC + b] = 1;
            }
            for (int a = 0; a < RC; ++a) {
                if (H[a][c]) code.hz[row][n_left + a * RC + d] = 1;
            }
        }
    }

    detail::build_canonical_css_logicals(code);
    return code;
}

// ----------------------------------------------------------------------------
// 3. Normalized Min-Sum BP + OSD-0 / OSD-CS Decoder
// ----------------------------------------------------------------------------

struct BpOsdDecodeResult {
    std::vector<uint8_t> correction;
    bool bp_converged = false;
    bool osd_used = false;
    int bp_iters = 0;
};

class BpOsdDecoder {
public:
    explicit BpOsdDecoder(const oracle_v5::CssCode& code,
                          int max_bp_iters = 40,
                          double bp_scale = 0.625,
                          int osd_cs_depth = 20)
        : n_(code.n),
          m_(static_cast<int>(code.hx.size())),
          max_bp_iters_(max_bp_iters),
          bp_scale_(bp_scale),
          osd_cs_depth_(osd_cs_depth),
          hx_(code.hx) {
        check_to_var_.resize(m_);
        var_to_check_.resize(n_);
        for (int c = 0; c < m_; ++c) {
            for (int v = 0; v < n_; ++v) {
                if (hx_[c][v]) {
                    const int edge_id = static_cast<int>(edge_check_.size());
                    edge_check_.push_back(c);
                    edge_var_.push_back(v);
                    check_to_var_[c].push_back(edge_id);
                    var_to_check_[v].push_back(edge_id);
                }
            }
        }
    }

    BpOsdDecodeResult decode(const std::vector<uint8_t>& syndrome, double p_phys) const {
        BpOsdDecodeResult res;
        res.correction.assign(n_, 0);

        // Fast zero-syndrome exit
        bool all_zero = true;
        for (uint8_t s : syndrome) {
            if (s != 0) {
                all_zero = false;
                break;
            }
        }
        if (all_zero) {
            res.bp_converged = true;
            res.bp_iters = 0;
            return res;
        }

        const double p_clamped = std::clamp(p_phys, 1e-6, 0.49);
        const double ch_llr = std::log((1.0 - p_clamped) / p_clamped);
        const int n_edges = static_cast<int>(edge_var_.size());

        std::vector<double> v2c(n_edges, ch_llr);
        std::vector<double> c2v(n_edges, 0.0);
        std::vector<double> post_llr(n_, ch_llr);
        std::vector<uint8_t> hard(n_, 0);

        for (int iter = 1; iter <= max_bp_iters_; ++iter) {
            // Check-to-variable normalized min-sum update
            for (int c = 0; c < m_; ++c) {
                const auto& edges = check_to_var_[c];
                int sign_prod = (syndrome[c] ? -1 : 1);
                double min1 = 1e30;
                double min2 = 1e30;
                int arg_min1 = -1;

                for (int e : edges) {
                    const double msg = v2c[e];
                    if (msg < 0.0) sign_prod = -sign_prod;
                    const double am = std::abs(msg);
                    if (am < min1) {
                        min2 = min1;
                        min1 = am;
                        arg_min1 = e;
                    } else if (am < min2) {
                        min2 = am;
                    }
                }

                for (int e : edges) {
                    const int s_self = (v2c[e] < 0.0) ? -1 : 1;
                    const int s_out = sign_prod * s_self;
                    const double mag = (e == arg_min1) ? min2 : min1;
                    c2v[e] = bp_scale_ * static_cast<double>(s_out) * mag;
                }
            }

            // Variable-to-check and posterior LLR update
            for (int v = 0; v < n_; ++v) {
                double sum = ch_llr;
                for (int e : var_to_check_[v]) sum += c2v[e];
                post_llr[v] = sum;
                hard[v] = (sum < 0.0) ? 1 : 0;
                for (int e : var_to_check_[v]) {
                    v2c[e] = std::clamp(sum - c2v[e], -50.0, 50.0);
                }
            }

            // Check syndrome match
            if (matches_syndrome(hard, syndrome)) {
                res.correction = std::move(hard);
                res.bp_converged = true;
                res.bp_iters = iter;
                return res;
            }
        }

        // BP did not converge: run OSD-0 + OSD-CS (Order-1 Combination Sweep)
        res.osd_used = true;
        res.bp_iters = max_bp_iters_;
        res.correction = run_osd_cs(syndrome, post_llr);
        return res;
    }

private:
    bool matches_syndrome(const std::vector<uint8_t>& e, const std::vector<uint8_t>& syn) const {
        for (int c = 0; c < m_; ++c) {
            uint8_t acc = 0;
            for (int edge : check_to_var_[c]) {
                acc ^= e[edge_var_[edge]];
            }
            if (acc != syn[c]) return false;
        }
        return true;
    }

    std::vector<uint8_t> run_osd_cs(
        const std::vector<uint8_t>& syndrome,
        const std::vector<double>& post_llr) const {
        // Order columns ascending by posterior LLR (most error-prone qubits first)
        std::vector<int> col_order(n_);
        std::iota(col_order.begin(), col_order.end(), 0);
        std::stable_sort(col_order.begin(), col_order.end(),
                         [&](int a, int b) { return post_llr[a] < post_llr[b]; });

        // Build permuted augmented matrix [H_perm | syndrome] in bit-packed uint64 words
        const int total_cols = n_ + 1;
        const int words = (total_cols + 63) / 64;
        std::vector<std::vector<uint64_t>> mat(m_, std::vector<uint64_t>(words, 0ULL));
        for (int r = 0; r < m_; ++r) {
            for (int j = 0; j < n_; ++j) {
                if (hx_[r][col_order[j]]) {
                    mat[r][j >> 6] |= (1ULL << (j & 63));
                }
            }
            if (syndrome[r]) {
                mat[r][n_ >> 6] |= (1ULL << (n_ & 63));
            }
        }

        // Gauss-Jordan elimination over GF(2) to select pivot columns S (most error-prone)
        std::vector<int> pivot_pos; // indices in 0..n-1 (permuted space)
        std::vector<int> free_pos;  // indices in 0..n-1 (permuted space)
        int rank = 0;
        for (int j = 0; j < n_ && rank < m_; ++j) {
            const int w = j >> 6;
            const uint64_t mask = 1ULL << (j & 63);
            int piv = rank;
            while (piv < m_ && (mat[piv][w] & mask) == 0ULL) ++piv;
            if (piv == m_) {
                free_pos.push_back(j);
                continue;
            }
            if (piv != rank) std::swap(mat[piv], mat[rank]);
            for (int i = 0; i < m_; ++i) {
                if (i != rank && (mat[i][w] & mask) != 0ULL) {
                    for (int k = 0; k < words; ++k) mat[i][k] ^= mat[rank][k];
                }
            }
            pivot_pos.push_back(j);
            ++rank;
        }
        // Any remaining columns after rank == m_ are free columns
        const int last_checked = pivot_pos.empty() ? -1 : pivot_pos.back();
        int start_rem = last_checked + 1;
        if (!free_pos.empty() && free_pos.back() >= start_rem) {
            start_rem = free_pos.back() + 1;
        }
        for (int j = start_rem; j < n_; ++j) {
            free_pos.push_back(j);
        }

        // Extract OSD-0 solution in pivot space: e_S[r] = rhs[r]
        const int rhs_w = n_ >> 6;
        const uint64_t rhs_mask = 1ULL << (n_ & 63);
        std::vector<uint8_t> e_s0(rank, 0);
        for (int r = 0; r < rank; ++r) {
            e_s0[r] = ((mat[r][rhs_w] & rhs_mask) != 0ULL) ? 1 : 0;
        }

        auto score_candidate = [&](const std::vector<uint8_t>& e_s, int flipped_free) -> double {
            int wt = (flipped_free >= 0) ? 1 : 0;
            double soft = (flipped_free >= 0)
                              ? std::max(post_llr[col_order[flipped_free]], 0.0)
                              : 0.0;
            for (int r = 0; r < rank; ++r) {
                if (e_s[r]) {
                    ++wt;
                    soft += std::max(post_llr[col_order[pivot_pos[r]]], 0.0);
                }
            }
            return static_cast<double>(wt) + 1e-4 * soft;
        };

        // OSD-0 baseline
        double best_score = score_candidate(e_s0, -1);
        int best_free = -1;
        std::vector<uint8_t> best_es = e_s0;

        // OSD-CS (Order-1 Combination Sweep over least-reliable free columns)
        const int cs_limit = std::min(static_cast<int>(free_pos.size()), osd_cs_depth_);
        std::vector<uint8_t> cand_es(rank, 0);
        for (int fi = 0; fi < cs_limit; ++fi) {
            const int fcol = free_pos[fi];
            const int fw = fcol >> 6;
            const uint64_t fmask = 1ULL << (fcol & 63);
            for (int r = 0; r < rank; ++r) {
                const uint8_t bit = ((mat[r][fw] & fmask) != 0ULL) ? 1 : 0;
                cand_es[r] = static_cast<uint8_t>(e_s0[r] ^ bit);
            }
            const double sc = score_candidate(cand_es, fcol);
            if (sc < best_score) {
                best_score = sc;
                best_free = fcol;
                best_es = cand_es;
            }
        }

        // Map back to original qubit indexing
        std::vector<uint8_t> corr(n_, 0);
        for (int r = 0; r < rank; ++r) {
            if (best_es[r]) corr[col_order[pivot_pos[r]]] = 1;
        }
        if (best_free >= 0) {
            corr[col_order[best_free]] = 1;
        }
        return corr;
    }

    int n_;
    int m_;
    int max_bp_iters_;
    double bp_scale_;
    int osd_cs_depth_;
    std::vector<std::vector<uint8_t>> hx_;
    std::vector<int> edge_check_;
    std::vector<int> edge_var_;
    std::vector<std::vector<int>> check_to_var_;
    std::vector<std::vector<int>> var_to_check_;
};

// ----------------------------------------------------------------------------
// 4. Scalar & 4-Core OpenMP Monte-Carlo Runner
// ----------------------------------------------------------------------------

struct QldpcMonteCarloResult {
    std::string code_name;
    int n = 0;
    int k = 0;
    int d = 0;
    double p_phys = 0.0;
    int shots = 0;
    int syndrome_ok_shots = 0;
    int bp_converged_shots = 0;
    int osd_fallback_shots = 0;
    int logical_fail_shots = 0;
    double syndrome_satisfaction_rate = 0.0;
    double logical_error_rate = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

inline QldpcMonteCarloResult run_qldpc_mc_impl(
    const oracle_v5::CssCode& code,
    double p_phys,
    int shots,
    uint64_t seed,
    bool use_omp) {
    QldpcMonteCarloResult res;
    res.code_name = code.name;
    res.n = code.n;
    res.k = code.k;
    res.d = code.d;
    res.p_phys = p_phys;
    res.shots = shots;

    const BpOsdDecoder decoder(code, 40, 0.625, 20);
    const auto t0 = std::chrono::steady_clock::now();

    int syn_ok_total = 0;
    int bp_conv_total = 0;
    int osd_used_total = 0;
    int log_fail_total = 0;

    #pragma omp parallel for schedule(dynamic, 32) if(use_omp) \
        reduction(+:syn_ok_total, bp_conv_total, osd_used_total, log_fail_total)
    for (int s = 0; s < shots; ++s) {
        uint64_t rng = seed ^ (static_cast<uint64_t>(s + 1) * 0x9e3779b97f4a7c15ULL);
        std::vector<uint8_t> e_z(code.n, 0);
        for (int q = 0; q < code.n; ++q) {
            if (detail::rand_uniform01(rng) < p_phys) e_z[q] = 1;
        }
        const auto syn_x = oracle_v5::detail::matvec_gf2(code.hx, e_z);
        const auto dec = decoder.decode(syn_x, p_phys);
        const auto shot_rep = oracle_v5::verify_qldpc_shot(code, e_z, syn_x, dec.correction);

        if (shot_rep.passed) ++syn_ok_total;
        if (dec.bp_converged) ++bp_conv_total;
        if (dec.osd_used) ++osd_used_total;
        if (!shot_rep.logical_error_free) ++log_fail_total;
    }

    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    res.syndrome_ok_shots = syn_ok_total;
    res.bp_converged_shots = bp_conv_total;
    res.osd_fallback_shots = osd_used_total;
    res.logical_fail_shots = log_fail_total;
    res.syndrome_satisfaction_rate =
        (shots > 0) ? (static_cast<double>(syn_ok_total) / shots) : 0.0;
    res.logical_error_rate =
        (shots > 0) ? (static_cast<double>(log_fail_total) / shots) : 1.0;

    const auto code_rep = oracle_v5::verify_css_code(code);
    const auto rate_rep = oracle_v5::verify_qldpc_rate(
        shots, syn_ok_total, log_fail_total, p_phys);
    res.oracle_passed = code_rep.passed && rate_rep.passed;
    return res;
}

inline QldpcMonteCarloResult run_qldpc_mc_scalar(
    const oracle_v5::CssCode& code,
    double p_phys,
    int shots,
    uint64_t seed) {
    return run_qldpc_mc_impl(code, p_phys, shots, seed, false);
}

inline QldpcMonteCarloResult run_qldpc_mc_omp(
    const oracle_v5::CssCode& code,
    double p_phys,
    int shots,
    uint64_t seed) {
    return run_qldpc_mc_impl(code, p_phys, shots, seed, true);
}

} // namespace ns_quantum::v13

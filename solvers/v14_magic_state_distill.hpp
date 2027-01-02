#pragma once
// ============================================================================
// NorthStar-Quantum v5.0.0 — v14 15-to-1 Bravyi-Kitaev Magic-State Distillation
// ============================================================================
// Implements:
//   1. Exact [[15, 1, 3]] Punctured Reed-Muller CSS Code RM(1, 4)*:
//      - 4 weight-8 X-stabilizers (Hamming parity-check matrix H_X)
//      - 10 weight-4/8 Z-stabilizers (degree-1 and degree-2 Boolean monomials)
//      - Logical X = X^{otimes 15}, Logical Z = Z^{otimes 15}
//   2. Exact 2^15 = 32768-State Stabilizer-Projector Evaluator for 1-Round
//      (15-to-1) and 2-Round (225-to-1) Magic-State Distillation, verifying
//      exact cubic suppression p_out = 35 * p^3 + O(p^4) (< 1e-12 vs oracle)
//      and exact T-factory resource overhead (15 / P_acc per round)
//   3. Bit-Packed uint16_t Monte-Carlo 15-to-1 T-Factory Simulator & Multi-Round
//      OpenMP Parameter-Sweep Benchmark (bit-exact scalar vs OpenMP)
// ============================================================================

#include "oracle/quantum_v5_oracle.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ns_quantum::v14 {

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

inline double pow_int(double base, int exp) {
    double res = 1.0;
    for (int i = 0; i < exp; ++i) res *= base;
    return res;
}

} // namespace detail

// ----------------------------------------------------------------------------
// 1. Exact [[15, 1, 3]] Punctured Reed-Muller CSS Code Builder
// ----------------------------------------------------------------------------

inline oracle_v5::CssCode make_rm15_code() {
    oracle_v5::CssCode code;
    code.name = "RM_15_1_3";
    code.n = 15;
    code.k = 1;
    code.d = 3;

    // 4 X-stabilizers: row r has 1 at col i iff bit r of (i + 1) is 1 (weight 8 each)
    code.hx.assign(4, std::vector<uint8_t>(15, 0));
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < 15; ++i) {
            code.hx[r][i] = static_cast<uint8_t>(((i + 1) >> r) & 1);
        }
    }

    // 10 Z-stabilizers: the 4 degree-1 monomials (weight 8) + 6 degree-2 monomials (weight 4)
    code.hz.assign(10, std::vector<uint8_t>(15, 0));
    int row = 0;
    for (int r = 0; r < 4; ++r) {
        code.hz[row++] = code.hx[r];
    }
    for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b) {
            for (int i = 0; i < 15; ++i) {
                code.hz[row][i] = static_cast<uint8_t>(code.hx[a][i] & code.hx[b][i]);
            }
            ++row;
        }
    }

    // Logical X = X^{\otimes 15}, Logical Z = Z^{\otimes 15}
    code.lx.assign(1, std::vector<uint8_t>(15, 1));
    code.lz.assign(1, std::vector<uint8_t>(15, 1));
    return code;
}

// ----------------------------------------------------------------------------
// 2. Exact 2^15 Stabilizer-Projector Distillation Engine (1-Round & 2-Round)
// ----------------------------------------------------------------------------

struct Rm15ProjectorSpectrum {
    std::array<int, 16> even_weights{};
    std::array<int, 16> odd_weights{};
    std::array<uint16_t, 4> hx_masks{};
    uint16_t lx_mask = 0;
};

inline Rm15ProjectorSpectrum build_rm15_projector(const oracle_v5::CssCode& rm15) {
    Rm15ProjectorSpectrum spec;
    for (int r = 0; r < 4; ++r) {
        uint16_t m = 0;
        for (int c = 0; c < 15; ++c) {
            if (rm15.hx[r][c]) m |= static_cast<uint16_t>(1u << c);
        }
        spec.hx_masks[r] = m;
    }
    for (int c = 0; c < 15; ++c) {
        if (rm15.lx[0][c]) spec.lx_mask |= static_cast<uint16_t>(1u << c);
    }

    // Explicitly project all 2^15 = 32768 Z-error bitstrings onto ker(H_X)
    for (uint32_t e = 0; e < (1u << 15); ++e) {
        const uint32_t s0 = __builtin_parity(e & spec.hx_masks[0]);
        const uint32_t s1 = __builtin_parity(e & spec.hx_masks[1]);
        const uint32_t s2 = __builtin_parity(e & spec.hx_masks[2]);
        const uint32_t s3 = __builtin_parity(e & spec.hx_masks[3]);
        if ((s0 | s1 | s2 | s3) != 0u) continue;

        const int wt = __builtin_popcount(e);
        const int log_flip = __builtin_parity(e & spec.lx_mask);
        if (log_flip == 0) {
            spec.even_weights[wt]++;
        } else {
            spec.odd_weights[wt]++;
        }
    }
    return spec;
}

inline void eval_single_round_from_spectrum(
    const Rm15ProjectorSpectrum& spec,
    double p_in,
    double& out_p_acc,
    double& out_p_out) {
    const double q = 1.0 - p_in;
    double w_even = 0.0;
    double w_odd = 0.0;
    for (int w = 0; w <= 15; ++w) {
        if (spec.even_weights[w] == 0 && spec.odd_weights[w] == 0) continue;
        const double term = detail::pow_int(p_in, w) * detail::pow_int(q, 15 - w);
        w_even += static_cast<double>(spec.even_weights[w]) * term;
        w_odd += static_cast<double>(spec.odd_weights[w]) * term;
    }
    out_p_acc = w_even + w_odd;
    out_p_out = (out_p_acc > 0.0) ? (w_odd / out_p_acc) : 1.0;
}

struct MagicStateDistillResult {
    double p_in = 0.0;
    double p_acc_r1 = 0.0;
    double p_out_r1 = 0.0;
    double p_acc_r2 = 0.0;
    double p_out_r2 = 0.0;
    double overhead_r1 = 0.0;
    double overhead_r2 = 0.0;
    double suppression_r1 = 0.0;
    double suppression_r2 = 0.0;
    int mc_shots = 0;
    int mc_accepted = 0;
    int mc_logical_fails = 0;
    double mc_p_acc = 0.0;
    double mc_p_out = 0.0;
    double p_out_err_vs_oracle = 0.0;
    double p_acc_err_vs_oracle = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

inline MagicStateDistillResult run_magic_state_distill(
    double p_in,
    int mc_shots,
    uint64_t seed,
    bool use_omp = true) {
    MagicStateDistillResult res;
    res.p_in = p_in;
    res.mc_shots = mc_shots;

    const auto t0 = std::chrono::steady_clock::now();
    const auto rm15 = make_rm15_code();
    const auto spec = build_rm15_projector(rm15);

    // 1-round (15-to-1) and 2-round (225-to-1) exact projector evaluation
    eval_single_round_from_spectrum(spec, p_in, res.p_acc_r1, res.p_out_r1);
    eval_single_round_from_spectrum(spec, res.p_out_r1, res.p_acc_r2, res.p_out_r2);
    res.overhead_r1 = 15.0 / res.p_acc_r1;
    res.overhead_r2 = (15.0 / res.p_acc_r1) * (15.0 / res.p_acc_r2);
    res.suppression_r1 = (res.p_out_r1 > 0.0) ? (p_in / res.p_out_r1) : 0.0;
    res.suppression_r2 = (res.p_out_r2 > 0.0) ? (p_in / res.p_out_r2) : 0.0;

    // Bit-packed Monte-Carlo 15-to-1 stabilizer projection
    int acc_total = 0;
    int fail_total = 0;
    const uint16_t m0 = spec.hx_masks[0];
    const uint16_t m1 = spec.hx_masks[1];
    const uint16_t m2 = spec.hx_masks[2];
    const uint16_t m3 = spec.hx_masks[3];
    const uint16_t ml = spec.lx_mask;

    #pragma omp parallel for schedule(static) if(use_omp) reduction(+:acc_total, fail_total)
    for (int s = 0; s < mc_shots; ++s) {
        uint64_t rng = seed ^ (static_cast<uint64_t>(s + 1) * 0x9e3779b97f4a7c15ULL);
        uint16_t err = 0;
        for (int q = 0; q < 15; ++q) {
            if (detail::rand_uniform01(rng) < p_in) {
                err |= static_cast<uint16_t>(1u << q);
            }
        }
        const int syn = __builtin_parity(err & m0) |
                        __builtin_parity(err & m1) |
                        __builtin_parity(err & m2) |
                        __builtin_parity(err & m3);
        if (syn == 0) {
            ++acc_total;
            if (__builtin_parity(err & ml) != 0) {
                ++fail_total;
            }
        }
    }

    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();

    res.mc_accepted = acc_total;
    res.mc_logical_fails = fail_total;
    res.mc_p_acc = (mc_shots > 0) ? (static_cast<double>(acc_total) / mc_shots) : 0.0;
    res.mc_p_out = (acc_total > 0) ? (static_cast<double>(fail_total) / acc_total) : 0.0;

    // Validate against frozen v5 oracle
    const auto code_rep = oracle_v5::verify_rm15_code(rm15);
    const auto dist_rep = oracle_v5::verify_magic_state_distill(
        p_in, res.p_acc_r1, res.p_out_r1, res.p_out_r2,
        res.overhead_r1, res.overhead_r2, 1e-12);
    res.p_out_err_vs_oracle = dist_rep.p_out_err;
    res.p_acc_err_vs_oracle = dist_rep.p_acc_err;
    res.oracle_passed = code_rep.passed && dist_rep.passed;
    return res;
}

// ----------------------------------------------------------------------------
// 3. Multi-Round T-Factory OpenMP Parameter-Sweep Benchmark
// ----------------------------------------------------------------------------

struct TFactorySweepResult {
    int grid_points = 0;
    int mc_shots_per_point = 0;
    double max_p_out_err = 0.0;
    double max_p_acc_err = 0.0;
    double max_p_out_r2_err = 0.0;
    uint64_t total_mc_accepted = 0;
    uint64_t total_mc_fails = 0;
    double elapsed_ms = 0.0;
    bool all_passed = false;
};

inline TFactorySweepResult run_tfactory_sweep(
    int grid_points,
    int mc_shots_per_point,
    double p_min,
    double p_max,
    uint64_t seed,
    bool use_omp) {
    TFactorySweepResult out;
    out.grid_points = grid_points;
    out.mc_shots_per_point = mc_shots_per_point;

    const auto rm15 = make_rm15_code();
    const auto spec = build_rm15_projector(rm15);
    const uint16_t m0 = spec.hx_masks[0];
    const uint16_t m1 = spec.hx_masks[1];
    const uint16_t m2 = spec.hx_masks[2];
    const uint16_t m3 = spec.hx_masks[3];
    const uint16_t ml = spec.lx_mask;

    std::vector<double> p_out_errs(grid_points, 0.0);
    std::vector<double> p_acc_errs(grid_points, 0.0);
    std::vector<double> p_r2_errs(grid_points, 0.0);
    std::vector<uint8_t> pt_ok(grid_points, 0);
    std::vector<uint64_t> pt_acc(grid_points, 0);
    std::vector<uint64_t> pt_fail(grid_points, 0);

    const auto t0 = std::chrono::steady_clock::now();

    #pragma omp parallel for schedule(static) if(use_omp)
    for (int idx = 0; idx < grid_points; ++idx) {
        const double frac = (grid_points > 1)
                                ? (static_cast<double>(idx) / (grid_points - 1))
                                : 0.0;
        const double p_in = p_min * std::pow(p_max / p_min, frac);

        double p_acc1 = 0.0, p_out1 = 0.0, p_acc2 = 0.0, p_out2 = 0.0;
        eval_single_round_from_spectrum(spec, p_in, p_acc1, p_out1);
        eval_single_round_from_spectrum(spec, p_out1, p_acc2, p_out2);
        const double oh1 = 15.0 / p_acc1;
        const double oh2 = (15.0 / p_acc1) * (15.0 / p_acc2);

        const auto rep = oracle_v5::verify_magic_state_distill(
            p_in, p_acc1, p_out1, p_out2, oh1, oh2, 1e-12);
        p_out_errs[idx] = rep.p_out_err;
        p_acc_errs[idx] = rep.p_acc_err;
        p_r2_errs[idx] = rep.p_out_r2_err;
        pt_ok[idx] = rep.passed ? 1 : 0;

        // Deterministic Monte Carlo batch at this grid point
        uint64_t rng = seed ^ (static_cast<uint64_t>(idx + 1) * 0x9e3779b97f4a7c15ULL);
        uint64_t acc = 0;
        uint64_t fails = 0;
        for (int s = 0; s < mc_shots_per_point; ++s) {
            uint16_t err = 0;
            for (int q = 0; q < 15; ++q) {
                if (detail::rand_uniform01(rng) < p_in) {
                    err |= static_cast<uint16_t>(1u << q);
                }
            }
            const int syn = __builtin_parity(err & m0) |
                            __builtin_parity(err & m1) |
                            __builtin_parity(err & m2) |
                            __builtin_parity(err & m3);
            if (syn == 0) {
                ++acc;
                if (__builtin_parity(err & ml) != 0) ++fails;
            }
        }
        pt_acc[idx] = acc;
        pt_fail[idx] = fails;
    }

    out.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();

    bool ok = true;
    for (int idx = 0; idx < grid_points; ++idx) {
        out.max_p_out_err = std::max(out.max_p_out_err, p_out_errs[idx]);
        out.max_p_acc_err = std::max(out.max_p_acc_err, p_acc_errs[idx]);
        out.max_p_out_r2_err = std::max(out.max_p_out_r2_err, p_r2_errs[idx]);
        out.total_mc_accepted += pt_acc[idx];
        out.total_mc_fails += pt_fail[idx];
        if (!pt_ok[idx]) ok = false;
    }
    out.all_passed = ok;
    return out;
}

} // namespace ns_quantum::v14

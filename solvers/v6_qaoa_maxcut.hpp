#pragma once
// ============================================================================
// NorthStar-Quantum v2.0.0 — Solver v6: QAOA (p=1,2,3) Max-Cut Optimizer
// ============================================================================
// Exact statevector QAOA simulator & deterministic multi-start + INTERP
// Nelder-Mead / gradient-ascent optimizer for Max-Cut on 10-node Petersen
// and 12-node 3-regular graphs, verified by the frozen v2 oracle.
// ============================================================================

#include "oracle/quantum_v2_oracle.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ns_quantum::v6 {

using oracle_v2::MaxCutGraph;

struct QaoaResult {
    int n_nodes = 0;
    int n_edges = 0;
    int p_layers = 0;
    double expected_cut = 0.0;
    double exact_c_opt = 0.0;
    double approx_ratio = 0.0;
    double norm_error = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
    std::vector<double> gammas;
    std::vector<double> betas;
    std::vector<double> psi_re;
    std::vector<double> psi_im;
};

namespace detail {

inline std::vector<int> precompute_cuts(const MaxCutGraph& g) {
    const size_t dim = size_t{1} << g.n_nodes;
    std::vector<int> cuts(dim, 0);
    for (size_t x = 0; x < dim; ++x) {
        int c = 0;
        for (const auto& [u, v] : g.edges) {
            c += static_cast<int>(((x >> u) ^ (x >> v)) & 1U);
        }
        cuts[x] = c;
    }
    return cuts;
}

// Prepare QAOA state |psi(gamma, beta)> and return exact <psi|H_C|psi>.
// Cost unitary:  U_C(gamma) = exp(-i * gamma * H_C)
// Mixer unitary: U_B(beta)  = exp(-i * beta * sum_q X_q) = prod_q RX(2 * beta)
inline double eval_qaoa(
    int n_nodes,
    const std::vector<int>& cuts,
    const std::vector<double>& params, // [gamma_0..gamma_{p-1}, beta_0..beta_{p-1}]
    std::vector<double>& re,
    std::vector<double>& im) {
    const size_t dim = size_t{1} << n_nodes;
    const int p = static_cast<int>(params.size() / 2);
    const double init_amp = 1.0 / std::sqrt(static_cast<double>(dim));
    re.assign(dim, init_amp);
    im.assign(dim, 0.0);

    // Precompute max cut value for small phase lookup table per layer
    int max_cut = 0;
    for (int c : cuts) {
        if (c > max_cut) max_cut = c;
    }
    std::vector<double> cos_lut(static_cast<size_t>(max_cut + 1));
    std::vector<double> sin_lut(static_cast<size_t>(max_cut + 1));

    for (int l = 0; l < p; ++l) {
        const double gamma = params[static_cast<size_t>(l)];
        const double beta = params[static_cast<size_t>(p + l)];

        // 1. Diagonal cost unitary U_C(gamma) = exp(-i * gamma * cut[x])
        for (int c = 0; c <= max_cut; ++c) {
            const double ang = -gamma * static_cast<double>(c);
            cos_lut[static_cast<size_t>(c)] = std::cos(ang);
            sin_lut[static_cast<size_t>(c)] = std::sin(ang);
        }
        for (size_t x = 0; x < dim; ++x) {
            const int c = cuts[x];
            const double cr = cos_lut[static_cast<size_t>(c)];
            const double si = sin_lut[static_cast<size_t>(c)];
            const double ar = re[x];
            const double ai = im[x];
            re[x] = ar * cr - ai * si;
            im[x] = ar * si + ai * cr;
        }

        // 2. Mixer unitary U_B(beta): RX(2 * beta) on every qubit q
        //    RX(2*beta) = [[cos(beta), -i sin(beta)], [-i sin(beta), cos(beta)]]
        const double cb = std::cos(beta);
        const double sb = std::sin(beta);
        for (int q = 0; q < n_nodes; ++q) {
            const size_t stride = size_t{1} << q;
            const size_t step = stride << 1;
            for (size_t base = 0; base < dim; base += step) {
                for (size_t k = 0; k < stride; ++k) {
                    const size_t i0 = base + k;
                    const size_t i1 = i0 + stride;
                    const double r0 = re[i0], m0 = im[i0];
                    const double r1 = re[i1], m1 = im[i1];
                    // na = cb * a - i * sb * b = (cb*r0 + sb*m1) + i*(cb*m0 - sb*r1)
                    // nb = -i * sb * a + cb * b = (cb*r1 + sb*m0) + i*(cb*m1 - sb*r0)
                    re[i0] = cb * r0 + sb * m1;
                    im[i0] = cb * m0 - sb * r1;
                    re[i1] = cb * r1 + sb * m0;
                    im[i1] = cb * m1 - sb * r0;
                }
            }
        }
    }

    double expected = 0.0;
    for (size_t x = 0; x < dim; ++x) {
        expected += (re[x] * re[x] + im[x] * im[x]) * static_cast<double>(cuts[x]);
    }
    return expected;
}

// Nelder-Mead maximization in D = 2*p dimensions
template <typename Fn>
std::pair<std::vector<double>, double> nelder_mead_maximize(
    Fn&& fn, const std::vector<double>& x0, double step_init, int max_evals) {
    const size_t d = x0.size();
    std::vector<std::vector<double>> simplex(d + 1, x0);
    std::vector<double> fvals(d + 1, 0.0);
    fvals[0] = fn(simplex[0]);
    for (size_t i = 0; i < d; ++i) {
        simplex[i + 1][i] += step_init;
        fvals[i + 1] = fn(simplex[i + 1]);
    }
    int evals = static_cast<int>(d + 1);

    std::vector<size_t> idx(d + 1);
    std::vector<double> centroid(d), xr(d), xe(d), xc(d);

    while (evals < max_evals) {
        std::iota(idx.begin(), idx.end(), 0);
        // Descending order (idx[0] is best, idx[d] is worst)
        std::sort(idx.begin(), idx.end(),
                  [&](size_t a, size_t b) { return fvals[a] > fvals[b]; });

        if (fvals[idx[0]] - fvals[idx[d]] < 1e-9) break;

        std::fill(centroid.begin(), centroid.end(), 0.0);
        for (size_t i = 0; i < d; ++i) {
            for (size_t j = 0; j < d; ++j) {
                centroid[j] += simplex[idx[i]][j];
            }
        }
        for (size_t j = 0; j < d; ++j) centroid[j] /= static_cast<double>(d);

        const auto& x_worst = simplex[idx[d]];
        // Reflection
        for (size_t j = 0; j < d; ++j) xr[j] = centroid[j] + (centroid[j] - x_worst[j]);
        const double fr = fn(xr);
        ++evals;

        if (fr > fvals[idx[0]]) {
            // Expansion
            for (size_t j = 0; j < d; ++j) xe[j] = centroid[j] + 2.0 * (xr[j] - centroid[j]);
            const double fe = fn(xe);
            ++evals;
            if (fe > fr) {
                simplex[idx[d]] = xe;
                fvals[idx[d]] = fe;
            } else {
                simplex[idx[d]] = xr;
                fvals[idx[d]] = fr;
            }
        } else if (fr > fvals[idx[d - 1]]) {
            simplex[idx[d]] = xr;
            fvals[idx[d]] = fr;
        } else {
            // Contraction
            const bool outside = (fr > fvals[idx[d]]);
            for (size_t j = 0; j < d; ++j) {
                xc[j] = outside ? (centroid[j] + 0.5 * (xr[j] - centroid[j]))
                                : (centroid[j] + 0.5 * (x_worst[j] - centroid[j]));
            }
            const double fc = fn(xc);
            ++evals;
            if ((outside && fc >= fr) || (!outside && fc > fvals[idx[d]])) {
                simplex[idx[d]] = xc;
                fvals[idx[d]] = fc;
            } else {
                // Shrink toward best
                const auto& x_best = simplex[idx[0]];
                for (size_t i = 1; i <= d; ++i) {
                    for (size_t j = 0; j < d; ++j) {
                        simplex[idx[i]][j] = x_best[j] + 0.5 * (simplex[idx[i]][j] - x_best[j]);
                    }
                    fvals[idx[i]] = fn(simplex[idx[i]]);
                    ++evals;
                }
            }
        }
    }

    size_t best_i = 0;
    for (size_t i = 1; i <= d; ++i) {
        if (fvals[i] > fvals[best_i]) best_i = i;
    }
    return {simplex[best_i], fvals[best_i]};
}

// Central-difference gradient ascent with Armijo backtracking
template <typename Fn>
std::pair<std::vector<double>, double> grad_ascent_polish(
    Fn&& fn, std::vector<double> x, int max_iters = 25) {
    const size_t d = x.size();
    double fx = fn(x);
    std::vector<double> g(d, 0.0);
    std::vector<double> trial(d, 0.0);
    constexpr double kH = 1e-5;

    for (int it = 0; it < max_iters; ++it) {
        double gnorm2 = 0.0;
        for (size_t j = 0; j < d; ++j) {
            const double orig = x[j];
            x[j] = orig + kH;
            const double fp = fn(x);
            x[j] = orig - kH;
            const double fm = fn(x);
            x[j] = orig;
            g[j] = (fp - fm) / (2.0 * kH);
            gnorm2 += g[j] * g[j];
        }
        if (gnorm2 < 1e-12) break;

        double alpha = 0.2;
        bool improved = false;
        for (int ls = 0; ls < 12; ++ls) {
            for (size_t j = 0; j < d; ++j) trial[j] = x[j] + alpha * g[j];
            const double ft = fn(trial);
            if (ft > fx + 1e-4 * alpha * gnorm2) {
                x = trial;
                fx = ft;
                improved = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!improved) break;
    }
    return {x, fx};
}

// INTERP parameter interpolation from p-1 to p layers (Zhou et al., PRX 2020)
inline std::vector<double> interp_params(const std::vector<double>& prev, int p_new) {
    const int p_old = p_new - 1;
    std::vector<double> next(static_cast<size_t>(2 * p_new), 0.0);
    auto interp_vec = [&](int offset_old, int offset_new) {
        for (int i = 0; i < p_new; ++i) {
            const double frac = static_cast<double>(i) / static_cast<double>(p_old);
            if (i == 0) {
                next[static_cast<size_t>(offset_new + i)] = prev[static_cast<size_t>(offset_old)];
            } else if (i == p_new - 1) {
                next[static_cast<size_t>(offset_new + i)] = prev[static_cast<size_t>(offset_old + p_old - 1)];
            } else {
                next[static_cast<size_t>(offset_new + i)] =
                    frac * prev[static_cast<size_t>(offset_old + i - 1)] +
                    (1.0 - frac) * prev[static_cast<size_t>(offset_old + i)];
            }
        }
    };
    interp_vec(0, 0);
    interp_vec(p_old, p_new);
    return next;
}

} // namespace detail

inline QaoaResult run_qaoa_maxcut(const MaxCutGraph& g, int p_layers) {
    if (p_layers < 1 || p_layers > 5) {
        throw std::invalid_argument("run_qaoa_maxcut: p_layers must be in [1, 5]");
    }
    const auto t0 = std::chrono::steady_clock::now();

    const auto cuts = detail::precompute_cuts(g);
    std::vector<double> scratch_re, scratch_im;
    auto objective = [&](const std::vector<double>& params) {
        return detail::eval_qaoa(g.n_nodes, cuts, params, scratch_re, scratch_im);
    };

    constexpr double kPi = 3.141592653589793238462643383279502884;

    // Layer-by-layer progressive optimization (p = 1 -> 2 -> ... -> p_layers)
    std::vector<double> best_params;
    double best_val = -1.0;

    // Step p = 1: exact coarse grid + Nelder-Mead + gradient polish
    {
        std::vector<std::pair<double, std::vector<double>>> grid_pts;
        constexpr int kGrid = 14;
        for (int ig = 0; ig < kGrid; ++ig) {
            const double gm = (static_cast<double>(ig) + 0.5) * (kPi / static_cast<double>(kGrid));
            for (int ib = 0; ib < kGrid; ++ib) {
                const double bt = (static_cast<double>(ib) + 0.5) * (0.5 * kPi / static_cast<double>(kGrid));
                std::vector<double> pt = {gm, bt};
                grid_pts.emplace_back(objective(pt), pt);
            }
        }
        std::sort(grid_pts.begin(), grid_pts.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t s = 0; s < std::min<size_t>(3, grid_pts.size()); ++s) {
            auto [p_nm, v_nm] = detail::nelder_mead_maximize(objective, grid_pts[s].second, 0.15, 140);
            auto [p_ga, v_ga] = detail::grad_ascent_polish(objective, p_nm, 20);
            if (v_ga > best_val) {
                best_val = v_ga;
                best_params = std::move(p_ga);
            }
        }
    }

    // Progressive INTERP + deterministic multi-starts for p = 2 .. p_layers
    for (int cur_p = 2; cur_p <= p_layers; ++cur_p) {
        std::vector<std::vector<double>> starts;
        starts.push_back(detail::interp_params(best_params, cur_p));

        // Linear adiabatic ramp start 1
        {
            std::vector<double> s(static_cast<size_t>(2 * cur_p));
            for (int l = 0; l < cur_p; ++l) {
                const double f = (static_cast<double>(l) + 0.5) / static_cast<double>(cur_p);
                s[static_cast<size_t>(l)] = 0.20 + 0.70 * f;
                s[static_cast<size_t>(cur_p + l)] = 0.55 * (1.0 - f) + 0.08;
            }
            starts.push_back(std::move(s));
        }
        // Linear adiabatic ramp start 2
        {
            std::vector<double> s(static_cast<size_t>(2 * cur_p));
            for (int l = 0; l < cur_p; ++l) {
                const double f = (static_cast<double>(l) + 0.5) / static_cast<double>(cur_p);
                s[static_cast<size_t>(l)] = 0.35 + 0.50 * f;
                s[static_cast<size_t>(cur_p + l)] = 0.42 * (1.0 - f) + 0.12;
            }
            starts.push_back(std::move(s));
        }

        std::vector<double> cur_best_p;
        double cur_best_v = -1.0;
        for (const auto& st : starts) {
            auto [p_nm, v_nm] = detail::nelder_mead_maximize(objective, st, 0.18, 260);
            auto [p_ga, v_ga] = detail::grad_ascent_polish(objective, p_nm, 25);
            if (v_ga > cur_best_v) {
                cur_best_v = v_ga;
                cur_best_p = std::move(p_ga);
            }
        }
        best_params = std::move(cur_best_p);
        best_val = cur_best_v;
    }

    // Final evaluation and frozen v2 oracle verification
    QaoaResult out;
    out.n_nodes = g.n_nodes;
    out.n_edges = static_cast<int>(g.edges.size());
    out.p_layers = p_layers;
    out.gammas.assign(best_params.begin(), best_params.begin() + p_layers);
    out.betas.assign(best_params.begin() + p_layers, best_params.end());
    out.expected_cut = detail::eval_qaoa(g.n_nodes, cuts, best_params, out.psi_re, out.psi_im);

    const auto t1 = std::chrono::steady_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto vr = oracle_v2::verify_qaoa_maxcut(
        g, out.psi_re.data(), out.psi_im.data(), out.expected_cut, 0.0);
    out.exact_c_opt = vr.exact_c_opt;
    out.approx_ratio = vr.approx_ratio;
    out.norm_error = vr.norm_error;
    out.oracle_passed = vr.passed;
    return out;
}

} // namespace ns_quantum::v6

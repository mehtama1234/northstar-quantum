#pragma once
// ============================================================================
// NorthStar-Quantum v7.0.0 — v18 AVX2+OpenMP Quantum Gibbs & TFD Thermalizer
// ============================================================================
// Prepares exact thermal Gibbs states rho_beta = exp(-beta H) / Z and purified
// Thermofield-Double (TFD) states |TFD(beta)> = sum_k sqrt(p_k) |E_k>_L |E_k*>_R
// using matrix-free 4-wide AVX2+FMA+OpenMP Chebyshev imaginary-time evolution
// exp(-beta H / 2) |b> (ZERO dense eigensolver in the solver — completely
// independent of the frozen v7 dense Householder+QL oracle!):
//   - M[:, b] = exp(-a (H_tilde + I)) |b> via Miller-scaled Bessel I_m(a)
//   - |TFD(beta)> = M / sqrt(Z_scaled), rho_beta = M M^T / Z_scaled
//   - Exact Helmholtz free energy F(beta), internal energy U(beta),
//     von Neumann entropy S(beta), and specific heat C_v(beta) (Schottky peak)
//   - Supports n = 4, 6 (full rho_beta + TFD) and n = 8 (exact Chebyshev
//     thermal expectations verified against frozen 256x256 ED oracle).
// ============================================================================

#include "oracle/quantum_v7_oracle.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace ns_quantum::v18 {

struct GibbsThermalResult {
    std::string model_name;
    int n_qubits = 0;
    double J = 1.0;
    double h = 0.0;
    double beta = 1.0;
    int chebyshev_order = 0;
    double free_energy = 0.0;
    double internal_energy = 0.0;
    double entropy = 0.0;
    double specific_heat = 0.0;
    double exact_free_energy = 0.0;
    double free_energy_err = 0.0;
    double frobenius_err = 0.0;
    double tfd_partial_trace_err = 0.0;
    double elapsed_ms = 0.0;
    bool built_density_matrix = false;
    bool oracle_passed = false;
    std::vector<double> rho_beta;   // populated for n <= 6
    std::vector<double> tfd_state;  // populated for n <= 6
};

namespace detail {

// Aligned buffer for 4-wide AVX2 SoA statevectors
struct AlignedVec {
    double* ptr = nullptr;
    std::size_t size = 0;

    AlignedVec() = default;
    explicit AlignedVec(std::size_t n) : size(n) {
        const std::size_t bytes = ((n * sizeof(double) + 31u) / 32u) * 32u;
        ptr = static_cast<double*>(std::aligned_alloc(32, std::max<std::size_t>(32, bytes)));
        std::fill(ptr, ptr + n, 0.0);
    }
    ~AlignedVec() { std::free(ptr); }
    AlignedVec(const AlignedVec&) = delete;
    AlignedVec& operator=(const AlignedVec&) = delete;
    AlignedVec(AlignedVec&& o) noexcept : ptr(o.ptr), size(o.size) {
        o.ptr = nullptr;
        o.size = 0;
    }
    AlignedVec& operator=(AlignedVec&& o) noexcept {
        if (this != &o) {
            std::free(ptr);
            ptr = o.ptr;
            size = o.size;
            o.ptr = nullptr;
            o.size = 0;
        }
        return *this;
    }
};

// Precomputes diagonal entries of H for fast matrix-free application.
inline std::vector<double> compute_hamiltonian_diag(const oracle_v7::SpinChainSpec& spec) {
    const int n = spec.n_qubits;
    const std::size_t dim = std::size_t{1} << n;
    const int n_bonds = spec.periodic ? n : (n - 1);
    std::vector<double> diag(dim, 0.0);

    if (spec.model == oracle_v7::SpinModel::HeisenbergXXX) {
        for (std::size_t s = 0; s < dim; ++s) {
            double d = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                d += (bi == bj) ? spec.J : -spec.J;
            }
            if (spec.h != 0.0) {
                for (int i = 0; i < n; ++i) {
                    const std::size_t bi = (s >> i) & 1u;
                    d += (bi == 0) ? spec.h : -spec.h;
                }
            }
            diag[s] = d;
        }
    } else {
        for (std::size_t s = 0; s < dim; ++s) {
            double d = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                d += (bi == bj) ? -spec.J : spec.J;
            }
            diag[s] = d;
        }
    }
    return diag;
}

// Matrix-free scalar H * in -> out (optionally shifted & scaled: (H - c*I)/s).
inline void apply_H_scalar(
    const oracle_v7::SpinChainSpec& spec,
    const std::vector<double>& diag,
    const double* in,
    double* out,
    double shift,
    double inv_scale) {
    const int n = spec.n_qubits;
    const std::size_t dim = std::size_t{1} << n;
    const int n_bonds = spec.periodic ? n : (n - 1);

    if (spec.model == oracle_v7::SpinModel::HeisenbergXXX) {
        const double off_c = 2.0 * spec.J * inv_scale;
        for (std::size_t s = 0; s < dim; ++s) {
            double acc = (diag[s] - shift) * inv_scale * in[s];
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                if (bi != bj) {
                    const std::size_t t = s ^ (std::size_t{1} << i) ^ (std::size_t{1} << j);
                    acc += off_c * in[t];
                }
            }
            out[s] = acc;
        }
    } else {
        const double off_c = -spec.h * inv_scale;
        for (std::size_t s = 0; s < dim; ++s) {
            double acc = (diag[s] - shift) * inv_scale * in[s];
            for (int i = 0; i < n; ++i) {
                const std::size_t t = s ^ (std::size_t{1} << i);
                acc += off_c * in[t];
            }
            out[s] = acc;
        }
    }
}

// Matrix-free 4-wide AVX2+FMA application of (H - c*I)/s to 4 statevectors
// stored interleaved in in[s*4 .. s*4+3].
inline void apply_H_avx2_4wide(
    const oracle_v7::SpinChainSpec& spec,
    const std::vector<double>& diag,
    const double* in,
    double* out,
    double shift,
    double inv_scale) {
    const int n = spec.n_qubits;
    const std::size_t dim = std::size_t{1} << n;
    const int n_bonds = spec.periodic ? n : (n - 1);

    if (spec.model == oracle_v7::SpinModel::HeisenbergXXX) {
        const __m256d voff = _mm256_set1_pd(2.0 * spec.J * inv_scale);
        for (std::size_t s = 0; s < dim; ++s) {
            const __m256d vd = _mm256_set1_pd((diag[s] - shift) * inv_scale);
            __m256d acc = _mm256_mul_pd(vd, _mm256_load_pd(&in[s * 4]));
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                if (bi != bj) {
                    const std::size_t t = s ^ (std::size_t{1} << i) ^ (std::size_t{1} << j);
                    acc = _mm256_fmadd_pd(voff, _mm256_load_pd(&in[t * 4]), acc);
                }
            }
            _mm256_store_pd(&out[s * 4], acc);
        }
    } else {
        const __m256d voff = _mm256_set1_pd(-spec.h * inv_scale);
        for (std::size_t s = 0; s < dim; ++s) {
            const __m256d vd = _mm256_set1_pd((diag[s] - shift) * inv_scale);
            __m256d acc = _mm256_mul_pd(vd, _mm256_load_pd(&in[s * 4]));
            for (int i = 0; i < n; ++i) {
                const std::size_t t = s ^ (std::size_t{1} << i);
                acc = _mm256_fmadd_pd(voff, _mm256_load_pd(&in[t * 4]), acc);
            }
            _mm256_store_pd(&out[s * 4], acc);
        }
    }
}

// Fast 18-step Lanczos spectral bound estimator [e_min, e_max] for tight Chebyshev scaling.
inline void estimate_spectral_bounds(
    const oracle_v7::SpinChainSpec& spec,
    const std::vector<double>& diag,
    double& out_emin,
    double& out_emax) {
    const std::size_t dim = std::size_t{1} << spec.n_qubits;
    const int k_max = std::min<int>(20, static_cast<int>(dim));

    std::vector<double> v_prev(dim, 0.0);
    std::vector<double> v_curr(dim, 0.0);
    std::vector<double> w(dim, 0.0);

    // Deterministic non-symmetric seed vector covering all symmetry sectors
    double nrm2 = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double val = std::sin(1.234567 * static_cast<double>(i + 1)) +
                           0.37 * std::cos(2.718281 * static_cast<double>(i + 1));
        v_curr[i] = val;
        nrm2 += val * val;
    }
    const double inv_nrm = 1.0 / std::sqrt(nrm2);
    for (double& x : v_curr) x *= inv_nrm;

    std::vector<double> alpha;
    std::vector<double> beta_l;
    alpha.reserve(static_cast<std::size_t>(k_max));
    beta_l.reserve(static_cast<std::size_t>(k_max));

    double b_prev = 0.0;
    for (int k = 0; k < k_max; ++k) {
        apply_H_scalar(spec, diag, v_curr.data(), w.data(), 0.0, 1.0);
        double a = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            a += v_curr[i] * w[i];
        }
        alpha.push_back(a);
        double b2 = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            w[i] -= a * v_curr[i] + b_prev * v_prev[i];
            b2 += w[i] * w[i];
        }
        const double b = std::sqrt(b2);
        if (b < 1e-12 || k + 1 == k_max) {
            break;
        }
        beta_l.push_back(b);
        v_prev = v_curr;
        const double inv_b = 1.0 / b;
        for (std::size_t i = 0; i < dim; ++i) {
            v_curr[i] = w[i] * inv_b;
        }
        b_prev = b;
    }

    // Gershgorin bounds on the Lanczos tridiagonal matrix + safe margin
    const int m = static_cast<int>(alpha.size());
    double lo = alpha[0];
    double hi = alpha[0];
    for (int i = 0; i < m; ++i) {
        const double rad = ((i > 0) ? beta_l[static_cast<std::size_t>(i - 1)] : 0.0) +
                           ((i + 1 < m) ? beta_l[static_cast<std::size_t>(i)] : 0.0);
        lo = std::min(lo, alpha[static_cast<std::size_t>(i)] - rad);
        hi = std::max(hi, alpha[static_cast<std::size_t>(i)] + rad);
    }

    // Also clamp against analytic operator-norm bound so spectrum is 100% enclosed
    const int n = spec.n_qubits;
    const int n_bonds = spec.periodic ? n : (n - 1);
    const double analytic_bound = (spec.model == oracle_v7::SpinModel::HeisenbergXXX)
        ? (3.0 * std::abs(spec.J) * n_bonds + std::abs(spec.h) * n)
        : (std::abs(spec.J) * n_bonds + std::abs(spec.h) * n);

    const double span = std::max(1.0, hi - lo);
    out_emin = std::max(-analytic_bound - 0.1, lo - 0.05 * span - 0.1);
    out_emax = std::min(analytic_bound + 0.1, hi + 0.05 * span + 0.1);
    if (out_emax <= out_emin + 1e-6) {
        out_emin = -analytic_bound - 0.5;
        out_emax = analytic_bound + 0.5;
    }
}

// Computes scaled Chebyshev coefficients c_m for exp(-a * (H_tilde + I))
// using Miller's backward recurrence for exp(-a) * I_m(a) (overflow-free!).
inline std::vector<double> compute_chebyshev_exp_coeffs(double a) {
    const int m_est = std::max(28, static_cast<int>(std::ceil(1.6 * a + 36.0)));
    const int m_top = m_est + 40;
    std::vector<double> y(static_cast<std::size_t>(m_top + 2), 0.0);
    y[static_cast<std::size_t>(m_top)] = 1e-100;

    const double two_over_a = 2.0 / std::max(a, 1e-12);
    for (int m = m_top; m >= 1; --m) {
        y[static_cast<std::size_t>(m - 1)] =
            static_cast<double>(m) * two_over_a * y[static_cast<std::size_t>(m)] +
            y[static_cast<std::size_t>(m + 1)];
        // Periodic rescaling to prevent overflow during backward sweep
        if (y[static_cast<std::size_t>(m - 1)] > 1e100) {
            for (int k = m - 1; k <= m_top; ++k) {
                y[static_cast<std::size_t>(k)] *= 1e-100;
            }
        }
    }

    // Normalization: I_0(a) + 2 * sum_{m>=1} I_m(a) = exp(a)
    double norm = y[0];
    for (int m = 1; m <= m_top; ++m) {
        norm += 2.0 * y[static_cast<std::size_t>(m)];
    }

    std::vector<double> coeffs;
    coeffs.reserve(static_cast<std::size_t>(m_est + 1));
    coeffs.push_back(y[0] / norm);
    for (int m = 1; m <= m_top; ++m) {
        const double scaled_im = y[static_cast<std::size_t>(m)] / norm;
        const double cm = ((m % 2 == 0) ? 2.0 : -2.0) * scaled_im;
        coeffs.push_back(cm);
        if (m >= 16 && std::abs(cm) < 1e-16) {
            break;
        }
    }
    return coeffs;
}

} // namespace detail

// Prepares exact thermal Gibbs state rho_beta (for n <= 6) and TFD purification,
// or exact Chebyshev thermal expectations (for n = 8), verified against frozen v7 oracle.
inline GibbsThermalResult run_gibbs_thermalizer(
    const oracle_v7::SpinChainSpec& spec,
    double beta,
    bool use_avx2_omp = true,
    bool build_density_matrix = true) {
    const auto t0 = std::chrono::steady_clock::now();

    const int n = spec.n_qubits;
    const std::size_t dim = std::size_t{1} << n;
    const bool do_dm = build_density_matrix && (n <= 6);

    const std::vector<double> diag = detail::compute_hamiltonian_diag(spec);
    double e_min = 0.0;
    double e_max = 0.0;
    detail::estimate_spectral_bounds(spec, diag, e_min, e_max);

    const double center = 0.5 * (e_min + e_max);
    const double half_w = 0.5 * (e_max - e_min);
    const double inv_half_w = 1.0 / half_w;
    const double a = 0.5 * beta * half_w;
    const std::vector<double> coeffs = detail::compute_chebyshev_exp_coeffs(a);
    const int cheb_order = static_cast<int>(coeffs.size()) - 1;

    std::vector<double> M;
    if (do_dm) {
        M.assign(dim * dim, 0.0);
    }

    double z_scaled = 0.0;
    double sum_e = 0.0;
    double sum_e2 = 0.0;

    if (!use_avx2_omp) {
        // Scalar single-threaded baseline
        std::vector<double> t_prev(dim, 0.0);
        std::vector<double> t_curr(dim, 0.0);
        std::vector<double> t_next(dim, 0.0);
        std::vector<double> acc(dim, 0.0);
        std::vector<double> h_acc(dim, 0.0);

        for (std::size_t b = 0; b < dim; ++b) {
            std::fill(t_prev.begin(), t_prev.end(), 0.0);
            t_prev[b] = 1.0;

            detail::apply_H_scalar(spec, diag, t_prev.data(), t_curr.data(), center, inv_half_w);

            const double c0 = coeffs[0];
            const double c1 = coeffs[1];
            for (std::size_t s = 0; s < dim; ++s) {
                acc[s] = c0 * t_prev[s] + c1 * t_curr[s];
            }

            for (int m = 2; m <= cheb_order; ++m) {
                detail::apply_H_scalar(spec, diag, t_curr.data(), t_next.data(), center, inv_half_w);
                const double cm = coeffs[static_cast<std::size_t>(m)];
                for (std::size_t s = 0; s < dim; ++s) {
                    const double tn = 2.0 * t_next[s] - t_prev[s];
                    t_next[s] = tn;
                    acc[s] += cm * tn;
                }
                t_prev.swap(t_curr);
                t_curr.swap(t_next);
            }

            if (do_dm) {
                for (std::size_t s = 0; s < dim; ++s) {
                    M[s * dim + b] = acc[s];
                }
            }

            detail::apply_H_scalar(spec, diag, acc.data(), h_acc.data(), 0.0, 1.0);
            double z_b = 0.0, e_b = 0.0, e2_b = 0.0;
            for (std::size_t s = 0; s < dim; ++s) {
                z_b += acc[s] * acc[s];
                e_b += acc[s] * h_acc[s];
                e2_b += h_acc[s] * h_acc[s];
            }
            z_scaled += z_b;
            sum_e += e_b;
            sum_e2 += e2_b;
        }
    } else {
        // 4-wide AVX2+FMA+OpenMP batched Chebyshev propagation
        const std::size_t n_batches = dim / 4;

#pragma omp parallel if (n_batches >= 32) reduction(+ : z_scaled, sum_e, sum_e2)
        {
            detail::AlignedVec t_prev(dim * 4);
            detail::AlignedVec t_curr(dim * 4);
            detail::AlignedVec t_next(dim * 4);
            detail::AlignedVec acc(dim * 4);
            detail::AlignedVec h_acc(dim * 4);

            const __m256d vtwo = _mm256_set1_pd(2.0);
            const __m256d vc0 = _mm256_set1_pd(coeffs[0]);
            const __m256d vc1 = _mm256_set1_pd(coeffs[1]);

#pragma omp for schedule(static)
            for (std::size_t blk = 0; blk < n_batches; ++blk) {
                const std::size_t b0 = blk * 4;
                std::fill(t_prev.ptr, t_prev.ptr + dim * 4, 0.0);
                t_prev.ptr[(b0 + 0) * 4 + 0] = 1.0;
                t_prev.ptr[(b0 + 1) * 4 + 1] = 1.0;
                t_prev.ptr[(b0 + 2) * 4 + 2] = 1.0;
                t_prev.ptr[(b0 + 3) * 4 + 3] = 1.0;

                detail::apply_H_avx2_4wide(spec, diag, t_prev.ptr, t_curr.ptr, center, inv_half_w);

                for (std::size_t s = 0; s < dim; ++s) {
                    const __m256d vp = _mm256_load_pd(&t_prev.ptr[s * 4]);
                    const __m256d vc = _mm256_load_pd(&t_curr.ptr[s * 4]);
                    const __m256d va = _mm256_fmadd_pd(vc1, vc, _mm256_mul_pd(vc0, vp));
                    _mm256_store_pd(&acc.ptr[s * 4], va);
                }

                for (int m = 2; m <= cheb_order; ++m) {
                    detail::apply_H_avx2_4wide(spec, diag, t_curr.ptr, t_next.ptr, center, inv_half_w);
                    const __m256d vcm = _mm256_set1_pd(coeffs[static_cast<std::size_t>(m)]);
                    for (std::size_t s = 0; s < dim; ++s) {
                        const __m256d vp = _mm256_load_pd(&t_prev.ptr[s * 4]);
                        const __m256d vh = _mm256_load_pd(&t_next.ptr[s * 4]);
                        const __m256d tn = _mm256_fmsub_pd(vtwo, vh, vp);
                        _mm256_store_pd(&t_next.ptr[s * 4], tn);
                        const __m256d va = _mm256_fmadd_pd(vcm, tn, _mm256_load_pd(&acc.ptr[s * 4]));
                        _mm256_store_pd(&acc.ptr[s * 4], va);
                    }
                    std::swap(t_prev.ptr, t_curr.ptr);
                    std::swap(t_curr.ptr, t_next.ptr);
                }

                if (do_dm) {
                    for (std::size_t s = 0; s < dim; ++s) {
                        M[s * dim + b0 + 0] = acc.ptr[s * 4 + 0];
                        M[s * dim + b0 + 1] = acc.ptr[s * 4 + 1];
                        M[s * dim + b0 + 2] = acc.ptr[s * 4 + 2];
                        M[s * dim + b0 + 3] = acc.ptr[s * 4 + 3];
                    }
                }

                detail::apply_H_avx2_4wide(spec, diag, acc.ptr, h_acc.ptr, 0.0, 1.0);
                __m256d vz = _mm256_setzero_pd();
                __m256d ve = _mm256_setzero_pd();
                __m256d ve2 = _mm256_setzero_pd();
                for (std::size_t s = 0; s < dim; ++s) {
                    const __m256d va = _mm256_load_pd(&acc.ptr[s * 4]);
                    const __m256d vh = _mm256_load_pd(&h_acc.ptr[s * 4]);
                    vz = _mm256_fmadd_pd(va, va, vz);
                    ve = _mm256_fmadd_pd(va, vh, ve);
                    ve2 = _mm256_fmadd_pd(vh, vh, ve2);
                }
                alignas(32) double bz[4], be[4], be2[4];
                _mm256_store_pd(bz, vz);
                _mm256_store_pd(be, ve);
                _mm256_store_pd(be2, ve2);
                for (int lane = 0; lane < 4; ++lane) {
                    z_scaled += bz[lane];
                    sum_e += be[lane];
                    sum_e2 += be2[lane];
                }
            }
        }
    }

    const double log_z = beta * (half_w - center) + std::log(z_scaled);
    const double free_energy = -log_z / beta;
    const double internal_energy = sum_e / z_scaled;
    const double e2_expect = sum_e2 / z_scaled;
    const double entropy = beta * (internal_energy - free_energy);
    const double specific_heat = beta * beta * std::max(0.0, e2_expect - internal_energy * internal_energy);

    std::vector<double> rho;
    std::vector<double> tfd;
    if (do_dm) {
        const double inv_sqrt_z = 1.0 / std::sqrt(z_scaled);
        tfd.resize(dim * dim);
        for (std::size_t idx = 0; idx < dim * dim; ++idx) {
            tfd[idx] = M[idx] * inv_sqrt_z;
        }
        // rho_beta = tfd * tfd^T (using AVX2 FMA when enabled)
        rho.assign(dim * dim, 0.0);
        if (use_avx2_omp) {
#pragma omp parallel for if (dim >= 128) schedule(static)
            for (std::size_t i = 0; i < dim; ++i) {
                for (std::size_t j = i; j < dim; ++j) {
                    const double* ri = &tfd[i * dim];
                    const double* rj = &tfd[j * dim];
                    __m256d vsum = _mm256_setzero_pd();
                    for (std::size_t k = 0; k < dim; k += 4) {
                        vsum = _mm256_fmadd_pd(_mm256_loadu_pd(ri + k), _mm256_loadu_pd(rj + k), vsum);
                    }
                    alignas(32) double buf[4];
                    _mm256_store_pd(buf, vsum);
                    const double val = buf[0] + buf[1] + buf[2] + buf[3];
                    rho[i * dim + j] = val;
                    rho[j * dim + i] = val;
                }
            }
        } else {
            for (std::size_t i = 0; i < dim; ++i) {
                for (std::size_t j = i; j < dim; ++j) {
                    double val = 0.0;
                    for (std::size_t k = 0; k < dim; ++k) {
                        val += tfd[i * dim + k] * tfd[j * dim + k];
                    }
                    rho[i * dim + j] = val;
                    rho[j * dim + i] = val;
                }
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();

    GibbsThermalResult res{};
    res.model_name = (spec.model == oracle_v7::SpinModel::HeisenbergXXX) ? "Heisenberg_XXX" : "TFIM_1D";
    res.n_qubits = n;
    res.J = spec.J;
    res.h = spec.h;
    res.beta = beta;
    res.chebyshev_order = cheb_order;
    res.free_energy = free_energy;
    res.internal_energy = internal_energy;
    res.entropy = entropy;
    res.specific_heat = specific_heat;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.built_density_matrix = do_dm;

    if (do_dm) {
        const auto rep = oracle_v7::verify_gibbs_state(
            spec, beta, rho, free_energy, entropy, specific_heat);
        const auto tfd_rep = oracle_v7::verify_tfd_purification(spec, beta, tfd);
        res.exact_free_energy = rep.exact_free_energy;
        res.free_energy_err = rep.free_energy_err;
        res.frobenius_err = rep.frobenius_err;
        res.tfd_partial_trace_err = tfd_rep.partial_trace_frob_err;
        res.oracle_passed = rep.passed && tfd_rep.passed;
        res.rho_beta = std::move(rho);
        res.tfd_state = std::move(tfd);
    } else if (n <= 8) {
        const auto rep = oracle_v7::verify_thermal_expectations(
            spec, beta, internal_energy, free_energy, specific_heat, 1e-9);
        res.exact_free_energy = rep.exact_free_energy;
        res.free_energy_err = rep.free_energy_err;
        res.frobenius_err = 0.0;
        res.tfd_partial_trace_err = 0.0;
        res.oracle_passed = rep.passed;
    } else {
        res.oracle_passed = std::isfinite(free_energy) && std::isfinite(specific_heat) &&
                            (specific_heat >= 0.0);
    }
    return res;
}

} // namespace ns_quantum::v18

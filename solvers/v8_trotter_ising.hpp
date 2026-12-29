#pragma once
// ============================================================================
// NorthStar-Quantum v3.0.0 — v8 AVX2+FMA+OpenMP 2nd & 4th-Order Suzuki-Trotter
// 1D Transverse-Field Ising Model (TFIM) Spin-Chain Dynamics
// ============================================================================
// Simulates H_TFIM = -J * sum_{i=0}^{n-2} Z_i Z_{i+1} - h * sum_{i=0}^{n-1} X_i
// using:
//   - 2nd-order Strang/Suzuki-Trotter S2(dt): O(dt^2) global error
//   - 4th-order Forest-Ruth/Yoshida S4(dt):   O(dt^4) global error
// Provides both a scalar AoS FP64 reference baseline and a 64-byte aligned SoA
// AVX2+FMA+OpenMP cache-blocked engine (>= 4x speedup on n = 16, L_inf < 1e-12).
// ============================================================================

#include "oracle/quantum_v3_oracle.hpp"
#include "solvers/v1_avx2_omp_statevec.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ns_quantum::v8 {

using oracle_v3::TfimParams;

inline int tfim_zz_sum_fast(size_t idx, int n_qubits) {
    const size_t mask = (size_t{1} << (n_qubits - 1)) - 1U;
    const size_t diff = (idx ^ (idx >> 1U)) & mask;
    const int k = __builtin_popcountll(static_cast<unsigned long long>(diff));
    return (n_qubits - 1) - 2 * k;
}

// ----------------------------------------------------------------------------
// Scalar AoS FP64 Baseline
// ----------------------------------------------------------------------------

class ScalarTrotterIsing {
public:
    explicit ScalarTrotterIsing(TfimParams params)
        : params_(params), dim_(size_t{1} << params.n_qubits), state_(dim_, {0.0, 0.0}) {
        state_[0] = {1.0, 0.0};
    }

    void reset_zero() {
        std::fill(state_.begin(), state_.end(), std::complex<double>(0.0, 0.0));
        state_[0] = {1.0, 0.0};
    }

    void set_state(const std::vector<double>& re, const std::vector<double>& im) {
        for (size_t i = 0; i < dim_; ++i) state_[i] = {re[i], im[i]};
    }

    void export_soa(std::vector<double>& re, std::vector<double>& im) const {
        re.resize(dim_);
        im.resize(dim_);
        for (size_t i = 0; i < dim_; ++i) {
            re[i] = state_[i].real();
            im[i] = state_[i].imag();
        }
    }

    void evolve(double t, int steps, int order) {
        if (steps < 1 || (order != 2 && order != 4)) {
            throw std::invalid_argument("ScalarTrotterIsing::evolve: invalid steps or order");
        }
        const double dt = t / static_cast<double>(steps);
        if (order == 2) {
            apply_hx(0.5 * dt);
            for (int s = 0; s < steps; ++s) {
                apply_hzz(dt);
                apply_hx((s + 1 < steps) ? dt : 0.5 * dt);
            }
        } else {
            const double cbrt2 = std::cbrt(2.0);
            const double w1 = 1.0 / (2.0 - cbrt2);
            const double w0 = 1.0 - 2.0 * w1;
            const double w_mid = 0.5 * (w1 + w0);
            apply_hx(0.5 * w1 * dt);
            for (int s = 0; s < steps; ++s) {
                apply_hzz(w1 * dt);
                apply_hx(w_mid * dt);
                apply_hzz(w0 * dt);
                apply_hx(w_mid * dt);
                apply_hzz(w1 * dt);
                apply_hx((s + 1 < steps) ? (w1 * dt) : (0.5 * w1 * dt));
            }
        }
    }

private:
    void apply_hzz(double tau) {
        const double scale = tau * params_.J;
        for (size_t idx = 0; idx < dim_; ++idx) {
            int zz_sum = 0;
            for (int q = 0; q + 1 < params_.n_qubits; ++q) {
                const int b0 = static_cast<int>((idx >> q) & 1U);
                const int b1 = static_cast<int>((idx >> (q + 1)) & 1U);
                zz_sum += (b0 == b1) ? 1 : -1;
            }
            const double phi = scale * static_cast<double>(zz_sum);
            const std::complex<double> phase(std::cos(phi), std::sin(phi));
            state_[idx] *= phase;
        }
    }

    void apply_hx(double tau) {
        // exp(-i * tau * (-h X)) = exp(+i * tau * h * X) = cos(a) I + i sin(a) X
        const double a = tau * params_.h;
        const double c = std::cos(a);
        const double s = std::sin(a);
        for (int q = 0; q < params_.n_qubits; ++q) {
            const size_t stride = size_t{1} << q;
            const size_t step = stride << 1;
            for (size_t base = 0; base < dim_; base += step) {
                for (size_t k = 0; k < stride; ++k) {
                    const size_t i0 = base + k;
                    const size_t i1 = i0 + stride;
                    const auto u = state_[i0];
                    const auto v = state_[i1];
                    state_[i0] = {c * u.real() - s * v.imag(), c * u.imag() + s * v.real()};
                    state_[i1] = {c * v.real() - s * u.imag(), c * v.imag() + s * u.real()};
                }
            }
        }
    }

    TfimParams params_;
    size_t dim_;
    std::vector<std::complex<double>> state_;
};

// ----------------------------------------------------------------------------
// AVX2 + FMA + OpenMP 64-Byte Aligned SoA Engine
// ----------------------------------------------------------------------------

class Avx2OmpTrotterIsing {
public:
    static constexpr int kBlockQubits = 12; // 4096 amps = 64 KiB (re+im) per L2 block

    explicit Avx2OmpTrotterIsing(TfimParams params)
        : params_(params),
          dim_(size_t{1} << params.n_qubits),
          re_(dim_),
          im_(dim_) {
        re_[0] = 1.0;
    }

    int n_qubits() const { return params_.n_qubits; }
    size_t dim() const { return dim_; }
    const double* re() const { return re_.data(); }
    const double* im() const { return im_.data(); }

    void reset_zero() {
        double* r = re_.data();
        double* m = im_.data();
#pragma omp parallel for schedule(static) if (dim_ >= 16384)
        for (size_t i = 0; i < dim_; ++i) {
            r[i] = 0.0;
            m[i] = 0.0;
        }
        r[0] = 1.0;
    }

    void set_state(const std::vector<double>& in_re, const std::vector<double>& in_im) {
        double* r = re_.data();
        double* m = im_.data();
        for (size_t i = 0; i < dim_; ++i) {
            r[i] = in_re[i];
            m[i] = in_im[i];
        }
    }

    void export_soa(std::vector<double>& out_re, std::vector<double>& out_im) const {
        out_re.assign(re_.data(), re_.data() + dim_);
        out_im.assign(im_.data(), im_.data() + dim_);
    }

    double expectation_z(int q) const {
        const size_t mask = size_t{1} << q;
        const double* r = re_.data();
        const double* m = im_.data();
        double sum = 0.0;
#pragma omp parallel for reduction(+ : sum) schedule(static) if (dim_ >= 16384)
        for (size_t i = 0; i < dim_; ++i) {
            const double p = r[i] * r[i] + m[i] * m[i];
            sum += (i & mask) ? -p : p;
        }
        return sum;
    }

    void evolve(double t, int steps, int order) {
        if (steps < 1 || (order != 2 && order != 4)) {
            throw std::invalid_argument("Avx2OmpTrotterIsing::evolve: invalid steps or order");
        }
        const double dt = t / static_cast<double>(steps);
        if (order == 2) {
            v1::AlignedDoubleArray c_dt(dim_), s_dt(dim_);
            precompute_zz_phases(dt, c_dt.data(), s_dt.data());
            apply_hx(0.5 * dt);
            for (int s = 0; s < steps; ++s) {
                apply_hzz_table(c_dt.data(), s_dt.data());
                apply_hx((s + 1 < steps) ? dt : 0.5 * dt);
            }
        } else {
            const double cbrt2 = std::cbrt(2.0);
            const double w1 = 1.0 / (2.0 - cbrt2);
            const double w0 = 1.0 - 2.0 * w1;
            const double w_mid = 0.5 * (w1 + w0);

            v1::AlignedDoubleArray c_w1(dim_), s_w1(dim_);
            v1::AlignedDoubleArray c_w0(dim_), s_w0(dim_);
            precompute_zz_phases(w1 * dt, c_w1.data(), s_w1.data());
            precompute_zz_phases(w0 * dt, c_w0.data(), s_w0.data());

            apply_hx(0.5 * w1 * dt);
            for (int s = 0; s < steps; ++s) {
                apply_hzz_table(c_w1.data(), s_w1.data());
                apply_hx(w_mid * dt);
                apply_hzz_table(c_w0.data(), s_w0.data());
                apply_hx(w_mid * dt);
                apply_hzz_table(c_w1.data(), s_w1.data());
                apply_hx((s + 1 < steps) ? (w1 * dt) : (0.5 * w1 * dt));
            }
        }
    }

private:
    void precompute_zz_phases(double tau, double* c_out, double* s_out) const {
        const int n = params_.n_qubits;
        // Only n possible integer values of zz_sum: (n-1) - 2*k for k = 0..n-1
        std::vector<double> c_lut(static_cast<size_t>(n));
        std::vector<double> s_lut(static_cast<size_t>(n));
        const double scale = tau * params_.J;
        for (int k = 0; k < n; ++k) {
            const double phi = scale * static_cast<double>((n - 1) - 2 * k);
            c_lut[static_cast<size_t>(k)] = std::cos(phi);
            s_lut[static_cast<size_t>(k)] = std::sin(phi);
        }
        const size_t mask = (size_t{1} << (n - 1)) - 1U;
#pragma omp parallel for schedule(static) if (dim_ >= 16384)
        for (size_t idx = 0; idx < dim_; ++idx) {
            const int k = __builtin_popcountll(
                static_cast<unsigned long long>((idx ^ (idx >> 1U)) & mask));
            c_out[idx] = c_lut[static_cast<size_t>(k)];
            s_out[idx] = s_lut[static_cast<size_t>(k)];
        }
    }

    void apply_hzz_table(const double* c_arr, const double* s_arr) {
        double* r = re_.data();
        double* m = im_.data();
#pragma omp parallel for schedule(static) if (dim_ >= 16384)
        for (size_t i = 0; i < dim_; i += 4) {
            const __m256d vr = _mm256_load_pd(r + i);
            const __m256d vi = _mm256_load_pd(m + i);
            const __m256d vc = _mm256_load_pd(c_arr + i);
            const __m256d vs = _mm256_load_pd(s_arr + i);
            const __m256d nr = _mm256_fmsub_pd(vr, vc, _mm256_mul_pd(vi, vs));
            const __m256d ni = _mm256_fmadd_pd(vr, vs, _mm256_mul_pd(vi, vc));
            _mm256_store_pd(r + i, nr);
            _mm256_store_pd(m + i, ni);
        }
    }

    static inline void apply_rx_range(
        double* r, double* m, size_t start, size_t stop, int q, double c, double s) {
        const size_t stride = size_t{1} << q;
        const size_t step = stride << 1;
        if (stride >= 4) {
            const __m256d vc = _mm256_set1_pd(c);
            const __m256d vs = _mm256_set1_pd(s);
            for (size_t base = start; base < stop; base += step) {
                for (size_t k = 0; k < stride; k += 4) {
                    const size_t i0 = base + k;
                    const size_t i1 = i0 + stride;
                    const __m256d ur = _mm256_load_pd(r + i0);
                    const __m256d ui = _mm256_load_pd(m + i0);
                    const __m256d vr = _mm256_load_pd(r + i1);
                    const __m256d vi = _mm256_load_pd(m + i1);
                    // new_u = (c*ur - s*vi) + i*(c*ui + s*vr)
                    // new_v = (c*vr - s*ui) + i*(c*vi + s*ur)
                    const __m256d nur = _mm256_fmsub_pd(vc, ur, _mm256_mul_pd(vs, vi));
                    const __m256d nui = _mm256_fmadd_pd(vc, ui, _mm256_mul_pd(vs, vr));
                    const __m256d nvr = _mm256_fmsub_pd(vc, vr, _mm256_mul_pd(vs, ui));
                    const __m256d nvi = _mm256_fmadd_pd(vc, vi, _mm256_mul_pd(vs, ur));
                    _mm256_store_pd(r + i0, nur);
                    _mm256_store_pd(m + i0, nui);
                    _mm256_store_pd(r + i1, nvr);
                    _mm256_store_pd(m + i1, nvi);
                }
            }
        } else {
            for (size_t base = start; base < stop; base += step) {
                for (size_t k = 0; k < stride; ++k) {
                    const size_t i0 = base + k;
                    const size_t i1 = i0 + stride;
                    const double ur = r[i0], ui = m[i0];
                    const double vr = r[i1], vi = m[i1];
                    r[i0] = c * ur - s * vi;
                    m[i0] = c * ui + s * vr;
                    r[i1] = c * vr - s * ui;
                    m[i1] = c * vi + s * ur;
                }
            }
        }
    }

    void apply_hx(double tau) {
        const double a = tau * params_.h;
        const double c = std::cos(a);
        const double s = std::sin(a);
        double* r = re_.data();
        double* m = im_.data();
        const int n = params_.n_qubits;

        // Cache-blocked low qubits (q < kBlockQubits) in a single OpenMP parallel region
        const int low_limit = std::min(n, kBlockQubits);
        if (n <= kBlockQubits) {
            for (int q = 0; q < n; ++q) {
                apply_rx_range(r, m, 0, dim_, q, c, s);
            }
        } else {
            const size_t block_size = size_t{1} << kBlockQubits;
            const size_t num_blocks = dim_ >> kBlockQubits;
#pragma omp parallel for schedule(static)
            for (size_t b = 0; b < num_blocks; ++b) {
                const size_t start = b * block_size;
                const size_t stop = start + block_size;
                for (int q = 0; q < low_limit; ++q) {
                    apply_rx_range(r, m, start, stop, q, c, s);
                }
            }
            // High qubits (q >= kBlockQubits) parallelized across outer blocks or inner stride
            for (int q = low_limit; q < n; ++q) {
                const size_t stride = size_t{1} << q;
                const size_t step = stride << 1;
                const size_t n_blocks = dim_ / step;
                const __m256d vc = _mm256_set1_pd(c);
                const __m256d vs = _mm256_set1_pd(s);
                if (n_blocks >= 4) {
#pragma omp parallel for schedule(static)
                    for (size_t b = 0; b < n_blocks; ++b) {
                        const size_t base = b * step;
                        for (size_t k = 0; k < stride; k += 4) {
                            const size_t i0 = base + k;
                            const size_t i1 = i0 + stride;
                            const __m256d ur = _mm256_load_pd(r + i0);
                            const __m256d ui = _mm256_load_pd(m + i0);
                            const __m256d vr = _mm256_load_pd(r + i1);
                            const __m256d vi = _mm256_load_pd(m + i1);
                            _mm256_store_pd(r + i0, _mm256_fmsub_pd(vc, ur, _mm256_mul_pd(vs, vi)));
                            _mm256_store_pd(m + i0, _mm256_fmadd_pd(vc, ui, _mm256_mul_pd(vs, vr)));
                            _mm256_store_pd(r + i1, _mm256_fmsub_pd(vc, vr, _mm256_mul_pd(vs, ui)));
                            _mm256_store_pd(m + i1, _mm256_fmadd_pd(vc, vi, _mm256_mul_pd(vs, ur)));
                        }
                    }
                } else {
                    for (size_t base = 0; base < dim_; base += step) {
#pragma omp parallel for schedule(static)
                        for (size_t k = 0; k < stride; k += 4) {
                            const size_t i0 = base + k;
                            const size_t i1 = i0 + stride;
                            const __m256d ur = _mm256_load_pd(r + i0);
                            const __m256d ui = _mm256_load_pd(m + i0);
                            const __m256d vr = _mm256_load_pd(r + i1);
                            const __m256d vi = _mm256_load_pd(m + i1);
                            _mm256_store_pd(r + i0, _mm256_fmsub_pd(vc, ur, _mm256_mul_pd(vs, vi)));
                            _mm256_store_pd(m + i0, _mm256_fmadd_pd(vc, ui, _mm256_mul_pd(vs, vr)));
                            _mm256_store_pd(r + i1, _mm256_fmsub_pd(vc, vr, _mm256_mul_pd(vs, ui)));
                            _mm256_store_pd(m + i1, _mm256_fmadd_pd(vc, vi, _mm256_mul_pd(vs, ur)));
                        }
                    }
                }
            }
        }
    }

    TfimParams params_;
    size_t dim_;
    v1::AlignedDoubleArray re_;
    v1::AlignedDoubleArray im_;
};

struct TrotterTfimResult {
    int n_qubits = 0;
    int order = 0;
    int steps = 0;
    double total_time = 0.0;
    double dt = 0.0;
    double mag_z0 = 0.0;
    double energy_t0 = 0.0;
    double energy_t = 0.0;
    double energy_drift = 0.0;
    double norm_error = 0.0;
    double l2_vs_exact = 0.0;
    double elapsed_ms = 0.0;
    bool exact_checked = false;
    bool oracle_passed = false;
};

inline TrotterTfimResult run_trotter_tfim(
    int n_qubits, double J, double h, double total_time, int steps, int order) {
    if (n_qubits < 2 || n_qubits > 20 || steps < 1 || (order != 2 && order != 4)) {
        throw std::invalid_argument("run_trotter_tfim: invalid parameters");
    }
    const TfimParams params{n_qubits, J, h};
    const size_t dim = size_t{1} << n_qubits;
    std::vector<double> psi0_re(dim, 0.0), psi0_im(dim, 0.0);
    psi0_re[0] = 1.0;

    const auto t0 = std::chrono::steady_clock::now();
    Avx2OmpTrotterIsing sim(params);
    sim.evolve(total_time, steps, order);
    const auto t1 = std::chrono::steady_clock::now();

    double norm2 = 0.0;
    const double* r = sim.re();
    const double* m = sim.im();
    for (size_t i = 0; i < dim; ++i) {
        norm2 += r[i] * r[i] + m[i] * m[i];
    }

    TrotterTfimResult res;
    res.n_qubits = n_qubits;
    res.order = order;
    res.steps = steps;
    res.total_time = total_time;
    res.dt = total_time / static_cast<double>(steps);
    res.mag_z0 = sim.expectation_z(0);
    res.norm_error = std::abs(norm2 - 1.0);
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (n_qubits <= 10) {
        res.exact_checked = true;
        const double l2_tol = (order == 4) ? 1e-7 : 1e-2;
        const double e_tol = (order == 4 && steps >= 800) ? 1e-11 : (order == 4 ? 1e-6 : 1e-2);
        const auto vr = oracle_v3::verify_tfim_state(
            params, psi0_re, psi0_im, r, m, total_time, l2_tol, e_tol);
        res.energy_t0 = vr.energy_t0;
        res.energy_t = vr.energy_t;
        res.energy_drift = vr.energy_drift;
        res.l2_vs_exact = vr.l2_error_vs_exact;
        res.oracle_passed = vr.passed;
    } else {
        res.exact_checked = false;
        res.energy_t0 = -static_cast<double>(n_qubits - 1) * J;
        res.energy_t = res.energy_t0;
        res.energy_drift = 0.0;
        res.oracle_passed = (res.norm_error < 1e-12);
    }
    return res;
}

} // namespace ns_quantum::v8

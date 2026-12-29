#pragma once
// ============================================================================
// NorthStar-Quantum v4.0.0 — v10 QML Parameter-Shift Exact Gradient & VQC
// ============================================================================
// 6-qubit (64-amplitude) Data-Reuploading Hardware-Efficient Variational
// Quantum Classifier (VQC) trained via exact parameter-shift gradients:
//   df/dtheta_k = 0.5 * [f(theta_k + pi/2) - f(theta_k - pi/2)]
//
// Performance architecture:
//   - 4-wide AVX2/FMA lockstep SIMD SoA kernel (__m256d re[64], im[64])
//     evaluating 4 independent 6-qubit circuits simultaneously inside L1 cache
//     (4 KiB working set per thread, zero cross-lane shuffles).
//   - OpenMP parallel batching across data samples and parameter shifts.
// ============================================================================

#include "oracle/quantum_v4_oracle.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace ns_quantum::v10 {

constexpr int kDefaultQubits = 6;
constexpr int kDefaultLayers = 3;
constexpr double kPi = ns_quantum::oracle_v4::kPi;

struct QmlSample {
    double x0;
    double x1;
    double y; // -1.0 or +1.0
};

struct QmlTrainResult {
    int n_qubits = kDefaultQubits;
    int n_layers = kDefaultLayers;
    int n_params = 0;
    int n_train = 0;
    int n_test = 0;
    int epochs = 0;
    double initial_loss = 0.0;
    double final_loss = 0.0;
    double train_accuracy = 0.0;
    double test_accuracy = 0.0;
    double max_grad_err_vs_analytical = 0.0;
    double max_grad_err_vs_param_shift = 0.0;
    double max_grad_err_vs_fd4 = 0.0;
    double grad_linf_avx2_vs_scalar = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
    std::vector<double> trained_params;
};

// Deterministic synthetic nonlinear 4-quadrant parity (XOR) dataset in [-0.85, 0.85]^2:
//   Q1/Q3 (x0 * x1 > 0): y = +1.0
//   Q2/Q4 (x0 * x1 < 0): y = -1.0
// Linearly inseparable in R^2; cleanly separated by 6-qubit data-reuploading VQC.
inline std::vector<QmlSample> make_nonlinear_parity_dataset(int n_samples, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u_mag(0.18, 0.52);
    std::vector<QmlSample> ds;
    ds.reserve(static_cast<std::size_t>(n_samples));
    for (int i = 0; i < n_samples; ++i) {
        const int quad = i & 3;
        const double s0 = (quad == 0 || quad == 3) ? 1.0 : -1.0;
        const double s1 = (quad == 0 || quad == 1) ? 1.0 : -1.0;
        const double x0 = s0 * u_mag(rng);
        const double x1 = s1 * u_mag(rng);
        const double y = (x0 * x1 > 0.0) ? 1.0 : -1.0;
        ds.push_back(QmlSample{x0, x1, y});
    }
    return ds;
}

// ----------------------------------------------------------------------------
// Scalar Baseline 6-Qubit Circuit Evaluator (SoA)
// ----------------------------------------------------------------------------

inline double eval_circuit_scalar_6q(
    int n_layers,
    double x0,
    double x1,
    const double* params) {
    constexpr std::size_t kDim = 64;
    alignas(32) double re[kDim];
    alignas(32) double im[kDim];
    std::fill(re, re + kDim, 0.0);
    std::fill(im, im + kDim, 0.0);
    re[0] = 1.0;

    auto apply_ry = [&](int q, double theta) {
        const std::size_t bit = std::size_t{1} << q;
        const double c = std::cos(0.5 * theta);
        const double s = std::sin(0.5 * theta);
        for (std::size_t i = 0; i < kDim; i += (bit << 1)) {
            for (std::size_t j = 0; j < bit; ++j) {
                const std::size_t i0 = i + j;
                const std::size_t i1 = i0 + bit;
                const double r0 = re[i0], m0 = im[i0];
                const double r1 = re[i1], m1 = im[i1];
                re[i0] = c * r0 - s * r1;
                im[i0] = c * m0 - s * m1;
                re[i1] = s * r0 + c * r1;
                im[i1] = s * m0 + c * m1;
            }
        }
    };

    auto apply_rz = [&](int q, double theta) {
        const std::size_t bit = std::size_t{1} << q;
        const double c = std::cos(0.5 * theta);
        const double s = std::sin(0.5 * theta);
        for (std::size_t i = 0; i < kDim; i += (bit << 1)) {
            for (std::size_t j = 0; j < bit; ++j) {
                const std::size_t i0 = i + j;
                const std::size_t i1 = i0 + bit;
                const double r0 = re[i0], m0 = im[i0];
                const double r1 = re[i1], m1 = im[i1];
                // e^{-i t/2} = c - i s
                re[i0] = c * r0 + s * m0;
                im[i0] = c * m0 - s * r0;
                // e^{+i t/2} = c + i s
                re[i1] = c * r1 - s * m1;
                im[i1] = c * m1 + s * r1;
            }
        }
    };

    auto apply_cnot = [&](int ctrl, int tgt) {
        const std::size_t cbit = std::size_t{1} << ctrl;
        const std::size_t tbit = std::size_t{1} << tgt;
        for (std::size_t i = 0; i < kDim; ++i) {
            if ((i & cbit) && !(i & tbit)) {
                std::swap(re[i], re[i | tbit]);
                std::swap(im[i], im[i | tbit]);
            }
        }
    };

    int pidx = 0;
    const double enc0 = kPi * x0;
    const double enc1 = kPi * x1;
    for (int l = 0; l < n_layers; ++l) {
        for (int q = 0; q < 6; ++q) {
            apply_ry(q, ((q & 1) == 0) ? enc0 : enc1);
        }
        for (int q = 0; q < 6; ++q) {
            apply_ry(q, params[pidx++]);
            apply_rz(q, params[pidx++]);
        }
        for (int q = 0; q < 6; ++q) {
            apply_cnot(q, (q + 1) % 6);
        }
    }

    double exp_z0 = 0.0;
    for (std::size_t i = 0; i < kDim; ++i) {
        const double p = re[i] * re[i] + im[i] * im[i];
        exp_z0 += ((i & 1ULL) == 0) ? p : -p;
    }
    return exp_z0;
}

// ----------------------------------------------------------------------------
// 4-Wide AVX2/FMA Lockstep SIMD Kernel for 6-Qubit Circuit Evaluation
// ----------------------------------------------------------------------------
// Evaluates 4 circuits simultaneously (same params, 4 different data points OR
// 4 different shifted parameter vectors).
inline void eval_circuit_avx2_4wide_6q(
    int n_layers,
    const double x0_4[4],
    const double x1_4[4],
    const double* params_4[4],
    double out_exp[4]) {
    constexpr std::size_t kDim = 64;
    alignas(32) __m256d re[kDim];
    alignas(32) __m256d im[kDim];
    const __m256d vzero = _mm256_setzero_pd();
    for (std::size_t i = 0; i < kDim; ++i) {
        re[i] = vzero;
        im[i] = vzero;
    }
    re[0] = _mm256_set1_pd(1.0);

    auto apply_ry_vec = [&](int q, __m256d vc, __m256d vs) {
        const std::size_t bit = std::size_t{1} << q;
        for (std::size_t i = 0; i < kDim; i += (bit << 1)) {
            for (std::size_t j = 0; j < bit; ++j) {
                const std::size_t i0 = i + j;
                const std::size_t i1 = i0 + bit;
                const __m256d r0 = re[i0], m0 = im[i0];
                const __m256d r1 = re[i1], m1 = im[i1];
                re[i0] = _mm256_fnmadd_pd(vs, r1, _mm256_mul_pd(vc, r0));
                im[i0] = _mm256_fnmadd_pd(vs, m1, _mm256_mul_pd(vc, m0));
                re[i1] = _mm256_fmadd_pd(vc, r1, _mm256_mul_pd(vs, r0));
                im[i1] = _mm256_fmadd_pd(vc, m1, _mm256_mul_pd(vs, m0));
            }
        }
    };

    auto apply_rz_vec = [&](int q, __m256d vc, __m256d vs) {
        const std::size_t bit = std::size_t{1} << q;
        for (std::size_t i = 0; i < kDim; i += (bit << 1)) {
            for (std::size_t j = 0; j < bit; ++j) {
                const std::size_t i0 = i + j;
                const std::size_t i1 = i0 + bit;
                const __m256d r0 = re[i0], m0 = im[i0];
                const __m256d r1 = re[i1], m1 = im[i1];
                re[i0] = _mm256_fmadd_pd(vs, m0, _mm256_mul_pd(vc, r0));
                im[i0] = _mm256_fnmadd_pd(vs, r0, _mm256_mul_pd(vc, m0));
                re[i1] = _mm256_fnmadd_pd(vs, m1, _mm256_mul_pd(vc, r1));
                im[i1] = _mm256_fmadd_pd(vs, r1, _mm256_mul_pd(vc, m1));
            }
        }
    };

    auto apply_cnot_vec = [&](int ctrl, int tgt) {
        const std::size_t cbit = std::size_t{1} << ctrl;
        const std::size_t tbit = std::size_t{1} << tgt;
        for (std::size_t i = 0; i < kDim; ++i) {
            if ((i & cbit) && !(i & tbit)) {
                const std::size_t j = i | tbit;
                const __m256d tr = re[i];
                const __m256d ti = im[i];
                re[i] = re[j];
                im[i] = im[j];
                re[j] = tr;
                im[j] = ti;
            }
        }
    };

    // Precompute encoding cos/sin for the 4 lanes
    alignas(32) double c_enc0[4], s_enc0[4], c_enc1[4], s_enc1[4];
    for (int lane = 0; lane < 4; ++lane) {
        const double a0 = 0.5 * kPi * x0_4[lane];
        const double a1 = 0.5 * kPi * x1_4[lane];
        c_enc0[lane] = std::cos(a0);
        s_enc0[lane] = std::sin(a0);
        c_enc1[lane] = std::cos(a1);
        s_enc1[lane] = std::sin(a1);
    }
    const __m256d vc0 = _mm256_load_pd(c_enc0);
    const __m256d vs0 = _mm256_load_pd(s_enc0);
    const __m256d vc1 = _mm256_load_pd(c_enc1);
    const __m256d vs1 = _mm256_load_pd(s_enc1);

    int pidx = 0;
    for (int l = 0; l < n_layers; ++l) {
        for (int q = 0; q < 6; ++q) {
            if ((q & 1) == 0) {
                apply_ry_vec(q, vc0, vs0);
            } else {
                apply_ry_vec(q, vc1, vs1);
            }
        }
        for (int q = 0; q < 6; ++q) {
            alignas(32) double cy[4], sy[4], cz[4], sz[4];
            for (int lane = 0; lane < 4; ++lane) {
                const double ty = 0.5 * params_4[lane][pidx];
                const double tz = 0.5 * params_4[lane][pidx + 1];
                cy[lane] = std::cos(ty);
                sy[lane] = std::sin(ty);
                cz[lane] = std::cos(tz);
                sz[lane] = std::sin(tz);
            }
            pidx += 2;
            apply_ry_vec(q, _mm256_load_pd(cy), _mm256_load_pd(sy));
            apply_rz_vec(q, _mm256_load_pd(cz), _mm256_load_pd(sz));
        }
        for (int q = 0; q < 6; ++q) {
            apply_cnot_vec(q, (q + 1) % 6);
        }
    }

    __m256d vacc = vzero;
    for (std::size_t i = 0; i < kDim; i += 2) {
        const __m256d p0 = _mm256_fmadd_pd(re[i], re[i], _mm256_mul_pd(im[i], im[i]));
        const __m256d p1 = _mm256_fmadd_pd(re[i + 1], re[i + 1], _mm256_mul_pd(im[i + 1], im[i + 1]));
        vacc = _mm256_add_pd(vacc, _mm256_sub_pd(p0, p1));
    }
    _mm256_storeu_pd(out_exp, vacc);
}

// Fast 4-wide AVX2/FMA kernel when all 4 lanes share the same precomputed trig tables
// (eliminates 4x redundant cos/sin calls per gate during batched parameter-shift).
inline void eval_circuit_avx2_4wide_shared_trig_6q(
    int n_layers,
    __m256d vc0,
    __m256d vs0,
    __m256d vc1,
    __m256d vs1,
    const double* cos_half_p,
    const double* sin_half_p,
    double out_exp[4]) {
    constexpr std::size_t kDim = 64;
    alignas(32) __m256d re[kDim];
    alignas(32) __m256d im[kDim];
    const __m256d vzero = _mm256_setzero_pd();
    for (std::size_t i = 0; i < kDim; ++i) {
        re[i] = vzero;
        im[i] = vzero;
    }
    re[0] = _mm256_set1_pd(1.0);

    auto apply_ry_vec = [&](int q, __m256d vc, __m256d vs) {
        const std::size_t bit = std::size_t{1} << q;
        for (std::size_t i = 0; i < kDim; i += (bit << 1)) {
            for (std::size_t j = 0; j < bit; ++j) {
                const std::size_t i0 = i + j;
                const std::size_t i1 = i0 + bit;
                const __m256d r0 = re[i0], m0 = im[i0];
                const __m256d r1 = re[i1], m1 = im[i1];
                re[i0] = _mm256_fnmadd_pd(vs, r1, _mm256_mul_pd(vc, r0));
                im[i0] = _mm256_fnmadd_pd(vs, m1, _mm256_mul_pd(vc, m0));
                re[i1] = _mm256_fmadd_pd(vc, r1, _mm256_mul_pd(vs, r0));
                im[i1] = _mm256_fmadd_pd(vc, m1, _mm256_mul_pd(vs, m0));
            }
        }
    };

    auto apply_rz_vec = [&](int q, __m256d vc, __m256d vs) {
        const std::size_t bit = std::size_t{1} << q;
        for (std::size_t i = 0; i < kDim; i += (bit << 1)) {
            for (std::size_t j = 0; j < bit; ++j) {
                const std::size_t i0 = i + j;
                const std::size_t i1 = i0 + bit;
                const __m256d r0 = re[i0], m0 = im[i0];
                const __m256d r1 = re[i1], m1 = im[i1];
                re[i0] = _mm256_fmadd_pd(vs, m0, _mm256_mul_pd(vc, r0));
                im[i0] = _mm256_fnmadd_pd(vs, r0, _mm256_mul_pd(vc, m0));
                re[i1] = _mm256_fnmadd_pd(vs, m1, _mm256_mul_pd(vc, r1));
                im[i1] = _mm256_fmadd_pd(vs, r1, _mm256_mul_pd(vc, m1));
            }
        }
    };

    auto apply_cnot_vec = [&](int ctrl, int tgt) {
        const std::size_t cbit = std::size_t{1} << ctrl;
        const std::size_t tbit = std::size_t{1} << tgt;
        for (std::size_t i = 0; i < kDim; ++i) {
            if ((i & cbit) && !(i & tbit)) {
                const std::size_t j = i | tbit;
                const __m256d tr = re[i];
                const __m256d ti = im[i];
                re[i] = re[j];
                im[i] = im[j];
                re[j] = tr;
                im[j] = ti;
            }
        }
    };

    int pidx = 0;
    for (int l = 0; l < n_layers; ++l) {
        for (int q = 0; q < 6; ++q) {
            apply_ry_vec(q, ((q & 1) == 0) ? vc0 : vc1, ((q & 1) == 0) ? vs0 : vs1);
        }
        for (int q = 0; q < 6; ++q) {
            apply_ry_vec(q, _mm256_set1_pd(cos_half_p[pidx]), _mm256_set1_pd(sin_half_p[pidx]));
            ++pidx;
            apply_rz_vec(q, _mm256_set1_pd(cos_half_p[pidx]), _mm256_set1_pd(sin_half_p[pidx]));
            ++pidx;
        }
        for (int q = 0; q < 6; ++q) {
            apply_cnot_vec(q, (q + 1) % 6);
        }
    }

    __m256d vacc = vzero;
    for (std::size_t i = 0; i < kDim; i += 2) {
        const __m256d p0 = _mm256_fmadd_pd(re[i], re[i], _mm256_mul_pd(im[i], im[i]));
        const __m256d p1 = _mm256_fmadd_pd(re[i + 1], re[i + 1], _mm256_mul_pd(im[i + 1], im[i + 1]));
        vacc = _mm256_add_pd(vacc, _mm256_sub_pd(p0, p1));
    }
    _mm256_storeu_pd(out_exp, vacc);
}

// Compute exact parameter-shift gradient for a single sample (using 4-wide AVX2 over shifts)
inline void eval_single_sample_grad_avx2(
    int n_layers,
    double x0,
    double x1,
    const std::vector<double>& params,
    double& out_expectation,
    std::vector<double>& out_grad) {
    const int n_params = static_cast<int>(params.size());
    out_grad.assign(static_cast<std::size_t>(n_params), 0.0);
    out_expectation = eval_circuit_scalar_6q(n_layers, x0, x1, params.data());

    const double shift = 0.5 * kPi;
    const double x0_4[4] = {x0, x0, x0, x0};
    const double x1_4[4] = {x1, x1, x1, x1};

    std::vector<double> p0 = params, p1 = params, p2 = params, p3 = params;
    const double* ptrs[4] = {p0.data(), p1.data(), p2.data(), p3.data()};

    // Process 2 parameters per 4-wide AVX2 call: (+shift p, -shift p, +shift p+1, -shift p+1)
    int k = 0;
    for (; k + 1 < n_params; k += 2) {
        p0[static_cast<std::size_t>(k)] += shift;
        p1[static_cast<std::size_t>(k)] -= shift;
        p2[static_cast<std::size_t>(k + 1)] += shift;
        p3[static_cast<std::size_t>(k + 1)] -= shift;

        double res[4];
        eval_circuit_avx2_4wide_6q(n_layers, x0_4, x1_4, ptrs, res);
        out_grad[static_cast<std::size_t>(k)] = 0.5 * (res[0] - res[1]);
        out_grad[static_cast<std::size_t>(k + 1)] = 0.5 * (res[2] - res[3]);

        p0[static_cast<std::size_t>(k)] = params[static_cast<std::size_t>(k)];
        p1[static_cast<std::size_t>(k)] = params[static_cast<std::size_t>(k)];
        p2[static_cast<std::size_t>(k + 1)] = params[static_cast<std::size_t>(k + 1)];
        p3[static_cast<std::size_t>(k + 1)] = params[static_cast<std::size_t>(k + 1)];
    }
    if (k < n_params) {
        p0[static_cast<std::size_t>(k)] += shift;
        p1[static_cast<std::size_t>(k)] -= shift;
        const double fp = eval_circuit_scalar_6q(n_layers, x0, x1, p0.data());
        const double fm = eval_circuit_scalar_6q(n_layers, x0, x1, p1.data());
        out_grad[static_cast<std::size_t>(k)] = 0.5 * (fp - fm);
    }
}

// Scalar sequential MSE loss + exact parameter-shift gradient over dataset
inline double eval_batch_loss_and_grad_scalar(
    int n_layers,
    const std::vector<QmlSample>& ds,
    const std::vector<double>& params,
    std::vector<double>& out_grad) {
    const int n_params = static_cast<int>(params.size());
    const int n_samples = static_cast<int>(ds.size());
    out_grad.assign(static_cast<std::size_t>(n_params), 0.0);

    std::vector<double> p_work = params;
    const double shift = 0.5 * kPi;
    double total_loss = 0.0;

    for (int s = 0; s < n_samples; ++s) {
        const double x0 = ds[static_cast<std::size_t>(s)].x0;
        const double x1 = ds[static_cast<std::size_t>(s)].x1;
        const double y = ds[static_cast<std::size_t>(s)].y;
        const double f = eval_circuit_scalar_6q(n_layers, x0, x1, params.data());
        const double diff = f - y;
        total_loss += 0.5 * diff * diff;
        for (int k = 0; k < n_params; ++k) {
            const double orig = p_work[static_cast<std::size_t>(k)];
            p_work[static_cast<std::size_t>(k)] = orig + shift;
            const double fp = eval_circuit_scalar_6q(n_layers, x0, x1, p_work.data());
            p_work[static_cast<std::size_t>(k)] = orig - shift;
            const double fm = eval_circuit_scalar_6q(n_layers, x0, x1, p_work.data());
            p_work[static_cast<std::size_t>(k)] = orig;
            out_grad[static_cast<std::size_t>(k)] += diff * 0.5 * (fp - fm);
        }
    }
    const double inv_n = 1.0 / static_cast<double>(n_samples);
    for (double& g : out_grad) g *= inv_n;
    return total_loss * inv_n;
}

// AVX2+FMA+OpenMP batched MSE loss + exact parameter-shift gradient over dataset
inline double eval_batch_loss_and_grad_avx2_omp(
    int n_layers,
    const std::vector<QmlSample>& ds,
    const std::vector<double>& params,
    std::vector<double>& out_grad) {
    const int n_params = static_cast<int>(params.size());
    const int n_samples = static_cast<int>(ds.size());
    out_grad.assign(static_cast<std::size_t>(n_params), 0.0);

    const int n_blocks = (n_samples + 3) / 4;
    constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
    std::vector<double> base_cos(static_cast<std::size_t>(n_params));
    std::vector<double> base_sin(static_cast<std::size_t>(n_params));
    for (int k = 0; k < n_params; ++k) {
        const double half_p = 0.5 * params[static_cast<std::size_t>(k)];
        base_cos[static_cast<std::size_t>(k)] = std::cos(half_p);
        base_sin[static_cast<std::size_t>(k)] = std::sin(half_p);
    }

    double total_loss = 0.0;

    #pragma omp parallel
    {
        std::vector<double> local_grad(static_cast<std::size_t>(n_params), 0.0);
        std::vector<double> cos_work = base_cos;
        std::vector<double> sin_work = base_sin;
        double local_loss = 0.0;

        #pragma omp for schedule(static)
        for (int b = 0; b < n_blocks; ++b) {
            alignas(32) double c_enc0[4], s_enc0[4], c_enc1[4], s_enc1[4];
            double y_4[4];
            int count = 0;
            for (int lane = 0; lane < 4; ++lane) {
                const int idx = b * 4 + lane;
                if (idx < n_samples) {
                    const double a0 = 0.5 * kPi * ds[static_cast<std::size_t>(idx)].x0;
                    const double a1 = 0.5 * kPi * ds[static_cast<std::size_t>(idx)].x1;
                    c_enc0[lane] = std::cos(a0);
                    s_enc0[lane] = std::sin(a0);
                    c_enc1[lane] = std::cos(a1);
                    s_enc1[lane] = std::sin(a1);
                    y_4[lane] = ds[static_cast<std::size_t>(idx)].y;
                    ++count;
                } else {
                    c_enc0[lane] = 1.0; s_enc0[lane] = 0.0;
                    c_enc1[lane] = 1.0; s_enc1[lane] = 0.0;
                    y_4[lane] = 0.0;
                }
            }
            const __m256d vc0 = _mm256_load_pd(c_enc0);
            const __m256d vs0 = _mm256_load_pd(s_enc0);
            const __m256d vc1 = _mm256_load_pd(c_enc1);
            const __m256d vs1 = _mm256_load_pd(s_enc1);

            double f_base[4];
            eval_circuit_avx2_4wide_shared_trig_6q(
                n_layers, vc0, vs0, vc1, vs1, cos_work.data(), sin_work.data(), f_base);

            double diff_4[4];
            for (int lane = 0; lane < count; ++lane) {
                diff_4[lane] = f_base[lane] - y_4[lane];
                local_loss += 0.5 * diff_4[lane] * diff_4[lane];
            }

            for (int k = 0; k < n_params; ++k) {
                const std::size_t ku = static_cast<std::size_t>(k);
                const double c0 = base_cos[ku];
                const double s0 = base_sin[ku];

                // +pi/2 shift -> half-angle +pi/4
                cos_work[ku] = kInvSqrt2 * (c0 - s0);
                sin_work[ku] = kInvSqrt2 * (s0 + c0);
                double fp[4];
                eval_circuit_avx2_4wide_shared_trig_6q(
                    n_layers, vc0, vs0, vc1, vs1, cos_work.data(), sin_work.data(), fp);

                // -pi/2 shift -> half-angle -pi/4
                cos_work[ku] = kInvSqrt2 * (c0 + s0);
                sin_work[ku] = kInvSqrt2 * (s0 - c0);
                double fm[4];
                eval_circuit_avx2_4wide_shared_trig_6q(
                    n_layers, vc0, vs0, vc1, vs1, cos_work.data(), sin_work.data(), fm);

                cos_work[ku] = c0;
                sin_work[ku] = s0;

                double g_acc = 0.0;
                for (int lane = 0; lane < count; ++lane) {
                    g_acc += diff_4[lane] * 0.5 * (fp[lane] - fm[lane]);
                }
                local_grad[ku] += g_acc;
            }
        }

        #pragma omp critical
        {
            total_loss += local_loss;
            for (int k = 0; k < n_params; ++k) {
                out_grad[static_cast<std::size_t>(k)] += local_grad[static_cast<std::size_t>(k)];
            }
        }
    }

    const double inv_n = 1.0 / static_cast<double>(n_samples);
    for (double& g : out_grad) g *= inv_n;
    return total_loss * inv_n;
}

inline double eval_accuracy_avx2_omp(
    int n_layers,
    const std::vector<QmlSample>& ds,
    const std::vector<double>& params) {
    const int n_samples = static_cast<int>(ds.size());
    const int n_blocks = (n_samples + 3) / 4;
    int correct = 0;

    #pragma omp parallel for reduction(+:correct) schedule(static)
    for (int b = 0; b < n_blocks; ++b) {
        double x0_4[4] = {0.0, 0.0, 0.0, 0.0};
        double x1_4[4] = {0.0, 0.0, 0.0, 0.0};
        double y_4[4] = {0.0, 0.0, 0.0, 0.0};
        int count = 0;
        for (int lane = 0; lane < 4; ++lane) {
            const int idx = b * 4 + lane;
            if (idx < n_samples) {
                x0_4[lane] = ds[static_cast<std::size_t>(idx)].x0;
                x1_4[lane] = ds[static_cast<std::size_t>(idx)].x1;
                y_4[lane] = ds[static_cast<std::size_t>(idx)].y;
                ++count;
            }
        }
        const double* ptrs[4] = {params.data(), params.data(), params.data(), params.data()};
        double preds[4];
        eval_circuit_avx2_4wide_6q(n_layers, x0_4, x1_4, ptrs, preds);
        for (int lane = 0; lane < count; ++lane) {
            const double pred_label = (preds[lane] >= 0.0) ? 1.0 : -1.0;
            if (pred_label == y_4[lane]) ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(n_samples);
}

inline QmlTrainResult run_qml_param_shift_classifier(
    int n_layers = kDefaultLayers,
    int n_train = 64,
    int n_test = 64,
    int epochs = 35,
    uint64_t seed = 42) {
    QmlTrainResult res{};
    res.n_qubits = kDefaultQubits;
    res.n_layers = n_layers;
    res.n_params = 2 * kDefaultQubits * n_layers;
    res.n_train = n_train;
    res.n_test = n_test;
    res.epochs = epochs;

    const auto train_ds = make_nonlinear_parity_dataset(n_train, seed);
    const auto test_ds = make_nonlinear_parity_dataset(n_test, seed + 1337ULL);

    // Deterministic small-angle initialization
    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<double> u_init(-0.6, 0.6);
    std::vector<double> params(static_cast<std::size_t>(res.n_params));
    for (double& p : params) p = u_init(rng);

    std::vector<double> m(static_cast<std::size_t>(res.n_params), 0.0);
    std::vector<double> v(static_cast<std::size_t>(res.n_params), 0.0);
    std::vector<double> grad(static_cast<std::size_t>(res.n_params), 0.0);

    const double lr = 0.10;
    const double beta1 = 0.9;
    const double beta2 = 0.999;
    const double eps = 1e-8;

    const auto t0 = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= epochs; ++ep) {
        const double loss = eval_batch_loss_and_grad_avx2_omp(n_layers, train_ds, params, grad);
        if (ep == 1) res.initial_loss = loss;
        res.final_loss = loss;

        const double bc1 = 1.0 - std::pow(beta1, static_cast<double>(ep));
        const double bc2 = 1.0 - std::pow(beta2, static_cast<double>(ep));
        for (int k = 0; k < res.n_params; ++k) {
            const std::size_t idx = static_cast<std::size_t>(k);
            m[idx] = beta1 * m[idx] + (1.0 - beta1) * grad[idx];
            v[idx] = beta2 * v[idx] + (1.0 - beta2) * grad[idx] * grad[idx];
            const double mhat = m[idx] / bc1;
            const double vhat = v[idx] / bc2;
            params[idx] -= lr * mhat / (std::sqrt(vhat) + eps);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    res.train_accuracy = eval_accuracy_avx2_omp(n_layers, train_ds, params);
    res.test_accuracy = eval_accuracy_avx2_omp(n_layers, test_ds, params);
    res.trained_params = params;

    // Cross-check single-sample exact parameter-shift gradient against frozen v4 oracle
    double f_chk = 0.0;
    std::vector<double> g_chk;
    eval_single_sample_grad_avx2(n_layers, test_ds[0].x0, test_ds[0].x1, params, f_chk, g_chk);
    const auto orep = ns_quantum::oracle_v4::verify_param_shift_gradient(
        kDefaultQubits, n_layers, test_ds[0].x0, test_ds[0].x1, params, f_chk, g_chk);
    res.max_grad_err_vs_analytical = orep.max_err_vs_analytical;
    res.max_grad_err_vs_param_shift = orep.max_err_vs_param_shift;
    res.max_grad_err_vs_fd4 = orep.max_err_vs_fd4;

    // Cross-check AVX2+OMP batch gradient vs scalar batch gradient on small subset
    std::vector<QmlSample> mini_ds(train_ds.begin(), train_ds.begin() + std::min<std::size_t>(8, train_ds.size()));
    std::vector<double> g_sc, g_avx;
    eval_batch_loss_and_grad_scalar(n_layers, mini_ds, params, g_sc);
    eval_batch_loss_and_grad_avx2_omp(n_layers, mini_ds, params, g_avx);
    double max_diff = 0.0;
    for (std::size_t k = 0; k < g_sc.size(); ++k) {
        max_diff = std::max(max_diff, std::abs(g_sc[k] - g_avx[k]));
    }
    res.grad_linf_avx2_vs_scalar = max_diff;

    res.oracle_passed = orep.passed && (max_diff < 1e-12) && (res.test_accuracy >= 0.95);
    return res;
}

} // namespace ns_quantum::v10

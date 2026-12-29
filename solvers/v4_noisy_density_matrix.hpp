#pragma once
// ============================================================================
// NorthStar-Quantum v2.0.0 — Solver v4: AVX2+FMA+OpenMP Noisy Density-Matrix
// ============================================================================
// Provides both:
//   - ScalarDensityMatrix: clean FP64 scalar baseline (general Kraus sum)
//   - Avx2OmpDensityMatrix: 64-byte aligned SoA (re[], im[]) AVX2+FMA+OpenMP
//     noisy density-matrix simulator for 1Q/2Q gates + Depolarizing, T1
//     (Amplitude Damping), and T2 (Phase Damping) Kraus channels.
// ============================================================================

#include "oracle/quantum_oracle.hpp"
#include "oracle/quantum_v2_oracle.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ns_quantum::v4 {

using Complex = std::complex<double>;
using oracle::GateOp;
using oracle::GateType;
using oracle_v2::Mat2x2;

// ----------------------------------------------------------------------------
// Scalar FP64 Baseline Density-Matrix Simulator
// ----------------------------------------------------------------------------
class ScalarDensityMatrix {
public:
    explicit ScalarDensityMatrix(int n_qubits)
        : n_(n_qubits),
          dim_(size_t{1} << n_qubits),
          rho_(dim_ * dim_, Complex(0.0, 0.0)),
          scratch_(dim_ * dim_, Complex(0.0, 0.0)) {
        if (n_qubits < 1 || n_qubits > 10) {
            throw std::invalid_argument("ScalarDensityMatrix: n_qubits out of range [1,10]");
        }
        rho_[0] = Complex(1.0, 0.0);
    }

    int n_qubits() const { return n_; }
    size_t dim() const { return dim_; }
    const std::vector<Complex>& data() const { return rho_; }

    void export_soa(std::vector<double>& out_re, std::vector<double>& out_im) const {
        out_re.resize(dim_ * dim_);
        out_im.resize(dim_ * dim_);
        for (size_t i = 0; i < dim_ * dim_; ++i) {
            out_re[i] = rho_[i].real();
            out_im[i] = rho_[i].imag();
        }
    }

    void apply_op_1q(int q, const Mat2x2& m, std::vector<Complex>& buf) const {
        const size_t stride = size_t{1} << q;
        const size_t step = stride << 1;

        for (size_t base = 0; base < dim_; base += step) {
            for (size_t k = 0; k < stride; ++k) {
                const size_t r0 = base + k;
                const size_t r1 = r0 + stride;
                const size_t off0 = r0 * dim_;
                const size_t off1 = r1 * dim_;
                for (size_t c = 0; c < dim_; ++c) {
                    const Complex a = buf[off0 + c];
                    const Complex b = buf[off1 + c];
                    buf[off0 + c] = m.a00 * a + m.a01 * b;
                    buf[off1 + c] = m.a10 * a + m.a11 * b;
                }
            }
        }
        const Complex d00 = std::conj(m.a00);
        const Complex d01 = std::conj(m.a10);
        const Complex d10 = std::conj(m.a01);
        const Complex d11 = std::conj(m.a11);
        for (size_t r = 0; r < dim_; ++r) {
            const size_t off = r * dim_;
            for (size_t base = 0; base < dim_; base += step) {
                for (size_t k = 0; k < stride; ++k) {
                    const size_t c0 = base + k;
                    const size_t c1 = c0 + stride;
                    const Complex a = buf[off + c0];
                    const Complex b = buf[off + c1];
                    buf[off + c0] = a * d00 + b * d10;
                    buf[off + c1] = a * d01 + b * d11;
                }
            }
        }
    }

    void apply_gate(const GateOp& g) {
        constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
        constexpr double kPi = 3.141592653589793238462643383279502884;
        switch (g.type) {
            case GateType::H:
                apply_op_1q(g.q0, {{kInvSqrt2, 0.0}, {kInvSqrt2, 0.0},
                                   {kInvSqrt2, 0.0}, {-kInvSqrt2, 0.0}}, rho_);
                break;
            case GateType::X:
                apply_op_1q(g.q0, {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}}, rho_);
                break;
            case GateType::Y:
                apply_op_1q(g.q0, {{0.0, 0.0}, {0.0, -1.0}, {0.0, 1.0}, {0.0, 0.0}}, rho_);
                break;
            case GateType::Z:
                apply_op_1q(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0}}, rho_);
                break;
            case GateType::S:
                apply_op_1q(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 1.0}}, rho_);
                break;
            case GateType::T:
                apply_op_1q(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                                   {std::cos(kPi * 0.25), std::sin(kPi * 0.25)}}, rho_);
                break;
            case GateType::RX: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_op_1q(g.q0, {{c, 0.0}, {0.0, -s}, {0.0, -s}, {c, 0.0}}, rho_);
                break;
            }
            case GateType::RY: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_op_1q(g.q0, {{c, 0.0}, {-s, 0.0}, {s, 0.0}, {c, 0.0}}, rho_);
                break;
            }
            case GateType::RZ: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_op_1q(g.q0, {{c, -s}, {0.0, 0.0}, {0.0, 0.0}, {c, s}}, rho_);
                break;
            }
            case GateType::CNOT: {
                const size_t cmask = size_t{1} << g.q0;
                const size_t tmask = size_t{1} << g.q1;
                for (size_t r = 0; r < dim_; ++r) {
                    if ((r & cmask) && !(r & tmask)) {
                        const size_t r2 = r | tmask;
                        for (size_t c = 0; c < dim_; ++c) {
                            std::swap(rho_[r * dim_ + c], rho_[r2 * dim_ + c]);
                        }
                    }
                }
                for (size_t r = 0; r < dim_; ++r) {
                    const size_t off = r * dim_;
                    for (size_t c = 0; c < dim_; ++c) {
                        if ((c & cmask) && !(c & tmask)) {
                            std::swap(rho_[off + c], rho_[off + (c | tmask)]);
                        }
                    }
                }
                break;
            }
            case GateType::CZ: {
                const size_t mask = (size_t{1} << g.q0) | (size_t{1} << g.q1);
                for (size_t r = 0; r < dim_; ++r) {
                    const bool rh = (r & mask) == mask;
                    const size_t off = r * dim_;
                    for (size_t c = 0; c < dim_; ++c) {
                        if (rh != ((c & mask) == mask)) {
                            rho_[off + c] = -rho_[off + c];
                        }
                    }
                }
                break;
            }
            case GateType::CP: {
                const size_t mask = (size_t{1} << g.q0) | (size_t{1} << g.q1);
                const Complex ph(std::cos(g.angle), std::sin(g.angle));
                const Complex phc = std::conj(ph);
                for (size_t r = 0; r < dim_; ++r) {
                    const bool rh = (r & mask) == mask;
                    const size_t off = r * dim_;
                    for (size_t c = 0; c < dim_; ++c) {
                        const bool ch = (c & mask) == mask;
                        if (rh && !ch) rho_[off + c] *= ph;
                        else if (!rh && ch) rho_[off + c] *= phc;
                    }
                }
                break;
            }
        }
    }

    void apply_kraus_1q(int q, const std::vector<Mat2x2>& ops) {
        std::vector<Complex> acc(dim_ * dim_, Complex(0.0, 0.0));
        for (const auto& k : ops) {
            scratch_ = rho_;
            apply_op_1q(q, k, scratch_);
            for (size_t i = 0; i < dim_ * dim_; ++i) {
                acc[i] += scratch_[i];
            }
        }
        rho_.swap(acc);
    }

    void apply_depolarizing(int q, double p) { apply_kraus_1q(q, oracle_v2::kraus_depolarizing(p)); }
    void apply_amplitude_damping(int q, double gamma) {
        apply_kraus_1q(q, oracle_v2::kraus_amplitude_damping(gamma));
    }
    void apply_phase_damping(int q, double lambda) {
        apply_kraus_1q(q, oracle_v2::kraus_phase_damping(lambda));
    }

private:
    int n_ = 0;
    size_t dim_ = 0;
    std::vector<Complex> rho_;
    std::vector<Complex> scratch_;
};

// ----------------------------------------------------------------------------
// AVX2+FMA+OpenMP 64-Byte Aligned SoA Noisy Density-Matrix Simulator
// ----------------------------------------------------------------------------
class Avx2OmpDensityMatrix {
public:
    explicit Avx2OmpDensityMatrix(int n_qubits)
        : n_(n_qubits), dim_(size_t{1} << n_qubits), elems_(dim_ * dim_) {
        if (n_qubits < 1 || n_qubits > 10) {
            throw std::invalid_argument("Avx2OmpDensityMatrix: n_qubits out of range [1,10]");
        }
        const size_t bytes = ((elems_ * sizeof(double) + 63) / 64) * 64;
        re_ = static_cast<double*>(std::aligned_alloc(64, bytes));
        im_ = static_cast<double*>(std::aligned_alloc(64, bytes));
        if (!re_ || !im_) {
            std::free(re_);
            std::free(im_);
            throw std::bad_alloc();
        }
        std::memset(re_, 0, bytes);
        std::memset(im_, 0, bytes);
        re_[0] = 1.0;
    }

    ~Avx2OmpDensityMatrix() {
        std::free(re_);
        std::free(im_);
    }

    Avx2OmpDensityMatrix(const Avx2OmpDensityMatrix&) = delete;
    Avx2OmpDensityMatrix& operator=(const Avx2OmpDensityMatrix&) = delete;

    int n_qubits() const { return n_; }
    size_t dim() const { return dim_; }
    const double* re() const { return re_; }
    const double* im() const { return im_; }

    void apply_u1_avx2(int q, const Mat2x2& m) {
        const size_t stride = size_t{1} << q;
        const size_t step = stride << 1;
        const size_t n_pairs = dim_ >> 1;

        const double m00r = m.a00.real(), m00i = m.a00.imag();
        const double m01r = m.a01.real(), m01i = m.a01.imag();
        const double m10r = m.a10.real(), m10i = m.a10.imag();
        const double m11r = m.a11.real(), m11i = m.a11.imag();

        // Step 1: Left multiply rho <- U * rho (contiguous along columns c)
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d v00r = _mm256_set1_pd(m00r);
        const __m256d v00i = _mm256_set1_pd(m00i);
        const __m256d v01r = _mm256_set1_pd(m01r);
        const __m256d v01i = _mm256_set1_pd(m01i);
        const __m256d v10r = _mm256_set1_pd(m10r);
        const __m256d v10i = _mm256_set1_pd(m10i);
        const __m256d v11r = _mm256_set1_pd(m11r);
        const __m256d v11i = _mm256_set1_pd(m11i);
#endif

        #pragma omp parallel for schedule(static) if (dim_ >= 256)
        for (size_t pair = 0; pair < n_pairs; ++pair) {
            const size_t block = pair / stride;
            const size_t k = pair % stride;
            const size_t r0 = block * step + k;
            const size_t r1 = r0 + stride;
            double* __restrict r0_re = re_ + r0 * dim_;
            double* __restrict r0_im = im_ + r0 * dim_;
            double* __restrict r1_re = re_ + r1 * dim_;
            double* __restrict r1_im = im_ + r1 * dim_;

            size_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
            for (; c + 4 <= dim_; c += 4) {
                const __m256d ar = _mm256_loadu_pd(r0_re + c);
                const __m256d ai = _mm256_loadu_pd(r0_im + c);
                const __m256d br = _mm256_loadu_pd(r1_re + c);
                const __m256d bi = _mm256_loadu_pd(r1_im + c);

                __m256d nar = _mm256_fmsub_pd(v00r, ar, _mm256_mul_pd(v00i, ai));
                nar = _mm256_add_pd(nar, _mm256_fmsub_pd(v01r, br, _mm256_mul_pd(v01i, bi)));
                __m256d nai = _mm256_fmadd_pd(v00r, ai, _mm256_mul_pd(v00i, ar));
                nai = _mm256_add_pd(nai, _mm256_fmadd_pd(v01r, bi, _mm256_mul_pd(v01i, br)));

                __m256d nbr = _mm256_fmsub_pd(v10r, ar, _mm256_mul_pd(v10i, ai));
                nbr = _mm256_add_pd(nbr, _mm256_fmsub_pd(v11r, br, _mm256_mul_pd(v11i, bi)));
                __m256d nbi = _mm256_fmadd_pd(v10r, ai, _mm256_mul_pd(v10i, ar));
                nbi = _mm256_add_pd(nbi, _mm256_fmadd_pd(v11r, bi, _mm256_mul_pd(v11i, br)));

                _mm256_storeu_pd(r0_re + c, nar);
                _mm256_storeu_pd(r0_im + c, nai);
                _mm256_storeu_pd(r1_re + c, nbr);
                _mm256_storeu_pd(r1_im + c, nbi);
            }
#endif
            for (; c < dim_; ++c) {
                const double ar = r0_re[c], ai = r0_im[c];
                const double br = r1_re[c], bi = r1_im[c];
                r0_re[c] = (m00r * ar - m00i * ai) + (m01r * br - m01i * bi);
                r0_im[c] = (m00r * ai + m00i * ar) + (m01r * bi + m01i * br);
                r1_re[c] = (m10r * ar - m10i * ai) + (m11r * br - m11i * bi);
                r1_im[c] = (m10r * ai + m10i * ar) + (m11r * bi + m11i * br);
            }
        }

        // Step 2: Right multiply rho <- rho * U^dagger
        // D = U^dagger: d00 = conj(m00), d01 = conj(m10), d10 = conj(m01), d11 = conj(m11)
        const double d00r = m00r, d00i = -m00i;
        const double d01r = m10r, d01i = -m10i;
        const double d10r = m01r, d10i = -m01i;
        const double d11r = m11r, d11i = -m11i;

#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vd00r = _mm256_set1_pd(d00r);
        const __m256d vd00i = _mm256_set1_pd(d00i);
        const __m256d vd01r = _mm256_set1_pd(d01r);
        const __m256d vd01i = _mm256_set1_pd(d01i);
        const __m256d vd10r = _mm256_set1_pd(d10r);
        const __m256d vd10i = _mm256_set1_pd(d10i);
        const __m256d vd11r = _mm256_set1_pd(d11r);
        const __m256d vd11i = _mm256_set1_pd(d11i);
#endif

        #pragma omp parallel for schedule(static) if (dim_ >= 256)
        for (size_t r = 0; r < dim_; ++r) {
            double* __restrict row_re = re_ + r * dim_;
            double* __restrict row_im = im_ + r * dim_;
            for (size_t base = 0; base < dim_; base += step) {
                size_t k = 0;
#if defined(__AVX2__) && defined(__FMA__)
                for (; k + 4 <= stride; k += 4) {
                    const size_t c0 = base + k;
                    const size_t c1 = c0 + stride;
                    const __m256d ar = _mm256_loadu_pd(row_re + c0);
                    const __m256d ai = _mm256_loadu_pd(row_im + c0);
                    const __m256d br = _mm256_loadu_pd(row_re + c1);
                    const __m256d bi = _mm256_loadu_pd(row_im + c1);

                    // na = a * d00 + b * d10
                    __m256d nar = _mm256_fmsub_pd(ar, vd00r, _mm256_mul_pd(ai, vd00i));
                    nar = _mm256_add_pd(nar, _mm256_fmsub_pd(br, vd10r, _mm256_mul_pd(bi, vd10i)));
                    __m256d nai = _mm256_fmadd_pd(ar, vd00i, _mm256_mul_pd(ai, vd00r));
                    nai = _mm256_add_pd(nai, _mm256_fmadd_pd(br, vd10i, _mm256_mul_pd(bi, vd10r)));

                    // nb = a * d01 + b * d11
                    __m256d nbr = _mm256_fmsub_pd(ar, vd01r, _mm256_mul_pd(ai, vd01i));
                    nbr = _mm256_add_pd(nbr, _mm256_fmsub_pd(br, vd11r, _mm256_mul_pd(bi, vd11i)));
                    __m256d nbi = _mm256_fmadd_pd(ar, vd01i, _mm256_mul_pd(ai, vd01r));
                    nbi = _mm256_add_pd(nbi, _mm256_fmadd_pd(br, vd11i, _mm256_mul_pd(bi, vd11r)));

                    _mm256_storeu_pd(row_re + c0, nar);
                    _mm256_storeu_pd(row_im + c0, nai);
                    _mm256_storeu_pd(row_re + c1, nbr);
                    _mm256_storeu_pd(row_im + c1, nbi);
                }
#endif
                for (; k < stride; ++k) {
                    const size_t c0 = base + k;
                    const size_t c1 = c0 + stride;
                    const double ar = row_re[c0], ai = row_im[c0];
                    const double br = row_re[c1], bi = row_im[c1];
                    row_re[c0] = (ar * d00r - ai * d00i) + (br * d10r - bi * d10i);
                    row_im[c0] = (ar * d00i + ai * d00r) + (br * d10i + bi * d10r);
                    row_re[c1] = (ar * d01r - ai * d01i) + (br * d11r - bi * d11i);
                    row_im[c1] = (ar * d01i + ai * d01r) + (br * d11i + bi * d11r);
                }
            }
        }
    }

    void apply_gate(const GateOp& g) {
        constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
        constexpr double kPi = 3.141592653589793238462643383279502884;
        switch (g.type) {
            case GateType::H:
                apply_u1_avx2(g.q0, {{kInvSqrt2, 0.0}, {kInvSqrt2, 0.0},
                                     {kInvSqrt2, 0.0}, {-kInvSqrt2, 0.0}});
                break;
            case GateType::X:
                apply_u1_avx2(g.q0, {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}});
                break;
            case GateType::Y:
                apply_u1_avx2(g.q0, {{0.0, 0.0}, {0.0, -1.0}, {0.0, 1.0}, {0.0, 0.0}});
                break;
            case GateType::Z:
                apply_u1_avx2(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0}});
                break;
            case GateType::S:
                apply_u1_avx2(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 1.0}});
                break;
            case GateType::T:
                apply_u1_avx2(g.q0, {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                                     {std::cos(kPi * 0.25), std::sin(kPi * 0.25)}});
                break;
            case GateType::RX: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_u1_avx2(g.q0, {{c, 0.0}, {0.0, -s}, {0.0, -s}, {c, 0.0}});
                break;
            }
            case GateType::RY: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_u1_avx2(g.q0, {{c, 0.0}, {-s, 0.0}, {s, 0.0}, {c, 0.0}});
                break;
            }
            case GateType::RZ: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_u1_avx2(g.q0, {{c, -s}, {0.0, 0.0}, {0.0, 0.0}, {c, s}});
                break;
            }
            case GateType::CNOT: {
                const size_t cmask = size_t{1} << g.q0;
                const size_t tmask = size_t{1} << g.q1;
                #pragma omp parallel for schedule(static) if (dim_ >= 256)
                for (size_t r = 0; r < dim_; ++r) {
                    if ((r & cmask) && !(r & tmask)) {
                        const size_t r2 = r | tmask;
                        double* a_re = re_ + r * dim_;
                        double* a_im = im_ + r * dim_;
                        double* b_re = re_ + r2 * dim_;
                        double* b_im = im_ + r2 * dim_;
                        size_t c = 0;
#if defined(__AVX2__)
                        for (; c + 4 <= dim_; c += 4) {
                            const __m256d xr = _mm256_loadu_pd(a_re + c);
                            const __m256d yr = _mm256_loadu_pd(b_re + c);
                            _mm256_storeu_pd(a_re + c, yr);
                            _mm256_storeu_pd(b_re + c, xr);
                            const __m256d xi = _mm256_loadu_pd(a_im + c);
                            const __m256d yi = _mm256_loadu_pd(b_im + c);
                            _mm256_storeu_pd(a_im + c, yi);
                            _mm256_storeu_pd(b_im + c, xi);
                        }
#endif
                        for (; c < dim_; ++c) {
                            std::swap(a_re[c], b_re[c]);
                            std::swap(a_im[c], b_im[c]);
                        }
                    }
                }
                #pragma omp parallel for schedule(static) if (dim_ >= 256)
                for (size_t r = 0; r < dim_; ++r) {
                    double* row_re = re_ + r * dim_;
                    double* row_im = im_ + r * dim_;
                    for (size_t c = 0; c < dim_; ++c) {
                        if ((c & cmask) && !(c & tmask)) {
                            const size_t c2 = c | tmask;
                            std::swap(row_re[c], row_re[c2]);
                            std::swap(row_im[c], row_im[c2]);
                        }
                    }
                }
                break;
            }
            case GateType::CZ: {
                const size_t mask = (size_t{1} << g.q0) | (size_t{1} << g.q1);
                #pragma omp parallel for schedule(static) if (dim_ >= 256)
                for (size_t r = 0; r < dim_; ++r) {
                    const bool rh = (r & mask) == mask;
                    double* row_re = re_ + r * dim_;
                    double* row_im = im_ + r * dim_;
                    for (size_t c = 0; c < dim_; ++c) {
                        if (rh != ((c & mask) == mask)) {
                            row_re[c] = -row_re[c];
                            row_im[c] = -row_im[c];
                        }
                    }
                }
                break;
            }
            case GateType::CP: {
                const size_t mask = (size_t{1} << g.q0) | (size_t{1} << g.q1);
                const double cr = std::cos(g.angle);
                const double si = std::sin(g.angle);
                #pragma omp parallel for schedule(static) if (dim_ >= 256)
                for (size_t r = 0; r < dim_; ++r) {
                    const bool rh = (r & mask) == mask;
                    double* row_re = re_ + r * dim_;
                    double* row_im = im_ + r * dim_;
                    for (size_t c = 0; c < dim_; ++c) {
                        const bool ch = (c & mask) == mask;
                        if (rh && !ch) {
                            const double ar = row_re[c], ai = row_im[c];
                            row_re[c] = ar * cr - ai * si;
                            row_im[c] = ar * si + ai * cr;
                        } else if (!rh && ch) {
                            const double ar = row_re[c], ai = row_im[c];
                            row_re[c] = ar * cr + ai * si;
                            row_im[c] = -ar * si + ai * cr;
                        }
                    }
                }
                break;
            }
        }
    }

    // Exact block-vectorized Depolarizing channel on qubit q:
    //   rho'_{00} = (1 - 2p/3) rho_{00} + (2p/3) rho_{11}
    //   rho'_{11} = (2p/3) rho_{00} + (1 - 2p/3) rho_{11}
    //   rho'_{01} = (1 - 4p/3) rho_{01}, rho'_{10} = (1 - 4p/3) rho_{10}
    void apply_depolarizing(int q, double p) {
        const size_t stride = size_t{1} << q;
        const size_t step = stride << 1;
        const size_t n_pairs = dim_ >> 1;
        const double keep = 1.0 - (2.0 * p) / 3.0;
        const double swap_w = (2.0 * p) / 3.0;
        const double off_w = 1.0 - (4.0 * p) / 3.0;

#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vkeep = _mm256_set1_pd(keep);
        const __m256d vswap = _mm256_set1_pd(swap_w);
        const __m256d voff = _mm256_set1_pd(off_w);
#endif

        #pragma omp parallel for schedule(static) if (dim_ >= 256)
        for (size_t pair = 0; pair < n_pairs; ++pair) {
            const size_t block = pair / stride;
            const size_t rk = pair % stride;
            const size_t r0 = block * step + rk;
            const size_t r1 = r0 + stride;
            double* __restrict r0_re = re_ + r0 * dim_;
            double* __restrict r0_im = im_ + r0 * dim_;
            double* __restrict r1_re = re_ + r1 * dim_;
            double* __restrict r1_im = im_ + r1 * dim_;

            for (size_t base = 0; base < dim_; base += step) {
                size_t k = 0;
#if defined(__AVX2__) && defined(__FMA__)
                for (; k + 4 <= stride; k += 4) {
                    const size_t c0 = base + k;
                    const size_t c1 = c0 + stride;

                    const __m256d a_re = _mm256_loadu_pd(r0_re + c0);
                    const __m256d d_re = _mm256_loadu_pd(r1_re + c1);
                    _mm256_storeu_pd(r0_re + c0, _mm256_fmadd_pd(vkeep, a_re, _mm256_mul_pd(vswap, d_re)));
                    _mm256_storeu_pd(r1_re + c1, _mm256_fmadd_pd(vswap, a_re, _mm256_mul_pd(vkeep, d_re)));

                    const __m256d a_im = _mm256_loadu_pd(r0_im + c0);
                    const __m256d d_im = _mm256_loadu_pd(r1_im + c1);
                    _mm256_storeu_pd(r0_im + c0, _mm256_fmadd_pd(vkeep, a_im, _mm256_mul_pd(vswap, d_im)));
                    _mm256_storeu_pd(r1_im + c1, _mm256_fmadd_pd(vswap, a_im, _mm256_mul_pd(vkeep, d_im)));

                    _mm256_storeu_pd(r0_re + c1, _mm256_mul_pd(voff, _mm256_loadu_pd(r0_re + c1)));
                    _mm256_storeu_pd(r0_im + c1, _mm256_mul_pd(voff, _mm256_loadu_pd(r0_im + c1)));
                    _mm256_storeu_pd(r1_re + c0, _mm256_mul_pd(voff, _mm256_loadu_pd(r1_re + c0)));
                    _mm256_storeu_pd(r1_im + c0, _mm256_mul_pd(voff, _mm256_loadu_pd(r1_im + c0)));
                }
#endif
                for (; k < stride; ++k) {
                    const size_t c0 = base + k;
                    const size_t c1 = c0 + stride;
                    const double ar = r0_re[c0], dr = r1_re[c1];
                    r0_re[c0] = keep * ar + swap_w * dr;
                    r1_re[c1] = swap_w * ar + keep * dr;
                    const double ai = r0_im[c0], di = r1_im[c1];
                    r0_im[c0] = keep * ai + swap_w * di;
                    r1_im[c1] = swap_w * ai + keep * di;
                    r0_re[c1] *= off_w;
                    r0_im[c1] *= off_w;
                    r1_re[c0] *= off_w;
                    r1_im[c0] *= off_w;
                }
            }
        }
    }

    // Exact block-vectorized Amplitude-Damping (T1) channel on qubit q
    void apply_amplitude_damping(int q, double gamma) {
        const size_t stride = size_t{1} << q;
        const size_t step = stride << 1;
        const size_t n_pairs = dim_ >> 1;
        const double s = std::sqrt(std::max(0.0, 1.0 - gamma));
        const double om = 1.0 - gamma;

#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vg = _mm256_set1_pd(gamma);
        const __m256d vs = _mm256_set1_pd(s);
        const __m256d vom = _mm256_set1_pd(om);
#endif

        #pragma omp parallel for schedule(static) if (dim_ >= 256)
        for (size_t pair = 0; pair < n_pairs; ++pair) {
            const size_t block = pair / stride;
            const size_t rk = pair % stride;
            const size_t r0 = block * step + rk;
            const size_t r1 = r0 + stride;
            double* __restrict r0_re = re_ + r0 * dim_;
            double* __restrict r0_im = im_ + r0 * dim_;
            double* __restrict r1_re = re_ + r1 * dim_;
            double* __restrict r1_im = im_ + r1 * dim_;

            for (size_t base = 0; base < dim_; base += step) {
                size_t k = 0;
#if defined(__AVX2__) && defined(__FMA__)
                for (; k + 4 <= stride; k += 4) {
                    const size_t c0 = base + k;
                    const size_t c1 = c0 + stride;

                    const __m256d d_re = _mm256_loadu_pd(r1_re + c1);
                    const __m256d d_im = _mm256_loadu_pd(r1_im + c1);
                    _mm256_storeu_pd(r0_re + c0, _mm256_fmadd_pd(vg, d_re, _mm256_loadu_pd(r0_re + c0)));
                    _mm256_storeu_pd(r0_im + c0, _mm256_fmadd_pd(vg, d_im, _mm256_loadu_pd(r0_im + c0)));
                    _mm256_storeu_pd(r1_re + c1, _mm256_mul_pd(vom, d_re));
                    _mm256_storeu_pd(r1_im + c1, _mm256_mul_pd(vom, d_im));

                    _mm256_storeu_pd(r0_re + c1, _mm256_mul_pd(vs, _mm256_loadu_pd(r0_re + c1)));
                    _mm256_storeu_pd(r0_im + c1, _mm256_mul_pd(vs, _mm256_loadu_pd(r0_im + c1)));
                    _mm256_storeu_pd(r1_re + c0, _mm256_mul_pd(vs, _mm256_loadu_pd(r1_re + c0)));
                    _mm256_storeu_pd(r1_im + c0, _mm256_mul_pd(vs, _mm256_loadu_pd(r1_im + c0)));
                }
#endif
                for (; k < stride; ++k) {
                    const size_t c0 = base + k;
                    const size_t c1 = c0 + stride;
                    r0_re[c0] += gamma * r1_re[c1];
                    r0_im[c0] += gamma * r1_im[c1];
                    r1_re[c1] *= om;
                    r1_im[c1] *= om;
                    r0_re[c1] *= s;
                    r0_im[c1] *= s;
                    r1_re[c0] *= s;
                    r1_im[c0] *= s;
                }
            }
        }
    }

    // Exact block-vectorized Phase-Damping (T2) channel on qubit q
    void apply_phase_damping(int q, double lambda) {
        const size_t stride = size_t{1} << q;
        const size_t step = stride << 1;
        const double s = std::sqrt(std::max(0.0, 1.0 - lambda));

#if defined(__AVX2__)
        const __m256d vs = _mm256_set1_pd(s);
#endif

        #pragma omp parallel for schedule(static) if (dim_ >= 256)
        for (size_t r = 0; r < dim_; ++r) {
            const bool r_one = (r & stride) != 0;
            const size_t col_off = r_one ? 0 : stride;
            double* __restrict row_re = re_ + r * dim_;
            double* __restrict row_im = im_ + r * dim_;
            for (size_t base = 0; base < dim_; base += step) {
                size_t k = 0;
#if defined(__AVX2__)
                for (; k + 4 <= stride; k += 4) {
                    const size_t c = base + col_off + k;
                    _mm256_storeu_pd(row_re + c, _mm256_mul_pd(vs, _mm256_loadu_pd(row_re + c)));
                    _mm256_storeu_pd(row_im + c, _mm256_mul_pd(vs, _mm256_loadu_pd(row_im + c)));
                }
#endif
                for (; k < stride; ++k) {
                    const size_t c = base + col_off + k;
                    row_re[c] *= s;
                    row_im[c] *= s;
                }
            }
        }
    }

private:
    int n_ = 0;
    size_t dim_ = 0;
    size_t elems_ = 0;
    double* re_ = nullptr;
    double* im_ = nullptr;
};

struct NoisyBellResult {
    double fidelity = 0.0;
    double purity = 0.0;
    double trace_error = 0.0;
    double linf_vs_oracle = 0.0;
    bool oracle_passed = false;
};

// Prepare 2-qubit Bell state |Phi+>, apply Depolarizing + T1 + T2 on both qubits,
// compute exact fidelity F = <Phi+|rho|Phi+>, and validate against frozen v2 oracle.
inline NoisyBellResult run_noisy_bell_fidelity(
    double p_depol, double gamma_t1, double lambda_t2) {
    Avx2OmpDensityMatrix dm(2);
    dm.apply_gate(GateOp::h(0));
    dm.apply_gate(GateOp::cnot(0, 1));
    for (int q = 0; q < 2; ++q) {
        if (p_depol > 0.0) dm.apply_depolarizing(q, p_depol);
        if (gamma_t1 > 0.0) dm.apply_amplitude_damping(q, gamma_t1);
        if (lambda_t2 > 0.0) dm.apply_phase_damping(q, lambda_t2);
    }

    oracle_v2::OracleDensityMatrix ref(2);
    ref.apply_gate(GateOp::h(0));
    ref.apply_gate(GateOp::cnot(0, 1));
    for (int q = 0; q < 2; ++q) {
        if (p_depol > 0.0) ref.apply_depolarizing(q, p_depol);
        if (gamma_t1 > 0.0) ref.apply_amplitude_damping(q, gamma_t1);
        if (lambda_t2 > 0.0) ref.apply_phase_damping(q, lambda_t2);
    }

    const auto vr = oracle_v2::verify_density_matrix(dm.re(), dm.im(), dm.dim(), &ref);
    // |Phi+> = (|00> + |11>) / sqrt(2) -> indices 0 and 3
    // F = 0.5 * (rho[0,0] + rho[0,3] + rho[3,0] + rho[3,3])
    const double fid = 0.5 * (dm.re()[0 * 4 + 0] + dm.re()[0 * 4 + 3] +
                              dm.re()[3 * 4 + 0] + dm.re()[3 * 4 + 3]);
    return {fid, vr.purity, vr.trace_error, vr.linf_vs_oracle, vr.passed};
}

} // namespace ns_quantum::v4

#pragma once
// ============================================================================
// NorthStar-Quantum v1.0.0 — v1 AVX2+FMA+OpenMP 4-Core SoA Statevector
// ============================================================================
// High-performance FP64 statevector simulator featuring:
//   - 64-byte aligned Structure-of-Arrays (re[], im[]) layout
//   - Explicit AVX2 + FMA (__m256d) vectorized 1-qubit and 2-qubit kernels
//   - Dual-stride branchless 2-qubit CNOT/CZ/CP loops (visits only active 1/4)
//   - L2-resident cache-blocked gate batching for low qubits (q < 12)
//   - 4-core OpenMP static parallelization
// ============================================================================

#include "oracle/quantum_oracle.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

namespace ns_quantum::v1 {

using oracle::GateOp;
using oracle::GateType;

class AlignedDoubleArray {
public:
    AlignedDoubleArray() = default;
    explicit AlignedDoubleArray(size_t n) : size_(n) {
        if (n > 0) {
            const size_t padded = ((n + 7U) & ~size_t{7U});
            ptr_ = static_cast<double*>(
                ::operator new(padded * sizeof(double), std::align_val_t{64}));
            std::memset(ptr_, 0, padded * sizeof(double));
        }
    }
    ~AlignedDoubleArray() {
        if (ptr_) {
            ::operator delete(ptr_, std::align_val_t{64});
        }
    }
    AlignedDoubleArray(const AlignedDoubleArray&) = delete;
    AlignedDoubleArray& operator=(const AlignedDoubleArray&) = delete;
    AlignedDoubleArray(AlignedDoubleArray&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
        o.ptr_ = nullptr;
        o.size_ = 0;
    }
    AlignedDoubleArray& operator=(AlignedDoubleArray&& o) noexcept {
        if (this != &o) {
            if (ptr_) ::operator delete(ptr_, std::align_val_t{64});
            ptr_ = o.ptr_;
            size_ = o.size_;
            o.ptr_ = nullptr;
            o.size_ = 0;
        }
        return *this;
    }

    double* data() { return ptr_; }
    const double* data() const { return ptr_; }
    size_t size() const { return size_; }
    double& operator[](size_t i) { return ptr_[i]; }
    const double& operator[](size_t i) const { return ptr_[i]; }

private:
    double* ptr_ = nullptr;
    size_t size_ = 0;
};

class Avx2OmpStatevector {
public:
    static constexpr int kBlockQubits = 12; // 4096 amps = 64 KiB (re+im) per block

    explicit Avx2OmpStatevector(int n_qubits)
        : n_qubits_(n_qubits), dim_(size_t{1} << n_qubits), re_(dim_), im_(dim_) {
        re_[0] = 1.0;
    }

    int n_qubits() const { return n_qubits_; }
    size_t dim() const { return dim_; }
    const double* re() const { return re_.data(); }
    const double* im() const { return im_.data(); }
    double* re_mut() { return re_.data(); }
    double* im_mut() { return im_.data(); }

    void reset() {
        double* r = re_.data();
        double* m = im_.data();
#pragma omp parallel for schedule(static) if (dim_ >= 16384)
        for (size_t i = 0; i < dim_; ++i) {
            r[i] = 0.0;
            m[i] = 0.0;
        }
        r[0] = 1.0;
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

    void apply_gate(const GateOp& g) {
        apply_gate_range(re_.data(), im_.data(), 0, dim_, g, true);
    }

    void apply_circuit(const std::vector<GateOp>& circuit) {
        if (n_qubits_ <= kBlockQubits) {
            for (const auto& g : circuit) {
                apply_gate_range(re_.data(), im_.data(), 0, dim_, g, false);
            }
            return;
        }

        const size_t block_size = size_t{1} << kBlockQubits;
        const size_t num_blocks = dim_ >> kBlockQubits;
        const bool use_omp_global = (dim_ >= 32768);

        size_t idx = 0;
        while (idx < circuit.size()) {
            if (is_low_gate(circuit[idx])) {
                size_t end = idx;
                while (end < circuit.size() && is_low_gate(circuit[end])) {
                    ++end;
                }
                double* r = re_.data();
                double* m = im_.data();
#pragma omp parallel for schedule(static) if (use_omp_global)
                for (size_t b = 0; b < num_blocks; ++b) {
                    const size_t start = b * block_size;
                    const size_t stop = start + block_size;
                    for (size_t gi = idx; gi < end; ++gi) {
                        apply_gate_range(r, m, start, stop, circuit[gi], false);
                    }
                }
                idx = end;
            } else {
                apply_gate_range(re_.data(), im_.data(), 0, dim_, circuit[idx], use_omp_global);
                ++idx;
            }
        }
    }

private:
    static bool is_low_gate(const GateOp& g) {
        if (g.q0 >= kBlockQubits) return false;
        if (g.q1 >= 0 && g.q1 >= kBlockQubits) return false;
        return true;
    }

    static inline void avx2_u2_complex_chunk(
        double* __restrict r0, double* __restrict m0,
        double* __restrict r1, double* __restrict m1,
        size_t len,
        double u00r, double u00i, double u01r, double u01i,
        double u10r, double u10i, double u11r, double u11i) {
        const __m256d v00r = _mm256_set1_pd(u00r);
        const __m256d v00i = _mm256_set1_pd(u00i);
        const __m256d v01r = _mm256_set1_pd(u01r);
        const __m256d v01i = _mm256_set1_pd(u01i);
        const __m256d v10r = _mm256_set1_pd(u10r);
        const __m256d v10i = _mm256_set1_pd(u10i);
        const __m256d v11r = _mm256_set1_pd(u11r);
        const __m256d v11i = _mm256_set1_pd(u11i);
        for (size_t k = 0; k < len; k += 4) {
            const __m256d ar = _mm256_load_pd(r0 + k);
            const __m256d ai = _mm256_load_pd(m0 + k);
            const __m256d br = _mm256_load_pd(r1 + k);
            const __m256d bi = _mm256_load_pd(m1 + k);

            // na = u00*a + u01*b
            __m256d nar = _mm256_fmsub_pd(v00r, ar, _mm256_mul_pd(v00i, ai));
            nar = _mm256_fmadd_pd(v01r, br, nar);
            nar = _mm256_fnmadd_pd(v01i, bi, nar);

            __m256d nai = _mm256_fmadd_pd(v00r, ai, _mm256_mul_pd(v00i, ar));
            nai = _mm256_fmadd_pd(v01r, bi, nai);
            nai = _mm256_fmadd_pd(v01i, br, nai);

            // nb = u10*a + u11*b
            __m256d nbr = _mm256_fmsub_pd(v10r, ar, _mm256_mul_pd(v10i, ai));
            nbr = _mm256_fmadd_pd(v11r, br, nbr);
            nbr = _mm256_fnmadd_pd(v11i, bi, nbr);

            __m256d nbi = _mm256_fmadd_pd(v10r, ai, _mm256_mul_pd(v10i, ar));
            nbi = _mm256_fmadd_pd(v11r, bi, nbi);
            nbi = _mm256_fmadd_pd(v11i, br, nbi);

            _mm256_store_pd(r0 + k, nar);
            _mm256_store_pd(m0 + k, nai);
            _mm256_store_pd(r1 + k, nbr);
            _mm256_store_pd(m1 + k, nbi);
        }
    }

    static inline void avx2_hadamard_chunk(
        double* __restrict r0, double* __restrict m0,
        double* __restrict r1, double* __restrict m1, size_t len) {
        constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
        const __m256d vs = _mm256_set1_pd(kInvSqrt2);
        for (size_t k = 0; k < len; k += 4) {
            const __m256d ar = _mm256_load_pd(r0 + k);
            const __m256d ai = _mm256_load_pd(m0 + k);
            const __m256d br = _mm256_load_pd(r1 + k);
            const __m256d bi = _mm256_load_pd(m1 + k);
            _mm256_store_pd(r0 + k, _mm256_mul_pd(vs, _mm256_add_pd(ar, br)));
            _mm256_store_pd(m0 + k, _mm256_mul_pd(vs, _mm256_add_pd(ai, bi)));
            _mm256_store_pd(r1 + k, _mm256_mul_pd(vs, _mm256_sub_pd(ar, br)));
            _mm256_store_pd(m1 + k, _mm256_mul_pd(vs, _mm256_sub_pd(ai, bi)));
        }
    }

    static inline void avx2_ry_chunk(
        double* __restrict r0, double* __restrict m0,
        double* __restrict r1, double* __restrict m1,
        size_t len, double c, double s) {
        const __m256d vc = _mm256_set1_pd(c);
        const __m256d vs = _mm256_set1_pd(s);
        for (size_t k = 0; k < len; k += 4) {
            const __m256d ar = _mm256_load_pd(r0 + k);
            const __m256d ai = _mm256_load_pd(m0 + k);
            const __m256d br = _mm256_load_pd(r1 + k);
            const __m256d bi = _mm256_load_pd(m1 + k);
            _mm256_store_pd(r0 + k, _mm256_fnmadd_pd(vs, br, _mm256_mul_pd(vc, ar)));
            _mm256_store_pd(m0 + k, _mm256_fnmadd_pd(vs, bi, _mm256_mul_pd(vc, ai)));
            _mm256_store_pd(r1 + k, _mm256_fmadd_pd(vs, ar, _mm256_mul_pd(vc, br)));
            _mm256_store_pd(m1 + k, _mm256_fmadd_pd(vs, ai, _mm256_mul_pd(vc, bi)));
        }
    }

    static inline void avx2_rx_chunk(
        double* __restrict r0, double* __restrict m0,
        double* __restrict r1, double* __restrict m1,
        size_t len, double c, double s) {
        const __m256d vc = _mm256_set1_pd(c);
        const __m256d vs = _mm256_set1_pd(s);
        // RX: na = c*a - i*s*b = (c*ar + s*bi) + i(c*ai - s*br)
        //     nb = -i*s*a + c*b = (c*br + s*ai) + i(c*bi - s*ar)
        for (size_t k = 0; k < len; k += 4) {
            const __m256d ar = _mm256_load_pd(r0 + k);
            const __m256d ai = _mm256_load_pd(m0 + k);
            const __m256d br = _mm256_load_pd(r1 + k);
            const __m256d bi = _mm256_load_pd(m1 + k);
            _mm256_store_pd(r0 + k, _mm256_fmadd_pd(vc, ar, _mm256_mul_pd(vs, bi)));
            _mm256_store_pd(m0 + k, _mm256_fnmadd_pd(vs, br, _mm256_mul_pd(vc, ai)));
            _mm256_store_pd(r1 + k, _mm256_fmadd_pd(vc, br, _mm256_mul_pd(vs, ai)));
            _mm256_store_pd(m1 + k, _mm256_fnmadd_pd(vs, ar, _mm256_mul_pd(vc, bi)));
        }
    }

    static inline void avx2_phase_chunk(
        double* __restrict r, double* __restrict m, size_t len, double c, double s) {
        const __m256d vc = _mm256_set1_pd(c);
        const __m256d vs = _mm256_set1_pd(s);
        for (size_t k = 0; k < len; k += 4) {
            const __m256d ar = _mm256_load_pd(r + k);
            const __m256d ai = _mm256_load_pd(m + k);
            _mm256_store_pd(r + k, _mm256_fmsub_pd(ar, vc, _mm256_mul_pd(ai, vs)));
            _mm256_store_pd(m + k, _mm256_fmadd_pd(ar, vs, _mm256_mul_pd(ai, vc)));
        }
    }

    static inline void apply_u2_scalar_pair(
        double* __restrict r, double* __restrict m, size_t i0, size_t i1,
        double u00r, double u00i, double u01r, double u01i,
        double u10r, double u10i, double u11r, double u11i) {
        const double ar = r[i0], ai = m[i0];
        const double br = r[i1], bi = m[i1];
        r[i0] = (u00r * ar - u00i * ai) + (u01r * br - u01i * bi);
        m[i0] = (u00r * ai + u00i * ar) + (u01r * bi + u01i * br);
        r[i1] = (u10r * ar - u10i * ai) + (u11r * br - u11i * bi);
        m[i1] = (u10r * ai + u10i * ar) + (u11r * bi + u11i * br);
    }

    static void apply_gate_range(
        double* __restrict r, double* __restrict m,
        size_t start, size_t stop, const GateOp& g, bool use_omp) {
        constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
        constexpr double kPi = 3.141592653589793238462643383279502884;
        const size_t len = stop - start;

        switch (g.type) {
            case GateType::H: {
                const size_t stride = size_t{1} << g.q0;
                const size_t step = stride << 1;
                if (stride >= 4) {
                    const size_t n_blocks = len / step;
                    if (use_omp && n_blocks < 4) {
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            const size_t chunks = stride / 4;
#pragma omp parallel for schedule(static)
                            for (size_t ch = 0; ch < chunks; ++ch) {
                                const size_t off = ch * 4;
                                avx2_hadamard_chunk(r + base + off, m + base + off,
                                                    r + base + stride + off,
                                                    m + base + stride + off, 4);
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            avx2_hadamard_chunk(r + base, m + base, r + base + stride,
                                                m + base + stride, stride);
                        }
                    }
                } else {
                    for (size_t base = start; base < stop; base += step) {
                        for (size_t k = 0; k < stride; ++k) {
                            const size_t i0 = base + k, i1 = i0 + stride;
                            const double ar = r[i0], ai = m[i0], br = r[i1], bi = m[i1];
                            r[i0] = kInvSqrt2 * (ar + br);
                            m[i0] = kInvSqrt2 * (ai + bi);
                            r[i1] = kInvSqrt2 * (ar - br);
                            m[i1] = kInvSqrt2 * (ai - bi);
                        }
                    }
                }
                break;
            }
            case GateType::RY: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                const size_t stride = size_t{1} << g.q0;
                const size_t step = stride << 1;
                if (stride >= 4) {
                    const size_t n_blocks = len / step;
                    if (use_omp && n_blocks < 4) {
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            const size_t chunks = stride / 4;
#pragma omp parallel for schedule(static)
                            for (size_t ch = 0; ch < chunks; ++ch) {
                                const size_t off = ch * 4;
                                avx2_ry_chunk(r + base + off, m + base + off,
                                              r + base + stride + off,
                                              m + base + stride + off, 4, c, s);
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            avx2_ry_chunk(r + base, m + base, r + base + stride,
                                          m + base + stride, stride, c, s);
                        }
                    }
                } else {
                    for (size_t base = start; base < stop; base += step) {
                        for (size_t k = 0; k < stride; ++k) {
                            const size_t i0 = base + k, i1 = i0 + stride;
                            const double ar = r[i0], ai = m[i0], br = r[i1], bi = m[i1];
                            r[i0] = c * ar - s * br;
                            m[i0] = c * ai - s * bi;
                            r[i1] = s * ar + c * br;
                            m[i1] = s * ai + c * bi;
                        }
                    }
                }
                break;
            }
            case GateType::RX: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                const size_t stride = size_t{1} << g.q0;
                const size_t step = stride << 1;
                if (stride >= 4) {
                    const size_t n_blocks = len / step;
                    if (use_omp && n_blocks < 4) {
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            const size_t chunks = stride / 4;
#pragma omp parallel for schedule(static)
                            for (size_t ch = 0; ch < chunks; ++ch) {
                                const size_t off = ch * 4;
                                avx2_rx_chunk(r + base + off, m + base + off,
                                              r + base + stride + off,
                                              m + base + stride + off, 4, c, s);
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            avx2_rx_chunk(r + base, m + base, r + base + stride,
                                          m + base + stride, stride, c, s);
                        }
                    }
                } else {
                    for (size_t base = start; base < stop; base += step) {
                        for (size_t k = 0; k < stride; ++k) {
                            const size_t i0 = base + k, i1 = i0 + stride;
                            const double ar = r[i0], ai = m[i0], br = r[i1], bi = m[i1];
                            r[i0] = c * ar + s * bi;
                            m[i0] = c * ai - s * br;
                            r[i1] = c * br + s * ai;
                            m[i1] = c * bi - s * ar;
                        }
                    }
                }
                break;
            }
            case GateType::RZ: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                const size_t stride = size_t{1} << g.q0;
                const size_t step = stride << 1;
                if (stride >= 4) {
                    const size_t n_blocks = len / step;
                    if (use_omp && n_blocks < 4) {
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            const size_t chunks = stride / 4;
#pragma omp parallel for schedule(static)
                            for (size_t ch = 0; ch < chunks; ++ch) {
                                const size_t off = ch * 4;
                                avx2_phase_chunk(r + base + off, m + base + off, 4, c, -s);
                                avx2_phase_chunk(r + base + stride + off, m + base + stride + off,
                                                 4, c, s);
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            avx2_phase_chunk(r + base, m + base, stride, c, -s);
                            avx2_phase_chunk(r + base + stride, m + base + stride, stride, c, s);
                        }
                    }
                } else {
                    for (size_t base = start; base < stop; base += step) {
                        for (size_t k = 0; k < stride; ++k) {
                            const size_t i0 = base + k, i1 = i0 + stride;
                            const double ar = r[i0], ai = m[i0], br = r[i1], bi = m[i1];
                            r[i0] = ar * c + ai * s;
                            m[i0] = -ar * s + ai * c;
                            r[i1] = br * c - bi * s;
                            m[i1] = br * s + bi * c;
                        }
                    }
                }
                break;
            }
            case GateType::T:
            case GateType::S:
            case GateType::Z: {
                double c = -1.0, s = 0.0;
                if (g.type == GateType::S) { c = 0.0; s = 1.0; }
                else if (g.type == GateType::T) {
                    c = std::cos(kPi / 4.0);
                    s = std::sin(kPi / 4.0);
                }
                const size_t stride = size_t{1} << g.q0;
                const size_t step = stride << 1;
                if (stride >= 4) {
                    const size_t n_blocks = len / step;
                    if (use_omp && n_blocks < 4) {
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step + stride;
                            const size_t chunks = stride / 4;
#pragma omp parallel for schedule(static)
                            for (size_t ch = 0; ch < chunks; ++ch) {
                                avx2_phase_chunk(r + base + ch * 4, m + base + ch * 4, 4, c, s);
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step + stride;
                            avx2_phase_chunk(r + base, m + base, stride, c, s);
                        }
                    }
                } else {
                    for (size_t base = start; base < stop; base += step) {
                        for (size_t k = 0; k < stride; ++k) {
                            const size_t i1 = base + k + stride;
                            const double br = r[i1], bi = m[i1];
                            r[i1] = br * c - bi * s;
                            m[i1] = br * s + bi * c;
                        }
                    }
                }
                break;
            }
            case GateType::X:
            case GateType::Y: {
                const double u01r = (g.type == GateType::X) ? 1.0 : 0.0;
                const double u01i = (g.type == GateType::X) ? 0.0 : -1.0;
                const double u10r = (g.type == GateType::X) ? 1.0 : 0.0;
                const double u10i = (g.type == GateType::X) ? 0.0 : 1.0;
                const size_t stride = size_t{1} << g.q0;
                const size_t step = stride << 1;
                if (stride >= 4) {
                    const size_t n_blocks = len / step;
                    if (use_omp && n_blocks < 4) {
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            const size_t chunks = stride / 4;
#pragma omp parallel for schedule(static)
                            for (size_t ch = 0; ch < chunks; ++ch) {
                                const size_t off = ch * 4;
                                avx2_u2_complex_chunk(r + base + off, m + base + off,
                                                      r + base + stride + off,
                                                      m + base + stride + off, 4,
                                                      0.0, 0.0, u01r, u01i, u10r, u10i, 0.0, 0.0);
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t b = 0; b < n_blocks; ++b) {
                            const size_t base = start + b * step;
                            avx2_u2_complex_chunk(r + base, m + base, r + base + stride,
                                                  m + base + stride, stride,
                                                  0.0, 0.0, u01r, u01i, u10r, u10i, 0.0, 0.0);
                        }
                    }
                } else {
                    for (size_t base = start; base < stop; base += step) {
                        for (size_t k = 0; k < stride; ++k) {
                            apply_u2_scalar_pair(r, m, base + k, base + k + stride,
                                                 0.0, 0.0, u01r, u01i, u10r, u10i, 0.0, 0.0);
                        }
                    }
                }
                break;
            }
            case GateType::CNOT: {
                const int lo = std::min(g.q0, g.q1);
                const int hi = std::max(g.q0, g.q1);
                const size_t tmask = size_t{1} << g.q1;
                const size_t cmask = size_t{1} << g.q0;
                const size_t lo_stride = size_t{1} << lo;
                const size_t hi_stride = size_t{1} << hi;
                const size_t lo_step = lo_stride << 1;
                const size_t hi_step = hi_stride << 1;
                const size_t n_hi = len / hi_step;
                const size_t fixed_offset = cmask; // ctrl=1, tgt=0

                if (lo_stride >= 4) {
                    if (use_omp && n_hi < 4) {
                        const size_t n_mid = hi_stride / lo_step;
                        for (size_t bh = 0; bh < n_hi; ++bh) {
                            const size_t base_hi = start + bh * hi_step + fixed_offset;
#pragma omp parallel for schedule(static)
                            for (size_t bm = 0; bm < n_mid; ++bm) {
                                const size_t idx0 = base_hi + bm * lo_step;
                                const size_t idx1 = idx0 | tmask;
                                for (size_t k = 0; k < lo_stride; k += 4) {
                                    const __m256d r0 = _mm256_load_pd(r + idx0 + k);
                                    const __m256d r1 = _mm256_load_pd(r + idx1 + k);
                                    const __m256d m0 = _mm256_load_pd(m + idx0 + k);
                                    const __m256d m1 = _mm256_load_pd(m + idx1 + k);
                                    _mm256_store_pd(r + idx0 + k, r1);
                                    _mm256_store_pd(r + idx1 + k, r0);
                                    _mm256_store_pd(m + idx0 + k, m1);
                                    _mm256_store_pd(m + idx1 + k, m0);
                                }
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t bh = 0; bh < n_hi; ++bh) {
                            const size_t base_hi = start + bh * hi_step + fixed_offset;
                            for (size_t off_mid = 0; off_mid < hi_stride; off_mid += lo_step) {
                                const size_t idx0 = base_hi + off_mid;
                                const size_t idx1 = idx0 | tmask;
                                for (size_t k = 0; k < lo_stride; k += 4) {
                                    const __m256d r0 = _mm256_load_pd(r + idx0 + k);
                                    const __m256d r1 = _mm256_load_pd(r + idx1 + k);
                                    const __m256d m0 = _mm256_load_pd(m + idx0 + k);
                                    const __m256d m1 = _mm256_load_pd(m + idx1 + k);
                                    _mm256_store_pd(r + idx0 + k, r1);
                                    _mm256_store_pd(r + idx1 + k, r0);
                                    _mm256_store_pd(m + idx0 + k, m1);
                                    _mm256_store_pd(m + idx1 + k, m0);
                                }
                            }
                        }
                    }
                } else {
                    if (use_omp && n_hi < 4) {
                        const size_t n_mid = hi_stride / lo_step;
                        for (size_t bh = 0; bh < n_hi; ++bh) {
                            const size_t base_hi = start + bh * hi_step + fixed_offset;
#pragma omp parallel for schedule(static)
                            for (size_t bm = 0; bm < n_mid; ++bm) {
                                const size_t idx0 = base_hi + bm * lo_step;
                                const size_t idx1 = idx0 | tmask;
                                for (size_t k = 0; k < lo_stride; ++k) {
                                    std::swap(r[idx0 + k], r[idx1 + k]);
                                    std::swap(m[idx0 + k], m[idx1 + k]);
                                }
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t bh = 0; bh < n_hi; ++bh) {
                            const size_t base_hi = start + bh * hi_step + fixed_offset;
                            for (size_t off_mid = 0; off_mid < hi_stride; off_mid += lo_step) {
                                const size_t idx0 = base_hi + off_mid;
                                const size_t idx1 = idx0 | tmask;
                                for (size_t k = 0; k < lo_stride; ++k) {
                                    std::swap(r[idx0 + k], r[idx1 + k]);
                                    std::swap(m[idx0 + k], m[idx1 + k]);
                                }
                            }
                        }
                    }
                }
                break;
            }
            case GateType::CZ:
            case GateType::CP: {
                const double c = (g.type == GateType::CZ) ? -1.0 : std::cos(g.angle);
                const double s = (g.type == GateType::CZ) ? 0.0 : std::sin(g.angle);
                const int lo = std::min(g.q0, g.q1);
                const int hi = std::max(g.q0, g.q1);
                const size_t both = (size_t{1} << g.q0) | (size_t{1} << g.q1);
                const size_t lo_stride = size_t{1} << lo;
                const size_t hi_stride = size_t{1} << hi;
                const size_t lo_step = lo_stride << 1;
                const size_t hi_step = hi_stride << 1;
                const size_t n_hi = len / hi_step;

                if (lo_stride >= 4) {
                    if (use_omp && n_hi < 4) {
                        const size_t n_mid = hi_stride / lo_step;
                        for (size_t bh = 0; bh < n_hi; ++bh) {
                            const size_t base_hi = start + bh * hi_step + both;
#pragma omp parallel for schedule(static)
                            for (size_t bm = 0; bm < n_mid; ++bm) {
                                const size_t idx = base_hi + bm * lo_step;
                                avx2_phase_chunk(r + idx, m + idx, lo_stride, c, s);
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t bh = 0; bh < n_hi; ++bh) {
                            const size_t base_hi = start + bh * hi_step + both;
                            for (size_t off_mid = 0; off_mid < hi_stride; off_mid += lo_step) {
                                const size_t idx = base_hi + off_mid;
                                avx2_phase_chunk(r + idx, m + idx, lo_stride, c, s);
                            }
                        }
                    }
                } else {
                    if (use_omp && n_hi < 4) {
                        const size_t n_mid = hi_stride / lo_step;
                        for (size_t bh = 0; bh < n_hi; ++bh) {
                            const size_t base_hi = start + bh * hi_step + both;
#pragma omp parallel for schedule(static)
                            for (size_t bm = 0; bm < n_mid; ++bm) {
                                const size_t idx = base_hi + bm * lo_step;
                                for (size_t k = 0; k < lo_stride; ++k) {
                                    const double br = r[idx + k], bi = m[idx + k];
                                    r[idx + k] = br * c - bi * s;
                                    m[idx + k] = br * s + bi * c;
                                }
                            }
                        }
                    } else {
#pragma omp parallel for schedule(static) if (use_omp)
                        for (size_t bh = 0; bh < n_hi; ++bh) {
                            const size_t base_hi = start + bh * hi_step + both;
                            for (size_t off_mid = 0; off_mid < hi_stride; off_mid += lo_step) {
                                const size_t idx = base_hi + off_mid;
                                for (size_t k = 0; k < lo_stride; ++k) {
                                    const double br = r[idx + k], bi = m[idx + k];
                                    r[idx + k] = br * c - bi * s;
                                    m[idx + k] = br * s + bi * c;
                                }
                            }
                        }
                    }
                }
                break;
            }
        }
    }

    int n_qubits_;
    size_t dim_;
    AlignedDoubleArray re_;
    AlignedDoubleArray im_;
};

} // namespace ns_quantum::v1

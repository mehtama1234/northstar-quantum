#pragma once
// ============================================================================
// NorthStar-Quantum v1.0.0 — v2 Bit-Packed AVX2/uint64 CHP Stabilizer Simulator
// ============================================================================
// Exact Aaronson-Gottesman CHP Clifford stabilizer simulator with:
//   - Bit-packed 64-bit word tableau padded to 256-bit (4 x uint64_t) AVX2 stride
//   - Bit-parallel popcount phase accumulation + AVX2 _mm256_xor_si256 rowsum
//   - Exact deterministic & random Z-basis measurement and <Z_q> expectation
//   - Scales smoothly to n = 64, 256, 1,024+ qubits in milliseconds
// ============================================================================

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

namespace ns_quantum::v2 {

class StabilizerCHP {
public:
    explicit StabilizerCHP(int n_qubits)
        : n_(n_qubits),
          n_words_((static_cast<size_t>(n_qubits) + 63U) / 64U),
          stride_((n_words_ + 3U) & ~size_t{3U}), // 256-bit AVX2 aligned row stride
          n_rows_(static_cast<size_t>(2 * n_qubits + 1)),
          r_(n_rows_, 0) {
        if (n_qubits < 1) {
            throw std::invalid_argument("StabilizerCHP: n_qubits must be >= 1");
        }
        const size_t total_words = n_rows_ * stride_;
        x_ = static_cast<uint64_t*>(
            ::operator new(total_words * sizeof(uint64_t), std::align_val_t{64}));
        z_ = static_cast<uint64_t*>(
            ::operator new(total_words * sizeof(uint64_t), std::align_val_t{64}));
        reset();
    }

    ~StabilizerCHP() {
        ::operator delete(x_, std::align_val_t{64});
        ::operator delete(z_, std::align_val_t{64});
    }

    StabilizerCHP(const StabilizerCHP&) = delete;
    StabilizerCHP& operator=(const StabilizerCHP&) = delete;

    int n_qubits() const { return n_; }

    void reset() {
        const size_t total_words = n_rows_ * stride_;
        std::memset(x_, 0, total_words * sizeof(uint64_t));
        std::memset(z_, 0, total_words * sizeof(uint64_t));
        std::fill(r_.begin(), r_.end(), uint8_t{0});
        for (int i = 0; i < n_; ++i) {
            const size_t w = static_cast<size_t>(i) >> 6U;
            const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(i) & 63U);
            // Destabilizer i = X_i
            x_[static_cast<size_t>(i) * stride_ + w] = mask;
            // Stabilizer i (row n + i) = Z_i
            z_[static_cast<size_t>(n_ + i) * stride_ + w] = mask;
        }
    }

    void h(int a) {
        const size_t w = static_cast<size_t>(a) >> 6U;
        const unsigned bit = static_cast<unsigned>(a) & 63U;
        const uint64_t mask = uint64_t{1} << bit;
        const size_t lim = static_cast<size_t>(2 * n_);
        for (size_t i = 0; i < lim; ++i) {
            uint64_t& xw = x_[i * stride_ + w];
            uint64_t& zw = z_[i * stride_ + w];
            const uint64_t xb = (xw >> bit) & 1ULL;
            const uint64_t zb = (zw >> bit) & 1ULL;
            r_[i] ^= static_cast<uint8_t>(xb & zb);
            if (xb != zb) {
                xw ^= mask;
                zw ^= mask;
            }
        }
    }

    void s(int a) {
        const size_t w = static_cast<size_t>(a) >> 6U;
        const unsigned bit = static_cast<unsigned>(a) & 63U;
        const uint64_t mask = uint64_t{1} << bit;
        const size_t lim = static_cast<size_t>(2 * n_);
        for (size_t i = 0; i < lim; ++i) {
            const uint64_t xw = x_[i * stride_ + w];
            uint64_t& zw = z_[i * stride_ + w];
            const uint64_t xb = (xw >> bit) & 1ULL;
            const uint64_t zb = (zw >> bit) & 1ULL;
            r_[i] ^= static_cast<uint8_t>(xb & zb);
            if (xb) {
                zw ^= mask;
            }
        }
    }

    void x(int a) {
        const size_t w = static_cast<size_t>(a) >> 6U;
        const unsigned bit = static_cast<unsigned>(a) & 63U;
        const size_t lim = static_cast<size_t>(2 * n_);
        for (size_t i = 0; i < lim; ++i) {
            r_[i] ^= static_cast<uint8_t>((z_[i * stride_ + w] >> bit) & 1ULL);
        }
    }

    void z(int a) {
        const size_t w = static_cast<size_t>(a) >> 6U;
        const unsigned bit = static_cast<unsigned>(a) & 63U;
        const size_t lim = static_cast<size_t>(2 * n_);
        for (size_t i = 0; i < lim; ++i) {
            r_[i] ^= static_cast<uint8_t>((x_[i * stride_ + w] >> bit) & 1ULL);
        }
    }

    void y(int a) {
        const size_t w = static_cast<size_t>(a) >> 6U;
        const unsigned bit = static_cast<unsigned>(a) & 63U;
        const size_t lim = static_cast<size_t>(2 * n_);
        for (size_t i = 0; i < lim; ++i) {
            const uint64_t xb = (x_[i * stride_ + w] >> bit) & 1ULL;
            const uint64_t zb = (z_[i * stride_ + w] >> bit) & 1ULL;
            r_[i] ^= static_cast<uint8_t>(xb ^ zb);
        }
    }

    void cnot(int a, int b) {
        const size_t wa = static_cast<size_t>(a) >> 6U;
        const unsigned ba = static_cast<unsigned>(a) & 63U;
        const uint64_t ma = uint64_t{1} << ba;
        const size_t wb = static_cast<size_t>(b) >> 6U;
        const unsigned bb = static_cast<unsigned>(b) & 63U;
        const uint64_t mb = uint64_t{1} << bb;
        const size_t lim = static_cast<size_t>(2 * n_);
        for (size_t i = 0; i < lim; ++i) {
            const size_t row = i * stride_;
            const uint64_t x_ia = (x_[row + wa] >> ba) & 1ULL;
            const uint64_t z_ia = (z_[row + wa] >> ba) & 1ULL;
            const uint64_t x_ib = (x_[row + wb] >> bb) & 1ULL;
            const uint64_t z_ib = (z_[row + wb] >> bb) & 1ULL;
            r_[i] ^= static_cast<uint8_t>(x_ia & z_ib & (x_ib ^ z_ia ^ 1ULL));
            if (x_ia) x_[row + wb] ^= mb;
            if (z_ib) z_[row + wa] ^= ma;
        }
    }

    void cz(int a, int b) {
        h(b);
        cnot(a, b);
        h(b);
    }

    // Exact <Z_a> expectation value: returns -1, 0, or +1 without mutating state.
    int expectation_z(int a) {
        const size_t w = static_cast<size_t>(a) >> 6U;
        const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(a) & 63U);
        // Check if any stabilizer row p in [n, 2n) anticommutes with Z_a (x[p, a] == 1)
        for (size_t p = static_cast<size_t>(n_); p < static_cast<size_t>(2 * n_); ++p) {
            if (x_[p * stride_ + w] & mask) {
                return 0; // Random 50/50 -> <Z_a> == 0
            }
        }
        // Deterministic outcome: multiply stabilizer rows (i + n) for all i in [0, n) with x[i, a] == 1
        const size_t scratch = static_cast<size_t>(2 * n_);
        std::memset(x_ + scratch * stride_, 0, stride_ * sizeof(uint64_t));
        std::memset(z_ + scratch * stride_, 0, stride_ * sizeof(uint64_t));
        r_[scratch] = 0;
        for (size_t i = 0; i < static_cast<size_t>(n_); ++i) {
            if (x_[i * stride_ + w] & mask) {
                rowsum(scratch, i + static_cast<size_t>(n_));
            }
        }
        return (r_[scratch] == 0) ? 1 : -1;
    }

    // Projective Z-basis measurement of qubit a; returns 0 or 1.
    int measure_z(int a, std::mt19937_64& rng) {
        const size_t w = static_cast<size_t>(a) >> 6U;
        const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(a) & 63U);
        size_t p = static_cast<size_t>(2 * n_);
        for (size_t row = static_cast<size_t>(n_); row < static_cast<size_t>(2 * n_); ++row) {
            if (x_[row * stride_ + w] & mask) {
                p = row;
                break;
            }
        }

        if (p < static_cast<size_t>(2 * n_)) {
            // Random outcome
            const size_t lim = static_cast<size_t>(2 * n_);
            for (size_t i = 0; i < lim; ++i) {
                if (i != p && (x_[i * stride_ + w] & mask)) {
                    rowsum(i, p);
                }
            }
            // Move row p into destabilizer (p - n)
            const size_t dest = p - static_cast<size_t>(n_);
            std::memcpy(x_ + dest * stride_, x_ + p * stride_, stride_ * sizeof(uint64_t));
            std::memcpy(z_ + dest * stride_, z_ + p * stride_, stride_ * sizeof(uint64_t));
            r_[dest] = r_[p];

            // Set stabilizer p to ±Z_a
            std::memset(x_ + p * stride_, 0, stride_ * sizeof(uint64_t));
            std::memset(z_ + p * stride_, 0, stride_ * sizeof(uint64_t));
            z_[p * stride_ + w] = mask;
            const uint8_t outcome = static_cast<uint8_t>(rng() & 1ULL);
            r_[p] = outcome;
            return static_cast<int>(outcome);
        } else {
            // Deterministic outcome
            const int exp_val = expectation_z(a);
            return (exp_val == 1) ? 0 : 1;
        }
    }

private:
    // Exact Aaronson-Gottesman rowsum: row h <- row h * row i (with phase update)
    void rowsum(size_t h, size_t i) {
        uint64_t* __restrict xh = x_ + h * stride_;
        uint64_t* __restrict zh = z_ + h * stride_;
        const uint64_t* __restrict xi = x_ + i * stride_;
        const uint64_t* __restrict zi = z_ + i * stride_;

        int sum_g = 0;
        for (size_t w = 0; w < n_words_; ++w) {
            const uint64_t x1 = xi[w];
            const uint64_t z1 = zi[w];
            const uint64_t x2 = xh[w];
            const uint64_t z2 = zh[w];

            const uint64_t pos =
                (x1 & z1 & ~x2 & z2) |
                (x1 & ~z1 & x2 & z2) |
                (~x1 & z1 & x2 & ~z2);
            const uint64_t neg =
                (x1 & z1 & x2 & ~z2) |
                (x1 & ~z1 & ~x2 & z2) |
                (~x1 & z1 & x2 & z2);

            sum_g += __builtin_popcountll(pos) - __builtin_popcountll(neg);
        }

        const int total = 2 * static_cast<int>(r_[h]) + 2 * static_cast<int>(r_[i]) + sum_g;
        const int mod4 = ((total % 4) + 4) % 4;
        r_[h] = (mod4 == 2) ? 1 : 0;

        // AVX2 256-bit vectorized XOR update of row h
        for (size_t w = 0; w < stride_; w += 4) {
            const __m256i vxh = _mm256_load_si256(reinterpret_cast<const __m256i*>(xh + w));
            const __m256i vxi = _mm256_load_si256(reinterpret_cast<const __m256i*>(xi + w));
            const __m256i vzh = _mm256_load_si256(reinterpret_cast<const __m256i*>(zh + w));
            const __m256i vzi = _mm256_load_si256(reinterpret_cast<const __m256i*>(zi + w));
            _mm256_store_si256(reinterpret_cast<__m256i*>(xh + w), _mm256_xor_si256(vxh, vxi));
            _mm256_store_si256(reinterpret_cast<__m256i*>(zh + w), _mm256_xor_si256(vzh, vzi));
        }
    }

    int n_;
    size_t n_words_;
    size_t stride_;
    size_t n_rows_;
    uint64_t* x_ = nullptr;
    uint64_t* z_ = nullptr;
    std::vector<uint8_t> r_;
};

} // namespace ns_quantum::v2

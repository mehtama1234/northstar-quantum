#pragma once
// ============================================================================
// NorthStar-Quantum v6.0.0 — v16 Fault-Tolerant Lattice-Surgery CNOT Simulator
// ============================================================================
// Exact symplectic CHP Clifford stabilizer simulation of rotated surface-code
// lattice-surgery logical CNOT (Horsman et al. NJP 2012 / Litinski 2019):
//   - Two rotated distance-d (d = 3, 5, 7) surface-code patches (Control & Target)
//     plus a d-qubit routing ancilla seam: N = 2*d^2 + d physical qubits
//     (d=3 -> N=21, d=5 -> N=55, d=7 -> N=105 physical qubits)
//   - Bit-packed AVX2/uint64 Aaronson-Gottesman CHP stabilizer tableau with
//     exact arbitrary multi-qubit Pauli projective measurement & expectation
//   - Full fault-tolerant protocol:
//       1. Prepare Control (|0_L>, |1_L>, or |+_L>), Target (|0_L> or |1_L>),
//          and Ancilla seam (|+_L> GHZ) in the +1 stabilizer codespace
//       2. ZZ Merge & Split (Control + Ancilla): measure Z_C Z_A -> m_zz
//       3. XX Merge & Split (Ancilla + Target):  measure X_A X_T -> m_xx
//       4. Ancilla Split Readout:                measure Z_A     -> m_z
//       5. Physical Weight-d Pauli Frame Feedforward:
//            apply X_T if (m_zz ^ m_z) == 1
//            apply Z_C if m_xx == 1
//   - Verifies all 4 computational basis states + |+0> Bell state (<Z1Z2>=+1,
//     <X1X2>=+1, <Z1>=0, <Z2>=0) and 100% post-split stabilizer invariance
//     against the frozen v6 oracle across randomized OpenMP shots.
// ============================================================================

#include "oracle/quantum_v6_oracle.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

namespace ns_quantum::v16 {

namespace detail {

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

} // namespace detail

// Bit-packed AVX2/uint64 CHP Stabilizer Tableau with arbitrary multi-qubit Pauli ops
class StabilizerTableau {
public:
    explicit StabilizerTableau(int n_qubits)
        : n_(n_qubits),
          n_words_((static_cast<std::size_t>(n_qubits) + 63U) / 64U),
          stride_((n_words_ + 3U) & ~std::size_t{3U}),
          n_rows_(static_cast<std::size_t>(2 * n_qubits + 1)),
          r_(n_rows_, 0),
          px_(stride_, 0),
          pz_(stride_, 0) {
        if (n_qubits < 1) {
            throw std::invalid_argument("StabilizerTableau: n_qubits must be >= 1");
        }
        const std::size_t total_words = n_rows_ * stride_;
        x_ = static_cast<uint64_t*>(
            ::operator new(total_words * sizeof(uint64_t), std::align_val_t{64}));
        z_ = static_cast<uint64_t*>(
            ::operator new(total_words * sizeof(uint64_t), std::align_val_t{64}));
        reset();
    }

    ~StabilizerTableau() {
        ::operator delete(x_, std::align_val_t{64});
        ::operator delete(z_, std::align_val_t{64});
    }

    StabilizerTableau(const StabilizerTableau&) = delete;
    StabilizerTableau& operator=(const StabilizerTableau&) = delete;

    void reset() {
        const std::size_t total_words = n_rows_ * stride_;
        std::memset(x_, 0, total_words * sizeof(uint64_t));
        std::memset(z_, 0, total_words * sizeof(uint64_t));
        std::fill(r_.begin(), r_.end(), uint8_t{0});
        for (int i = 0; i < n_; ++i) {
            const std::size_t w = static_cast<std::size_t>(i) >> 6U;
            const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(i) & 63U);
            x_[static_cast<std::size_t>(i) * stride_ + w] = mask;
            z_[static_cast<std::size_t>(n_ + i) * stride_ + w] = mask;
        }
    }

    void h(int a) {
        const std::size_t w = static_cast<std::size_t>(a) >> 6U;
        const unsigned bit = static_cast<unsigned>(a) & 63U;
        const uint64_t mask = uint64_t{1} << bit;
        const std::size_t lim = static_cast<std::size_t>(2 * n_);
        for (std::size_t i = 0; i < lim; ++i) {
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

    void x(int a) {
        const std::size_t w = static_cast<std::size_t>(a) >> 6U;
        const unsigned bit = static_cast<unsigned>(a) & 63U;
        const std::size_t lim = static_cast<std::size_t>(2 * n_);
        for (std::size_t i = 0; i < lim; ++i) {
            r_[i] ^= static_cast<uint8_t>((z_[i * stride_ + w] >> bit) & 1ULL);
        }
    }

    void z(int a) {
        const std::size_t w = static_cast<std::size_t>(a) >> 6U;
        const unsigned bit = static_cast<unsigned>(a) & 63U;
        const std::size_t lim = static_cast<std::size_t>(2 * n_);
        for (std::size_t i = 0; i < lim; ++i) {
            r_[i] ^= static_cast<uint8_t>((x_[i * stride_ + w] >> bit) & 1ULL);
        }
    }

    void cnot(int a, int b) {
        const std::size_t wa = static_cast<std::size_t>(a) >> 6U;
        const unsigned ba = static_cast<unsigned>(a) & 63U;
        const uint64_t ma = uint64_t{1} << ba;
        const std::size_t wb = static_cast<std::size_t>(b) >> 6U;
        const unsigned bb = static_cast<unsigned>(b) & 63U;
        const uint64_t mb = uint64_t{1} << bb;
        const std::size_t lim = static_cast<std::size_t>(2 * n_);
        for (std::size_t i = 0; i < lim; ++i) {
            const std::size_t row = i * stride_;
            const uint64_t x_ia = (x_[row + wa] >> ba) & 1ULL;
            const uint64_t z_ia = (z_[row + wa] >> ba) & 1ULL;
            const uint64_t x_ib = (x_[row + wb] >> bb) & 1ULL;
            const uint64_t z_ib = (z_[row + wb] >> bb) & 1ULL;
            r_[i] ^= static_cast<uint8_t>(x_ia & z_ib & (x_ib ^ z_ia ^ 1ULL));
            if (x_ia) x_[row + wb] ^= mb;
            if (z_ib) z_[row + wa] ^= ma;
        }
    }

    void apply_pauli(const oracle_v6::PauliString& p) {
        for (int i = 0; i < n_; ++i) {
            if (p.x[i]) x(i);
            if (p.z[i]) z(i);
        }
    }

    // Exact expectation value of any Hermitian Pauli string P: returns -1, 0, or +1
    int expectation_pauli(const oracle_v6::PauliString& p) {
        pack_pauli(p);
        for (std::size_t row = static_cast<std::size_t>(n_); row < static_cast<std::size_t>(2 * n_); ++row) {
            if (anticommutes(row)) {
                return 0;
            }
        }
        const std::size_t scratch = static_cast<std::size_t>(2 * n_);
        std::memset(x_ + scratch * stride_, 0, stride_ * sizeof(uint64_t));
        std::memset(z_ + scratch * stride_, 0, stride_ * sizeof(uint64_t));
        r_[scratch] = 0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(n_); ++i) {
            if (anticommutes(i)) {
                rowsum(scratch, i + static_cast<std::size_t>(n_));
            }
        }
        return (r_[scratch] == 0) ? 1 : -1;
    }

    // Projective multi-qubit Pauli measurement; returns outcome in {0 (+1), 1 (-1)}.
    // If forced_outcome in {0, 1} is provided on a random branch, selects that branch
    // (equivalent to applying the exact Pauli-frame destabilizer correction).
    int measure_pauli(const oracle_v6::PauliString& p, uint64_t& rng_state, int forced_outcome = -1) {
        pack_pauli(p);
        std::size_t pivot = static_cast<std::size_t>(2 * n_);
        for (std::size_t row = static_cast<std::size_t>(n_); row < static_cast<std::size_t>(2 * n_); ++row) {
            if (anticommutes(row)) {
                pivot = row;
                break;
            }
        }

        if (pivot < static_cast<std::size_t>(2 * n_)) {
            const std::size_t lim = static_cast<std::size_t>(2 * n_);
            for (std::size_t i = 0; i < lim; ++i) {
                if (i != pivot && anticommutes(i)) {
                    rowsum(i, pivot);
                }
            }
            const std::size_t dest = pivot - static_cast<std::size_t>(n_);
            std::memcpy(x_ + dest * stride_, x_ + pivot * stride_, stride_ * sizeof(uint64_t));
            std::memcpy(z_ + dest * stride_, z_ + pivot * stride_, stride_ * sizeof(uint64_t));
            r_[dest] = r_[pivot];

            std::memcpy(x_ + pivot * stride_, px_.data(), stride_ * sizeof(uint64_t));
            std::memcpy(z_ + pivot * stride_, pz_.data(), stride_ * sizeof(uint64_t));
            const uint8_t outcome = (forced_outcome >= 0)
                ? static_cast<uint8_t>(forced_outcome & 1)
                : static_cast<uint8_t>(detail::splitmix64(rng_state) & 1ULL);
            r_[pivot] = outcome;
            return static_cast<int>(outcome);
        } else {
            const int exp_val = expectation_pauli(p);
            return (exp_val == 1) ? 0 : 1;
        }
    }

private:
    void pack_pauli(const oracle_v6::PauliString& p) {
        std::fill(px_.begin(), px_.end(), 0ULL);
        std::fill(pz_.begin(), pz_.end(), 0ULL);
        for (int i = 0; i < n_; ++i) {
            const std::size_t w = static_cast<std::size_t>(i) >> 6U;
            const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(i) & 63U);
            if (p.x[i]) px_[w] |= mask;
            if (p.z[i]) pz_[w] |= mask;
        }
    }

    bool anticommutes(std::size_t row) const {
        const uint64_t* __restrict xr = x_ + row * stride_;
        const uint64_t* __restrict zr = z_ + row * stride_;
        int parity = 0;
        for (std::size_t w = 0; w < n_words_; ++w) {
            const uint64_t overlap = (xr[w] & pz_[w]) ^ (zr[w] & px_[w]);
            parity ^= (__builtin_popcountll(overlap) & 1);
        }
        return parity != 0;
    }

    void rowsum(std::size_t h, std::size_t i) {
        uint64_t* __restrict xh = x_ + h * stride_;
        uint64_t* __restrict zh = z_ + h * stride_;
        const uint64_t* __restrict xi = x_ + i * stride_;
        const uint64_t* __restrict zi = z_ + i * stride_;

        int sum_g = 0;
        for (std::size_t w = 0; w < n_words_; ++w) {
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

        for (std::size_t w = 0; w < stride_; w += 4) {
            const __m256i vxh = _mm256_load_si256(reinterpret_cast<const __m256i*>(xh + w));
            const __m256i vxi = _mm256_load_si256(reinterpret_cast<const __m256i*>(xi + w));
            const __m256i vzh = _mm256_load_si256(reinterpret_cast<const __m256i*>(zh + w));
            const __m256i vzi = _mm256_load_si256(reinterpret_cast<const __m256i*>(zi + w));
            _mm256_store_si256(reinterpret_cast<__m256i*>(xh + w), _mm256_xor_si256(vxh, vxi));
            _mm256_store_si256(reinterpret_cast<__m256i*>(zh + w), _mm256_xor_si256(vzh, vzi));
        }
    }

    int n_;
    std::size_t n_words_;
    std::size_t stride_;
    std::size_t n_rows_;
    uint64_t* x_ = nullptr;
    uint64_t* z_ = nullptr;
    std::vector<uint8_t> r_;
    std::vector<uint64_t> px_;
    std::vector<uint64_t> pz_;
};

inline oracle_v6::PauliString make_pauli(int n) {
    oracle_v6::PauliString p;
    p.n_qubits = n;
    p.x.assign(static_cast<std::size_t>(n), 0);
    p.z.assign(static_cast<std::size_t>(n), 0);
    return p;
}

inline oracle_v6::PauliString pauli_mul_commuting(
    const oracle_v6::PauliString& a,
    const oracle_v6::PauliString& b) {
    oracle_v6::PauliString out = make_pauli(a.n_qubits);
    for (int i = 0; i < a.n_qubits; ++i) {
        out.x[i] = static_cast<uint8_t>(a.x[i] ^ b.x[i]);
        out.z[i] = static_cast<uint8_t>(a.z[i] ^ b.z[i]);
    }
    return out;
}

// Build exact rotated distance-d surface-code patch (d^2 qubits at offset)
inline void add_rotated_patch(
    int d,
    int n_total,
    int offset,
    std::vector<oracle_v6::PauliString>& stabs,
    oracle_v6::PauliString& lx,
    oracle_v6::PauliString& lz) {
    auto q = [&](int r, int c) { return offset + r * d + c; };
    stabs.clear();
    stabs.reserve(static_cast<std::size_t>(d * d - 1));

    // Bulk 4-qubit checkerboard plaquettes:
    // (r + c) % 2 == 0 -> Z-plaquette, (r + c) % 2 == 1 -> X-plaquette
    for (int r = 0; r < d - 1; ++r) {
        for (int c = 0; c < d - 1; ++c) {
            auto p = make_pauli(n_total);
            const bool is_z = ((r + c) % 2 == 0);
            auto& vec = is_z ? p.z : p.x;
            vec[q(r, c)] = 1;
            vec[q(r, c + 1)] = 1;
            vec[q(r + 1, c)] = 1;
            vec[q(r + 1, c + 1)] = 1;
            stabs.push_back(std::move(p));
        }
    }

    // Top boundary (r = 0): weight-2 Z-plaquettes on odd c
    for (int c = 1; c < d - 1; c += 2) {
        auto p = make_pauli(n_total);
        p.z[q(0, c)] = 1;
        p.z[q(0, c + 1)] = 1;
        stabs.push_back(std::move(p));
    }
    // Bottom boundary (r = d - 1): weight-2 Z-plaquettes on even c
    for (int c = 0; c < d - 1; c += 2) {
        auto p = make_pauli(n_total);
        p.z[q(d - 1, c)] = 1;
        p.z[q(d - 1, c + 1)] = 1;
        stabs.push_back(std::move(p));
    }
    // Left boundary (c = 0): weight-2 X-plaquettes on even r
    for (int r = 0; r < d - 1; r += 2) {
        auto p = make_pauli(n_total);
        p.x[q(r, 0)] = 1;
        p.x[q(r + 1, 0)] = 1;
        stabs.push_back(std::move(p));
    }
    // Right boundary (c = d - 1): weight-2 X-plaquettes on odd r
    for (int r = 1; r < d - 1; r += 2) {
        auto p = make_pauli(n_total);
        p.x[q(r, d - 1)] = 1;
        p.x[q(r + 1, d - 1)] = 1;
        stabs.push_back(std::move(p));
    }

    // Logical X: horizontal string along row 0; Logical Z: vertical string along col 0
    lx = make_pauli(n_total);
    lz = make_pauli(n_total);
    for (int i = 0; i < d; ++i) {
        lx.x[q(0, i)] = 1;
        lz.z[q(i, 0)] = 1;
    }
}

inline oracle_v6::LatticePatchSpec build_rotated_lattice_surgery_spec(int distance) {
    if (distance < 3 || (distance % 2) == 0) {
        throw std::invalid_argument("build_rotated_lattice_surgery_spec: distance must be odd >= 3");
    }
    const int d = distance;
    const int n_total = 2 * d * d + d;

    oracle_v6::LatticePatchSpec spec;
    spec.distance = d;
    spec.n_qubits = n_total;

    add_rotated_patch(d, n_total, 0, spec.control_stabs, spec.lx_c, spec.lz_c);
    add_rotated_patch(d, n_total, d * d, spec.target_stabs, spec.lx_t, spec.lz_t);

    // Routing ancilla seam: d qubits at offset 2*d^2
    // Stabilizers: Z_{A,r} Z_{A,r+1} (r = 0..d-2)
    // Logical X_A = prod_r X_{A,r} (weight d), Logical Z_A = prod_r Z_{A,r} (weight d, odd d -> anticommutes with X_A!)
    const int a_off = 2 * d * d;
    spec.seam_stabs.clear();
    spec.seam_stabs.reserve(static_cast<std::size_t>(d - 1));
    for (int r = 0; r < d - 1; ++r) {
        auto p = make_pauli(n_total);
        p.z[a_off + r] = 1;
        p.z[a_off + r + 1] = 1;
        spec.seam_stabs.push_back(std::move(p));
    }
    spec.lx_a = make_pauli(n_total);
    spec.lz_a = make_pauli(n_total);
    for (int r = 0; r < d; ++r) {
        spec.lx_a.x[a_off + r] = 1;
        spec.lz_a.z[a_off + r] = 1;
    }
    return spec;
}

// Execute a single fault-tolerant lattice-surgery CNOT on one logical input state:
//   control_mode: 0 -> |0_L>, 1 -> |1_L>, 2 -> |+_L>
//   target_mode:  0 -> |0_L>, 1 -> |1_L>
inline void run_single_cnot_circuit(
    const oracle_v6::LatticePatchSpec& spec,
    int control_mode,
    int target_mode,
    uint64_t seed,
    int& out_zc,
    int& out_zt,
    int& out_z1z2,
    int& out_x1x2,
    std::vector<int>& out_c_stabs,
    std::vector<int>& out_t_stabs) {
    const int d = spec.distance;
    uint64_t rng = seed ^ 0xA5A55A5AF00DCAFEULL;

    StabilizerTableau tab(spec.n_qubits);

    // 1. Prepare Control patch in +1 codespace
    if (control_mode == 2) {
        // |+_L>: start in |+>^{\otimes d^2}, project Z-stabilizers to +1
        for (int q = 0; q < d * d; ++q) tab.h(q);
        for (const auto& s : spec.control_stabs) {
            tab.measure_pauli(s, rng, 0);
        }
    } else {
        // |0_L>: start in |0>^{\otimes d^2}, project X-stabilizers to +1
        for (const auto& s : spec.control_stabs) {
            tab.measure_pauli(s, rng, 0);
        }
        if (control_mode == 1) {
            tab.apply_pauli(spec.lx_c);
        }
    }

    // 2. Prepare Target patch in +1 codespace
    for (const auto& s : spec.target_stabs) {
        tab.measure_pauli(s, rng, 0);
    }
    if (target_mode == 1) {
        tab.apply_pauli(spec.lx_t);
    }

    // 3. Prepare Routing Ancilla Seam in |+_L> (d-qubit GHZ state)
    const int a_off = 2 * d * d;
    tab.h(a_off);
    for (int r = 1; r < d; ++r) {
        tab.cnot(a_off, a_off + r);
    }

    // 4. Lattice Surgery Step 1: ZZ Merge & Split (Control + Ancilla)
    //    Joint logical operator M_ZZ = Z_C * Z_A (weight 2*d)
    const auto m_zz_op = pauli_mul_commuting(spec.lz_c, spec.lz_a);
    const int m_zz = tab.measure_pauli(m_zz_op, rng, -1);

    // 5. Lattice Surgery Step 2: XX Merge & Split (Ancilla + Target)
    //    Joint logical operator M_XX = X_A * X_T (weight 2*d)
    const auto m_xx_op = pauli_mul_commuting(spec.lx_a, spec.lx_t);
    const int m_xx = tab.measure_pauli(m_xx_op, rng, -1);

    // 6. Lattice Surgery Step 3: Ancilla Split Readout (measure Z_A)
    const int m_z = tab.measure_pauli(spec.lz_a, rng, -1);

    // 7. Physical Weight-d Pauli Frame Feedforward Corrections
    if ((m_zz ^ m_z) == 1) {
        tab.apply_pauli(spec.lx_t);
    }
    if (m_xx == 1) {
        tab.apply_pauli(spec.lz_c);
    }

    // 8. Exact logical observable readout & post-split stabilizer invariance check
    const auto z1z2_op = pauli_mul_commuting(spec.lz_c, spec.lz_t);
    const auto x1x2_op = pauli_mul_commuting(spec.lx_c, spec.lx_t);

    out_zc = tab.expectation_pauli(spec.lz_c);
    out_zt = tab.expectation_pauli(spec.lz_t);
    out_z1z2 = tab.expectation_pauli(z1z2_op);
    out_x1x2 = tab.expectation_pauli(x1x2_op);

    out_c_stabs.resize(spec.control_stabs.size());
    for (std::size_t i = 0; i < spec.control_stabs.size(); ++i) {
        out_c_stabs[i] = tab.expectation_pauli(spec.control_stabs[i]);
    }
    out_t_stabs.resize(spec.target_stabs.size());
    for (std::size_t i = 0; i < spec.target_stabs.size(); ++i) {
        out_t_stabs[i] = tab.expectation_pauli(spec.target_stabs[i]);
    }
}

inline oracle_v6::LatticeCnotOutcome run_full_cnot_truth_table(
    const oracle_v6::LatticePatchSpec& spec,
    uint64_t seed) {
    oracle_v6::LatticeCnotOutcome out;
    out.basis_states.reserve(4);
    const int pairs[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    for (int i = 0; i < 4; ++i) {
        oracle_v6::BasisCnotState bs;
        bs.control_in = pairs[i][0];
        bs.target_in = pairs[i][1];
        int z1z2 = 0, x1x2 = 0;
        run_single_cnot_circuit(
            spec, bs.control_in, bs.target_in, seed + static_cast<uint64_t>(i) * 131ULL,
            bs.exp_zc, bs.exp_zt, z1z2, x1x2,
            bs.post_control_stabs, bs.post_target_stabs);
        out.basis_states.push_back(std::move(bs));
    }

    // Bell state |+0> -> (|00> + |11>) / sqrt(2)
    run_single_cnot_circuit(
        spec, 2, 0, seed + 997ULL,
        out.bell_state.exp_z1, out.bell_state.exp_z2,
        out.bell_state.exp_z1z2, out.bell_state.exp_x1x2,
        out.bell_state.post_control_stabs, out.bell_state.post_target_stabs);
    return out;
}

struct LatticeSurgerySuiteResult {
    int distance = 0;
    int n_qubits = 0;
    int shots = 0;
    int passed_shots = 0;
    int basis_passed_count = 0; // out of 4
    int bell_z1z2 = 0;
    int bell_x1x2 = 0;
    double stabilizer_invariance_rate = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

inline LatticeSurgerySuiteResult run_lattice_surgery_suite(
    int distance,
    int shots,
    uint64_t seed,
    bool use_omp = true) {
    if (distance < 3 || (distance % 2) == 0 || shots < 1) {
        throw std::invalid_argument("run_lattice_surgery_suite: invalid parameters");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto spec = build_rotated_lattice_surgery_spec(distance);
    const auto code_rep = oracle_v6::verify_lattice_surgery_code(spec);

    int passed_shots = 0;
    int invariant_shots = 0;
    int last_basis_passed = 0;
    int last_bell_z1z2 = 0;
    int last_bell_x1x2 = 0;

    #pragma omp parallel for schedule(static) reduction(+:passed_shots,invariant_shots) if (use_omp && shots >= 4)
    for (int s = 0; s < shots; ++s) {
        const uint64_t shot_seed = seed + static_cast<uint64_t>(s) * 0x9E3779B97F4A7C15ULL;
        const auto outcome = run_full_cnot_truth_table(spec, shot_seed);
        const auto rep = oracle_v6::verify_lattice_surgery_cnot(spec, outcome);
        if (rep.passed) passed_shots += 1;
        if (rep.post_split_stabilizers_invariant) invariant_shots += 1;
        if (s == 0) {
            #pragma omp critical
            {
                last_basis_passed = rep.passed_basis_count;
                last_bell_z1z2 = outcome.bell_state.exp_z1z2;
                last_bell_x1x2 = outcome.bell_state.exp_x1x2;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    LatticeSurgerySuiteResult res;
    res.distance = distance;
    res.n_qubits = spec.n_qubits;
    res.shots = shots;
    res.passed_shots = passed_shots;
    res.basis_passed_count = last_basis_passed;
    res.bell_z1z2 = last_bell_z1z2;
    res.bell_x1x2 = last_bell_x1x2;
    res.stabilizer_invariance_rate = static_cast<double>(invariant_shots) / shots;
    res.elapsed_ms = elapsed_ms;
    res.oracle_passed = code_rep.passed && (passed_shots == shots);
    return res;
}

} // namespace ns_quantum::v16

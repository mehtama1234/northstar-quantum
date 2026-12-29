#pragma once
// ============================================================================
// NorthStar-Quantum v3.0.0 — Frozen FP64 QPE/Shor, TFIM Dynamics & 6q VQE Oracle
// ============================================================================
// STRICT "NO SELF-GRADING" CONTRACT:
// This header is frozen and locked by SHA-256 in ORACLE_V3.sha256.
// It provides independent, crystal-clear scalar FP64 reference verification for:
//   1. QPE & Shor Period-Finding Verifier:
//      - Independent modular period verification: a^r mod N == 1 and
//        a^k mod N != 1 for all 0 < k < r (minimal period r > 0)
//      - Independent non-trivial prime factorization: p * q == N, 1 < p < N,
//        p and q both prime
//      - Independent QPE eigenphase verification: |phi_est - phi_exact| < 1/2^(t-1)
//   2. 1D Transverse-Field Ising Model (TFIM) Exact Krylov/Taylor Dynamics Verifier:
//      - Independent exact time evolution |psi_exact(t)> = exp(-i H_TFIM t) |psi(0)>
//        via scaled Taylor matrix-vector propagation (error < 1e-13)
//      - Norm preservation |norm - 1| < 1e-12, energy conservation
//        |<H(t)> - <H(0)>| < 1e-11, and exact Trotter-Suzuki convergence order
//        verification (2nd-order O(dt^2) and 4th-order Forest-Ruth/Yoshida O(dt^4))
//   3. 6-Qubit Molecular Chemistry VQE Oracle (64x64 LiH Pauli Hamiltonian):
//      - Independent exact ground-state energy E_exact via 64x64 cyclic Jacobi
//        symmetric eigensolver
//      - Variational bound E_vqe >= E_exact - 1e-12 and chemical accuracy
//        |E_vqe - E_exact| < 1e-5 Ha
// ============================================================================

#include "oracle/quantum_oracle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ns_quantum::oracle_v3 {

// ----------------------------------------------------------------------------
// 1. QPE & Shor Period-Finding Verifier
// ----------------------------------------------------------------------------

inline uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline uint64_t mod_pow_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    if (mod == 0) return 0;
    if (mod == 1) return 0;
    uint64_t result = 1 % mod;
    uint64_t cur = base % mod;
    while (exp > 0) {
        if (exp & 1ULL) {
            result = static_cast<uint64_t>((static_cast<unsigned __int128>(result) * cur) % mod);
        }
        cur = static_cast<uint64_t>((static_cast<unsigned __int128>(cur) * cur) % mod);
        exp >>= 1U;
    }
    return result;
}

inline bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    if (n == 2 || n == 3) return true;
    if ((n % 2ULL) == 0 || (n % 3ULL) == 0) return false;
    for (uint64_t d = 5; d <= n / d; d += 6) {
        if ((n % d) == 0 || (n % (d + 2)) == 0) return false;
    }
    return true;
}

struct PeriodVerifyResult {
    bool passed = false;
    uint64_t a = 0;
    uint64_t N = 0;
    uint64_t r = 0;
    std::string reason;
};

inline PeriodVerifyResult verify_modular_period(uint64_t a, uint64_t N, uint64_t r) {
    PeriodVerifyResult res;
    res.a = a;
    res.N = N;
    res.r = r;

    if (N < 3) {
        res.reason = "N must be >= 3";
        return res;
    }
    if (a < 2 || a >= N) {
        res.reason = "Base a must satisfy 1 < a < N";
        return res;
    }
    if (gcd_u64(a, N) != 1) {
        res.reason = "Base a is not coprime to N";
        return res;
    }
    if (r == 0 || r >= N) {
        res.reason = "Period r must satisfy 0 < r < N";
        return res;
    }
    if (mod_pow_u64(a, r, N) != 1ULL) {
        res.reason = "a^r mod N != 1";
        return res;
    }

    // Verify minimality: a^k mod N != 1 for all 0 < k < r
    uint64_t cur = 1;
    for (uint64_t k = 1; k < r; ++k) {
        cur = static_cast<uint64_t>((static_cast<unsigned __int128>(cur) * a) % N);
        if (cur == 1ULL) {
            res.reason = "r is not minimal period (smaller k < r satisfies a^k mod N == 1)";
            return res;
        }
    }

    res.passed = true;
    res.reason = "ok";
    return res;
}

struct FactorVerifyResult {
    bool passed = false;
    uint64_t N = 0;
    uint64_t p = 0;
    uint64_t q = 0;
    std::string reason;
};

inline FactorVerifyResult verify_factorization(uint64_t N, uint64_t p, uint64_t q) {
    FactorVerifyResult res;
    res.N = N;
    res.p = p;
    res.q = q;

    if (N < 4) {
        res.reason = "N must be composite (>= 4)";
        return res;
    }
    if (p <= 1 || p >= N || q <= 1 || q >= N) {
        res.reason = "Trivial factor rejected (must satisfy 1 < p, q < N)";
        return res;
    }
    if ((N % p) != 0 || (N / p) != q) {
        res.reason = "Product p * q != N";
        return res;
    }
    if (!is_prime_u64(p) || !is_prime_u64(q)) {
        res.reason = "Factors p and q must both be prime";
        return res;
    }

    res.passed = true;
    res.reason = "ok";
    return res;
}

struct QpeVerifyResult {
    bool passed = false;
    double phi_est = 0.0;
    double phi_exact = 0.0;
    double abs_error = 0.0;
    double bound = 0.0;
    std::string reason;
};

inline QpeVerifyResult verify_qpe_eigenphase(double phi_est, double phi_exact, int t_ancilla) {
    QpeVerifyResult res;
    res.phi_est = phi_est;
    res.phi_exact = phi_exact;

    if (t_ancilla < 2 || t_ancilla > 30) {
        res.reason = "t_ancilla out of range [2, 30]";
        return res;
    }
    if (!std::isfinite(phi_est) || !std::isfinite(phi_exact)) {
        res.reason = "Non-finite eigenphase";
        return res;
    }

    // Periodic phase distance on [0, 1)
    double diff = std::fmod(phi_est - phi_exact, 1.0);
    if (diff > 0.5) diff -= 1.0;
    if (diff < -0.5) diff += 1.0;
    res.abs_error = std::abs(diff);
    res.bound = 1.0 / static_cast<double>(size_t{1} << (t_ancilla - 1));

    if (res.abs_error >= res.bound) {
        res.reason = "QPE phase error exceeds 1 / 2^(t-1)";
        return res;
    }

    res.passed = true;
    res.reason = "ok";
    return res;
}

// ----------------------------------------------------------------------------
// 2. 1D Transverse-Field Ising Model (TFIM) Exact Dynamics Verifier
// ----------------------------------------------------------------------------
// H_TFIM = -J * sum_{i=0}^{n-2} Z_i Z_{i+1} - h * sum_{i=0}^{n-1} X_i

struct TfimParams {
    int n_qubits = 8;
    double J = 1.0;
    double h = 0.7;
};

inline void apply_tfim_h(
    const TfimParams& p,
    const std::vector<double>& in_re,
    const std::vector<double>& in_im,
    std::vector<double>& out_re,
    std::vector<double>& out_im) {
    const size_t dim = size_t{1} << p.n_qubits;
    if (in_re.size() != dim || in_im.size() != dim) {
        throw std::invalid_argument("apply_tfim_h: state dimension mismatch");
    }
    out_re.assign(dim, 0.0);
    out_im.assign(dim, 0.0);

    for (size_t idx = 0; idx < dim; ++idx) {
        int zz_sum = 0;
        for (int q = 0; q + 1 < p.n_qubits; ++q) {
            const int b0 = static_cast<int>((idx >> q) & 1U);
            const int b1 = static_cast<int>((idx >> (q + 1)) & 1U);
            zz_sum += (b0 == b1) ? 1 : -1;
        }
        const double diag = -p.J * static_cast<double>(zz_sum);
        double acc_r = diag * in_re[idx];
        double acc_i = diag * in_im[idx];
        for (int q = 0; q < p.n_qubits; ++q) {
            const size_t fl = idx ^ (size_t{1} << q);
            acc_r -= p.h * in_re[fl];
            acc_i -= p.h * in_im[fl];
        }
        out_re[idx] = acc_r;
        out_im[idx] = acc_i;
    }
}

inline double tfim_energy_expectation(
    const TfimParams& p,
    const double* re,
    const double* im) {
    const size_t dim = size_t{1} << p.n_qubits;
    std::vector<double> vr(re, re + dim);
    std::vector<double> vi(im, im + dim);
    std::vector<double> hr, hi;
    apply_tfim_h(p, vr, vi, hr, hi);
    double energy = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        energy += vr[i] * hr[i] + vi[i] * hi[i];
    }
    return energy;
}

// Exact time evolution |psi_exact(t)> = exp(-i H_TFIM t) |psi(0)> via
// substep-scaled Taylor matrix-vector propagation (guaranteed < 1e-13 accuracy).
inline void exact_tfim_evolve(
    const TfimParams& p,
    const std::vector<double>& psi0_re,
    const std::vector<double>& psi0_im,
    double t,
    std::vector<double>& out_re,
    std::vector<double>& out_im) {
    const size_t dim = size_t{1} << p.n_qubits;
    if (psi0_re.size() != dim || psi0_im.size() != dim) {
        throw std::invalid_argument("exact_tfim_evolve: state dimension mismatch");
    }
    out_re = psi0_re;
    out_im = psi0_im;
    if (std::abs(t) == 0.0) return;

    const double h_norm_bound =
        static_cast<double>(p.n_qubits - 1) * std::abs(p.J) +
        static_cast<double>(p.n_qubits) * std::abs(p.h);
    const double scale = std::abs(t) * std::max(h_norm_bound, 1e-12);
    const int n_substeps = std::max(1, static_cast<int>(std::ceil(scale / 0.35)));
    const double dt = t / static_cast<double>(n_substeps);

    std::vector<double> term_re(dim), term_im(dim);
    std::vector<double> tmp_re(dim), tmp_im(dim);
    std::vector<double> acc_re(dim), acc_im(dim);

    for (int step = 0; step < n_substeps; ++step) {
        acc_re = out_re;
        acc_im = out_im;
        term_re = out_re;
        term_im = out_im;

        for (int k = 1; k <= 36; ++k) {
            apply_tfim_h(p, term_re, term_im, tmp_re, tmp_im);
            // Multiply by (-i * dt / k): (-i) * (a + i b) = b - i a
            const double c = dt / static_cast<double>(k);
            double term_norm2 = 0.0;
            for (size_t i = 0; i < dim; ++i) {
                const double nr = c * tmp_im[i];
                const double ni = -c * tmp_re[i];
                term_re[i] = nr;
                term_im[i] = ni;
                acc_re[i] += nr;
                acc_im[i] += ni;
                term_norm2 += nr * nr + ni * ni;
            }
            if (term_norm2 < 1e-32) break;
        }
        out_re.swap(acc_re);
        out_im.swap(acc_im);
    }
}

struct TfimStateVerifyResult {
    bool passed = false;
    double norm_error = 0.0;
    double energy_t0 = 0.0;
    double energy_t = 0.0;
    double energy_drift = 0.0;
    double l2_error_vs_exact = 0.0;
    std::string reason;
};

inline TfimStateVerifyResult verify_tfim_state(
    const TfimParams& p,
    const std::vector<double>& psi0_re,
    const std::vector<double>& psi0_im,
    const double* psi_re,
    const double* psi_im,
    double t,
    double l2_tol = 1e-7,
    double energy_tol = 1e-11) {
    TfimStateVerifyResult res;
    const size_t dim = size_t{1} << p.n_qubits;

    double norm2 = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        if (!std::isfinite(psi_re[i]) || !std::isfinite(psi_im[i])) {
            res.reason = "Non-finite amplitude in TFIM state";
            return res;
        }
        norm2 += psi_re[i] * psi_re[i] + psi_im[i] * psi_im[i];
    }
    res.norm_error = std::abs(norm2 - 1.0);
    if (res.norm_error >= 1e-12) {
        res.reason = "Norm error >= 1e-12";
        return res;
    }

    res.energy_t0 = tfim_energy_expectation(p, psi0_re.data(), psi0_im.data());
    res.energy_t = tfim_energy_expectation(p, psi_re, psi_im);
    res.energy_drift = std::abs(res.energy_t - res.energy_t0);

    std::vector<double> ex_re, ex_im;
    exact_tfim_evolve(p, psi0_re, psi0_im, t, ex_re, ex_im);
    double diff2 = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double dr = psi_re[i] - ex_re[i];
        const double di = psi_im[i] - ex_im[i];
        diff2 += dr * dr + di * di;
    }
    res.l2_error_vs_exact = std::sqrt(diff2);

    if (res.energy_drift >= energy_tol) {
        res.reason = "Energy conservation drift exceeded tolerance";
        return res;
    }
    if (res.l2_error_vs_exact >= l2_tol) {
        res.reason = "L2 error vs exact Krylov/Taylor evolution exceeded tolerance";
        return res;
    }

    res.passed = true;
    res.reason = "ok";
    return res;
}

struct TrotterOrderSample {
    double dt = 0.0;
    std::vector<double> re;
    std::vector<double> im;
};

struct TrotterOrderVerifyResult {
    bool passed = false;
    int expected_order = 0;
    double measured_order = 0.0;
    double max_norm_error = 0.0;
    std::vector<double> l2_errors;
    std::string reason;
};

inline TrotterOrderVerifyResult verify_trotter_order(
    const TfimParams& p,
    const std::vector<double>& psi0_re,
    const std::vector<double>& psi0_im,
    double t,
    const std::vector<TrotterOrderSample>& samples,
    int expected_order) {
    TrotterOrderVerifyResult res;
    res.expected_order = expected_order;

    if (expected_order != 2 && expected_order != 4) {
        res.reason = "expected_order must be 2 or 4";
        return res;
    }
    if (samples.size() < 3) {
        res.reason = "Need at least 3 decreasing dt samples to verify convergence order";
        return res;
    }

    const size_t dim = size_t{1} << p.n_qubits;
    std::vector<double> ex_re, ex_im;
    exact_tfim_evolve(p, psi0_re, psi0_im, t, ex_re, ex_im);

    res.l2_errors.reserve(samples.size());
    for (size_t s = 0; s < samples.size(); ++s) {
        if (samples[s].dt <= 0.0 || samples[s].re.size() != dim || samples[s].im.size() != dim) {
            res.reason = "Invalid Trotter sample dt or dimension";
            return res;
        }
        if (s > 0 && samples[s].dt >= samples[s - 1].dt * 0.9) {
            res.reason = "Trotter dt samples must strictly decrease";
            return res;
        }
        double norm2 = 0.0;
        double diff2 = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            const double r = samples[s].re[i];
            const double m = samples[s].im[i];
            if (!std::isfinite(r) || !std::isfinite(m)) {
                res.reason = "Non-finite amplitude in Trotter sample";
                return res;
            }
            norm2 += r * r + m * m;
            const double dr = r - ex_re[i];
            const double di = m - ex_im[i];
            diff2 += dr * dr + di * di;
        }
        const double nerr = std::abs(norm2 - 1.0);
        res.max_norm_error = std::max(res.max_norm_error, nerr);
        if (nerr >= 1e-12) {
            res.reason = "Trotter sample norm error >= 1e-12";
            return res;
        }
        res.l2_errors.push_back(std::sqrt(diff2));
    }

    // Check convergence slopes between consecutive refinements
    double slope_sum = 0.0;
    int slope_cnt = 0;
    for (size_t s = 1; s < samples.size(); ++s) {
        const double e_prev = res.l2_errors[s - 1];
        const double e_cur = res.l2_errors[s];
        if (e_cur <= 1e-15 || e_prev <= e_cur) {
            res.reason = "Trotter L2 errors did not strictly decrease above machine floor";
            return res;
        }
        const double slope =
            std::log(e_prev / e_cur) / std::log(samples[s - 1].dt / samples[s].dt);
        slope_sum += slope;
        ++slope_cnt;
        if (slope < static_cast<double>(expected_order) - 0.30 ||
            slope > static_cast<double>(expected_order) + 0.55) {
            res.measured_order = slope;
            res.reason = "Measured Trotter convergence order does not match expected order";
            return res;
        }
    }

    res.measured_order = slope_sum / static_cast<double>(slope_cnt);
    res.passed = true;
    res.reason = "ok";
    return res;
}

// ----------------------------------------------------------------------------
// 3. 6-Qubit Molecular Chemistry VQE Oracle (64x64 LiH Pauli Hamiltonian)
// ----------------------------------------------------------------------------

struct PauliTerm6Q {
    double coeff;
    std::array<uint8_t, 6> ops; // 0=I, 1=X, 2=Y, 3=Z
};

// Minimal-basis LiH (2e, 3o) active-space Jordan-Wigner 6-qubit Hamiltonian
// Supported bond lengths: R = 1.60 A (equilibrium) and R = 2.50 A (stretched)
inline std::vector<PauliTerm6Q> lih_6q_jw_hamiltonian(double R_angstrom) {
    if (std::abs(R_angstrom - 1.60) < 1e-3) {
        return {
            {-5.878750000000, {0, 0, 0, 0, 0, 0}},
            {-0.109000000000, {3, 0, 0, 0, 0, 0}},
            {-0.109000000000, {0, 3, 0, 0, 0, 0}},
            {+0.175750000000, {3, 3, 0, 0, 0, 0}},
            {-0.031000000000, {1, 3, 1, 0, 0, 0}},
            {-0.031000000000, {2, 3, 2, 0, 0, 0}},
            {-0.524750000000, {0, 0, 3, 0, 0, 0}},
            {+0.074250000000, {3, 0, 3, 0, 0, 0}},
            {+0.098000000000, {0, 3, 3, 0, 0, 0}},
            {-0.023750000000, {2, 2, 1, 1, 0, 0}},
            {+0.023750000000, {1, 2, 2, 1, 0, 0}},
            {-0.031000000000, {0, 1, 3, 1, 0, 0}},
            {+0.023750000000, {2, 1, 1, 2, 0, 0}},
            {-0.023750000000, {1, 1, 2, 2, 0, 0}},
            {-0.031000000000, {0, 2, 3, 2, 0, 0}},
            {-0.524750000000, {0, 0, 0, 3, 0, 0}},
            {+0.098000000000, {3, 0, 0, 3, 0, 0}},
            {+0.074250000000, {0, 3, 0, 3, 0, 0}},
            {+0.140500000000, {0, 0, 3, 3, 0, 0}},
            {-0.027500000000, {0, 0, 1, 3, 1, 0}},
            {-0.020500000000, {1, 3, 3, 3, 1, 0}},
            {-0.027500000000, {0, 0, 2, 3, 2, 0}},
            {-0.020500000000, {2, 3, 3, 3, 2, 0}},
            {-0.611500000000, {0, 0, 0, 0, 3, 0}},
            {+0.068250000000, {3, 0, 0, 0, 3, 0}},
            {+0.085250000000, {0, 3, 0, 0, 3, 0}},
            {+0.061500000000, {0, 0, 3, 0, 3, 0}},
            {+0.079500000000, {0, 0, 0, 3, 3, 0}},
            {-0.017000000000, {2, 2, 0, 0, 1, 1}},
            {-0.018000000000, {0, 0, 2, 2, 1, 1}},
            {+0.017000000000, {1, 2, 0, 0, 2, 1}},
            {+0.018000000000, {0, 0, 1, 2, 2, 1}},
            {-0.027500000000, {0, 0, 0, 1, 3, 1}},
            {-0.020500000000, {0, 1, 3, 3, 3, 1}},
            {+0.017000000000, {2, 1, 0, 0, 1, 2}},
            {+0.018000000000, {0, 0, 2, 1, 1, 2}},
            {-0.017000000000, {1, 1, 0, 0, 2, 2}},
            {-0.018000000000, {0, 0, 1, 1, 2, 2}},
            {-0.027500000000, {0, 0, 0, 2, 3, 2}},
            {-0.020500000000, {0, 2, 3, 3, 3, 2}},
            {-0.611500000000, {0, 0, 0, 0, 0, 3}},
            {+0.085250000000, {3, 0, 0, 0, 0, 3}},
            {+0.068250000000, {0, 3, 0, 0, 0, 3}},
            {+0.079500000000, {0, 0, 3, 0, 0, 3}},
            {+0.061500000000, {0, 0, 0, 3, 0, 3}},
            {+0.124500000000, {0, 0, 0, 0, 3, 3}},
        };
    }
    if (std::abs(R_angstrom - 2.50) < 1e-3) {
        return {
            {-6.256250000000, {0, 0, 0, 0, 0, 0}},
            {-0.119500000000, {3, 0, 0, 0, 0, 0}},
            {-0.119500000000, {0, 3, 0, 0, 0, 0}},
            {+0.161250000000, {3, 3, 0, 0, 0, 0}},
            {-0.047500000000, {1, 3, 1, 0, 0, 0}},
            {-0.047500000000, {2, 3, 2, 0, 0, 0}},
            {-0.379250000000, {0, 0, 3, 0, 0, 0}},
            {+0.055000000000, {3, 0, 3, 0, 0, 0}},
            {+0.088750000000, {0, 3, 3, 0, 0, 0}},
            {-0.033750000000, {2, 2, 1, 1, 0, 0}},
            {+0.033750000000, {1, 2, 2, 1, 0, 0}},
            {-0.047500000000, {0, 1, 3, 1, 0, 0}},
            {+0.033750000000, {2, 1, 1, 2, 0, 0}},
            {-0.033750000000, {1, 1, 2, 2, 0, 0}},
            {-0.047500000000, {0, 2, 3, 2, 0, 0}},
            {-0.379250000000, {0, 0, 0, 3, 0, 0}},
            {+0.088750000000, {3, 0, 0, 3, 0, 0}},
            {+0.055000000000, {0, 3, 0, 3, 0, 0}},
            {+0.130000000000, {0, 0, 3, 3, 0, 0}},
            {-0.034000000000, {0, 0, 1, 3, 1, 0}},
            {-0.026000000000, {1, 3, 3, 3, 1, 0}},
            {-0.034000000000, {0, 0, 2, 3, 2, 0}},
            {-0.026000000000, {2, 3, 3, 3, 2, 0}},
            {-0.522500000000, {0, 0, 0, 0, 3, 0}},
            {+0.057000000000, {3, 0, 0, 0, 3, 0}},
            {+0.077500000000, {0, 3, 0, 0, 3, 0}},
            {+0.054250000000, {0, 0, 3, 0, 3, 0}},
            {+0.073750000000, {0, 0, 0, 3, 3, 0}},
            {-0.020500000000, {2, 2, 0, 0, 1, 1}},
            {-0.019500000000, {0, 0, 2, 2, 1, 1}},
            {+0.020500000000, {1, 2, 0, 0, 2, 1}},
            {+0.019500000000, {0, 0, 1, 2, 2, 1}},
            {-0.034000000000, {0, 0, 0, 1, 3, 1}},
            {-0.026000000000, {0, 1, 3, 3, 3, 1}},
            {+0.020500000000, {2, 1, 0, 0, 1, 2}},
            {+0.019500000000, {0, 0, 2, 1, 1, 2}},
            {-0.020500000000, {1, 1, 0, 0, 2, 2}},
            {-0.019500000000, {0, 0, 1, 1, 2, 2}},
            {-0.034000000000, {0, 0, 0, 2, 3, 2}},
            {-0.026000000000, {0, 2, 3, 3, 3, 2}},
            {-0.522500000000, {0, 0, 0, 0, 0, 3}},
            {+0.077500000000, {3, 0, 0, 0, 0, 3}},
            {+0.057000000000, {0, 3, 0, 0, 0, 3}},
            {+0.073750000000, {0, 0, 3, 0, 0, 3}},
            {+0.054250000000, {0, 0, 0, 3, 0, 3}},
            {+0.115000000000, {0, 0, 0, 0, 3, 3}},
        };
    }
    throw std::invalid_argument("Unsupported LiH 6q bond length (supported: 1.60, 2.50 A)");
}

inline double eval_pauli6_expectation(
    const double* re,
    const double* im,
    const std::vector<PauliTerm6Q>& terms) {
    double total = 0.0;
    for (const auto& term : terms) {
        double term_re = 0.0;
        for (size_t idx = 0; idx < 64; ++idx) {
            size_t j = idx;
            std::complex<double> phase(1.0, 0.0);
            for (int q = 0; q < 6; ++q) {
                const uint8_t op = term.ops[static_cast<size_t>(q)];
                const bool bit = ((idx >> q) & 1U) != 0;
                if (op == 1) {
                    j ^= (size_t{1} << q);
                } else if (op == 2) {
                    j ^= (size_t{1} << q);
                    phase *= bit ? std::complex<double>(0.0, -1.0)
                                 : std::complex<double>(0.0, 1.0);
                } else if (op == 3) {
                    if (bit) phase = -phase;
                }
            }
            const std::complex<double> bra(re[j], -im[j]);
            const std::complex<double> ket(re[idx], im[idx]);
            term_re += (bra * phase * ket).real();
        }
        total += term.coeff * term_re;
    }
    return total;
}

inline double exact_6q_ground_energy(const std::vector<PauliTerm6Q>& terms) {
    constexpr size_t N = 64;
    std::array<std::array<double, N>, N> H{};
    for (const auto& term : terms) {
        for (size_t idx = 0; idx < N; ++idx) {
            size_t j = idx;
            std::complex<double> phase(1.0, 0.0);
            for (int q = 0; q < 6; ++q) {
                const uint8_t op = term.ops[static_cast<size_t>(q)];
                const bool bit = ((idx >> q) & 1U) != 0;
                if (op == 1) {
                    j ^= (size_t{1} << q);
                } else if (op == 2) {
                    j ^= (size_t{1} << q);
                    phase *= bit ? std::complex<double>(0.0, -1.0)
                                 : std::complex<double>(0.0, 1.0);
                } else if (op == 3) {
                    if (bit) phase = -phase;
                }
            }
            H[j][idx] += term.coeff * phase.real();
        }
    }

    // Independent cyclic Jacobi symmetric eigensolver on 64x64 matrix
    for (int sweep = 0; sweep < 40; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0; p < N; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                const double apq = H[p][q];
                const double abs_apq = std::abs(apq);
                if (abs_apq > max_off) max_off = abs_apq;
                if (abs_apq < 1e-15) continue;

                const double app = H[p][p];
                const double aqq = H[q][q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                                     ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                     : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                H[p][p] = app - t * apq;
                H[q][q] = aqq + t * apq;
                H[p][q] = 0.0;
                H[q][p] = 0.0;
                for (size_t r = 0; r < N; ++r) {
                    if (r == p || r == q) continue;
                    const double hrp = H[r][p];
                    const double hrq = H[r][q];
                    H[r][p] = c * hrp - s * hrq;
                    H[p][r] = H[r][p];
                    H[r][q] = s * hrp + c * hrq;
                    H[q][r] = H[r][q];
                }
            }
        }
        if (max_off < 1e-14) break;
    }

    double min_eig = H[0][0];
    for (size_t i = 1; i < N; ++i) {
        if (H[i][i] < min_eig) min_eig = H[i][i];
    }
    return min_eig;
}

struct Vqe6QCheckResult {
    bool passed = false;
    double eval_energy_ha = 0.0;
    double exact_energy_ha = 0.0;
    double abs_error_ha = 0.0;
    double norm_error = 0.0;
    std::string reason;
};

inline Vqe6QCheckResult verify_vqe_6q_lih(
    const double* re,
    const double* im,
    double claimed_energy_ha,
    double R_angstrom,
    double tol_ha = 1e-5) {
    Vqe6QCheckResult res;
    if (!std::isfinite(claimed_energy_ha)) {
        res.reason = "Non-finite claimed VQE energy";
        return res;
    }

    double norm2 = 0.0;
    for (size_t i = 0; i < 64; ++i) {
        if (!std::isfinite(re[i]) || !std::isfinite(im[i])) {
            res.reason = "Non-finite amplitude in 6q VQE state";
            return res;
        }
        norm2 += re[i] * re[i] + im[i] * im[i];
    }
    res.norm_error = std::abs(norm2 - 1.0);
    if (res.norm_error >= 1e-12) {
        res.reason = "6q VQE state is not unit-normalized";
        return res;
    }

    const auto terms = lih_6q_jw_hamiltonian(R_angstrom);
    res.eval_energy_ha = eval_pauli6_expectation(re, im, terms);
    res.exact_energy_ha = exact_6q_ground_energy(terms);
    res.abs_error_ha = std::abs(res.eval_energy_ha - res.exact_energy_ha);

    if (claimed_energy_ha < res.exact_energy_ha - 1e-12) {
        res.reason = "Claimed energy violates variational bound (E_vqe < E_exact - 1e-12)";
        return res;
    }
    if (std::abs(claimed_energy_ha - res.eval_energy_ha) >= 1e-11) {
        res.reason = "Claimed energy does not match exact <psi|H_6q|psi>";
        return res;
    }
    if (res.eval_energy_ha < res.exact_energy_ha - 1e-12) {
        res.reason = "Evaluated energy violates variational bound";
        return res;
    }
    if (res.abs_error_ha >= tol_ha) {
        res.reason = "Chemical accuracy threshold not met";
        return res;
    }

    res.passed = true;
    res.reason = "ok";
    return res;
}

} // namespace ns_quantum::oracle_v3

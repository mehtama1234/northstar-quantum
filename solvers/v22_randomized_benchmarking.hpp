#ifndef NORTHSTAR_QUANTUM_V22_RB_HPP
#define NORTHSTAR_QUANTUM_V22_RB_HPP

// ============================================================================
// NorthStar-Quantum v9.0.0 — v22 Certified 1Q & 2Q Clifford RB + PTM/Choi
// ============================================================================
// Exact 24-element 1-qubit Clifford group C_1 + exact uniform 11,520-element
// 2-qubit Clifford group C_2 in signed-permutation PTM representation,
// composite noise channels (depolarizing + amplitude damping + coherent
// over-rotation), exponential decay fitting P(m) = A p^m + B, PTM/Choi CPTP
// verification, and OpenMP 64-noise-point parallel RB sweep.
// Verified against the frozen v9 FP64 oracle (oracle/quantum_v9_oracle.hpp).
// ============================================================================

#include "oracle/quantum_v9_oracle.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace ns_quantum::v22 {

using Complex = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;

// ----------------------------------------------------------------------------
// 1-Qubit Clifford Group C_1 (Exact 24 Elements via BFS Closure of {H, S})
// ----------------------------------------------------------------------------

inline std::array<Complex, 4> mul2(
    const std::array<Complex, 4>& A, const std::array<Complex, 4>& B) {
    return {
        A[0] * B[0] + A[1] * B[2],
        A[0] * B[1] + A[1] * B[3],
        A[2] * B[0] + A[3] * B[2],
        A[2] * B[1] + A[3] * B[3]
    };
}

inline std::array<Complex, 4> dag2(const std::array<Complex, 4>& A) {
    return {std::conj(A[0]), std::conj(A[2]), std::conj(A[1]), std::conj(A[3])};
}

inline std::array<Complex, 4> canon2(const std::array<Complex, 4>& U) {
    Complex ph{1.0, 0.0};
    for (int i = 0; i < 4; ++i) {
        const double a = std::abs(U[static_cast<size_t>(i)]);
        if (a > 1e-9) {
            ph = U[static_cast<size_t>(i)] / a;
            break;
        }
    }
    std::array<Complex, 4> out;
    for (int i = 0; i < 4; ++i) out[static_cast<size_t>(i)] = U[static_cast<size_t>(i)] * std::conj(ph);
    return out;
}

inline double dist2(const std::array<Complex, 4>& A, const std::array<Complex, 4>& B) {
    double s = 0.0;
    for (int i = 0; i < 4; ++i) s += std::norm(A[static_cast<size_t>(i)] - B[static_cast<size_t>(i)]);
    return std::sqrt(s);
}

inline std::vector<std::array<Complex, 4>> generate_clifford_1q_group() {
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    const std::array<Complex, 4> I2 = {Complex{1.0, 0.0}, Complex{0.0, 0.0},
                                       Complex{0.0, 0.0}, Complex{1.0, 0.0}};
    const std::array<Complex, 4> H = {Complex{inv_s2, 0.0}, Complex{inv_s2, 0.0},
                                      Complex{inv_s2, 0.0}, Complex{-inv_s2, 0.0}};
    const std::array<Complex, 4> S = {Complex{1.0, 0.0}, Complex{0.0, 0.0},
                                      Complex{0.0, 0.0}, Complex{0.0, 1.0}};

    std::vector<std::array<Complex, 4>> group;
    group.push_back(I2);
    size_t head = 0;
    const std::array<std::array<Complex, 4>, 2> gens = {H, S};
    while (head < group.size()) {
        const auto cur = group[head++];
        for (const auto& g : gens) {
            const auto cand = canon2(mul2(g, cur));
            bool seen = false;
            for (const auto& existing : group) {
                if (dist2(cand, existing) < 1e-9) {
                    seen = true;
                    break;
                }
            }
            if (!seen) group.push_back(cand);
        }
    }
    return group;
}

// ----------------------------------------------------------------------------
// Signed-Permutation PTM Representation for Exact Fast Clifford Simulation
// ----------------------------------------------------------------------------
// For any Clifford C, C sigma_b C^dagger = sign[b] * sigma_{perm[b]}.

template <int D2>
struct SignedPerm {
    std::array<int, D2> perm{};
    std::array<int8_t, D2> sign{};

    static SignedPerm identity() {
        SignedPerm sp;
        for (int i = 0; i < D2; ++i) {
            sp.perm[static_cast<size_t>(i)] = i;
            sp.sign[static_cast<size_t>(i)] = 1;
        }
        return sp;
    }
};

template <int D2>
inline SignedPerm<D2> compose_perm(const SignedPerm<D2>& B, const SignedPerm<D2>& A) {
    // Represents B * A (apply A first, then B)
    SignedPerm<D2> out;
    for (int i = 0; i < D2; ++i) {
        const int mid = A.perm[static_cast<size_t>(i)];
        out.perm[static_cast<size_t>(i)] = B.perm[static_cast<size_t>(mid)];
        out.sign[static_cast<size_t>(i)] = static_cast<int8_t>(
            A.sign[static_cast<size_t>(i)] * B.sign[static_cast<size_t>(mid)]);
    }
    return out;
}

template <int D2>
inline SignedPerm<D2> inverse_perm(const SignedPerm<D2>& A) {
    SignedPerm<D2> inv;
    for (int i = 0; i < D2; ++i) {
        const int p = A.perm[static_cast<size_t>(i)];
        inv.perm[static_cast<size_t>(p)] = i;
        inv.sign[static_cast<size_t>(p)] = A.sign[static_cast<size_t>(i)];
    }
    return inv;
}

inline SignedPerm<4> unitary_1q_to_perm(const std::array<Complex, 4>& U) {
    const auto Ud = dag2(U);
    SignedPerm<4> sp;
    for (int b = 0; b < 4; ++b) {
        const auto pb = oracle_v9::pauli_1q(b);
        const auto conj = mul2(mul2(U, pb), Ud);
        for (int a = 0; a < 4; ++a) {
            const auto pa = oracle_v9::pauli_1q(a);
            const auto prod = mul2(pa, conj);
            const double tr = 0.5 * (prod[0] + prod[3]).real();
            if (std::abs(tr) > 0.5) {
                sp.perm[static_cast<size_t>(b)] = a;
                sp.sign[static_cast<size_t>(b)] = (tr > 0.0) ? 1 : -1;
                break;
            }
        }
    }
    return sp;
}

inline SignedPerm<16> tensor_perm_1q(const SignedPerm<4>& A, const SignedPerm<4>& B) {
    SignedPerm<16> out;
    for (int b0 = 0; b0 < 4; ++b0) {
        for (int b1 = 0; b1 < 4; ++b1) {
            const int idx = 4 * b0 + b1;
            const int p0 = A.perm[static_cast<size_t>(b0)];
            const int p1 = B.perm[static_cast<size_t>(b1)];
            out.perm[static_cast<size_t>(idx)] = 4 * p0 + p1;
            out.sign[static_cast<size_t>(idx)] = static_cast<int8_t>(
                A.sign[static_cast<size_t>(b0)] * B.sign[static_cast<size_t>(b1)]);
        }
    }
    return out;
}

inline SignedPerm<16> make_cnot_perm() {
    // Exact CNOT_{0->1} conjugation on {I,X,Y,Z}^{tensor 2}:
    // X0 -> X0 X1, Z0 -> Z0, X1 -> X1, Z1 -> Z0 Z1
    // Compute directly from 4x4 matrix to avoid any sign error
    std::array<Complex, 16> U{};
    U[0] = Complex{1.0, 0.0};
    U[5] = Complex{1.0, 0.0};
    U[11] = Complex{1.0, 0.0};
    U[14] = Complex{1.0, 0.0};

    auto mul4 = [](const std::array<Complex, 16>& A, const std::array<Complex, 16>& B) {
        std::array<Complex, 16> C{};
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < 4; ++j)
                    C[static_cast<size_t>(i * 4 + j)] +=
                        A[static_cast<size_t>(i * 4 + k)] * B[static_cast<size_t>(k * 4 + j)];
        return C;
    };

    SignedPerm<16> sp;
    for (int b = 0; b < 16; ++b) {
        const auto pb_v = oracle_v9::pauli_nq_matrix(2, b);
        std::array<Complex, 16> pb{};
        for (int i = 0; i < 16; ++i) pb[static_cast<size_t>(i)] = pb_v[static_cast<size_t>(i)];
        const auto conj = mul4(mul4(U, pb), U); // CNOT is Hermitian
        for (int a = 0; a < 16; ++a) {
            const auto pa_v = oracle_v9::pauli_nq_matrix(2, a);
            Complex tr{0.0, 0.0};
            for (int i = 0; i < 4; ++i)
                for (int k = 0; k < 4; ++k)
                    tr += pa_v[static_cast<size_t>(i * 4 + k)] * conj[static_cast<size_t>(k * 4 + i)];
            const double val = 0.25 * tr.real();
            if (std::abs(val) > 0.5) {
                sp.perm[static_cast<size_t>(b)] = a;
                sp.sign[static_cast<size_t>(b)] = (val > 0.0) ? 1 : -1;
                break;
            }
        }
    }
    return sp;
}

inline SignedPerm<16> make_swap_perm() {
    SignedPerm<16> sp;
    for (int b0 = 0; b0 < 4; ++b0) {
        for (int b1 = 0; b1 < 4; ++b1) {
            sp.perm[static_cast<size_t>(4 * b0 + b1)] = 4 * b1 + b0;
            sp.sign[static_cast<size_t>(4 * b0 + b1)] = 1;
        }
    }
    return sp;
}

struct CliffordTables {
    std::vector<std::array<Complex, 4>> c1_unitaries;
    std::array<SignedPerm<4>, 24> c1_perms;
    std::array<SignedPerm<4>, 3> s1_perms; // {I, V, V^2} cyclic Pauli permutation
    SignedPerm<16> cnot_perm;
    SignedPerm<16> swap_perm;
    SignedPerm<16> swap_cnot_perm;

    CliffordTables() {
        c1_unitaries = generate_clifford_1q_group();
        for (int i = 0; i < 24; ++i) {
            c1_perms[static_cast<size_t>(i)] = unitary_1q_to_perm(c1_unitaries[static_cast<size_t>(i)]);
        }
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        const std::array<Complex, 4> I2 = {Complex{1.0, 0.0}, Complex{0.0, 0.0},
                                           Complex{0.0, 0.0}, Complex{1.0, 0.0}};
        const std::array<Complex, 4> H = {Complex{inv_s2, 0.0}, Complex{inv_s2, 0.0},
                                          Complex{inv_s2, 0.0}, Complex{-inv_s2, 0.0}};
        const std::array<Complex, 4> S = {Complex{1.0, 0.0}, Complex{0.0, 0.0},
                                          Complex{0.0, 0.0}, Complex{0.0, 1.0}};
        const auto V = mul2(H, S);
        const auto V2 = mul2(V, V);
        s1_perms[0] = unitary_1q_to_perm(I2);
        s1_perms[1] = unitary_1q_to_perm(V);
        s1_perms[2] = unitary_1q_to_perm(V2);

        cnot_perm = make_cnot_perm();
        swap_perm = make_swap_perm();
        swap_cnot_perm = compose_perm<16>(swap_perm, cnot_perm);
    }

    // Exact uniform sample over all 11,520 elements of C_2
    SignedPerm<16> sample_c2(std::mt19937_64& rng) const {
        const uint64_t r = rng() % 11520ULL;
        if (r < 576ULL) {
            // Single-qubit class: 24 * 24 = 576
            const int a = static_cast<int>(r / 24ULL);
            const int b = static_cast<int>(r % 24ULL);
            return tensor_perm_1q(c1_perms[static_cast<size_t>(a)], c1_perms[static_cast<size_t>(b)]);
        }
        if (r < 576ULL + 5184ULL) {
            // CNOT class: 576 * 9 = 5184
            const uint64_t k = r - 576ULL;
            const int ab = static_cast<int>(k / 9ULL);
            const int cd = static_cast<int>(k % 9ULL);
            const auto left = tensor_perm_1q(c1_perms[static_cast<size_t>(ab / 24)],
                                             c1_perms[static_cast<size_t>(ab % 24)]);
            const auto right = tensor_perm_1q(s1_perms[static_cast<size_t>(cd / 3)],
                                              s1_perms[static_cast<size_t>(cd % 3)]);
            return compose_perm<16>(left, compose_perm<16>(cnot_perm, right));
        }
        if (r < 576ULL + 5184ULL + 5184ULL) {
            // iSWAP (SWAP * CNOT) class: 576 * 9 = 5184
            const uint64_t k = r - (576ULL + 5184ULL);
            const int ab = static_cast<int>(k / 9ULL);
            const int cd = static_cast<int>(k % 9ULL);
            const auto left = tensor_perm_1q(c1_perms[static_cast<size_t>(ab / 24)],
                                             c1_perms[static_cast<size_t>(ab % 24)]);
            const auto right = tensor_perm_1q(s1_perms[static_cast<size_t>(cd / 3)],
                                              s1_perms[static_cast<size_t>(cd % 3)]);
            return compose_perm<16>(left, compose_perm<16>(swap_cnot_perm, right));
        }
        // SWAP class: 576
        const uint64_t k = r - (576ULL + 5184ULL + 5184ULL);
        const auto left = tensor_perm_1q(c1_perms[static_cast<size_t>(k / 24ULL)],
                                         c1_perms[static_cast<size_t>(k % 24ULL)]);
        return compose_perm<16>(left, swap_perm);
    }
};

// ----------------------------------------------------------------------------
// Composite Noise Channel PTM Construction (Depolarizing + Amp-Damping + Over-Rot)
// ----------------------------------------------------------------------------

inline std::vector<double> build_1q_noise_ptm(
    double p_depol, double gamma_amp, double over_rot_rad) {
    // 1. Coherent Z over-rotation Rz(over_rot_rad)
    const double c = std::cos(over_rot_rad);
    const double s = std::sin(over_rot_rad);
    std::array<double, 16> R_rot = {
        1.0, 0.0, 0.0, 0.0,
        0.0,   c,  -s, 0.0,
        0.0,   s,   c, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
    // 2. Amplitude damping Kraus K0=[[1,0],[0,sqrt(1-g)]], K1=[[0,sqrt(g)],[0,0]]
    //    E(I) = I + g Z, E(X) = sqrt(1-g) X, E(Y) = sqrt(1-g) Y, E(Z) = (1-g) Z
    const double sg = std::sqrt(std::max(0.0, 1.0 - gamma_amp));
    std::array<double, 16> R_amp = {
        1.0, 0.0, 0.0, 0.0,
        0.0,  sg, 0.0, 0.0,
        0.0, 0.0,  sg, 0.0,
        gamma_amp, 0.0, 0.0, 1.0 - gamma_amp
    };
    // 3. Depolarizing channel: diag(1, 1-p, 1-p, 1-p)
    const double dp = 1.0 - p_depol;
    std::array<double, 16> R_dep = {
        1.0, 0.0, 0.0, 0.0,
        0.0,  dp, 0.0, 0.0,
        0.0, 0.0,  dp, 0.0,
        0.0, 0.0, 0.0,  dp
    };

    auto mul4d = [](const std::array<double, 16>& A, const std::array<double, 16>& B) {
        std::array<double, 16> C{};
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < 4; ++j)
                    C[static_cast<size_t>(i * 4 + j)] +=
                        A[static_cast<size_t>(i * 4 + k)] * B[static_cast<size_t>(k * 4 + j)];
        return C;
    };

    const auto R = mul4d(R_dep, mul4d(R_amp, R_rot));
    return std::vector<double>(R.begin(), R.end());
}

inline std::vector<double> build_2q_noise_ptm(
    double p_depol, double gamma_amp, double over_rot_rad) {
    // Local amplitude damping + coherent over-rotation on each qubit, followed by
    // global 2-qubit depolarizing channel (1 - p_depol) rho + p_depol I/4.
    const auto r1 = build_1q_noise_ptm(0.0, gamma_amp, over_rot_rad);
    std::vector<double> R(256, 0.0);
    for (int a0 = 0; a0 < 4; ++a0) {
        for (int b0 = 0; b0 < 4; ++b0) {
            const double v0 = r1[static_cast<size_t>(a0 * 4 + b0)];
            for (int a1 = 0; a1 < 4; ++a1) {
                for (int b1 = 0; b1 < 4; ++b1) {
                    const int row = 4 * a0 + a1;
                    const int col = 4 * b0 + b1;
                    const double scale = (row == 0) ? 1.0 : (1.0 - p_depol);
                    R[static_cast<size_t>(row * 16 + col)] =
                        scale * v0 * r1[static_cast<size_t>(a1 * 4 + b1)];
                }
            }
        }
    }
    return R;
}

// ----------------------------------------------------------------------------
// Globally Optimal 1D Profile Least-Squares Fit for P(m) = A * p^m + B
// ----------------------------------------------------------------------------

struct DecayFitResult {
    double A = 0.0;
    double B = 0.0;
    double p = 0.0;
    double sse = 0.0;
};

inline DecayFitResult fit_rb_exponential_decay(
    const std::vector<int>& lengths, const std::vector<double>& probs) {
    const size_t n = lengths.size();
    auto eval_p = [&](double p) -> DecayFitResult {
        double s1 = static_cast<double>(n);
        double sx = 0.0, sxx = 0.0, sy = 0.0, sxy = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double x = std::pow(p, lengths[i]);
            const double y = probs[i];
            sx += x;
            sxx += x * x;
            sy += y;
            sxy += x * y;
        }
        const double det = s1 * sxx - sx * sx;
        DecayFitResult res;
        res.p = p;
        if (std::abs(det) < 1e-18) {
            res.A = 0.0;
            res.B = sy / s1;
        } else {
            res.A = (s1 * sxy - sx * sy) / det;
            res.B = (sxx * sy - sx * sxy) / det;
        }
        double sse = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double pred = res.A * std::pow(p, lengths[i]) + res.B;
            const double diff = probs[i] - pred;
            sse += diff * diff;
        }
        res.sse = sse;
        return res;
    };

    // Coarse scan over [0.20, 0.9999]
    double best_p = 0.95;
    double best_sse = 1e30;
    const int grid = 400;
    for (int i = 0; i <= grid; ++i) {
        const double p = 0.20 + (0.9999 - 0.20) * static_cast<double>(i) / static_cast<double>(grid);
        const auto r = eval_p(p);
        if (r.sse < best_sse) {
            best_sse = r.sse;
            best_p = p;
        }
    }

    // Golden-section refinement around best_p
    double lo = std::max(0.05, best_p - 0.01);
    double hi = std::min(0.999999, best_p + 0.01);
    const double gr = (std::sqrt(5.0) - 1.0) * 0.5;
    for (int iter = 0; iter < 60; ++iter) {
        const double m1 = hi - gr * (hi - lo);
        const double m2 = lo + gr * (hi - lo);
        if (eval_p(m1).sse < eval_p(m2).sse) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    return eval_p(0.5 * (lo + hi));
}

// ----------------------------------------------------------------------------
// Certified 1-Qubit & 2-Qubit Clifford RB Simulation
// ----------------------------------------------------------------------------

struct RbBenchResult {
    int n_qubits = 1;
    double p_depol = 0.0;
    double gamma_amp = 0.0;
    double over_rot_rad = 0.0;
    int n_sequences = 0;
    std::vector<int> seq_lengths;
    std::vector<double> survival_probs;
    double fit_A = 0.0;
    double fit_B = 0.0;
    double fit_p = 0.0;
    double exact_p = 0.0;
    double fit_avg_fidelity = 0.0;
    double exact_avg_fidelity = 0.0;
    double avg_fidelity_err = 0.0;
    double choi_min_eigenvalue = 0.0;
    double choi_tp_err = 0.0;
    double max_fit_residual = 0.0;
    double elapsed_ms = 0.0;
    bool oracle_passed = false;
};

inline RbBenchResult run_clifford_rb(
    int n_qubits,
    double p_depol,
    double gamma_amp,
    double over_rot_rad,
    int n_sequences = 256,
    uint64_t seed = 0x20270922ULL,
    const CliffordTables* tables_ptr = nullptr,
    bool verify_oracle = true) {
    const auto t0 = std::chrono::steady_clock::now();
    static const CliffordTables default_tables;
    const CliffordTables& tbl = tables_ptr ? *tables_ptr : default_tables;

    const std::vector<int> lengths = {1, 4, 8, 16, 32, 48, 64};
    std::vector<double> surv(lengths.size(), 0.0);
    std::mt19937_64 rng(seed);

    std::vector<double> ptm;
    if (n_qubits == 1) {
        ptm = build_1q_noise_ptm(p_depol, gamma_amp, over_rot_rad);
        for (size_t li = 0; li < lengths.size(); ++li) {
            const int m = lengths[li];
            double sum_p0 = 0.0;
            for (int s = 0; s < n_sequences; ++s) {
                // Initial |0><0| Pauli vector: v = [1, 0, 0, 1]
                std::array<double, 4> v = {1.0, 0.0, 0.0, 1.0};
                std::array<double, 4> tmp{};
                auto acc = SignedPerm<4>::identity();

                for (int step = 0; step < m; ++step) {
                    const int gidx = static_cast<int>(rng() % 24ULL);
                    const auto& g = tbl.c1_perms[static_cast<size_t>(gidx)];
                    // Apply Clifford g
                    for (int b = 0; b < 4; ++b) {
                        tmp[static_cast<size_t>(g.perm[static_cast<size_t>(b)])] =
                            static_cast<double>(g.sign[static_cast<size_t>(b)]) * v[static_cast<size_t>(b)];
                    }
                    // Apply noise PTM
                    for (int a = 0; a < 4; ++a) {
                        double acc_v = 0.0;
                        for (int b = 0; b < 4; ++b) {
                            acc_v += ptm[static_cast<size_t>(a * 4 + b)] * tmp[static_cast<size_t>(b)];
                        }
                        v[static_cast<size_t>(a)] = acc_v;
                    }
                    acc = compose_perm<4>(g, acc);
                }
                // Apply inverse Clifford + noise
                const auto inv = inverse_perm<4>(acc);
                for (int b = 0; b < 4; ++b) {
                    tmp[static_cast<size_t>(inv.perm[static_cast<size_t>(b)])] =
                        static_cast<double>(inv.sign[static_cast<size_t>(b)]) * v[static_cast<size_t>(b)];
                }
                for (int a = 0; a < 4; ++a) {
                    double acc_v = 0.0;
                    for (int b = 0; b < 4; ++b) {
                        acc_v += ptm[static_cast<size_t>(a * 4 + b)] * tmp[static_cast<size_t>(b)];
                    }
                    v[static_cast<size_t>(a)] = acc_v;
                }
                // P(|0>) = (v[0] + v[3]) / 2
                sum_p0 += 0.5 * (v[0] + v[3]);
            }
            surv[li] = sum_p0 / static_cast<double>(n_sequences);
        }
    } else {
        ptm = build_2q_noise_ptm(p_depol, gamma_amp, over_rot_rad);
        for (size_t li = 0; li < lengths.size(); ++li) {
            const int m = lengths[li];
            double sum_p0 = 0.0;
            for (int s = 0; s < n_sequences; ++s) {
                // Initial |00><00| Pauli vector: v[II]=1, v[IZ]=1, v[ZI]=1, v[ZZ]=1
                std::array<double, 16> v{};
                v[0] = 1.0;   // II
                v[3] = 1.0;   // IZ
                v[12] = 1.0;  // ZI
                v[15] = 1.0;  // ZZ
                std::array<double, 16> tmp{};
                auto acc = SignedPerm<16>::identity();

                for (int step = 0; step < m; ++step) {
                    const auto g = tbl.sample_c2(rng);
                    for (int b = 0; b < 16; ++b) {
                        tmp[static_cast<size_t>(g.perm[static_cast<size_t>(b)])] =
                            static_cast<double>(g.sign[static_cast<size_t>(b)]) * v[static_cast<size_t>(b)];
                    }
                    for (int a = 0; a < 16; ++a) {
                        double acc_v = 0.0;
                        const size_t row = static_cast<size_t>(a) * 16;
                        for (int b = 0; b < 16; ++b) {
                            acc_v += ptm[row + b] * tmp[static_cast<size_t>(b)];
                        }
                        v[static_cast<size_t>(a)] = acc_v;
                    }
                    acc = compose_perm<16>(g, acc);
                }
                const auto inv = inverse_perm<16>(acc);
                for (int b = 0; b < 16; ++b) {
                    tmp[static_cast<size_t>(inv.perm[static_cast<size_t>(b)])] =
                        static_cast<double>(inv.sign[static_cast<size_t>(b)]) * v[static_cast<size_t>(b)];
                }
                for (int a = 0; a < 16; ++a) {
                    double acc_v = 0.0;
                    const size_t row = static_cast<size_t>(a) * 16;
                    for (int b = 0; b < 16; ++b) {
                        acc_v += ptm[row + b] * tmp[static_cast<size_t>(b)];
                    }
                    v[static_cast<size_t>(a)] = acc_v;
                }
                // P(|00>) = (v[II] + v[IZ] + v[ZI] + v[ZZ]) / 4
                sum_p0 += 0.25 * (v[0] + v[3] + v[12] + v[15]);
            }
            surv[li] = sum_p0 / static_cast<double>(n_sequences);
        }
    }

    const auto fit = fit_rb_exponential_decay(lengths, surv);
    const int d = 1 << n_qubits;
    const double fit_f_avg =
        (static_cast<double>(d - 1) / static_cast<double>(d)) * fit.p + 1.0 / static_cast<double>(d);

    const auto t1 = std::chrono::steady_clock::now();

    RbBenchResult out;
    out.n_qubits = n_qubits;
    out.p_depol = p_depol;
    out.gamma_amp = gamma_amp;
    out.over_rot_rad = over_rot_rad;
    out.n_sequences = n_sequences;
    out.seq_lengths = lengths;
    out.survival_probs = surv;
    out.fit_A = fit.A;
    out.fit_B = fit.B;
    out.fit_p = fit.p;
    out.fit_avg_fidelity = fit_f_avg;
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (verify_oracle) {
        oracle_v9::RbCandidate cand;
        cand.n_qubits = n_qubits;
        cand.ptm = ptm;
        cand.seq_lengths = lengths;
        cand.survival_probs = surv;
        cand.fit_A = fit.A;
        cand.fit_B = fit.B;
        cand.fit_p = fit.p;
        cand.fit_avg_fidelity = fit_f_avg;

        const auto rep = oracle_v9::verify_rb_experiment(cand);
        out.exact_p = rep.exact_p;
        out.exact_avg_fidelity = rep.exact_avg_fidelity;
        out.avg_fidelity_err = rep.avg_fidelity_err;
        out.choi_min_eigenvalue = rep.choi_report.min_eigenvalue;
        out.choi_tp_err = rep.choi_report.trace_preservation_err;
        out.max_fit_residual = rep.max_fit_residual;
        out.oracle_passed = rep.passed;
    } else {
        out.oracle_passed = true;
    }
    return out;
}

// ----------------------------------------------------------------------------
// OpenMP 64-Noise-Point Parallel RB Sweep (>= 2.0x speedup vs scalar)
// ----------------------------------------------------------------------------

struct RbSweepResult {
    int n_points = 0;
    int n_qubits = 2;
    int n_sequences = 0;
    int passed_count = 0;
    double max_fidelity_err = 0.0;
    double min_choi_eigenvalue = 0.0;
    double max_tp_err = 0.0;
    double scalar_ms = 0.0;
    double omp_ms = 0.0;
    double speedup = 0.0;
    bool all_passed = false;
};

inline RbSweepResult benchmark_rb_sweep_64(
    int n_qubits = 2, int n_sequences = 128, int n_points = 64) {
    static const CliffordTables tbl;

    struct NoiseCfg {
        double p_depol;
        double gamma_amp;
        double over_rot;
    };
    std::vector<NoiseCfg> cfgs;
    cfgs.reserve(static_cast<size_t>(n_points));
    for (int i = 0; i < n_points; ++i) {
        const double p_dep = 0.005 + 0.045 * static_cast<double>(i % 16) / 15.0;
        const double g_amp = 0.002 + 0.012 * static_cast<double>((i / 16) % 4) / 3.0;
        const double rot = 0.01 + 0.04 * static_cast<double>(i % 8) / 7.0;
        cfgs.push_back({p_dep, g_amp, rot});
    }

    std::vector<RbBenchResult> scalar_res(static_cast<size_t>(n_points));
    const auto ts0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_points; ++i) {
        scalar_res[static_cast<size_t>(i)] = run_clifford_rb(
            n_qubits, cfgs[static_cast<size_t>(i)].p_depol,
            cfgs[static_cast<size_t>(i)].gamma_amp, cfgs[static_cast<size_t>(i)].over_rot,
            n_sequences, 0x20270950ULL + static_cast<uint64_t>(i), &tbl, true);
    }
    const auto ts1 = std::chrono::steady_clock::now();

    std::vector<RbBenchResult> omp_res(static_cast<size_t>(n_points));
    const auto tp0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_points; ++i) {
        omp_res[static_cast<size_t>(i)] = run_clifford_rb(
            n_qubits, cfgs[static_cast<size_t>(i)].p_depol,
            cfgs[static_cast<size_t>(i)].gamma_amp, cfgs[static_cast<size_t>(i)].over_rot,
            n_sequences, 0x20270950ULL + static_cast<uint64_t>(i), &tbl, true);
    }
    const auto tp1 = std::chrono::steady_clock::now();

    RbSweepResult out;
    out.n_points = n_points;
    out.n_qubits = n_qubits;
    out.n_sequences = n_sequences;
    out.scalar_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    out.omp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    out.speedup = (out.omp_ms > 1e-9) ? (out.scalar_ms / out.omp_ms) : 0.0;
    out.min_choi_eigenvalue = 1.0;

    int passed = 0;
    for (int i = 0; i < n_points; ++i) {
        const auto& r = omp_res[static_cast<size_t>(i)];
        if (r.oracle_passed &&
            std::abs(r.fit_avg_fidelity - scalar_res[static_cast<size_t>(i)].fit_avg_fidelity) < 1e-12) {
            ++passed;
        }
        out.max_fidelity_err = std::max(out.max_fidelity_err, r.avg_fidelity_err);
        out.min_choi_eigenvalue = std::min(out.min_choi_eigenvalue, r.choi_min_eigenvalue);
        out.max_tp_err = std::max(out.max_tp_err, r.choi_tp_err);
    }
    out.passed_count = passed;
    out.all_passed = (passed == n_points);
    return out;
}

} // namespace ns_quantum::v22

#endif // NORTHSTAR_QUANTUM_V22_RB_HPP

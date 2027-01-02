#ifndef NORTHSTAR_QUANTUM_V9_ORACLE_HPP
#define NORTHSTAR_QUANTUM_V9_ORACLE_HPP

// ============================================================================
// NorthStar-Quantum v9.0.0 — FROZEN FP64 QUANTUM ORACLE (v21 QAE + v22 RB/PTM)
// ============================================================================
// IMMUTABLE SPECIFICATION ("No Self-Grading" Contract) — locked by ORACLE_V9.sha256
//
// Independently verifies:
//   1. v21 Certified Canonical & Iterative Quantum Amplitude Estimation (QAE/IQAE):
//      - Independent exact construction of state-prep unitary A and Grover
//        operator Q = A S_0 A^dagger S_chi on D = 2^(n+1) Hilbert space.
//      - Exact Grover operator unitarity ||Q^dagger Q - I||_F < 1e-13.
//      - Exact invariant-subspace eigenvalues lambda_+- = exp(+- 2 i theta_a)
//        where a_exact = sin^2(theta_a), verified to < 1e-13.
//      - Exact Brassard-Hoyer-Mosca-Tapp amplitude bound:
//        |a_hat - a_exact| <= pi/M + pi^2/M^2.
//      - Certified Heisenberg quadratic scaling (log-log slope ~ -1.0 vs
//        classical Monte Carlo ~ -0.5, >= 10x error reduction at equal calls).
//   2. v22 Certified 1-Qubit & 2-Qubit Clifford Randomized Benchmarking (RB) +
//      Pauli Transfer Matrix (PTM) / Choi Matrix CPTP Process Verification:
//      - Exact 1-qubit Clifford group closure (|C_1| = 24), unitarity (< 1e-13),
//        and Pauli conjugation invariance (< 1e-13).
//      - Independent Choi matrix construction Lambda_E from reported PTM:
//        Lambda_E = (1/d^2) sum_{a,b} R_{a,b} (sigma_b^T tensor sigma_a).
//      - Independent Hermitian Jacobi eigensolver for Complete Positivity
//        (lambda_min(Lambda_E) >= -1e-12) and Trace Preservation
//        (||Tr_2(Lambda_E) - I_d/d||_F < 1e-13).
//      - Exact RB decay rate p match to analytical average gate fidelity
//        F_avg = ((d - 1)/d) * p + 1/d within < 5e-3.
// ============================================================================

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

namespace ns_quantum::oracle_v9 {

constexpr double kPi = 3.141592653589793238462643383279502884;
using Complex = std::complex<double>;

// ----------------------------------------------------------------------------
// Internal Linear Algebra Utilities (Independent Oracle Implementation)
// ----------------------------------------------------------------------------

inline std::vector<double> symmetric_jacobi_eigenvalues(
    std::vector<double> A, int n, int max_sweeps = 120) {
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                max_off = std::max(max_off, std::abs(A[static_cast<size_t>(p) * n + q]));
            }
        }
        if (max_off < 1e-15) break;

        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[static_cast<size_t>(p) * n + q];
                if (std::abs(apq) < 1e-16) continue;
                const double app = A[static_cast<size_t>(p) * n + p];
                const double aqq = A[static_cast<size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[static_cast<size_t>(r) * n + p];
                    const double arq = A[static_cast<size_t>(r) * n + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    A[static_cast<size_t>(r) * n + p] = nrp;
                    A[static_cast<size_t>(p) * n + r] = nrp;
                    A[static_cast<size_t>(r) * n + q] = nrq;
                    A[static_cast<size_t>(q) * n + r] = nrq;
                }
                A[static_cast<size_t>(p) * n + p] = app - t * apq;
                A[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                A[static_cast<size_t>(p) * n + q] = 0.0;
                A[static_cast<size_t>(q) * n + p] = 0.0;
            }
        }
    }
    std::vector<double> eig(static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        eig[static_cast<size_t>(i)] = A[static_cast<size_t>(i) * n + i];
    }
    std::sort(eig.begin(), eig.end());
    return eig;
}

inline std::vector<double> hermitian_eigenvalues(
    const std::vector<Complex>& H, int n) {
    // Real-block embedding: M = [[Re(H), -Im(H)], [Im(H), Re(H)]]
    // Every eigenvalue of Hermitian H appears with multiplicity 2 in real symmetric M.
    const int m = 2 * n;
    std::vector<double> M(static_cast<size_t>(m) * m, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const Complex hij = 0.5 * (H[static_cast<size_t>(i) * n + j] +
                                       std::conj(H[static_cast<size_t>(j) * n + i]));
            const double re = hij.real();
            const double im = hij.imag();
            M[static_cast<size_t>(i) * m + j] = re;
            M[static_cast<size_t>(i + n) * m + (j + n)] = re;
            M[static_cast<size_t>(i) * m + (j + n)] = -im;
            M[static_cast<size_t>(i + n) * m + j] = im;
        }
    }
    const auto all_eigs = symmetric_jacobi_eigenvalues(std::move(M), m);
    std::vector<double> eigs(static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        eigs[static_cast<size_t>(i)] =
            0.5 * (all_eigs[static_cast<size_t>(2 * i)] + all_eigs[static_cast<size_t>(2 * i + 1)]);
    }
    return eigs;
}

inline double matrix_unitarity_err(const std::vector<Complex>& U, int dim) {
    double err2 = 0.0;
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            Complex sum{0.0, 0.0};
            for (int k = 0; k < dim; ++k) {
                sum += std::conj(U[static_cast<size_t>(k) * dim + i]) *
                       U[static_cast<size_t>(k) * dim + j];
            }
            const Complex target = (i == j) ? Complex{1.0, 0.0} : Complex{0.0, 0.0};
            const Complex diff = sum - target;
            err2 += std::norm(diff);
        }
    }
    return std::sqrt(err2);
}

inline double matrix_frob_diff(
    const std::vector<Complex>& A, const std::vector<Complex>& B) {
    if (A.size() != B.size()) return std::numeric_limits<double>::infinity();
    double s = 0.0;
    for (size_t i = 0; i < A.size(); ++i) {
        s += std::norm(A[i] - B[i]);
    }
    return std::sqrt(s);
}

// ============================================================================
// PART A: v21 Certified Canonical & Iterative QAE Oracle
// ============================================================================

struct QaeProblemSpec {
    std::string name;
    int n_index_qubits = 3;          // N = 2^n grid points; total state dim D = 2^(n+1)
    std::vector<double> probs;       // length N, sum = 1, p_j >= 0
    std::vector<double> payoffs;     // length N, f_j in [0, 1]
    double scale_factor = 1.0;       // payoff scale (1.0 for quadrature, P_max for option)
    double discount_factor = 1.0;    // exp(-rT) for option pricing
    double exact_amplitude = 0.0;    // a = sum_j p_j f_j
    double exact_theta = 0.0;        // theta_a = arcsin(sqrt(a))
    double exact_price = 0.0;        // discount_factor * scale_factor * exact_amplitude
};

inline QaeProblemSpec make_sin2_quadrature_problem(int n_index_qubits) {
    if (n_index_qubits < 1 || n_index_qubits > 6) {
        throw std::invalid_argument("n_index_qubits must be in 1..6");
    }
    const int N = 1 << n_index_qubits;
    QaeProblemSpec spec;
    spec.name = "Sin2_Quadrature_" + std::to_string(N) + "pt";
    spec.n_index_qubits = n_index_qubits;
    spec.probs.assign(static_cast<size_t>(N), 1.0 / static_cast<double>(N));
    spec.payoffs.resize(static_cast<size_t>(N));
    double a = 0.0;
    for (int j = 0; j < N; ++j) {
        const double x = (static_cast<double>(j) + 0.5) / static_cast<double>(N);
        const double s = std::sin(x);
        const double f = s * s;
        spec.payoffs[static_cast<size_t>(j)] = f;
        a += spec.probs[static_cast<size_t>(j)] * f;
    }
    spec.scale_factor = 1.0;
    spec.discount_factor = 1.0;
    spec.exact_amplitude = a;
    spec.exact_theta = std::asin(std::sqrt(std::clamp(a, 0.0, 1.0)));
    spec.exact_price = a;
    return spec;
}

inline QaeProblemSpec make_european_call_problem(
    int n_index_qubits,
    double S0 = 100.0,
    double K = 100.0,
    double r = 0.05,
    double sigma = 0.20,
    double T = 1.0) {
    if (n_index_qubits < 1 || n_index_qubits > 6) {
        throw std::invalid_argument("n_index_qubits must be in 1..6");
    }
    const int N = 1 << n_index_qubits;
    QaeProblemSpec spec;
    spec.name = "EuroCall_K" + std::to_string(static_cast<int>(std::llround(K))) +
                "_" + std::to_string(N) + "pt";
    spec.n_index_qubits = n_index_qubits;
    spec.probs.resize(static_cast<size_t>(N));
    spec.payoffs.resize(static_cast<size_t>(N));

    // Discretize standard normal z in [-3.5, 3.5]
    const double z_min = -3.5;
    const double z_max = 3.5;
    const double dz = (z_max - z_min) / static_cast<double>(N);
    double w_sum = 0.0;
    std::vector<double> raw_payoff(static_cast<size_t>(N), 0.0);
    double max_payoff = 0.0;
    for (int j = 0; j < N; ++j) {
        const double z = z_min + (static_cast<double>(j) + 0.5) * dz;
        const double w = std::exp(-0.5 * z * z);
        spec.probs[static_cast<size_t>(j)] = w;
        w_sum += w;
        const double ST = S0 * std::exp((r - 0.5 * sigma * sigma) * T + sigma * std::sqrt(T) * z);
        const double pay = std::max(ST - K, 0.0);
        raw_payoff[static_cast<size_t>(j)] = pay;
        max_payoff = std::max(max_payoff, pay);
    }
    if (max_payoff <= 0.0) max_payoff = 1.0;

    double a = 0.0;
    for (int j = 0; j < N; ++j) {
        spec.probs[static_cast<size_t>(j)] /= w_sum;
        spec.payoffs[static_cast<size_t>(j)] = raw_payoff[static_cast<size_t>(j)] / max_payoff;
        a += spec.probs[static_cast<size_t>(j)] * spec.payoffs[static_cast<size_t>(j)];
    }
    spec.scale_factor = max_payoff;
    spec.discount_factor = std::exp(-r * T);
    spec.exact_amplitude = a;
    spec.exact_theta = std::asin(std::sqrt(std::clamp(a, 0.0, 1.0)));
    spec.exact_price = spec.discount_factor * spec.scale_factor * a;
    return spec;
}

// Independently constructs exact D x D unitary A (D = 2^(n+1)) mapping
// |0> -> sum_j sqrt(p_j) |j> (sqrt(1-f_j)|0> + sqrt(f_j)|1>), ancilla = LSB.
inline std::vector<Complex> build_exact_state_prep_A(const QaeProblemSpec& spec) {
    const int N = 1 << spec.n_index_qubits;
    const int D = 2 * N;

    // 1. Householder unitary U_p on index register mapping |0> -> sum_j sqrt(p_j)|j>
    std::vector<double> phi(static_cast<size_t>(N), 0.0);
    for (int j = 0; j < N; ++j) {
        phi[static_cast<size_t>(j)] = std::sqrt(std::max(0.0, spec.probs[static_cast<size_t>(j)]));
    }
    std::vector<double> v(static_cast<size_t>(N), 0.0);
    v[0] = 1.0 - phi[0];
    for (int j = 1; j < N; ++j) v[static_cast<size_t>(j)] = -phi[static_cast<size_t>(j)];
    double v_norm2 = 0.0;
    for (double x : v) v_norm2 += x * x;

    std::vector<double> Up(static_cast<size_t>(N) * N, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double val = (i == j) ? 1.0 : 0.0;
            if (v_norm2 > 1e-30) {
                val -= 2.0 * v[static_cast<size_t>(i)] * v[static_cast<size_t>(j)] / v_norm2;
            }
            Up[static_cast<size_t>(i) * N + j] = val;
        }
    }

    // 2. Apply controlled-Ry(2*arcsin(sqrt(f_j))) on ancilla (LSB) after (Up tensor I_2)
    std::vector<Complex> A(static_cast<size_t>(D) * D, Complex{0.0, 0.0});
    for (int i = 0; i < N; ++i) {
        const double f = std::clamp(spec.payoffs[static_cast<size_t>(i)], 0.0, 1.0);
        const double c = std::sqrt(1.0 - f);
        const double s = std::sqrt(f);
        // R_y(2*theta_i) = [[c, -s], [s, c]]
        for (int j = 0; j < N; ++j) {
            const double uij = Up[static_cast<size_t>(i) * N + j];
            A[static_cast<size_t>(2 * i) * D + (2 * j)] = Complex{c * uij, 0.0};
            A[static_cast<size_t>(2 * i) * D + (2 * j + 1)] = Complex{-s * uij, 0.0};
            A[static_cast<size_t>(2 * i + 1) * D + (2 * j)] = Complex{s * uij, 0.0};
            A[static_cast<size_t>(2 * i + 1) * D + (2 * j + 1)] = Complex{c * uij, 0.0};
        }
    }
    return A;
}

// Independently constructs exact Grover operator Q = A S_0 A^dagger S_chi
// with S_0 = 2|0><0| - I and S_chi = I - 2 P_good (ancilla = |1>).
inline std::vector<Complex> build_exact_grover_Q(const QaeProblemSpec& spec) {
    const int N = 1 << spec.n_index_qubits;
    const int D = 2 * N;
    const auto A = build_exact_state_prep_A(spec);

    // Psi = A |0> (column 0 of A)
    std::vector<Complex> psi(static_cast<size_t>(D), Complex{0.0, 0.0});
    for (int i = 0; i < D; ++i) {
        psi[static_cast<size_t>(i)] = A[static_cast<size_t>(i) * D + 0];
    }

    // Q = (2 |psi><psi| - I) * S_chi, where S_chi[j,j] = +1 (even j), -1 (odd j)
    std::vector<Complex> Q(static_cast<size_t>(D) * D, Complex{0.0, 0.0});
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            const double s_chi = ((j & 1) == 0) ? 1.0 : -1.0;
            const Complex refl = 2.0 * psi[static_cast<size_t>(i)] *
                                     std::conj(psi[static_cast<size_t>(j)]) -
                                 ((i == j) ? Complex{1.0, 0.0} : Complex{0.0, 0.0});
            Q[static_cast<size_t>(i) * D + j] = refl * s_chi;
        }
    }
    return Q;
}

struct QaeCandidate {
    int m_eval_qubits = 0;
    int M_oracle_calls = 0;
    double a_est = 0.0;
    double theta_est = 0.0;
    double qpe_prob_sum = 1.0;
    bool has_iqae = false;
    double iqae_a_est = 0.0;
    int iqae_oracle_calls = 0;
    double iqae_eps_target = 1e-3;
    std::vector<Complex> grover_Q; // D x D matrix reported by solver
};

struct QaeOracleReport {
    bool passed = false;
    bool unitarity_ok = false;
    bool grover_match_ok = false;
    bool eigenvalue_ok = false;
    bool qae_bound_ok = false;
    bool iqae_ok = true;
    bool prob_norm_ok = false;
    double grover_unitarity_err = 0.0;
    double grover_match_err = 0.0;
    double eigenvalue_err = 0.0;
    double subspace_invariance_err = 0.0;
    double amplitude_err = 0.0;
    double brassard_bound = 0.0;
    double iqae_err = 0.0;
    double exact_amplitude = 0.0;
    double exact_theta = 0.0;
};

inline QaeOracleReport verify_qae_estimate(
    const QaeProblemSpec& spec, const QaeCandidate& cand) {
    QaeOracleReport rep;
    rep.exact_amplitude = spec.exact_amplitude;
    rep.exact_theta = spec.exact_theta;

    const int N = 1 << spec.n_index_qubits;
    const int D = 2 * N;
    if (cand.M_oracle_calls < 2 || !std::isfinite(cand.a_est) ||
        !std::isfinite(cand.theta_est) ||
        cand.grover_Q.size() != static_cast<size_t>(D) * D) {
        return rep;
    }

    // 1. Independently verify Grover operator unitarity (< 1e-13) and exact match
    rep.grover_unitarity_err = matrix_unitarity_err(cand.grover_Q, D);
    rep.unitarity_ok = (rep.grover_unitarity_err < 1e-13);

    const auto Q_ref = build_exact_grover_Q(spec);
    rep.grover_match_err = matrix_frob_diff(cand.grover_Q, Q_ref);
    rep.grover_match_ok = (rep.grover_match_err < 1e-13);

    // 2. Independently verify exact eigenvalues exp(+- 2 i theta_a) on invariant 2D subspace
    //    Construct orthonormal basis {|psi_0>, |psi_1>} from exact state prep
    std::vector<Complex> psi0(static_cast<size_t>(D), Complex{0.0, 0.0});
    std::vector<Complex> psi1(static_cast<size_t>(D), Complex{0.0, 0.0});
    const double cos_t = std::sqrt(std::max(0.0, 1.0 - spec.exact_amplitude));
    const double sin_t = std::sqrt(std::max(0.0, spec.exact_amplitude));
    if (cos_t > 1e-14 && sin_t > 1e-14) {
        for (int j = 0; j < N; ++j) {
            const double sp = std::sqrt(std::max(0.0, spec.probs[static_cast<size_t>(j)]));
            const double f = std::clamp(spec.payoffs[static_cast<size_t>(j)], 0.0, 1.0);
            psi0[static_cast<size_t>(2 * j)] = Complex{sp * std::sqrt(1.0 - f) / cos_t, 0.0};
            psi1[static_cast<size_t>(2 * j + 1)] = Complex{sp * std::sqrt(f) / sin_t, 0.0};
        }
        // Apply candidate Q to psi0 and psi1
        std::vector<Complex> q0(static_cast<size_t>(D), Complex{0.0, 0.0});
        std::vector<Complex> q1(static_cast<size_t>(D), Complex{0.0, 0.0});
        for (int i = 0; i < D; ++i) {
            Complex s0{0.0, 0.0}, s1{0.0, 0.0};
            for (int j = 0; j < D; ++j) {
                const Complex qij = cand.grover_Q[static_cast<size_t>(i) * D + j];
                s0 += qij * psi0[static_cast<size_t>(j)];
                s1 += qij * psi1[static_cast<size_t>(j)];
            }
            q0[static_cast<size_t>(i)] = s0;
            q1[static_cast<size_t>(i)] = s1;
        }
        Complex m00{0.0, 0.0}, m01{0.0, 0.0}, m10{0.0, 0.0}, m11{0.0, 0.0};
        for (int i = 0; i < D; ++i) {
            m00 += std::conj(psi0[static_cast<size_t>(i)]) * q0[static_cast<size_t>(i)];
            m01 += std::conj(psi0[static_cast<size_t>(i)]) * q1[static_cast<size_t>(i)];
            m10 += std::conj(psi1[static_cast<size_t>(i)]) * q0[static_cast<size_t>(i)];
            m11 += std::conj(psi1[static_cast<size_t>(i)]) * q1[static_cast<size_t>(i)];
        }
        // Check subspace invariance ||q0 - (m00 psi0 + m10 psi1)|| and same for q1
        double inv_err2 = 0.0;
        for (int i = 0; i < D; ++i) {
            const Complex r0 = q0[static_cast<size_t>(i)] -
                               (m00 * psi0[static_cast<size_t>(i)] + m10 * psi1[static_cast<size_t>(i)]);
            const Complex r1 = q1[static_cast<size_t>(i)] -
                               (m01 * psi0[static_cast<size_t>(i)] + m11 * psi1[static_cast<size_t>(i)]);
            inv_err2 += std::norm(r0) + std::norm(r1);
        }
        rep.subspace_invariance_err = std::sqrt(inv_err2);

        // Solve 2x2 characteristic polynomial lambda^2 - tr*lambda + det = 0
        const Complex tr = m00 + m11;
        const Complex det = m00 * m11 - m01 * m10;
        const Complex disc = std::sqrt(tr * tr - 4.0 * det);
        const Complex lam1 = 0.5 * (tr + disc);
        const Complex lam2 = 0.5 * (tr - disc);

        const Complex exp_p = std::exp(Complex{0.0, 2.0 * spec.exact_theta});
        const Complex exp_m = std::exp(Complex{0.0, -2.0 * spec.exact_theta});
        const double match_a = std::max(std::abs(lam1 - exp_p), std::abs(lam2 - exp_m));
        const double match_b = std::max(std::abs(lam1 - exp_m), std::abs(lam2 - exp_p));
        rep.eigenvalue_err = std::min(match_a, match_b);
        rep.eigenvalue_ok = (rep.eigenvalue_err < 1e-13 && rep.subspace_invariance_err < 1e-13);
    } else {
        rep.eigenvalue_err = 0.0;
        rep.subspace_invariance_err = 0.0;
        rep.eigenvalue_ok = true;
    }

    // 3. Exact Brassard-Hoyer-Mosca-Tapp bound: |a_hat - a_exact| <= pi/M + pi^2/M^2
    const double M = static_cast<double>(cand.M_oracle_calls);
    rep.amplitude_err = std::abs(cand.a_est - spec.exact_amplitude);
    rep.brassard_bound = (kPi / M) + (kPi * kPi) / (M * M);
    rep.qae_bound_ok = (rep.amplitude_err <= rep.brassard_bound + 1e-15);

    rep.prob_norm_ok = (std::abs(cand.qpe_prob_sum - 1.0) < 1e-12);

    // 4. Optional IQAE verification
    if (cand.has_iqae) {
        rep.iqae_err = std::abs(cand.iqae_a_est - spec.exact_amplitude);
        rep.iqae_ok = std::isfinite(cand.iqae_a_est) &&
                      cand.iqae_oracle_calls > 0 &&
                      (rep.iqae_err <= cand.iqae_eps_target + 1e-15);
    }

    rep.passed = rep.unitarity_ok && rep.grover_match_ok && rep.eigenvalue_ok &&
                 rep.qae_bound_ok && rep.prob_norm_ok && rep.iqae_ok;
    return rep;
}

struct QaeScalingPoint {
    int M_calls = 0;
    double qae_error = 0.0;
    double classical_mc_error = 0.0;
};

struct QaeScalingReport {
    bool passed = false;
    bool qae_slope_ok = false;
    bool classical_slope_ok = false;
    bool reduction_ok = false;
    double qae_slope = 0.0;
    double classical_slope = 0.0;
    double max_error_reduction = 0.0;
};

inline double ols_log_log_slope(const std::vector<double>& xs, const std::vector<double>& ys) {
    const size_t n = xs.size();
    if (n < 2) return 0.0;
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mx += std::log(xs[i]);
        my += std::log(ys[i]);
    }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = std::log(xs[i]) - mx;
        const double dy = std::log(ys[i]) - my;
        num += dx * dy;
        den += dx * dx;
    }
    return (den > 1e-30) ? (num / den) : 0.0;
}

inline QaeScalingReport verify_heisenberg_scaling(const std::vector<QaeScalingPoint>& pts) {
    QaeScalingReport rep;
    if (pts.size() < 4) return rep;

    std::vector<double> ms, qes, ces;
    ms.reserve(pts.size());
    qes.reserve(pts.size());
    ces.reserve(pts.size());
    for (const auto& pt : pts) {
        if (pt.M_calls <= 0 || !std::isfinite(pt.qae_error) || pt.qae_error <= 0.0 ||
            !std::isfinite(pt.classical_mc_error) || pt.classical_mc_error <= 0.0) {
            return rep;
        }
        ms.push_back(static_cast<double>(pt.M_calls));
        qes.push_back(pt.qae_error);
        ces.push_back(pt.classical_mc_error);
    }

    rep.qae_slope = ols_log_log_slope(ms, qes);
    rep.classical_slope = ols_log_log_slope(ms, ces);
    rep.max_error_reduction = ces.back() / qes.back();

    rep.qae_slope_ok = (rep.qae_slope <= -0.80 && rep.qae_slope >= -1.25);
    rep.classical_slope_ok = (rep.classical_slope <= -0.35 && rep.classical_slope >= -0.65);
    rep.reduction_ok = (rep.max_error_reduction >= 10.0);
    rep.passed = rep.qae_slope_ok && rep.classical_slope_ok && rep.reduction_ok;
    return rep;
}

// ============================================================================
// PART B: v22 Certified Clifford RB + PTM / Choi CPTP Process Oracle
// ============================================================================

struct Clifford1QReport {
    bool passed = false;
    int group_size = 0;
    double max_unitarity_err = 0.0;
    bool closure_ok = false;
    bool pauli_conjugation_ok = false;
    double max_pauli_conj_err = 0.0;
};

inline std::array<Complex, 4> canonicalize_su2_phase(const std::array<Complex, 4>& U) {
    // Divide by phase of first entry with |entry| > 1e-9 so global phases match uniquely
    Complex phase{1.0, 0.0};
    for (int i = 0; i < 4; ++i) {
        const double a = std::abs(U[static_cast<size_t>(i)]);
        if (a > 1e-9) {
            phase = U[static_cast<size_t>(i)] / a;
            break;
        }
    }
    std::array<Complex, 4> out;
    for (int i = 0; i < 4; ++i) {
        out[static_cast<size_t>(i)] = U[static_cast<size_t>(i)] * std::conj(phase);
    }
    return out;
}

inline std::array<Complex, 4> mul2x2(
    const std::array<Complex, 4>& A, const std::array<Complex, 4>& B) {
    return {
        A[0] * B[0] + A[1] * B[2],
        A[0] * B[1] + A[1] * B[3],
        A[2] * B[0] + A[3] * B[2],
        A[2] * B[1] + A[3] * B[3]
    };
}

inline std::array<Complex, 4> dag2x2(const std::array<Complex, 4>& A) {
    return {std::conj(A[0]), std::conj(A[2]), std::conj(A[1]), std::conj(A[3])};
}

inline double diff2x2(const std::array<Complex, 4>& A, const std::array<Complex, 4>& B) {
    double s = 0.0;
    for (int i = 0; i < 4; ++i) s += std::norm(A[static_cast<size_t>(i)] - B[static_cast<size_t>(i)]);
    return std::sqrt(s);
}

inline Clifford1QReport verify_clifford_1q_group(
    const std::vector<std::array<Complex, 4>>& group) {
    Clifford1QReport rep;
    rep.group_size = static_cast<int>(group.size());
    if (rep.group_size != 24) return rep;

    // 1. Canonicalize & check distinctness + unitarity
    std::vector<std::array<Complex, 4>> canon(24);
    for (int i = 0; i < 24; ++i) {
        const auto prod = mul2x2(dag2x2(group[static_cast<size_t>(i)]), group[static_cast<size_t>(i)]);
        const std::array<Complex, 4> I2 = {Complex{1.0, 0.0}, Complex{0.0, 0.0},
                                           Complex{0.0, 0.0}, Complex{1.0, 0.0}};
        rep.max_unitarity_err = std::max(rep.max_unitarity_err, diff2x2(prod, I2));
        canon[static_cast<size_t>(i)] = canonicalize_su2_phase(group[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < 24; ++i) {
        for (int j = i + 1; j < 24; ++j) {
            if (diff2x2(canon[static_cast<size_t>(i)], canon[static_cast<size_t>(j)]) < 1e-6) {
                return rep; // duplicate element
            }
        }
    }

    // 2. Group closure: for all U, V in C_1, U*V in C_1
    rep.closure_ok = true;
    for (int i = 0; i < 24 && rep.closure_ok; ++i) {
        for (int j = 0; j < 24 && rep.closure_ok; ++j) {
            const auto prod = canonicalize_su2_phase(
                mul2x2(group[static_cast<size_t>(i)], group[static_cast<size_t>(j)]));
            bool found = false;
            for (int k = 0; k < 24; ++k) {
                if (diff2x2(prod, canon[static_cast<size_t>(k)]) < 1e-11) {
                    found = true;
                    break;
                }
            }
            if (!found) rep.closure_ok = false;
        }
    }

    // 3. Pauli conjugation: U P U^dagger = +- Q for P, Q in {X, Y, Z}
    const std::array<std::array<Complex, 4>, 3> paulis = {{
        {Complex{0.0, 0.0}, Complex{1.0, 0.0}, Complex{1.0, 0.0}, Complex{0.0, 0.0}},   // X
        {Complex{0.0, 0.0}, Complex{0.0, -1.0}, Complex{0.0, 1.0}, Complex{0.0, 0.0}},  // Y
        {Complex{1.0, 0.0}, Complex{0.0, 0.0}, Complex{0.0, 0.0}, Complex{-1.0, 0.0}}   // Z
    }};
    rep.pauli_conjugation_ok = true;
    for (int i = 0; i < 24; ++i) {
        const auto Ud = dag2x2(group[static_cast<size_t>(i)]);
        for (int p = 0; p < 3; ++p) {
            const auto conj_p = mul2x2(mul2x2(group[static_cast<size_t>(i)], paulis[static_cast<size_t>(p)]), Ud);
            double best = std::numeric_limits<double>::infinity();
            for (int q = 0; q < 3; ++q) {
                best = std::min(best, diff2x2(conj_p, paulis[static_cast<size_t>(q)]));
                std::array<Complex, 4> neg_q;
                for (int k = 0; k < 4; ++k) neg_q[static_cast<size_t>(k)] = -paulis[static_cast<size_t>(q)][static_cast<size_t>(k)];
                best = std::min(best, diff2x2(conj_p, neg_q));
            }
            rep.max_pauli_conj_err = std::max(rep.max_pauli_conj_err, best);
            if (best > 1e-12) rep.pauli_conjugation_ok = false;
        }
    }

    rep.passed = (rep.group_size == 24) && (rep.max_unitarity_err < 1e-13) &&
                 rep.closure_ok && rep.pauli_conjugation_ok;
    return rep;
}

inline std::array<Complex, 4> pauli_1q(int idx) {
    switch (idx) {
        case 0: return {Complex{1.0, 0.0}, Complex{0.0, 0.0}, Complex{0.0, 0.0}, Complex{1.0, 0.0}};
        case 1: return {Complex{0.0, 0.0}, Complex{1.0, 0.0}, Complex{1.0, 0.0}, Complex{0.0, 0.0}};
        case 2: return {Complex{0.0, 0.0}, Complex{0.0, -1.0}, Complex{0.0, 1.0}, Complex{0.0, 0.0}};
        default: return {Complex{1.0, 0.0}, Complex{0.0, 0.0}, Complex{0.0, 0.0}, Complex{-1.0, 0.0}};
    }
}

inline std::vector<Complex> pauli_nq_matrix(int n_qubits, int pauli_idx) {
    const int d = 1 << n_qubits;
    std::vector<Complex> mat(static_cast<size_t>(d) * d, Complex{0.0, 0.0});
    if (n_qubits == 1) {
        const auto p = pauli_1q(pauli_idx);
        for (int i = 0; i < 4; ++i) mat[static_cast<size_t>(i)] = p[static_cast<size_t>(i)];
        return mat;
    }
    // n_qubits == 2: pauli_idx = 4 * p0 + p1 -> sigma_{p0} tensor sigma_{p1}
    const auto p0 = pauli_1q(pauli_idx / 4);
    const auto p1 = pauli_1q(pauli_idx % 4);
    for (int r0 = 0; r0 < 2; ++r0) {
        for (int c0 = 0; c0 < 2; ++c0) {
            for (int r1 = 0; r1 < 2; ++r1) {
                for (int c1 = 0; c1 < 2; ++c1) {
                    const int r = 2 * r0 + r1;
                    const int c = 2 * c0 + c1;
                    mat[static_cast<size_t>(r) * 4 + c] =
                        p0[static_cast<size_t>(2 * r0 + c0)] * p1[static_cast<size_t>(2 * r1 + c1)];
                }
            }
        }
    }
    return mat;
}

struct ChoiCptpReport {
    bool passed = false;
    bool cp_ok = false;
    bool tp_ok = false;
    bool hermitian_ok = false;
    bool trace_ok = false;
    int n_qubits = 0;
    int dim = 0;
    int ptm_dim = 0;
    double hermiticity_err = 0.0;
    double trace_preservation_err = 0.0;
    double choi_trace_err = 0.0;
    double min_eigenvalue = 0.0;
    double entanglement_fidelity = 0.0;
    double exact_avg_gate_fidelity = 0.0;
    double exact_depol_p = 0.0;
};

// Independently constructs Choi matrix Lambda_E from PTM R (size d^2 x d^2) and
// verifies Complete Positivity (lambda_min >= -1e-12) and Trace Preservation (< 1e-13).
inline ChoiCptpReport verify_ptm_choi_cptp(
    int n_qubits, const std::vector<double>& ptm) {
    ChoiCptpReport rep;
    if (n_qubits != 1 && n_qubits != 2) return rep;
    const int d = 1 << n_qubits;
    const int d2 = d * d;
    rep.n_qubits = n_qubits;
    rep.dim = d;
    rep.ptm_dim = d2;

    if (ptm.size() != static_cast<size_t>(d2) * d2) return rep;
    for (double x : ptm) {
        if (!std::isfinite(x)) return rep;
    }

    // Precompute Pauli matrices sigma_alpha (d x d)
    std::vector<std::vector<Complex>> sigmas(static_cast<size_t>(d2));
    for (int a = 0; a < d2; ++a) {
        sigmas[static_cast<size_t>(a)] = pauli_nq_matrix(n_qubits, a);
    }

    // Construct normalized Choi matrix Lambda_E (d^2 x d^2):
    // Lambda_{(i0, i1), (j0, j1)} = (1/d^2) sum_{a,b} R_{a,b} (sigma_b^T)_{i0,j0} (sigma_a)_{i1,j1}
    const double inv_d2 = 1.0 / static_cast<double>(d2);
    std::vector<Complex> choi(static_cast<size_t>(d2) * d2, Complex{0.0, 0.0});
    for (int a = 0; a < d2; ++a) {
        const auto& sa = sigmas[static_cast<size_t>(a)];
        for (int b = 0; b < d2; ++b) {
            const double rab = ptm[static_cast<size_t>(a) * d2 + b];
            if (std::abs(rab) < 1e-18) continue;
            const auto& sb = sigmas[static_cast<size_t>(b)];
            const double coeff = rab * inv_d2;
            for (int i0 = 0; i0 < d; ++i0) {
                for (int j0 = 0; j0 < d; ++j0) {
                    const Complex sbt = sb[static_cast<size_t>(j0) * d + i0]; // transpose
                    if (std::norm(sbt) < 1e-36) continue;
                    const Complex pref = coeff * sbt;
                    for (int i1 = 0; i1 < d; ++i1) {
                        const int row = i0 * d + i1;
                        for (int j1 = 0; j1 < d; ++j1) {
                            const int col = j0 * d + j1;
                            choi[static_cast<size_t>(row) * d2 + col] +=
                                pref * sa[static_cast<size_t>(i1) * d + j1];
                        }
                    }
                }
            }
        }
    }

    // 1. Hermiticity ||Lambda - Lambda^dagger||_F
    double herm_err2 = 0.0;
    for (int r = 0; r < d2; ++r) {
        for (int c = 0; c < d2; ++c) {
            const Complex diff = choi[static_cast<size_t>(r) * d2 + c] -
                                 std::conj(choi[static_cast<size_t>(c) * d2 + r]);
            herm_err2 += std::norm(diff);
        }
    }
    rep.hermiticity_err = std::sqrt(herm_err2);
    rep.hermitian_ok = (rep.hermiticity_err < 1e-13);

    // 2. Choi trace Tr(Lambda) == 1
    Complex tr{0.0, 0.0};
    for (int r = 0; r < d2; ++r) tr += choi[static_cast<size_t>(r) * d2 + r];
    rep.choi_trace_err = std::abs(tr - Complex{1.0, 0.0});
    rep.trace_ok = (rep.choi_trace_err < 1e-13);

    // 3. Trace Preservation: ||Tr_2(Lambda) - I_d / d||_F < 1e-13
    double tp_err2 = 0.0;
    const double inv_d = 1.0 / static_cast<double>(d);
    for (int i0 = 0; i0 < d; ++i0) {
        for (int j0 = 0; j0 < d; ++j0) {
            Complex pt{0.0, 0.0};
            for (int k = 0; k < d; ++k) {
                pt += choi[static_cast<size_t>(i0 * d + k) * d2 + (j0 * d + k)];
            }
            const Complex target = (i0 == j0) ? Complex{inv_d, 0.0} : Complex{0.0, 0.0};
            tp_err2 += std::norm(pt - target);
        }
    }
    rep.trace_preservation_err = std::sqrt(tp_err2);
    rep.tp_ok = (rep.trace_preservation_err < 1e-13);

    // 4. Complete Positivity via independent Hermitian Jacobi eigensolver
    const auto eigs = hermitian_eigenvalues(choi, d2);
    rep.min_eigenvalue = eigs.front();
    rep.cp_ok = (rep.min_eigenvalue >= -1e-12);

    // 5. Exact Entanglement Fidelity, Average Gate Fidelity, and Depolarizing parameter
    double ptm_trace = 0.0;
    for (int a = 0; a < d2; ++a) ptm_trace += ptm[static_cast<size_t>(a) * d2 + a];
    rep.entanglement_fidelity = ptm_trace / static_cast<double>(d2);
    rep.exact_avg_gate_fidelity =
        (static_cast<double>(d) * rep.entanglement_fidelity + 1.0) / static_cast<double>(d + 1);
    rep.exact_depol_p = (ptm_trace - 1.0) / static_cast<double>(d2 - 1);

    rep.passed = rep.hermitian_ok && rep.trace_ok && rep.tp_ok && rep.cp_ok;
    return rep;
}

struct RbCandidate {
    int n_qubits = 1;
    std::vector<double> ptm;
    std::vector<int> seq_lengths;
    std::vector<double> survival_probs;
    double fit_A = 0.0;
    double fit_B = 0.0;
    double fit_p = 0.0;
    double fit_avg_fidelity = 0.0;
};

struct RbOracleReport {
    bool passed = false;
    bool choi_ok = false;
    bool fidelity_match_ok = false;
    bool formula_ok = false;
    bool fit_residual_ok = false;
    ChoiCptpReport choi_report;
    double exact_p = 0.0;
    double exact_avg_fidelity = 0.0;
    double p_err = 0.0;
    double avg_fidelity_err = 0.0;
    double formula_consistency_err = 0.0;
    double max_fit_residual = 0.0;
};

inline RbOracleReport verify_rb_experiment(const RbCandidate& cand) {
    RbOracleReport rep;
    rep.choi_report = verify_ptm_choi_cptp(cand.n_qubits, cand.ptm);
    rep.choi_ok = rep.choi_report.passed;
    if (!rep.choi_ok) return rep;

    const int d = 1 << cand.n_qubits;
    if (cand.seq_lengths.size() < 4 || cand.seq_lengths.size() != cand.survival_probs.size() ||
        !std::isfinite(cand.fit_A) || !std::isfinite(cand.fit_B) ||
        !std::isfinite(cand.fit_p) || !std::isfinite(cand.fit_avg_fidelity)) {
        return rep;
    }

    rep.exact_p = rep.choi_report.exact_depol_p;
    rep.exact_avg_fidelity = rep.choi_report.exact_avg_gate_fidelity;

    // Verify F_avg = ((d-1)/d) * p + 1/d consistency
    const double f_from_p =
        (static_cast<double>(d - 1) / static_cast<double>(d)) * cand.fit_p +
        1.0 / static_cast<double>(d);
    rep.formula_consistency_err = std::abs(cand.fit_avg_fidelity - f_from_p);
    rep.formula_ok = (rep.formula_consistency_err < 1e-12);

    rep.p_err = std::abs(cand.fit_p - rep.exact_p);
    rep.avg_fidelity_err = std::abs(cand.fit_avg_fidelity - rep.exact_avg_fidelity);
    rep.fidelity_match_ok = (rep.avg_fidelity_err < 5e-3);

    // Check exponential decay fit residual against reported survival probabilities
    double max_res = 0.0;
    for (size_t i = 0; i < cand.seq_lengths.size(); ++i) {
        const double pred = cand.fit_A * std::pow(cand.fit_p, cand.seq_lengths[i]) + cand.fit_B;
        max_res = std::max(max_res, std::abs(cand.survival_probs[i] - pred));
    }
    rep.max_fit_residual = max_res;
    rep.fit_residual_ok = (rep.max_fit_residual < 2e-2);

    rep.passed = rep.choi_ok && rep.formula_ok && rep.fidelity_match_ok && rep.fit_residual_ok;
    return rep;
}

} // namespace ns_quantum::oracle_v9

#endif // NORTHSTAR_QUANTUM_V9_ORACLE_HPP

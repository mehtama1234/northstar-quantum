#pragma once
// ============================================================================
// NorthStar-Quantum v6.0.0 — Frozen FP64 QITE/Lanczos & Lattice-Surgery Oracle
// ============================================================================
// STRICT "NO SELF-GRADING" CONTRACT:
// This header is frozen and locked by SHA-256 in ORACLE_V6.sha256.
// It provides independent, crystal-clear scalar FP64 / exact GF(2) verification:
//   1. QITE & Quantum Lanczos Ground-State Oracle (v15):
//      - Independently constructs the exact 2^n x 2^n real symmetric Hamiltonian
//        for 1D Heisenberg XXX and Transverse-Field Ising (TFIM) spin chains
//        (n = 2..8 qubits, dense dim <= 256)
//      - Exact dense diagonalization via Householder tridiagonalization +
//        implicit Wilkinson-shift QL algorithm (exact E_0 to < 1e-13)
//      - Verifies unit norm | ||psi||_2 - 1 | < 1e-10
//      - Verifies Rayleigh-Ritz variational bound E(tau_k) >= E_0 - 1e-12
//        and consistency |E_final - <psi|H|psi>| < 1e-10
//      - Verifies monotonic imaginary-time energy descent:
//        E(tau_{k+1}) <= E(tau_k) + 1e-12
//      - Verifies exact ground-state convergence |E_final - E_0| < 1e-10
//        and eigenstate residual ||H*psi - E_0*psi||_2 < 1e-5
//   2. Fault-Tolerant Lattice-Surgery Logical CNOT Oracle (v16):
//      - Independently verifies rotated surface-code stabilizer commutativity
//        for two distance-d (d = 3, 5, 7) logical patches + d-qubit routing
//        ancilla seam (N = 2*d^2 + d physical qubits)
//      - Verifies exact symplectic GF(2) rank = 2*d^2 + d - 3 (k = 3 logical
//        qubits), logical commutation with all stabilizers, canonical
//        anticommutation {L_X, L_Z} = 0 per patch, and code distance weight >= d
//      - Verifies exact logical CNOT truth table across all 4 computational
//        basis states (|00>->|00>, |01>->|01>, |10>->|11>, |11>->|10>)
//      - Verifies exact Bell-state creation (|+0> -> (|00>+|11>)/sqrt(2)):
//        <Z_1 Z_2> = +1, <X_1 X_2> = +1, <Z_1> = 0, <Z_2> = 0
//      - Verifies 100% post-split stabilizer invariance (+1 on all patch stabs)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ns_quantum::oracle_v6 {

// ----------------------------------------------------------------------------
// 1. QITE & Quantum Lanczos Ground-State Oracle (v15)
// ----------------------------------------------------------------------------

enum class SpinModel : int {
    HeisenbergXXX = 0,
    TFIM = 1
};

struct SpinChainSpec {
    SpinModel model = SpinModel::HeisenbergXXX;
    int n_qubits = 4;
    double J = 1.0;
    double h = 0.0;
    bool periodic = false;
};

struct QiteTrajectoryReport {
    bool dims_valid = false;
    bool all_finite = false;
    bool norm_ok = false;
    bool variational_bound_ok = false;
    bool monotonic_descent_ok = false;
    bool ground_energy_converged = false;
    bool residual_ok = false;
    double norm_err = 0.0;
    double exact_e0 = 0.0;
    double rayleigh_energy = 0.0;
    double final_energy_err = 0.0;
    double eigenstate_residual = 0.0;
    double max_uphill_step = 0.0;
    bool passed = false;
};

namespace detail {

inline std::vector<double> build_hamiltonian_dense(const SpinChainSpec& spec) {
    const int n = spec.n_qubits;
    const std::size_t dim = std::size_t{1} << n;
    std::vector<double> H(dim * dim, 0.0);

    const int n_bonds = spec.periodic ? n : (n - 1);

    if (spec.model == SpinModel::HeisenbergXXX) {
        // H = J * sum_{<i,j>} (X_i X_j + Y_i Y_j + Z_i Z_j) + h * sum_i Z_i
        // Note: X_i X_j + Y_i Y_j = 2 * (|01><10| + |10><01|)
        for (std::size_t s = 0; s < dim; ++s) {
            double diag = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                diag += (bi == bj) ? spec.J : -spec.J;
                if (bi != bj) {
                    const std::size_t t = s ^ (std::size_t{1} << i) ^ (std::size_t{1} << j);
                    H[s * dim + t] += 2.0 * spec.J;
                }
            }
            if (spec.h != 0.0) {
                for (int i = 0; i < n; ++i) {
                    const std::size_t bi = (s >> i) & 1u;
                    diag += (bi == 0) ? spec.h : -spec.h;
                }
            }
            H[s * dim + s] += diag;
        }
    } else {
        // TFIM: H = -J * sum_{<i,j>} Z_i Z_j - h * sum_i X_i
        for (std::size_t s = 0; s < dim; ++s) {
            double diag = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                diag += (bi == bj) ? -spec.J : spec.J;
            }
            H[s * dim + s] += diag;
            for (int i = 0; i < n; ++i) {
                const std::size_t t = s ^ (std::size_t{1} << i);
                H[s * dim + t] += -spec.h;
            }
        }
    }
    return H;
}

// Textbook Householder tridiagonalization of a real symmetric N x N matrix A
// into diagonal d[0..N-1] and subdiagonal e[0..N-1] (with e[0] = 0).
inline void householder_tridiag(
    std::vector<double>& a,
    int n,
    std::vector<double>& d,
    std::vector<double>& e) {
    d.assign(n, 0.0);
    e.assign(n, 0.0);
    for (int i = n - 1; i >= 1; --i) {
        const int l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) {
                scale += std::abs(a[static_cast<std::size_t>(i) * n + k]);
            }
            if (scale == 0.0) {
                e[i] = a[static_cast<std::size_t>(i) * n + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    a[static_cast<std::size_t>(i) * n + k] /= scale;
                    const double v = a[static_cast<std::size_t>(i) * n + k];
                    h += v * v;
                }
                double f = a[static_cast<std::size_t>(i) * n + l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[static_cast<std::size_t>(i) * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    g = 0.0;
                    for (int k = 0; k <= j; ++k) {
                        g += a[static_cast<std::size_t>(j) * n + k] *
                             a[static_cast<std::size_t>(i) * n + k];
                    }
                    for (int k = j + 1; k <= l; ++k) {
                        g += a[static_cast<std::size_t>(k) * n + j] *
                             a[static_cast<std::size_t>(i) * n + k];
                    }
                    e[j] = g / h;
                    f += e[j] * a[static_cast<std::size_t>(i) * n + j];
                }
                const double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    f = a[static_cast<std::size_t>(i) * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (int k = 0; k <= j; ++k) {
                        a[static_cast<std::size_t>(j) * n + k] -=
                            (f * e[k] + g * a[static_cast<std::size_t>(i) * n + k]);
                    }
                }
            }
        } else {
            e[i] = a[static_cast<std::size_t>(i) * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        d[i] = a[static_cast<std::size_t>(i) * n + i];
    }
}

// Implicit QL algorithm with Wilkinson shifts for real symmetric tridiagonal matrix.
inline bool tqli_eigenvalues(std::vector<double>& d, std::vector<double>& e) {
    const int n = static_cast<int>(d.size());
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m = l;
        do {
            for (m = l; m < n - 1; ++m) {
                const double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (std::abs(e[m]) <= std::numeric_limits<double>::epsilon() * dd) {
                    break;
                }
            }
            if (m != l) {
                if (++iter > 100) return false;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
                double s = 1.0;
                double c = 1.0;
                double p = 0.0;
                int i = m - 1;
                for (; i >= l; --i) {
                    const double f = s * e[i];
                    const double b = c * e[i];
                    r = std::hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }
    std::sort(d.begin(), d.end());
    return true;
}

inline double exact_min_eigenvalue_dense(std::vector<double> H, int dim) {
    if (dim <= 0) return std::numeric_limits<double>::quiet_NaN();
    if (dim == 1) return H[0];
    std::vector<double> d, e;
    householder_tridiag(H, dim, d, e);
    if (!tqli_eigenvalues(d, e)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return d[0];
}

inline std::vector<double> matvec_dense(
    const std::vector<double>& H,
    const std::vector<double>& psi,
    std::size_t dim) {
    std::vector<double> out(dim, 0.0);
    for (std::size_t r = 0; r < dim; ++r) {
        double sum = 0.0;
        const double* row = H.data() + r * dim;
        for (std::size_t c = 0; c < dim; ++c) {
            sum += row[c] * psi[c];
        }
        out[r] = sum;
    }
    return out;
}

} // namespace detail

inline double exact_ground_energy(const SpinChainSpec& spec) {
    if (spec.n_qubits < 2 || spec.n_qubits > 8 ||
        !std::isfinite(spec.J) || !std::isfinite(spec.h)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const int dim = 1 << spec.n_qubits;
    auto H = detail::build_hamiltonian_dense(spec);
    return detail::exact_min_eigenvalue_dense(std::move(H), dim);
}

inline QiteTrajectoryReport verify_qite_trajectory(
    const SpinChainSpec& spec,
    const std::vector<double>& energies,
    const std::vector<double>& final_psi,
    double energy_tol = 1e-10,
    double residual_tol = 1e-5) {
    QiteTrajectoryReport rep;
    if (spec.n_qubits < 2 || spec.n_qubits > 8 ||
        !std::isfinite(spec.J) || !std::isfinite(spec.h) ||
        energies.size() < 2 ||
        final_psi.size() != (std::size_t{1} << spec.n_qubits) ||
        !std::isfinite(energy_tol) || energy_tol <= 0.0 ||
        !std::isfinite(residual_tol) || residual_tol <= 0.0) {
        return rep;
    }
    rep.dims_valid = true;

    for (double e : energies) {
        if (!std::isfinite(e)) return rep;
    }
    for (double a : final_psi) {
        if (!std::isfinite(a)) return rep;
    }
    rep.all_finite = true;

    const std::size_t dim = final_psi.size();
    double norm_sq = 0.0;
    for (double a : final_psi) norm_sq += a * a;
    const double norm = std::sqrt(norm_sq);
    rep.norm_err = std::abs(norm - 1.0);
    rep.norm_ok = (rep.norm_err < 1e-10);
    if (!rep.norm_ok) return rep;

    auto H = detail::build_hamiltonian_dense(spec);
    const auto Hpsi = detail::matvec_dense(H, final_psi, dim);

    double rayleigh = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        rayleigh += final_psi[i] * Hpsi[i];
    }
    rep.rayleigh_energy = rayleigh;

    rep.exact_e0 = detail::exact_min_eigenvalue_dense(std::move(H), static_cast<int>(dim));
    if (!std::isfinite(rep.exact_e0)) return rep;

    // Variational bound: E(tau_k) >= E_0 - 1e-12 for all k, and final energy matches Rayleigh quotient
    bool var_ok = (rep.rayleigh_energy >= rep.exact_e0 - 1e-12) &&
                  (std::abs(energies.back() - rep.rayleigh_energy) < 1e-10);
    for (double e : energies) {
        if (e < rep.exact_e0 - 1e-12) {
            var_ok = false;
            break;
        }
    }
    rep.variational_bound_ok = var_ok;

    // Monotonic imaginary-time descent: E(tau_{k+1}) <= E(tau_k) + 1e-12
    double max_up = 0.0;
    for (std::size_t k = 0; k + 1 < energies.size(); ++k) {
        const double diff = energies[k + 1] - energies[k];
        if (diff > max_up) max_up = diff;
    }
    rep.max_uphill_step = max_up;
    rep.monotonic_descent_ok = (max_up <= 1e-12);

    rep.final_energy_err = std::abs(rep.rayleigh_energy - rep.exact_e0);
    rep.ground_energy_converged = (rep.final_energy_err < energy_tol);

    double res_sq = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double r = Hpsi[i] - rep.exact_e0 * final_psi[i];
        res_sq += r * r;
    }
    rep.eigenstate_residual = std::sqrt(res_sq);
    rep.residual_ok = (rep.eigenstate_residual < residual_tol);

    rep.passed = rep.dims_valid && rep.all_finite && rep.norm_ok &&
                 rep.variational_bound_ok && rep.monotonic_descent_ok &&
                 rep.ground_energy_converged && rep.residual_ok;
    return rep;
}

// ----------------------------------------------------------------------------
// 2. Fault-Tolerant Lattice-Surgery Logical CNOT Oracle (v16)
// ----------------------------------------------------------------------------

struct PauliString {
    int n_qubits = 0;
    std::vector<uint8_t> x;
    std::vector<uint8_t> z;
};

struct LatticePatchSpec {
    int distance = 0;
    int n_qubits = 0; // expected 2*d^2 + d
    std::vector<PauliString> control_stabs; // d^2 - 1 stabilizers
    std::vector<PauliString> target_stabs;  // d^2 - 1 stabilizers
    std::vector<PauliString> seam_stabs;    // d - 1 stabilizers
    PauliString lx_c;
    PauliString lz_c;
    PauliString lx_t;
    PauliString lz_t;
    PauliString lx_a;
    PauliString lz_a;
};

struct LatticeCodeReport {
    bool params_valid = false;
    bool binary_valid = false;
    bool stabilizers_commute = false;
    bool logicals_commute_stabs = false;
    bool logical_algebra_ok = false;
    bool logical_weights_ok = false;
    int stabilizer_rank = 0;
    int computed_k = 0;
    bool passed = false;
};

struct BasisCnotState {
    int control_in = 0;
    int target_in = 0;
    int exp_zc = 0; // +1 for |0>, -1 for |1>
    int exp_zt = 0; // +1 for |0>, -1 for |1>
    std::vector<int> post_control_stabs;
    std::vector<int> post_target_stabs;
};

struct BellCnotState {
    int exp_z1z2 = 0; // exact +1
    int exp_x1x2 = 0; // exact +1
    int exp_z1 = 0;   // exact 0 (maximally entangled)
    int exp_z2 = 0;   // exact 0 (maximally entangled)
    std::vector<int> post_control_stabs;
    std::vector<int> post_target_stabs;
};

struct LatticeCnotOutcome {
    std::vector<BasisCnotState> basis_states; // must cover all 4: (0,0),(0,1),(1,0),(1,1)
    BellCnotState bell_state;
};

struct LatticeCnotReport {
    LatticeCodeReport code_report;
    bool all_four_basis_present = false;
    bool basis_cnot_exact = false;
    bool bell_entanglement_exact = false;
    bool post_split_stabilizers_invariant = false;
    int passed_basis_count = 0;
    bool passed = false;
};

namespace detail {

inline bool valid_pauli(const PauliString& p, int n) {
    if (n <= 0 || p.n_qubits != n ||
        static_cast<int>(p.x.size()) != n ||
        static_cast<int>(p.z.size()) != n) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if ((p.x[i] != 0 && p.x[i] != 1) || (p.z[i] != 0 && p.z[i] != 1)) {
            return false;
        }
    }
    return true;
}

// Symplectic inner product mod 2: 0 => commute, 1 => anticommute
inline uint8_t symplectic_inner(const PauliString& a, const PauliString& b) {
    uint8_t acc = 0;
    for (int i = 0; i < a.n_qubits; ++i) {
        acc ^= static_cast<uint8_t>((a.x[i] & b.z[i]) ^ (a.z[i] & b.x[i]));
    }
    return acc;
}

inline int pauli_weight(const PauliString& p) {
    int w = 0;
    for (int i = 0; i < p.n_qubits; ++i) {
        if (p.x[i] || p.z[i]) ++w;
    }
    return w;
}

inline int symplectic_gf2_rank(const std::vector<PauliString>& ops, int n) {
    if (ops.empty() || n <= 0) return 0;
    const std::size_t rows = ops.size();
    const std::size_t cols = static_cast<std::size_t>(2 * n);
    std::vector<std::vector<uint8_t>> mat(rows, std::vector<uint8_t>(cols, 0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (int i = 0; i < n; ++i) {
            mat[r][static_cast<std::size_t>(i)] = ops[r].x[i];
            mat[r][static_cast<std::size_t>(n + i)] = ops[r].z[i];
        }
    }
    std::size_t rank = 0;
    for (std::size_t c = 0; c < cols && rank < rows; ++c) {
        std::size_t pivot = rank;
        while (pivot < rows && mat[pivot][c] == 0) ++pivot;
        if (pivot == rows) continue;
        if (pivot != rank) std::swap(mat[pivot], mat[rank]);
        for (std::size_t i = rank + 1; i < rows; ++i) {
            if (mat[i][c] == 1) {
                for (std::size_t j = c; j < cols; ++j) {
                    mat[i][j] ^= mat[rank][j];
                }
            }
        }
        ++rank;
    }
    return static_cast<int>(rank);
}

} // namespace detail

inline LatticeCodeReport verify_lattice_surgery_code(const LatticePatchSpec& spec) {
    LatticeCodeReport rep;
    const int d = spec.distance;
    const int expected_n = 2 * d * d + d;
    if (d < 3 || (d % 2) == 0 || spec.n_qubits != expected_n ||
        static_cast<int>(spec.control_stabs.size()) != d * d - 1 ||
        static_cast<int>(spec.target_stabs.size()) != d * d - 1 ||
        static_cast<int>(spec.seam_stabs.size()) != d - 1) {
        return rep;
    }
    rep.params_valid = true;

    std::vector<PauliString> all_stabs;
    all_stabs.reserve(spec.control_stabs.size() + spec.target_stabs.size() + spec.seam_stabs.size());
    for (const auto& s : spec.control_stabs) {
        if (!detail::valid_pauli(s, expected_n)) return rep;
        all_stabs.push_back(s);
    }
    for (const auto& s : spec.target_stabs) {
        if (!detail::valid_pauli(s, expected_n)) return rep;
        all_stabs.push_back(s);
    }
    for (const auto& s : spec.seam_stabs) {
        if (!detail::valid_pauli(s, expected_n)) return rep;
        all_stabs.push_back(s);
    }

    const PauliString logicals[6] = {
        spec.lx_c, spec.lz_c, spec.lx_t, spec.lz_t, spec.lx_a, spec.lz_a
    };
    for (const auto& l : logicals) {
        if (!detail::valid_pauli(l, expected_n)) return rep;
    }
    rep.binary_valid = true;

    // 1. All stabilizers must mutually commute
    bool stabs_comm = true;
    for (std::size_t i = 0; i < all_stabs.size() && stabs_comm; ++i) {
        for (std::size_t j = i + 1; j < all_stabs.size(); ++j) {
            if (detail::symplectic_inner(all_stabs[i], all_stabs[j]) != 0) {
                stabs_comm = false;
                break;
            }
        }
    }
    rep.stabilizers_commute = stabs_comm;

    // 2. All logical operators must commute with all stabilizers
    bool log_comm = true;
    for (const auto& l : logicals) {
        for (const auto& s : all_stabs) {
            if (detail::symplectic_inner(l, s) != 0) {
                log_comm = false;
                break;
            }
        }
        if (!log_comm) break;
    }
    rep.logicals_commute_stabs = log_comm;

    // 3. Canonical logical algebra: {LX_p, LZ_p} = 0 per patch, [L_p, L_q] = 0 across patches
    bool alg_ok = true;
    for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
            const uint8_t ip = detail::symplectic_inner(logicals[i], logicals[j]);
            const bool same_pair = ((i / 2) == (j / 2));
            const uint8_t expected = same_pair ? 1 : 0;
            if (ip != expected) {
                alg_ok = false;
                break;
            }
        }
        if (!alg_ok) break;
    }
    rep.logical_algebra_ok = alg_ok;

    // 4. All 6 logical operators must have weight >= d
    bool wt_ok = true;
    for (const auto& l : logicals) {
        if (detail::pauli_weight(l) < d) {
            wt_ok = false;
            break;
        }
    }
    rep.logical_weights_ok = wt_ok;

    // 5. Symplectic GF(2) rank must equal 2*d^2 + d - 3 (k = 3 logical qubits)
    rep.stabilizer_rank = detail::symplectic_gf2_rank(all_stabs, expected_n);
    rep.computed_k = expected_n - rep.stabilizer_rank;

    rep.passed = rep.params_valid && rep.binary_valid &&
                 rep.stabilizers_commute && rep.logicals_commute_stabs &&
                 rep.logical_algebra_ok && rep.logical_weights_ok &&
                 (rep.computed_k == 3);
    return rep;
}

inline LatticeCnotReport verify_lattice_surgery_cnot(
    const LatticePatchSpec& spec,
    const LatticeCnotOutcome& out) {
    LatticeCnotReport rep;
    rep.code_report = verify_lattice_surgery_code(spec);
    if (!rep.code_report.passed) return rep;

    const std::size_t expected_patch_stabs = static_cast<std::size_t>(spec.distance * spec.distance - 1);

    // Check all 4 computational basis states (0,0), (0,1), (1,0), (1,1)
    bool seen[4] = {false, false, false, false};
    bool basis_ok = true;
    bool stabs_ok = true;
    int passed_basis = 0;

    for (const auto& bs : out.basis_states) {
        if ((bs.control_in != 0 && bs.control_in != 1) ||
            (bs.target_in != 0 && bs.target_in != 1)) {
            basis_ok = false;
            continue;
        }
        const int idx = bs.control_in * 2 + bs.target_in;
        seen[idx] = true;

        const int expected_c_out = bs.control_in;
        const int expected_t_out = bs.control_in ^ bs.target_in;
        const int expected_exp_zc = (expected_c_out == 0) ? 1 : -1;
        const int expected_exp_zt = (expected_t_out == 0) ? 1 : -1;

        const bool state_map_ok = (bs.exp_zc == expected_exp_zc) && (bs.exp_zt == expected_exp_zt);
        if (!state_map_ok) basis_ok = false;

        bool state_stabs_ok = (bs.post_control_stabs.size() == expected_patch_stabs &&
                               bs.post_target_stabs.size() == expected_patch_stabs);
        if (state_stabs_ok) {
            for (int v : bs.post_control_stabs) {
                if (v != 1) state_stabs_ok = false;
            }
            for (int v : bs.post_target_stabs) {
                if (v != 1) state_stabs_ok = false;
            }
        }
        if (!state_stabs_ok) stabs_ok = false;

        if (state_map_ok && state_stabs_ok) {
            ++passed_basis;
        }
    }

    rep.all_four_basis_present = seen[0] && seen[1] && seen[2] && seen[3] &&
                                 (out.basis_states.size() == 4);
    rep.basis_cnot_exact = rep.all_four_basis_present && basis_ok;
    rep.passed_basis_count = passed_basis;

    // Check Bell state |+0> -> (|00> + |11>)/sqrt(2)
    rep.bell_entanglement_exact =
        (out.bell_state.exp_z1z2 == 1) &&
        (out.bell_state.exp_x1x2 == 1) &&
        (out.bell_state.exp_z1 == 0) &&
        (out.bell_state.exp_z2 == 0);

    bool bell_stabs_ok =
        (out.bell_state.post_control_stabs.size() == expected_patch_stabs &&
         out.bell_state.post_target_stabs.size() == expected_patch_stabs);
    if (bell_stabs_ok) {
        for (int v : out.bell_state.post_control_stabs) {
            if (v != 1) bell_stabs_ok = false;
        }
        for (int v : out.bell_state.post_target_stabs) {
            if (v != 1) bell_stabs_ok = false;
        }
    }
    if (!bell_stabs_ok) stabs_ok = false;

    rep.post_split_stabilizers_invariant = stabs_ok;
    rep.passed = rep.code_report.passed && rep.basis_cnot_exact &&
                 rep.bell_entanglement_exact && rep.post_split_stabilizers_invariant;
    return rep;
}

} // namespace ns_quantum::oracle_v6

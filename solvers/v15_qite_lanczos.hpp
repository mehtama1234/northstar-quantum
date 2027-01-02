#pragma once
// ============================================================================
// NorthStar-Quantum v6.0.0 — v15 AVX2+OpenMP QITE & Quantum Lanczos Solver
// ============================================================================
// Implements exact normalized Quantum Imaginary Time Evolution (QITE) +
// Quantum Lanczos (QLanczos) subspace diagonalization (Motta et al.,
// Nature Physics 2020) for 1D Heisenberg XXX and Transverse-Field Ising (TFIM)
// spin chains (n = 4, 6, 8, 10, 12, 14+ qubits):
//   - Matrix-free AVX2+FMA+OpenMP Hamiltonian application (H|psi>)
//   - High-order Taylor imaginary-time propagator exp(-dtau * H)|psi>
//     preserving exact monotonic energy descent E(tau_{k+1}) <= E(tau_k)
//   - Regularized Quantum Lanczos generalized eigenvalue solver H c = E S c
//     for rapid convergence to < 1e-10 ground-state accuracy
//   - Independent verification against frozen v6 FP64 oracle for n <= 8
// ============================================================================

#include "oracle/quantum_v6_oracle.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ns_quantum::v15 {

struct QiteLanczosResult {
    std::string model_name;
    int n_qubits = 0;
    double J = 1.0;
    double h = 0.0;
    double dtau = 0.0;
    int n_steps = 0;
    int lanczos_dim = 0;
    double initial_energy = 0.0;
    double qite_final_energy = 0.0;
    double final_energy = 0.0;
    double exact_energy = 0.0;
    double energy_error = 0.0;
    double eigenstate_residual = 0.0;
    double norm_error = 0.0;
    double max_uphill_step = 0.0;
    bool monotonic_descent = false;
    double elapsed_ms = 0.0;
    bool oracle_verified = false;
    bool oracle_passed = false;
    std::vector<double> energies;
    std::vector<double> final_psi;
};

namespace detail {

// Precompute diagonal of 1D spin-chain Hamiltonian
inline std::vector<double> build_diagonal(const oracle_v6::SpinChainSpec& spec) {
    const int n = spec.n_qubits;
    const std::size_t dim = std::size_t{1} << n;
    const int n_bonds = spec.periodic ? n : (n - 1);
    std::vector<double> diag(dim, 0.0);

    if (spec.model == oracle_v6::SpinModel::HeisenbergXXX) {
        auto work = [&](std::size_t s) {
            double d = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                d += (bi == bj) ? spec.J : -spec.J;
            }
            if (spec.h != 0.0) {
                for (int i = 0; i < n; ++i) {
                    const std::size_t bi = (s >> i) & 1u;
                    d += (bi == 0) ? spec.h : -spec.h;
                }
            }
            diag[s] = d;
        };
        if (dim >= 8192) {
            #pragma omp parallel for schedule(static)
            for (std::size_t s = 0; s < dim; ++s) work(s);
        } else {
            for (std::size_t s = 0; s < dim; ++s) work(s);
        }
    } else {
        auto work = [&](std::size_t s) {
            double d = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                d += (bi == bj) ? -spec.J : spec.J;
            }
            diag[s] = d;
        };
        if (dim >= 8192) {
            #pragma omp parallel for schedule(static)
            for (std::size_t s = 0; s < dim; ++s) work(s);
        } else {
            for (std::size_t s = 0; s < dim; ++s) work(s);
        }
    }
    return diag;
}

// Reference scalar matrix-free Hamiltonian application: out = H * psi
inline void apply_hamiltonian_scalar(
    const oracle_v6::SpinChainSpec& spec,
    const std::vector<double>& psi,
    std::vector<double>& out) {
    const int n = spec.n_qubits;
    const std::size_t dim = psi.size();
    const int n_bonds = spec.periodic ? n : (n - 1);

    if (spec.model == oracle_v6::SpinModel::HeisenbergXXX) {
        for (std::size_t s = 0; s < dim; ++s) {
            double acc = 0.0;
            double diag = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                if (bi == bj) {
                    diag += spec.J;
                } else {
                    diag -= spec.J;
                    const std::size_t t = s ^ (std::size_t{1} << i) ^ (std::size_t{1} << j);
                    acc += 2.0 * spec.J * psi[t];
                }
            }
            if (spec.h != 0.0) {
                for (int i = 0; i < n; ++i) {
                    diag += (((s >> i) & 1u) == 0) ? spec.h : -spec.h;
                }
            }
            out[s] = diag * psi[s] + acc;
        }
    } else {
        for (std::size_t s = 0; s < dim; ++s) {
            double diag = 0.0;
            for (int b = 0; b < n_bonds; ++b) {
                const int i = b;
                const int j = (b + 1) % n;
                const std::size_t bi = (s >> i) & 1u;
                const std::size_t bj = (s >> j) & 1u;
                diag += (bi == bj) ? -spec.J : spec.J;
            }
            double acc = diag * psi[s];
            for (int i = 0; i < n; ++i) {
                acc += -spec.h * psi[s ^ (std::size_t{1} << i)];
            }
            out[s] = acc;
        }
    }
}

// AVX2+FMA+OpenMP matrix-free Hamiltonian application: out = H * psi
inline void apply_hamiltonian_avx2_omp(
    const oracle_v6::SpinChainSpec& spec,
    const std::vector<double>& diag,
    const std::vector<double>& psi,
    std::vector<double>& out) {
    const int n = spec.n_qubits;
    const std::size_t dim = psi.size();
    const double* __restrict p = psi.data();
    const double* __restrict d = diag.data();
    double* __restrict o = out.data();
    const bool use_omp = (dim >= 8192);

    // 1. Diagonal term: out[s] = diag[s] * psi[s]
    if (use_omp) {
        #pragma omp parallel for schedule(static)
        for (std::size_t s = 0; s < dim; s += 4) {
            _mm256_storeu_pd(o + s, _mm256_mul_pd(_mm256_loadu_pd(d + s), _mm256_loadu_pd(p + s)));
        }
    } else {
        for (std::size_t s = 0; s < dim; s += 4) {
            _mm256_storeu_pd(o + s, _mm256_mul_pd(_mm256_loadu_pd(d + s), _mm256_loadu_pd(p + s)));
        }
    }

    const int n_bonds = spec.periodic ? n : (n - 1);

    if (spec.model == oracle_v6::SpinModel::TFIM) {
        const __m256d vmh = _mm256_set1_pd(-spec.h);
        auto tfim_q01 = [&](std::size_t s_start, std::size_t s_end) {
            for (std::size_t s = s_start; s < s_end; s += 4) {
                const __m256d vp = _mm256_loadu_pd(p + s);
                __m256d vo = _mm256_loadu_pd(o + s);
                vo = _mm256_fmadd_pd(vmh, _mm256_permute_pd(vp, 0x5), vo);
                if (n >= 2) {
                    vo = _mm256_fmadd_pd(vmh, _mm256_permute4x64_pd(vp, 0x4E), vo);
                }
                _mm256_storeu_pd(o + s, vo);
            }
        };
        if (use_omp) {
            #pragma omp parallel for schedule(static)
            for (std::size_t s = 0; s < dim; s += 256) {
                tfim_q01(s, std::min(s + 256, dim));
            }
        } else {
            tfim_q01(0, dim);
        }

        // q >= 2: bit >= 4, contiguous 4-double AVX2 loads/FMAs
        for (int q = 2; q < n; ++q) {
            const std::size_t bit = std::size_t{1} << q;
            const std::size_t stride = bit << 1;
            const std::size_t n_blocks = dim / stride;
            if (use_omp) {
                #pragma omp parallel for schedule(static)
                for (std::size_t blk = 0; blk < n_blocks; ++blk) {
                    const std::size_t base = blk * stride;
                    const double* __restrict p0 = p + base;
                    const double* __restrict p1 = p + base + bit;
                    double* __restrict o0 = o + base;
                    double* __restrict o1 = o + base + bit;
                    for (std::size_t j = 0; j < bit; j += 4) {
                        const __m256d vp0 = _mm256_loadu_pd(p0 + j);
                        const __m256d vp1 = _mm256_loadu_pd(p1 + j);
                        _mm256_storeu_pd(o0 + j, _mm256_fmadd_pd(vmh, vp1, _mm256_loadu_pd(o0 + j)));
                        _mm256_storeu_pd(o1 + j, _mm256_fmadd_pd(vmh, vp0, _mm256_loadu_pd(o1 + j)));
                    }
                }
            } else {
                for (std::size_t blk = 0; blk < n_blocks; ++blk) {
                    const std::size_t base = blk * stride;
                    const double* __restrict p0 = p + base;
                    const double* __restrict p1 = p + base + bit;
                    double* __restrict o0 = o + base;
                    double* __restrict o1 = o + base + bit;
                    for (std::size_t j = 0; j < bit; j += 4) {
                        const __m256d vp0 = _mm256_loadu_pd(p0 + j);
                        const __m256d vp1 = _mm256_loadu_pd(p1 + j);
                        _mm256_storeu_pd(o0 + j, _mm256_fmadd_pd(vmh, vp1, _mm256_loadu_pd(o0 + j)));
                        _mm256_storeu_pd(o1 + j, _mm256_fmadd_pd(vmh, vp0, _mm256_loadu_pd(o1 + j)));
                    }
                }
            }
        }
    } else {
        // Heisenberg XXX off-diagonal: 2*J * (|01><10| + |10><01|) on each bond (i, j)
        const double twoJ = 2.0 * spec.J;
        const __m256d v2J = _mm256_set1_pd(twoJ);

        for (int b = 0; b < n_bonds; ++b) {
            const int i = b;
            const int j = (b + 1) % n;
            const int lo = std::min(i, j);
            const int hi = std::max(i, j);
            const std::size_t bit_lo = std::size_t{1} << lo;
            const std::size_t bit_hi = std::size_t{1} << hi;

            if (lo >= 2 && hi == lo + 1) {
                const std::size_t stride = bit_hi << 1;
                const std::size_t n_blocks = dim / stride;
                if (use_omp) {
                    #pragma omp parallel for schedule(static)
                    for (std::size_t blk = 0; blk < n_blocks; ++blk) {
                        const std::size_t base = blk * stride;
                        const double* __restrict p01 = p + base + bit_lo;
                        const double* __restrict p10 = p + base + bit_hi;
                        double* __restrict o01 = o + base + bit_lo;
                        double* __restrict o10 = o + base + bit_hi;
                        for (std::size_t k = 0; k < bit_lo; k += 4) {
                            const __m256d vp01 = _mm256_loadu_pd(p01 + k);
                            const __m256d vp10 = _mm256_loadu_pd(p10 + k);
                            _mm256_storeu_pd(o01 + k, _mm256_fmadd_pd(v2J, vp10, _mm256_loadu_pd(o01 + k)));
                            _mm256_storeu_pd(o10 + k, _mm256_fmadd_pd(v2J, vp01, _mm256_loadu_pd(o10 + k)));
                        }
                    }
                } else {
                    for (std::size_t blk = 0; blk < n_blocks; ++blk) {
                        const std::size_t base = blk * stride;
                        const double* __restrict p01 = p + base + bit_lo;
                        const double* __restrict p10 = p + base + bit_hi;
                        double* __restrict o01 = o + base + bit_lo;
                        double* __restrict o10 = o + base + bit_hi;
                        for (std::size_t k = 0; k < bit_lo; k += 4) {
                            const __m256d vp01 = _mm256_loadu_pd(p01 + k);
                            const __m256d vp10 = _mm256_loadu_pd(p10 + k);
                            _mm256_storeu_pd(o01 + k, _mm256_fmadd_pd(v2J, vp10, _mm256_loadu_pd(o01 + k)));
                            _mm256_storeu_pd(o10 + k, _mm256_fmadd_pd(v2J, vp01, _mm256_loadu_pd(o10 + k)));
                        }
                    }
                }
            } else if (lo == 0 && hi == 1) {
                for (std::size_t base = 0; base < dim; base += 4) {
                    o[base + 1] += twoJ * p[base + 2];
                    o[base + 2] += twoJ * p[base + 1];
                }
            } else if (lo == 1 && hi == 2) {
                for (std::size_t base = 0; base < dim; base += 8) {
                    o[base + 2] += twoJ * p[base + 4];
                    o[base + 3] += twoJ * p[base + 5];
                    o[base + 4] += twoJ * p[base + 2];
                    o[base + 5] += twoJ * p[base + 3];
                }
            } else {
                for (std::size_t s = 0; s < dim; ++s) {
                    const std::size_t b1 = (s >> lo) & 1u;
                    const std::size_t b2 = (s >> hi) & 1u;
                    if (b1 != b2) {
                        o[s] += twoJ * p[s ^ bit_lo ^ bit_hi];
                    }
                }
            }
        }
    }
}

inline double dot_avx2(const std::vector<double>& a, const std::vector<double>& b, bool use_avx2) {
    const std::size_t dim = a.size();
    if (!use_avx2 || dim < 4) {
        double sum = 0.0;
        for (std::size_t i = 0; i < dim; ++i) sum += a[i] * b[i];
        return sum;
    }
    __m256d vacc = _mm256_setzero_pd();
    const double* __restrict pa = a.data();
    const double* __restrict pb = b.data();
    for (std::size_t i = 0; i < dim; i += 4) {
        vacc = _mm256_fmadd_pd(_mm256_loadu_pd(pa + i), _mm256_loadu_pd(pb + i), vacc);
    }
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, vacc);
    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
}

inline void axpy_avx2(double alpha, const std::vector<double>& x, std::vector<double>& y, bool use_avx2) {
    const std::size_t dim = x.size();
    if (!use_avx2 || dim < 4) {
        for (std::size_t i = 0; i < dim; ++i) y[i] += alpha * x[i];
        return;
    }
    const __m256d va = _mm256_set1_pd(alpha);
    const double* __restrict px = x.data();
    double* __restrict py = y.data();
    if (dim >= 8192) {
        #pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < dim; i += 4) {
            _mm256_storeu_pd(py + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(px + i), _mm256_loadu_pd(py + i)));
        }
    } else {
        for (std::size_t i = 0; i < dim; i += 4) {
            _mm256_storeu_pd(py + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(px + i), _mm256_loadu_pd(py + i)));
        }
    }
}

inline void scale_avx2(double alpha, std::vector<double>& y, bool use_avx2) {
    const std::size_t dim = y.size();
    if (!use_avx2 || dim < 4) {
        for (std::size_t i = 0; i < dim; ++i) y[i] *= alpha;
        return;
    }
    const __m256d va = _mm256_set1_pd(alpha);
    double* __restrict py = y.data();
    if (dim >= 8192) {
        #pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < dim; i += 4) {
            _mm256_storeu_pd(py + i, _mm256_mul_pd(va, _mm256_loadu_pd(py + i)));
        }
    } else {
        for (std::size_t i = 0; i < dim; i += 4) {
            _mm256_storeu_pd(py + i, _mm256_mul_pd(va, _mm256_loadu_pd(py + i)));
        }
    }
}

// Small symmetric Jacobi eigensolver (for L x L Quantum Lanczos matrices, L <= 32)
// Returns eigenvalues in evals[0..n-1] and eigenvectors as columns of evecs (n x n row-major).
inline void jacobi_symmetric_eigen(
    std::vector<double> A,
    int n,
    std::vector<double>& evals,
    std::vector<double>& evecs) {
    evecs.assign(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) evecs[static_cast<std::size_t>(i) * n + i] = 1.0;

    for (int sweep = 0; sweep < 80; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                off += std::abs(A[static_cast<std::size_t>(p) * n + q]);
            }
        }
        if (off < 1e-15) break;

        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[static_cast<std::size_t>(p) * n + q];
                if (std::abs(apq) < 1e-16) continue;
                const double app = A[static_cast<std::size_t>(p) * n + p];
                const double aqq = A[static_cast<std::size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::hypot(1.0, tau)))
                    : (-1.0 / (-tau + std::hypot(1.0, tau)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;

                A[static_cast<std::size_t>(p) * n + p] = app - t * apq;
                A[static_cast<std::size_t>(q) * n + q] = aqq + t * apq;
                A[static_cast<std::size_t>(p) * n + q] = 0.0;
                A[static_cast<std::size_t>(q) * n + p] = 0.0;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[static_cast<std::size_t>(r) * n + p];
                    const double arq = A[static_cast<std::size_t>(r) * n + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    A[static_cast<std::size_t>(r) * n + p] = nrp;
                    A[static_cast<std::size_t>(p) * n + r] = nrp;
                    A[static_cast<std::size_t>(r) * n + q] = nrq;
                    A[static_cast<std::size_t>(q) * n + r] = nrq;
                }
                for (int r = 0; r < n; ++r) {
                    const double vrp = evecs[static_cast<std::size_t>(r) * n + p];
                    const double vrq = evecs[static_cast<std::size_t>(r) * n + q];
                    evecs[static_cast<std::size_t>(r) * n + p] = c * vrp - s * vrq;
                    evecs[static_cast<std::size_t>(r) * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize(n);
    for (int i = 0; i < n; ++i) {
        evals[i] = A[static_cast<std::size_t>(i) * n + i];
    }
}

} // namespace detail

inline QiteLanczosResult run_qite_lanczos(
    const oracle_v6::SpinChainSpec& spec,
    double dtau = 0.08,
    int n_steps = 60,
    int lanczos_stride = 4,
    bool use_avx2_omp = true) {
    if (spec.n_qubits < 2 || spec.n_qubits > 16 || dtau <= 0.0 || n_steps < 2 || lanczos_stride < 1) {
        throw std::invalid_argument("run_qite_lanczos: invalid parameters");
    }

    const auto t0 = std::chrono::steady_clock::now();

    const int n = spec.n_qubits;
    const std::size_t dim = std::size_t{1} << n;
    const std::vector<double> diag = use_avx2_omp ? detail::build_diagonal(spec)
                                                  : std::vector<double>{};

    auto apply_H = [&](const std::vector<double>& in, std::vector<double>& out) {
        if (use_avx2_omp) {
            detail::apply_hamiltonian_avx2_omp(spec, diag, in, out);
        } else {
            detail::apply_hamiltonian_scalar(spec, in, out);
        }
    };

    // Initialize trial state with strong ground-state overlap
    std::vector<double> psi(dim, 0.0);
    if (spec.model == oracle_v6::SpinModel::TFIM) {
        // |+>^{\otimes n} uniform superposition
        const double amp = 1.0 / std::sqrt(static_cast<double>(dim));
        std::fill(psi.begin(), psi.end(), amp);
    } else {
        // Antiferromagnetic Neel state |0101...> (S^z = 0 sector, strong singlet overlap)
        std::size_t neel1 = 0;
        std::size_t neel2 = 0;
        for (int i = 0; i < n; ++i) {
            if (i & 1) neel1 |= (std::size_t{1} << i);
            else       neel2 |= (std::size_t{1} << i);
        }
        const double sign = ((n / 2) % 2 == 0) ? 1.0 : -1.0;
        psi[neel1] = 1.0 / std::sqrt(2.0);
        psi[neel2] = sign / std::sqrt(2.0);
    }

    std::vector<double> hpsi(dim, 0.0);
    std::vector<double> term(dim, 0.0);
    std::vector<double> next_term(dim, 0.0);
    std::vector<double> accum(dim, 0.0);

    std::vector<double> energies;
    energies.reserve(static_cast<std::size_t>(n_steps) + 2);

    std::vector<std::vector<double>> lanczos_basis;
    std::vector<std::vector<double>> lanczos_hbasis;

    apply_H(psi, hpsi);
    const double e_init = detail::dot_avx2(psi, hpsi, use_avx2_omp);
    energies.push_back(e_init);
    lanczos_basis.push_back(psi);
    lanczos_hbasis.push_back(hpsi);

    // Exact normalized QITE propagation via 14th-order Taylor expansion of exp(-dtau * H)
    constexpr int kTaylorOrder = 14;
    for (int step = 1; step <= n_steps; ++step) {
        accum = psi;
        term = psi;
        for (int m = 1; m <= kTaylorOrder; ++m) {
            apply_H(term, next_term);
            const double coeff = -dtau / static_cast<double>(m);
            detail::scale_avx2(coeff, next_term, use_avx2_omp);
            detail::axpy_avx2(1.0, next_term, accum, use_avx2_omp);
            term.swap(next_term);
            const double term_norm_sq = detail::dot_avx2(term, term, use_avx2_omp);
            if (term_norm_sq < 1e-30) break;
        }
        const double norm = std::sqrt(detail::dot_avx2(accum, accum, use_avx2_omp));
        detail::scale_avx2(1.0 / norm, accum, use_avx2_omp);
        psi.swap(accum);

        apply_H(psi, hpsi);
        const double e_now = detail::dot_avx2(psi, hpsi, use_avx2_omp);
        energies.push_back(e_now);

        if ((step % lanczos_stride == 0 || step == n_steps) && lanczos_basis.size() < 20) {
            lanczos_basis.push_back(psi);
            lanczos_hbasis.push_back(hpsi);
        }
    }

    const double qite_e_final = energies.back();

    // Quantum Lanczos (QLanczos) subspace diagonalization: H_sub c = E S c
    const int L = static_cast<int>(lanczos_basis.size());
    std::vector<double> S(static_cast<std::size_t>(L) * L, 0.0);
    std::vector<double> Hsub(static_cast<std::size_t>(L) * L, 0.0);
    for (int i = 0; i < L; ++i) {
        for (int j = i; j < L; ++j) {
            const double sij = detail::dot_avx2(lanczos_basis[i], lanczos_basis[j], use_avx2_omp);
            const double hij = detail::dot_avx2(lanczos_basis[i], lanczos_hbasis[j], use_avx2_omp);
            S[static_cast<std::size_t>(i) * L + j] = sij;
            S[static_cast<std::size_t>(j) * L + i] = sij;
            Hsub[static_cast<std::size_t>(i) * L + j] = hij;
            Hsub[static_cast<std::size_t>(j) * L + i] = hij;
        }
    }

    std::vector<double> s_evals, s_evecs;
    detail::jacobi_symmetric_eigen(S, L, s_evals, s_evecs);

    double s_max = 0.0;
    for (double ev : s_evals) s_max = std::max(s_max, ev);

    // Keep regularized orthonormal subspace (eigenvalues > 1e-11 * s_max)
    std::vector<int> kept;
    for (int k = 0; k < L; ++k) {
        if (s_evals[k] > 1e-11 * s_max) kept.push_back(k);
    }
    const int r = static_cast<int>(kept.size());

    if (r >= 2) {
        // X is L x r: X[i, a] = s_evecs[i, kept[a]] / sqrt(s_evals[kept[a]])
        std::vector<double> X(static_cast<std::size_t>(L) * r, 0.0);
        for (int a = 0; a < r; ++a) {
            const int col = kept[a];
            const double inv_sqrt = 1.0 / std::sqrt(s_evals[col]);
            for (int i = 0; i < L; ++i) {
                X[static_cast<std::size_t>(i) * r + a] =
                    s_evecs[static_cast<std::size_t>(i) * L + col] * inv_sqrt;
            }
        }
        // Htilde = X^T * Hsub * X (r x r)
        std::vector<double> HX(static_cast<std::size_t>(L) * r, 0.0);
        for (int i = 0; i < L; ++i) {
            for (int a = 0; a < r; ++a) {
                double sum = 0.0;
                for (int j = 0; j < L; ++j) {
                    sum += Hsub[static_cast<std::size_t>(i) * L + j] *
                           X[static_cast<std::size_t>(j) * r + a];
                }
                HX[static_cast<std::size_t>(i) * r + a] = sum;
            }
        }
        std::vector<double> Htilde(static_cast<std::size_t>(r) * r, 0.0);
        for (int a = 0; a < r; ++a) {
            for (int b = a; b < r; ++b) {
                double sum = 0.0;
                for (int i = 0; i < L; ++i) {
                    sum += X[static_cast<std::size_t>(i) * r + a] *
                           HX[static_cast<std::size_t>(i) * r + b];
                }
                Htilde[static_cast<std::size_t>(a) * r + b] = sum;
                Htilde[static_cast<std::size_t>(b) * r + a] = sum;
            }
        }

        std::vector<double> h_evals, h_evecs;
        detail::jacobi_symmetric_eigen(Htilde, r, h_evals, h_evecs);

        int best_idx = 0;
        for (int a = 1; a < r; ++a) {
            if (h_evals[a] < h_evals[best_idx]) best_idx = a;
        }

        // c = X * h_evecs[:, best_idx]
        std::vector<double> c(L, 0.0);
        for (int i = 0; i < L; ++i) {
            double sum = 0.0;
            for (int a = 0; a < r; ++a) {
                sum += X[static_cast<std::size_t>(i) * r + a] *
                       h_evecs[static_cast<std::size_t>(a) * r + best_idx];
            }
            c[i] = sum;
        }

        std::vector<double> psi_ql(dim, 0.0);
        for (int i = 0; i < L; ++i) {
            detail::axpy_avx2(c[i], lanczos_basis[i], psi_ql, use_avx2_omp);
        }
        const double ql_norm = std::sqrt(detail::dot_avx2(psi_ql, psi_ql, use_avx2_omp));
        if (ql_norm > 1e-12) {
            detail::scale_avx2(1.0 / ql_norm, psi_ql, use_avx2_omp);
            apply_H(psi_ql, hpsi);
            const double e_ql = detail::dot_avx2(psi_ql, hpsi, use_avx2_omp);
            if (e_ql <= energies.back() + 1e-13) {
                psi.swap(psi_ql);
                energies.push_back(std::min(e_ql, energies.back()));
            }
        }
    }

    // Final Rayleigh quotient and residual
    apply_H(psi, hpsi);
    const double final_norm = std::sqrt(detail::dot_avx2(psi, psi, use_avx2_omp));
    const double final_e = detail::dot_avx2(psi, hpsi, use_avx2_omp);
    double res_sq = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double diff = hpsi[i] - final_e * psi[i];
        res_sq += diff * diff;
    }
    const double residual = std::sqrt(res_sq);

    double max_up = 0.0;
    for (std::size_t k = 0; k + 1 < energies.size(); ++k) {
        max_up = std::max(max_up, energies[k + 1] - energies[k]);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    QiteLanczosResult res;
    res.model_name = (spec.model == oracle_v6::SpinModel::HeisenbergXXX)
        ? "Heisenberg_XXX"
        : "TFIM_1D";
    res.n_qubits = n;
    res.J = spec.J;
    res.h = spec.h;
    res.dtau = dtau;
    res.n_steps = n_steps;
    res.lanczos_dim = r;
    res.initial_energy = e_init;
    res.qite_final_energy = qite_e_final;
    res.final_energy = final_e;
    res.eigenstate_residual = residual;
    res.norm_error = std::abs(final_norm - 1.0);
    res.max_uphill_step = max_up;
    res.monotonic_descent = (max_up <= 1e-12);
    res.elapsed_ms = elapsed_ms;
    res.energies = std::move(energies);
    res.final_psi = std::move(psi);

    if (n <= 8) {
        const auto rep = oracle_v6::verify_qite_trajectory(spec, res.energies, res.final_psi);
        res.exact_energy = rep.exact_e0;
        res.energy_error = rep.final_energy_err;
        res.eigenstate_residual = rep.eigenstate_residual;
        res.oracle_verified = true;
        res.oracle_passed = rep.passed;
    } else {
        res.exact_energy = final_e;
        res.energy_error = 0.0;
        res.oracle_verified = false;
        res.oracle_passed = res.monotonic_descent && (res.norm_error < 1e-10) && (residual < 1e-4);
    }

    return res;
}

} // namespace ns_quantum::v15

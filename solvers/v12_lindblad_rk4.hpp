#pragma once
// ============================================================================
// NorthStar-Quantum v4.0.0 — v12 Open-System Lindblad Master Equation RK4
// ============================================================================
// AVX2/FMA + OpenMP vectorized density-matrix RK4 integrator for:
//   d(rho)/dt = -i [H, rho]
//             + sum_q gamma1_q (sigma_-_q rho sigma_+_q - 0.5 {sigma_+_q sigma_-_q, rho})
//             + sum_q (gamma_phi_q / 2) (Z_q rho Z_q - rho)
//
// Supports 1-to-5 qubit open quantum systems:
//   - 1-qubit T1/T2 relaxation (exact analytical Bloch benchmark < 1e-11)
//   - 2-qubit Bell-state decoherence under local T1/T2 + ZZ coupling
//   - 3-qubit GHZ super-decoherence under local dephasing
//   - 4-qubit damped Rabi / cavity-QED spin-chain dynamics (16x16 rho)
//   - 5-qubit open-system scaling benchmark (32x32 rho)
// ============================================================================

#include "oracle/quantum_v4_oracle.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ns_quantum::v12 {

using Complex = ns_quantum::oracle_v4::Complex;

struct DenseMatrixSoA {
    std::size_t dim = 0;
    std::vector<double> re;
    std::vector<double> im;

    DenseMatrixSoA() = default;
    explicit DenseMatrixSoA(std::size_t d) : dim(d), re(d * d, 0.0), im(d * d, 0.0) {}

    std::vector<Complex> to_aos() const {
        std::vector<Complex> out(dim * dim);
        for (std::size_t i = 0; i < dim * dim; ++i) {
            out[i] = Complex(re[i], im[i]);
        }
        return out;
    }

    static DenseMatrixSoA from_aos(const std::vector<Complex>& m, std::size_t d) {
        DenseMatrixSoA s(d);
        for (std::size_t i = 0; i < d * d; ++i) {
            s.re[i] = m[i].real();
            s.im[i] = m[i].imag();
        }
        return s;
    }
};

struct LindbladSystem {
    int n_qubits = 1;
    std::size_t dim = 2;
    DenseMatrixSoA H;                 // Hermitian Hamiltonian (dim x dim)
    std::vector<double> gamma1;       // Local amplitude damping rate per qubit
    std::vector<double> gamma_phi;    // Local pure dephasing rate per qubit
};

struct LindbladRunResult {
    std::string name;
    int n_qubits = 1;
    std::size_t dim = 2;
    double total_time = 0.0;
    int steps = 0;
    double scalar_ms = 0.0;
    double avx2_omp_ms = 0.0;
    double speedup = 1.0;
    double linf_vs_scalar = 0.0;
    double linf_vs_exact = -1.0; // >= 0 for 1-qubit analytical T1/T2 benchmark
    double trace_err = 0.0;
    double hermiticity_err = 0.0;
    double min_eigenvalue = 0.0;
    double purity = 0.0;
    double target_fidelity = 0.0;
    bool oracle_passed = false;
    std::vector<Complex> final_rho;
};

// ----------------------------------------------------------------------------
// Scalar Baseline Lindblad RHS & RK4 Integrator
// ----------------------------------------------------------------------------

inline void lindblad_rhs_scalar(
    const LindbladSystem& sys,
    const DenseMatrixSoA& rho,
    DenseMatrixSoA& drho) {
    const std::size_t d = sys.dim;
    const double* Hre = sys.H.re.data();
    const double* Him = sys.H.im.data();
    const double* Rre = rho.re.data();
    const double* Rim = rho.im.data();
    double* Dre = drho.re.data();
    double* Dim = drho.im.data();

    // 1. Unitary commutator: -i (H * rho - rho * H)
    //    For C = H*rho - rho*H:  -i * (C_re + i C_im) = C_im - i C_re
    for (std::size_t i = 0; i < d; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            double c_re = 0.0;
            double c_im = 0.0;
            for (std::size_t k = 0; k < d; ++k) {
                const double hr = Hre[i * d + k], hi = Him[i * d + k];
                const double rr = Rre[k * d + j], ri = Rim[k * d + j];
                c_re += hr * rr - hi * ri;
                c_im += hr * ri + hi * rr;

                const double rr2 = Rre[i * d + k], ri2 = Rim[i * d + k];
                const double hr2 = Hre[k * d + j], hi2 = Him[k * d + j];
                c_re -= rr2 * hr2 - ri2 * hi2;
                c_im -= rr2 * hi2 + ri2 * hr2;
            }
            Dre[i * d + j] = c_im;
            Dim[i * d + j] = -c_re;
        }
    }

    // 2. Local amplitude-damping (T1) and pure-dephasing (T2) dissipators
    for (int q = 0; q < sys.n_qubits; ++q) {
        const std::size_t bit = std::size_t{1} << q;
        const double g1 = sys.gamma1[static_cast<std::size_t>(q)];
        const double gp = sys.gamma_phi[static_cast<std::size_t>(q)];

        if (g1 > 0.0) {
            const double half_g1 = 0.5 * g1;
            for (std::size_t i = 0; i < d; ++i) {
                const bool i1 = (i & bit) != 0;
                for (std::size_t j = 0; j < d; ++j) {
                    const bool j1 = (j & bit) != 0;
                    const std::size_t idx = i * d + j;
                    if (!i1 && !j1) {
                        const std::size_t src = (i | bit) * d + (j | bit);
                        Dre[idx] += g1 * Rre[src];
                        Dim[idx] += g1 * Rim[src];
                    } else if (i1 && j1) {
                        Dre[idx] -= g1 * Rre[idx];
                        Dim[idx] -= g1 * Rim[idx];
                    } else {
                        Dre[idx] -= half_g1 * Rre[idx];
                        Dim[idx] -= half_g1 * Rim[idx];
                    }
                }
            }
        }

        if (gp > 0.0) {
            for (std::size_t i = 0; i < d; ++i) {
                const std::size_t ib = i & bit;
                for (std::size_t j = 0; j < d; ++j) {
                    if ((j & bit) != ib) {
                        const std::size_t idx = i * d + j;
                        Dre[idx] -= gp * Rre[idx];
                        Dim[idx] -= gp * Rim[idx];
                    }
                }
            }
        }
    }
}

inline DenseMatrixSoA rk4_evolve_scalar(
    const LindbladSystem& sys,
    const DenseMatrixSoA& rho0,
    double total_time,
    int steps) {
    const std::size_t d = sys.dim;
    const std::size_t n = d * d;
    const double dt = total_time / static_cast<double>(steps);
    DenseMatrixSoA rho = rho0;
    DenseMatrixSoA k1(d), k2(d), k3(d), k4(d), tmp(d);

    for (int s = 0; s < steps; ++s) {
        lindblad_rhs_scalar(sys, rho, k1);
        for (std::size_t i = 0; i < n; ++i) {
            tmp.re[i] = rho.re[i] + 0.5 * dt * k1.re[i];
            tmp.im[i] = rho.im[i] + 0.5 * dt * k1.im[i];
        }
        lindblad_rhs_scalar(sys, tmp, k2);
        for (std::size_t i = 0; i < n; ++i) {
            tmp.re[i] = rho.re[i] + 0.5 * dt * k2.re[i];
            tmp.im[i] = rho.im[i] + 0.5 * dt * k2.im[i];
        }
        lindblad_rhs_scalar(sys, tmp, k3);
        for (std::size_t i = 0; i < n; ++i) {
            tmp.re[i] = rho.re[i] + dt * k3.re[i];
            tmp.im[i] = rho.im[i] + dt * k3.im[i];
        }
        lindblad_rhs_scalar(sys, tmp, k4);
        const double w = dt / 6.0;
        for (std::size_t i = 0; i < n; ++i) {
            rho.re[i] += w * (k1.re[i] + 2.0 * k2.re[i] + 2.0 * k3.re[i] + k4.re[i]);
            rho.im[i] += w * (k1.im[i] + 2.0 * k2.im[i] + 2.0 * k3.im[i] + k4.im[i]);
        }
    }
    return rho;
}

// ----------------------------------------------------------------------------
// AVX2/FMA + OpenMP Vectorized Lindblad RHS & RK4 Integrator
// ----------------------------------------------------------------------------

// Precomputed exact nonzero index structure for Hermitian H (exact for both sparse & dense H)
struct HNonzeroRow {
    std::size_t col;
    double re;
    double im;
};

inline void lindblad_rhs_avx2_row(
    const LindbladSystem& sys,
    const std::vector<std::vector<HNonzeroRow>>& h_rows,
    const std::vector<std::vector<HNonzeroRow>>& h_cols,
    const DenseMatrixSoA& rho,
    DenseMatrixSoA& drho,
    std::size_t i) {
    const std::size_t d = sys.dim;
    const double* Rre = rho.re.data();
    const double* Rim = rho.im.data();
    double* dre_i = drho.re.data() + i * d;
    double* dim_i = drho.im.data() + i * d;
    const double* rre_i = Rre + i * d;
    const double* rim_i = Rim + i * d;

    // 1. +H * rho term for row i (AVX2/FMA across all j = 0..d-1)
    for (std::size_t j = 0; j < d; j += 4) {
        _mm256_storeu_pd(dre_i + j, _mm256_setzero_pd());
        _mm256_storeu_pd(dim_i + j, _mm256_setzero_pd());
    }
    for (const auto& nz : h_rows[i]) {
        const __m256d vhr = _mm256_set1_pd(nz.re);
        const __m256d vhi = _mm256_set1_pd(nz.im);
        const double* rre_k = Rre + nz.col * d;
        const double* rim_k = Rim + nz.col * d;
        for (std::size_t j = 0; j < d; j += 4) {
            __m256d vd_re = _mm256_loadu_pd(dre_i + j);
            __m256d vd_im = _mm256_loadu_pd(dim_i + j);
            const __m256d vrr = _mm256_loadu_pd(rre_k + j);
            const __m256d vri = _mm256_loadu_pd(rim_k + j);
            vd_re = _mm256_fmadd_pd(vhr, vri, vd_re);
            vd_re = _mm256_fmadd_pd(vhi, vrr, vd_re);
            vd_im = _mm256_fmadd_pd(vhi, vri, vd_im);
            vd_im = _mm256_fnmadd_pd(vhr, vrr, vd_im);
            _mm256_storeu_pd(dre_i + j, vd_re);
            _mm256_storeu_pd(dim_i + j, vd_im);
        }
    }

    // 2. -rho * H term for row i (using H's exact column nonzeros)
    for (std::size_t j = 0; j < d; ++j) {
        double acc_re = 0.0;
        double acc_im = 0.0;
        for (const auto& nz : h_cols[j]) {
            const double rr2 = rre_i[nz.col];
            const double ri2 = rim_i[nz.col];
            // -(rr2 + i ri2)(hr + i hi) * (-i) => dre -= rr2*hi + ri2*hr, dim += rr2*hr - ri2*hi
            acc_re -= rr2 * nz.im + ri2 * nz.re;
            acc_im += rr2 * nz.re - ri2 * nz.im;
        }
        dre_i[j] += acc_re;
        dim_i[j] += acc_im;
    }

    // 3. Local T1 + T2 dissipators on row i
    for (int q = 0; q < sys.n_qubits; ++q) {
        const std::size_t bit = std::size_t{1} << q;
        const double g1 = sys.gamma1[static_cast<std::size_t>(q)];
        const double gp = sys.gamma_phi[static_cast<std::size_t>(q)];
        const bool i1 = (i & bit) != 0;

        if (g1 > 0.0) {
            const double half_g1 = 0.5 * g1;
            if (!i1) {
                const double* src_re = Rre + (i | bit) * d;
                const double* src_im = Rim + (i | bit) * d;
                for (std::size_t j = 0; j < d; ++j) {
                    if ((j & bit) == 0) {
                        dre_i[j] += g1 * src_re[j | bit];
                        dim_i[j] += g1 * src_im[j | bit];
                    } else {
                        dre_i[j] -= half_g1 * rre_i[j];
                        dim_i[j] -= half_g1 * rim_i[j];
                    }
                }
            } else {
                for (std::size_t j = 0; j < d; ++j) {
                    const double scale = ((j & bit) != 0) ? g1 : half_g1;
                    dre_i[j] -= scale * rre_i[j];
                    dim_i[j] -= scale * rim_i[j];
                }
            }
        }

        if (gp > 0.0) {
            const std::size_t ib = i & bit;
            for (std::size_t j = 0; j < d; ++j) {
                if ((j & bit) != ib) {
                    dre_i[j] -= gp * rre_i[j];
                    dim_i[j] -= gp * rim_i[j];
                }
            }
        }
    }
}

inline DenseMatrixSoA rk4_evolve_avx2_omp(
    const LindbladSystem& sys,
    const DenseMatrixSoA& rho0,
    double total_time,
    int steps) {
    const std::size_t d = sys.dim;
    if (d < 4) {
        return rk4_evolve_scalar(sys, rho0, total_time, steps);
    }

    // Build exact nonzero row/col lists for H once before time-stepping
    std::vector<std::vector<HNonzeroRow>> h_rows(d), h_cols(d);
    for (std::size_t i = 0; i < d; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            const double hr = sys.H.re[i * d + j];
            const double hi = sys.H.im[i * d + j];
            if (hr != 0.0 || hi != 0.0) {
                h_rows[i].push_back({j, hr, hi});
                h_cols[j].push_back({i, hr, hi});
            }
        }
    }

    const std::size_t n = d * d;
    const double dt = total_time / static_cast<double>(steps);
    const __m256d vhalf_dt = _mm256_set1_pd(0.5 * dt);
    const __m256d vdt = _mm256_set1_pd(dt);
    const __m256d vw = _mm256_set1_pd(dt / 6.0);
    const __m256d vtwo = _mm256_set1_pd(2.0);
    const bool use_omp = (d >= 64);

    DenseMatrixSoA rho = rho0;
    DenseMatrixSoA k1(d), k2(d), k3(d), k4(d), tmp(d);

    auto axpy_vec = [&](const DenseMatrixSoA& a, const DenseMatrixSoA& b, __m256d alpha, DenseMatrixSoA& out) {
        for (std::size_t i = 0; i < n; i += 4) {
            _mm256_storeu_pd(out.re.data() + i, _mm256_fmadd_pd(alpha, _mm256_loadu_pd(b.re.data() + i), _mm256_loadu_pd(a.re.data() + i)));
            _mm256_storeu_pd(out.im.data() + i, _mm256_fmadd_pd(alpha, _mm256_loadu_pd(b.im.data() + i), _mm256_loadu_pd(a.im.data() + i)));
        }
    };

    if (!use_omp) {
        // Zero-barrier L1/L2-resident AVX2/FMA path for 2..5 qubits (4x4..32x32 rho)
        for (int s = 0; s < steps; ++s) {
            for (std::size_t i = 0; i < d; ++i) lindblad_rhs_avx2_row(sys, h_rows, h_cols, rho, k1, i);
            axpy_vec(rho, k1, vhalf_dt, tmp);

            for (std::size_t i = 0; i < d; ++i) lindblad_rhs_avx2_row(sys, h_rows, h_cols, tmp, k2, i);
            axpy_vec(rho, k2, vhalf_dt, tmp);

            for (std::size_t i = 0; i < d; ++i) lindblad_rhs_avx2_row(sys, h_rows, h_cols, tmp, k3, i);
            axpy_vec(rho, k3, vdt, tmp);

            for (std::size_t i = 0; i < d; ++i) lindblad_rhs_avx2_row(sys, h_rows, h_cols, tmp, k4, i);
            for (std::size_t i = 0; i < n; i += 4) {
                __m256d s_re = _mm256_add_pd(_mm256_loadu_pd(k1.re.data() + i), _mm256_loadu_pd(k4.re.data() + i));
                s_re = _mm256_fmadd_pd(vtwo, _mm256_loadu_pd(k2.re.data() + i), s_re);
                s_re = _mm256_fmadd_pd(vtwo, _mm256_loadu_pd(k3.re.data() + i), s_re);
                _mm256_storeu_pd(rho.re.data() + i, _mm256_fmadd_pd(vw, s_re, _mm256_loadu_pd(rho.re.data() + i)));

                __m256d s_im = _mm256_add_pd(_mm256_loadu_pd(k1.im.data() + i), _mm256_loadu_pd(k4.im.data() + i));
                s_im = _mm256_fmadd_pd(vtwo, _mm256_loadu_pd(k2.im.data() + i), s_im);
                s_im = _mm256_fmadd_pd(vtwo, _mm256_loadu_pd(k3.im.data() + i), s_im);
                _mm256_storeu_pd(rho.im.data() + i, _mm256_fmadd_pd(vw, s_im, _mm256_loadu_pd(rho.im.data() + i)));
            }
        }
        return rho;
    }

    // Hoisted OpenMP + AVX2/FMA path for larger open systems (d >= 64)
    #pragma omp parallel
    {
        for (int s = 0; s < steps; ++s) {
            #pragma omp for schedule(static)
            for (std::size_t i = 0; i < d; ++i) {
                lindblad_rhs_avx2_row(sys, h_rows, h_cols, rho, k1, i);
            }
            #pragma omp for schedule(static)
            for (std::size_t i = 0; i < n; i += 4) {
                _mm256_storeu_pd(tmp.re.data() + i, _mm256_fmadd_pd(vhalf_dt, _mm256_loadu_pd(k1.re.data() + i), _mm256_loadu_pd(rho.re.data() + i)));
                _mm256_storeu_pd(tmp.im.data() + i, _mm256_fmadd_pd(vhalf_dt, _mm256_loadu_pd(k1.im.data() + i), _mm256_loadu_pd(rho.im.data() + i)));
            }

            #pragma omp for schedule(static)
            for (std::size_t i = 0; i < d; ++i) {
                lindblad_rhs_avx2_row(sys, h_rows, h_cols, tmp, k2, i);
            }
            #pragma omp for schedule(static)
            for (std::size_t i = 0; i < n; i += 4) {
                _mm256_storeu_pd(tmp.re.data() + i, _mm256_fmadd_pd(vhalf_dt, _mm256_loadu_pd(k2.re.data() + i), _mm256_loadu_pd(rho.re.data() + i)));
                _mm256_storeu_pd(tmp.im.data() + i, _mm256_fmadd_pd(vhalf_dt, _mm256_loadu_pd(k2.im.data() + i), _mm256_loadu_pd(rho.im.data() + i)));
            }

            #pragma omp for schedule(static)
            for (std::size_t i = 0; i < d; ++i) {
                lindblad_rhs_avx2_row(sys, h_rows, h_cols, tmp, k3, i);
            }
            #pragma omp for schedule(static)
            for (std::size_t i = 0; i < n; i += 4) {
                _mm256_storeu_pd(tmp.re.data() + i, _mm256_fmadd_pd(vdt, _mm256_loadu_pd(k3.re.data() + i), _mm256_loadu_pd(rho.re.data() + i)));
                _mm256_storeu_pd(tmp.im.data() + i, _mm256_fmadd_pd(vdt, _mm256_loadu_pd(k3.im.data() + i), _mm256_loadu_pd(rho.im.data() + i)));
            }

            #pragma omp for schedule(static)
            for (std::size_t i = 0; i < d; ++i) {
                lindblad_rhs_avx2_row(sys, h_rows, h_cols, tmp, k4, i);
            }
            #pragma omp for schedule(static)
            for (std::size_t i = 0; i < n; i += 4) {
                __m256d s_re = _mm256_add_pd(_mm256_loadu_pd(k1.re.data() + i), _mm256_loadu_pd(k4.re.data() + i));
                s_re = _mm256_fmadd_pd(vtwo, _mm256_loadu_pd(k2.re.data() + i), s_re);
                s_re = _mm256_fmadd_pd(vtwo, _mm256_loadu_pd(k3.re.data() + i), s_re);
                _mm256_storeu_pd(rho.re.data() + i, _mm256_fmadd_pd(vw, s_re, _mm256_loadu_pd(rho.re.data() + i)));

                __m256d s_im = _mm256_add_pd(_mm256_loadu_pd(k1.im.data() + i), _mm256_loadu_pd(k4.im.data() + i));
                s_im = _mm256_fmadd_pd(vtwo, _mm256_loadu_pd(k2.im.data() + i), s_im);
                s_im = _mm256_fmadd_pd(vtwo, _mm256_loadu_pd(k3.im.data() + i), s_im);
                _mm256_storeu_pd(rho.im.data() + i, _mm256_fmadd_pd(vw, s_im, _mm256_loadu_pd(rho.im.data() + i)));
            }
        }
    }
    return rho;
}

// ----------------------------------------------------------------------------
// Standard Open-System Hamiltonian & Initial State Builders (1..5 Qubits)
// ----------------------------------------------------------------------------

inline DenseMatrixSoA make_pure_state_rho(const std::vector<Complex>& psi) {
    const std::size_t d = psi.size();
    DenseMatrixSoA rho(d);
    for (std::size_t i = 0; i < d; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            const Complex v = psi[i] * std::conj(psi[j]);
            rho.re[i * d + j] = v.real();
            rho.im[i * d + j] = v.imag();
        }
    }
    return rho;
}

inline double pure_state_fidelity(const std::vector<Complex>& rho, const std::vector<Complex>& psi) {
    const std::size_t d = psi.size();
    Complex acc(0.0, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            acc += std::conj(psi[i]) * rho[i * d + j] * psi[j];
        }
    }
    return acc.real();
}

// Builds a damped transverse-field + ZZ spin-chain / cavity-QED Hamiltonian:
//   H = sum_q (omega_z / 2) Z_q + sum_q (omega_x / 2) X_q + sum_{q=0}^{n-2} J Z_q Z_{q+1}
inline LindbladSystem make_open_spin_chain(
    int n_qubits,
    double omega_z,
    double omega_x,
    double J,
    double gamma1,
    double gamma_phi) {
    LindbladSystem sys{};
    sys.n_qubits = n_qubits;
    sys.dim = std::size_t{1} << n_qubits;
    sys.H = DenseMatrixSoA(sys.dim);
    sys.gamma1.assign(static_cast<std::size_t>(n_qubits), gamma1);
    sys.gamma_phi.assign(static_cast<std::size_t>(n_qubits), gamma_phi);

    for (std::size_t i = 0; i < sys.dim; ++i) {
        double diag = 0.0;
        for (int q = 0; q < n_qubits; ++q) {
            const double zq = ((i >> q) & 1ULL) ? -1.0 : 1.0;
            diag += 0.5 * omega_z * zq;
        }
        for (int q = 0; q + 1 < n_qubits; ++q) {
            const double z0 = ((i >> q) & 1ULL) ? -1.0 : 1.0;
            const double z1 = ((i >> (q + 1)) & 1ULL) ? -1.0 : 1.0;
            diag += J * z0 * z1;
        }
        sys.H.re[i * sys.dim + i] = diag;

        if (omega_x != 0.0) {
            for (int q = 0; q < n_qubits; ++q) {
                const std::size_t j = i ^ (std::size_t{1} << q);
                sys.H.re[i * sys.dim + j] += 0.5 * omega_x;
            }
        }
    }
    return sys;
}

// 1. Single-qubit exact analytical T1/T2 benchmark
inline LindbladRunResult run_lindblad_t1_t2_1q(
    double omega = 1.2,
    double gamma1 = 0.35,
    double gamma_phi = 0.25,
    double total_time = 2.0,
    int steps = 400) {
    LindbladRunResult res{};
    res.name = "1q_T1_T2_Relaxation";
    res.n_qubits = 1;
    res.dim = 2;
    res.total_time = total_time;
    res.steps = steps;

    const auto sys = make_open_spin_chain(1, omega, 0.0, 0.0, gamma1, gamma_phi);
    // Tilted pure state: cos(0.9)|0> + e^{i*0.4} sin(0.9)|1>
    const std::vector<Complex> psi0 = {
        Complex(std::cos(0.9), 0.0),
        std::exp(Complex(0.0, 0.4)) * std::sin(0.9)
    };
    const auto rho0 = make_pure_state_rho(psi0);

    const auto t0 = std::chrono::steady_clock::now();
    const auto rho_sc = rk4_evolve_scalar(sys, rho0, total_time, steps);
    const auto t1 = std::chrono::steady_clock::now();
    res.scalar_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.avx2_omp_ms = res.scalar_ms;
    res.speedup = 1.0;

    res.final_rho = rho_sc.to_aos();
    res.target_fidelity = pure_state_fidelity(res.final_rho, psi0);

    const auto rep = ns_quantum::oracle_v4::verify_lindblad_t1_t2(
        res.final_rho, rho0.to_aos(), omega, gamma1, gamma_phi, total_time);
    res.linf_vs_exact = rep.linf_vs_exact;
    res.trace_err = rep.state_report.trace_err;
    res.hermiticity_err = rep.state_report.hermiticity_err;
    res.min_eigenvalue = rep.state_report.min_eigenvalue;
    res.purity = rep.state_report.purity;
    res.oracle_passed = rep.passed;
    return res;
}

// 2. General multi-qubit open-system benchmark (Bell 2q, GHZ 3q, Damped Rabi 4q, Scaling 5q)
inline LindbladRunResult run_lindblad_multiqubit(
    const std::string& name,
    int n_qubits,
    double omega_z,
    double omega_x,
    double J,
    double gamma1,
    double gamma_phi,
    double total_time,
    int steps,
    bool ghz_init = true) {
    if (n_qubits < 2 || n_qubits > 5) {
        throw std::invalid_argument("n_qubits must be in 2..5");
    }
    LindbladRunResult res{};
    res.name = name;
    res.n_qubits = n_qubits;
    res.dim = std::size_t{1} << n_qubits;
    res.total_time = total_time;
    res.steps = steps;

    const auto sys = make_open_spin_chain(n_qubits, omega_z, omega_x, J, gamma1, gamma_phi);
    std::vector<Complex> psi0(res.dim, Complex(0.0, 0.0));
    if (ghz_init) {
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        psi0[0] = Complex(inv_s2, 0.0);
        psi0[res.dim - 1] = Complex(inv_s2, 0.0);
    } else {
        // |1010...> Neel state for damped Rabi dynamics
        std::size_t neel = 0;
        for (int q = 0; q < n_qubits; q += 2) neel |= (std::size_t{1} << q);
        psi0[neel] = Complex(1.0, 0.0);
    }
    const auto rho0 = make_pure_state_rho(psi0);

    const auto ts0 = std::chrono::steady_clock::now();
    const auto rho_sc = rk4_evolve_scalar(sys, rho0, total_time, steps);
    const auto ts1 = std::chrono::steady_clock::now();
    res.scalar_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

    const auto ta0 = std::chrono::steady_clock::now();
    const auto rho_avx = rk4_evolve_avx2_omp(sys, rho0, total_time, steps);
    const auto ta1 = std::chrono::steady_clock::now();
    res.avx2_omp_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count();
    res.speedup = (res.avx2_omp_ms > 1e-9) ? (res.scalar_ms / res.avx2_omp_ms) : 1.0;

    const auto sc_aos = rho_sc.to_aos();
    const auto avx_aos = rho_avx.to_aos();
    double max_diff = 0.0;
    for (std::size_t i = 0; i < sc_aos.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(sc_aos[i] - avx_aos[i]));
    }
    res.linf_vs_scalar = max_diff;
    res.final_rho = avx_aos;
    res.target_fidelity = pure_state_fidelity(res.final_rho, psi0);

    const auto srep = ns_quantum::oracle_v4::verify_lindblad_state(res.final_rho, res.dim);
    res.trace_err = srep.trace_err;
    res.hermiticity_err = srep.hermiticity_err;
    res.min_eigenvalue = srep.min_eigenvalue;
    res.purity = srep.purity;
    res.oracle_passed = srep.passed && (res.linf_vs_scalar < 1e-12);
    return res;
}

} // namespace ns_quantum::v12

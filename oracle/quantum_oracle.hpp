#pragma once
// ============================================================================
// NorthStar-Quantum v1.0.0 — Frozen FP64 Quantum & QEC Oracle
// ============================================================================
// STRICT "NO SELF-GRADING" CONTRACT:
// This header is frozen and locked by SHA-256 in ORACLE.sha256.
// It provides independent, crystal-clear scalar FP64 reference verification for:
//   1. Exact Statevector Simulation (norm, finiteness, L_inf vs scalar reference)
//   2. Exact 4-Qubit H2 Jordan-Wigner Quantum Chemistry (Pauli <psi|H|psi>,
//      exact 16x16 Jacobi eigensolver, variational bound, chemical accuracy)
//   3. Exact Planar Surface-Code QEC (H_Z syndrome check & L_Z logical error)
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

namespace ns_quantum::oracle {

// ----------------------------------------------------------------------------
// 1. Exact Statevector Oracle
// ----------------------------------------------------------------------------

enum class GateType : uint8_t {
    H = 0,
    X,
    Y,
    Z,
    S,
    T,
    RX,
    RY,
    RZ,
    CNOT,
    CZ,
    CP
};

struct GateOp {
    GateType type;
    int q0;
    int q1;       // control for CNOT/CZ/CP (q0=control, q1=target), -1 for 1Q
    double angle; // radians for RX, RY, RZ, CP

    static GateOp h(int q) { return {GateType::H, q, -1, 0.0}; }
    static GateOp x(int q) { return {GateType::X, q, -1, 0.0}; }
    static GateOp y(int q) { return {GateType::Y, q, -1, 0.0}; }
    static GateOp z(int q) { return {GateType::Z, q, -1, 0.0}; }
    static GateOp s(int q) { return {GateType::S, q, -1, 0.0}; }
    static GateOp t(int q) { return {GateType::T, q, -1, 0.0}; }
    static GateOp rx(int q, double theta) { return {GateType::RX, q, -1, theta}; }
    static GateOp ry(int q, double theta) { return {GateType::RY, q, -1, theta}; }
    static GateOp rz(int q, double theta) { return {GateType::RZ, q, -1, theta}; }
    static GateOp cnot(int ctrl, int tgt) { return {GateType::CNOT, ctrl, tgt, 0.0}; }
    static GateOp cz(int ctrl, int tgt) { return {GateType::CZ, ctrl, tgt, 0.0}; }
    static GateOp cp(int ctrl, int tgt, double theta) { return {GateType::CP, ctrl, tgt, theta}; }
};

struct OracleStatevector {
    int n_qubits = 0;
    size_t dim = 0;
    std::vector<double> re;
    std::vector<double> im;

    explicit OracleStatevector(int n)
        : n_qubits(n), dim(size_t{1} << n), re(dim, 0.0), im(dim, 0.0) {
        if (n < 1 || n > 26) {
            throw std::invalid_argument("OracleStatevector: n_qubits out of range [1,26]");
        }
        re[0] = 1.0;
    }

    void apply_u2(int q, std::complex<double> u00, std::complex<double> u01,
                  std::complex<double> u10, std::complex<double> u11) {
        const size_t stride = size_t{1} << q;
        const size_t step = stride << 1;
        for (size_t base = 0; base < dim; base += step) {
            for (size_t k = 0; k < stride; ++k) {
                const size_t i0 = base + k;
                const size_t i1 = i0 + stride;
                const std::complex<double> a(re[i0], im[i0]);
                const std::complex<double> b(re[i1], im[i1]);
                const std::complex<double> na = u00 * a + u01 * b;
                const std::complex<double> nb = u10 * a + u11 * b;
                re[i0] = na.real();
                im[i0] = na.imag();
                re[i1] = nb.real();
                im[i1] = nb.imag();
            }
        }
    }

    void apply_gate(const GateOp& g) {
        constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
        constexpr double kPi = 3.141592653589793238462643383279502884;
        switch (g.type) {
            case GateType::H:
                apply_u2(g.q0, {kInvSqrt2, 0.0}, {kInvSqrt2, 0.0},
                         {kInvSqrt2, 0.0}, {-kInvSqrt2, 0.0});
                break;
            case GateType::X:
                apply_u2(g.q0, {0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0});
                break;
            case GateType::Y:
                apply_u2(g.q0, {0.0, 0.0}, {0.0, -1.0}, {0.0, 1.0}, {0.0, 0.0});
                break;
            case GateType::Z:
                apply_u2(g.q0, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0});
                break;
            case GateType::S:
                apply_u2(g.q0, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 1.0});
                break;
            case GateType::T: {
                const double c = std::cos(kPi / 4.0);
                const double s = std::sin(kPi / 4.0);
                apply_u2(g.q0, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {c, s});
                break;
            }
            case GateType::RX: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_u2(g.q0, {c, 0.0}, {0.0, -s}, {0.0, -s}, {c, 0.0});
                break;
            }
            case GateType::RY: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_u2(g.q0, {c, 0.0}, {-s, 0.0}, {s, 0.0}, {c, 0.0});
                break;
            }
            case GateType::RZ: {
                const double c = std::cos(0.5 * g.angle);
                const double s = std::sin(0.5 * g.angle);
                apply_u2(g.q0, {c, -s}, {0.0, 0.0}, {0.0, 0.0}, {c, s});
                break;
            }
            case GateType::CNOT: {
                const size_t cmask = size_t{1} << g.q0;
                const size_t tmask = size_t{1} << g.q1;
                for (size_t idx = 0; idx < dim; ++idx) {
                    if ((idx & cmask) && !(idx & tmask)) {
                        const size_t j = idx | tmask;
                        std::swap(re[idx], re[j]);
                        std::swap(im[idx], im[j]);
                    }
                }
                break;
            }
            case GateType::CZ: {
                const size_t cmask = size_t{1} << g.q0;
                const size_t tmask = size_t{1} << g.q1;
                const size_t both = cmask | tmask;
                for (size_t idx = 0; idx < dim; ++idx) {
                    if ((idx & both) == both) {
                        re[idx] = -re[idx];
                        im[idx] = -im[idx];
                    }
                }
                break;
            }
            case GateType::CP: {
                const size_t cmask = size_t{1} << g.q0;
                const size_t tmask = size_t{1} << g.q1;
                const size_t both = cmask | tmask;
                const double c = std::cos(g.angle);
                const double s = std::sin(g.angle);
                for (size_t idx = 0; idx < dim; ++idx) {
                    if ((idx & both) == both) {
                        const double r = re[idx];
                        const double m = im[idx];
                        re[idx] = r * c - m * s;
                        im[idx] = r * s + m * c;
                    }
                }
                break;
            }
        }
    }

    void apply_circuit(const std::vector<GateOp>& circuit) {
        for (const auto& g : circuit) {
            apply_gate(g);
        }
    }
};

struct StatevecCheckResult {
    bool passed = false;
    bool all_finite = true;
    double norm_error = 0.0;
    double linf_error = 0.0;
    std::string reason;
};

inline StatevecCheckResult verify_statevector(
    const double* solver_re, const double* solver_im, size_t dim,
    const OracleStatevector& ref, double tol = 1e-12) {
    StatevecCheckResult res;
    if (!solver_re || !solver_im) {
        res.passed = false;
        res.all_finite = false;
        res.reason = "Null statevector pointer";
        return res;
    }
    if (dim != ref.dim) {
        res.passed = false;
        res.reason = "Statevector dimension mismatch";
        return res;
    }
    double norm_sum = 0.0;
    double max_diff = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double sr = solver_re[i];
        const double si = solver_im[i];
        if (!std::isfinite(sr) || !std::isfinite(si)) {
            res.passed = false;
            res.all_finite = false;
            res.norm_error = std::numeric_limits<double>::infinity();
            res.linf_error = std::numeric_limits<double>::infinity();
            res.reason = "Non-finite amplitude detected";
            return res;
        }
        norm_sum += sr * sr + si * si;
        const double dr = sr - ref.re[i];
        const double di = si - ref.im[i];
        const double diff = std::hypot(dr, di);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    res.norm_error = std::abs(norm_sum - 1.0);
    res.linf_error = max_diff;
    if (res.norm_error >= tol) {
        res.passed = false;
        res.reason = "Normalization error exceeds tolerance";
        return res;
    }
    if (res.linf_error >= tol) {
        res.passed = false;
        res.reason = "L_inf amplitude error vs oracle exceeds tolerance";
        return res;
    }
    res.passed = true;
    res.reason = "OK";
    return res;
}

// ----------------------------------------------------------------------------
// 2. Exact Quantum Chemistry (H2 4-Qubit Jordan-Wigner) Oracle
// ----------------------------------------------------------------------------

// Pauli codes: 0=I, 1=X, 2=Y, 3=Z
struct PauliTerm4Q {
    double coeff;
    std::array<uint8_t, 4> ops;
};

inline std::vector<PauliTerm4Q> h2_jw_hamiltonian(double R_angstrom) {
    // STO-3G 4-qubit Jordan-Wigner H2 Hamiltonian coefficients:
    // H = c0*I + c1*(Z0+Z1) + c2*(Z2+Z3) + c3*Z0Z1 + c4*Z2Z3
    //   + c5*(Z0Z2+Z1Z3) + c6*(Z0Z3+Z1Z2)
    //   + c7*(Y0X1X2Y3 + X0Y1Y2X3 - X0X1Y2Y3 - Y0Y1X2X3)
    double c0, c1, c2, c3, c4, c5, c6, c7;
    if (std::abs(R_angstrom - 0.735) < 1e-3) {
        c0 = -0.09886396933545710;
        c1 =  0.17119774903432944;
        c2 = -0.22278593040418496;
        c3 =  0.16862219158920938;
        c4 =  0.17434844185575687;
        c5 =  0.12054482205301800;
        c6 =  0.16586702410589200;
        c7 =  0.04532220205287400;
    } else if (std::abs(R_angstrom - 1.000) < 1e-3) {
        c0 = -0.53105134943376410;
        c1 =  0.14308297585252790;
        c2 = -0.13019801417488020;
        c3 =  0.15660062488237950;
        c4 =  0.16326768673564350;
        c5 =  0.10622904490856090;
        c6 =  0.15542669077992830;
        c7 =  0.04919764587136750;
    } else if (std::abs(R_angstrom - 1.500) < 1e-3) {
        c0 = -0.65267091727227610;
        c1 =  0.12910134059531470;
        c2 = -0.04992784032833650;
        c3 =  0.14307200668482690;
        c4 =  0.14941939359173150;
        c5 =  0.08876839382391500;
        c6 =  0.14568789861733990;
        c7 =  0.05691950479342490;
    } else if (std::abs(R_angstrom - 2.000) < 1e-3) {
        c0 = -0.66253746670281350;
        c1 =  0.12321024829274560;
        c2 = -0.01564331002382160;
        c3 =  0.13557452180758780;
        c4 =  0.13870221849956450;
        c5 =  0.07655644462441790;
        c6 =  0.13863274410221790;
        c7 =  0.06207629947780000;
    } else {
        throw std::invalid_argument("Unsupported H2 bond length R_angstrom");
    }

    return {
        {c0, {0, 0, 0, 0}},
        {c1, {3, 0, 0, 0}},
        {c1, {0, 3, 0, 0}},
        {c2, {0, 0, 3, 0}},
        {c2, {0, 0, 0, 3}},
        {c3, {3, 3, 0, 0}},
        {c4, {0, 0, 3, 3}},
        {c5, {3, 0, 3, 0}},
        {c5, {0, 3, 0, 3}},
        {c6, {3, 0, 0, 3}},
        {c6, {0, 3, 3, 0}},
        { c7, {2, 1, 1, 2}},
        { c7, {1, 2, 2, 1}},
        {-c7, {1, 1, 2, 2}},
        {-c7, {2, 2, 1, 1}},
    };
}

// Compute <psi|H|psi> directly from Pauli terms for any 4-qubit complex state
inline double eval_h2_expectation(
    const double* re, const double* im, const std::vector<PauliTerm4Q>& terms) {
    double total = 0.0;
    for (const auto& term : terms) {
        std::complex<double> term_exp(0.0, 0.0);
        for (size_t idx = 0; idx < 16; ++idx) {
            size_t j = idx;
            std::complex<double> phase(1.0, 0.0);
            for (int q = 0; q < 4; ++q) {
                const uint8_t op = term.ops[static_cast<size_t>(q)];
                const int bit = static_cast<int>((idx >> q) & 1U);
                if (op == 1) { // X
                    j ^= (size_t{1} << q);
                } else if (op == 2) { // Y: Y|0>=i|1>, Y|1>=-i|0>
                    j ^= (size_t{1} << q);
                    phase *= (bit == 0) ? std::complex<double>(0.0, 1.0)
                                        : std::complex<double>(0.0, -1.0);
                } else if (op == 3) { // Z
                    if (bit == 1) phase = -phase;
                }
            }
            const std::complex<double> bra_j(re[j], -im[j]);
            const std::complex<double> ket_i(re[idx], im[idx]);
            term_exp += bra_j * phase * ket_i;
        }
        total += term.coeff * term_exp.real();
    }
    return total;
}

// Exact 16x16 Jacobi symmetric eigensolver for the H2 Pauli Hamiltonian
inline double exact_h2_ground_energy(const std::vector<PauliTerm4Q>& terms) {
    std::array<std::array<double, 16>, 16> A{};
    for (const auto& term : terms) {
        for (size_t idx = 0; idx < 16; ++idx) {
            size_t j = idx;
            std::complex<double> phase(1.0, 0.0);
            for (int q = 0; q < 4; ++q) {
                const uint8_t op = term.ops[static_cast<size_t>(q)];
                const int bit = static_cast<int>((idx >> q) & 1U);
                if (op == 1) {
                    j ^= (size_t{1} << q);
                } else if (op == 2) {
                    j ^= (size_t{1} << q);
                    phase *= (bit == 0) ? std::complex<double>(0.0, 1.0)
                                        : std::complex<double>(0.0, -1.0);
                } else if (op == 3) {
                    if (bit == 1) phase = -phase;
                }
            }
            A[j][idx] += term.coeff * phase.real();
        }
    }

    // Cyclic Jacobi rotations until off-diagonal < 1e-15
    for (int sweep = 0; sweep < 100; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < 16; ++p) {
            for (int q = p + 1; q < 16; ++q) {
                const double apq = A[static_cast<size_t>(p)][static_cast<size_t>(q)];
                if (std::abs(apq) > max_off) max_off = std::abs(apq);
                if (std::abs(apq) < 1e-15) continue;
                const double app = A[static_cast<size_t>(p)][static_cast<size_t>(p)];
                const double aqq = A[static_cast<size_t>(q)][static_cast<size_t>(q)];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                A[static_cast<size_t>(p)][static_cast<size_t>(p)] = app - t * apq;
                A[static_cast<size_t>(q)][static_cast<size_t>(q)] = aqq + t * apq;
                A[static_cast<size_t>(p)][static_cast<size_t>(q)] = 0.0;
                A[static_cast<size_t>(q)][static_cast<size_t>(p)] = 0.0;
                for (int r = 0; r < 16; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[static_cast<size_t>(r)][static_cast<size_t>(p)];
                    const double arq = A[static_cast<size_t>(r)][static_cast<size_t>(q)];
                    A[static_cast<size_t>(r)][static_cast<size_t>(p)] = c * arp - s * arq;
                    A[static_cast<size_t>(p)][static_cast<size_t>(r)] = c * arp - s * arq;
                    A[static_cast<size_t>(r)][static_cast<size_t>(q)] = s * arp + c * arq;
                    A[static_cast<size_t>(q)][static_cast<size_t>(r)] = s * arp + c * arq;
                }
            }
        }
        if (max_off < 1e-15) break;
    }

    double min_eig = A[0][0];
    for (int i = 1; i < 16; ++i) {
        if (A[static_cast<size_t>(i)][static_cast<size_t>(i)] < min_eig) {
            min_eig = A[static_cast<size_t>(i)][static_cast<size_t>(i)];
        }
    }
    return min_eig;
}

struct VqeCheckResult {
    bool passed = false;
    bool state_valid = false;
    bool energy_matches_state = false;
    bool variational_bound_ok = false;
    bool accuracy_ok = false;
    double oracle_energy_ha = 0.0;
    double exact_energy_ha = 0.0;
    double abs_error_ha = 0.0;
    std::string reason;
};

inline VqeCheckResult verify_vqe_h2(
    const double* re, const double* im, double claimed_energy_ha,
    double R_angstrom, double accuracy_tol = 1e-6) {
    VqeCheckResult res;
    if (!re || !im || !std::isfinite(claimed_energy_ha)) {
        res.reason = "Null pointer or non-finite claimed energy";
        return res;
    }
    double norm_sum = 0.0;
    for (size_t i = 0; i < 16; ++i) {
        if (!std::isfinite(re[i]) || !std::isfinite(im[i])) {
            res.reason = "Non-finite amplitude in VQE state";
            return res;
        }
        norm_sum += re[i] * re[i] + im[i] * im[i];
    }
    if (std::abs(norm_sum - 1.0) >= 1e-12) {
        res.reason = "VQE state is not normalized";
        return res;
    }
    res.state_valid = true;

    const auto terms = h2_jw_hamiltonian(R_angstrom);
    res.oracle_energy_ha = eval_h2_expectation(re, im, terms);
    res.exact_energy_ha = exact_h2_ground_energy(terms);
    res.abs_error_ha = std::abs(res.oracle_energy_ha - res.exact_energy_ha);

    res.variational_bound_ok =
        (res.oracle_energy_ha >= res.exact_energy_ha - 1e-12) &&
        (claimed_energy_ha >= res.exact_energy_ha - 1e-12);
    if (!res.variational_bound_ok) {
        res.reason = "Variational bound violated (E < E_exact)";
        return res;
    }

    res.energy_matches_state =
        (std::abs(claimed_energy_ha - res.oracle_energy_ha) < 1e-10);
    if (!res.energy_matches_state) {
        res.reason = "Claimed energy does not match <psi|H|psi>";
        return res;
    }

    res.accuracy_ok = (res.abs_error_ha < accuracy_tol);
    if (!res.accuracy_ok) {
        res.reason = "VQE energy error exceeds chemical accuracy tolerance";
        return res;
    }

    res.passed = true;
    res.reason = "OK";
    return res;
}

// ----------------------------------------------------------------------------
// 3. Exact Planar Surface-Code QEC Oracle
// ----------------------------------------------------------------------------
// Unrotated planar surface code of odd distance d >= 3:
// - Horizontal data edges: d * d edges, indexed h_idx(r, c) = r * d + c
//   for 0 <= r < d, 0 <= c < d.
// - Vertical data edges: (d - 1) * (d - 1) edges, indexed
//   v_idx(r, c) = d * d + r * (d - 1) + c for 0 <= r < d - 1, 0 <= c < d - 1.
// - Z-stabilizers (plaquettes): d * (d - 1) checks, indexed p_idx(r, c) = r * (d - 1) + c
//   for 0 <= r < d, 0 <= c < d - 1.
//   Plaquette (r, c) checks: h(r, c), h(r, c + 1), v(r - 1, c) [if r > 0], v(r, c) [if r < d - 1].
// - Logical Z operator L_Z: first column of horizontal edges h(r, 0) for r = 0..d-1.
//   Anticommutes with any horizontal X-chain connecting left & right rough boundaries.

struct QecVerifyResult {
    bool codespace_recovered = false; // H_Z * (e ^ c) == 0 (mod 2)
    bool logical_error = false;       // L_Z * (e ^ c) == 1 (mod 2)
    int residual_syndrome_weight = 0;
    int correction_weight = 0;
    std::string reason;
};

struct SurfaceCodeSpec {
    int d = 0;
    int num_horiz = 0;
    int num_vert = 0;
    int num_data = 0;
    int num_checks = 0;
    std::vector<std::vector<int>> H_Z;
    std::vector<int> L_Z;

    explicit SurfaceCodeSpec(int distance) : d(distance) {
        if (d < 3 || (d % 2) == 0) {
            throw std::invalid_argument("SurfaceCodeSpec: distance d must be odd >= 3");
        }
        num_horiz = d * d;
        num_vert = (d - 1) * (d - 1);
        num_data = num_horiz + num_vert;
        num_checks = d * (d - 1);

        H_Z.resize(static_cast<size_t>(num_checks));
        for (int r = 0; r < d; ++r) {
            for (int c = 0; c < d - 1; ++c) {
                const int m = p_idx(r, c);
                auto& row = H_Z[static_cast<size_t>(m)];
                row.push_back(h_idx(r, c));
                row.push_back(h_idx(r, c + 1));
                if (r > 0) row.push_back(v_idx(r - 1, c));
                if (r < d - 1) row.push_back(v_idx(r, c));
            }
        }
        L_Z.reserve(static_cast<size_t>(d));
        for (int r = 0; r < d; ++r) {
            L_Z.push_back(h_idx(r, 0));
        }
    }

    int h_idx(int r, int c) const { return r * d + c; }
    int v_idx(int r, int c) const { return num_horiz + r * (d - 1) + c; }
    int p_idx(int r, int c) const { return r * (d - 1) + c; }

    std::vector<uint8_t> compute_syndrome(const std::vector<uint8_t>& e) const {
        if (static_cast<int>(e.size()) != num_data) {
            throw std::invalid_argument("compute_syndrome: error vector length mismatch");
        }
        std::vector<uint8_t> s(static_cast<size_t>(num_checks), 0);
        for (int m = 0; m < num_checks; ++m) {
            uint8_t parity = 0;
            for (int q : H_Z[static_cast<size_t>(m)]) {
                parity ^= (e[static_cast<size_t>(q)] & 1U);
            }
            s[static_cast<size_t>(m)] = parity;
        }
        return s;
    }

    QecVerifyResult verify_correction(
        const std::vector<uint8_t>& e, const std::vector<uint8_t>& c) const {
        QecVerifyResult res;
        if (static_cast<int>(e.size()) != num_data || static_cast<int>(c.size()) != num_data) {
            res.codespace_recovered = false;
            res.logical_error = true;
            res.reason = "Error or correction vector length mismatch";
            return res;
        }
        std::vector<uint8_t> residual(static_cast<size_t>(num_data), 0);
        int c_weight = 0;
        for (int i = 0; i < num_data; ++i) {
            const uint8_t ei = e[static_cast<size_t>(i)];
            const uint8_t ci = c[static_cast<size_t>(i)];
            if (ei > 1 || ci > 1) {
                res.codespace_recovered = false;
                res.logical_error = true;
                res.reason = "Non-binary entry in error or correction vector";
                return res;
            }
            residual[static_cast<size_t>(i)] = static_cast<uint8_t>(ei ^ ci);
            c_weight += static_cast<int>(ci);
        }
        res.correction_weight = c_weight;

        const auto s_res = compute_syndrome(residual);
        int s_weight = 0;
        for (uint8_t bit : s_res) s_weight += static_cast<int>(bit);
        res.residual_syndrome_weight = s_weight;
        res.codespace_recovered = (s_weight == 0);

        uint8_t log_parity = 0;
        for (int q : L_Z) {
            log_parity ^= residual[static_cast<size_t>(q)];
        }
        res.logical_error = (log_parity != 0);

        if (!res.codespace_recovered) {
            res.reason = "Residual syndrome non-zero (failed to return to codespace)";
        } else if (res.logical_error) {
            res.reason = "Codespace recovered with logical X error";
        } else {
            res.reason = "OK";
        }
        return res;
    }
};

} // namespace ns_quantum::oracle

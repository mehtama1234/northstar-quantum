#pragma once
// ============================================================================
// NorthStar-Quantum v1.0.0 — v0 Scalar FP64 Statevector Baseline
// ============================================================================
// Single-threaded AoS std::complex<double> statevector simulator.
// Supports 1-qubit (H, X, Y, Z, S, T, RX, RY, RZ) and 2-qubit (CNOT, CZ, CP).
// ============================================================================

#include "oracle/quantum_oracle.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>
#include <vector>

namespace ns_quantum::v0 {

using oracle::GateOp;
using oracle::GateType;

class ScalarStatevector {
public:
    explicit ScalarStatevector(int n_qubits)
        : n_qubits_(n_qubits), dim_(size_t{1} << n_qubits), state_(dim_, {0.0, 0.0}) {
        state_[0] = {1.0, 0.0};
    }

    int n_qubits() const { return n_qubits_; }
    size_t dim() const { return dim_; }
    const std::vector<std::complex<double>>& data() const { return state_; }

    void to_soa(std::vector<double>& re, std::vector<double>& im) const {
        re.resize(dim_);
        im.resize(dim_);
        for (size_t i = 0; i < dim_; ++i) {
            re[i] = state_[i].real();
            im[i] = state_[i].imag();
        }
    }

    void apply_u2(int q, std::complex<double> u00, std::complex<double> u01,
                  std::complex<double> u10, std::complex<double> u11) {
        const size_t stride = size_t{1} << q;
        const size_t step = stride << 1;
        for (size_t base = 0; base < dim_; base += step) {
            for (size_t k = 0; k < stride; ++k) {
                const size_t i0 = base + k;
                const size_t i1 = i0 + stride;
                const auto a = state_[i0];
                const auto b = state_[i1];
                state_[i0] = u00 * a + u01 * b;
                state_[i1] = u10 * a + u11 * b;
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
                for (size_t idx = 0; idx < dim_; ++idx) {
                    if ((idx & cmask) && !(idx & tmask)) {
                        std::swap(state_[idx], state_[idx | tmask]);
                    }
                }
                break;
            }
            case GateType::CZ: {
                const size_t both = (size_t{1} << g.q0) | (size_t{1} << g.q1);
                for (size_t idx = 0; idx < dim_; ++idx) {
                    if ((idx & both) == both) {
                        state_[idx] = -state_[idx];
                    }
                }
                break;
            }
            case GateType::CP: {
                const size_t both = (size_t{1} << g.q0) | (size_t{1} << g.q1);
                const std::complex<double> phase(std::cos(g.angle), std::sin(g.angle));
                for (size_t idx = 0; idx < dim_; ++idx) {
                    if ((idx & both) == both) {
                        state_[idx] *= phase;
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

private:
    int n_qubits_;
    size_t dim_;
    std::vector<std::complex<double>> state_;
};

} // namespace ns_quantum::v0

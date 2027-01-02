// ============================================================================
// NorthStar-Quantum v5.0.0 — Frozen v5 Oracle Positive & Adversarial Tests (18)
// ============================================================================

#include "oracle/quantum_v5_oracle.hpp"
#include "solvers/v13_qldpc_bposd.hpp"
#include "solvers/v14_magic_state_distill.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
        std::printf("[PASS] %02d. %s\n", g_passed + g_failed, name);
    } else {
        ++g_failed;
        std::printf("[FAIL] %02d. %s\n", g_passed + g_failed, name);
    }
}

} // namespace

int main() {
    using namespace ns_quantum;

    // ------------------------------------------------------------------------
    // Part A: Quantum LDPC (BP+OSD) Oracle Tests (1..11)
    // ------------------------------------------------------------------------

    const auto bb72 = v13::make_bb_72_12_6_code();
    const auto rep_bb72 = oracle_v5::verify_css_code(bb72);
    check(rep_bb72.passed && rep_bb72.rank_hx == 30 && rep_bb72.rank_hz == 30 &&
              rep_bb72.computed_k == 12,
          "[[72,12,6]] Bivariate Bicycle CSS orthogonality, rank & canonical logicals");

    const auto hgp130 = v13::make_hgp_130_4_6_code();
    const auto rep_hgp130 = oracle_v5::verify_css_code(hgp130);
    check(rep_hgp130.passed && rep_hgp130.rank_hx == 63 && rep_hgp130.rank_hz == 63 &&
              rep_hgp130.computed_k == 4,
          "[[130,4,6]] Hypergraph Product CSS orthogonality, rank & canonical logicals");

    {
        auto bad_css = bb72;
        bad_css.hz[0][0] ^= 1;
        const auto rep = oracle_v5::verify_css_code(bad_css);
        check(!rep.passed && !rep.css_orthogonal,
              "Adversarial: broken CSS orthogonality H_X H_Z^T != 0 rejected");
    }

    {
        auto bad_bin = bb72;
        bad_bin.hx[0][0] = 2;
        const auto rep = oracle_v5::verify_css_code(bad_bin);
        check(!rep.passed && !rep.binary_valid,
              "Adversarial: non-binary entry in H_X rejected");
    }

    {
        auto bad_log = bb72;
        bad_log.lx[0] = bad_log.lx[1]; // breaks L_X L_Z^T == I_k
        const auto rep = oracle_v5::verify_css_code(bad_log);
        check(!rep.passed && !rep.logical_pairs_valid,
              "Adversarial: corrupted logical operator basis L_X rejected");
    }

    {
        v13::BpOsdDecoder dec(bb72);
        std::vector<uint8_t> e_z(bb72.n, 0);
        e_z[5] = 1;
        e_z[41] = 1; // weight-2 error (< d/2 = 3)
        const auto syn = oracle_v5::detail::matvec_gf2(bb72.hx, e_z);
        const auto out = dec.decode(syn, 0.01);
        const auto srep = oracle_v5::verify_qldpc_shot(bb72, e_z, syn, out.correction);
        check(srep.passed && srep.logical_error_free,
              "Positive: BB72 BP+OSD recovers weight-2 error with 0 logical error");
    }

    {
        v13::BpOsdDecoder dec(hgp130);
        std::vector<uint8_t> e_z(hgp130.n, 0);
        e_z[17] = 1;
        e_z[85] = 1; // weight-2 error (< d/2 = 3)
        const auto syn = oracle_v5::detail::matvec_gf2(hgp130.hx, e_z);
        const auto out = dec.decode(syn, 0.01);
        const auto srep = oracle_v5::verify_qldpc_shot(hgp130, e_z, syn, out.correction);
        check(srep.passed && srep.logical_error_free,
              "Positive: HGP130 BP+OSD recovers weight-2 error with 0 logical error");
    }

    {
        std::vector<uint8_t> e_z(bb72.n, 0);
        e_z[3] = 1;
        auto syn = oracle_v5::detail::matvec_gf2(bb72.hx, e_z);
        auto bad_syn = syn;
        bad_syn[0] ^= 1;
        const auto srep = oracle_v5::verify_qldpc_shot(bb72, e_z, bad_syn, e_z);
        check(!srep.passed && !srep.syndrome_matches_error,
              "Adversarial: wrong syndrome vector rejected by verify_qldpc_shot");
    }

    {
        std::vector<uint8_t> e_z(bb72.n, 0);
        e_z[3] = 1;
        const auto syn = oracle_v5::detail::matvec_gf2(bb72.hx, e_z);
        auto bad_corr = e_z;
        bad_corr[10] ^= 1; // violates syndrome
        const auto srep = oracle_v5::verify_qldpc_shot(bb72, e_z, syn, bad_corr);
        check(!srep.passed && !srep.correction_satisfies_syndrome,
              "Adversarial: non-syndrome-matching correction rejected");
    }

    {
        const auto mc_sc = v13::run_qldpc_mc_scalar(bb72, 0.01, 400, 2026ULL);
        const auto mc_omp = v13::run_qldpc_mc_omp(bb72, 0.01, 400, 2026ULL);
        check(mc_sc.oracle_passed && mc_omp.oracle_passed &&
                  mc_sc.syndrome_ok_shots == 400 &&
                  mc_sc.logical_fail_shots == mc_omp.logical_fail_shots &&
                  mc_omp.logical_error_rate < 0.01,
              "Positive: BB72 p=0.01 MC passes oracle (p_L < p_phys) & scalar==OMP");
    }

    {
        const auto bad_rate1 = oracle_v5::verify_qldpc_rate(1000, 1000, 25, 0.02);
        const auto bad_rate2 = oracle_v5::verify_qldpc_rate(1000, 998, 2, 0.02);
        check(!bad_rate1.passed && !bad_rate1.strictly_below_physical &&
                  !bad_rate2.passed,
              "Adversarial: p_L >= p_phys and <100% syndrome satisfaction rejected");
    }

    // ------------------------------------------------------------------------
    // Part B: 15-to-1 Bravyi-Kitaev Magic-State Distillation Tests (12..18)
    // ------------------------------------------------------------------------

    const auto rm15 = v14::make_rm15_code();
    const auto rep_rm15 = oracle_v5::verify_rm15_code(rm15);
    check(rep_rm15.passed && rep_rm15.weight_enumerator_ok,
          "Positive: [[15,1,3]] Reed-Muller CSS code & 32768-state enumerator exact");

    {
        auto bad_rm = rm15;
        bad_rm.hx[0][0] ^= 1;
        const auto rep = oracle_v5::verify_rm15_code(bad_rm);
        check(!rep.passed,
              "Adversarial: corrupted [[15,1,3]] stabilizer weight rejected");
    }

    {
        double max_diff = 0.0;
        for (double p : {0.005, 0.01, 0.02, 0.05}) {
            const double p_poly = oracle_v5::bk15_exact_p_out(p);
            const double p_mw = oracle_v5::bk15_macwilliams_p_out(p);
            max_diff = std::max(max_diff, std::abs(p_poly - p_mw));
        }
        check(max_diff < 1e-14,
              "Positive: MacWilliams closed-form matches exact weight enumerator (< 1e-14)");
    }

    {
        const auto d1 = v14::run_magic_state_distill(0.01, 50000, 12345ULL, true);
        check(d1.oracle_passed && d1.p_out_err_vs_oracle < 1e-12 &&
                  d1.p_acc_err_vs_oracle < 1e-12 &&
                  d1.p_out_r1 > 3.0e-5 && d1.p_out_r1 < 4.0e-5 &&
                  d1.p_out_r2 > 1.0e-12 && d1.p_out_r2 < 2.0e-12,
              "Positive: 15-to-1 & 225-to-1 distillation at p=0.01 matches oracle (< 1e-12)");
    }

    {
        const auto d_lo = v14::run_magic_state_distill(0.005, 1000, 1ULL, false);
        const auto d_hi = v14::run_magic_state_distill(0.02, 1000, 2ULL, false);
        const auto srep = oracle_v5::verify_cubic_scaling(
            0.005, d_lo.p_out_r1, 0.02, d_hi.p_out_r1);
        check(srep.passed && std::abs(srep.measured_slope - 3.0) < 0.1,
              "Positive: cubic suppression slope ~3.0 & leading coeff ~35 verified");
    }

    {
        const double p = 0.01;
        const double pa = oracle_v5::bk15_exact_acceptance(p);
        const double po1 = oracle_v5::bk15_exact_p_out(p);
        const double po2 = oracle_v5::bk15_exact_p_out(po1);
        const double oh1 = 15.0 / pa;
        const double oh2 = oh1 * (15.0 / oracle_v5::bk15_exact_acceptance(po1));

        const auto bad_acc = oracle_v5::verify_magic_state_distill(
            p, pa + 1e-6, po1, po2, oh1, oh2);
        const auto bad_out = oracle_v5::verify_magic_state_distill(
            p, pa, po1 * 1.05, po2, oh1, oh2);
        const auto bad_nan = oracle_v5::verify_magic_state_distill(
            p, std::numeric_limits<double>::quiet_NaN(), po1, po2, oh1, oh2);
        check(!bad_acc.passed && !bad_out.passed && !bad_nan.passed,
              "Adversarial: wrong P_acc, wrong p_out, and NaN rejected");
    }

    {
        // Quadratic suppression (10 * p^2) must be rejected by cubic verifier
        const auto bad_quad = oracle_v5::verify_cubic_scaling(
            0.005, 10.0 * 0.005 * 0.005, 0.02, 10.0 * 0.02 * 0.02);
        check(!bad_quad.passed,
              "Adversarial: quadratic suppression (non-cubic) rejected");
    }

    std::printf("\nNorthStar-Quantum v5 Oracle Test Suite: %d/%d PASSED.\n",
                g_passed, g_passed + g_failed);
    return (g_failed == 0) ? 0 : 1;
}

"""NorthStar-Quantum v8.0.0 — Zero-Dependency Python ctypes SDK."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path


def _find_library() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "lib" / "libnorthstar_quantum.so",
        Path.cwd() / "lib" / "libnorthstar_quantum.so",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "libnorthstar_quantum.so not found. Build it first via ./scripts/run_all_gates.sh"
    )


@dataclass(frozen=True)
class GhzResult:
    n_qubits: int
    prob_zero: float
    prob_all_one: float
    norm_error: float
    elapsed_ms: float


@dataclass(frozen=True)
class StabilizerResult:
    n_qubits: int
    depth: int
    parity_ok: bool
    elapsed_ms: float


@dataclass(frozen=True)
class VqeH2Result:
    bond_length_angstrom: float
    energy_ha: float
    exact_ha: float
    abs_error_ha: float
    oracle_passed: bool


@dataclass(frozen=True)
class SurfaceCodeResult:
    distance: int
    p_err: float
    shots: int
    logical_error_rate: float
    codespace_recovery_rate: float
    oracle_passed: bool


@dataclass(frozen=True)
class MpsGhzResult:
    n_qubits: int
    zz_0_last: float
    norm_error: float
    max_isometry_error: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class QaoaMaxCutResult:
    graph_id: int
    p_layers: int
    expected_cut: float
    opt_cut: float
    approx_ratio: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class NoisyBellResult:
    p_depol: float
    gamma_t1: float
    lambda_t2: float
    fidelity: float
    purity: float
    trace_error: float
    oracle_passed: bool


@dataclass(frozen=True)
class ShorFactorResult:
    n: int
    t_ancilla: int
    base_a: int
    period_r: int
    factor_p: int
    factor_q: int
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class TrotterTfimResult:
    n_qubits: int
    j: float
    h: float
    total_time: float
    steps: int
    order: int
    mag_z0: float
    norm_error: float
    l2_error: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class Vqe6QLihResult:
    bond_length_angstrom: float
    energy_ha: float
    exact_ha: float
    abs_error_ha: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class QmlParamShiftResult:
    n_layers: int
    n_train: int
    n_test: int
    epochs: int
    train_accuracy: float
    test_accuracy: float
    final_loss: float
    max_grad_error: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class CliffordTSynthResult:
    target_theta: float
    target_eps: float
    t_count: int
    total_gates: int
    spectral_error: float
    unitarity_error: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class LindbladRk4Result:
    n_qubits: int
    total_time: float
    steps: int
    purity: float
    fidelity: float
    trace_error: float
    ref_error: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class QldpcBpOsdResult:
    code_id: int
    n: int
    k: int
    d: int
    p_phys: float
    shots: int
    syndrome_satisfaction_rate: float
    logical_error_rate: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class MagicStateDistillResult:
    p_in: float
    mc_shots: int
    p_acc_r1: float
    p_out_r1: float
    p_out_r2: float
    overhead_r1: float
    overhead_r2: float
    err_vs_oracle: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class QiteLanczosResult:
    model_id: int
    n_qubits: int
    j: float
    h: float
    dtau: float
    n_steps: int
    final_energy: float
    exact_energy: float
    energy_error: float
    eigenstate_residual: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class LatticeSurgeryCnotResult:
    distance: int
    n_qubits: int
    shots: int
    basis_passed_count: int
    bell_z1z2: int
    bell_x1x2: int
    stabilizer_invariance_rate: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class QspQsvtResult:
    target_id: int
    param: float
    degree: int
    iterations: int
    max_approx_err: float
    max_unitarity_err: float
    max_pq_err: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class GibbsThermalResult:
    model_id: int
    n_qubits: int
    j: float
    h: float
    beta: float
    free_energy: float
    internal_energy: float
    entropy: float
    specific_heat: float
    frobenius_err: float
    tfd_err: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class HhlSolveResult:
    n_sys: int
    matrix_dim: int
    n_clock: int
    diag_shift: float
    rhs_mode: int
    condition_number: float
    fidelity: float
    normalized_residual: float
    max_unitarity_err: float
    p_ancilla_1: float
    ancilla_prob_err: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class ColorCodeBenchResult:
    distance: int
    n_qubits: int
    k_logical: int
    p_phys: float
    shots: int
    logical_err_rate: float
    syndrome_satisfaction_rate: float
    weight_t_recovery_rate: float
    transversal_max_fid_err: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class QaeResult:
    problem_id: int
    n_index_qubits: int
    m_eval_qubits: int
    strike: float
    iqae_eps: float
    exact_amplitude: float
    qae_amplitude: float
    qae_err: float
    iqae_amplitude: float
    iqae_err: float
    unitarity_err: float
    eigenvalue_err: float
    elapsed_ms: float
    oracle_passed: bool


@dataclass(frozen=True)
class RbPtmResult:
    n_qubits: int
    p_depol: float
    gamma_amp: float
    over_rot_rad: float
    n_sequences: int
    fit_p: float
    exact_p: float
    fit_avg_fidelity: float
    exact_avg_fidelity: float
    avg_fidelity_err: float
    choi_min_eig: float
    choi_tp_err: float
    elapsed_ms: float
    oracle_passed: bool


class NorthStarQuantum:
    """Zero-dependency ctypes binding to libnorthstar_quantum.so (ABI v9, v1-v8 compatible)."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        path = Path(lib_path) if lib_path is not None else _find_library()
        self._lib = ctypes.CDLL(str(path))

        self._lib.ns_quantum_version.argtypes = []
        self._lib.ns_quantum_version.restype = ctypes.c_char_p

        self._lib.ns_quantum_abi_version.argtypes = []
        self._lib.ns_quantum_abi_version.restype = ctypes.c_int32

        # v1 symbols
        self._lib.ns_quantum_ghz_statevec.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.ns_quantum_ghz_statevec.restype = ctypes.c_int32

        self._lib.ns_quantum_stabilizer_1024.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.ns_quantum_stabilizer_1024.restype = ctypes.c_int32

        self._lib.ns_quantum_vqe_h2.argtypes = [
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_vqe_h2.restype = ctypes.c_int32

        self._lib.ns_quantum_surface_code_qec.argtypes = [
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_surface_code_qec.restype = ctypes.c_int32

        # v2 symbols
        self._lib.ns_quantum_mps_ghz_50q.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_mps_ghz_50q.restype = ctypes.c_int32

        self._lib.ns_quantum_qaoa_maxcut.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_qaoa_maxcut.restype = ctypes.c_int32

        self._lib.ns_quantum_noisy_bell_fidelity.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_noisy_bell_fidelity.restype = ctypes.c_int32

        # v3 symbols
        self._lib.ns_quantum_shor_factor.argtypes = [
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_shor_factor.restype = ctypes.c_int32

        self._lib.ns_quantum_trotter_tfim.argtypes = [
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_trotter_tfim.restype = ctypes.c_int32

        self._lib.ns_quantum_vqe_6q_lih.argtypes = [
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_vqe_6q_lih.restype = ctypes.c_int32

        # v4 symbols
        self._lib.ns_quantum_qml_param_shift.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_qml_param_shift.restype = ctypes.c_int32

        self._lib.ns_quantum_clifford_t_synth.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_clifford_t_synth.restype = ctypes.c_int32

        self._lib.ns_quantum_lindblad_rk4.argtypes = [
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_lindblad_rk4.restype = ctypes.c_int32

        # v5 symbols
        self._lib.ns_quantum_qldpc_bposd.argtypes = [
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_qldpc_bposd.restype = ctypes.c_int32

        self._lib.ns_quantum_magic_state_distill.argtypes = [
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_magic_state_distill.restype = ctypes.c_int32

        # v6 symbols
        self._lib.ns_quantum_qite_lanczos.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_qite_lanczos.restype = ctypes.c_int32

        self._lib.ns_quantum_lattice_surgery_cnot.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_lattice_surgery_cnot.restype = ctypes.c_int32

        # v7 symbols
        self._lib.ns_quantum_qsp_qsvt.argtypes = [
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_qsp_qsvt.restype = ctypes.c_int32

        self._lib.ns_quantum_gibbs_thermal.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_gibbs_thermal.restype = ctypes.c_int32

        # v8 symbols
        self._lib.ns_quantum_hhl_solve.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_hhl_solve.restype = ctypes.c_int32

        self._lib.ns_quantum_color_code_bench.argtypes = [
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_color_code_bench.restype = ctypes.c_int32

        # v9 symbols
        self._lib.ns_quantum_amplitude_estimation.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_amplitude_estimation.restype = ctypes.c_int32

        self._lib.ns_quantum_rb_ptm_bench.argtypes = [
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ns_quantum_rb_ptm_bench.restype = ctypes.c_int32

    @property
    def version(self) -> str:
        return self._lib.ns_quantum_version().decode("utf-8")

    @property
    def abi_version(self) -> int:
        return int(self._lib.ns_quantum_abi_version())

    def ghz_statevec(self, n_qubits: int = 16) -> GhzResult:
        p0 = ctypes.c_double()
        p1 = ctypes.c_double()
        norm_err = ctypes.c_double()
        ms = ctypes.c_double()
        rc = self._lib.ns_quantum_ghz_statevec(
            n_qubits,
            ctypes.byref(p0),
            ctypes.byref(p1),
            ctypes.byref(norm_err),
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_ghz_statevec failed with rc={rc}")
        return GhzResult(
            n_qubits=n_qubits,
            prob_zero=p0.value,
            prob_all_one=p1.value,
            norm_error=norm_err.value,
            elapsed_ms=ms.value,
        )

    def stabilizer_1024(
        self, n_qubits: int = 1024, depth: int = 10, seed: int = 42
    ) -> StabilizerResult:
        parity_ok = ctypes.c_int32()
        ms = ctypes.c_double()
        rc = self._lib.ns_quantum_stabilizer_1024(
            n_qubits, depth, seed, ctypes.byref(parity_ok), ctypes.byref(ms)
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_stabilizer_1024 failed with rc={rc}")
        return StabilizerResult(
            n_qubits=n_qubits,
            depth=depth,
            parity_ok=bool(parity_ok.value),
            elapsed_ms=ms.value,
        )

    def vqe_h2(self, bond_length_angstrom: float = 0.735) -> VqeH2Result:
        e_ha = ctypes.c_double()
        exact_ha = ctypes.c_double()
        err_ha = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_vqe_h2(
            bond_length_angstrom,
            ctypes.byref(e_ha),
            ctypes.byref(exact_ha),
            ctypes.byref(err_ha),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_vqe_h2 failed with rc={rc}")
        return VqeH2Result(
            bond_length_angstrom=bond_length_angstrom,
            energy_ha=e_ha.value,
            exact_ha=exact_ha.value,
            abs_error_ha=err_ha.value,
            oracle_passed=bool(passed.value),
        )

    def surface_code_qec(
        self,
        distance: int = 5,
        p_err: float = 0.02,
        shots: int = 500,
        seed: int = 12345,
    ) -> SurfaceCodeResult:
        ler = ctypes.c_double()
        rec = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_surface_code_qec(
            distance,
            p_err,
            shots,
            seed,
            ctypes.byref(ler),
            ctypes.byref(rec),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_surface_code_qec failed with rc={rc}")
        return SurfaceCodeResult(
            distance=distance,
            p_err=p_err,
            shots=shots,
            logical_error_rate=ler.value,
            codespace_recovery_rate=rec.value,
            oracle_passed=bool(passed.value),
        )

    def mps_ghz_50q(self, n_qubits: int = 50) -> MpsGhzResult:
        zz = ctypes.c_double()
        norm_err = ctypes.c_double()
        iso_err = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_mps_ghz_50q(
            n_qubits,
            ctypes.byref(zz),
            ctypes.byref(norm_err),
            ctypes.byref(iso_err),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_mps_ghz_50q failed with rc={rc}")
        return MpsGhzResult(
            n_qubits=n_qubits,
            zz_0_last=zz.value,
            norm_error=norm_err.value,
            max_isometry_error=iso_err.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def qaoa_maxcut(self, graph_id: int = 0, p_layers: int = 3) -> QaoaMaxCutResult:
        exp_cut = ctypes.c_double()
        opt_cut = ctypes.c_double()
        ratio = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_qaoa_maxcut(
            graph_id,
            p_layers,
            ctypes.byref(exp_cut),
            ctypes.byref(opt_cut),
            ctypes.byref(ratio),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_qaoa_maxcut failed with rc={rc}")
        return QaoaMaxCutResult(
            graph_id=graph_id,
            p_layers=p_layers,
            expected_cut=exp_cut.value,
            opt_cut=opt_cut.value,
            approx_ratio=ratio.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def noisy_bell_fidelity(
        self, p_depol: float = 0.05, gamma_t1: float = 0.04, lambda_t2: float = 0.03
    ) -> NoisyBellResult:
        fid = ctypes.c_double()
        pur = ctypes.c_double()
        tr_err = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_noisy_bell_fidelity(
            p_depol,
            gamma_t1,
            lambda_t2,
            ctypes.byref(fid),
            ctypes.byref(pur),
            ctypes.byref(tr_err),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_noisy_bell_fidelity failed with rc={rc}")
        return NoisyBellResult(
            p_depol=p_depol,
            gamma_t1=gamma_t1,
            lambda_t2=lambda_t2,
            fidelity=fid.value,
            purity=pur.value,
            trace_error=tr_err.value,
            oracle_passed=bool(passed.value),
        )

    def shor_factor(self, n: int = 15, t_ancilla: int = 10) -> ShorFactorResult:
        base_a = ctypes.c_uint64()
        period_r = ctypes.c_uint64()
        factor_p = ctypes.c_uint64()
        factor_q = ctypes.c_uint64()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_shor_factor(
            n,
            t_ancilla,
            ctypes.byref(base_a),
            ctypes.byref(period_r),
            ctypes.byref(factor_p),
            ctypes.byref(factor_q),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_shor_factor failed with rc={rc}")
        return ShorFactorResult(
            n=n,
            t_ancilla=t_ancilla,
            base_a=base_a.value,
            period_r=period_r.value,
            factor_p=factor_p.value,
            factor_q=factor_q.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def trotter_tfim(
        self,
        n_qubits: int = 8,
        j: float = 1.0,
        h: float = 0.7,
        total_time: float = 1.0,
        steps: int = 100,
        order: int = 4,
    ) -> TrotterTfimResult:
        mag_z0 = ctypes.c_double()
        norm_err = ctypes.c_double()
        l2_err = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_trotter_tfim(
            n_qubits,
            j,
            h,
            total_time,
            steps,
            order,
            ctypes.byref(mag_z0),
            ctypes.byref(norm_err),
            ctypes.byref(l2_err),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_trotter_tfim failed with rc={rc}")
        return TrotterTfimResult(
            n_qubits=n_qubits,
            j=j,
            h=h,
            total_time=total_time,
            steps=steps,
            order=order,
            mag_z0=mag_z0.value,
            norm_error=norm_err.value,
            l2_error=l2_err.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def vqe_6q_lih(self, bond_length_angstrom: float = 1.60) -> Vqe6QLihResult:
        e_ha = ctypes.c_double()
        exact_ha = ctypes.c_double()
        err_ha = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_vqe_6q_lih(
            bond_length_angstrom,
            ctypes.byref(e_ha),
            ctypes.byref(exact_ha),
            ctypes.byref(err_ha),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_vqe_6q_lih failed with rc={rc}")
        return Vqe6QLihResult(
            bond_length_angstrom=bond_length_angstrom,
            energy_ha=e_ha.value,
            exact_ha=exact_ha.value,
            abs_error_ha=err_ha.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def qml_param_shift(
        self,
        n_layers: int = 3,
        n_train: int = 64,
        n_test: int = 64,
        epochs: int = 35,
        seed: int = 42,
    ) -> QmlParamShiftResult:
        train_acc = ctypes.c_double()
        test_acc = ctypes.c_double()
        final_loss = ctypes.c_double()
        max_grad_err = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_qml_param_shift(
            n_layers,
            n_train,
            n_test,
            epochs,
            seed,
            ctypes.byref(train_acc),
            ctypes.byref(test_acc),
            ctypes.byref(final_loss),
            ctypes.byref(max_grad_err),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_qml_param_shift failed with rc={rc}")
        return QmlParamShiftResult(
            n_layers=n_layers,
            n_train=n_train,
            n_test=n_test,
            epochs=epochs,
            train_accuracy=train_acc.value,
            test_accuracy=test_acc.value,
            final_loss=final_loss.value,
            max_grad_error=max_grad_err.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def clifford_t_synth(
        self, target_theta: float, target_eps: float = 1e-6
    ) -> CliffordTSynthResult:
        t_cnt = ctypes.c_int32()
        tot_g = ctypes.c_int32()
        spec_err = ctypes.c_double()
        unit_err = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_clifford_t_synth(
            target_theta,
            target_eps,
            ctypes.byref(t_cnt),
            ctypes.byref(tot_g),
            ctypes.byref(spec_err),
            ctypes.byref(unit_err),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_clifford_t_synth failed with rc={rc}")
        return CliffordTSynthResult(
            target_theta=target_theta,
            target_eps=target_eps,
            t_count=t_cnt.value,
            total_gates=tot_g.value,
            spectral_error=spec_err.value,
            unitarity_error=unit_err.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def lindblad_rk4(
        self,
        n_qubits: int = 1,
        omega_z: float = 1.2,
        omega_x: float = 0.0,
        j: float = 0.0,
        gamma1: float = 0.35,
        gamma_phi: float = 0.25,
        total_time: float = 2.0,
        steps: int = 400,
    ) -> LindbladRk4Result:
        purity = ctypes.c_double()
        fidelity = ctypes.c_double()
        tr_err = ctypes.c_double()
        ref_err = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_lindblad_rk4(
            n_qubits,
            omega_z,
            omega_x,
            j,
            gamma1,
            gamma_phi,
            total_time,
            steps,
            ctypes.byref(purity),
            ctypes.byref(fidelity),
            ctypes.byref(tr_err),
            ctypes.byref(ref_err),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_lindblad_rk4 failed with rc={rc}")
        return LindbladRk4Result(
            n_qubits=n_qubits,
            total_time=total_time,
            steps=steps,
            purity=purity.value,
            fidelity=fidelity.value,
            trace_error=tr_err.value,
            ref_error=ref_err.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def qldpc_bposd(
        self,
        code_id: int = 0,
        p_phys: float = 0.01,
        shots: int = 1000,
        seed: int = 5000,
    ) -> QldpcBpOsdResult:
        n = ctypes.c_int32()
        k = ctypes.c_int32()
        d = ctypes.c_int32()
        syn_rate = ctypes.c_double()
        log_err = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_qldpc_bposd(
            code_id,
            p_phys,
            shots,
            seed,
            ctypes.byref(n),
            ctypes.byref(k),
            ctypes.byref(d),
            ctypes.byref(syn_rate),
            ctypes.byref(log_err),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_qldpc_bposd failed with rc={rc}")
        return QldpcBpOsdResult(
            code_id=code_id,
            n=n.value,
            k=k.value,
            d=d.value,
            p_phys=p_phys,
            shots=shots,
            syndrome_satisfaction_rate=syn_rate.value,
            logical_error_rate=log_err.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def magic_state_distill(
        self,
        p_in: float = 0.01,
        mc_shots: int = 50000,
        seed: int = 9001,
    ) -> MagicStateDistillResult:
        p_acc1 = ctypes.c_double()
        p_out1 = ctypes.c_double()
        p_out2 = ctypes.c_double()
        oh1 = ctypes.c_double()
        oh2 = ctypes.c_double()
        err = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_magic_state_distill(
            p_in,
            mc_shots,
            seed,
            ctypes.byref(p_acc1),
            ctypes.byref(p_out1),
            ctypes.byref(p_out2),
            ctypes.byref(oh1),
            ctypes.byref(oh2),
            ctypes.byref(err),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_magic_state_distill failed with rc={rc}")
        return MagicStateDistillResult(
            p_in=p_in,
            mc_shots=mc_shots,
            p_acc_r1=p_acc1.value,
            p_out_r1=p_out1.value,
            p_out_r2=p_out2.value,
            overhead_r1=oh1.value,
            overhead_r2=oh2.value,
            err_vs_oracle=err.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def qite_lanczos(
        self,
        model_id: int = 0,
        n_qubits: int = 6,
        j: float = 1.0,
        h: float = 0.0,
        dtau: float = 0.08,
        n_steps: int = 70,
    ) -> QiteLanczosResult:
        final_e = ctypes.c_double()
        exact_e = ctypes.c_double()
        e_err = ctypes.c_double()
        res_norm = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_qite_lanczos(
            model_id,
            n_qubits,
            j,
            h,
            dtau,
            n_steps,
            ctypes.byref(final_e),
            ctypes.byref(exact_e),
            ctypes.byref(e_err),
            ctypes.byref(res_norm),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_qite_lanczos failed with rc={rc}")
        return QiteLanczosResult(
            model_id=model_id,
            n_qubits=n_qubits,
            j=j,
            h=h,
            dtau=dtau,
            n_steps=n_steps,
            final_energy=final_e.value,
            exact_energy=exact_e.value,
            energy_error=e_err.value,
            eigenstate_residual=res_norm.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def lattice_surgery_cnot(
        self,
        distance: int = 3,
        shots: int = 16,
        seed: int = 6001,
    ) -> LatticeSurgeryCnotResult:
        n_q = ctypes.c_int32()
        basis_ok = ctypes.c_int32()
        bell_zz = ctypes.c_int32()
        bell_xx = ctypes.c_int32()
        stab_inv = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_lattice_surgery_cnot(
            distance,
            shots,
            seed,
            ctypes.byref(n_q),
            ctypes.byref(basis_ok),
            ctypes.byref(bell_zz),
            ctypes.byref(bell_xx),
            ctypes.byref(stab_inv),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_lattice_surgery_cnot failed with rc={rc}")
        return LatticeSurgeryCnotResult(
            distance=distance,
            n_qubits=n_q.value,
            shots=shots,
            basis_passed_count=basis_ok.value,
            bell_z1z2=bell_zz.value,
            bell_x1x2=bell_xx.value,
            stabilizer_invariance_rate=stab_inv.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def qsp_qsvt(
        self,
        target_id: int = 0,
        param: float = 2.0,
        degree: int = 0,
        max_allowed_error: float = 1e-6,
    ) -> QspQsvtResult:
        out_deg = ctypes.c_int32()
        out_iters = ctypes.c_int32()
        approx_err = ctypes.c_double()
        unit_err = ctypes.c_double()
        pq_err = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_qsp_qsvt(
            target_id,
            param,
            degree,
            max_allowed_error,
            ctypes.byref(out_deg),
            ctypes.byref(out_iters),
            ctypes.byref(approx_err),
            ctypes.byref(unit_err),
            ctypes.byref(pq_err),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_qsp_qsvt failed with rc={rc}")
        return QspQsvtResult(
            target_id=target_id,
            param=param,
            degree=out_deg.value,
            iterations=out_iters.value,
            max_approx_err=approx_err.value,
            max_unitarity_err=unit_err.value,
            max_pq_err=pq_err.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def gibbs_thermal(
        self,
        model_id: int = 0,
        n_qubits: int = 4,
        j: float = 1.0,
        h: float = 0.0,
        beta: float = 1.0,
    ) -> GibbsThermalResult:
        free_e = ctypes.c_double()
        int_e = ctypes.c_double()
        ent = ctypes.c_double()
        cv = ctypes.c_double()
        frob = ctypes.c_double()
        tfd = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_gibbs_thermal(
            model_id,
            n_qubits,
            j,
            h,
            beta,
            ctypes.byref(free_e),
            ctypes.byref(int_e),
            ctypes.byref(ent),
            ctypes.byref(cv),
            ctypes.byref(frob),
            ctypes.byref(tfd),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_gibbs_thermal failed with rc={rc}")
        return GibbsThermalResult(
            model_id=model_id,
            n_qubits=n_qubits,
            j=j,
            h=h,
            beta=beta,
            free_energy=free_e.value,
            internal_energy=int_e.value,
            entropy=ent.value,
            specific_heat=cv.value,
            frobenius_err=frob.value,
            tfd_err=tfd.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def hhl_solve(
        self,
        n_sys: int = 3,
        n_clock: int = 9,
        diag_shift: float = 2.5,
        rhs_mode: int = 0,
    ) -> HhlSolveResult:
        cond = ctypes.c_double()
        fid = ctypes.c_double()
        res = ctypes.c_double()
        unit = ctypes.c_double()
        panc = ctypes.c_double()
        aerr = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_hhl_solve(
            n_sys,
            n_clock,
            diag_shift,
            rhs_mode,
            ctypes.byref(cond),
            ctypes.byref(fid),
            ctypes.byref(res),
            ctypes.byref(unit),
            ctypes.byref(panc),
            ctypes.byref(aerr),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_hhl_solve failed with rc={rc}")
        return HhlSolveResult(
            n_sys=n_sys,
            matrix_dim=1 << n_sys,
            n_clock=n_clock,
            diag_shift=diag_shift,
            rhs_mode=rhs_mode,
            condition_number=cond.value,
            fidelity=fid.value,
            normalized_residual=res.value,
            max_unitarity_err=unit.value,
            p_ancilla_1=panc.value,
            ancilla_prob_err=aerr.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def color_code_bench(
        self,
        distance: int = 5,
        p_phys: float = 0.01,
        shots: int = 50000,
        seed: int = 0x20270800,
    ) -> ColorCodeBenchResult:
        n_q = ctypes.c_int32()
        k_l = ctypes.c_int32()
        pl = ctypes.c_double()
        syn = ctypes.c_double()
        wt = ctypes.c_double()
        tf = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_color_code_bench(
            distance,
            p_phys,
            shots,
            seed,
            ctypes.byref(n_q),
            ctypes.byref(k_l),
            ctypes.byref(pl),
            ctypes.byref(syn),
            ctypes.byref(wt),
            ctypes.byref(tf),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_color_code_bench failed with rc={rc}")
        return ColorCodeBenchResult(
            distance=distance,
            n_qubits=n_q.value,
            k_logical=k_l.value,
            p_phys=p_phys,
            shots=shots,
            logical_err_rate=pl.value,
            syndrome_satisfaction_rate=syn.value,
            weight_t_recovery_rate=wt.value,
            transversal_max_fid_err=tf.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def amplitude_estimation(
        self,
        problem_id: int = 0,
        n_index_qubits: int = 4,
        m_eval_qubits: int = 10,
        strike: float = 100.0,
        iqae_eps: float = 2e-3,
        seed: int = 0x20270900,
    ) -> QaeResult:
        a_ex = ctypes.c_double()
        a_qae = ctypes.c_double()
        err_qae = ctypes.c_double()
        a_iqae = ctypes.c_double()
        err_iqae = ctypes.c_double()
        unit = ctypes.c_double()
        eig = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_amplitude_estimation(
            problem_id,
            n_index_qubits,
            m_eval_qubits,
            strike,
            iqae_eps,
            seed,
            ctypes.byref(a_ex),
            ctypes.byref(a_qae),
            ctypes.byref(err_qae),
            ctypes.byref(a_iqae),
            ctypes.byref(err_iqae),
            ctypes.byref(unit),
            ctypes.byref(eig),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_amplitude_estimation failed with rc={rc}")
        return QaeResult(
            problem_id=problem_id,
            n_index_qubits=n_index_qubits,
            m_eval_qubits=m_eval_qubits,
            strike=strike,
            iqae_eps=iqae_eps,
            exact_amplitude=a_ex.value,
            qae_amplitude=a_qae.value,
            qae_err=err_qae.value,
            iqae_amplitude=a_iqae.value,
            iqae_err=err_iqae.value,
            unitarity_err=unit.value,
            eigenvalue_err=eig.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )

    def rb_ptm_bench(
        self,
        n_qubits: int = 2,
        p_depol: float = 0.025,
        gamma_amp: float = 0.008,
        over_rot_rad: float = 0.03,
        n_sequences: int = 256,
        seed: int = 0x20270922,
    ) -> RbPtmResult:
        fit_p = ctypes.c_double()
        ex_p = ctypes.c_double()
        fit_f = ctypes.c_double()
        ex_f = ctypes.c_double()
        ferr = ctypes.c_double()
        cmin = ctypes.c_double()
        tp = ctypes.c_double()
        ms = ctypes.c_double()
        passed = ctypes.c_int32()
        rc = self._lib.ns_quantum_rb_ptm_bench(
            n_qubits,
            p_depol,
            gamma_amp,
            over_rot_rad,
            n_sequences,
            seed,
            ctypes.byref(fit_p),
            ctypes.byref(ex_p),
            ctypes.byref(fit_f),
            ctypes.byref(ex_f),
            ctypes.byref(ferr),
            ctypes.byref(cmin),
            ctypes.byref(tp),
            ctypes.byref(ms),
            ctypes.byref(passed),
        )
        if rc != 0:
            raise RuntimeError(f"ns_quantum_rb_ptm_bench failed with rc={rc}")
        return RbPtmResult(
            n_qubits=n_qubits,
            p_depol=p_depol,
            gamma_amp=gamma_amp,
            over_rot_rad=over_rot_rad,
            n_sequences=n_sequences,
            fit_p=fit_p.value,
            exact_p=ex_p.value,
            fit_avg_fidelity=fit_f.value,
            exact_avg_fidelity=ex_f.value,
            avg_fidelity_err=ferr.value,
            choi_min_eig=cmin.value,
            choi_tp_err=tp.value,
            elapsed_ms=ms.value,
            oracle_passed=bool(passed.value),
        )


__all__ = [
    "CliffordTSynthResult",
    "ColorCodeBenchResult",
    "GhzResult",
    "GibbsThermalResult",
    "HhlSolveResult",
    "LatticeSurgeryCnotResult",
    "LindbladRk4Result",
    "MagicStateDistillResult",
    "MpsGhzResult",
    "NoisyBellResult",
    "NorthStarQuantum",
    "QaeResult",
    "QaoaMaxCutResult",
    "QiteLanczosResult",
    "QldpcBpOsdResult",
    "QmlParamShiftResult",
    "QspQsvtResult",
    "RbPtmResult",
    "ShorFactorResult",
    "StabilizerResult",
    "SurfaceCodeResult",
    "TrotterTfimResult",
    "Vqe6QLihResult",
    "VqeH2Result",
]

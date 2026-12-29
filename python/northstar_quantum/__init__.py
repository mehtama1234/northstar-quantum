"""NorthStar-Quantum v1.0.0 — Zero-Dependency Python ctypes SDK."""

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


class NorthStarQuantum:
    """Zero-dependency ctypes binding to libnorthstar_quantum.so."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        path = Path(lib_path) if lib_path is not None else _find_library()
        self._lib = ctypes.CDLL(str(path))

        self._lib.ns_quantum_version.argtypes = []
        self._lib.ns_quantum_version.restype = ctypes.c_char_p

        self._lib.ns_quantum_abi_version.argtypes = []
        self._lib.ns_quantum_abi_version.restype = ctypes.c_int32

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


__all__ = [
    "GhzResult",
    "NorthStarQuantum",
    "StabilizerResult",
    "SurfaceCodeResult",
    "VqeH2Result",
]

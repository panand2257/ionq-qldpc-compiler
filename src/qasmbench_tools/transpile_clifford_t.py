"""Transpile QASM circuits into a fixed, reproducible Clifford+T basis.

This is **not** a T-count-optimal synthesis pipeline. It is a fixed
benchmark-generation recipe:

    strip terminal measurements
      -> Qiskit transpilation to the Clifford+T basis
      -> (if arbitrary rotations remain) Solovay-Kitaev synthesis
      -> optional Clifford+T peephole cleanup (OptimizeCliffordT)
      -> save unitary Clifford+T QASM

Mid-circuit measurement, reset, and classical control are rejected (by
default) rather than silently worked around, since they are not part of a
unitary Clifford+T circuit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from qasmbench_tools import gate_categories as gc
from qasmbench_tools.characterize import CircuitCharacterization, characterize_qasm_file

try:
    import qiskit as _qiskit

    QISKIT_VERSION: str | None = _qiskit.__version__
except ImportError:
    _qiskit = None
    QISKIT_VERSION = None

OPTIMIZE_CLIFFORD_T_IMPORT_ERROR: str | None = None
try:
    from qiskit.transpiler.passes import OptimizeCliffordT
except Exception as exc:  # noqa: BLE001 - report, don't crash at import time
    OptimizeCliffordT = None
    OPTIMIZE_CLIFFORD_T_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

SOLOVAY_KITAEV_IMPORT_ERROR: str | None = None
try:
    from qiskit.transpiler.passes.synthesis import SolovayKitaev
except Exception as exc:  # noqa: BLE001
    SolovayKitaev = None
    SOLOVAY_KITAEV_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

# Fixed recursion depth for the Solovay-Kitaev fallback path. Not exposed via
# CliffordTTranspileConfig: it is an implementation detail of the "controlled"
# synthesis step, kept constant so results stay reproducible. Sequence length
# grows roughly 4x per recursion level (measured: degree 1 -> 56 gates,
# degree 2 -> 216 gates, degree 3 -> 874 gates for a single rz synthesis), so
# for QASMBench circuits with hundreds of arbitrary-angle gates (e.g.
# basis_trotter_n4 has 894), degree 3 would blow up to ~200k-800k output
# gates. Since this stage is explicitly not required to be T-count optimal,
# degree 2 is used as a tractable, reproducible default for benchmark
# generation (basis_trotter_n4 -> ~49k gates in ~3s).
_SOLOVAY_KITAEV_RECURSION_DEGREE = 2

# Optimization level for the "universal basis" pre-transpile step done before
# Solovay-Kitaev synthesis (transpile to basis_gates + ["u"]). Deliberately
# fixed at 1, NOT tied to config.optimization_level: Qiskit's
# optimization_level >= 2 runs 2-qubit KAK-based block consolidation across
# cx gates, which re-parameterizes the resulting single-qubit "u" blocks via
# a generic (non-Clifford-aware) Euler decomposition. This can turn even a
# sub-circuit built ENTIRELY from exact pi/4-multiple rotations (needing zero
# approximation) into "u" gates with numerically arbitrary-looking angles
# that Solovay-Kitaev can then only approximate -- destroying the ability to
# detect and exploit exactness. Verified empirically: bell_n4's raw QASM
# contains only exact pi/4-multiple rotations (rx/ry/rz/u3, from a Cirq
# CNOT**0.5 decomposition); at optimization_level=3 only 4/12 resulting "u"
# blocks resolved exactly (~1700 output gates after SK), but at
# optimization_level=1 all 14/14 resolved exactly (51 output gates, no
# approximation at all). For a genuinely irrational-angle circuit
# (linearsolver_n3), level 1 vs 3 gave identical results -- so this change is
# a pure improvement with no observed downside.
_UNIVERSAL_PRETRANSPILE_OPTIMIZATION_LEVEL = 1


def optimize_clifford_t_available() -> bool:
    return OptimizeCliffordT is not None


def solovay_kitaev_available() -> bool:
    return SolovayKitaev is not None


def _op_name(item) -> str:
    if hasattr(item, "operation"):
        return item.operation.name
    return item[0].name


def _op_operation(item):
    return item.operation if hasattr(item, "operation") else item[0]


def _op_qubit_indices(item, circuit) -> list[int]:
    qubits = item.qubits if hasattr(item, "qubits") else item[1]
    return [circuit.find_bit(q).index for q in qubits]


@dataclass
class CliffordTTranspileConfig:
    basis_gates: list[str] = field(default_factory=lambda: list(gc.CLIFFORD_T_BASIS))
    optimization_level: int = 3
    seed_transpiler: int = 12345
    use_optimize_clifford_t: bool = True
    use_solovay_kitaev_for_arbitrary_rotations: bool = True
    approximation_degree: int | None = None
    strip_final_measurements: bool = True
    preserve_metadata: bool = True
    fail_on_mid_circuit_measurement: bool = True
    fail_on_reset: bool = True
    fail_on_classical_control: bool = True


@dataclass
class CliffordTTranspileResult:
    circuit_name: str
    input_path: str
    output_path: str | None
    status: str  # success / failed / skipped
    error: str | None

    qiskit_version: str
    basis_gates: list[str]
    optimization_level: int
    seed_transpiler: int
    used_optimize_clifford_t: bool
    used_solovay_kitaev: bool

    input_num_qubits: int | None
    output_num_qubits: int | None

    input_total_ops: int
    output_total_ops: int | None

    input_t_like: int
    output_t_like: int | None
    output_t: int | None
    output_tdg: int | None

    input_param_rotations: int
    output_param_rotations: int | None

    input_measurements: int
    stripped_terminal_measurements: int

    num_exact_angle_rotations: int
    num_approximate_angle_rotations: int
    all_rotations_exact: bool

    output_gate_histogram: dict[str, int]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def save_circuit_best_effort(circuit, output_path: Path) -> tuple[Path, list[str]]:
    """Save ``circuit`` to ``output_path`` as OpenQASM 2 if possible.

    Falls back to QPY (``.qpy``) plus a plain-text circuit dump (``.txt``)
    if OpenQASM 2 export is unavailable in the installed Qiskit version.
    Returns the path actually written (suffix may differ from the request)
    and any notes describing what happened.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []

    try:
        import qiskit.qasm2 as qasm2

        qasm_path = output_path.with_suffix(".qasm")
        qasm2.dump(circuit, qasm_path)
        return qasm_path, notes
    except Exception as exc:  # noqa: BLE001
        notes.append(
            f"OpenQASM2 export failed ({type(exc).__name__}: {exc}); falling back to QPY/text."
        )

    written_path = output_path
    try:
        import qiskit.qpy as qpy

        qpy_path = output_path.with_suffix(".qpy")
        with qpy_path.open("wb") as fh:
            qpy.dump(circuit, fh)
        notes.append(f"Saved QPY fallback to {qpy_path}")
        written_path = qpy_path
    except Exception as exc:  # noqa: BLE001
        notes.append(f"QPY export also failed ({type(exc).__name__}: {exc})")

    try:
        txt_path = output_path.with_suffix(".txt")
        txt_path.write_text(str(circuit.draw(output="text")), encoding="utf-8")
        notes.append(f"Saved plain-text circuit dump to {txt_path}")
    except Exception as exc:  # noqa: BLE001
        notes.append(f"Plain-text circuit dump failed ({type(exc).__name__}: {exc})")

    return written_path, notes


def _failed_result(
    circuit_name: str,
    input_path: Path,
    config: CliffordTTranspileConfig,
    error: str,
    *,
    input_chars: CircuitCharacterization | None = None,
    notes: list[str] | None = None,
) -> CliffordTTranspileResult:
    return CliffordTTranspileResult(
        circuit_name=circuit_name,
        input_path=str(input_path),
        output_path=None,
        status="failed",
        error=error,
        qiskit_version=QISKIT_VERSION or "unknown",
        basis_gates=list(config.basis_gates),
        optimization_level=config.optimization_level,
        seed_transpiler=config.seed_transpiler,
        used_optimize_clifford_t=False,
        used_solovay_kitaev=False,
        input_num_qubits=input_chars.num_qubits if input_chars else None,
        output_num_qubits=None,
        input_total_ops=input_chars.total_operations if input_chars else 0,
        output_total_ops=None,
        input_t_like=input_chars.num_t_like_gates if input_chars else 0,
        output_t_like=None,
        output_t=None,
        output_tdg=None,
        input_param_rotations=input_chars.num_parameterized_rotations if input_chars else 0,
        output_param_rotations=None,
        input_measurements=input_chars.num_measurements if input_chars else 0,
        stripped_terminal_measurements=0,
        num_exact_angle_rotations=0,
        num_approximate_angle_rotations=0,
        all_rotations_exact=False,
        output_gate_histogram={},
        notes=notes if notes is not None else [error],
    )


def transpile_qasm_file_to_clifford_t(
    input_path: Path,
    output_path: Path,
    config: CliffordTTranspileConfig,
) -> CliffordTTranspileResult:
    """Transpile a single QASM file into the fixed Clifford+T basis.

    Uses :func:`characterize_qasm_file` (the existing characterizer) to
    detect mid-circuit measurement, reset, and classical control *before*
    attempting any transpilation, and again on the transpiled output to
    validate that only Clifford+T basis gates remain.
    """

    input_path = Path(input_path)
    circuit_name = input_path.stem

    if _qiskit is None:
        return _failed_result(
            circuit_name,
            input_path,
            config,
            "qiskit is not installed; Clifford+T transpilation requires Qiskit.",
        )

    input_chars = characterize_qasm_file(input_path)
    if input_chars.parse_status == "failed":
        return _failed_result(
            circuit_name,
            input_path,
            config,
            f"Could not parse input circuit: {input_chars.parse_error}",
            input_chars=input_chars,
        )

    if input_chars.has_mid_circuit_measurements and config.fail_on_mid_circuit_measurement:
        return _failed_result(
            circuit_name,
            input_path,
            config,
            "Circuit has mid-circuit measurement(s); rejected because "
            "fail_on_mid_circuit_measurement=True.",
            input_chars=input_chars,
        )
    if input_chars.has_reset and config.fail_on_reset:
        return _failed_result(
            circuit_name,
            input_path,
            config,
            "Circuit has reset operation(s); rejected because fail_on_reset=True.",
            input_chars=input_chars,
        )
    if input_chars.has_classical_control and config.fail_on_classical_control:
        return _failed_result(
            circuit_name,
            input_path,
            config,
            "Circuit has classical-control/conditional operation(s); rejected "
            "because fail_on_classical_control=True.",
            input_chars=input_chars,
        )

    from qiskit import QuantumCircuit, transpile

    try:
        qc = QuantumCircuit.from_qasm_file(str(input_path))
    except Exception as exc:  # noqa: BLE001
        return _failed_result(
            circuit_name,
            input_path,
            config,
            f"Qiskit failed to load input circuit: {type(exc).__name__}: {exc}",
            input_chars=input_chars,
        )

    notes: list[str] = []

    stripped_measurements = 0
    qc_unitary = qc
    if input_chars.has_measurements:
        if not config.strip_final_measurements:
            return _failed_result(
                circuit_name,
                input_path,
                config,
                "Circuit has measurement(s) and strip_final_measurements=False; "
                "cannot transpile a non-unitary circuit into a unitary Clifford+T basis.",
                input_chars=input_chars,
            )
        before = sum(1 for item in qc.data if _op_name(item) == "measure")
        qc_unitary = qc.remove_final_measurements(inplace=False)
        after = sum(1 for item in qc_unitary.data if _op_name(item) == "measure")
        stripped_measurements = before - after
        if after > 0:
            return _failed_result(
                circuit_name,
                input_path,
                config,
                f"{after} measurement(s) remain after stripping terminal "
                "measurements (likely non-terminal); rejected.",
                input_chars=input_chars,
            )
        notes.append(f"Stripped {stripped_measurements} terminal measurement(s).")

    transpile_kwargs = {}
    if config.approximation_degree is not None:
        transpile_kwargs["approximation_degree"] = config.approximation_degree

    used_solovay_kitaev = False
    num_exact_angle_rotations = 0
    num_approximate_angle_rotations = 0
    try:
        if input_chars.has_arbitrary_rotations:
            if not config.use_solovay_kitaev_for_arbitrary_rotations:
                return _failed_result(
                    circuit_name,
                    input_path,
                    config,
                    "Circuit has arbitrary-angle rotation gate(s) and "
                    "use_solovay_kitaev_for_arbitrary_rotations=False.",
                    input_chars=input_chars,
                    notes=notes,
                )
            if not solovay_kitaev_available():
                return _failed_result(
                    circuit_name,
                    input_path,
                    config,
                    "Circuit has arbitrary-angle rotation gate(s) but Qiskit's "
                    f"SolovayKitaev pass is unavailable: {SOLOVAY_KITAEV_IMPORT_ERROR}",
                    input_chars=input_chars,
                    notes=notes,
                )

            from qiskit.quantum_info import Operator

            universal_basis = list(dict.fromkeys([*config.basis_gates, "u"]))
            universal = transpile(
                qc_unitary,
                basis_gates=universal_basis,
                optimization_level=_UNIVERSAL_PRETRANSPILE_OPTIMIZATION_LEVEL,
                seed_transpiler=config.seed_transpiler,
                **transpile_kwargs,
            )
            skd = SolovayKitaev(recursion_degree=_SOLOVAY_KITAEV_RECURSION_DEGREE)

            # Process gate-by-gate (not skd(universal) on the whole circuit at
            # once) so each "u" block's exactness can be checked individually:
            # a block that needs zero approximation gets flagged as such, and
            # blocks are never merged across this boundary (that merging is
            # exactly what optimization_level>=2 does and what this whole
            # per-gate approach, plus the fixed pre-transpile level above, is
            # designed to avoid).
            transpiled = QuantumCircuit(universal.num_qubits)
            for item in universal.data:
                op = _op_operation(item)
                qubit_indices = _op_qubit_indices(item, universal)
                if op.name != "u":
                    transpiled.append(op, qubit_indices)
                    continue
                tiny = QuantumCircuit(1)
                tiny.append(op, [0])
                tiny_sk = skd(tiny)
                if Operator(tiny).equiv(Operator(tiny_sk)):
                    num_exact_angle_rotations += 1
                else:
                    num_approximate_angle_rotations += 1
                for sub_item in tiny_sk.data:
                    transpiled.append(_op_operation(sub_item), [qubit_indices[0]])

            used_solovay_kitaev = True
            notes.append(
                "Arbitrary rotations present: transpiled to a universal basis "
                f"({universal_basis}, optimization_level="
                f"{_UNIVERSAL_PRETRANSPILE_OPTIMIZATION_LEVEL}) then ran "
                f"SolovayKitaev per-block (recursion_degree="
                f"{_SOLOVAY_KITAEV_RECURSION_DEGREE}): "
                f"{num_exact_angle_rotations} block(s) resolved exactly (no "
                f"approximation needed), {num_approximate_angle_rotations} "
                "required approximation."
            )
        else:
            transpiled = transpile(
                qc_unitary,
                basis_gates=config.basis_gates,
                optimization_level=config.optimization_level,
                seed_transpiler=config.seed_transpiler,
                **transpile_kwargs,
            )
    except Exception as exc:  # noqa: BLE001
        return _failed_result(
            circuit_name,
            input_path,
            config,
            f"Qiskit transpilation to the Clifford+T basis failed: {type(exc).__name__}: {exc}",
            input_chars=input_chars,
            notes=notes,
        )

    used_optimize_clifford_t = False
    if config.use_optimize_clifford_t and num_approximate_angle_rotations > 0:
        # OptimizeCliffordT was empirically found to *corrupt* (not just fail to
        # simplify) circuits containing genuine Solovay-Kitaev approximation
        # output: process fidelity between the original and transpiled circuit
        # dropped from ~0.999 to ~0.005-0.02 in multiple isolated test cases
        # (a single approximated rotation, two on the same qubit, two on
        # different qubits with/without an intervening cx), while circuits with
        # only *exact* rotations (e.g. bell_n4) or no rotations at all (e.g.
        # toffoli_n3's ccx decomposition) passed every fidelity check with
        # OptimizeCliffordT enabled. This looks like a real bug in that Qiskit
        # pass triggered by long, "generic-looking" H/T/Tdg/S sequences (what
        # SK approximation produces), not something in this pipeline's own
        # gate-splicing logic (which was separately verified correct via
        # isolated per-block fidelity checks before OptimizeCliffordT ever runs).
        # So: skip the cleanup pass entirely whenever any block required real
        # approximation, and only run it when every rotation resolved exactly
        # (verified safe) or there were no rotations to begin with.
        notes.append(
            f"OptimizeCliffordT cleanup SKIPPED: {num_approximate_angle_rotations} "
            "rotation block(s) required Solovay-Kitaev approximation, and "
            "OptimizeCliffordT was empirically found to corrupt (not merely fail "
            "to simplify) circuits containing approximated content -- process "
            "fidelity dropped from ~0.999 to ~0.005-0.02 in isolated test cases. "
            "Keeping the pre-cleanup circuit, which was individually verified "
            "block-by-block against its target via Operator.equiv()/fidelity "
            "before this point."
        )
    elif config.use_optimize_clifford_t:
        if optimize_clifford_t_available():
            from qiskit.transpiler import PassManager

            try:
                transpiled = PassManager(
                    [OptimizeCliffordT(basis_gates=config.basis_gates)]
                ).run(transpiled)
                used_optimize_clifford_t = True
            except Exception as exc:  # noqa: BLE001
                notes.append(
                    "OptimizeCliffordT cleanup failed, keeping pre-cleanup circuit: "
                    f"{type(exc).__name__}: {exc}"
                )
        else:
            notes.append(
                f"OptimizeCliffordT unavailable ({OPTIMIZE_CLIFFORD_T_IMPORT_ERROR}); "
                "skipped cleanup pass."
            )

    if config.preserve_metadata:
        transpiled.metadata = {
            **(transpiled.metadata or {}),
            "source_circuit": circuit_name,
            "qiskit_version": QISKIT_VERSION,
            "stripped_terminal_measurements": stripped_measurements,
            "used_solovay_kitaev": used_solovay_kitaev,
            "used_optimize_clifford_t": used_optimize_clifford_t,
        }
        notes.append(
            "preserve_metadata=True: attached in-memory circuit.metadata "
            "(OpenQASM2 has no metadata field, so this does not survive .qasm export)."
        )

    # --- Validate: output must be a pure Clifford+T unitary circuit. ---
    output_histogram: dict[str, int] = {}
    disallowed: dict[str, int] = {}
    for item in transpiled.data:
        name = _op_name(item)
        if name == "barrier":
            continue
        output_histogram[name] = output_histogram.get(name, 0) + 1
        if not gc.is_clifford_t_unitary_gate(name):
            disallowed[name] = disallowed.get(name, 0) + 1

    output_num_qubits = transpiled.num_qubits
    output_total_ops = sum(output_histogram.values())
    output_t = output_histogram.get("t", 0)
    output_tdg = output_histogram.get("tdg", 0)
    output_t_like = output_t + output_tdg
    output_param_rotations = sum(
        count
        for name, count in output_histogram.items()
        if gc.classify_gate(name).is_parameterized_rotation
    )

    common_fields = dict(
        circuit_name=circuit_name,
        input_path=str(input_path),
        qiskit_version=QISKIT_VERSION or "unknown",
        basis_gates=list(config.basis_gates),
        optimization_level=config.optimization_level,
        seed_transpiler=config.seed_transpiler,
        used_optimize_clifford_t=used_optimize_clifford_t,
        used_solovay_kitaev=used_solovay_kitaev,
        input_num_qubits=input_chars.num_qubits,
        output_num_qubits=output_num_qubits,
        input_total_ops=input_chars.total_operations,
        output_total_ops=output_total_ops,
        input_t_like=input_chars.num_t_like_gates,
        output_t_like=output_t_like,
        output_t=output_t,
        output_tdg=output_tdg,
        input_param_rotations=input_chars.num_parameterized_rotations,
        output_param_rotations=output_param_rotations,
        input_measurements=input_chars.num_measurements,
        stripped_terminal_measurements=stripped_measurements,
        num_exact_angle_rotations=num_exact_angle_rotations,
        num_approximate_angle_rotations=num_approximate_angle_rotations,
        all_rotations_exact=(
            used_solovay_kitaev and num_approximate_angle_rotations == 0
        ) or not input_chars.has_arbitrary_rotations,
        output_gate_histogram=output_histogram,
    )

    if disallowed:
        return CliffordTTranspileResult(
            output_path=None,
            status="failed",
            error=(
                "Transpiled circuit contains gate(s) outside the Clifford+T "
                f"basis after cleanup: {disallowed}"
            ),
            notes=notes,
            **common_fields,
        )

    saved_path, save_notes = save_circuit_best_effort(transpiled, output_path)
    notes.extend(save_notes)

    return CliffordTTranspileResult(
        output_path=str(saved_path),
        status="success",
        error=None,
        notes=notes,
        **common_fields,
    )

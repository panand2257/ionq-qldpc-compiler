"""Characterize a QASM circuit's gate content.

Tries Qiskit first (``QuantumCircuit.from_qasm_file``); falls back to a
lightweight text parser (see :mod:`qasmbench_tools.qasm_utils`) if Qiskit is
unavailable or fails to parse the file. No synthesis or decomposition is
performed here -- gates are only counted and labeled.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from qasmbench_tools import gate_categories as gc
from qasmbench_tools import qasm_utils

# Columns for the flat per-circuit characterization CSV/summary. Shared by
# scripts/characterize_small_size.py and the Clifford+T transpilation stage's
# post-transpile characterization step so the schema can't drift between them.
CHARACTERIZATION_CSV_COLUMNS = [
    "circuit_name",
    "path",
    "parse_status",
    "num_qubits",
    "num_clbits",
    "total_operations",
    "total_quantum_gates",
    "num_clifford_gates_raw",
    "num_t_gates",
    "num_tdg_gates",
    "num_t_like_gates",
    "num_parameterized_rotations",
    "num_measurements",
    "num_resets",
    "num_barriers",
    "num_classical_controls",
    "num_decomposable_to_clifford_t",
    "num_unknown_or_unsupported",
    "terminal_measurements_only",
    "has_mid_circuit_measurements",
    "directly_clifford_t_compatible_raw",
    "clifford_t_compatible_after_simple_decomposition",
    "requires_arbitrary_angle_synthesis",
    "requires_simple_decomposition",
]

CHARACTERIZATION_SUMMARY_COLUMNS = [
    "circuit_name",
    "num_qubits",
    "total_operations",
    "num_clifford_gates_raw",
    "num_t_like_gates",
    "num_parameterized_rotations",
    "num_measurements",
    "directly_clifford_t_compatible_raw",
    "clifford_t_compatible_after_simple_decomposition",
    "requires_arbitrary_angle_synthesis",
]


@dataclass
class CircuitCharacterization:
    circuit_name: str
    path: str
    parse_status: str
    parse_error: str | None

    num_qubits: int | None
    num_clbits: int | None

    total_operations: int
    total_quantum_gates: int

    num_clifford_gates_raw: int
    num_t_gates: int
    num_tdg_gates: int
    num_t_like_gates: int

    num_parameterized_rotations: int
    num_measurements: int
    num_resets: int
    num_barriers: int
    num_classical_controls: int
    num_decomposable_to_clifford_t: int
    num_unknown_or_unsupported: int

    has_measurements: bool
    terminal_measurements_only: bool
    has_mid_circuit_measurements: bool
    has_reset: bool
    has_classical_control: bool
    has_arbitrary_rotations: bool
    has_unknown_or_unsupported: bool

    directly_clifford_t_compatible_raw: bool
    clifford_t_compatible_after_simple_decomposition: bool
    requires_arbitrary_angle_synthesis: bool
    requires_simple_decomposition: bool

    gate_histogram: dict[str, int]
    category_histogram: dict[str, int]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _build_characterization(
    circuit_name: str,
    path: str,
    num_qubits: int | None,
    num_clbits: int | None,
    ops: list[tuple[str, frozenset | None, bool]],
    parse_status: str,
    parse_error: str | None,
    notes: list[str],
) -> CircuitCharacterization:
    gate_histogram: dict[str, int] = {}
    category_histogram: dict[str, int] = {}
    num_classical_controls = 0

    # (is_measurement, qubit_refs) for every non-barrier op, in order.
    linear: list[tuple[bool, frozenset | None]] = []

    for raw_name, qubit_refs, is_cc in ops:
        info = gc.classify_gate(raw_name, is_cc)
        gate_histogram[info.raw_name] = gate_histogram.get(info.raw_name, 0) + 1
        category_histogram[info.category] = category_histogram.get(info.category, 0) + 1
        if info.is_classical_control:
            num_classical_controls += 1
        if info.is_barrier:
            continue
        linear.append((info.is_measurement, qubit_refs))

    # Global ordering check: are all measurements after the last
    # non-measurement quantum operation?
    last_nonmeasurement_index = -1
    measurement_indices: list[int] = []
    for idx, (is_meas, _) in enumerate(linear):
        if is_meas:
            measurement_indices.append(idx)
        else:
            last_nonmeasurement_index = idx
    terminal_measurements_only = (
        all(i > last_nonmeasurement_index for i in measurement_indices)
        if measurement_indices
        else True
    )

    # Per-qubit reuse check: was a qubit acted on again after being measured?
    # When qubit refs can't be resolved, fall back to a conservative global
    # check (any non-measurement op after any measurement counts as mid-circuit).
    measured_qubits: set = set()
    any_measurement_seen = False
    has_mid_circuit = False
    for is_meas, qubit_refs in linear:
        if is_meas:
            any_measurement_seen = True
            if qubit_refs:
                measured_qubits.update(qubit_refs)
            continue
        if qubit_refs:
            if measured_qubits.intersection(qubit_refs):
                has_mid_circuit = True
        elif any_measurement_seen:
            has_mid_circuit = True

    num_clifford = category_histogram.get(gc.CATEGORY_CLIFFORD_RAW, 0)
    num_t = gate_histogram.get("t", 0)
    num_tdg = gate_histogram.get("tdg", 0)
    num_t_like = category_histogram.get(gc.CATEGORY_T_GATE, 0)
    num_param_rot = category_histogram.get(gc.CATEGORY_PARAMETERIZED_ROTATION, 0)
    num_measurements = category_histogram.get(gc.CATEGORY_MEASUREMENT, 0)
    num_resets = category_histogram.get(gc.CATEGORY_RESET, 0)
    num_barriers = category_histogram.get(gc.CATEGORY_BARRIER, 0)
    num_decomposable = category_histogram.get(gc.CATEGORY_DECOMPOSABLE_TO_CLIFFORD_T, 0)
    num_unknown = category_histogram.get(gc.CATEGORY_UNKNOWN, 0)

    total_operations = sum(gate_histogram.values())
    total_quantum_gates = total_operations - num_measurements - num_resets - num_barriers

    directly_compatible = gc.compute_directly_clifford_t_compatible_raw(
        category_histogram,
        num_classical_controls=num_classical_controls,
        num_resets=num_resets,
        has_mid_circuit_measurements=has_mid_circuit,
    )
    after_simple_decomp = gc.compute_clifford_t_compatible_after_simple_decomposition(
        category_histogram,
        num_classical_controls=num_classical_controls,
        num_resets=num_resets,
        has_mid_circuit_measurements=has_mid_circuit,
    )

    return CircuitCharacterization(
        circuit_name=circuit_name,
        path=path,
        parse_status=parse_status,
        parse_error=parse_error,
        num_qubits=num_qubits,
        num_clbits=num_clbits,
        total_operations=total_operations,
        total_quantum_gates=total_quantum_gates,
        num_clifford_gates_raw=num_clifford,
        num_t_gates=num_t,
        num_tdg_gates=num_tdg,
        num_t_like_gates=num_t_like,
        num_parameterized_rotations=num_param_rot,
        num_measurements=num_measurements,
        num_resets=num_resets,
        num_barriers=num_barriers,
        num_classical_controls=num_classical_controls,
        num_decomposable_to_clifford_t=num_decomposable,
        num_unknown_or_unsupported=num_unknown,
        has_measurements=num_measurements > 0,
        terminal_measurements_only=terminal_measurements_only,
        has_mid_circuit_measurements=has_mid_circuit,
        has_reset=num_resets > 0,
        has_classical_control=num_classical_controls > 0,
        has_arbitrary_rotations=num_param_rot > 0,
        has_unknown_or_unsupported=num_unknown > 0,
        directly_clifford_t_compatible_raw=directly_compatible,
        clifford_t_compatible_after_simple_decomposition=after_simple_decomp,
        requires_arbitrary_angle_synthesis=num_param_rot > 0,
        requires_simple_decomposition=num_decomposable > 0,
        gate_histogram=gate_histogram,
        category_histogram=category_histogram,
        notes=list(notes),
    )


def _failed_characterization(path: Path, error: str) -> CircuitCharacterization:
    return CircuitCharacterization(
        circuit_name=path.stem,
        path=str(path),
        parse_status="failed",
        parse_error=error,
        num_qubits=None,
        num_clbits=None,
        total_operations=0,
        total_quantum_gates=0,
        num_clifford_gates_raw=0,
        num_t_gates=0,
        num_tdg_gates=0,
        num_t_like_gates=0,
        num_parameterized_rotations=0,
        num_measurements=0,
        num_resets=0,
        num_barriers=0,
        num_classical_controls=0,
        num_decomposable_to_clifford_t=0,
        num_unknown_or_unsupported=0,
        has_measurements=False,
        terminal_measurements_only=False,
        has_mid_circuit_measurements=False,
        has_reset=False,
        has_classical_control=False,
        has_arbitrary_rotations=False,
        has_unknown_or_unsupported=False,
        directly_clifford_t_compatible_raw=False,
        clifford_t_compatible_after_simple_decomposition=False,
        requires_arbitrary_angle_synthesis=False,
        requires_simple_decomposition=False,
        gate_histogram={},
        category_histogram={},
        notes=[error],
    )


def _qiskit_qubit_id(qubit, circuit) -> object:
    try:
        return circuit.find_bit(qubit).index
    except Exception:
        return id(qubit)


def _characterize_with_qiskit(path: Path) -> CircuitCharacterization | None:
    try:
        from qiskit import QuantumCircuit
    except ImportError:
        return None

    qc = QuantumCircuit.from_qasm_file(str(path))

    ops: list[tuple[str, frozenset | None, bool]] = []
    for item in qc.data:
        if hasattr(item, "operation"):
            instruction, qargs = item.operation, item.qubits
        else:
            instruction, qargs, _cargs = item
        name = getattr(instruction, "name", None) or "unknown"
        is_cc = getattr(instruction, "condition", None) is not None
        qubit_refs = frozenset(_qiskit_qubit_id(q, qc) for q in qargs) if qargs else None
        ops.append((name, qubit_refs, is_cc))

    return _build_characterization(
        circuit_name=path.stem,
        path=str(path),
        num_qubits=qc.num_qubits,
        num_clbits=qc.num_clbits,
        ops=ops,
        parse_status="qiskit",
        parse_error=None,
        notes=[],
    )


def _characterize_with_fallback(path: Path) -> CircuitCharacterization:
    text = path.read_text()
    program = qasm_utils.parse_program(text)

    num_qubits = sum(program.qreg_sizes.values()) if program.qreg_sizes else None
    num_clbits = sum(program.creg_sizes.values()) if program.creg_sizes else None

    ops: list[tuple[str, frozenset | None, bool]] = []
    for stmt in program.statements:
        refs = qasm_utils.expand_qubit_refs(stmt.qubit_args, program.qreg_sizes)
        qubit_refs = frozenset(refs) if refs else None
        ops.append((stmt.name, qubit_refs, stmt.is_classical_control))

    return _build_characterization(
        circuit_name=path.stem,
        path=str(path),
        num_qubits=num_qubits,
        num_clbits=num_clbits,
        ops=ops,
        parse_status="fallback",
        parse_error=None,
        notes=["Parsed with lightweight fallback text parser."],
    )


def characterize_qasm_file(path: Path) -> CircuitCharacterization:
    """Characterize a single ``.qasm`` file, preferring Qiskit and falling
    back to a lightweight text parser if Qiskit is unavailable or fails.
    """

    path = Path(path)
    if not path.exists():
        return _failed_characterization(path, f"File does not exist: {path}")

    qiskit_error: str | None = None
    result: CircuitCharacterization | None = None
    try:
        result = _characterize_with_qiskit(path)
    except Exception as exc:  # noqa: BLE001 - want to fall back on any parse failure
        qiskit_error = f"{type(exc).__name__}: {exc}"

    if result is not None:
        return result

    if qiskit_error is None:
        qiskit_error = "qiskit is not installed"

    try:
        fallback_result = _characterize_with_fallback(path)
    except Exception as exc:  # noqa: BLE001
        return _failed_characterization(
            path,
            f"Qiskit parse unavailable/failed ({qiskit_error}); "
            f"fallback parser also failed: {type(exc).__name__}: {exc}",
        )

    fallback_result.notes.append(f"Qiskit unavailable/failed: {qiskit_error}")
    return fallback_result


def characterize_folder(folder: Path) -> list[CircuitCharacterization]:
    """Characterize every ``.qasm`` file directly inside ``folder``."""

    folder = Path(folder)
    qasm_files = sorted(folder.glob("*.qasm"))
    return [characterize_qasm_file(p) for p in qasm_files]


def write_characterization_outputs(
    results: list[CircuitCharacterization], output_dir: Path, prefix: str
) -> tuple[Path, Path, Path]:
    """Write the standard characterization CSV/JSON/histogram trio.

    Writes ``<prefix>_gate_counts.csv``, ``<prefix>_gate_counts.json``, and
    ``<prefix>_gate_histograms.json`` into ``output_dir`` and returns their
    paths. Shared by ``scripts/characterize_small_size.py`` and the
    Clifford+T transpilation stage's post-transpile characterization step.
    """

    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = sorted(results, key=lambda r: r.circuit_name)
    full_records = [r.to_dict() for r in results]

    df = pd.DataFrame(full_records)
    csv_df = (
        df[CHARACTERIZATION_CSV_COLUMNS]
        if not df.empty
        else pd.DataFrame(columns=CHARACTERIZATION_CSV_COLUMNS)
    )
    csv_path = output_dir / f"{prefix}_gate_counts.csv"
    csv_df.to_csv(csv_path, index=False)

    json_path = output_dir / f"{prefix}_gate_counts.json"
    json_path.write_text(json.dumps(full_records, indent=2), encoding="utf-8")

    histograms = {
        r.circuit_name: {
            "gate_histogram": r.gate_histogram,
            "category_histogram": r.category_histogram,
        }
        for r in results
    }
    hist_path = output_dir / f"{prefix}_gate_histograms.json"
    hist_path.write_text(json.dumps(histograms, indent=2), encoding="utf-8")

    return csv_path, json_path, hist_path

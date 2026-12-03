"""Make already-transpiled Clifford+T circuits compatible with the
Cliff_to_PBC QLDPC pipeline's first-pass PPR expander.

That pipeline (``first_pass_ppr.py`` / ``gate_lowering.py`` in the
Cliff_to_PBC repo) accepts a narrower gate set than this repo's general
``CLIFFORD_T_BASIS``:

- ``gate_lowering.py`` lowers ``{h, s, sdg, t, tdg, x, y, z, cx, id, cz,
  swap, ccx, ccz}`` -- but has no rule for ``cy``.
- ``first_pass_ppr.py`` raises ``NotImplementedError`` on any non-unitary
  operation, including ``barrier``.

This module lowers an already-Clifford+T circuit onto
``gate_categories.PBC_COMPATIBLE_BASIS`` (no cy/cz/swap) and removes
barriers, so the result is guaranteed to load through
``first_pass_ppr.expand_circuit_to_raw_pprs`` without touching that
pipeline's code at all.

Important: lowering is done with a manual, per-gate substitution (mirroring
gate_lowering.py's own approach, plus a cy rule it lacks) -- NOT by calling
Qiskit's ``transpile(basis_gates=...)``. Re-transpiling with a purely
discrete target basis was tried first and rejected: Qiskit treats any run of
single-qubit gates between (comparatively rare) 2-qubit gates as a fresh
"unitary block" to re-synthesize from scratch, which silently bloated
gate/T-count by 4-8x for circuits with few cx/cz/cy gates relative to their
h/s/t content (e.g. linearsolver_n3: 411 -> 2291 ops, 138 -> 862 T-like,
discovered when its "PBC-compatible" T-count didn't match the general
Clifford+T count for a circuit that shouldn't have needed any lowering at
all). The manual substitution below only ever touches the specific
cz/cy/swap instructions being lowered and passes every other gate through
completely unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from qasmbench_tools import gate_categories as gc
from qasmbench_tools.transpile_clifford_t import QISKIT_VERSION, save_circuit_best_effort

# Gates that pass through to the PBC-compatible basis unchanged.
_PASSTHROUGH_GATES = frozenset({"id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "cx"})


def _op_name(item) -> str:
    if hasattr(item, "operation"):
        return item.operation.name
    return item[0].name


def _op_qubits(item, circuit) -> list[int]:
    qubits = item.qubits if hasattr(item, "qubits") else item[1]
    return [circuit.find_bit(q).index for q in qubits]


def _lower_to_pbc_basis(circuit):
    """Manually rewrite ``circuit`` onto the PBC-compatible basis.

    Passes {id,x,y,z,h,s,sdg,t,tdg,cx} through unchanged; substitutes
    cz/swap/cy with their fixed, exact decompositions. Raises
    NotImplementedError for anything else (should not occur for circuits
    that are already pure Clifford+T with no measurement/reset/barrier).
    """

    from qiskit import QuantumCircuit

    out = QuantumCircuit(circuit.num_qubits)
    for item in circuit.data:
        name = _op_name(item)
        qubits = _op_qubits(item, circuit)

        if name in _PASSTHROUGH_GATES:
            getattr(out, name)(*qubits)
        elif name == "cz":
            a, b = qubits
            out.h(b)
            out.cx(a, b)
            out.h(b)
        elif name == "swap":
            a, b = qubits
            out.cx(a, b)
            out.cx(b, a)
            out.cx(a, b)
        elif name == "cy":
            a, b = qubits
            out.sdg(b)
            out.cx(a, b)
            out.s(b)
        else:
            raise NotImplementedError(
                f"Gate {name!r} is not in the PBC-compatible lowerable set "
                f"({sorted(_PASSTHROUGH_GATES)} + cz/swap/cy)."
            )
    return out


@dataclass
class PBCCompatibilityConfig:
    basis_gates: list[str] = field(default_factory=lambda: list(gc.PBC_COMPATIBLE_BASIS))


@dataclass
class PBCCompatibilityResult:
    circuit_name: str
    input_path: str
    output_path: str | None
    status: str  # success / failed
    error: str | None

    qiskit_version: str
    basis_gates: list[str]

    input_total_ops: int
    output_total_ops: int | None
    input_num_qubits: int | None
    output_num_qubits: int | None
    barriers_removed: int

    output_gate_histogram: dict[str, int]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def make_circuit_pbc_compatible(
    input_path: Path,
    output_path: Path,
    config: PBCCompatibilityConfig | None = None,
) -> PBCCompatibilityResult:
    """Lower an already-Clifford+T ``.qasm`` file onto ``PBC_COMPATIBLE_BASIS``
    and strip barriers, saving the result.

    Expects the input to already be a pure Clifford+T unitary circuit (e.g.
    output of :func:`qasmbench_tools.transpile_clifford_t.transpile_qasm_file_to_clifford_t`)
    -- no measurement/reset/classical-control handling is done here.
    """

    config = config or PBCCompatibilityConfig()
    input_path = Path(input_path)
    circuit_name = input_path.stem
    notes: list[str] = []

    try:
        from qiskit import QuantumCircuit
        from qiskit.transpiler.passes import RemoveBarriers
        from qiskit.transpiler import PassManager
    except ImportError as exc:
        return PBCCompatibilityResult(
            circuit_name=circuit_name,
            input_path=str(input_path),
            output_path=None,
            status="failed",
            error=f"qiskit is not installed: {exc}",
            qiskit_version=QISKIT_VERSION or "unknown",
            basis_gates=list(config.basis_gates),
            input_total_ops=0,
            output_total_ops=None,
            input_num_qubits=None,
            output_num_qubits=None,
            barriers_removed=0,
            output_gate_histogram={},
            notes=[f"qiskit is not installed: {exc}"],
        )

    try:
        qc = QuantumCircuit.from_qasm_file(str(input_path))
    except Exception as exc:  # noqa: BLE001
        return PBCCompatibilityResult(
            circuit_name=circuit_name,
            input_path=str(input_path),
            output_path=None,
            status="failed",
            error=f"Qiskit failed to load input circuit: {type(exc).__name__}: {exc}",
            qiskit_version=QISKIT_VERSION or "unknown",
            basis_gates=list(config.basis_gates),
            input_total_ops=0,
            output_total_ops=None,
            input_num_qubits=None,
            output_num_qubits=None,
            barriers_removed=0,
            output_gate_histogram={},
            notes=[],
        )

    input_total_ops = len(qc.data)
    input_barriers = sum(1 for item in qc.data if _op_name(item) == "barrier")

    no_barriers = PassManager([RemoveBarriers()]).run(qc)

    present_gate_names = {_op_name(item) for item in no_barriers.data}
    gates_lowered = present_gate_names - _PASSTHROUGH_GATES

    try:
        transpiled = _lower_to_pbc_basis(no_barriers)
    except NotImplementedError as exc:
        return PBCCompatibilityResult(
            circuit_name=circuit_name,
            input_path=str(input_path),
            output_path=None,
            status="failed",
            error=f"Lowering to PBC-compatible basis failed: {exc}",
            qiskit_version=QISKIT_VERSION or "unknown",
            basis_gates=list(config.basis_gates),
            input_total_ops=input_total_ops,
            output_total_ops=None,
            input_num_qubits=qc.num_qubits,
            output_num_qubits=None,
            barriers_removed=input_barriers,
            output_gate_histogram={},
            notes=[],
        )

    if gates_lowered:
        notes.append(f"Lowered gate(s) outside PBC basis: {sorted(gates_lowered)}")
    else:
        notes.append("All gates already in PBC_COMPATIBLE_BASIS; nothing to lower.")

    output_histogram: dict[str, int] = {}
    disallowed: dict[str, int] = {}
    for item in transpiled.data:
        name = _op_name(item)
        output_histogram[name] = output_histogram.get(name, 0) + 1
        if not gc.is_pbc_compatible_gate(name):
            disallowed[name] = disallowed.get(name, 0) + 1

    if disallowed:
        return PBCCompatibilityResult(
            circuit_name=circuit_name,
            input_path=str(input_path),
            output_path=None,
            status="failed",
            error=f"Output contains gate(s) outside the PBC-compatible basis: {disallowed}",
            qiskit_version=QISKIT_VERSION or "unknown",
            basis_gates=list(config.basis_gates),
            input_total_ops=input_total_ops,
            output_total_ops=sum(output_histogram.values()),
            input_num_qubits=qc.num_qubits,
            output_num_qubits=transpiled.num_qubits,
            barriers_removed=input_barriers,
            output_gate_histogram=output_histogram,
            notes=notes,
        )

    saved_path, save_notes = save_circuit_best_effort(transpiled, output_path)
    notes.extend(save_notes)
    if input_barriers:
        notes.append(f"Removed {input_barriers} barrier(s).")

    return PBCCompatibilityResult(
        circuit_name=circuit_name,
        input_path=str(input_path),
        output_path=str(saved_path),
        status="success",
        error=None,
        qiskit_version=QISKIT_VERSION or "unknown",
        basis_gates=list(config.basis_gates),
        input_total_ops=input_total_ops,
        output_total_ops=sum(output_histogram.values()),
        input_num_qubits=qc.num_qubits,
        output_num_qubits=transpiled.num_qubits,
        barriers_removed=input_barriers,
        output_gate_histogram=output_histogram,
        notes=notes,
    )


def make_folder_pbc_compatible(
    input_dir: Path,
    output_dir: Path,
    config: PBCCompatibilityConfig | None = None,
) -> list[PBCCompatibilityResult]:
    """Run :func:`make_circuit_pbc_compatible` over every ``.qasm`` file in
    ``input_dir``, saving outputs into ``output_dir``."""

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = config or PBCCompatibilityConfig()

    results = []
    for path in sorted(input_dir.glob("*.qasm")):
        output_path = output_dir / path.name
        results.append(make_circuit_pbc_compatible(path, output_path, config))
    return results

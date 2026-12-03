"""gate_lowering.py — lower higher-level gates to the Clifford+T basis.

Converts circuits containing {cz, swap, ccx, ccz} (plus any already-supported
gates) into circuits that contain only the first-pass PPR supported basis:

    {h, s, sdg, t, tdg, x, y, z, cx, id}

Public API
----------
    lower_to_basis(circuit: QuantumCircuit) -> QuantumCircuit
        Returns a new, equivalent circuit in the supported basis.
        Raises NotImplementedError for non-unitary operations.

Gate decompositions
-------------------
    cz(a, b)     -> h(b); cx(a,b); h(b)
    swap(a, b)   -> cx(a,b); cx(b,a); cx(a,b)
    ccx(a, b, c) -> 15-gate Clifford+T decomposition (7T/Tdg, controls a,b target c)
    ccz(a, b, c) -> h(c); ccx(a,b,c); h(c)   [ccx expanded inline]

Non-unitary operations (measure, reset, barrier, …) raise NotImplementedError
with a design note about future IR events.

TODO: Non-unitary operations should eventually be represented as separate IR
      events in the compiler pipeline, e.g.:
          MeasureZEvent      — mid-circuit Z-basis measurement
          ResetEvent         — qubit reset to |0⟩
          ConditionalPauliCorrection — classically-controlled Pauli fix-up
      These are not ordinary PPR rotations and must not enter the first-pass
      unitary converter.
"""

from __future__ import annotations

from qiskit import QuantumCircuit

# Gates that can pass through to the first-pass PPR converter unchanged.
SUPPORTED_GATES: frozenset[str] = frozenset(
    {'h', 's', 'sdg', 't', 'tdg', 'x', 'y', 'z', 'cx', 'id'}
)

# Operations that are not unitary and must not enter the PPR pipeline.
_NON_UNITARY_OPS: frozenset[str] = frozenset(
    {'measure', 'reset', 'delay', 'barrier', 'initialize', 'snapshot',
     'save_statevector', 'save_density_matrix'}
)

_NON_UNITARY_MSG = (
    "Non-unitary operation {name!r} is not supported by the unitary PPR first "
    "pass. Non-unitary operations (MeasureZ, Reset, conditional Pauli corrections) "
    "must be represented as separate IR events (MeasureZEvent, ResetEvent, "
    "ConditionalPauliCorrection) — not yet implemented."
)


def lower_to_basis(circuit: QuantumCircuit) -> QuantumCircuit:
    """Return an equivalent circuit with all gates in the supported basis.

    The output circuit contains only gates from::

        {h, s, sdg, t, tdg, x, y, z, cx, id}

    Parameters
    ----------
    circuit:
        Input circuit.  May contain any mix of supported gates and the four
        newly-lowerable gates (cz, swap, ccx, ccz).

    Returns
    -------
    QuantumCircuit
        New circuit on ``circuit.num_qubits`` qubits with only supported gates.

    Raises
    ------
    NotImplementedError
        If any instruction is non-unitary (measure, reset, barrier, …) or is a
        gate not in the lowerable set.
    """
    out = QuantumCircuit(circuit.num_qubits)
    for instruction in circuit.data:
        op     = instruction.operation
        qubits = [circuit.find_bit(q).index for q in instruction.qubits]
        _lower_op(op.name, qubits, out)
    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _lower_op(name: str, qubits: list[int], out: QuantumCircuit) -> None:
    """Emit the lowered form of one gate into *out*."""
    lname = name.lower()

    if lname in _NON_UNITARY_OPS:
        raise NotImplementedError(_NON_UNITARY_MSG.format(name=name))

    if lname in SUPPORTED_GATES:
        _emit_supported(lname, qubits, out)
        return

    if lname == 'cz':
        a, b = qubits
        out.h(b)
        out.cx(a, b)
        out.h(b)
        return

    if lname == 'swap':
        a, b = qubits
        out.cx(a, b)
        out.cx(b, a)
        out.cx(a, b)
        return

    if lname == 'ccx':
        _emit_ccx(qubits, out)
        return

    if lname == 'ccz':
        a, b, c = qubits
        out.h(c)
        _emit_ccx([a, b, c], out)
        out.h(c)
        return

    raise NotImplementedError(
        f"Gate {name!r} is not in the lowerable set. "
        "Supported input gates: "
        "{h, s, sdg, t, tdg, x, y, z, cx, id, cz, swap, ccx, ccz}."
    )


def _emit_supported(name: str, qubits: list[int], out: QuantumCircuit) -> None:
    """Append a single already-supported gate to *out*."""
    if name == 'id':
        out.id(qubits[0])
    elif name == 'h':
        out.h(qubits[0])
    elif name == 's':
        out.s(qubits[0])
    elif name == 'sdg':
        out.sdg(qubits[0])
    elif name == 't':
        out.t(qubits[0])
    elif name == 'tdg':
        out.tdg(qubits[0])
    elif name == 'x':
        out.x(qubits[0])
    elif name == 'y':
        out.y(qubits[0])
    elif name == 'z':
        out.z(qubits[0])
    elif name == 'cx':
        out.cx(qubits[0], qubits[1])
    else:
        raise AssertionError(f"Unexpected supported gate: {name!r}")


def _emit_ccx(qubits: list[int], out: QuantumCircuit) -> None:
    """Emit the 15-gate Clifford+T Toffoli decomposition into *out*.

    Convention: qubits = [a, b, c] where a, b are controls and c is the target.

    Decomposition (left-to-right / time order):
        h c; cx b,c; tdg c; cx a,c; t c; cx b,c; tdg c; cx a,c;
        t b; t c; cx a,b; t a; tdg b; cx a,b; h c

    This implements CCX(a,b → c) up to global phase and uses 7 T/Tdg gates.
    """
    a, b, c = qubits
    out.h(c)
    out.cx(b, c)
    out.tdg(c)
    out.cx(a, c)
    out.t(c)
    out.cx(b, c)
    out.tdg(c)
    out.cx(a, c)
    out.t(b)
    out.t(c)
    out.cx(a, b)
    out.t(a)
    out.tdg(b)
    out.cx(a, b)
    out.h(c)

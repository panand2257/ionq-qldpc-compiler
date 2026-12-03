from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isclose, pi
import importlib
import sys

import numpy as np

QuantumCircuit = None
Gate = None
PauliProductRotationGate = None
Pauli = None
Operator = None
APPEND_REVERSED = {"h": False, "cx": False}


@dataclass(frozen=True)
class PPR:
    pauli: str
    qiskit_angle: float
    source_gate: str
    source_index: int


def load_qiskit_support() -> str | None:
    global QuantumCircuit, Gate, PauliProductRotationGate, Pauli, Operator
    try:
        qiskit = importlib.import_module("qiskit")
    except Exception as exc:
        print(f"Qiskit version: unavailable ({type(exc).__name__}: {exc})")
        return None
    version = getattr(qiskit, "__version__", "unknown")
    print(f"Qiskit version: {version}")
    try:
        from qiskit import QuantumCircuit as qc_cls
        from qiskit.circuit import Gate as gate_cls
        from qiskit.circuit.library import PauliProductRotationGate as ppr_cls
        from qiskit.quantum_info import Operator as op_cls
        from qiskit.quantum_info import Pauli as pauli_cls
    except Exception as exc:
        print("ERROR: required import failed:")
        print("  from qiskit.circuit.library import PauliProductRotationGate")
        print(f"  {type(exc).__name__}: {exc}")
        return None
    QuantumCircuit, Gate, PauliProductRotationGate, Pauli, Operator = qc_cls, gate_cls, ppr_cls, pauli_cls, op_cls
    print("Convention: PauliProductRotationGate(P, theta) = exp(-i theta P / 2)")
    print("Convention: Litinski P_(pi/8) -> Qiskit theta=pi/4; P_(pi/4) -> theta=pi/2")
    print("Circuit boxes display Litinski labels: P_axis(angle), where angle = Qiskit theta / 2")
    return version


def create_test_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.t(0)
    qc.s(1)
    qc.cx(0, 1)
    qc.tdg(1)
    qc.z(0)
    return qc


def logical_to_qiskit_label(logical_pauli: str) -> str:
    # This prototype prints logical labels as q0,q1,..., so XI means X_0 I_1.
    # Qiskit's Pauli label is reversed for a full-width gate appended to [0, 1, ...].
    return logical_pauli[::-1]


def litinski_angle(qiskit_angle: float) -> float:
    return qiskit_angle / 2


def one_pauli(num_qubits: int, qubit: int, letter: str) -> str:
    chars = ["I"] * num_qubits
    chars[qubit] = letter
    return "".join(chars)


def pauli_word(num_qubits: int, factors: dict[int, str]) -> str:
    chars = ["I"] * num_qubits
    for qubit, letter in factors.items():
        chars[qubit] = letter
    return "".join(chars)


_NON_UNITARY_OPS = frozenset(
    {'measure', 'reset', 'delay', 'barrier', 'initialize', 'snapshot',
     'save_statevector', 'save_density_matrix'}
)


def expand_gate_to_pprs(gate_name: str, qubit_indices: list[int], num_qubits: int, source_index: int) -> list[PPR]:
    name = gate_name.lower()
    if name in _NON_UNITARY_OPS:
        raise NotImplementedError(
            f"Non-unitary operation {gate_name!r} is not supported by the unitary "
            "PPR first pass yet. Non-unitary operations (MeasureZ, Reset, conditional "
            "Pauli corrections) should be represented as separate IR events "
            "(MeasureZEvent, ResetEvent, ConditionalPauliCorrection) — not yet implemented."
        )
    if name == "id":
        return []
    if name in {"x", "y", "z"}:
        pauli_str = one_pauli(num_qubits, qubit_indices[0], name.upper())
        return [
            PPR(pauli_str, pi / 2, name, source_index),
            PPR(pauli_str, pi / 2, name, source_index),
        ]
    if name in {"t", "tdg", "s", "sdg"}:
        angles = {"t": pi / 4, "tdg": -pi / 4, "s": pi / 2, "sdg": -pi / 2}
        return [PPR(one_pauli(num_qubits, qubit_indices[0], "Z"), angles[name], name, source_index)]
    if name == "h":
        q = qubit_indices[0]
        pprs = [
            PPR(one_pauli(num_qubits, q, "Z"), pi / 2, name, source_index),
            PPR(one_pauli(num_qubits, q, "X"), pi / 2, name, source_index),
            PPR(one_pauli(num_qubits, q, "Z"), pi / 2, name, source_index),
        ]
        return list(reversed(pprs)) if APPEND_REVERSED["h"] else pprs
    if name == "cx":
        control, target = qubit_indices
        pprs = [
            PPR(pauli_word(num_qubits, {control: "Z", target: "X"}), pi / 2, name, source_index),
            PPR(one_pauli(num_qubits, target, "X"), -pi / 2, name, source_index),
            PPR(one_pauli(num_qubits, control, "Z"), -pi / 2, name, source_index),
        ]
        return list(reversed(pprs)) if APPEND_REVERSED["cx"] else pprs
    raise NotImplementedError(f"Unsupported gate {gate_name!r} at instruction index {source_index}")


def append_ppr(circuit, ppr: PPR) -> None:
    qiskit_label = logical_to_qiskit_label(ppr.pauli)
    real_ppr = PauliProductRotationGate(Pauli(qiskit_label), ppr.qiskit_angle)
    definition = QuantumCircuit(circuit.num_qubits)
    definition.append(real_ppr, list(range(circuit.num_qubits)))
    litinski_symbol = angle_symbol(litinski_angle(ppr.qiskit_angle)).lstrip("+")
    display_gate = Gate(f"P_{ppr.pauli}({litinski_symbol})", circuit.num_qubits, [])
    display_gate.definition = definition
    circuit.append(display_gate, list(range(circuit.num_qubits)))


def circuit_from_pprs(num_qubits: int, pprs: list[PPR]):
    circuit = QuantumCircuit(num_qubits)
    for ppr in pprs:
        append_ppr(circuit, ppr)
    return circuit


def expand_circuit_to_raw_pprs(circuit) -> tuple[object, list[PPR]]:
    import gate_lowering
    circuit = gate_lowering.lower_to_basis(circuit)
    expanded = QuantumCircuit(circuit.num_qubits)
    pprs: list[PPR] = []
    for source_index, instruction in enumerate(circuit.data):
        operation = instruction.operation
        qubits = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        gate_pprs = expand_gate_to_pprs(operation.name, qubits, circuit.num_qubits, source_index)
        for ppr in gate_pprs:
            append_ppr(expanded, ppr)
        pprs.extend(gate_pprs)
    return expanded, pprs


def equivalent_up_to_global_phase(circuit_a, circuit_b, atol: float = 1e-9) -> tuple[bool, float]:
    left, right = Operator(circuit_a).data, Operator(circuit_b).data
    if left.shape != right.shape:
        return False, 0.0
    index = np.unravel_index(np.argmax(np.abs(right)), right.shape)
    if abs(right[index]) < atol:
        return bool(np.allclose(left, right, atol=atol)), 0.0
    phase = left[index] / right[index]
    if abs(phase) > atol:
        phase /= abs(phase)
    return bool(np.allclose(left, phase * right, atol=atol)), float(np.angle(phase))


def verify_gate_decomposition(gate_name: str, native_builder, num_qubits: int) -> tuple[bool, float]:
    native = QuantumCircuit(num_qubits)
    native_builder(native)
    pprs = expand_gate_to_pprs(gate_name, list(range(num_qubits)), num_qubits, 0)
    ok, phase = equivalent_up_to_global_phase(native, circuit_from_pprs(num_qubits, pprs))
    if ok:
        return ok, phase
    reversed_ok, reversed_phase = equivalent_up_to_global_phase(native, circuit_from_pprs(num_qubits, list(reversed(pprs))))
    if reversed_ok:
        APPEND_REVERSED[gate_name] = True
        return reversed_ok, reversed_phase
    return False, phase


def angle_symbol(angle: float) -> str:
    ratio = angle / pi
    for denominator in (1, 2, 4, 8, 16):
        numerator = round(ratio * denominator)
        if isclose(ratio, numerator / denominator, abs_tol=1e-10):
            sign = "+" if numerator >= 0 else "-"
            numerator = abs(numerator)
            if numerator == 0:
                return "0"
            if denominator == 1:
                return f"{sign}{'' if numerator == 1 else numerator}pi"
            return f"{sign}{'' if numerator == 1 else numerator}pi/{denominator}"
    return f"{angle:+.12g}"


def angle_classification(angle: float) -> str:
    reduced = abs(angle) % (2 * pi)
    checks = [
        (pi / 4, "T-like non-Clifford PPR"),
        (pi / 2, "Clifford quarter-turn PPR"),
        (pi, "Pauli rotation"),
    ]
    for target, label in checks:
        if isclose(reduced, target, abs_tol=1e-10):
            return label
    return "other"


def pauli_weight(pauli: str) -> int:
    return sum(char != "I" for char in pauli)


def print_raw_ppr_sequence(pprs: list[PPR]) -> None:
    print("\n=== Raw first-pass PPR sequence ===")
    for index, ppr in enumerate(pprs):
        print(
            f"{index}: source={ppr.source_gate}[{ppr.source_index}], "
            f"P={ppr.pauli}, litinski_theta={angle_symbol(litinski_angle(ppr.qiskit_angle))}, "
            f"qiskit_theta={angle_symbol(ppr.qiskit_angle)}, type={angle_classification(ppr.qiskit_angle)}"
        )


def original_gate_t_depth(circuit) -> int:
    qubit_available = [0] * circuit.num_qubits
    t_layers: set[int] = set()
    for instruction in circuit.data:
        qubits = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        layer = max((qubit_available[qubit] for qubit in qubits), default=0)
        if instruction.operation.name in {"t", "tdg"}:
            t_layers.add(layer)
        for qubit in qubits:
            qubit_available[qubit] = layer + 1
    return len(t_layers)


def print_metrics(original, pprs: list[PPR]) -> None:
    names = [instruction.operation.name for instruction in original.data]
    t_count = names.count("t")
    tdg_count = names.count("tdg")
    classifications = [angle_classification(ppr.qiskit_angle) for ppr in pprs]
    weights = [pauli_weight(ppr.pauli) for ppr in pprs]
    t_like_positions = [index for index, label in enumerate(classifications) if label == "T-like non-Clifford PPR"]
    assert len(t_like_positions) == t_count + tdg_count
    print("\n=== First-pass metrics ===")
    print(f"Original gate count: {len(original.data)}")
    print(f"Original T count: {t_count}")
    print(f"Original Tdg count: {tdg_count}")
    print(f"Raw PPR count: {len(pprs)}")
    print(f"Raw Clifford-PPR count: {classifications.count('Clifford quarter-turn PPR')}")
    print(f"Raw T-like PPR count: {len(t_like_positions)}")
    print(f"Maximum Pauli weight: {max(weights, default=0)}")
    print(f"Mean Pauli weight: {float(np.mean(weights)) if weights else 0.0:.6g}")
    print(f"PPR source breakdown: {dict(Counter(ppr.source_gate for ppr in pprs))}")
    print(f"original_gate_t_depth: {original_gate_t_depth(original)}")
    print(f"T-like PPR positions: {t_like_positions}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if load_qiskit_support() is None:
        return 1
    original = create_test_circuit()
    print("\n=== Original circuit ===")
    print(original.draw())
    h_ok, h_phase = verify_gate_decomposition("h", lambda qc: qc.h(0), 1)
    cx_ok, cx_phase = verify_gate_decomposition("cx", lambda qc: qc.cx(0, 1), 2)
    if not h_ok or not cx_ok:
        print(f"H decomposition: {'PASS' if h_ok else 'FAIL'}")
        print(f"CX decomposition: {'PASS' if cx_ok else 'FAIL'}")
        return 2
    expanded, pprs = expand_circuit_to_raw_pprs(original)
    full_ok, full_phase = equivalent_up_to_global_phase(original, expanded)
    print("\n=== Expanded PPR circuit ===")
    print(expanded.draw())
    print_raw_ppr_sequence(pprs)
    print_metrics(original, pprs)
    print("\n=== Equivalence checks ===")
    print(f"H decomposition: PASS (global phase {h_phase:+.12g} rad)")
    print(f"CX decomposition: PASS (global phase {cx_phase:+.12g} rad)")
    print(f"Full circuit equivalence: {'PASS' if full_ok else 'FAIL'} (global phase {full_phase:+.12g} rad)")
    return 0 if full_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Iterable, Sequence

import first_pass_ppr as fp
import second_pass_commutation as sp
from visualization.layer_text_drawer import print_layers_text


@dataclass(frozen=True)
class PPRLayer:
    index: int
    operations: tuple[fp.PPR, ...]


@dataclass(frozen=True)
class LayerMetrics:
    ppr_count: int
    sequential_depth: int
    parallel_layer_depth: int
    depth_reduction: int
    depth_reduction_fraction: float
    layer_widths: tuple[int, ...]
    maximum_parallel_width: int
    mean_parallel_width: float


def pauli_support(ppr: fp.PPR) -> frozenset[int]:
    return frozenset(index for index, letter in enumerate(ppr.pauli) if letter != "I")


def _supports_are_disjoint(left: fp.PPR, right: fp.PPR) -> bool:
    return pauli_support(left).isdisjoint(pauli_support(right))


def _layer_supports_are_disjoint(operation: fp.PPR, layer: Iterable[fp.PPR]) -> bool:
    operation_support = pauli_support(operation)
    return all(operation_support.isdisjoint(pauli_support(existing)) for existing in layer)


def dependency_edges(sequence: Sequence[fp.PPR]) -> tuple[tuple[int, int], ...]:
    edges: list[tuple[int, int]] = []
    for left_index, left in enumerate(sequence):
        for right_index in range(left_index + 1, len(sequence)):
            right = sequence[right_index]
            if not sp.pauli_commutes(left.pauli, right.pauli):
                edges.append((left_index, right_index))
    return tuple(edges)


def _sort_key(original_index: int, operation: fp.PPR) -> tuple[tuple[int, ...], str, float, str, int, int]:
    support = tuple(sorted(pauli_support(operation)))
    return (support, operation.pauli, operation.qiskit_angle, operation.source_gate, operation.source_index, original_index)


def build_parallel_layers(sequence: Sequence[fp.PPR]) -> list[PPRLayer]:
    """Pack PPRs into conservative parallel layers.

    This is parallel layer packing, not PPR merging. Operations may share a
    layer only under the disjoint-support hardware model. Algebraic
    commutation alone is not enough for simultaneous execution here.
    """
    operations = list(sequence)
    temp_layers: list[list[tuple[int, fp.PPR]]] = []
    assigned_layer_by_index: list[int | None] = [None] * len(operations)

    for operation_index, operation in enumerate(operations):
        earliest_layer = 0
        for predecessor_index in range(operation_index):
            predecessor = operations[predecessor_index]
            if not sp.pauli_commutes(predecessor.pauli, operation.pauli):
                predecessor_layer = assigned_layer_by_index[predecessor_index]
                if predecessor_layer is None:
                    raise AssertionError("Predecessor was not assigned before its successor.")
                earliest_layer = max(earliest_layer, predecessor_layer + 1)

        selected_layer: int | None = None
        for layer_index in range(earliest_layer, len(temp_layers)):
            existing_operations = [existing for _, existing in temp_layers[layer_index]]
            if _layer_supports_are_disjoint(operation, existing_operations):
                selected_layer = layer_index
                break

        if selected_layer is None:
            selected_layer = len(temp_layers)
            temp_layers.append([])

        temp_layers[selected_layer].append((operation_index, operation))
        temp_layers[selected_layer].sort(key=lambda item: _sort_key(item[0], item[1]))
        assigned_layer_by_index[operation_index] = selected_layer

    return [
        PPRLayer(index=layer_index, operations=tuple(operation for _, operation in layer))
        for layer_index, layer in enumerate(temp_layers)
    ]


def flatten_layers(layers: Sequence[PPRLayer]) -> list[fp.PPR]:
    return [operation for layer in layers for operation in layer.operations]


def circuit_from_layers(num_qubits: int, layers: Sequence[PPRLayer], *, include_barriers: bool = False):
    circuit = fp.QuantumCircuit(num_qubits)
    for layer_index, layer in enumerate(layers):
        for operation in layer.operations:
            fp.append_ppr(circuit, operation)
        if include_barriers and layer_index != len(layers) - 1:
            circuit.barrier()
    return circuit


def _identity_counter(sequence: Sequence[fp.PPR]) -> Counter[tuple[int, fp.PPR]]:
    return Counter((id(operation), operation) for operation in sequence)


def _value_counter(sequence: Sequence[fp.PPR]) -> Counter[tuple[str, float, str, int]]:
    return Counter((operation.pauli, operation.qiskit_angle, operation.source_gate, operation.source_index) for operation in sequence)


def _layer_occurrence_maps(
    original_sequence: Sequence[fp.PPR],
    layers: Sequence[PPRLayer],
) -> tuple[dict[int, int], dict[int, int]]:
    original_indices_by_identity: dict[int, deque[int]] = {}
    for index, operation in enumerate(original_sequence):
        original_indices_by_identity.setdefault(id(operation), deque()).append(index)

    layer_by_original_index: dict[int, int] = {}
    flat_position_by_original_index: dict[int, int] = {}
    flat_position = 0
    for layer in layers:
        for operation in layer.operations:
            try:
                original_index = original_indices_by_identity[id(operation)].popleft()
            except (KeyError, IndexError) as exc:
                raise ValueError("Layered sequence contains a PPR object that is not in the original sequence.") from exc
            layer_by_original_index[original_index] = layer.index
            flat_position_by_original_index[original_index] = flat_position
            flat_position += 1

    return layer_by_original_index, flat_position_by_original_index


def validate_layers(original_sequence: Sequence[fp.PPR], layers: Sequence[PPRLayer]) -> None:
    original = list(original_sequence)
    flattened = flatten_layers(layers)

    if _identity_counter(original) != _identity_counter(flattened):
        raise ValueError("Layered PPR objects do not match the original PPR objects exactly once.")
    if _value_counter(original) != _value_counter(flattened):
        raise ValueError("Layered PPR metadata does not match the original PPR metadata.")

    for expected_index, layer in enumerate(layers):
        if layer.index != expected_index:
            raise ValueError("Layer indices must be contiguous and match their list positions.")
        for left_index, left in enumerate(layer.operations):
            for right in layer.operations[left_index + 1 :]:
                if not _supports_are_disjoint(left, right):
                    raise ValueError(f"Layer {layer.index} contains overlapping supports: {left.pauli}, {right.pauli}.")

    layer_by_original_index, flat_position_by_original_index = _layer_occurrence_maps(original, layers)
    for predecessor_index, successor_index in dependency_edges(original):
        if layer_by_original_index[predecessor_index] >= layer_by_original_index[successor_index]:
            raise ValueError("Anticommutation dependency was not assigned to a strictly later layer.")
        if flat_position_by_original_index[predecessor_index] >= flat_position_by_original_index[successor_index]:
            raise ValueError("Flattened layers reorder an anticommuting dependency.")

    if original:
        num_qubits = len(original[0].pauli)
        sequential = fp.circuit_from_pprs(num_qubits, original)
        layered = circuit_from_layers(num_qubits, layers)
        equivalent, phase = fp.equivalent_up_to_global_phase(sequential, layered)
        if not equivalent:
            raise ValueError(f"Sequential and layered circuits are not equivalent up to global phase ({phase:+.12g} rad).")


def layer_metrics(sequence: Sequence[fp.PPR], layers: Sequence[PPRLayer]) -> LayerMetrics:
    ppr_count = len(sequence)
    layer_widths = tuple(len(layer.operations) for layer in layers)
    parallel_depth = len(layers)
    depth_reduction = ppr_count - parallel_depth
    return LayerMetrics(
        ppr_count=ppr_count,
        sequential_depth=ppr_count,
        parallel_layer_depth=parallel_depth,
        depth_reduction=depth_reduction,
        depth_reduction_fraction=depth_reduction / ppr_count if ppr_count else 0.0,
        layer_widths=layer_widths,
        maximum_parallel_width=max(layer_widths, default=0),
        mean_parallel_width=sum(layer_widths) / len(layer_widths) if layer_widths else 0.0,
    )


def format_ppr(operation: fp.PPR) -> str:
    litinski_symbol = fp.angle_symbol(fp.litinski_angle(operation.qiskit_angle)).lstrip("+")
    return f"P_{operation.pauli}({litinski_symbol})"


def print_sequence(title: str, sequence: Sequence[fp.PPR]) -> None:
    print(f"\n=== {title} ===")
    for index, operation in enumerate(sequence):
        print(f"{index}: {format_ppr(operation)} source={operation.source_gate}[{operation.source_index}]")


def print_layers(title: str, layers: Sequence[PPRLayer]) -> None:
    print(f"\n=== {title} ===")
    for layer in layers:
        print(f"\nLayer {layer.index}")
        for operation in layer.operations:
            print(f"  {format_ppr(operation)}")


def print_metrics(metrics: LayerMetrics) -> None:
    print("\n=== Metrics ===")
    print(f"PPR count: {metrics.ppr_count} -> {metrics.ppr_count}")
    print(f"Sequential PPR depth: {metrics.sequential_depth}")
    print(f"Parallel layer depth: {metrics.parallel_layer_depth}")
    print(f"Depth reduction: {metrics.depth_reduction}")
    print(f"Depth reduction fraction: {metrics.depth_reduction_fraction:.6g}")
    print(f"Maximum parallel width: {metrics.maximum_parallel_width}")
    print(f"Mean parallel width: {metrics.mean_parallel_width:.6g}")
    print(f"Layer widths: {list(metrics.layer_widths)}")


def main() -> int:
    if fp.load_qiskit_support() is None:
        return 1

    original = fp.create_test_circuit()
    _, raw_sequence = fp.expand_circuit_to_raw_pprs(original)
    second_pass_sequence, _ = sp.commute_cliffords_right_step_by_step(raw_sequence)
    layers = build_parallel_layers(second_pass_sequence)
    validate_layers(second_pass_sequence, layers)
    metrics = layer_metrics(second_pass_sequence, layers)

    print_sequence("Second-pass sequential PPRs", second_pass_sequence)
    print_layers("Third-pass parallel layers", layers)
    print("\n=== Layer-centric textual visualization ===")
    print_layers_text(layers, num_qubits=original.num_qubits, unicode=True, compact=False)
    print_metrics(metrics)

    sequential = fp.circuit_from_pprs(original.num_qubits, second_pass_sequence)
    layered = circuit_from_layers(original.num_qubits, layers)
    equivalent, phase = fp.equivalent_up_to_global_phase(sequential, layered)
    if not equivalent:
        print(f"Sequential second-pass vs layered third-pass: FAIL (global phase {phase:+.12g} rad)")
        return 2
    print(f"\nSequential second-pass vs layered third-pass: PASS (global phase {phase:+.12g} rad)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

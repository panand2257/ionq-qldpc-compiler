from collections import Counter
from math import pi

import first_pass_ppr as fp
import second_pass_commutation as sp
import third_pass_parallel_layers as tp


def setup_module():
    assert fp.load_qiskit_support() is not None


def ppr(pauli: str, angle: float = pi / 4, source: str = "test", source_index: int = 0) -> fp.PPR:
    return fp.PPR(pauli, angle, source, source_index)


def assert_valid_and_equivalent(sequence, layers):
    tp.validate_layers(sequence, layers)
    sequential = fp.circuit_from_pprs(len(sequence[0].pauli), list(sequence))
    layered = tp.circuit_from_layers(len(sequence[0].pauli), layers)
    equivalent, _ = fp.equivalent_up_to_global_phase(sequential, layered)
    assert equivalent


def test_pauli_support_uses_logical_qubit_ordering():
    assert tp.pauli_support(ppr("XIIZ")) == frozenset({0, 3})
    assert tp.pauli_support(ppr("IIYI")) == frozenset({2})
    assert tp.pauli_support(ppr("IIII")) == frozenset()


def test_disjoint_single_qubit_pprs_share_one_layer_without_merging():
    sequence = [ppr("XI", pi / 4, "t", 1), ppr("IZ", pi / 4, "t", 2)]

    layers = tp.build_parallel_layers(sequence)

    assert len(layers) == 1
    assert layers[0].operations == tuple(sequence)
    assert [operation.pauli for operation in layers[0].operations] == ["XI", "IZ"]
    assert "XZ" not in [operation.pauli for operation in layers[0].operations]
    assert_valid_and_equivalent(sequence, layers)


def test_overlapping_single_qubit_pprs_do_not_share_a_layer():
    sequence = [ppr("XI", pi / 4, "t", 1), ppr("ZI", pi / 4, "t", 2)]

    layers = tp.build_parallel_layers(sequence)

    assert [len(layer.operations) for layer in layers] == [1, 1]
    assert_valid_and_equivalent(sequence, layers)


def test_multi_qubit_disjoint_supports_share_a_layer():
    sequence = [ppr("XZI", pi / 4, "t", 1), ppr("IIY", pi / 4, "t", 2)]

    layers = tp.build_parallel_layers(sequence)

    assert len(layers) == 1
    assert layers[0].operations == tuple(sequence)
    assert_valid_and_equivalent(sequence, layers)


def test_multi_qubit_overlapping_supports_do_not_share_a_layer():
    sequence = [ppr("XZI", pi / 4, "t", 1), ppr("IYI", pi / 4, "t", 2)]

    layers = tp.build_parallel_layers(sequence)

    assert [len(layer.operations) for layer in layers] == [1, 1]
    assert_valid_and_equivalent(sequence, layers)


def test_order_dependency_blocks_illegal_early_placement():
    first = ppr("XI", pi / 4, "first", 0)
    second = ppr("IZ", pi / 4, "second", 1)
    third = ppr("IY", pi / 4, "third", 2)
    sequence = [first, second, third]

    layers = tp.build_parallel_layers(sequence)
    layer_by_operation = {operation.source_gate: layer.index for layer in layers for operation in layer.operations}

    assert tp.pauli_support(first).isdisjoint(tp.pauli_support(third))
    assert not sp.pauli_commutes(second.pauli, third.pauli)
    assert layer_by_operation["third"] > layer_by_operation["second"]
    assert_valid_and_equivalent(sequence, layers)


def test_ppr_objects_and_metadata_are_preserved_exactly_once():
    sequence = [
        ppr("XI", pi / 4, "t", 1),
        ppr("IZ", -pi / 4, "tdg", 2),
        ppr("ZX", pi / 2, "cx", 3),
        ppr("IX", -pi / 2, "cx", 3),
    ]

    layers = tp.build_parallel_layers(sequence)
    flattened = tp.flatten_layers(layers)

    assert Counter(id(operation) for operation in flattened) == Counter(id(operation) for operation in sequence)
    assert Counter((operation.pauli, operation.qiskit_angle, operation.source_gate, operation.source_index) for operation in flattened) == Counter(
        (operation.pauli, operation.qiskit_angle, operation.source_gate, operation.source_index) for operation in sequence
    )
    assert_valid_and_equivalent(sequence, layers)


def test_current_second_pass_output_is_layered_equivalently_with_same_ppr_count():
    original = fp.create_test_circuit()
    _, raw_sequence = fp.expand_circuit_to_raw_pprs(original)
    second_pass_sequence, _ = sp.commute_cliffords_right_step_by_step(raw_sequence)

    layers = tp.build_parallel_layers(second_pass_sequence)
    metrics = tp.layer_metrics(second_pass_sequence, layers)

    assert metrics.ppr_count == len(second_pass_sequence) == 11
    assert sum(metrics.layer_widths) == len(second_pass_sequence)
    assert metrics.parallel_layer_depth < metrics.sequential_depth
    assert metrics.maximum_parallel_width >= 2
    assert_valid_and_equivalent(second_pass_sequence, layers)

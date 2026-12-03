from math import pi

import first_pass_ppr as fp
import second_pass_commutation as sp
import third_pass_parallel_layers as tp


def setup_module():
    assert fp.load_qiskit_support() is not None


def test_current_sample_circuit_pipeline_regression():
    original = fp.create_test_circuit()
    expanded, raw_sequence = fp.expand_circuit_to_raw_pprs(original)

    assert [(ppr.pauli, ppr.qiskit_angle, ppr.source_gate, ppr.source_index) for ppr in raw_sequence] == [
        ("ZI", pi / 2, "h", 0),
        ("XI", pi / 2, "h", 0),
        ("ZI", pi / 2, "h", 0),
        ("ZI", pi / 4, "t", 1),
        ("IZ", pi / 2, "s", 2),
        ("ZX", pi / 2, "cx", 3),
        ("IX", -pi / 2, "cx", 3),
        ("ZI", -pi / 2, "cx", 3),
        ("IZ", -pi / 4, "tdg", 4),
        ("ZI", pi / 2, "z", 5),
        ("ZI", pi / 2, "z", 5),
    ]

    second_pass_sequence, traces = sp.commute_cliffords_right_step_by_step(raw_sequence)
    assert [(ppr.pauli, ppr.qiskit_angle, ppr.source_gate, ppr.source_index) for ppr in second_pass_sequence] == [
        ("XI", pi / 4, "t", 1),
        ("XZ", -pi / 4, "tdg", 4),
        ("ZI", pi / 2, "h", 0),
        ("XI", pi / 2, "h", 0),
        ("ZI", pi / 2, "h", 0),
        ("IZ", pi / 2, "s", 2),
        ("ZX", pi / 2, "cx", 3),
        ("IX", -pi / 2, "cx", 3),
        ("ZI", -pi / 2, "cx", 3),
        ("ZI", pi / 2, "z", 5),
        ("ZI", pi / 2, "z", 5),
    ]
    assert [trace.commutation.branch for trace in traces].count(sp.COMMUTING_SWAP) == 4
    assert [trace.commutation.branch for trace in traces].count(sp.ANTICOMMUTING_PROPAGATION) == 6

    first_pass_equivalent, _ = fp.equivalent_up_to_global_phase(original, expanded)
    second_pass_equivalent, _ = sp._sequence_equivalent(raw_sequence, second_pass_sequence, len(raw_sequence[0].pauli))
    layers = tp.build_parallel_layers(second_pass_sequence)
    tp.validate_layers(second_pass_sequence, layers)
    sequential = fp.circuit_from_pprs(original.num_qubits, second_pass_sequence)
    layered = tp.circuit_from_layers(original.num_qubits, layers)
    third_pass_equivalent, _ = fp.equivalent_up_to_global_phase(sequential, layered)

    assert first_pass_equivalent
    assert second_pass_equivalent
    assert third_pass_equivalent

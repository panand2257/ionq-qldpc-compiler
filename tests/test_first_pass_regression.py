from math import pi

import first_pass_ppr as fp


def test_current_example_first_pass_sequence_is_unchanged():
    assert fp.load_qiskit_support() is not None
    original = fp.create_test_circuit()
    expanded, pprs = fp.expand_circuit_to_raw_pprs(original)

    assert len(pprs) == 11
    assert [ppr.pauli for ppr in pprs] == [
        "ZI",
        "XI",
        "ZI",
        "ZI",
        "IZ",
        "ZX",
        "IX",
        "ZI",
        "IZ",
        "ZI",
        "ZI",
    ]
    assert [ppr.qiskit_angle for ppr in pprs] == [
        pi / 2,
        pi / 2,
        pi / 2,
        pi / 4,
        pi / 2,
        pi / 2,
        -pi / 2,
        -pi / 2,
        -pi / 4,
        pi / 2,
        pi / 2,
    ]
    assert [ppr.source_gate for ppr in pprs] == [
        "h",
        "h",
        "h",
        "t",
        "s",
        "cx",
        "cx",
        "cx",
        "tdg",
        "z",
        "z",
    ]
    assert [ppr.source_index for ppr in pprs] == [0, 0, 0, 1, 2, 3, 3, 3, 4, 5, 5]

    equivalent, _ = fp.equivalent_up_to_global_phase(original, expanded)
    assert equivalent

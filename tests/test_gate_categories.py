from qasmbench_tools import gate_categories as gc


def test_clifford_raw_gates():
    for name in ["h", "s", "cx", "x", "y", "z", "sdg", "id", "cz", "cy", "swap"]:
        info = gc.classify_gate(name)
        assert info.is_clifford_raw, name
        assert info.category == gc.CATEGORY_CLIFFORD_RAW
        assert not info.is_t_gate
        assert not info.is_unsupported_unknown


def test_t_like_gates():
    for name in ["t", "tdg"]:
        info = gc.classify_gate(name)
        assert info.is_t_gate
        assert info.category == gc.CATEGORY_T_GATE
        assert not info.is_clifford_raw


def test_arbitrary_rotation_gates():
    for name in ["rz", "u3", "rx", "ry", "u1", "u2", "u", "p", "cp", "crz", "cu1", "cu3"]:
        info = gc.classify_gate(name)
        assert info.is_parameterized_rotation, name
        assert info.category == gc.CATEGORY_PARAMETERIZED_ROTATION


def test_ccx_is_decomposable_to_clifford_t():
    for name in ["ccx", "cswap", "fredkin"]:
        info = gc.classify_gate(name)
        assert info.is_decomposable_to_clifford_t, name
        assert not info.is_clifford_raw
        assert not info.is_t_gate


def test_measure_is_measurement():
    info = gc.classify_gate("measure")
    assert info.is_measurement
    assert info.category == gc.CATEGORY_MEASUREMENT


def test_reset_is_reset():
    info = gc.classify_gate("reset")
    assert info.is_reset
    assert info.category == gc.CATEGORY_RESET


def test_barrier_is_barrier():
    info = gc.classify_gate("barrier")
    assert info.is_barrier
    assert info.category == gc.CATEGORY_BARRIER


def test_unknown_gate():
    info = gc.classify_gate("some_custom_macro")
    assert info.is_unsupported_unknown
    assert info.category == gc.CATEGORY_UNKNOWN


def test_classical_control_flag_is_independent_of_category():
    info = gc.classify_gate("x", is_classical_control=True)
    assert info.is_classical_control
    assert info.is_clifford_raw
    assert info.category == gc.CATEGORY_CLIFFORD_RAW


def test_compute_directly_clifford_t_compatible_raw():
    clean_hist = {gc.CATEGORY_CLIFFORD_RAW: 3, gc.CATEGORY_T_GATE: 2, gc.CATEGORY_MEASUREMENT: 1}
    assert gc.compute_directly_clifford_t_compatible_raw(
        clean_hist, num_classical_controls=0, num_resets=0, has_mid_circuit_measurements=False
    )

    with_ccx = dict(clean_hist)
    with_ccx[gc.CATEGORY_DECOMPOSABLE_TO_CLIFFORD_T] = 1
    assert not gc.compute_directly_clifford_t_compatible_raw(
        with_ccx, num_classical_controls=0, num_resets=0, has_mid_circuit_measurements=False
    )

    assert not gc.compute_directly_clifford_t_compatible_raw(
        clean_hist, num_classical_controls=0, num_resets=1, has_mid_circuit_measurements=False
    )
    assert not gc.compute_directly_clifford_t_compatible_raw(
        clean_hist, num_classical_controls=0, num_resets=0, has_mid_circuit_measurements=True
    )


def test_compute_clifford_t_compatible_after_simple_decomposition():
    hist = {
        gc.CATEGORY_CLIFFORD_RAW: 3,
        gc.CATEGORY_T_GATE: 2,
        gc.CATEGORY_DECOMPOSABLE_TO_CLIFFORD_T: 1,
        gc.CATEGORY_MEASUREMENT: 1,
    }
    assert gc.compute_clifford_t_compatible_after_simple_decomposition(
        hist, num_classical_controls=0, num_resets=0, has_mid_circuit_measurements=False
    )

    with_rotation = dict(hist)
    with_rotation[gc.CATEGORY_PARAMETERIZED_ROTATION] = 1
    assert not gc.compute_clifford_t_compatible_after_simple_decomposition(
        with_rotation, num_classical_controls=0, num_resets=0, has_mid_circuit_measurements=False
    )

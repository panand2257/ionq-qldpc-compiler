from math import pi

import first_pass_ppr as fp
import third_pass_parallel_layers as tp
from visualization.layer_mpl_drawer import build_layer_drawing_spec, draw_layers_mpl, save_layers_mpl


def ppr(pauli: str, qiskit_angle: float, source: str = "test", source_index: int = 0) -> fp.PPR:
    return fp.PPR(pauli, qiskit_angle, source, source_index)


def layer(index: int, *operations: fp.PPR) -> tp.PPRLayer:
    return tp.PPRLayer(index=index, operations=tuple(operations))


def test_single_qubit_ppr_has_one_active_factor_on_stable_wire():
    spec = build_layer_drawing_spec([layer(0, ppr("XI", pi / 4, "t", 1))], num_qubits=2)

    operation = spec.layers[0].operations[0]

    assert spec.visible_qubits == (0, 1)
    assert operation.angle_text == "π/8"
    assert operation.operation_type == "T_LIKE"
    assert operation.active_qubits == (0,)
    assert operation.span_qubits == (0,)
    assert operation.factors[0].qubit == 0
    assert operation.factors[0].letter == "X"
    assert operation.factors[0].active
    assert operation.factors[0].y > 0


def test_multi_qubit_ppr_groups_active_participants():
    spec = build_layer_drawing_spec([layer(0, ppr("XZI", pi / 4, "t", 1))], num_qubits=3)

    operation = spec.layers[0].operations[0]

    assert operation.active_qubits == (0, 1)
    assert operation.span_qubits == (0, 1)
    assert [(factor.qubit, factor.letter, factor.active) for factor in operation.factors] == [
        (0, "X", True),
        (1, "Z", True),
    ]


def test_nonconsecutive_participation_includes_identity_span_factor():
    spec = build_layer_drawing_spec([layer(0, ppr("XIZI", -pi / 4, "tdg", 3))], num_qubits=4)

    operation = spec.layers[0].operations[0]

    assert operation.angle_text == "−π/8"
    assert operation.active_qubits == (0, 2)
    assert operation.span_qubits == (0, 1, 2)
    assert [(factor.qubit, factor.letter, factor.active) for factor in operation.factors] == [
        (0, "X", True),
        (1, "I", False),
        (2, "Z", True),
    ]


def test_multiple_compatible_operations_share_layer_with_distinct_x_offsets():
    spec = build_layer_drawing_spec(
        [layer(0, ppr("XII", pi / 4, "t", 0), ppr("IYI", pi / 2, "s", 1), ppr("IIZ", -pi / 4, "tdg", 2))],
        num_qubits=3,
    )

    operations = spec.layers[0].operations

    assert [operation.uid for operation in operations] == ["A", "B", "C"]
    assert len({operation.x for operation in operations}) == 3
    assert [operation.visible_active_qubits for operation in operations] == [(0,), (1,), (2,)]


def test_idle_qubits_have_no_operation_factor():
    spec = build_layer_drawing_spec([layer(0, ppr("XIII", pi / 4, "t", 0))], num_qubits=4)

    operation = spec.layers[0].operations[0]

    assert operation.active_qubits == (0,)
    assert [factor.qubit for factor in operation.factors] == [0]
    assert set(spec.visible_qubits) - {factor.qubit for factor in operation.factors} == {1, 2, 3}


def test_large_qubit_count_tracks_visible_and_omitted_qubits():
    wide_pauli = fp.pauli_word(100, {2: "X", 99: "Z"})

    spec = build_layer_drawing_spec([layer(0, ppr(wide_pauli, pi / 4, "large", 0))], num_qubits=100, max_qubits=8)

    operation = spec.layers[0].operations[0]

    assert spec.visible_qubits == tuple(range(8))
    assert spec.omitted_qubits == 92
    assert operation.visible_active_qubits == (2,)
    assert operation.omitted_active_qubits == (99,)
    assert operation.span_qubits == tuple(range(2, 8))


def test_deep_circuit_layer_limit_tracks_omitted_layers():
    layers = [layer(index, ppr("X", pi / 4, "t", index)) for index in range(12)]

    spec = build_layer_drawing_spec(layers, num_qubits=1, max_layers=5)

    assert [draw_layer.index for draw_layer in spec.layers] == [0, 1, 2, 3, 4]
    assert spec.omitted_layers == 7


def test_operation_limit_tracks_omitted_operations_in_wide_layer():
    operations = tuple(ppr("I" * index + "X" + "I" * (5 - index), pi / 4, "t", index) for index in range(6))

    spec = build_layer_drawing_spec([layer(0, *operations)], num_qubits=6, max_operations_per_layer=3)

    assert len(spec.layers[0].operations) == 3
    assert spec.layers[0].omitted_operations == 3


def test_drawing_spec_is_deterministic_across_repeated_builds():
    layers = [
        layer(0, ppr("XZI", pi / 4, "t", 0), ppr("IIY", pi / 2, "s", 1)),
        layer(1, ppr("IXZ", -pi / 4, "tdg", 2)),
    ]

    first = build_layer_drawing_spec(layers, num_qubits=3)
    second = build_layer_drawing_spec(layers, num_qubits=3)

    assert first == second


def test_draw_layers_mpl_returns_figure_with_expected_labels():
    fig = draw_layers_mpl([layer(0, ppr("XZ", -pi / 4, "tdg", 0))], num_qubits=2, title="Example")

    ax = fig.axes[0]
    text_values = [text.get_text() for text in ax.texts]

    assert "Example" == ax.get_title()
    assert "q0" in text_values
    assert "q1" in text_values
    assert "L0" in text_values
    assert "X" in text_values
    assert "Z" in text_values
    assert "−π/8" in text_values


def test_save_layers_mpl_writes_png_file(tmp_path):
    path = tmp_path / "layers.png"

    save_layers_mpl(path, [layer(0, ppr("X", pi / 4, "t", 1))], num_qubits=1)

    assert path.exists()
    assert path.stat().st_size > 0


def test_four_operations_in_layer_column_background_contains_all_operation_circles():
    # Four disjoint single-qubit operations pack into one layer.  With the
    # default max_operations_per_layer=4 and operation_spacing=0.36 the
    # rightmost offset is ±0.54 and the circle radius is 0.16, so the circle
    # edge reaches 0.70 from the layer centre.  The column background
    # rectangle must be at least that wide on each side.
    operations = tuple(
        ppr("I" * i + "X" + "I" * (3 - i), pi / 4, "t", i)
        for i in range(4)
    )
    spec = build_layer_drawing_spec([layer(0, *operations)], num_qubits=4)
    assert len(spec.layers[0].operations) == 4

    fig = draw_layers_mpl([layer(0, *operations)], num_qubits=4)
    ax = fig.axes[0]

    # Layer background rectangles are the only patches rendered at zorder=0.
    bg_rects = [p for p in ax.patches if p.get_zorder() == 0]
    assert len(bg_rects) == 1
    rect_left = bg_rects[0].get_x()
    rect_right = rect_left + bg_rects[0].get_width()

    circle_radius = 0.16
    for draw_op in spec.layers[0].operations:
        assert draw_op.x - circle_radius >= rect_left - 0.01, (
            f"Operation at x={draw_op.x:.3f} left circle edge {draw_op.x - circle_radius:.3f} "
            f"overflows column background left edge {rect_left:.3f}"
        )
        assert draw_op.x + circle_radius <= rect_right + 0.01, (
            f"Operation at x={draw_op.x:.3f} right circle edge {draw_op.x + circle_radius:.3f} "
            f"overflows column background right edge {rect_right:.3f}"
        )


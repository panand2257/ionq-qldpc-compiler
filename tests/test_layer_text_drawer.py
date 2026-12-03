from math import pi

import first_pass_ppr as fp
import third_pass_parallel_layers as tp
from visualization.layer_text_drawer import draw_layers_text, format_angle, save_layers_text


def ppr(pauli: str, qiskit_angle: float, source: str = "test", source_index: int = 0) -> fp.PPR:
    return fp.PPR(pauli, qiskit_angle, source, source_index)


def layer(index: int, *operations: fp.PPR) -> tp.PPRLayer:
    return tp.PPRLayer(index=index, operations=tuple(operations))


def wire_line(output: str, qubit: int) -> str:
    prefix = f"  q{qubit}"
    return next(line for line in output.splitlines() if line.startswith(prefix))


def test_format_angle_supports_unicode_and_ascii_symbolic_values():
    assert format_angle(pi / 8) == "π/8"
    assert format_angle(-pi / 8) == "−π/8"
    assert format_angle(pi / 4, unicode=False) == "pi/4"
    assert format_angle(-pi / 4, unicode=False) == "-pi/4"
    assert format_angle(0.137, unicode=False) == "0.137"


def test_single_qubit_operations_render_on_separate_wires():
    output = draw_layers_text(
        [layer(0, ppr("XI", pi / 4, "t", 1), ppr("IX", pi / 2, "s", 2))],
        num_qubits=2,
    )

    assert "Layer 0:" in output
    assert "A = P_XI(π/8) [T_LIKE]" in output
    assert "B = P_IX(π/4) [CLIFFORD]" in output
    assert "X_π/8" in wire_line(output, 0)
    assert "X_π/4" in wire_line(output, 1)
    assert "----" in wire_line(output, 0)
    assert "----" in wire_line(output, 1)


def test_one_multi_qubit_ppr_shows_shared_operation_id_and_angle_once_on_wires():
    output = draw_layers_text(
        [layer(0, ppr("IIZZ", -pi / 4, "tdg", 1))],
        num_qubits=4,
    )

    assert "A = P_IIZZ(−π/8) [T_LIKE]" in output
    assert "|Z|" not in wire_line(output, 0)
    assert "|Z|" not in wire_line(output, 1)
    assert "|Z|" in wire_line(output, 2)
    assert "|Z|_−π/8" in wire_line(output, 3)
    wire_text = "\n".join(line for line in output.splitlines() if line.startswith("  q"))
    assert wire_text.count("−π/8") == 1


def test_mixed_layer_uses_distinct_operation_ids_without_combining_words():
    output = draw_layers_text(
        [
            layer(
                1,
                ppr("XIII", pi / 4, "t", 1),
                ppr("IXII", pi / 2, "s", 2),
                ppr("IIZZ", -pi / 4, "tdg", 3),
            )
        ],
        num_qubits=4,
    )

    assert "A = P_XIII(π/8)" in output
    assert "B = P_IXII(π/4)" in output
    assert "C = P_IIZZ(−π/8)" in output
    assert "P_XXZZ" not in output
    assert "X_π/8" in wire_line(output, 0)
    assert "X_π/4" in wire_line(output, 1)
    assert "|Z|" in wire_line(output, 2)
    assert "|Z|_−π/8" in wire_line(output, 3)


def test_nonconsecutive_multi_qubit_ppr_groups_span_identities_by_default():
    output = draw_layers_text(
        [layer(0, ppr("XIZI", pi / 4, "t", 1))],
        num_qubits=4,
    )

    assert "|X|" in wire_line(output, 0)
    assert "|I|" in wire_line(output, 1)
    assert "|Z|_π/8" in wire_line(output, 2)
    assert "----" in wire_line(output, 3)


def test_show_identities_can_render_identity_factors_outside_active_span():
    output = draw_layers_text(
        [layer(0, ppr("XIZI", pi / 4, "t", 1))],
        num_qubits=4,
        show_identities=True,
    )

    assert "|X|" in wire_line(output, 0)
    assert "|I|" in wire_line(output, 1)
    assert "|Z|_π/8" in wire_line(output, 2)
    assert "|I|" in wire_line(output, 3)


def test_sparse_large_circuit_generation_uses_truncation_message():
    pauli = fp.pauli_word(10_000, {2: "X", 9_999: "Z"})
    output = draw_layers_text(
        [layer(0, ppr(pauli, pi / 4, "large", 1))],
        num_qubits=10_000,
        max_qubits=8,
    )

    assert "Layer 0" in output
    assert "|X|_π/8" in wire_line(output, 2)
    assert "... 9992 additional qubits omitted ..." in output


def test_layer_slicing_and_max_layers_report_omissions():
    layers = [
        layer(0, ppr("X", pi / 4, "t", 0)),
        layer(1, ppr("Y", pi / 4, "t", 1)),
        layer(2, ppr("Z", pi / 4, "t", 2)),
        layer(3, ppr("X", pi / 4, "t", 3)),
    ]

    sliced = draw_layers_text(layers, num_qubits=1, layer_start=1, layer_end=3)
    limited = draw_layers_text(layers, num_qubits=1, max_layers=2)

    assert "Layer 0" not in sliced
    assert "Layer 1" in sliced
    assert "Layer 2" in sliced
    assert "Layer 3" not in sliced
    assert "... 2 additional layers omitted ..." in sliced
    assert "Layer 0" in limited
    assert "Layer 1" in limited
    assert "Layer 2" not in limited
    assert "... 2 additional layers omitted ..." in limited


def test_ascii_mode_contains_only_ascii_characters():
    output = draw_layers_text(
        [layer(0, ppr("XZ", -pi / 4, "tdg", 1))],
        num_qubits=2,
        unicode=False,
        compact=True,
    )

    assert all(ord(character) < 128 for character in output)
    assert "pi/8" in output
    assert "-pi/8" in output
    assert "--" in output


def test_legacy_style_preserves_previous_wire_token_layout():
    output = draw_layers_text(
        [layer(0, ppr("XZ", -pi / 4, "tdg", 1))],
        num_qubits=2,
        unicode=False,
        style="legacy",
    )

    assert "Layer 0" in output
    assert "A:X" in wire_line(output, 0)
    assert "A:Z [-pi/8]" in wire_line(output, 1)


def test_wide_layer_is_chunked_into_operation_column_groups():
    operations = tuple(
        ppr("I" * index + "X" + "I" * (5 - index), pi / 4, "t", index)
        for index in range(6)
    )

    output = draw_layers_text(
        [layer(0, *operations)],
        num_qubits=6,
        unicode=False,
        max_operation_columns=3,
        compact=True,
    )

    assert "columns 1-3 of 6" in output
    assert "columns 4-6 of 6" in output
    assert output.count("X_pi/8") == 6


def test_deep_circuit_uses_layer_limit_without_one_wide_diagram():
    layers = [layer(index, ppr("X", pi / 4, "t", index)) for index in range(12)]

    output = draw_layers_text(layers, num_qubits=1, max_layers=4, unicode=False, compact=True)

    assert "Layer 0:" in output
    assert "Layer 3:" in output
    assert "Layer 4:" not in output
    assert "... 8 additional layers omitted ..." in output


def test_grouped_renderer_output_is_deterministic_across_repeated_runs():
    layers = [
        layer(0, ppr("XZI", pi / 4, "t", 0), ppr("IIY", pi / 2, "s", 1)),
        layer(1, ppr("IXZ", -pi / 4, "tdg", 2)),
    ]

    first = draw_layers_text(layers, num_qubits=3, unicode=False)
    second = draw_layers_text(layers, num_qubits=3, unicode=False)

    assert first == second


def test_save_layers_text_writes_txt_file(tmp_path):
    path = tmp_path / "layers.txt"
    save_layers_text(path, [layer(0, ppr("X", pi / 4, "t", 1))], num_qubits=1, unicode=False)

    assert path.read_text(encoding="utf-8").startswith("Layer 0:")

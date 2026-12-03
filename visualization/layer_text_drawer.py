from __future__ import annotations

from dataclasses import dataclass
from math import isclose, pi
from pathlib import Path
from typing import Sequence

import first_pass_ppr as fp


@dataclass(frozen=True)
class DisplayOperation:
    operation_index: int
    pauli_label: str
    angle_text: str
    active_qubits: tuple[int, ...]
    pauli_by_qubit: tuple[tuple[int, str], ...]
    operation_type: str
    uid: str | None = None


def format_angle(angle: float, *, unicode: bool = True, atol: float = 1e-10) -> str:
    """Format an angle value without changing angle conventions."""
    if isclose(angle, 0.0, abs_tol=atol):
        return "0"

    ratio = angle / pi
    for denominator in (1, 2, 4, 8, 16):
        numerator = round(ratio * denominator)
        if isclose(ratio, numerator / denominator, abs_tol=atol):
            return _format_pi_fraction(numerator, denominator, unicode=unicode)

    text = f"{angle:.12g}"
    return text.replace("-", "−") if unicode else text


def draw_layers_text(
    layers: Sequence[object],
    *,
    num_qubits: int,
    show_identities: bool = False,
    show_operation_ids: bool = False,
    unicode: bool = True,
    layer_start: int | None = None,
    layer_end: int | None = None,
    max_layers: int | None = None,
    max_qubits: int | None = None,
    compact: bool = False,
    max_operation_columns: int | None = 4,
    style: str = "grouped",
) -> str:
    """Return a layer-centric wire view for already scheduled PPR layers.

    The repository stores Qiskit half-angle values on ``PPR.qiskit_angle``.
    This drawer displays Litinski-style angles, ``qiskit_angle / 2``, matching
    the existing Qiskit PPR box labels produced by ``first_pass_ppr.append_ppr``.
    """
    if num_qubits < 0:
        raise ValueError("num_qubits must be non-negative.")
    if max_layers is not None and max_layers < 0:
        raise ValueError("max_layers must be non-negative.")
    if max_qubits is not None and max_qubits < 0:
        raise ValueError("max_qubits must be non-negative.")
    if max_operation_columns is not None and max_operation_columns <= 0:
        raise ValueError("max_operation_columns must be positive when provided.")
    if style not in {"grouped", "legacy"}:
        raise ValueError("style must be 'grouped' or 'legacy'.")

    all_layers = list(layers)
    start = 0 if layer_start is None else layer_start
    end = len(all_layers) if layer_end is None else layer_end
    if start < 0 or end < start:
        raise ValueError("Expected 0 <= layer_start <= layer_end.")

    selected_layers = all_layers[start:end]
    if max_layers is not None:
        selected_layers = selected_layers[:max_layers]
    omitted_layers = len(all_layers) - len(selected_layers)

    visible_qubits = num_qubits if max_qubits is None else min(num_qubits, max_qubits)
    omitted_qubits = num_qubits - visible_qubits

    lines: list[str] = []
    for rendered_index, layer in enumerate(selected_layers):
        if rendered_index:
            lines.append("")
        lines.extend(
            _draw_layer(
                layer,
                visible_qubits=visible_qubits,
                omitted_qubits=omitted_qubits,
                show_identities=show_identities,
                show_operation_ids=show_operation_ids,
                unicode=unicode,
                compact=compact,
                max_operation_columns=max_operation_columns,
                style=style,
            )
        )

    if omitted_layers:
        if lines:
            lines.append("")
        lines.append(f"... {omitted_layers} additional layers omitted ...")
    if not lines:
        return "(no layers)"
    return "\n".join(lines)


def print_layers_text(layers: Sequence[object], *, num_qubits: int, **options: object) -> None:
    print(draw_layers_text(layers, num_qubits=num_qubits, **options))


def save_layers_text(
    path: str | Path,
    layers: Sequence[object],
    *,
    num_qubits: int,
    **options: object,
) -> None:
    target = Path(path)
    target.write_text(draw_layers_text(layers, num_qubits=num_qubits, **options) + "\n", encoding="utf-8")


def draw_layers_markdown(
    layers: Sequence[object],
    *,
    num_qubits: int,
    **options: object,
) -> str:
    text = draw_layers_text(layers, num_qubits=num_qubits, unicode=False, **options)
    return "```text\n" + text + "\n```"


def _draw_layer(
    layer: object,
    *,
    visible_qubits: int,
    omitted_qubits: int,
    show_identities: bool,
    show_operation_ids: bool,
    unicode: bool,
    compact: bool,
    max_operation_columns: int | None,
    style: str,
) -> list[str]:
    layer_index = getattr(layer, "index")
    operations = tuple(getattr(layer, "operations"))
    display_operations = tuple(_display_operation(index, operation, unicode=unicode) for index, operation in enumerate(operations))

    if style == "legacy":
        return _draw_layer_legacy(
            layer_index=layer_index,
            display_operations=display_operations,
            visible_qubits=visible_qubits,
            omitted_qubits=omitted_qubits,
            show_identities=show_identities,
            show_operation_ids=show_operation_ids,
            unicode=unicode,
            compact=compact,
        )

    return _draw_layer_grouped(
        layer_index=layer_index,
        display_operations=display_operations,
        visible_qubits=visible_qubits,
        omitted_qubits=omitted_qubits,
        show_identities=show_identities,
        unicode=unicode,
        compact=compact,
        max_operation_columns=max_operation_columns,
    )


def _draw_layer_legacy(
    *,
    layer_index: int,
    display_operations: Sequence[DisplayOperation],
    visible_qubits: int,
    omitted_qubits: int,
    show_identities: bool,
    show_operation_ids: bool,
    unicode: bool,
    compact: bool,
) -> list[str]:
    wire = "──" if unicode else "--"
    lines = [f"Layer {layer_index}"]
    if not compact:
        for display_operation in display_operations:
            lines.append(
                f"  {display_operation.uid} = P_{display_operation.pauli_label}"
                f"({display_operation.angle_text}) [{display_operation.operation_type}]"
            )
        if display_operations:
            lines.append("")

    by_qubit = _tokens_by_qubit(display_operations, show_identities=show_identities, show_operation_ids=show_operation_ids, compact=compact)
    qubit_label_width = max(2, len(f"q{max(visible_qubits - 1, 0)}"))
    for qubit in range(visible_qubits):
        tokens = by_qubit.get(qubit, ())
        rendered_tokens = "  ".join(tokens)
        suffix = f" {rendered_tokens}" if rendered_tokens else ""
        lines.append(f"  q{qubit:<{qubit_label_width - 1}} {wire}{suffix}")

    if omitted_qubits:
        lines.append(f"  ... {omitted_qubits} additional qubits omitted ...")
    return lines


def _draw_layer_grouped(
    *,
    layer_index: int,
    display_operations: Sequence[DisplayOperation],
    visible_qubits: int,
    omitted_qubits: int,
    show_identities: bool,
    unicode: bool,
    compact: bool,
    max_operation_columns: int | None,
) -> list[str]:
    wire = "──" if unicode else "--"
    idle_token = "----"
    lines = [f"Layer {layer_index}:"]
    if not compact:
        for display_operation in display_operations:
            lines.append(
                f"  {display_operation.uid} = P_{display_operation.pauli_label}"
                f"({display_operation.angle_text}) [{display_operation.operation_type}]"
            )
        if display_operations:
            lines.append("")

    qubit_label_width = max(2, len(f"q{max(visible_qubits - 1, 0)}"))
    chunks = _operation_chunks(display_operations, max_operation_columns)
    for chunk_index, chunk in enumerate(chunks):
        if chunk_index:
            lines.append("")
        if len(chunks) > 1:
            start = chunk_index * (max_operation_columns or len(display_operations)) + 1
            end = start + len(chunk) - 1
            lines.append(f"  columns {start}-{end} of {len(display_operations)}")

        column_widths = _column_widths(chunk, visible_qubits=visible_qubits, show_identities=show_identities, idle_token=idle_token)
        header_tokens = [
            (operation.uid or _operation_label(operation.operation_index)).center(column_widths[index])
            for index, operation in enumerate(chunk)
        ]
        lines.append(f"  {'op':<{qubit_label_width}} {' ' * len(wire)} {'  '.join(header_tokens)}".rstrip())

        for qubit in range(visible_qubits):
            row_tokens = [
                _grouped_wire_token(
                    operation,
                    qubit=qubit,
                    visible_qubits=visible_qubits,
                    show_identities=show_identities,
                    idle_token=idle_token,
                ).ljust(column_widths[index])
                for index, operation in enumerate(chunk)
            ]
            lines.append(f"  q{qubit:<{qubit_label_width - 1}} {wire} {'  '.join(row_tokens)}".rstrip())

    if not display_operations:
        for qubit in range(visible_qubits):
            lines.append(f"  q{qubit:<{qubit_label_width - 1}} {wire}")

    if omitted_qubits:
        lines.append(f"  ... {omitted_qubits} additional qubits omitted ...")
    return lines


def _operation_chunks(
    display_operations: Sequence[DisplayOperation],
    max_operation_columns: int | None,
) -> list[tuple[DisplayOperation, ...]]:
    operations = tuple(display_operations)
    if not operations:
        return []
    if max_operation_columns is None:
        return [operations]
    return [operations[index : index + max_operation_columns] for index in range(0, len(operations), max_operation_columns)]


def _column_widths(
    display_operations: Sequence[DisplayOperation],
    *,
    visible_qubits: int,
    show_identities: bool,
    idle_token: str,
) -> list[int]:
    widths: list[int] = []
    for operation in display_operations:
        tokens = [
            _grouped_wire_token(
                operation,
                qubit=qubit,
                visible_qubits=visible_qubits,
                show_identities=show_identities,
                idle_token=idle_token,
            )
            for qubit in range(visible_qubits)
        ]
        widths.append(max(len(operation.uid or ""), *(len(token) for token in tokens)))
    return widths


def _grouped_wire_token(
    operation: DisplayOperation,
    *,
    qubit: int,
    visible_qubits: int,
    show_identities: bool,
    idle_token: str,
) -> str:
    if qubit >= len(operation.pauli_label):
        return idle_token

    participating = _participating_qubits(operation, show_identities=show_identities)
    if qubit not in participating:
        return idle_token

    letter = operation.pauli_label[qubit]
    angle = f"_{operation.angle_text}" if qubit == _angle_qubit(operation, visible_qubits=visible_qubits) else ""
    if len(operation.active_qubits) > 1:
        return f"|{letter}|{angle}"
    return f"{letter}{angle}"


def _participating_qubits(operation: DisplayOperation, *, show_identities: bool) -> frozenset[int]:
    if show_identities:
        return frozenset(range(len(operation.pauli_label)))
    if len(operation.active_qubits) <= 1:
        return frozenset(operation.active_qubits)
    first = min(operation.active_qubits)
    last = max(operation.active_qubits)
    return frozenset(range(first, last + 1))


def _angle_qubit(operation: DisplayOperation, *, visible_qubits: int) -> int | None:
    visible_active = tuple(qubit for qubit in operation.active_qubits if qubit < visible_qubits)
    if visible_active:
        return visible_active[-1]
    return None


def _display_operation(operation_index: int, operation: fp.PPR, *, unicode: bool) -> DisplayOperation:
    active = tuple(index for index, letter in enumerate(operation.pauli) if letter != "I")
    pauli_by_qubit = tuple((index, operation.pauli[index]) for index in active)
    return DisplayOperation(
        operation_index=operation_index,
        pauli_label=operation.pauli,
        angle_text=format_angle(fp.litinski_angle(operation.qiskit_angle), unicode=unicode),
        active_qubits=active,
        pauli_by_qubit=pauli_by_qubit,
        operation_type=_operation_type(operation),
        uid=_operation_label(operation_index),
    )


def _tokens_by_qubit(
    display_operations: Sequence[DisplayOperation],
    *,
    show_identities: bool,
    show_operation_ids: bool,
    compact: bool,
) -> dict[int, tuple[str, ...]]:
    tokens: dict[int, list[str]] = {}
    for operation in display_operations:
        qubits = range(len(operation.pauli_label)) if show_identities else operation.active_qubits
        last_active_qubit = operation.active_qubits[-1] if operation.active_qubits else None
        for qubit in qubits:
            letter = operation.pauli_label[qubit]
            if letter == "I" and not show_identities:
                continue
            token = _wire_token(
                operation,
                qubit=qubit,
                letter=letter,
                show_operation_ids=show_operation_ids,
                compact=compact,
                show_angle=qubit == last_active_qubit,
            )
            tokens.setdefault(qubit, []).append(token)
    return {qubit: tuple(qubit_tokens) for qubit, qubit_tokens in tokens.items()}


def _wire_token(
    operation: DisplayOperation,
    *,
    qubit: int,
    letter: str,
    show_operation_ids: bool,
    compact: bool,
    show_angle: bool,
) -> str:
    needs_id = show_operation_ids or not compact or len(operation.active_qubits) > 1
    prefix = f"{operation.uid}:" if needs_id else ""
    angle = f" [{operation.angle_text}]" if show_angle and not compact else f"[{operation.angle_text}]" if show_angle else ""
    return f"{prefix}{letter}{angle}"


def _operation_type(operation: fp.PPR) -> str:
    classification = fp.angle_classification(operation.qiskit_angle)
    if classification == "T-like non-Clifford PPR":
        return "T_LIKE"
    if classification == "Clifford quarter-turn PPR":
        return "CLIFFORD"
    if classification == "Pauli rotation":
        return "PAULI"
    return "ARBITRARY"


def _operation_label(index: int) -> str:
    if index < 0:
        raise ValueError("Operation index must be non-negative.")
    label = ""
    value = index
    while True:
        value, remainder = divmod(value, 26)
        label = chr(ord("A") + remainder) + label
        if value == 0:
            return label
        value -= 1


def _format_pi_fraction(numerator: int, denominator: int, *, unicode: bool) -> str:
    minus = "−" if unicode else "-"
    pi_text = "π" if unicode else "pi"
    sign = minus if numerator < 0 else ""
    numerator = abs(numerator)

    if numerator == 0:
        return "0"
    if denominator == 1:
        return f"{sign}{pi_text}" if numerator == 1 else f"{sign}{numerator}{pi_text}"
    prefix = "" if numerator == 1 else str(numerator)
    return f"{sign}{prefix}{pi_text}/{denominator}"

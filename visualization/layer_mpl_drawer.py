from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

import first_pass_ppr as fp
from visualization.layer_text_drawer import format_angle


_PAULI_COLORS = {
    "X": "#4C78A8",
    "Y": "#E45756",
    "Z": "#54A24B",
}
_TYPE_COLORS = {
    "T_LIKE": "#F4D35E",
    "CLIFFORD": "#EEF2F7",
    "PAULI": "#E8F5E9",
    "ARBITRARY": "#F3E8FF",
}


@dataclass(frozen=True)
class DrawFactor:
    qubit: int
    letter: str
    active: bool
    x: float
    y: float


@dataclass(frozen=True)
class DrawOperation:
    uid: str
    layer_index: int
    operation_index: int
    x: float
    pauli_label: str
    angle_text: str
    operation_type: str
    source_gate: str
    source_index: int
    active_qubits: tuple[int, ...]
    span_qubits: tuple[int, ...]
    visible_active_qubits: tuple[int, ...]
    factors: tuple[DrawFactor, ...]
    omitted_active_qubits: tuple[int, ...]


@dataclass(frozen=True)
class DrawLayer:
    index: int
    x: float
    operations: tuple[DrawOperation, ...]
    omitted_operations: int
    hidden_operations_on_omitted_qubits: int


@dataclass(frozen=True)
class LayerDrawingSpec:
    num_qubits: int
    visible_qubits: tuple[int, ...]
    omitted_qubits: int
    layers: tuple[DrawLayer, ...]
    omitted_layers: int
    layer_start: int
    layer_end: int
    max_operations_per_layer: int | None
    x_min: float
    x_max: float
    y_min: float
    y_max: float


def build_layer_drawing_spec(
    layers: Sequence[object],
    *,
    num_qubits: int,
    layer_start: int | None = None,
    layer_end: int | None = None,
    max_layers: int | None = None,
    max_qubits: int | None = None,
    max_operations_per_layer: int | None = 4,
    layer_spacing: float = 1.6,
    operation_spacing: float = 0.36,
) -> LayerDrawingSpec:
    """Build a deterministic drawing spec for already scheduled PPR layers."""
    if num_qubits < 0:
        raise ValueError("num_qubits must be non-negative.")
    if max_layers is not None and max_layers < 0:
        raise ValueError("max_layers must be non-negative.")
    if max_qubits is not None and max_qubits < 0:
        raise ValueError("max_qubits must be non-negative.")
    if max_operations_per_layer is not None and max_operations_per_layer <= 0:
        raise ValueError("max_operations_per_layer must be positive when provided.")
    if layer_spacing <= 0:
        raise ValueError("layer_spacing must be positive.")
    if operation_spacing <= 0:
        raise ValueError("operation_spacing must be positive.")

    all_layers = tuple(layers)
    start = 0 if layer_start is None else layer_start
    end = len(all_layers) if layer_end is None else layer_end
    if start < 0 or end < start:
        raise ValueError("Expected 0 <= layer_start <= layer_end.")

    selected = all_layers[start:end]
    if max_layers is not None:
        selected = selected[:max_layers]
    omitted_layers = len(all_layers[start:end]) - len(selected)

    visible_count = num_qubits if max_qubits is None else min(num_qubits, max_qubits)
    visible_qubits = tuple(range(visible_count))
    omitted_qubits = num_qubits - visible_count

    y_by_qubit = {
        qubit: float(visible_count - 1 - visible_position)
        for visible_position, qubit in enumerate(visible_qubits)
    }

    draw_layers: list[DrawLayer] = []
    max_x = 0.0
    for rendered_layer_position, layer in enumerate(selected):
        layer_index = int(getattr(layer, "index"))
        operations = tuple(getattr(layer, "operations"))
        visible_operation_records = [
            (operation_index, operation)
            for operation_index, operation in enumerate(operations)
            if _active_qubits(operation) and any(qubit in y_by_qubit for qubit in _active_qubits(operation))
        ]
        hidden_operations_on_omitted_qubits = len(operations) - len(visible_operation_records)
        if max_operations_per_layer is None:
            shown_records = visible_operation_records
            omitted_operations = 0
        else:
            shown_records = visible_operation_records[:max_operations_per_layer]
            omitted_operations = len(visible_operation_records) - len(shown_records)

        layer_x = float(rendered_layer_position) * layer_spacing
        centered_offsets = _centered_offsets(len(shown_records), operation_spacing)
        draw_operations: list[DrawOperation] = []
        for shown_position, ((operation_index, operation), offset) in enumerate(zip(shown_records, centered_offsets)):
            x = layer_x + offset
            draw_operation = _build_draw_operation(
                operation,
                uid=_operation_label(shown_position),
                layer_index=layer_index,
                operation_index=operation_index,
                x=x,
                y_by_qubit=y_by_qubit,
            )
            draw_operations.append(draw_operation)
            max_x = max(max_x, x)

        draw_layers.append(
            DrawLayer(
                index=layer_index,
                x=layer_x,
                operations=tuple(draw_operations),
                omitted_operations=omitted_operations,
                hidden_operations_on_omitted_qubits=hidden_operations_on_omitted_qubits,
            )
        )
        max_x = max(max_x, layer_x)

    y_min = -0.8
    y_max = max(float(visible_count - 1), 0.0) + 1.0
    x_min = -0.75
    x_max = max_x + 0.9
    return LayerDrawingSpec(
        num_qubits=num_qubits,
        visible_qubits=visible_qubits,
        omitted_qubits=omitted_qubits,
        layers=tuple(draw_layers),
        omitted_layers=omitted_layers,
        layer_start=start,
        layer_end=end,
        max_operations_per_layer=max_operations_per_layer,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )


def draw_layers_mpl(
    layers: Sequence[object],
    *,
    num_qubits: int,
    path: str | Path | None = None,
    title: str | None = "PPR Layer View",
    layer_start: int | None = None,
    layer_end: int | None = None,
    max_layers: int | None = None,
    max_qubits: int | None = None,
    max_operations_per_layer: int | None = 4,
    figsize: tuple[float, float] | None = None,
    dpi: int = 150,
) -> Figure:
    """Draw scheduled PPR layers as a compact Matplotlib circuit view."""
    spec = build_layer_drawing_spec(
        layers,
        num_qubits=num_qubits,
        layer_start=layer_start,
        layer_end=layer_end,
        max_layers=max_layers,
        max_qubits=max_qubits,
        max_operations_per_layer=max_operations_per_layer,
    )
    if figsize is None:
        figsize = _figure_size(spec)

    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    _draw_spec(ax, spec, title=title)
    fig.tight_layout()

    if path is not None:
        target = Path(path)
        if target.parent != Path("."):
            target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
    return fig


def save_layers_mpl(path: str | Path, layers: Sequence[object], *, num_qubits: int, **options: object) -> None:
    draw_layers_mpl(layers, num_qubits=num_qubits, path=path, **options)


def _draw_spec(ax, spec: LayerDrawingSpec, *, title: str | None) -> None:
    visible_count = len(spec.visible_qubits)
    for layer in spec.layers:
        # Column half-width: wide enough to contain every operation circle
        # (radius 0.16) with a small visual margin, but never narrower than
        # the single-operation default of 0.58.
        if layer.operations:
            max_offset = max(abs(op.x - layer.x) for op in layer.operations)
        else:
            max_offset = 0.0
        col_hw = max(0.58, max_offset + 0.22)
        ax.add_patch(
            Rectangle(
                (layer.x - col_hw, spec.y_min + 0.08),
                2 * col_hw,
                spec.y_max - spec.y_min - 0.16,
                facecolor="#F8FAFC",
                edgecolor="#E2E8F0",
                linewidth=0.8,
                zorder=0,
            )
        )
        ax.text(layer.x, spec.y_max - 0.2, f"L{layer.index}", ha="center", va="top", fontsize=9, color="#334155")

    x_wire_min = spec.x_min + 0.25
    x_wire_max = spec.x_max - 0.2
    for visible_position, qubit in enumerate(spec.visible_qubits):
        y = float(visible_count - 1 - visible_position)
        ax.add_line(Line2D([x_wire_min, x_wire_max], [y, y], color="#CBD5E1", linewidth=1.25, zorder=1))
        ax.text(spec.x_min + 0.05, y, f"q{qubit}", ha="right", va="center", fontsize=9, color="#334155")

    for layer in spec.layers:
        for operation in layer.operations:
            _render_operation(ax, operation)
        if layer.omitted_operations or layer.hidden_operations_on_omitted_qubits:
            parts = []
            if layer.omitted_operations:
                parts.append(f"+{layer.omitted_operations} ops")
            if layer.hidden_operations_on_omitted_qubits:
                parts.append(f"+{layer.hidden_operations_on_omitted_qubits} off-view")
            ax.text(layer.x, spec.y_min + 0.35, ", ".join(parts), ha="center", va="bottom", fontsize=7, color="#64748B")

    if spec.omitted_qubits:
        ax.text(
            x_wire_min,
            spec.y_min + 0.05,
            f"... {spec.omitted_qubits} additional qubits omitted ...",
            ha="left",
            va="bottom",
            fontsize=8,
            color="#64748B",
        )
    if spec.omitted_layers:
        ax.text(
            x_wire_max,
            spec.y_min + 0.05,
            f"... {spec.omitted_layers} additional layers omitted ...",
            ha="right",
            va="bottom",
            fontsize=8,
            color="#64748B",
        )

    if title:
        ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlim(spec.x_min, spec.x_max)
    ax.set_ylim(spec.y_min, spec.y_max)
    ax.set_axis_off()


def _render_operation(ax, operation: DrawOperation) -> None:
    active_factors = tuple(factor for factor in operation.factors if factor.active)
    if len(active_factors) > 1:
        y_values = [factor.y for factor in active_factors]
        ax.add_line(
            Line2D(
                [operation.x, operation.x],
                [min(y_values), max(y_values)],
                color="#1E293B",
                linewidth=1.6,
                zorder=2,
            )
        )

    for factor in operation.factors:
        if factor.active:
            _draw_pauli_marker(ax, factor)
        else:
            _draw_identity_span_marker(ax, factor)

    if active_factors:
        label_y = max(factor.y for factor in active_factors) + 0.34
        ax.text(
            operation.x,
            label_y,
            operation.angle_text,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#0F172A",
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": _TYPE_COLORS.get(operation.operation_type, _TYPE_COLORS["ARBITRARY"]),
                "edgecolor": "#94A3B8",
                "linewidth": 0.7,
            },
            zorder=5,
        )


def _draw_pauli_marker(ax, factor: DrawFactor) -> None:
    color = _PAULI_COLORS.get(factor.letter, "#64748B")
    radius = 0.16
    ax.add_patch(
        Circle((factor.x, factor.y), radius=radius, facecolor=color, edgecolor="#1E293B", linewidth=0.8, zorder=4)
    )
    ax.text(
        factor.x,
        factor.y,
        factor.letter,
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="white",
        zorder=5,
    )


def _draw_identity_span_marker(ax, factor: DrawFactor) -> None:
    radius = 0.07
    ax.add_patch(
        Circle((factor.x, factor.y), radius=radius, facecolor="white", edgecolor="#94A3B8", linewidth=0.8, zorder=3)
    )


def _build_draw_operation(
    operation,
    *,
    uid: str,
    layer_index: int,
    operation_index: int,
    x: float,
    y_by_qubit: dict[int, float],
) -> DrawOperation:
    pauli_label = str(operation.pauli)
    active_qubits = tuple(index for index, letter in enumerate(pauli_label) if letter != "I")
    visible_active_qubits = tuple(qubit for qubit in active_qubits if qubit in y_by_qubit)
    if active_qubits:
        first, last = min(active_qubits), max(active_qubits)
        span_qubits = tuple(qubit for qubit in range(first, last + 1) if qubit in y_by_qubit)
    else:
        span_qubits = ()

    factors = tuple(
        DrawFactor(
            qubit=qubit,
            letter=pauli_label[qubit],
            active=pauli_label[qubit] != "I",
            x=x,
            y=y_by_qubit[qubit],
        )
        for qubit in span_qubits
    )
    return DrawOperation(
        uid=uid,
        layer_index=layer_index,
        operation_index=operation_index,
        x=x,
        pauli_label=pauli_label,
        angle_text=format_angle(fp.litinski_angle(operation.qiskit_angle), unicode=True),
        operation_type=_operation_type(operation),
        source_gate=operation.source_gate,
        source_index=operation.source_index,
        active_qubits=active_qubits,
        span_qubits=span_qubits,
        visible_active_qubits=visible_active_qubits,
        factors=factors,
        omitted_active_qubits=tuple(qubit for qubit in active_qubits if qubit not in y_by_qubit),
    )


def _active_qubits(operation) -> tuple[int, ...]:
    return tuple(index for index, letter in enumerate(str(operation.pauli)) if letter != "I")


def _centered_offsets(count: int, spacing: float) -> tuple[float, ...]:
    if count <= 0:
        return ()
    center = (count - 1) / 2
    return tuple((index - center) * spacing for index in range(count))


def _operation_type(operation) -> str:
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


def _figure_size(spec: LayerDrawingSpec) -> tuple[float, float]:
    layer_count = max(len(spec.layers), 1)
    qubit_count = max(len(spec.visible_qubits), 1)
    width = min(max(6.0, 1.15 * layer_count + 2.2), 24.0)
    height = min(max(2.8, 0.42 * qubit_count + 1.8), 18.0)
    return width, height

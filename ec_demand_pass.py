"""ec_demand_pass.py

PPR-to-EC-Demand Conversion Pass.

Takes the **flat** second-pass PPR sequence (list[PPR]) and converts each
non-Clifford (T-like) PPR into a code-distance-aware EC-cycle demand object.

Timing model (strictly sequential — no scheduling)
----------------------------------------------------
T-like PPRs are executed in the **exact order** they appear in the flat
second-pass sequence, one after another, with no parallelism.

    demand 0 :  start_cycle = 0,              end_cycle = duration
    demand 1 :  start_cycle = demand0.end,     end_cycle = demand1.end
    demand 2 :  start_cycle = demand1.end,     ...
    ...

This is NOT a scheduler.  It assigns EC-cycle timestamps that faithfully
reflect the flat second-pass output with no reordering and no parallelism
detection.  Every bar in the T-demand-vs-EC-cycle plot has height 1.

Usage::

    import first_pass_ppr as fp
    import second_pass_commutation as sp
    import ec_demand_pass as ec

    fp.load_qiskit_support()
    _, raw_seq = fp.expand_circuit_to_raw_pprs(circuit)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)

    config = ec.PPRToECDemandConfig(code_distance=7)
    program = ec.convert_second_pass_to_ec_demands(final_seq, config=config)
    print(program.metrics)
    ec.plot_t_demand_vs_ec_cycle(program, path="figures/t_demand_vs_ec_cycle_d7.png")
"""
from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass
from typing import Any, Sequence

import first_pass_ppr as fp
import second_pass_commutation as sp
import third_pass_parallel_layers as tp


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_T_LIKE = sp.T_LIKE
_CLIFFORD_Q = sp.CLIFFORD_QUARTER

_PI = math.pi


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class PPRToECDemandConfig:
    code_family: str = "abstract_code"
    code_distance: int = 7

    # PPM timing
    ppm_d_factor: int = 1
    ppm_constant_cycles: int = 0

    # magic-state injection / classical overhead
    injection_cycles: int = 1
    feedforward_cycles: int = 0
    correction_cycles: int = 0

    # magic-state type handling
    use_generic_t_magic: bool = True

    # optional support-aware terms, disabled by default
    enable_y_basis_overhead: bool = False
    even_y_overhead_cycles: int = 0

    enable_weight_penalty: bool = False
    weight_penalty_per_qubit: int = 0

    # Clifford treatment
    include_clifford_pprs_in_output: bool = True
    schedule_clifford_pprs: bool = False
    clifford_duration_cycles: int = 0

    verbose: bool = False

    def validate(self) -> None:
        if self.code_distance <= 0:
            raise ValueError(
                f"code_distance must be a positive integer, got {self.code_distance!r}."
            )
        for name in (
            "ppm_d_factor", "ppm_constant_cycles", "injection_cycles",
            "feedforward_cycles", "correction_cycles", "even_y_overhead_cycles",
            "weight_penalty_per_qubit", "clifford_duration_cycles",
        ):
            val = getattr(self, name)
            if val < 0:
                raise ValueError(
                    f"{name} must be a nonnegative integer, got {val!r}."
                )


# ---------------------------------------------------------------------------
# EC demand dataclass
# ---------------------------------------------------------------------------

@dataclass
class ECNonCliffordPPRDemand:
    demand_id: str
    ppr_id: str
    sequence_position: int       # index in the flat second-pass sequence

    pauli_word: str
    pauli_label: str
    angle: float
    angle_units: int | None      # Litinski angle in integer units of π/8

    support: tuple[int, ...]
    pauli_weight: int
    num_x: int
    num_y: int
    num_z: int

    required_magic_state_type: str
    magic_states_required: int

    ppm_cycles: int
    injection_cycles: int
    feedforward_cycles: int
    correction_cycles: int
    duration_cycles: int

    # Sequential timing — assigned in flat-sequence order, no parallelism
    start_cycle: int
    end_cycle: int

    metadata: dict


# ---------------------------------------------------------------------------
# EC demand program
# ---------------------------------------------------------------------------

@dataclass
class ECDemandProgram:
    demands: list[ECNonCliffordPPRDemand]
    flat_sequence: list[fp.PPR]      # second-pass flat PPR sequence (input)
    config: PPRToECDemandConfig
    t_demand_by_cycle: dict[int, int]  # start_cycle → count (always 1 per cycle here)
    metrics: dict
    logs: list


# ---------------------------------------------------------------------------
# Base scheduler interface (for downstream schedulers)
# ---------------------------------------------------------------------------

class BaseThirdPassScheduler:
    """Abstract base for schedulers that consume ECDemandProgram.

    The EC demand pass produces a sequential (unscheduled) baseline.
    Subclass and override ``schedule()`` to improve on it.
    """

    def schedule(self, ec_program: ECDemandProgram, supply_model: Any = None) -> Any:
        raise NotImplementedError("Subclasses must implement schedule().")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_t_like(ppr: fp.PPR) -> bool:
    return fp.angle_classification(ppr.qiskit_angle) == _T_LIKE


def _pauli_support(pauli: str) -> tuple[int, ...]:
    return tuple(i for i, c in enumerate(pauli) if c != "I")


def _pauli_letter_counts(pauli: str) -> tuple[int, int, int]:
    return pauli.count("X"), pauli.count("Y"), pauli.count("Z")


def _angle_units(qiskit_angle: float) -> int | None:
    """Return Litinski angle in integer units of π/8, or None."""
    k = qiskit_angle * 4.0 / _PI
    rounded = round(k)
    if math.isclose(k, rounded, abs_tol=1e-9):
        return rounded
    return None


# ---------------------------------------------------------------------------
# Duration model
# ---------------------------------------------------------------------------

def required_magic_state_type_for_ppr(ppr: fp.PPR, config: PPRToECDemandConfig) -> str:
    """Return the magic-state type required for this non-Clifford PPR."""
    if config.use_generic_t_magic:
        return "T_MAGIC"
    norm = ((ppr.qiskit_angle + _PI) % (2 * _PI)) - _PI
    return "T" if norm > 0 else "Tdg"


def compute_nonclifford_ppr_duration_cycles(
    ppr: fp.PPR,
    config: PPRToECDemandConfig,
) -> dict:
    """Compute EC-cycle duration for one non-Clifford PPR under config."""
    num_x, num_y, num_z = _pauli_letter_counts(ppr.pauli)
    weight = fp.pauli_weight(ppr.pauli)

    ppm_cycles = (
        config.ppm_d_factor * config.code_distance
        + config.ppm_constant_cycles
    )

    overhead: dict[str, int] = {}

    y_overhead = 0
    if config.enable_y_basis_overhead and num_y > 0 and (num_y % 2 == 0):
        y_overhead = config.even_y_overhead_cycles
        overhead["y_basis_overhead"] = y_overhead

    weight_overhead = 0
    if config.enable_weight_penalty:
        weight_overhead = config.weight_penalty_per_qubit * weight
        overhead["weight_penalty"] = weight_overhead

    duration_cycles = (
        ppm_cycles
        + config.injection_cycles
        + config.feedforward_cycles
        + config.correction_cycles
        + y_overhead
        + weight_overhead
    )

    return {
        "ppm_cycles": ppm_cycles,
        "injection_cycles": config.injection_cycles,
        "feedforward_cycles": config.feedforward_cycles,
        "correction_cycles": config.correction_cycles,
        "duration_cycles": duration_cycles,
        "overhead_breakdown": overhead,
    }


# ---------------------------------------------------------------------------
# Main pass function
# ---------------------------------------------------------------------------

def convert_second_pass_to_ec_demands(
    flat_sequence: list[fp.PPR],
    *,
    config: PPRToECDemandConfig | None = None,
) -> ECDemandProgram:
    """Convert a second-pass flat PPR sequence to an EC-cycle demand program.

    T-like PPRs are assigned EC-cycle timestamps in the **exact order** they
    appear in the flat sequence.  No scheduling, no reordering, no parallelism.
    Each demand starts immediately after the previous one ends.

    Parameters
    ----------
    flat_sequence:
        Flat list[PPR] output from the second pass.
    config:
        Timing config.  Defaults to PPRToECDemandConfig() (d=7, injection=1).

    Returns
    -------
    ECDemandProgram
        Sequential demand program.  Every t_demand_by_cycle value is 1.
    """
    if config is None:
        config = PPRToECDemandConfig()
    config.validate()

    logs: list = []

    # --- Step 1: build ECNonCliffordPPRDemand for each T-like PPR,
    #             assigning sequential EC-cycle timestamps ---
    demands: list[ECNonCliffordPPRDemand] = []
    demand_counter = 0
    current_cycle = 0               # sequential cursor — no parallelism

    for seq_pos, ppr in enumerate(flat_sequence):
        if not _is_t_like(ppr):
            continue

        dur = compute_nonclifford_ppr_duration_cycles(ppr, config)
        support = _pauli_support(ppr.pauli)
        num_x, num_y, num_z = _pauli_letter_counts(ppr.pauli)
        weight = fp.pauli_weight(ppr.pauli)
        au = _angle_units(ppr.qiskit_angle)
        magic_type = required_magic_state_type_for_ppr(ppr, config)

        ppr_id = f"ppr_{id(ppr)}"
        demand_id = (
            f"D{demand_counter:04d}_seq{seq_pos}"
            f"_{ppr.source_gate}_{ppr.source_index}"
        )
        demand_counter += 1

        start = current_cycle
        end = start + dur["duration_cycles"]
        current_cycle = end               # next demand starts here

        demand = ECNonCliffordPPRDemand(
            demand_id=demand_id,
            ppr_id=ppr_id,
            sequence_position=seq_pos,
            pauli_word=ppr.pauli,
            pauli_label=ppr.pauli,
            angle=ppr.qiskit_angle,
            angle_units=au,
            support=support,
            pauli_weight=weight,
            num_x=num_x,
            num_y=num_y,
            num_z=num_z,
            required_magic_state_type=magic_type,
            magic_states_required=1,
            ppm_cycles=dur["ppm_cycles"],
            injection_cycles=dur["injection_cycles"],
            feedforward_cycles=dur["feedforward_cycles"],
            correction_cycles=dur["correction_cycles"],
            duration_cycles=dur["duration_cycles"],
            start_cycle=start,
            end_cycle=end,
            metadata={
                "source_gate": ppr.source_gate,
                "source_index": ppr.source_index,
                "overhead_breakdown": dur["overhead_breakdown"],
            },
        )
        demands.append(demand)

    # --- Step 2: T-demand-by-cycle (one demand per start cycle) ---
    t_demand_by_cycle: dict[int, int] = {
        d.start_cycle: 1 for d in demands
    }

    # --- Step 3: metrics ---
    total_pprs = len(flat_sequence)
    num_nc = len(demands)
    num_clifford = total_pprs - num_nc
    durations = [d.duration_cycles for d in demands]
    weights = [d.pauli_weight for d in demands]
    total_magic = num_nc
    makespan = demands[-1].end_cycle if demands else 0

    default_dur = (
        config.ppm_d_factor * config.code_distance
        + config.ppm_constant_cycles
        + config.injection_cycles
        + config.feedforward_cycles
        + config.correction_cycles
    )

    num_y_even = sum(1 for d in demands if d.num_y > 0 and d.num_y % 2 == 0)

    metrics: dict = {
        "num_total_pprs": total_pprs,
        "num_nonclifford_pprs": num_nc,
        "num_clifford_pprs": num_clifford,
        "total_magic_state_demand": total_magic,
        "sequential_t_count": num_nc,
        "makespan_cycles": makespan,
        "code_distance": config.code_distance,
        "default_nonclifford_duration": default_dur,
        "average_nonclifford_duration": (
            sum(durations) / len(durations) if durations else 0.0
        ),
        "max_nonclifford_duration": max(durations, default=0),
        "total_nonclifford_pauli_weight": sum(weights),
        "max_nonclifford_pauli_weight": max(weights, default=0),
        "num_y_even_nonclifford_pprs": num_y_even,
        "y_basis_overhead_enabled": config.enable_y_basis_overhead,
        "max_t_demand_per_cycle": 1 if demands else 0,
    }

    return ECDemandProgram(
        demands=demands,
        flat_sequence=list(flat_sequence),
        config=config,
        t_demand_by_cycle=t_demand_by_cycle,
        metrics=metrics,
        logs=logs,
    )


# ---------------------------------------------------------------------------
# Backward-compatibility shim
# ---------------------------------------------------------------------------

def convert_second_pass_layers_to_ec_demands(
    second_pass_output: list[fp.PPR] | list[tp.PPRLayer],
    *,
    config: PPRToECDemandConfig | None = None,
) -> ECDemandProgram:
    """Compatibility shim: flatten layers if needed, then call the main pass."""
    if not second_pass_output:
        return convert_second_pass_to_ec_demands([], config=config)
    if isinstance(second_pass_output[0], tp.PPRLayer):
        flat: list[fp.PPR] = tp.flatten_layers(
            second_pass_output  # type: ignore[arg-type]
        )
    else:
        flat = list(second_pass_output)  # type: ignore[arg-type]
    return convert_second_pass_to_ec_demands(flat, config=config)


# ---------------------------------------------------------------------------
# Convenience pipeline wrapper
# ---------------------------------------------------------------------------

def run_first_second_then_ec_demand(
    circuit,
    *,
    config: PPRToECDemandConfig | None = None,
) -> ECDemandProgram:
    """Run first pass → second pass → sequential EC demand conversion."""
    _, raw_seq = fp.expand_circuit_to_raw_pprs(circuit)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)
    return convert_second_pass_to_ec_demands(final_seq, config=config)


# ---------------------------------------------------------------------------
# DataFrame export
# ---------------------------------------------------------------------------

def t_demand_profile_to_dataframe(ec_program: ECDemandProgram):
    """Return T-demand profile as a pandas DataFrame.

    Columns: ec_cycle, t_demand, cumulative_t_demand.
    Rows span 0..makespan (inclusive), zero-filled.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for t_demand_profile_to_dataframe."
        ) from exc

    makespan = ec_program.metrics.get("makespan_cycles", 0)
    rows = []
    cumulative = 0
    for cycle in range(makespan + 1):
        demand = ec_program.t_demand_by_cycle.get(cycle, 0)
        cumulative += demand
        rows.append({
            "ec_cycle": cycle,
            "t_demand": demand,
            "cumulative_t_demand": cumulative,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_t_demand_vs_ec_cycle(
    ec_program: ECDemandProgram,
    *,
    path: str | None = None,
    title: str | None = None,
):
    """Plot T-demand vs EC cycle (sequential flat-sequence order).

    Each bar has height 1 — one T-like PPR per EC-cycle slot, no parallelism.
    """
    import matplotlib.pyplot as plt

    d = ec_program.config.code_distance
    default_dur = ec_program.metrics["default_nonclifford_duration"]

    if not ec_program.t_demand_by_cycle:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.set_title(
            title or f"T-Demand vs EC Cycle (d={d}) — no non-Clifford PPRs"
        )
        ax.set_xlabel("EC Cycle (sequential)")
        ax.set_ylabel("T_MAGIC Demands")
        if path:
            pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, bbox_inches="tight", dpi=150)
        return fig, ax

    demand_cycles = sorted(ec_program.t_demand_by_cycle.keys())
    bar_heights = [ec_program.t_demand_by_cycle[c] for c in demand_cycles]
    positions = list(range(len(demand_cycles)))

    bar_width = 0.55
    fig_width = max(5, len(demand_cycles) * 1.6 + 2)
    fig, ax = plt.subplots(figsize=(fig_width, 4))

    bars = ax.bar(
        positions, bar_heights,
        width=bar_width, color="#4C78A8", edgecolor="#2a4a6e", linewidth=0.8,
    )

    for bar, height in zip(bars, bar_heights):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            str(height),
            ha="center", va="bottom", fontsize=10, fontweight="bold",
            color="#2a4a6e",
        )

    if title is None:
        title = (
            f"T-Demand vs EC Cycle  (d={d}, "
            f"{default_dur} EC cycles / T-gate, sequential)"
        )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("EC Cycle (flat second-pass sequence order, no scheduling)", fontsize=10)
    ax.set_ylabel("T_MAGIC Demands", fontsize=11)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(c) for c in demand_cycles], fontsize=9)
    ax.set_yticks(range(int(max(bar_heights)) + 2))
    ax.set_ylim(0, max(bar_heights) + 0.8)
    ax.grid(axis="y", alpha=0.3)

    makespan = ec_program.metrics["makespan_cycles"]
    total = ec_program.metrics["total_magic_state_demand"]
    ax.text(
        0.98, 0.95,
        f"Total T: {total}  |  Makespan: {makespan} EC cycles  |  sequential",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray", alpha=0.8),
    )

    fig.tight_layout()
    if path:
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", dpi=150)

    return fig, ax

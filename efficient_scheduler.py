"""efficient_scheduler.py

Deterministic supply-cycle-aware scheduler for pre-computed PPM cliques.

Intended use
------------
Replaces CP-SAT when the ASAP clique structure is already known from the
critical-path DP + within-cycle simplification pipeline:

    simplified_slots  →  simplified_slots_to_cliques(...)
                      →  solve_efficient_schedule(cliques, config)
                      →  EfficientScheduleResult
                      →  run_qldpc_slack_space_optimization_on_schedule(...)

The result is duck-type compatible with CPSATScheduleResult / SequentialScheduleResult
so it can be passed directly to the QLDPC slack / canonicalization optimizer.

Scheduling algorithm
--------------------
Given K cliques C_1 … C_K and factory config (F factories, period p EC cycles):

  T* = max(|C_1|, …, |C_K|)

  Case 1 — F ≥ T*  (every clique fits in one supply cycle):
    C_i is assigned to supply cycle i (0-indexed).
    All demands in C_i share  start_cycle = i * p.

  Case 2 — F < T*  (some cliques overflow the per-cycle factory output):
    A running supply-cycle pointer c starts at 0.
    For each clique C_j with |C_j| = t_j:
        n_sub = ⌈t_j / F⌉          # supply cycles needed
        sub-batch 0: demands[0 : F]         at EC cycle  c      * p
        sub-batch 1: demands[F : 2F]        at EC cycle (c+1)   * p
        …
        sub-batch n_sub-1: remainder        at EC cycle (c+n_sub-1) * p
        c += n_sub

  Case 1 is the special case of Case 2 where n_sub = 1 for every clique.
  The implementation handles both with the same loop.

  Over-large cliques (t_j > F) are split into independent sub-batches.
  The QLDPC optimizer will canonicalize each sub-batch (grouped by
  start_cycle) independently — this is the intended behavior.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from surgery_tiers import (
    SurgeryCostConfig,
    classify_clique_tier,
    build_alpha_by_tier,
)


# ---------------------------------------------------------------------------
# Input demand type
# ---------------------------------------------------------------------------

@dataclass
class EfficientDemand:
    """Minimal PPM demand for the efficient scheduler.

    Created either manually or via :func:`simplified_slots_to_cliques`.

    Attributes
    ----------
    demand_id       : Unique string label used by the QLDPC optimizer.
    pauli_label     : Full Pauli string in logical qubit order (e.g. "XIIZ").
    support         : Sorted qubit indices where the Pauli letter is not 'I'.
    duration_cycles : PPM duration in EC cycles (from PPRToECDemandConfig).
    qiskit_angle    : Rotation angle in radians (stored for reference; not used
                      by the scheduler itself).
    """
    demand_id: str
    pauli_label: str
    support: tuple[int, ...]
    duration_cycles: int
    qiskit_angle: float = 0.0


# ---------------------------------------------------------------------------
# Output demand type (duck-type compatible with ScheduledTPPR)
# ---------------------------------------------------------------------------

@dataclass
class EfficientScheduledDemand:
    """One scheduled PPM in an EfficientScheduleResult.

    The field set is the minimum required by
    ``run_qldpc_slack_space_optimization_on_schedule``:

    +-----------------+--------------------------------------------------+
    | Field           | Role in QLDPC optimizer                          |
    +=================+==================================================+
    | start_cycle     | Groups demands into per-cycle cliques            |
    | end_cycle       | Per-clique slack budget computation              |
    | pauli_label     | Builds the PPM H matrix                          |
    | support         | Infers num_data_qubits when pauli_label is None  |
    | demand_id       | Labels ppr_ids in CliqueSlackOptimizationResult  |
    +-----------------+--------------------------------------------------+
    """
    demand_id: str
    start_cycle: int
    end_cycle: int
    pauli_label: str | None
    support: tuple[int, ...]
    duration_cycles: int
    tier_id: int | None = None


# ---------------------------------------------------------------------------
# Config and result
# ---------------------------------------------------------------------------

@dataclass
class EfficientSchedulerConfig:
    """Configuration for the efficient clique-based scheduler.

    Parameters
    ----------
    num_factories   : F — number of magic-state factories (tokens per period).
    factory_period  : p — EC cycles between successive factory output batches.
    """
    num_factories: int
    factory_period: int


@dataclass
class EfficientScheduleResult:
    """Result of efficient clique scheduling.

    Attribute names mirror CPSATScheduleResult / SequentialScheduleResult so
    that ``run_qldpc_slack_space_optimization_on_schedule`` and downstream
    harnesses can consume any of them uniformly.

    Attributes
    ----------
    status                     : Always "FEASIBLE" (the algorithm never fails).
    makespan_cycles            : Max end_cycle across all scheduled demands;
                                 None if no demands were scheduled.
    scheduled_demands          : list[EfficientScheduledDemand] in the order
                                 they were assigned.
    supply_by_cycle            : {ec_cycle: tokens_produced} — F tokens at
                                 each used factory supply cycle.
    scheduled_t_demand_by_cycle: {start_cycle: count} — number of demands
                                 starting at each EC cycle.
    num_cliques                : Number of input cliques processed.
    num_supply_cycles_used     : Total factory supply cycles consumed.
    scheduler_runtime_sec      : Wall-clock time of solve_efficient_schedule.
    config                     : Config used.
    metrics                    : Summary statistics dict.
    logs                       : Informational messages.
    """
    status: str
    makespan_cycles: int | None
    scheduled_demands: list
    supply_by_cycle: dict
    scheduled_t_demand_by_cycle: dict
    num_cliques: int
    num_supply_cycles_used: int
    scheduler_runtime_sec: float
    config: EfficientSchedulerConfig
    metrics: dict = field(default_factory=dict)
    logs: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_subbatch_H(batch: list, num_qubits: int) -> tuple[np.ndarray, int]:
    """Build full PPM symplectic H matrix for a sub-batch of EfficientDemand objects.

    Each PPR becomes a PPM: M_r = P_r(data) ⊗ Z_{a_r}(ancilla).
    One dedicated ancilla qubit per row carries Z, matching build_ppm_h_matrix.
    Returns (H, total_n) where total_n = num_qubits + k.
    H shape: (k, 2 * total_n).
    """
    k = len(batch)
    n = num_qubits
    total_n = n + k
    H = np.zeros((k, 2 * total_n), dtype=np.uint8)
    for r, demand in enumerate(batch):
        label = demand.pauli_label or ""
        for i, ch in enumerate(label[:n]):
            if ch in ('X', 'Y'):
                H[r, i] = 1
            if ch in ('Z', 'Y'):
                H[r, total_n + i] = 1
        H[r, total_n + n + r] = 1  # Z on dedicated ancilla qubit r
    return H, total_n


def _compute_duration(ec_config: Any) -> int:
    """Compute PPM duration_cycles from a PPRToECDemandConfig (or duck-typed equivalent)."""
    return (
        ec_config.ppm_d_factor * ec_config.code_distance
        + ec_config.ppm_constant_cycles
        + ec_config.injection_cycles
        + ec_config.feedforward_cycles
        + ec_config.correction_cycles
    )


# ---------------------------------------------------------------------------
# Conversion helper: simplified_slots → EfficientDemand cliques
# ---------------------------------------------------------------------------

def simplified_slots_to_cliques(
    simplified_slots: dict[int, list[tuple[str, float]]],
    ec_config: Any,
) -> list[list[EfficientDemand]]:
    """Convert simplified ASAP slots to a list of EfficientDemand cliques.

    Parameters
    ----------
    simplified_slots : dict[int, list[tuple[str, float]]]
        Output of ``simplify_asap_slots``: ASAP cycle index →
        list of ``(pauli_str, qiskit_angle)`` for surviving T-like PPRs.
        Empty cycles must already be omitted (``simplify_asap_slots``
        guarantees this).
    ec_config : PPRToECDemandConfig (or duck-typed)
        EC demand configuration.  Used only to compute ``duration_cycles``
        via the formula:
            duration = ppm_d_factor * code_distance + ppm_constant_cycles
                     + injection_cycles + feedforward_cycles + correction_cycles

    Returns
    -------
    list[list[EfficientDemand]]
        One inner list per non-empty ASAP cycle, in ascending cycle order.
        Clique i corresponds to the (i+1)-th smallest cycle key.
    """
    duration = _compute_duration(ec_config)
    cliques: list[list[EfficientDemand]] = []
    for clique_idx, (cycle_key, entries) in enumerate(sorted(simplified_slots.items())):
        demands = [
            EfficientDemand(
                demand_id=f"E{clique_idx:05d}_{k:04d}_c{cycle_key}",
                pauli_label=pauli,
                support=tuple(i for i, ch in enumerate(pauli) if ch != 'I'),
                duration_cycles=duration,
                qiskit_angle=angle,
            )
            for k, (pauli, angle) in enumerate(entries)
        ]
        cliques.append(demands)
    return cliques


# ---------------------------------------------------------------------------
# Main scheduler
# ---------------------------------------------------------------------------

def solve_efficient_schedule(
    cliques: Sequence[Sequence[EfficientDemand]],
    config: EfficientSchedulerConfig,
    surgery_cost_config: SurgeryCostConfig | None = None,
    num_qubits: int | None = None,
) -> EfficientScheduleResult:
    """Schedule PPM cliques deterministically against a periodic magic factory.

    Implements the two-case algorithm described in the module docstring.
    Handles over-large cliques (|C_j| > F) by splitting them into independent
    sub-batches, one per supply cycle.  Each sub-batch occupies a distinct
    start_cycle so the QLDPC optimizer canonicalizes it independently.

    Parameters
    ----------
    cliques : sequence of sequences of EfficientDemand
        Pre-computed PPM cliques in dependency order (e.g. from ASAP DP).
        Each inner sequence is one clique; demands within a clique are
        co-schedulable (they commute pairwise).  Empty cliques are skipped.
    config : EfficientSchedulerConfig
        Factory parameters F (num_factories) and p (factory_period).
    surgery_cost_config : SurgeryCostConfig | None
        When provided together with num_qubits, each sub-batch is classified
        into a surgery tier and its duration_cycles is set to
        round(alpha_tier * code_distance).  The supply-cycle pointer advances
        by ceil(duration / p) per sub-batch so that longer-duration tiers
        block more supply cycles.  When None, demand.duration_cycles is used
        unchanged and the pointer advances by 1 per sub-batch (existing
        behaviour).
    num_qubits : int | None
        Total qubit count; required when surgery_cost_config is provided.

    Returns
    -------
    EfficientScheduleResult
        Duck-type compatible with CPSATScheduleResult for downstream QLDPC
        slack optimization.
    """
    t_wall_start = time.perf_counter()
    F = config.num_factories
    p = config.factory_period

    if F <= 0:
        raise ValueError(f"num_factories must be > 0, got {F}")
    if p <= 0:
        raise ValueError(f"factory_period must be > 0, got {p}")

    use_tier_duration = surgery_cost_config is not None and num_qubits is not None
    alpha_map = build_alpha_by_tier(surgery_cost_config) if use_tier_duration else {}

    scheduled: list[EfficientScheduledDemand] = []
    scheduled_t_demand_by_cycle: dict[int, int] = {}
    c = 0  # running supply-cycle pointer

    for clique in cliques:
        clique = list(clique)
        t_j = len(clique)
        if t_j == 0:
            continue

        n_sub = math.ceil(t_j / F)  # number of sub-batches needed

        for sub_idx in range(n_sub):
            batch_start = sub_idx * F
            batch_end = min(batch_start + F, t_j)
            batch = clique[batch_start:batch_end]

            if use_tier_duration:
                H, total_n = _build_subbatch_H(batch, num_qubits)
                tier_cls = classify_clique_tier(H, total_n)
                tier_id = int(tier_cls.tier_id)
                alpha = alpha_map.get(tier_id, 1.0)
                duration = max(1, round(alpha * surgery_cost_config.code_distance))
                n_periods = max(1, math.ceil(duration / p))
            else:
                tier_id = None
                n_periods = 1

            ec_start = c * p

            for demand in batch:
                dur = duration if use_tier_duration else demand.duration_cycles
                sched = EfficientScheduledDemand(
                    demand_id=demand.demand_id,
                    start_cycle=ec_start,
                    end_cycle=ec_start + dur,
                    pauli_label=demand.pauli_label,
                    support=demand.support,
                    duration_cycles=dur,
                    tier_id=tier_id,
                )
                scheduled.append(sched)
                scheduled_t_demand_by_cycle[ec_start] = (
                    scheduled_t_demand_by_cycle.get(ec_start, 0) + 1
                )

            c += n_periods

    # c is now the total number of supply cycles used
    makespan = max((d.end_cycle for d in scheduled), default=0) if scheduled else None

    # supply_by_cycle: F tokens produced at each used factory supply cycle
    supply_by_cycle: dict[int, int] = {sc * p: F for sc in range(c)}

    t_wall_end = time.perf_counter()

    metrics = {
        "num_input_cliques": len(cliques),
        "num_supply_cycles_used": c,
        "num_scheduled_demands": len(scheduled),
        "makespan_cycles": makespan,
        "t_star": max((len(list(cl)) for cl in cliques), default=0),
        "num_factories": F,
        "factory_period": p,
    }

    return EfficientScheduleResult(
        status="FEASIBLE",
        makespan_cycles=makespan,
        scheduled_demands=scheduled,
        supply_by_cycle=supply_by_cycle,
        scheduled_t_demand_by_cycle=scheduled_t_demand_by_cycle,
        num_cliques=len(cliques),
        num_supply_cycles_used=c,
        scheduler_runtime_sec=t_wall_end - t_wall_start,
        config=config,
        metrics=metrics,
    )

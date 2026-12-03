"""
qldpc_slack_optimization.py — QLDPC surgery space-cost optimization pass.

Post-schedule diagnostic optimizer. After CP-SAT produces a raw schedule,
uses idle depth budget (from magic-state factory gaps) to find the lowest-space
greedy-reduction prefix for each scheduled clique, without changing makespan.

HEURISTIC DIAGNOSTIC — not a theorem-level resource estimator.
The master CP-SAT schedule and its makespan are never modified by this pass.

Public API
----------
QLDPCSlackOptimizationConfig
PrefixCandidate
SeedPrefixOptimizationResult
CliqueSlackOptimizationResult
QLDPCSlackScheduleOptimizationResult
pauli_label_to_symplectic_row   PPR Pauli string → binary symplectic [x|z] row
build_ppm_h_matrix              PPR labels → full PPM H matrix with ancilla Z cols
compute_clique_depth_budget
compute_supply_cycle_depth_budgets
run_budget_truncated_greedy_seed
optimize_clique_space_with_slack
run_qldpc_slack_space_optimization_on_schedule
save_qldpc_slack_results_csv
save_qldpc_slack_results_json
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from canonicalization import GreedyCanonicalizationConfig
from canonicalization_trajectory import (
    CanonicalizationStepRecord,
    trace_greedy_canonicalization,
)
from surgery_tiers import (
    SurgeryCostConfig, TIER_NAMES, estimate_clique_surgery_cost, build_alpha_by_tier,
)


# ── Part A: Config ─────────────────────────────────────────────────────────────

@dataclass
class QLDPCSlackOptimizationConfig:
    """Configuration for the QLDPC slack-bounded space optimizer.

    Default enabled=False so existing pipeline behavior is unchanged.
    """
    enabled: bool = False

    # Depth budget policy
    use_global_magic_gap: bool = False
    global_magic_gap: int | None = None
    use_per_clique_slack: bool = False
    slack_fraction_for_canon: float = 0.5

    # Supply-cycle split budget (default mode)
    # D_budget = floor(factory_period / (2 * n_cliques_in_same_cycle))
    use_supply_cycle_split: bool = True
    factory_period: int | None = None

    # Multi-start greedy settings
    num_random_seeds: int = 16
    include_deterministic_seeds: bool = True
    random_seed: int = 0

    # Local objective
    objective: str = "min_selected_space"
    tie_break_by_tier: bool = True
    tie_break_by_depth: bool = True
    tie_break_by_cnot_count: bool = True

    # Wall-clock timeout for the entire M3 canonicalization pass (seconds).
    # Enforced between seeds: each already-started seed completes; remaining
    # seeds and remaining cliques are skipped once the deadline is exceeded.
    # None = no timeout (default, original behaviour).
    max_canon_time_seconds: float | None = None

    # Per-clique wall-clock budget (seconds). A fresh deadline is computed for
    # each clique at the moment it starts (serial) or when its worker process
    # begins (parallel). Takes the min with max_canon_time_seconds if both set.
    # None = no per-clique limit (default).
    max_canon_time_per_clique_seconds: float | None = None

    # Tier-dependent Clifford depth budget
    # When True, the per-step budget for each seed is computed dynamically as:
    #   r = (alpha_tier * code_distance) % factory_period
    #   budget = (factory_period - r) // (2 * code_distance)  if r != 0  else 0
    # factory_period must be set. alpha_by_tier is derived from surgery_cost_config.
    use_tier_dependent_budget: bool = True

    # Backend / cost model
    backend_cost_model: str = "qldpc_surgery"
    max_allowed_tier: int | None = None
    max_allowed_space: float | None = None

    # Parallelism: number of worker processes for canon.
    # 1 = serial (default, backward compatible).
    # >1 = ProcessPoolExecutor with min(num_workers, num_cliques, cpu_count) workers.
    num_workers: int = 1

    # Output
    record_full_trajectories: bool = True
    save_csv: bool = True
    save_json: bool = True
    save_plots: bool = False
    output_dir: str = "outputs/qldpc_slack_optimization"


# ── Part B: Result dataclasses ─────────────────────────────────────────────────

@dataclass
class PrefixCandidate:
    """One prefix state reached during a budget-truncated greedy run."""
    seed_id: str
    step_index: int

    H_snapshot: np.ndarray

    depth: int
    tier_id: int
    tier_name: str
    space_cost: float
    time_cost: float
    spacetime_cost: float

    num_row_ops_so_far: int
    num_clifford_ops_so_far: int
    num_1q_ops_so_far: int
    num_2q_ops_so_far: int

    completed_canonicalization: bool
    notes: list = field(default_factory=list)
    operation: str = ""          # e.g. "H(2)", "CNOT(1,3)"; empty for non-Clifford steps
    operation_type: str = ""     # "clifford_1q", "clifford_2q", "row_swap", "row_add", etc.


@dataclass
class SeedPrefixOptimizationResult:
    """Result for a single seed in the multi-start optimizer."""
    seed_id: str
    status: str
    # "completed_canonicalization"
    # "budget_truncated"
    # "no_ops_within_budget"
    # "invalid_input"

    depth_budget: int | None  # None = unconstrained (single-clique programme)

    initial_candidate: PrefixCandidate
    best_feasible_prefix: PrefixCandidate
    last_feasible_prefix: PrefixCandidate

    completed_canonicalization: bool
    trajectory: list  # list[PrefixCandidate], empty when record_full_trajectories=False

    reason: str | None = None


@dataclass
class CliqueSlackOptimizationResult:
    """Optimization result for one scheduled clique."""
    clique_id: int
    ppr_ids: list  # list[int | str]

    depth_budget: int | None  # None = unconstrained (single-clique programme)
    magic_gap_used: int | None

    H_initial: np.ndarray
    initial_tier_id: int
    initial_tier_name: str
    initial_space_cost: float

    selected_seed_id: str
    selected_prefix: PrefixCandidate

    best_space_cost: float
    absolute_space_improvement: float
    relative_space_improvement: float

    completed_canonicalization: bool
    selected_is_identity: bool

    all_seed_results: list  # list[SeedPrefixOptimizationResult]

    status: str
    # "optimized_prefix_selected"
    # "identity_selected"
    # "invalid_clique"
    # "no_budget"

    notes: list = field(default_factory=list)


@dataclass
class QLDPCSlackScheduleOptimizationResult:
    """Schedule-level aggregation of per-clique optimization results."""
    raw_makespan: int
    adjusted_makespan: int  # always equals raw_makespan for this pass

    num_cliques: int

    total_initial_space: float
    total_selected_space: float

    peak_initial_space: float
    peak_selected_space: float

    absolute_total_space_improvement: float
    relative_total_space_improvement: float

    absolute_peak_space_improvement: float
    relative_peak_space_improvement: float

    num_cliques_improved: int
    num_cliques_identity_selected: int
    num_cliques_completed_canonicalization: int
    num_cliques_budget_truncated: int

    clique_results: list  # list[CliqueSlackOptimizationResult]

    output_files: dict = field(default_factory=dict)


# ── Helpers ────────────────────────────────────────────────────────────────────

def pauli_label_to_symplectic_row(label: str, n: int) -> np.ndarray:
    """Convert a Pauli label string (logical order, length n) to a binary [x|z] row."""
    row = np.zeros(2 * n, dtype=np.uint8)
    for q, p in enumerate(label):
        if p in ("X", "Y"):
            row[q] = 1
        if p in ("Z", "Y"):
            row[n + q] = 1
    return row


# Backward-compat alias used internally; prefer pauli_label_to_symplectic_row.
_pauli_label_to_symplectic_row = pauli_label_to_symplectic_row


def build_ppm_h_matrix(
    pauli_labels: list[str],
    num_data_qubits: int,
) -> tuple[np.ndarray, int, list[int], list[int]]:
    """Convert T-PPR data-qubit Pauli labels to a full PPM binary symplectic matrix.

    Each T-PPR is implemented as a PPM: M_i = P_i (data) ⊗ Z_{a_i} (ancilla).
    One dedicated ancilla qubit a_i is appended per generator, carrying Z.
    Canonicalization operates on this full (data + ancilla) matrix.
    Pass ancilla_qubit_indices as frozen_qubit_indices in GreedyCanonicalizationConfig
    to ensure no Clifford column operations (H, S, CNOT) touch the ancilla qubits.

    Parameters
    ----------
    pauli_labels : list[str]
        Data-qubit Pauli strings for each T-PPR in the clique (length num_data_qubits).
    num_data_qubits : int
        Number of data qubits n.

    Returns
    -------
    H : np.ndarray, shape (k, 2*(n+k))
        Binary symplectic PPM matrix [Hx | Hz] over n data + k ancilla qubits.
    total_n : int
        n + k — total qubits (data + ancilla).
    logical_qubit_indices : list[int]
        Indices 0..n-1 (data qubits).
    ancilla_qubit_indices : list[int]
        Indices n..n+k-1 (one ancilla per PPM generator).
    """
    k = len(pauli_labels)
    n = num_data_qubits
    total_n = n + k
    H = np.zeros((k, 2 * total_n), dtype=np.uint8)
    for r, label in enumerate(pauli_labels):
        row_data = pauli_label_to_symplectic_row(label, n)
        H[r, :n] = row_data[:n]                  # X bits for data qubits
        H[r, total_n:total_n + n] = row_data[n:]  # Z bits for data qubits
        H[r, total_n + n + r] = 1                 # Z on dedicated ancilla qubit r
    logical_indices = list(range(n))
    ancilla_indices = list(range(n, total_n))
    return H, total_n, logical_indices, ancilla_indices


# Backward-compat alias.
def _build_clique_H(
    pauli_labels: list[str],
    num_data_qubits: int,
    include_ancilla: bool = True,
) -> tuple[np.ndarray, int, list[int], list[int]]:
    if include_ancilla:
        return build_ppm_h_matrix(pauli_labels, num_data_qubits)
    n = num_data_qubits
    k = len(pauli_labels)
    H = np.zeros((k, 2 * n), dtype=np.uint8)
    for r, label in enumerate(pauli_labels):
        H[r] = pauli_label_to_symplectic_row(label, n)
    return H, n, list(range(n)), []


def _record_to_prefix_candidate(
    rec: CanonicalizationStepRecord,
    seed_id: str,
    is_final: bool,
) -> PrefixCandidate:
    return PrefixCandidate(
        seed_id=seed_id,
        step_index=rec.step_index,
        H_snapshot=rec.H_snapshot.copy(),
        depth=rec.clifford_depth_so_far,
        tier_id=rec.tier_id,
        tier_name=rec.tier_name,
        space_cost=rec.estimated_space,
        time_cost=rec.estimated_time_rounds,
        spacetime_cost=rec.estimated_spacetime_volume,
        num_row_ops_so_far=rec.num_row_ops_so_far,
        num_clifford_ops_so_far=rec.num_clifford_ops_so_far,
        num_1q_ops_so_far=rec.num_1q_ops_so_far,
        num_2q_ops_so_far=rec.num_2q_ops_so_far,
        completed_canonicalization=is_final,
        notes=list(rec.notes),
        operation=rec.operation,
        operation_type=rec.operation_type,
    )


def _candidate_sort_key(
    c: PrefixCandidate,
    tie_break_by_tier: bool,
    tie_break_by_depth: bool,
    tie_break_by_cnot: bool,
) -> tuple:
    """Lexicographic sort key (ascending = better)."""
    space = c.space_cost if not math.isinf(c.space_cost) else 1e18
    tier = c.tier_id if tie_break_by_tier else 0
    depth = c.depth if tie_break_by_depth else 0
    cnot = c.num_2q_ops_so_far if tie_break_by_cnot else 0
    return (space, tier, depth, cnot, c.num_clifford_ops_so_far)


# ── Part C: Depth budget from magic-state slack ────────────────────────────────

def _infer_magic_gap_from_schedule(cpsat_schedule: Any) -> int | None:
    """Infer magic factory gap from supply_by_cycle in CPSATScheduleResult.

    Computes the mean period between consecutive supply events, rounded to int.
    Returns None if the schedule has fewer than 2 supply events.
    """
    supply_by_cycle = getattr(cpsat_schedule, "supply_by_cycle", {})
    cycles = sorted(c for c, cnt in supply_by_cycle.items() if cnt > 0)
    if len(cycles) < 2:
        return None
    gaps = [cycles[i + 1] - cycles[i] for i in range(len(cycles) - 1)]
    return max(1, int(round(sum(gaps) / len(gaps))))


def _extract_clique_start_end_cycles(
    cpsat_schedule: Any,
    clique_demands: list[Any],
) -> tuple[int, int]:
    """Return (min_start_cycle, max_end_cycle) for a group of scheduled demands."""
    starts = [d.start_cycle for d in clique_demands]
    ends = [d.end_cycle for d in clique_demands]
    return min(starts), max(ends)


def compute_clique_depth_budget(
    clique_index: int,
    cpsat_schedule: Any,
    clique_demands: list[Any],
    all_clique_end_cycles: list[int],
    config: QLDPCSlackOptimizationConfig,
    all_clique_start_cycles: list[int] | None = None,
) -> tuple[int, int | None]:
    """Compute the Clifford depth budget for one scheduled clique.

    Returns (D_budget, W_used).

    Convention for per-clique slack (use_per_clique_slack=True):
        The gap between consecutive cliques is shared by the C† of the earlier
        clique and the C of the later clique.  Define:

            W_lhs = start_cycle[i]   - end_cycle[i-1]   (gap before clique i)
            W_rhs = start_cycle[i+1] - end_cycle[i]     (gap after  clique i)

        Each gap is split equally between the two neighbouring canonicalisations,
        so the effective budget seen by clique i is:

            W = W_rhs              for the first clique  (no left neighbour)
            W = W_lhs              for the last  clique  (no right neighbour)
            W = min(W_lhs, W_rhs)  for all middle cliques

        D_budget = floor(slack_fraction_for_canon * W).

    Convention for global magic gap (use_global_magic_gap=True, default):
        W = config.global_magic_gap  if set
            else inferred from mean period between supply events in supply_by_cycle.
    """
    W: int | None = None

    if config.use_global_magic_gap:
        if config.global_magic_gap is not None:
            W = config.global_magic_gap
        else:
            W = _infer_magic_gap_from_schedule(cpsat_schedule)
    elif config.use_per_clique_slack:
        my_start, my_end = _extract_clique_start_end_cycles(cpsat_schedule, clique_demands)
        n_cliques = len(all_clique_end_cycles)

        # W_lhs: gap between end of previous clique and start of this clique
        if clique_index == 0:
            W_lhs = None  # no left neighbour
        else:
            W_lhs = max(0, my_start - all_clique_end_cycles[clique_index - 1])

        # W_rhs: gap between end of this clique and start of next clique
        if clique_index == n_cliques - 1:
            W_rhs = None  # no right neighbour
        elif all_clique_start_cycles is not None:
            W_rhs = max(0, all_clique_start_cycles[clique_index + 1] - my_end)
        else:
            W_rhs = None  # next-start unavailable, ignore rhs

        if W_lhs is None and W_rhs is None:
            # Single-clique programme: no neighbours on either side.
            # Budget is unconstrained; the Clifford overhead is added to makespan.
            return None, None
        elif W_lhs is None:
            W = W_rhs
        elif W_rhs is None:
            W = W_lhs
        else:
            W = min(W_lhs, W_rhs)

        if W is None or W <= 0:
            return 0, W
        # The shared gap is split equally between the two neighbouring
        # canonicalisations (C† of one clique and C of the next), so the
        # budget is always floor(W / 2) — no configurable fraction here.
        D_budget = math.floor(W / 2)
        return max(0, D_budget), W

    if W is None or W <= 0:
        return 0, W

    D_budget = math.floor(config.slack_fraction_for_canon * W)
    return max(0, D_budget), W


def compute_supply_cycle_depth_budgets(
    sorted_start_cycles: list[int],
    factory_period: int,
) -> list[int]:
    """Compute per-clique Clifford depth budgets using supply-cycle splitting.

    Groups cliques by which factory supply cycle they fall in
    (``cycle_idx = floor(start_cycle / factory_period)``), counts ``n`` cliques
    per supply cycle, and assigns every clique in that cycle:

        D_budget = floor(factory_period / (2 * n))

    This gives each clique an equal share of the available canonicalization
    window within its supply cycle.

    Parameters
    ----------
    sorted_start_cycles : list[int]
        Sorted list of clique start cycles (one entry per clique).
    factory_period : int
        Magic-state factory period in EC cycles.

    Returns
    -------
    list[int]
        Per-clique depth budgets, same length and order as *sorted_start_cycles*.
    """
    from collections import defaultdict

    cycle_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, start in enumerate(sorted_start_cycles):
        cycle_to_indices[start // factory_period].append(idx)

    budgets = [0] * len(sorted_start_cycles)
    for indices in cycle_to_indices.values():
        n = len(indices)
        budget = math.floor(factory_period / (2 * n))
        for idx in indices:
            budgets[idx] = budget
    return budgets


# ── Part E: Tier-dependent budget helper + budget-truncated greedy run ─────────

def _tier_depth_budget(
    tier_id: int,
    alpha_by_tier: dict,
    factory_period: int,
    code_distance: int,
) -> int:
    """Clifford depth budget for a given tier under the tier-dependent model.

    budget = (p - r) // (2 * d)   if r != 0
    budget = 0                     if r == 0  (PPM exactly fills its supply periods)

    where r = (alpha * d) % p.
    """
    alpha = alpha_by_tier.get(int(tier_id), math.inf)
    if math.isinf(alpha):
        return 0
    r = int(round(alpha * code_distance)) % factory_period
    return (factory_period - r) // (2 * code_distance) if r != 0 else 0

def run_budget_truncated_greedy_seed(
    H: np.ndarray,
    num_qubits: int,
    canon_config: GreedyCanonicalizationConfig,
    depth_budget: int | None,
    surgery_cost_config: SurgeryCostConfig,
    seed_id: str,
    logical_qubit_indices: list[int] | None = None,
    ancilla_qubit_indices: list[int] | None = None,
    record_full_trajectories: bool = True,
    alpha_by_tier: dict | None = None,
    factory_period: int | None = None,
) -> SeedPrefixOptimizationResult:
    """Run one greedy seed and return the best feasible prefix within budget.

    Uses trace_greedy_canonicalization to step through the algorithm, then
    filters records to those within budget.

    Row operations are free and do not count toward the budget.
    A seed that would exceed the budget returns status="budget_truncated" with
    the best prefix reached before the cutoff — this is not a failed seed.

    Budget modes
    ------------
    Static (default):  filter by ``r.clifford_depth_so_far <= depth_budget``.
    Dynamic:           when alpha_by_tier and factory_period are both provided,
                       each record's budget is computed from its own tier_id:
                           r = (alpha * d) % p
                           budget = (p - r) // (2 * d)  if r != 0  else 0
                       depth_budget is ignored in this mode.
    """
    # Run the full trace (reuses existing canonicalization_trajectory machinery)
    traj = trace_greedy_canonicalization(
        H,
        num_qubits,
        canonicalization_config=canon_config,
        surgery_cost_config=surgery_cost_config,
        logical_qubit_indices=logical_qubit_indices,
        ancilla_qubit_indices=ancilla_qubit_indices,
        record_every_operation=True,
    )

    if not traj.records:
        # Degenerate case: no records produced (e.g. k=0 or validation failure)
        dummy_H = H.copy()
        dummy_cost = estimate_clique_surgery_cost(
            dummy_H, num_qubits, surgery_cost_config,
            logical_qubit_indices, ancilla_qubit_indices,
        )
        dummy = PrefixCandidate(
            seed_id=seed_id, step_index=0, H_snapshot=dummy_H,
            depth=0, tier_id=dummy_cost.tier_id, tier_name=dummy_cost.tier_name,
            space_cost=dummy_cost.estimated_space,
            time_cost=dummy_cost.estimated_time_rounds,
            spacetime_cost=dummy_cost.estimated_spacetime_volume,
            num_row_ops_so_far=0, num_clifford_ops_so_far=0,
            num_1q_ops_so_far=0, num_2q_ops_so_far=0,
            completed_canonicalization=False,
            notes=["no_records_from_tracer"],
        )
        return SeedPrefixOptimizationResult(
            seed_id=seed_id, status="invalid_input", depth_budget=depth_budget,
            initial_candidate=dummy, best_feasible_prefix=dummy,
            last_feasible_prefix=dummy, completed_canonicalization=False,
            trajectory=[], reason=traj.reason,
        )

    # Determine which records are within budget
    final_depth = traj.final_depth or 0
    use_dynamic = alpha_by_tier is not None and factory_period is not None and factory_period > 0
    if use_dynamic:
        d = surgery_cost_config.code_distance
        feasible = [
            r for r in traj.records
            if r.clifford_depth_so_far <= _tier_depth_budget(
                r.tier_id, alpha_by_tier, factory_period, d
            )
        ]
        final_budget = (
            _tier_depth_budget(traj.records[-1].tier_id, alpha_by_tier, factory_period, d)
            if traj.records else 0
        )
        completed = traj.success and final_depth <= final_budget
    else:
        completed = traj.success and (depth_budget is None or final_depth <= depth_budget)
        feasible = [r for r in traj.records
                    if depth_budget is None or r.clifford_depth_so_far <= depth_budget]

    if not feasible:
        # Even the initial record (depth=0) should always be feasible unless budget<0
        feasible = [traj.records[0]]

    # Convert to PrefixCandidates
    last_step = traj.records[-1].step_index
    candidates = [
        _record_to_prefix_candidate(
            r, seed_id,
            is_final=(r.step_index == last_step and traj.success),
        )
        for r in feasible
    ]

    initial_candidate = candidates[0]
    last_feasible = candidates[-1]

    # Select best by minimum space_cost (ignoring inf)
    finite_candidates = [c for c in candidates if not math.isinf(c.space_cost)]
    if not finite_candidates:
        finite_candidates = candidates
    best = min(finite_candidates, key=lambda c: (c.space_cost, c.tier_id, c.depth))

    # Determine status
    if not traj.success:
        status = "invalid_input"
    elif completed:
        status = "completed_canonicalization"
    elif len(feasible) == 1 and traj.records[0].clifford_depth_so_far == 0:
        # Check if ANY clifford op in the trace would exceed budget
        beyond = [r for r in traj.records
                  if depth_budget is not None and r.clifford_depth_so_far > depth_budget]
        status = "no_ops_within_budget" if beyond else "budget_truncated"
    else:
        status = "budget_truncated"

    trajectory_out = candidates if record_full_trajectories else []

    return SeedPrefixOptimizationResult(
        seed_id=seed_id,
        status=status,
        depth_budget=depth_budget,
        initial_candidate=initial_candidate,
        best_feasible_prefix=best,
        last_feasible_prefix=last_feasible,
        completed_canonicalization=completed,
        trajectory=trajectory_out,
        reason=traj.reason,
    )


# ── Seed configuration factory ─────────────────────────────────────────────────

def _make_deterministic_seed_configs(
    H: np.ndarray,
    rng: np.random.Generator,
    frozen_qubit_indices: frozenset | None = None,
) -> list[tuple[str, np.ndarray, GreedyCanonicalizationConfig]]:
    """Return list of (seed_id, H_input, canon_config) for deterministic seeds."""
    _frozen = frozenset(frozen_qubit_indices) if frozen_qubit_indices else frozenset()
    seeds = []

    def _add(sid, h, **kwargs):
        cfg = GreedyCanonicalizationConfig(frozen_qubit_indices=_frozen, **kwargs)
        seeds.append((sid, h, cfg))

    H_rev = H[::-1].copy()

    # 1. Default: low-weight row, low-depth pivot, swaps allowed
    _add("det_default", H.copy(),
         prefer_low_weight_rows=True, prefer_low_depth_pivots=True, allow_row_swaps=True)

    # 2. Max-weight row first
    _add("det_max_weight_row", H.copy(),
         prefer_low_weight_rows=False, prefer_low_depth_pivots=True, allow_row_swaps=True)

    # 3. Natural row order (no swaps), low-weight selection within position
    _add("det_natural_order", H.copy(),
         prefer_low_weight_rows=True, prefer_low_depth_pivots=True, allow_row_swaps=False)

    # 4. Reverse row order, no swaps
    _add("det_reverse_order", H_rev,
         prefer_low_weight_rows=True, prefer_low_depth_pivots=True, allow_row_swaps=False)

    # 5. Max-weight, no swaps
    _add("det_max_weight_no_swap", H.copy(),
         prefer_low_weight_rows=False, prefer_low_depth_pivots=True, allow_row_swaps=False)

    # 6. No depth preference (pivot qubit chosen by index, not depth)
    _add("det_no_depth_pref", H.copy(),
         prefer_low_weight_rows=True, prefer_low_depth_pivots=False, allow_row_swaps=True)

    # 7. Max-weight, no depth preference
    _add("det_max_weight_no_depth", H.copy(),
         prefer_low_weight_rows=False, prefer_low_depth_pivots=False, allow_row_swaps=True)

    # 8. Reverse order, max-weight row
    _add("det_reverse_max_weight", H_rev,
         prefer_low_weight_rows=False, prefer_low_depth_pivots=True, allow_row_swaps=False)

    # 9. No preferences at all (greedy but no tie-breaking)
    _add("det_no_pref", H.copy(),
         prefer_low_weight_rows=False, prefer_low_depth_pivots=False, allow_row_swaps=False)

    return seeds


def _make_random_seed_configs(
    H: np.ndarray,
    num_seeds: int,
    rng: np.random.Generator,
    frozen_qubit_indices: frozenset | None = None,
) -> list[tuple[str, np.ndarray, GreedyCanonicalizationConfig]]:
    """Return list of (seed_id, H_permuted, canon_config) for random seeds.

    Each random seed randomly permutes the rows of H, giving the greedy
    canonicalizer a different initial row ordering to explore.
    """
    _frozen = frozenset(frozen_qubit_indices) if frozen_qubit_indices else frozenset()
    seeds = []
    k = H.shape[0]
    for i in range(num_seeds):
        perm = rng.permutation(k)
        H_perm = H[perm].copy()
        prefer_depth = (i % 2 == 0)
        cfg = GreedyCanonicalizationConfig(
            prefer_low_weight_rows=True,
            prefer_low_depth_pivots=prefer_depth,
            allow_row_swaps=True,
            frozen_qubit_indices=_frozen,
        )
        seeds.append((f"rand_{i:03d}", H_perm, cfg))
    return seeds


# ── Part F: Multi-start local clique optimization ─────────────────────────────

def optimize_clique_space_with_slack(
    H: np.ndarray,
    num_qubits: int,
    clique_id: int,
    ppr_ids: list,
    depth_budget: int | None,
    config: QLDPCSlackOptimizationConfig,
    surgery_cost_config: SurgeryCostConfig,
    magic_gap_used: int | None = None,
    logical_qubit_indices: list[int] | None = None,
    ancilla_qubit_indices: list[int] | None = None,
    deadline: float | None = None,
    alpha_by_tier: dict | None = None,
    factory_period: int | None = None,
) -> CliqueSlackOptimizationResult:
    """Multi-start QLDPC space optimizer for one scheduled clique.

    Runs up to (num_deterministic + config.num_random_seeds) seeds, each
    budget-truncated to depth_budget Clifford layers. Selects the seed whose
    best feasible prefix has the lowest space cost (with tier/depth/cnot
    tie-breaking). Never changes the CP-SAT schedule.

    depth_budget=None means unconstrained (single-clique programme — full
    canonicalization is allowed; the Clifford overhead is added to makespan).
    """
    notes: list[str] = []

    # Validate input
    if H.ndim != 2 or H.shape[1] != 2 * num_qubits:
        initial_cost = estimate_clique_surgery_cost(H, num_qubits, surgery_cost_config)
        dummy = PrefixCandidate(
            seed_id="none", step_index=0, H_snapshot=H.copy(), depth=0,
            tier_id=initial_cost.tier_id, tier_name=initial_cost.tier_name,
            space_cost=initial_cost.estimated_space,
            time_cost=initial_cost.estimated_time_rounds,
            spacetime_cost=initial_cost.estimated_spacetime_volume,
            num_row_ops_so_far=0, num_clifford_ops_so_far=0,
            num_1q_ops_so_far=0, num_2q_ops_so_far=0,
            completed_canonicalization=False, notes=["invalid_H_shape"],
        )
        return CliqueSlackOptimizationResult(
            clique_id=clique_id, ppr_ids=ppr_ids, depth_budget=depth_budget,
            magic_gap_used=magic_gap_used, H_initial=H.copy(),
            initial_tier_id=initial_cost.tier_id, initial_tier_name=initial_cost.tier_name,
            initial_space_cost=initial_cost.estimated_space,
            selected_seed_id="none", selected_prefix=dummy,
            best_space_cost=initial_cost.estimated_space,
            absolute_space_improvement=0.0, relative_space_improvement=0.0,
            completed_canonicalization=False, selected_is_identity=True,
            all_seed_results=[], status="invalid_clique",
            notes=["invalid_H_shape"],
        )

    # Initial cost
    initial_cost = estimate_clique_surgery_cost(
        H, num_qubits, surgery_cost_config, logical_qubit_indices, ancilla_qubit_indices,
    )

    # With dynamic budget, check if the initial tier already gives zero budget
    _use_dynamic = alpha_by_tier is not None and factory_period is not None and factory_period > 0
    if _use_dynamic and depth_budget is None:
        _init_budget = _tier_depth_budget(
            initial_cost.tier_id, alpha_by_tier, factory_period,
            surgery_cost_config.code_distance,
        )
        if _init_budget <= 0:
            depth_budget = 0  # fall through to zero-budget early exit below

    if depth_budget is not None and depth_budget <= 0:
        initial_prefix = PrefixCandidate(
            seed_id="identity", step_index=0, H_snapshot=H.copy(), depth=0,
            tier_id=initial_cost.tier_id, tier_name=initial_cost.tier_name,
            space_cost=initial_cost.estimated_space,
            time_cost=initial_cost.estimated_time_rounds,
            spacetime_cost=initial_cost.estimated_spacetime_volume,
            num_row_ops_so_far=0, num_clifford_ops_so_far=0,
            num_1q_ops_so_far=0, num_2q_ops_so_far=0,
            completed_canonicalization=False, notes=["zero_budget"],
        )
        return CliqueSlackOptimizationResult(
            clique_id=clique_id, ppr_ids=ppr_ids, depth_budget=0,
            magic_gap_used=magic_gap_used, H_initial=H.copy(),
            initial_tier_id=initial_cost.tier_id, initial_tier_name=initial_cost.tier_name,
            initial_space_cost=initial_cost.estimated_space,
            selected_seed_id="identity", selected_prefix=initial_prefix,
            best_space_cost=initial_cost.estimated_space,
            absolute_space_improvement=0.0, relative_space_improvement=0.0,
            completed_canonicalization=False, selected_is_identity=True,
            all_seed_results=[], status="no_budget", notes=["depth_budget_zero"],
        )

    # Build seed list
    rng = np.random.default_rng(config.random_seed + clique_id)
    all_seed_specs: list[tuple[str, np.ndarray, GreedyCanonicalizationConfig]] = []

    _frozen = frozenset(ancilla_qubit_indices) if ancilla_qubit_indices else frozenset()

    if config.include_deterministic_seeds:
        all_seed_specs.extend(_make_deterministic_seed_configs(H, rng, frozen_qubit_indices=_frozen))

    if config.num_random_seeds > 0:
        all_seed_specs.extend(_make_random_seed_configs(H, config.num_random_seeds, rng, frozen_qubit_indices=_frozen))

    # Run all seeds
    seed_results: list[SeedPrefixOptimizationResult] = []
    for seed_id, H_seed, canon_cfg in all_seed_specs:
        if deadline is not None and time.monotonic() >= deadline:
            notes.append("canon_timeout_exceeded")
            break
        sr = run_budget_truncated_greedy_seed(
            H_seed, num_qubits, canon_cfg, depth_budget, surgery_cost_config,
            seed_id=seed_id,
            logical_qubit_indices=logical_qubit_indices,
            ancilla_qubit_indices=ancilla_qubit_indices,
            record_full_trajectories=config.record_full_trajectories,
            alpha_by_tier=alpha_by_tier,
            factory_period=factory_period,
        )
        seed_results.append(sr)

    # Collect all best feasible prefixes from all seeds
    all_best: list[PrefixCandidate] = [sr.best_feasible_prefix for sr in seed_results]

    # Apply optional filters
    def _passes_filters(c: PrefixCandidate) -> bool:
        if config.max_allowed_tier is not None and c.tier_id > config.max_allowed_tier:
            return False
        if config.max_allowed_space is not None and c.space_cost > config.max_allowed_space:
            return False
        return True

    filtered = [c for c in all_best if _passes_filters(c)]
    if not filtered:
        filtered = all_best  # relax filters if nothing passes
        notes.append("filters_relaxed_no_candidates_passed")

    # Select best by lexicographic key
    selected = min(
        filtered,
        key=lambda c: _candidate_sort_key(
            c, config.tie_break_by_tier, config.tie_break_by_depth,
            config.tie_break_by_cnot_count,
        ),
    )

    # Determine if identity was selected (no improvement over initial)
    initial_space = initial_cost.estimated_space
    selected_is_identity = (selected.depth == 0 and selected.num_clifford_ops_so_far == 0)

    abs_improvement = initial_space - selected.space_cost
    if initial_space > 0 and not math.isinf(initial_space):
        rel_improvement = abs_improvement / initial_space
    else:
        rel_improvement = 0.0

    completed_any = any(sr.completed_canonicalization for sr in seed_results)
    budget_truncated_any = any(
        sr.status == "budget_truncated" for sr in seed_results
    )

    if selected_is_identity:
        status = "identity_selected"
    else:
        status = "optimized_prefix_selected"

    return CliqueSlackOptimizationResult(
        clique_id=clique_id,
        ppr_ids=ppr_ids,
        depth_budget=depth_budget,
        magic_gap_used=magic_gap_used,
        H_initial=H.copy(),
        initial_tier_id=initial_cost.tier_id,
        initial_tier_name=initial_cost.tier_name,
        initial_space_cost=initial_space,
        selected_seed_id=selected.seed_id,
        selected_prefix=selected,
        best_space_cost=selected.space_cost,
        absolute_space_improvement=abs_improvement,
        relative_space_improvement=rel_improvement,
        completed_canonicalization=completed_any,
        selected_is_identity=selected_is_identity,
        all_seed_results=seed_results,
        status=status,
        notes=notes,
    )


# ── Part H: Integrate after existing CP-SAT schedule ──────────────────────────

def _group_demands_by_cycle(cpsat_schedule: Any) -> dict[int, list[Any]]:
    """Group scheduled demands by start_cycle to identify co-scheduled cliques."""
    groups: dict[int, list[Any]] = {}
    for demand in cpsat_schedule.scheduled_demands:
        c = demand.start_cycle
        groups.setdefault(c, []).append(demand)
    return groups


def _demand_to_pauli_label(demand: Any, num_data_qubits: int) -> str:
    """Extract data-qubit Pauli label from a ScheduledTPPR.

    Uses demand.pauli_label if available. Falls back to all-I if absent.
    """
    label = getattr(demand, "pauli_label", None)
    if label and len(label) == num_data_qubits:
        return label
    if label and len(label) > 0:
        # Pad or truncate to num_data_qubits
        return (label + "I" * num_data_qubits)[:num_data_qubits]
    return "I" * num_data_qubits


def _canon_worker(args: tuple) -> CliqueSlackOptimizationResult:
    """Module-level worker for ProcessPoolExecutor — unpacks args and calls canon."""
    (H, total_n, clique_idx, ppr_ids, D_budget, qldpc_config, surgery_cost_config,
     W_used, logical_indices, ancilla_indices, deadline, alpha_by_tier, fp,
     per_clique_seconds) = args
    # Per-clique deadline: computed fresh here so parallel workers get a full budget
    if per_clique_seconds is not None:
        pc_deadline = time.monotonic() + per_clique_seconds
        deadline = pc_deadline if deadline is None else min(deadline, pc_deadline)
    return optimize_clique_space_with_slack(
        H, total_n, clique_idx, ppr_ids, D_budget, qldpc_config,
        surgery_cost_config,
        magic_gap_used=W_used,
        logical_qubit_indices=logical_indices,
        ancilla_qubit_indices=ancilla_indices,
        deadline=deadline,
        alpha_by_tier=alpha_by_tier,
        factory_period=fp,
    )


def run_qldpc_slack_space_optimization_on_schedule(
    cpsat_schedule: Any,
    qldpc_config: QLDPCSlackOptimizationConfig,
    surgery_cost_config: SurgeryCostConfig | None = None,
    num_data_qubits: int | None = None,
) -> QLDPCSlackScheduleOptimizationResult:
    """Run the QLDPC slack-bounded space optimizer over all scheduled cliques.

    Does NOT modify cpsat_schedule. adjusted_makespan always equals raw_makespan.

    Parameters
    ----------
    cpsat_schedule : CPSATScheduleResult
        Output of solve_cp_sat_schedule.
    qldpc_config : QLDPCSlackOptimizationConfig
        Optimization configuration. Must have enabled=True to do real work.
    surgery_cost_config : SurgeryCostConfig | None
        QLDPC surgery cost model. Uses defaults if None.
    num_data_qubits : int | None
        Number of data qubits. Inferred from demand support/label if None.
    """
    if surgery_cost_config is None:
        surgery_cost_config = SurgeryCostConfig()

    raw_makespan = getattr(cpsat_schedule, "makespan_cycles", 0) or 0

    if not qldpc_config.enabled:
        # Return trivial result with no optimization
        return QLDPCSlackScheduleOptimizationResult(
            raw_makespan=raw_makespan,
            adjusted_makespan=raw_makespan,
            num_cliques=0,
            total_initial_space=0.0, total_selected_space=0.0,
            peak_initial_space=0.0, peak_selected_space=0.0,
            absolute_total_space_improvement=0.0, relative_total_space_improvement=0.0,
            absolute_peak_space_improvement=0.0, relative_peak_space_improvement=0.0,
            num_cliques_improved=0, num_cliques_identity_selected=0,
            num_cliques_completed_canonicalization=0, num_cliques_budget_truncated=0,
            clique_results=[], output_files={},
        )

    # Group demands into cliques (co-scheduled at the same start_cycle)
    demand_groups = _group_demands_by_cycle(cpsat_schedule)
    sorted_cycles = sorted(demand_groups.keys())

    # Infer num_data_qubits from demands if not given
    if num_data_qubits is None:
        all_supports = [
            d.support for d in cpsat_schedule.scheduled_demands
            if hasattr(d, "support") and d.support
        ]
        all_labels = [
            d.pauli_label for d in cpsat_schedule.scheduled_demands
            if getattr(d, "pauli_label", None)
        ]
        if all_labels:
            num_data_qubits = max(len(lbl) for lbl in all_labels)
        elif all_supports:
            num_data_qubits = max(max(s) for s in all_supports) + 1
        else:
            num_data_qubits = 1

    # Build per-clique start/end lists for per-clique slack computation
    clique_start_cycles = []
    clique_end_cycles = []
    for cy in sorted_cycles:
        demands = demand_groups[cy]
        start_cy, end_cy = _extract_clique_start_end_cycles(cpsat_schedule, demands)
        clique_start_cycles.append(start_cy)
        clique_end_cycles.append(end_cy)

    # Infer global magic gap once if needed
    W_global: int | None = None
    if qldpc_config.use_global_magic_gap:
        if qldpc_config.global_magic_gap is not None:
            W_global = qldpc_config.global_magic_gap
        else:
            W_global = _infer_magic_gap_from_schedule(cpsat_schedule)

    # Pre-compute supply-cycle budgets if requested
    supply_cycle_budgets: list[int] | None = None
    if qldpc_config.use_supply_cycle_split and qldpc_config.factory_period is not None:
        supply_cycle_budgets = compute_supply_cycle_depth_budgets(
            clique_start_cycles, qldpc_config.factory_period
        )

    # Compute shared deadline for the entire canonicalization pass
    _canon_deadline: float | None = None
    if qldpc_config.max_canon_time_seconds is not None:
        _canon_deadline = time.monotonic() + qldpc_config.max_canon_time_seconds

    # Hoist alpha_by_tier computation (same for every clique)
    _alpha_by_tier: dict | None = None
    _fp: int | None = None
    if qldpc_config.use_tier_dependent_budget and qldpc_config.factory_period:
        _alpha_by_tier = build_alpha_by_tier(surgery_cost_config)
        _fp = qldpc_config.factory_period

    _per_clique_seconds = qldpc_config.max_canon_time_per_clique_seconds

    # Pre-compute per-clique arguments (serial, fast)
    clique_args: list[tuple] = []
    for clique_idx, cy in enumerate(sorted_cycles):
        demands = demand_groups[cy]
        ppr_ids = [getattr(d, "demand_id", str(i)) for i, d in enumerate(demands)]
        pauli_labels = [_demand_to_pauli_label(d, num_data_qubits) for d in demands]
        H, total_n, logical_indices, ancilla_indices = build_ppm_h_matrix(
            pauli_labels, num_data_qubits,
        )
        if supply_cycle_budgets is not None:
            D_budget = supply_cycle_budgets[clique_idx]
            W_used = qldpc_config.factory_period
        else:
            D_budget, W_used = compute_clique_depth_budget(
                clique_idx, cpsat_schedule, demands, clique_end_cycles, qldpc_config,
                all_clique_start_cycles=clique_start_cycles,
            )
        clique_args.append((
            H, total_n, clique_idx, ppr_ids, D_budget, qldpc_config,
            surgery_cost_config, W_used, logical_indices, ancilla_indices,
            _canon_deadline, _alpha_by_tier, _fp, _per_clique_seconds,
        ))

    # Dispatch: serial (num_workers=1, default) preserves deadline skip;
    # parallel uses ProcessPoolExecutor — all cliques start simultaneously.
    clique_results: list[CliqueSlackOptimizationResult] = []
    if not clique_args:
        pass
    elif qldpc_config.num_workers <= 1:
        for args in clique_args:
            if _canon_deadline is not None and time.monotonic() >= _canon_deadline:
                break
            clique_results.append(_canon_worker(args))
    else:
        n_workers = min(qldpc_config.num_workers, len(clique_args), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            clique_results = list(executor.map(_canon_worker, clique_args))

    # Aggregate metrics
    initial_spaces = [r.initial_space_cost for r in clique_results
                      if not math.isinf(r.initial_space_cost)]
    selected_spaces = [r.best_space_cost for r in clique_results
                       if not math.isinf(r.best_space_cost)]

    total_init = sum(initial_spaces)
    total_sel = sum(selected_spaces)
    peak_init = max(initial_spaces) if initial_spaces else 0.0
    peak_sel = max(selected_spaces) if selected_spaces else 0.0

    abs_total = total_init - total_sel
    rel_total = (abs_total / total_init) if total_init > 0 else 0.0
    abs_peak = peak_init - peak_sel
    rel_peak = (abs_peak / peak_init) if peak_init > 0 else 0.0

    num_improved = sum(1 for r in clique_results if r.absolute_space_improvement > 1e-9)
    num_identity = sum(1 for r in clique_results if r.selected_is_identity)
    num_completed = sum(1 for r in clique_results if r.completed_canonicalization)
    num_truncated = sum(
        1 for r in clique_results
        if any(sr.status == "budget_truncated" for sr in r.all_seed_results)
    )

    # For a single-clique programme the canon circuit (depth D) runs before and
    # after the PPM block, adding 2*D EC cycles to the makespan.  For multi-clique
    # programmes the Clifford overhead fits inside the inter-clique gaps.
    if len(clique_results) == 1 and clique_results[0].depth_budget is None:
        _selected_depth = clique_results[0].selected_prefix.depth
        adjusted_makespan = raw_makespan + 2 * _selected_depth
    else:
        adjusted_makespan = raw_makespan

    schedule_result = QLDPCSlackScheduleOptimizationResult(
        raw_makespan=raw_makespan,
        adjusted_makespan=adjusted_makespan,
        num_cliques=len(clique_results),
        total_initial_space=total_init,
        total_selected_space=total_sel,
        peak_initial_space=peak_init,
        peak_selected_space=peak_sel,
        absolute_total_space_improvement=abs_total,
        relative_total_space_improvement=rel_total,
        absolute_peak_space_improvement=abs_peak,
        relative_peak_space_improvement=rel_peak,
        num_cliques_improved=num_improved,
        num_cliques_identity_selected=num_identity,
        num_cliques_completed_canonicalization=num_completed,
        num_cliques_budget_truncated=num_truncated,
        clique_results=clique_results,
    )

    # Optional file output
    output_files: dict[str, str] = {}
    if qldpc_config.save_csv or qldpc_config.save_json:
        os.makedirs(qldpc_config.output_dir, exist_ok=True)

    if qldpc_config.save_csv:
        csv_path = os.path.join(qldpc_config.output_dir, "qldpc_slack_results.csv")
        save_qldpc_slack_results_csv(schedule_result, csv_path)
        output_files["csv"] = csv_path

    if qldpc_config.save_json:
        json_path = os.path.join(qldpc_config.output_dir, "qldpc_slack_results.json")
        save_qldpc_slack_results_json(schedule_result, json_path)
        output_files["json"] = json_path

    schedule_result.output_files = output_files
    return schedule_result


# ── Part J: Export functions ───────────────────────────────────────────────────

def save_qldpc_slack_results_csv(
    result: QLDPCSlackScheduleOptimizationResult,
    path: str,
) -> None:
    """Save one row per clique to a CSV file."""
    import csv
    rows = []
    for r in result.clique_results:
        sp = r.selected_prefix
        rows.append({
            "clique_id": r.clique_id,
            "ppr_ids": "|".join(str(p) for p in r.ppr_ids),
            "depth_budget": r.depth_budget,
            "selected_seed_id": r.selected_seed_id,
            "status": r.status,
            "completed_canonicalization": r.completed_canonicalization,
            "selected_is_identity": r.selected_is_identity,
            "initial_tier_id": r.initial_tier_id,
            "initial_tier_name": r.initial_tier_name,
            "selected_tier_id": sp.tier_id,
            "selected_tier_name": sp.tier_name,
            "initial_space_cost": r.initial_space_cost,
            "selected_space_cost": r.best_space_cost,
            "absolute_space_improvement": r.absolute_space_improvement,
            "relative_space_improvement": r.relative_space_improvement,
            "selected_depth": sp.depth,
            "selected_step_index": sp.step_index,
            "num_row_ops_so_far": sp.num_row_ops_so_far,
            "num_clifford_ops_so_far": sp.num_clifford_ops_so_far,
            "num_1q_ops_so_far": sp.num_1q_ops_so_far,
            "num_2q_ops_so_far": sp.num_2q_ops_so_far,
        })

    if not rows:
        return

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_qldpc_slack_results_json(
    result: QLDPCSlackScheduleOptimizationResult,
    path: str,
    record_trajectories: bool = False,
) -> None:
    """Save schedule-level results plus per-clique data to a JSON file."""

    def _prefix_dict(p: PrefixCandidate) -> dict:
        return {
            "seed_id": p.seed_id,
            "step_index": p.step_index,
            "depth": p.depth,
            "tier_id": p.tier_id,
            "tier_name": p.tier_name,
            "space_cost": p.space_cost if not math.isinf(p.space_cost) else None,
            "time_cost": p.time_cost if not math.isinf(p.time_cost) else None,
            "spacetime_cost": p.spacetime_cost if not math.isinf(p.spacetime_cost) else None,
            "num_row_ops_so_far": p.num_row_ops_so_far,
            "num_clifford_ops_so_far": p.num_clifford_ops_so_far,
            "num_1q_ops_so_far": p.num_1q_ops_so_far,
            "num_2q_ops_so_far": p.num_2q_ops_so_far,
            "completed_canonicalization": p.completed_canonicalization,
        }

    def _clique_dict(r: CliqueSlackOptimizationResult) -> dict:
        d = {
            "clique_id": r.clique_id,
            "ppr_ids": [str(p) for p in r.ppr_ids],
            "depth_budget": r.depth_budget,
            "magic_gap_used": r.magic_gap_used,
            "H_initial": r.H_initial.tolist(),
            "initial_tier_id": r.initial_tier_id,
            "initial_tier_name": r.initial_tier_name,
            "initial_space_cost": r.initial_space_cost,
            "selected_seed_id": r.selected_seed_id,
            "selected_prefix": _prefix_dict(r.selected_prefix),
            "H_selected": r.selected_prefix.H_snapshot.tolist(),
            "best_space_cost": r.best_space_cost,
            "absolute_space_improvement": r.absolute_space_improvement,
            "relative_space_improvement": r.relative_space_improvement,
            "completed_canonicalization": r.completed_canonicalization,
            "selected_is_identity": r.selected_is_identity,
            "status": r.status,
            "notes": r.notes,
        }
        if record_trajectories:
            d["seed_results"] = [
                {
                    "seed_id": sr.seed_id,
                    "status": sr.status,
                    "completed_canonicalization": sr.completed_canonicalization,
                    "best_feasible_prefix": _prefix_dict(sr.best_feasible_prefix),
                    "trajectory_length": len(sr.trajectory),
                }
                for sr in r.all_seed_results
            ]
        return d

    payload = {
        "raw_makespan": result.raw_makespan,
        "adjusted_makespan": result.adjusted_makespan,
        "num_cliques": result.num_cliques,
        "total_initial_space": result.total_initial_space,
        "total_selected_space": result.total_selected_space,
        "peak_initial_space": result.peak_initial_space,
        "peak_selected_space": result.peak_selected_space,
        "absolute_total_space_improvement": result.absolute_total_space_improvement,
        "relative_total_space_improvement": result.relative_total_space_improvement,
        "absolute_peak_space_improvement": result.absolute_peak_space_improvement,
        "relative_peak_space_improvement": result.relative_peak_space_improvement,
        "num_cliques_improved": result.num_cliques_improved,
        "num_cliques_identity_selected": result.num_cliques_identity_selected,
        "num_cliques_completed_canonicalization": result.num_cliques_completed_canonicalization,
        "num_cliques_budget_truncated": result.num_cliques_budget_truncated,
        "clique_results": [_clique_dict(r) for r in result.clique_results],
    }

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


# ── Convenience: standalone clique optimizer (no CP-SAT schedule needed) ──────

def optimize_standalone_clique(
    H: np.ndarray,
    num_qubits: int,
    depth_budget: int | None,
    config: QLDPCSlackOptimizationConfig | None = None,
    surgery_cost_config: SurgeryCostConfig | None = None,
    logical_qubit_indices: list[int] | None = None,
    ancilla_qubit_indices: list[int] | None = None,
    clique_id: int = 0,
) -> CliqueSlackOptimizationResult:
    """Optimize a single clique without a CP-SAT schedule.

    Useful for testing, notebooks, and standalone diagnostics.
    """
    if config is None:
        config = QLDPCSlackOptimizationConfig(enabled=True)
    if surgery_cost_config is None:
        surgery_cost_config = SurgeryCostConfig()
    k = H.shape[0]
    ppr_ids = list(range(k))
    return optimize_clique_space_with_slack(
        H, num_qubits, clique_id, ppr_ids, depth_budget, config,
        surgery_cost_config,
        logical_qubit_indices=logical_qubit_indices,
        ancilla_qubit_indices=ancilla_qubit_indices,
    )

"""cp_sat_scheduler.py

CP-SAT scheduler for non-Clifford PPR (T-gate) demands in EC-cycle time.

Takes EC-demand objects, dependency/support constraint graphs from the second-pass
PPR sequence, and magic-state supply tokens; schedules T-PPRs to minimize makespan.

Pipeline position::

    circuit
        -> first_pass_ppr (gate expansion)
        -> policy_a_refined / second_pass_commutation (algebraic rewriting)
        -> ec_demand_pass (EC-cycle timing for non-Clifford PPRs)
        -> ppr_constraint_graphs (dependency, anticommutation, support edges)
        -> magic_state_supply (supply tokens)
        -> solve_cp_sat_schedule()          <-- this module

Usage::

    import ec_demand_pass as ec
    import ppr_constraint_graphs as cg
    from magic_state_supply import SimpleMagicFactoryConfig, generate_simple_magic_supply
    from cp_sat_scheduler import CPSATSchedulerConfig, solve_cp_sat_schedule

    ec_program = ec.run_first_second_then_ec_demand(circuit)
    graphs     = cg.build_ppr_constraint_graphs(ec_program.flat_sequence)
    supply     = generate_simple_magic_supply(SimpleMagicFactoryConfig(num_factories=2))
    config     = CPSATSchedulerConfig()
    result     = solve_cp_sat_schedule(ec_program, graphs, supply, config=config)
    print_schedule_summary(result)

OR-Tools dependency::

    pip install ortools

Not implemented in this module:
    - Finite buffer dynamics (buffer_capacity stored but not enforced).
    - Token assignment for architectures with heterogeneous magic-state types
      beyond simple string equality.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt

try:
    from ortools.sat.python import cp_model as _cp_model
except ImportError as _ort_err:
    raise ImportError(
        "OR-Tools is required for the CP-SAT scheduler.\n"
        "Install it with:  pip install ortools"
    ) from _ort_err

import ec_demand_pass as ec
import ppr_constraint_graphs as cg
from magic_state_supply import (
    MagicSupplyProfile, MagicSupplyToken,
    SimpleMagicFactoryConfig, generate_simple_magic_supply,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class CPSATSchedulerConfig:
    """Configuration for the CP-SAT T-PPR scheduler.

    horizon_cycles         : Upper bound on EC cycles.  None → auto-compute.
    objective              : "makespan_then_earliest" (minimize W*Tmax + sum(s_i))
                             or "makespan_only".
    makespan_weight        : W coefficient ensuring makespan dominates the sum.
    enforce_dependency_constraints : Add s_j >= e_i for dependency edges.
    enforce_support_constraints    : Add NoOverlap per logical qubit.
    enforce_magic_token_constraints: Add token assignment/readiness constraints.
    use_per_qubit_no_overlap       : Prefer per-qubit NoOverlap (vs pairwise).
    max_solve_time_seconds : OR-Tools wall-clock time limit.
    num_search_workers     : CP-SAT parallel search threads.
    require_optimal        : Raise CPSATSchedulerError if status != OPTIMAL.
    verbose                : Print CP-SAT search log.
    log_constraints        : Append constraint logs to result.logs.
    allow_generic_magic_type: T_MAGIC tokens satisfy any T-like demand type.
    assume_identical_factories: All factories are identical (same period, same
                                batch size, same latency).  Replaces one BoolVar
                                per (demand, token) with one per (demand, supply-slot),
                                reducing model size by a factor of F.  The extracted
                                schedule is equivalent; greedy token assignment fills
                                ScheduledTPPR fields with real token IDs.  Use this
                                when using SimpleMagicFactoryConfig with uniform
                                period_cycles and batch_size=1.
    resource_constraint_mode : How to enforce support constraints.
        "support_no_overlap"  (default) — NoOverlap per logical qubit (original behavior).
        "port_pressure"       — Cumulative X/Z port budget per logical qubit.
        "relaxed_for_shuffle" — No resource constraints; used before clique shuffling.
        "commutativity_only"  — No support constraints; only anticommutation dependency
                                ordering is enforced.  Correct for PPM cliques where
                                overlapping qubit support within a clique is allowed.
    x_port_budget          : Max simultaneous X-port accesses per qubit (port_pressure mode).
    z_port_budget          : Max simultaneous Z-port accesses per qubit (port_pressure mode).
    no_good_cuts           : Forbidden start-time tuples for schedule enumeration.
                             Set automatically by enumerate_cpsat_schedules.
    """
    horizon_cycles: int | None = None

    objective: str = "makespan_then_earliest"
    makespan_weight: int = 1_000_000

    enforce_dependency_constraints: bool = True
    enforce_support_constraints: bool = True
    enforce_magic_token_constraints: bool = True

    use_per_qubit_no_overlap: bool = True

    max_solve_time_seconds: float = 30.0
    num_search_workers: int = 8

    require_optimal: bool = False
    verbose: bool = False
    log_constraints: bool = True

    allow_generic_magic_type: bool = True
    assume_identical_factories: bool = False

    resource_constraint_mode: str = "support_no_overlap"
    x_port_budget: int = 2
    z_port_budget: int = 2

    # No-good cuts for schedule enumeration (list of forbidden start-time tuples).
    # Each entry is a tuple of int start times, one per demand in order.
    # Built up by enumerate_cpsat_schedules; callers should not set this directly.
    no_good_cuts: list = field(default_factory=list)

    # Layer no-good cuts for shuffle-aware scheduling.
    # Each entry is (demand_indices: tuple[int,...], cycle: int | None).
    # demand_indices are indices into ec_program.demands (stable across reruns).
    # cycle=None forbids the subset from co-scheduling in ANY cycle.
    # Set by solve_shuffle_aware_schedule; callers should not set this directly.
    layer_no_good_cuts: list = field(default_factory=list)

    # Optional cap on maximum demands per EC cycle.
    # Useful as a computational guardrail when using the clique shuffler's
    # exact method, which is expensive for large layers.
    max_layer_size_cap: int | None = None

    def validate(self) -> None:
        if self.max_solve_time_seconds <= 0:
            raise CPSATSchedulerError(
                f"max_solve_time_seconds must be > 0, got {self.max_solve_time_seconds}"
            )
        if self.num_search_workers < 1:
            raise CPSATSchedulerError(
                f"num_search_workers must be >= 1, got {self.num_search_workers}"
            )
        if self.horizon_cycles is not None and self.horizon_cycles <= 0:
            raise CPSATSchedulerError(
                f"horizon_cycles must be > 0 when provided, got {self.horizon_cycles}"
            )
        if self.objective not in ("makespan_then_earliest", "makespan_only"):
            raise CPSATSchedulerError(
                f"objective must be 'makespan_then_earliest' or 'makespan_only', "
                f"got {self.objective!r}"
            )
        _VALID_MODES = {"support_no_overlap", "port_pressure", "relaxed_for_shuffle", "commutativity_only"}
        if self.resource_constraint_mode not in _VALID_MODES:
            raise CPSATSchedulerError(
                f"resource_constraint_mode must be one of {_VALID_MODES}, "
                f"got {self.resource_constraint_mode!r}"
            )
        if self.x_port_budget < 1:
            raise CPSATSchedulerError(
                f"x_port_budget must be >= 1, got {self.x_port_budget}"
            )
        if self.z_port_budget < 1:
            raise CPSATSchedulerError(
                f"z_port_budget must be >= 1, got {self.z_port_budget}"
            )
        if self.max_layer_size_cap is not None and self.max_layer_size_cap < 1:
            raise CPSATSchedulerError(
                f"max_layer_size_cap must be >= 1 when provided, got {self.max_layer_size_cap}"
            )


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ScheduledTPPR:
    """One scheduled non-Clifford PPR demand.

    Fields
    ------
    demand_id / ppr_id    : Demand ID from ECDemandProgram; node ppr_id from graphs.
    start_cycle / end_cycle / duration_cycles : Scheduled EC-cycle window.
    assigned_token_id     : Token from MagicSupplyProfile consumed by this demand.
    assigned_factory_id   : Factory that produced the token (-1 for inventory).
    token_ready_cycle     : ready_cycle of the assigned token.
    magic_state_type      : Type label (e.g. "T_MAGIC").
    support               : Logical qubit indices this PPR touches.
    pauli_label           : Pauli string (logical order).
    source_layer_index    : Layer index from constraint graph (None for flat input).
    order_index           : Position in flat second-pass sequence.
    asap_start_cycle      : Sequential ASAP start from ec_demand_pass (baseline).
    delay_vs_asap         : start_cycle - asap_start_cycle (CP-SAT improvement).
    metadata              : Arbitrary annotations.
    """
    demand_id: str
    ppr_id: str | None
    start_cycle: int
    end_cycle: int
    duration_cycles: int

    assigned_token_id: str
    assigned_factory_id: int | None
    token_ready_cycle: int
    magic_state_type: str

    support: tuple[int, ...]
    pauli_label: str | None
    source_layer_index: int | None
    order_index: int | None

    asap_start_cycle: int | None
    delay_vs_asap: int | None

    metadata: dict = field(default_factory=dict)


@dataclass
class CPSATConstraintSummary:
    """Counts of variables and constraints added to the CP-SAT model."""
    num_demands: int = 0
    num_tokens: int = 0
    num_start_vars: int = 0
    num_end_vars: int = 0
    num_interval_vars: int = 0
    num_assignment_vars: int = 0

    num_duration_constraints: int = 0
    num_token_assignment_constraints: int = 0
    num_token_capacity_constraints: int = 0
    num_token_readiness_constraints: int = 0
    num_dependency_constraints: int = 0
    num_support_no_overlap_constraints: int = 0
    num_port_pressure_x_constraints: int = 0
    num_port_pressure_z_constraints: int = 0

    dependency_edges_used: int = 0
    support_edges_used: int = 0

    logs: list = field(default_factory=list)


@dataclass
class CPSATScheduleResult:
    """Full output of the CP-SAT scheduler.

    Fields
    ------
    status                       : "OPTIMAL", "FEASIBLE", "INFEASIBLE",
                                   "MODEL_INVALID", "UNKNOWN".
    objective_value              : Solver objective value (None if infeasible).
    makespan_cycles              : Maximum end_cycle across all demands.
    scheduled_demands            : List of ScheduledTPPR (empty if infeasible).
    scheduled_t_demand_by_cycle  : {start_cycle: count} of scheduled demands.
    supply_by_cycle              : {cycle: tokens_produced} from supply profile.
    cumulative_scheduled_demand_by_cycle : Cumulative demand at each production cycle.
    cumulative_supply_by_cycle   : From supply profile.
    token_assignments            : {demand_id: token_id}.
    demand_start_cycles          : {demand_id: start_cycle}.
    demand_end_cycles            : {demand_id: end_cycle}.
    constraint_summary           : Variable/constraint counts.
    metrics                      : Aggregate statistics.
    solver_wall_time_seconds     : CP-SAT reported wall time.
    config                       : Config used.
    logs                         : Informational messages.
    """
    status: str
    objective_value: float | None
    makespan_cycles: int | None

    scheduled_demands: list[ScheduledTPPR]

    scheduled_t_demand_by_cycle: dict[int, int]
    supply_by_cycle: dict[int, int]
    cumulative_scheduled_demand_by_cycle: dict[int, int]
    cumulative_supply_by_cycle: dict[int, int]

    token_assignments: dict[str, str]
    demand_start_cycles: dict[str, int]
    demand_end_cycles: dict[str, int]

    constraint_summary: CPSATConstraintSummary
    metrics: dict
    solver_wall_time_seconds: float | None

    config: CPSATSchedulerConfig
    logs: list


@dataclass
class SchedulerProblem:
    """Bundle of inputs for the CP-SAT scheduler (convenience wrapper)."""
    ec_program: ec.ECDemandProgram
    constraint_graphs: cg.PPRConstraintGraphs


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class CPSATSchedulerError(RuntimeError):
    """Raised for configuration errors or hard infeasibility before solving."""


# ---------------------------------------------------------------------------
# Internal: compatibility
# ---------------------------------------------------------------------------

def _types_compatible(
    demand: ec.ECNonCliffordPPRDemand,
    token: MagicSupplyToken,
    config: CPSATSchedulerConfig,
) -> bool:
    """Return True if token can satisfy demand."""
    if demand.required_magic_state_type == token.magic_state_type:
        return True
    if config.allow_generic_magic_type and token.magic_state_type == "T_MAGIC":
        return True
    return False


# ---------------------------------------------------------------------------
# Internal: horizon
# ---------------------------------------------------------------------------

def _compute_horizon(
    demands: list[ec.ECNonCliffordPPRDemand],
    tokens: list[MagicSupplyToken],
    config: CPSATSchedulerConfig,
) -> int:
    if config.horizon_cycles is not None:
        return config.horizon_cycles
    if not demands:
        return 1
    max_ready = max((tok.ready_cycle for tok in tokens), default=0)
    total_dur = sum(d.duration_cycles for d in demands)
    max_dur = max(d.duration_cycles for d in demands)
    return max_ready + total_dur + max_dur


# ---------------------------------------------------------------------------
# Internal: node-demand mapping
# ---------------------------------------------------------------------------

def _build_node_demand_mapping(
    demands: list[ec.ECNonCliffordPPRDemand],
    nodes: list[cg.TPPRNode],
) -> dict[str, int]:
    """Return {node_id: demand_index} mapping.

    Both lists are in the same order (non-Clifford PPRs in flat-sequence order).
    """
    if len(demands) != len(nodes):
        raise CPSATSchedulerError(
            f"ec_program has {len(demands)} demands but constraint_graphs has "
            f"{len(nodes)} nodes.  Both must be built from the same flat "
            "second-pass PPR sequence."
        )
    return {nodes[i].node_id: i for i in range(len(nodes))}


# ---------------------------------------------------------------------------
# IDF (identical factories) helpers
# ---------------------------------------------------------------------------

def _group_tokens_into_slots(
    tokens: list[MagicSupplyToken],
) -> list[tuple[int, int]]:
    """Group tokens by ready_cycle; return sorted (ready_cycle, capacity) list.

    For a SimpleMagicFactoryConfig with F identical factories and period p,
    every supply cycle has capacity F.  Tokens at the same ready_cycle are
    interchangeable, so the slot is the minimal schedulable unit.
    """
    counts: dict[int, int] = {}
    for tok in tokens:
        counts[tok.ready_cycle] = counts.get(tok.ready_cycle, 0) + 1
    return sorted(counts.items())   # list[tuple[ready_cycle, n_tokens_at_that_cycle]]


def _add_idf_token_constraints(
    model: _cp_model.CpModel,
    demands: list[ec.ECNonCliffordPPRDemand],
    supply_slots: list[tuple[int, int]],
    y_vars: dict[tuple[int, int], Any],
    s_vars: list,
    config: CPSATSchedulerConfig,
    cs: CPSATConstraintSummary,
    logs: list[str],
) -> None:
    """Token assignment constraints for IDF mode.

    Uses one BoolVar y_{i,k} per (demand i, supply-slot k) instead of one per
    (demand, token).  Supply slots group identical tokens by ready_cycle; slot
    capacity = number of tokens at that cycle (= F for uniform-period factories).

    Constraints:
      ExactlyOne  — each demand i assigned to exactly one slot k.
      AtMost cap  — each slot k used by at most cap_k demands.
      Readiness   — s_i >= ready_cycle_k  when y_{i,k} = 1 (conditional).
    """
    n = len(demands)
    K = len(supply_slots)

    # Each demand assigned to exactly one slot
    for i in range(n):
        model.AddExactlyOne([y_vars[(i, k)] for k in range(K)])
    cs.num_token_assignment_constraints = n

    # Each slot: at most cap_k demands
    for k, (_, cap_k) in enumerate(supply_slots):
        model.Add(sum(y_vars[(i, k)] for i in range(n)) <= cap_k)
    cs.num_token_capacity_constraints = K

    # Conditional readiness: s_i >= cycle_k when y_{i,k} = 1
    readiness_count = 0
    for k, (cycle_k, _) in enumerate(supply_slots):
        if cycle_k > 0:
            for i in range(n):
                model.Add(s_vars[i] >= cycle_k).OnlyEnforceIf(y_vars[(i, k)])
                readiness_count += 1
    cs.num_token_readiness_constraints = readiness_count

    if config.log_constraints:
        total_standard = n * sum(cap for _, cap in supply_slots)
        logs.append(
            f"IDF token constraints: {n} ExactlyOne, "
            f"{K} AtMost (K slots), "
            f"{readiness_count} conditional readiness bounds "
            f"({n * K} BoolVars vs {total_standard} in standard mode)"
        )


# ---------------------------------------------------------------------------
# Internal constraint builders
# ---------------------------------------------------------------------------

def _add_duration_constraints(
    model: _cp_model.CpModel,
    s_vars: list,
    e_vars: list,
    iv_vars: list,
    demands: list[ec.ECNonCliffordPPRDemand],
    cs: CPSATConstraintSummary,
    logs: list[str],
    log_constraints: bool,
) -> None:
    """Duration is enforced by NewIntervalVar; count them in the summary."""
    cs.num_duration_constraints = len(demands)
    if log_constraints:
        logs.append(
            f"Duration constraints: {len(demands)} (implicit in NewIntervalVar)"
        )


def _add_magic_token_assignment_constraints(
    model: _cp_model.CpModel,
    demands: list[ec.ECNonCliffordPPRDemand],
    tokens: list[MagicSupplyToken],
    x_vars: dict[tuple[int, int], Any],
    config: CPSATSchedulerConfig,
    cs: CPSATConstraintSummary,
    logs: list[str],
) -> None:
    """Add token assignment and token capacity constraints.

    Each demand gets exactly one token; each token is used at most once.
    """
    n, m = len(demands), len(tokens)

    # Exactly one token per demand
    for i in range(n):
        compat = [x_vars[(i, a)] for a in range(m) if (i, a) in x_vars]
        if compat:
            model.AddExactlyOne(compat)
    cs.num_token_assignment_constraints = n

    # At most one demand per token
    for a in range(m):
        compat = [x_vars[(i, a)] for i in range(n) if (i, a) in x_vars]
        if len(compat) > 1:
            model.Add(sum(compat) <= 1)
        cs.num_token_capacity_constraints += 1

    if config.log_constraints:
        logs.append(
            f"Token assignment: {n} ExactlyOne (per demand), "
            f"{cs.num_token_capacity_constraints} AtMostOne (per token)"
        )


def _add_token_readiness_constraints(
    model: _cp_model.CpModel,
    demands: list[ec.ECNonCliffordPPRDemand],
    tokens: list[MagicSupplyToken],
    s_vars: list,
    x_vars: dict[tuple[int, int], Any],
    config: CPSATSchedulerConfig,
    cs: CPSATConstraintSummary,
    logs: list[str],
) -> None:
    """If demand i is assigned token a, start_i >= token_a.ready_cycle."""
    count = 0
    for (i, a), bv in x_vars.items():
        r_a = tokens[a].ready_cycle
        if r_a > 0:
            model.Add(s_vars[i] >= r_a).OnlyEnforceIf(bv)
            count += 1
    cs.num_token_readiness_constraints = count
    if config.log_constraints:
        logs.append(f"Token readiness: {count} conditional lower bounds added")


def _add_dependency_constraints(
    model: _cp_model.CpModel,
    graphs: cg.PPRConstraintGraphs,
    node_id_to_demand_idx: dict[str, int],
    s_vars: list,
    e_vars: list,
    config: CPSATSchedulerConfig,
    cs: CPSATConstraintSummary,
    logs: list[str],
) -> None:
    """For every dependency edge i->j: start_j >= end_i."""
    if not config.enforce_dependency_constraints:
        if config.log_constraints:
            logs.append("Dependency constraints: DISABLED by config")
        return

    count = 0
    for src_nid, dst_nid in graphs.dependency_edges:
        src_idx = node_id_to_demand_idx.get(src_nid)
        dst_idx = node_id_to_demand_idx.get(dst_nid)
        if src_idx is None or dst_idx is None:
            continue
        model.Add(s_vars[dst_idx] >= e_vars[src_idx])
        count += 1

    cs.num_dependency_constraints = count
    cs.dependency_edges_used = count
    if config.log_constraints:
        logs.append(
            f"Dependency constraints: {count} (from {len(graphs.dependency_edges)} "
            f"dependency edges in graph)"
        )


# ---------------------------------------------------------------------------
# Port-pressure helpers (public API)
# ---------------------------------------------------------------------------

def local_pauli(pauli_word: str, q: int) -> str:
    """Return the Pauli letter on qubit q in pauli_word, or 'I' if out of range."""
    if q < 0 or q >= len(pauli_word):
        return "I"
    return pauli_word[q]


def consumes_x_port(pauli_word: str, q: int) -> bool:
    """Return True if this operation consumes the X-port on qubit q (X or Y Pauli)."""
    return local_pauli(pauli_word, q) in {"X", "Y"}


def consumes_z_port(pauli_word: str, q: int) -> bool:
    """Return True if this operation consumes the Z-port on qubit q (Z or Y Pauli)."""
    return local_pauli(pauli_word, q) in {"Z", "Y"}


def port_access_profile(pauli_word: str) -> dict[int, dict[str, bool]]:
    """Return per-qubit port access profile for a Pauli word.

    Returns {qubit_index: {"x_port": bool, "z_port": bool}} for non-I qubits only.
    """
    profile = {}
    for q, letter in enumerate(pauli_word):
        if letter != "I":
            profile[q] = {
                "x_port": letter in {"X", "Y"},
                "z_port": letter in {"Z", "Y"},
            }
    return profile


# ---------------------------------------------------------------------------
# Internal: constraint builders
# ---------------------------------------------------------------------------


def _add_support_no_overlap_constraints(
    model: _cp_model.CpModel,
    graphs: cg.PPRConstraintGraphs,
    node_id_to_demand_idx: dict[str, int],
    iv_vars: list,
    config: CPSATSchedulerConfig,
    cs: CPSATConstraintSummary,
    logs: list[str],
) -> None:
    """Add NoOverlap constraints: demands sharing a logical qubit cannot overlap.

    Prefers per-qubit NoOverlap groups (use_per_qubit_no_overlap=True),
    falls back to pairwise order constraints from support_constraint_edges.
    """
    if not config.enforce_support_constraints:
        if config.log_constraints:
            logs.append("Support no-overlap constraints: DISABLED by config")
        return

    no_overlap_groups = 0
    max_group_size = 0

    if config.use_per_qubit_no_overlap and graphs.per_qubit_nodes:
        for q, node_ids in graphs.per_qubit_nodes.items():
            indices = [
                node_id_to_demand_idx[nid]
                for nid in node_ids
                if nid in node_id_to_demand_idx
            ]
            if len(indices) >= 2:
                model.AddNoOverlap([iv_vars[i] for i in indices])
                no_overlap_groups += 1
                max_group_size = max(max_group_size, len(indices))
        cs.support_edges_used = len(graphs.support_constraint_edges)
        if config.log_constraints:
            logs.append(
                f"Support NoOverlap: {no_overlap_groups} per-qubit groups "
                f"(max group size={max_group_size})"
            )
    else:
        # Fallback: pairwise order for each support edge {i, j}
        count = 0
        for src_nid, dst_nid in graphs.support_constraint_edges:
            i = node_id_to_demand_idx.get(src_nid)
            j = node_id_to_demand_idx.get(dst_nid)
            if i is None or j is None:
                continue
            # Either i ends before j starts, or j ends before i starts
            b = model.NewBoolVar(f"order_{src_nid}_{dst_nid}")
            model.Add(e_vars[i] <= s_vars[j]).OnlyEnforceIf(b)
            model.Add(e_vars[j] <= s_vars[i]).OnlyEnforceIf(b.Not())
            count += 1
        cs.support_edges_used = count
        if config.log_constraints:
            logs.append(
                f"Support no-overlap: {count} pairwise order constraints "
                f"(fallback; per_qubit_nodes not available)"
            )

    cs.num_support_no_overlap_constraints = no_overlap_groups or cs.support_edges_used


def _add_port_pressure_constraints(
    model: _cp_model.CpModel,
    demands: list[ec.ECNonCliffordPPRDemand],
    iv_vars: list,
    config: CPSATSchedulerConfig,
    cs: CPSATConstraintSummary,
    logs: list[str],
) -> None:
    """Add Cumulative port-pressure constraints per logical qubit.

    For each qubit q, at most x_port_budget (z_port_budget) demands consuming
    the X-port (Z-port) on q may execute simultaneously.  Y Paulis consume both.
    Uses AddCumulative so durations > 1 are handled correctly.
    """
    if not config.enforce_support_constraints:
        if config.log_constraints:
            logs.append("Port-pressure constraints: DISABLED (enforce_support_constraints=False)")
        return

    max_qubits = max((len(d.pauli_word) for d in demands), default=0)
    x_groups = 0
    z_groups = 0

    for q in range(max_qubits):
        x_ivs: list = []
        z_ivs: list = []
        for i, d in enumerate(demands):
            lp = local_pauli(d.pauli_word, q)
            if lp in {"X", "Y"}:
                x_ivs.append(iv_vars[i])
            if lp in {"Z", "Y"}:
                z_ivs.append(iv_vars[i])
        if len(x_ivs) >= 2:
            model.AddCumulative(x_ivs, [1] * len(x_ivs), config.x_port_budget)
            x_groups += 1
        if len(z_ivs) >= 2:
            model.AddCumulative(z_ivs, [1] * len(z_ivs), config.z_port_budget)
            z_groups += 1

    cs.num_port_pressure_x_constraints = x_groups
    cs.num_port_pressure_z_constraints = z_groups
    if config.log_constraints:
        logs.append(
            f"Port-pressure: {x_groups} X-port groups (budget={config.x_port_budget}), "
            f"{z_groups} Z-port groups (budget={config.z_port_budget})"
        )


def _add_no_good_cut_constraints(
    model: _cp_model.CpModel,
    s_vars: list,
    no_good_cuts: list,
    config: CPSATSchedulerConfig,
    logs: list[str],
) -> None:
    """Add no-good cut constraints to forbid previously found start-time assignments.

    Each entry in no_good_cuts is a tuple of int start times (one per demand).
    Uses AddForbiddenAssignments when available; falls back to BoolVar encoding.
    """
    if not no_good_cuts:
        return
    n = len(s_vars)
    for cut_idx, cut in enumerate(no_good_cuts):
        if len(cut) != n:
            continue
        try:
            model.AddForbiddenAssignments(s_vars, [list(cut)])
        except Exception:
            # Fallback: at least one start time must differ
            differs = []
            for i in range(n):
                b = model.NewBoolVar(f"ng_{cut_idx}_{i}")
                model.Add(s_vars[i] != cut[i]).OnlyEnforceIf(b)
                model.Add(s_vars[i] == cut[i]).OnlyEnforceIf(b.Not())
                differs.append(b)
            model.AddBoolOr(differs)
    if config.log_constraints:
        logs.append(f"No-good cuts: {len(no_good_cuts)} forbidden assignments added")


def _add_layer_no_good_cut_constraints(
    model: _cp_model.CpModel,
    s_vars: list,
    layer_no_good_cuts: list,
    horizon: int,
    config: CPSATSchedulerConfig,
    logs: list[str],
) -> None:
    """Forbid specific subsets of demands from co-scheduling in the same cycle.

    Each entry in layer_no_good_cuts is (demand_indices, cycle_or_None):
      demand_indices : tuple[int, ...] – indices into s_vars
      cycle_or_None  : int | None      – restrict to this cycle, or all cycles

    For each forbidden (subset, cycle) pair, adds BoolOr([b.Not() for b in bvars])
    where b_i = (s_vars[demand_indices[i]] == cycle).
    """
    n_cuts = 0
    for cut_idx, (demand_indices, cycle) in enumerate(layer_no_good_cuts):
        if len(demand_indices) < 2:
            continue
        if any(i < 0 or i >= len(s_vars) for i in demand_indices):
            continue
        cycles_to_forbid = [cycle] if cycle is not None else range(horizon)
        for t in cycles_to_forbid:
            b_vars = []
            for j, di in enumerate(demand_indices):
                bv = model.NewBoolVar(f"lngc_{cut_idx}_{t}_{j}")
                model.Add(s_vars[di] == t).OnlyEnforceIf(bv)
                model.Add(s_vars[di] != t).OnlyEnforceIf(bv.Not())
                b_vars.append(bv)
            model.AddBoolOr([bv.Not() for bv in b_vars])
        n_cuts += 1
    if config.log_constraints:
        logs.append(f"Layer no-good cuts: {n_cuts} subset cuts added")


def _add_max_layer_size_constraint(
    model: _cp_model.CpModel,
    s_vars: list,
    horizon: int,
    max_size: int,
    config: CPSATSchedulerConfig,
    logs: list[str],
) -> None:
    """Enforce that at most max_size demands start in any single EC cycle."""
    n = len(s_vars)
    for t in range(horizon):
        at_t = []
        for i in range(n):
            bv = model.NewBoolVar(f"sz_{t}_{i}")
            model.Add(s_vars[i] == t).OnlyEnforceIf(bv)
            model.Add(s_vars[i] != t).OnlyEnforceIf(bv.Not())
            at_t.append(bv)
        model.Add(sum(at_t) <= max_size)
    if config.log_constraints:
        logs.append(f"Max layer size cap: {max_size} demands per cycle")


def _add_resource_constraints(
    model: _cp_model.CpModel,
    demands: list[ec.ECNonCliffordPPRDemand],
    graphs: cg.PPRConstraintGraphs,
    node_id_to_demand_idx: dict[str, int],
    iv_vars: list,
    config: CPSATSchedulerConfig,
    cs: CPSATConstraintSummary,
    logs: list[str],
) -> None:
    """Dispatch resource constraints based on config.resource_constraint_mode."""
    mode = config.resource_constraint_mode
    if mode in ("relaxed_for_shuffle", "commutativity_only"):
        if config.log_constraints:
            label = (
                "relaxed_for_shuffle mode — post-solve clique shuffler will handle port feasibility"
                if mode == "relaxed_for_shuffle"
                else "commutativity_only mode — overlapping qubit support allowed within a clique"
            )
            logs.append(f"Resource constraints: SKIPPED ({label})")
    elif mode == "support_no_overlap":
        _add_support_no_overlap_constraints(
            model, graphs, node_id_to_demand_idx, iv_vars, config, cs, logs
        )
    elif mode == "port_pressure":
        _add_port_pressure_constraints(
            model, demands, iv_vars, config, cs, logs
        )


def _add_objective(
    model: _cp_model.CpModel,
    e_vars: list,
    s_vars: list,
    horizon: int,
    config: CPSATSchedulerConfig,
    logs: list[str],
) -> Any:
    """Add makespan variable and set objective. Returns makespan IntVar."""
    makespan = model.NewIntVar(0, horizon, "makespan")
    if e_vars:
        model.AddMaxEquality(makespan, e_vars)
    else:
        model.Add(makespan == 0)

    if config.objective == "makespan_then_earliest":
        obj = config.makespan_weight * makespan
        if s_vars:
            obj = obj + sum(s_vars)
        model.Minimize(obj)
    else:
        model.Minimize(makespan)

    if config.log_constraints:
        logs.append(
            f"Objective: {config.objective} "
            f"(W={config.makespan_weight}, horizon={horizon})"
        )
    return makespan


# ---------------------------------------------------------------------------
# Internal: solution extraction
# ---------------------------------------------------------------------------

def _extract_solution(
    solver: _cp_model.CpSolver,
    demands: list[ec.ECNonCliffordPPRDemand],
    nodes: list[cg.TPPRNode],
    tokens: list[MagicSupplyToken],
    s_vars: list,
    e_vars: list,
    x_vars: dict[tuple[int, int], Any],
    makespan_var: Any,
) -> tuple[list[ScheduledTPPR], dict, dict, dict]:
    """Extract start/end cycles and token assignments from the solved model."""
    n = len(demands)
    m = len(tokens)

    start_cycles = [solver.Value(s_vars[i]) for i in range(n)]
    end_cycles = [solver.Value(e_vars[i]) for i in range(n)]

    # Recover token assignments
    token_by_demand: dict[int, int] = {}  # demand_idx → token_idx
    for (i, a), bv in x_vars.items():
        if solver.Value(bv) == 1:
            token_by_demand[i] = a

    scheduled: list[ScheduledTPPR] = []
    demand_start: dict[str, int] = {}
    demand_end: dict[str, int] = {}
    token_assignments: dict[str, str] = {}

    for i, d in enumerate(demands):
        node = nodes[i]
        s = start_cycles[i]
        e = end_cycles[i]
        demand_start[d.demand_id] = s
        demand_end[d.demand_id] = e

        a = token_by_demand.get(i)
        if a is not None:
            tok = tokens[a]
            tok_id = tok.token_id
            fac_id = tok.factory_id
            t_ready = tok.ready_cycle
            token_assignments[d.demand_id] = tok_id
        else:
            tok_id = "UNASSIGNED"
            fac_id = None
            t_ready = 0

        asap = d.start_cycle
        delay = s - asap

        scheduled.append(ScheduledTPPR(
            demand_id=d.demand_id,
            ppr_id=node.ppr_id,
            start_cycle=s,
            end_cycle=e,
            duration_cycles=d.duration_cycles,
            assigned_token_id=tok_id,
            assigned_factory_id=fac_id,
            token_ready_cycle=t_ready,
            magic_state_type=d.required_magic_state_type,
            support=d.support,
            pauli_label=d.pauli_label,
            source_layer_index=node.layer_index,
            order_index=node.order_index,
            asap_start_cycle=asap,
            delay_vs_asap=delay,
            metadata={},
        ))

    return scheduled, demand_start, demand_end, token_assignments


def _extract_solution_idf(
    solver: _cp_model.CpSolver,
    demands: list[ec.ECNonCliffordPPRDemand],
    nodes: list[cg.TPPRNode],
    tokens: list[MagicSupplyToken],
    s_vars: list,
    e_vars: list,
    y_vars: dict[tuple[int, int], Any],
    supply_slots: list[tuple[int, int]],
    makespan_var: Any,
) -> tuple[list[ScheduledTPPR], dict, dict, dict]:
    """Extract solution for IDF mode.

    Reads y_vars to determine which supply slot each demand was assigned to,
    then greedily assigns one real token from that slot.  Since factories are
    identical, any token from the correct slot is equivalent; greedy assignment
    preserves all ScheduledTPPR fields (assigned_token_id, assigned_factory_id,
    token_ready_cycle) with real values, keeping _compute_metrics correct.
    """
    n = len(demands)
    K = len(supply_slots)

    start_cycles = [solver.Value(s_vars[i]) for i in range(n)]
    end_cycles = [solver.Value(e_vars[i]) for i in range(n)]

    # Recover slot assignment per demand from y_vars
    slot_by_demand: dict[int, int] = {}
    for (i, k), bv in y_vars.items():
        if solver.Value(bv) == 1:
            slot_by_demand[i] = k

    # Build slot_idx -> list of token indices (for greedy assignment)
    cycle_to_slot_idx: dict[int, int] = {
        cycle: k for k, (cycle, _) in enumerate(supply_slots)
    }
    slot_to_token_indices: dict[int, list[int]] = {k: [] for k in range(K)}
    for a, tok in enumerate(tokens):
        k = cycle_to_slot_idx.get(tok.ready_cycle)
        if k is not None:
            slot_to_token_indices[k].append(a)

    # Greedily assign one real token per demand within its slot (order = demand order)
    slot_cursor: dict[int, int] = {k: 0 for k in range(K)}
    token_by_demand: dict[int, int] = {}
    for i in range(n):
        k = slot_by_demand.get(i)
        if k is not None:
            avail = slot_to_token_indices[k]
            cursor = slot_cursor[k]
            if cursor < len(avail):
                token_by_demand[i] = avail[cursor]
                slot_cursor[k] = cursor + 1

    # Build ScheduledTPPR list (same structure as _extract_solution)
    scheduled: list[ScheduledTPPR] = []
    demand_start: dict[str, int] = {}
    demand_end: dict[str, int] = {}
    token_assignments: dict[str, str] = {}

    for i, d in enumerate(demands):
        node = nodes[i]
        s = start_cycles[i]
        e = end_cycles[i]
        demand_start[d.demand_id] = s
        demand_end[d.demand_id] = e

        a = token_by_demand.get(i)
        if a is not None:
            tok = tokens[a]
            tok_id = tok.token_id
            fac_id = tok.factory_id
            t_ready = tok.ready_cycle
            token_assignments[d.demand_id] = tok_id
        else:
            tok_id = "UNASSIGNED"
            fac_id = None
            t_ready = 0

        asap = d.start_cycle
        delay = s - asap

        scheduled.append(ScheduledTPPR(
            demand_id=d.demand_id,
            ppr_id=node.ppr_id,
            start_cycle=s,
            end_cycle=e,
            duration_cycles=d.duration_cycles,
            assigned_token_id=tok_id,
            assigned_factory_id=fac_id,
            token_ready_cycle=t_ready,
            magic_state_type=d.required_magic_state_type,
            support=d.support,
            pauli_label=d.pauli_label,
            source_layer_index=node.layer_index,
            order_index=node.order_index,
            asap_start_cycle=asap,
            delay_vs_asap=delay,
            metadata={},
        ))

    return scheduled, demand_start, demand_end, token_assignments


# ---------------------------------------------------------------------------
# Internal: metrics
# ---------------------------------------------------------------------------

def _compute_metrics(
    scheduled: list[ScheduledTPPR],
    makespan: int | None,
    tokens: list[MagicSupplyToken],
    token_assignments: dict[str, str],
    supply_profile: MagicSupplyProfile,
    graphs: cg.PPRConstraintGraphs,
    cs: CPSATConstraintSummary,
    horizon: int,
    wall_time: float | None,
) -> dict:
    n = len(scheduled)
    m = len(tokens)
    used_token_ids = set(token_assignments.values())
    tokens_used = len(used_token_ids)

    # Factory utilization
    factory_tokens: dict[int, int] = {}
    factory_used: dict[int, int] = {}
    for tok in tokens:
        factory_tokens[tok.factory_id] = factory_tokens.get(tok.factory_id, 0) + 1
    for tok in tokens:
        if tok.token_id in used_token_ids:
            factory_used[tok.factory_id] = factory_used.get(tok.factory_id, 0) + 1

    factory_utilization = {
        fid: factory_used.get(fid, 0) / cnt
        for fid, cnt in factory_tokens.items()
    }

    # Schedule metrics
    start_cycles_vals = [s.start_cycle for s in scheduled]
    delays = [s.delay_vs_asap for s in scheduled if s.delay_vs_asap is not None]

    # Parallel T-PPRs: how many demands overlap at any given cycle
    max_parallel = 0
    active_cycles: set[int] = set()
    for s in scheduled:
        for c in range(s.start_cycle, s.end_cycle):
            active_cycles.add(c)
    # Count overlaps per cycle
    cycle_count: dict[int, int] = {}
    for s_obj in scheduled:
        for c in range(s_obj.start_cycle, s_obj.end_cycle):
            cycle_count[c] = cycle_count.get(c, 0) + 1
    max_parallel = max(cycle_count.values(), default=0)
    avg_parallel = (
        sum(cycle_count.values()) / len(active_cycles) if active_cycles else 0.0
    )

    # Scheduled demand by cycle (start cycle count)
    sched_by_start: dict[int, int] = {}
    for s in scheduled:
        sched_by_start[s.start_cycle] = sched_by_start.get(s.start_cycle, 0) + 1

    # Supply/demand cycle sets
    supply_cycles = set(supply_profile.supply_by_cycle.keys())
    demand_cycles = set(sched_by_start.keys())

    # No-overlap group metrics
    num_no_overlap_groups = cs.num_support_no_overlap_constraints
    max_support_group = max(
        (len(v) for v in graphs.per_qubit_nodes.values()), default=0
    )

    return {
        # Solver
        "status": None,  # filled by caller
        "objective_value": None,
        "makespan_cycles": makespan,
        "solver_wall_time_seconds": wall_time,
        # Demand / token counts
        "num_demands": n,
        "num_tokens": m,
        "total_magic_tokens_used": tokens_used,
        "total_magic_tokens_available": m,
        "token_utilization": tokens_used / m if m else 0.0,
        # Schedule quality
        "max_parallel_t_pprs": max_parallel,
        "avg_parallel_t_pprs_over_active_cycles": round(avg_parallel, 4),
        "num_active_start_cycles": len(demand_cycles),
        "first_start_cycle": min(start_cycles_vals) if start_cycles_vals else None,
        "last_end_cycle": makespan,
        "average_start_cycle": (
            sum(start_cycles_vals) / n if n else None
        ),
        "average_delay_vs_asap": sum(delays) / len(delays) if delays else 0.0,
        "max_delay_vs_asap": max(delays, default=0),
        "total_delay_vs_asap": sum(delays),
        # Supply/demand comparison
        "max_supply_per_cycle": max(supply_profile.supply_by_cycle.values(), default=0),
        "max_scheduled_t_demand_per_cycle": max(sched_by_start.values(), default=0),
        "cycles_with_supply": len(supply_cycles),
        "cycles_with_scheduled_demand": len(demand_cycles),
        "final_cumulative_supply": (
            max(supply_profile.cumulative_supply_by_cycle.values(), default=0)
        ),
        "final_cumulative_demand": n,
        # Factory metrics
        "tokens_used_per_factory": dict(sorted(factory_used.items())),
        "tokens_available_per_factory": dict(sorted(factory_tokens.items())),
        "factory_utilization_by_factory": dict(sorted(factory_utilization.items())),
        # Graph constraint metrics
        "dependency_edges_used": cs.dependency_edges_used,
        "support_edges_used": cs.support_edges_used,
        "num_no_overlap_groups": num_no_overlap_groups,
        "max_support_group_size": max_support_group,
        # Horizon
        "horizon_cycles": horizon,
    }


def _infeasible_result(
    reason: str,
    ec_program: ec.ECDemandProgram,
    graphs: cg.PPRConstraintGraphs,
    supply: MagicSupplyProfile,
    config: CPSATSchedulerConfig,
    logs: list[str],
    *,
    status: str = "INFEASIBLE",
    wall_time: float | None = None,
) -> CPSATScheduleResult:
    n = len(ec_program.demands)
    m = len(supply.tokens)
    logs.append(f"INFEASIBLE: {reason}")
    diag = {
        "status": status,
        "reason": reason,
        "num_demands": n,
        "num_tokens": m,
        "earliest_token_ready": min((t.ready_cycle for t in supply.tokens), default=None),
        "latest_token_ready": max((t.ready_cycle for t in supply.tokens), default=None),
        "horizon_cycles": config.horizon_cycles,
        "dependency_edges": len(graphs.dependency_edges),
        "support_edges": len(graphs.support_constraint_edges),
    }
    return CPSATScheduleResult(
        status=status,
        objective_value=None,
        makespan_cycles=None,
        scheduled_demands=[],
        scheduled_t_demand_by_cycle={},
        supply_by_cycle=supply.supply_by_cycle,
        cumulative_scheduled_demand_by_cycle={},
        cumulative_supply_by_cycle=supply.cumulative_supply_by_cycle,
        token_assignments={},
        demand_start_cycles={},
        demand_end_cycles={},
        constraint_summary=CPSATConstraintSummary(num_demands=n, num_tokens=m),
        metrics=diag,
        solver_wall_time_seconds=wall_time,
        config=config,
        logs=logs,
    )


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def solve_cp_sat_schedule(
    ec_program: ec.ECDemandProgram,
    constraint_graphs: cg.PPRConstraintGraphs,
    magic_supply_profile: MagicSupplyProfile,
    *,
    config: CPSATSchedulerConfig | None = None,
) -> CPSATScheduleResult:
    """Schedule non-Clifford PPR demands using CP-SAT.

    Parameters
    ----------
    ec_program          : Sequential EC-demand program from ec_demand_pass.
    constraint_graphs   : Dependency, anticommutation, and support graphs from
                          ppr_constraint_graphs.  Must be built from the same
                          flat sequence as ec_program.
    magic_supply_profile: Magic-state supply tokens from magic_state_supply.
    config              : Scheduler configuration.  Defaults to CPSATSchedulerConfig().

    Returns
    -------
    CPSATScheduleResult with status, scheduled demands, token assignments,
    metrics, and constraint summary.  Check result.status for "OPTIMAL" or
    "FEASIBLE" before using the schedule.

    Raises
    ------
    CPSATSchedulerError : If config is invalid, or require_optimal=True and
                          solver does not find optimal within time limit.
    """
    if config is None:
        config = CPSATSchedulerConfig()
    config.validate()

    logs: list[str] = []
    demands = ec_program.demands
    nodes = constraint_graphs.nodes
    tokens = magic_supply_profile.tokens
    n = len(demands)
    m = len(tokens)

    logs.append(f"solve_cp_sat_schedule: n_demands={n}, n_tokens={m}")

    # --- Validate node-demand alignment ---
    node_to_demand_idx = _build_node_demand_mapping(demands, nodes)

    # --- Early infeasibility: not enough tokens ---
    if m < n:
        return _infeasible_result(
            f"Insufficient tokens: {m} tokens < {n} demands",
            ec_program, constraint_graphs, magic_supply_profile, config, logs,
        )

    # --- Empty schedule ---
    if n == 0:
        logs.append("No non-Clifford demands; returning trivial schedule.")
        return CPSATScheduleResult(
            status="OPTIMAL",
            objective_value=0.0,
            makespan_cycles=0,
            scheduled_demands=[],
            scheduled_t_demand_by_cycle={},
            supply_by_cycle=magic_supply_profile.supply_by_cycle,
            cumulative_scheduled_demand_by_cycle={},
            cumulative_supply_by_cycle=magic_supply_profile.cumulative_supply_by_cycle,
            token_assignments={},
            demand_start_cycles={},
            demand_end_cycles={},
            constraint_summary=CPSATConstraintSummary(num_demands=0, num_tokens=m),
            metrics={"status": "OPTIMAL", "num_demands": 0, "num_tokens": m,
                     "makespan_cycles": 0},
            solver_wall_time_seconds=0.0,
            config=config,
            logs=logs,
        )

    # --- Horizon ---
    horizon = _compute_horizon(demands, tokens, config)
    logs.append(f"Horizon: {horizon} EC cycles")

    # --- Build CP-SAT model ---
    model = _cp_model.CpModel()

    # Start / end / interval variables
    s_vars = [
        model.NewIntVar(0, horizon, f"s_{d.demand_id}") for d in demands
    ]
    e_vars = [
        model.NewIntVar(0, horizon, f"e_{d.demand_id}") for d in demands
    ]
    iv_vars = [
        model.NewIntervalVar(
            s_vars[i], demands[i].duration_cycles, e_vars[i],
            f"iv_{demands[i].demand_id}",
        )
        for i in range(n)
    ]

    cs = CPSATConstraintSummary(
        num_demands=n,
        num_tokens=m,
        num_start_vars=n,
        num_end_vars=n,
        num_interval_vars=n,
    )

    # --- Token assignment BoolVars ---
    x_vars: dict[tuple[int, int], Any] = {}
    y_vars: dict[tuple[int, int], Any] = {}   # IDF mode: (demand_idx, slot_idx)
    supply_slots: list[tuple[int, int]] = []  # IDF mode: sorted (ready_cycle, capacity)

    if config.enforce_magic_token_constraints:
        if config.assume_identical_factories:
            # IDF path: one BoolVar per (demand, supply-slot) instead of per (demand, token).
            # Supply slots group identical tokens by ready_cycle; capacity = F per slot.
            supply_slots = _group_tokens_into_slots(tokens)
            K = len(supply_slots)
            for i in range(n):
                for k in range(K):
                    y_vars[(i, k)] = model.NewBoolVar(f"y_{i}_{k}")
            cs.num_assignment_vars = len(y_vars)
            logs.append(
                f"IDF mode: {len(y_vars)} slot-assignment BoolVars "
                f"({n} demands x {K} slots, "
                f"vs {n * m} in standard mode)"
            )
        else:
            # Standard path: one BoolVar per compatible (demand, token) pair
            for i in range(n):
                for a in range(m):
                    if _types_compatible(demands[i], tokens[a], config):
                        x_vars[(i, a)] = model.NewBoolVar(f"x_{i}_{a}")
            cs.num_assignment_vars = len(x_vars)
            logs.append(f"Created {len(x_vars)} token assignment BoolVars")

            # Check every demand has at least one compatible token
            for i, d in enumerate(demands):
                compat = [a for a in range(m) if (i, a) in x_vars]
                if not compat:
                    return _infeasible_result(
                        f"Demand {d.demand_id} has no compatible token "
                        f"(required_type={d.required_magic_state_type})",
                        ec_program, constraint_graphs, magic_supply_profile, config, logs,
                    )

    # --- Add constraints ---
    _add_duration_constraints(
        model, s_vars, e_vars, iv_vars, demands, cs, logs, config.log_constraints
    )

    if config.enforce_magic_token_constraints:
        if config.assume_identical_factories:
            _add_idf_token_constraints(
                model, demands, supply_slots, y_vars, s_vars, config, cs, logs
            )
        else:
            _add_magic_token_assignment_constraints(
                model, demands, tokens, x_vars, config, cs, logs
            )
            _add_token_readiness_constraints(
                model, demands, tokens, s_vars, x_vars, config, cs, logs
            )

    _add_dependency_constraints(
        model, constraint_graphs, node_to_demand_idx,
        s_vars, e_vars, config, cs, logs,
    )
    _add_resource_constraints(
        model, demands, constraint_graphs, node_to_demand_idx,
        iv_vars, config, cs, logs,
    )

    if config.no_good_cuts:
        _add_no_good_cut_constraints(model, s_vars, config.no_good_cuts, config, logs)

    if config.layer_no_good_cuts:
        _add_layer_no_good_cut_constraints(
            model, s_vars, config.layer_no_good_cuts, horizon, config, logs
        )

    if config.max_layer_size_cap is not None:
        _add_max_layer_size_constraint(
            model, s_vars, horizon, config.max_layer_size_cap, config, logs
        )

    makespan_var = _add_objective(model, e_vars, s_vars, horizon, config, logs)

    # --- Solve ---
    solver = _cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = config.max_solve_time_seconds
    solver.parameters.num_search_workers = config.num_search_workers
    if config.verbose:
        solver.parameters.log_search_progress = True

    status_code = solver.Solve(model)
    wall_time = solver.WallTime()

    _STATUS_MAP = {
        _cp_model.OPTIMAL: "OPTIMAL",
        _cp_model.FEASIBLE: "FEASIBLE",
        _cp_model.INFEASIBLE: "INFEASIBLE",
        _cp_model.MODEL_INVALID: "MODEL_INVALID",
        _cp_model.UNKNOWN: "UNKNOWN",
    }
    status = _STATUS_MAP.get(status_code, "UNKNOWN")
    logs.append(f"Solver status: {status}, wall time: {wall_time:.3f}s")

    if status not in ("OPTIMAL", "FEASIBLE"):
        return _infeasible_result(
            f"CP-SAT returned {status}",
            ec_program, constraint_graphs, magic_supply_profile, config, logs,
            status=status, wall_time=wall_time,
        )

    if config.require_optimal and status != "OPTIMAL":
        raise CPSATSchedulerError(
            f"require_optimal=True but solver returned {status} "
            f"(wall time: {wall_time:.2f}s)"
        )

    # --- Extract solution ---
    if config.assume_identical_factories and supply_slots:
        scheduled, demand_start, demand_end, token_assignments = _extract_solution_idf(
            solver, demands, nodes, tokens, s_vars, e_vars, y_vars, supply_slots, makespan_var,
        )
    else:
        scheduled, demand_start, demand_end, token_assignments = _extract_solution(
            solver, demands, nodes, tokens, s_vars, e_vars, x_vars, makespan_var,
        )

    makespan = solver.Value(makespan_var)
    obj_val = solver.ObjectiveValue()

    # --- Build supply/demand profile dicts ---
    sched_by_cycle: dict[int, int] = {}
    for s in scheduled:
        sched_by_cycle[s.start_cycle] = sched_by_cycle.get(s.start_cycle, 0) + 1

    cum_sched: dict[int, int] = {}
    running = 0
    for c in sorted(sched_by_cycle):
        running += sched_by_cycle[c]
        cum_sched[c] = running

    # --- Metrics ---
    metrics = _compute_metrics(
        scheduled, makespan, tokens, token_assignments,
        magic_supply_profile, constraint_graphs, cs,
        horizon, wall_time,
    )
    metrics["status"] = status
    metrics["objective_value"] = obj_val

    cs.logs = list(logs)

    return CPSATScheduleResult(
        status=status,
        objective_value=obj_val,
        makespan_cycles=makespan,
        scheduled_demands=scheduled,
        scheduled_t_demand_by_cycle=sched_by_cycle,
        supply_by_cycle=magic_supply_profile.supply_by_cycle,
        cumulative_scheduled_demand_by_cycle=cum_sched,
        cumulative_supply_by_cycle=magic_supply_profile.cumulative_supply_by_cycle,
        token_assignments=token_assignments,
        demand_start_cycles=demand_start,
        demand_end_cycles=demand_end,
        constraint_summary=cs,
        metrics=metrics,
        solver_wall_time_seconds=wall_time,
        config=config,
        logs=logs,
    )


# ---------------------------------------------------------------------------
# Schedule enumeration
# ---------------------------------------------------------------------------

@dataclass
class ScheduleEnumerationConfig:
    """Configuration for enumerating multiple CP-SAT schedules.

    k_max                       : Maximum number of schedules to collect.
    max_solve_time_per_call_seconds : Per-call solve time limit.
    stop_on_infeasible          : Stop enumeration when the model is infeasible
                                  (no more distinct feasible schedules exist).
    """
    k_max: int = 5
    max_solve_time_per_call_seconds: float = 30.0
    stop_on_infeasible: bool = True


def enumerate_cpsat_schedules(
    ec_program: ec.ECDemandProgram,
    constraint_graphs: cg.PPRConstraintGraphs,
    magic_supply_profile: MagicSupplyProfile,
    *,
    scheduler_config: CPSATSchedulerConfig | None = None,
    enum_config: ScheduleEnumerationConfig | None = None,
) -> list:
    """Collect up to enum_config.k_max distinct feasible CP-SAT schedules.

    Each iteration:
      1. Solves the model with accumulated no-good cuts from prior solutions.
      2. Records the new CPSATScheduleResult.
      3. Adds a no-good cut forbidding the exact start-time assignment just found.

    The no-good cut forbids the full vector of start times, so each returned
    schedule is a distinct assignment (different schedules may share the same
    makespan but differ in how demands are distributed across cycles).

    Parameters
    ----------
    ec_program          : Sequential EC-demand program.
    constraint_graphs   : Dependency and support graphs.
    magic_supply_profile: Magic-state supply tokens.
    scheduler_config    : Base CP-SAT scheduler configuration.  The
                          no_good_cuts field is managed internally.
    enum_config         : Enumeration parameters.

    Returns
    -------
    list[CPSATScheduleResult] of length <= k_max, all with status OPTIMAL or
    FEASIBLE.  Empty list if the base problem is infeasible.
    """
    if scheduler_config is None:
        scheduler_config = CPSATSchedulerConfig()
    if enum_config is None:
        enum_config = ScheduleEnumerationConfig()

    base_time = scheduler_config.max_solve_time_seconds
    per_call = enum_config.max_solve_time_per_call_seconds

    schedules = []
    cuts: list = []

    for iteration in range(enum_config.k_max):
        cfg = copy.replace(
            scheduler_config,
            max_solve_time_seconds=per_call,
            no_good_cuts=list(cuts),
        )
        result = solve_cp_sat_schedule(
            ec_program, constraint_graphs, magic_supply_profile, config=cfg
        )

        if result.status not in ("OPTIMAL", "FEASIBLE"):
            if enum_config.stop_on_infeasible:
                break
            continue

        schedules.append(result)

        # Build the no-good cut: tuple of start times in demand order
        n = len(ec_program.demands)
        start_times = tuple(
            result.demand_start_cycles.get(ec_program.demands[i].demand_id, 0)
            for i in range(n)
        )
        cuts.append(start_times)

    return schedules


def solve_cp_sat_schedule_from_problem(
    problem: SchedulerProblem,
    magic_supply_profile: MagicSupplyProfile,
    *,
    config: CPSATSchedulerConfig | None = None,
) -> CPSATScheduleResult:
    """Convenience wrapper: unpack a SchedulerProblem and call solve_cp_sat_schedule."""
    return solve_cp_sat_schedule(
        problem.ec_program,
        problem.constraint_graphs,
        magic_supply_profile,
        config=config,
    )


# ---------------------------------------------------------------------------
# Output helpers: DataFrames
# ---------------------------------------------------------------------------

def schedule_to_dataframe(result: CPSATScheduleResult):
    """Return scheduled demands as a pandas DataFrame (or list[dict]).

    Columns: demand_id, ppr_id, start_cycle, end_cycle, duration_cycles,
             assigned_token_id, assigned_factory_id, token_ready_cycle,
             delay_after_token_ready, support, pauli_label,
             source_layer_index, order_index, asap_start_cycle, delay_vs_asap.
    """
    rows = [
        {
            "demand_id": s.demand_id,
            "ppr_id": s.ppr_id,
            "start_cycle": s.start_cycle,
            "end_cycle": s.end_cycle,
            "duration_cycles": s.duration_cycles,
            "assigned_token_id": s.assigned_token_id,
            "assigned_factory_id": s.assigned_factory_id,
            "token_ready_cycle": s.token_ready_cycle,
            "delay_after_token_ready": s.start_cycle - s.token_ready_cycle,
            "support": str(s.support),
            "pauli_label": s.pauli_label,
            "source_layer_index": s.source_layer_index,
            "order_index": s.order_index,
            "asap_start_cycle": s.asap_start_cycle,
            "delay_vs_asap": s.delay_vs_asap,
        }
        for s in result.scheduled_demands
    ]
    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except ImportError:
        return rows


def scheduled_profile_to_dataframe(result: CPSATScheduleResult):
    """Return supply-vs-demand profile as a pandas DataFrame (or list[dict]).

    Columns: ec_cycle, scheduled_t_demand, supply,
             cumulative_scheduled_t_demand, cumulative_supply.
    """
    all_cycles = sorted(
        set(result.scheduled_t_demand_by_cycle) | set(result.supply_by_cycle)
    )
    cum_sched = 0
    cum_supply = 0
    rows = []
    for c in all_cycles:
        sched = result.scheduled_t_demand_by_cycle.get(c, 0)
        sup = result.supply_by_cycle.get(c, 0)
        cum_sched += sched
        cum_supply += sup
        rows.append({
            "ec_cycle": c,
            "scheduled_t_demand": sched,
            "supply": sup,
            "cumulative_scheduled_t_demand": cum_sched,
            "cumulative_supply": cum_supply,
        })
    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except ImportError:
        return rows


# ---------------------------------------------------------------------------
# Output helpers: print
# ---------------------------------------------------------------------------

def print_schedule_summary(result: CPSATScheduleResult) -> None:
    """Print a human-readable summary of the schedule result."""
    m = result.metrics
    cs = result.constraint_summary
    w = 42
    print("CP-SAT Schedule Summary")
    print("-" * 56)
    print(f"  {'status':<{w}} {result.status}")
    print(f"  {'makespan_cycles':<{w}} {result.makespan_cycles}")
    print(f"  {'objective_value':<{w}} {result.objective_value}")
    print(f"  {'solver_wall_time_seconds':<{w}} {result.solver_wall_time_seconds:.4f}" if result.solver_wall_time_seconds is not None else "")
    print()
    print(f"  {'num_demands':<{w}} {m.get('num_demands')}")
    print(f"  {'num_tokens_available':<{w}} {m.get('num_tokens')}")
    print(f"  {'tokens_used':<{w}} {m.get('total_magic_tokens_used')}")
    print(f"  {'token_utilization':<{w}} {m.get('token_utilization', 0):.2%}")
    print()
    print(f"  {'max_parallel_t_pprs':<{w}} {m.get('max_parallel_t_pprs')}")
    print(f"  {'avg_parallel_t_pprs_over_active_cycles':<{w}} {m.get('avg_parallel_t_pprs_over_active_cycles')}")
    print(f"  {'average_delay_vs_asap':<{w}} {m.get('average_delay_vs_asap', 0):.2f}")
    print(f"  {'max_delay_vs_asap':<{w}} {m.get('max_delay_vs_asap')}")
    print(f"  {'total_delay_vs_asap':<{w}} {m.get('total_delay_vs_asap')}")
    print()
    print(f"  {'dependency_edges_used':<{w}} {cs.dependency_edges_used}")
    print(f"  {'support_edges_used':<{w}} {cs.support_edges_used}")
    print(f"  {'num_support_no_overlap_groups':<{w}} {cs.num_support_no_overlap_constraints}")
    if result.logs:
        print()
        for log in result.logs:
            print(f"  [log] {log}")


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def plot_scheduled_t_demand_vs_supply(
    result: CPSATScheduleResult,
    path: str | None = None,
    title: str | None = None,
) -> None:
    """Bar chart: scheduled T-demand h(t) vs supply g(t) per EC cycle."""
    all_cycles = sorted(
        set(result.scheduled_t_demand_by_cycle) | set(result.supply_by_cycle)
    )
    if not all_cycles:
        return

    # Clip to a sensible display window so the figure width stays reasonable.
    # Show up to makespan * 2 + a small pad (or all demand cycles if makespan unknown).
    if result.makespan_cycles:
        cutoff = result.makespan_cycles * 2 + max(10, result.makespan_cycles)
    else:
        cutoff = max(all_cycles)
    all_cycles = [c for c in all_cycles if c <= cutoff]
    if not all_cycles:
        return

    demand_vals = [result.scheduled_t_demand_by_cycle.get(c, 0) for c in all_cycles]
    supply_vals = [result.supply_by_cycle.get(c, 0) for c in all_cycles]

    width = max(1.0, (all_cycles[-1] - all_cycles[0] + 1) * 0.018)
    fig_w = max(9, len(all_cycles) * 0.6 + 2)
    fig, ax = plt.subplots(figsize=(fig_w, 4))

    bar_w = 0.4
    xs = list(range(len(all_cycles)))
    ax.bar([x - bar_w / 2 for x in xs], demand_vals, width=bar_w,
           color="#E45756", edgecolor="#8b2021", label="Scheduled T-demand")
    ax.bar([x + bar_w / 2 for x in xs], supply_vals, width=bar_w,
           color="#4C78A8", edgecolor="#2a4a6e", label="Magic-state supply")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(c) for c in all_cycles], fontsize=8, rotation=45)
    ax.set_xlabel("EC cycle")
    ax.set_ylabel("Count")
    ax.set_title(title or f"Scheduled T-demand vs Supply  (makespan={result.makespan_cycles})")
    ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight", dpi=130)
    else:
        plt.show()
    plt.close(fig)


def plot_schedule_gantt(
    result: CPSATScheduleResult,
    path: str | None = None,
    title: str | None = None,
) -> None:
    """Horizontal Gantt chart: one row per demand, bar from start to end."""
    scheduled = sorted(result.scheduled_demands, key=lambda s: s.start_cycle)
    if not scheduled:
        return

    n = len(scheduled)
    fig_h = max(3, n * 0.4 + 1)
    fig, ax = plt.subplots(figsize=(12, fig_h))

    colors = ["#4C78A8", "#54A24B", "#E45756", "#F58518", "#72B7B2",
              "#B279A2", "#FF9DA7", "#9D755D", "#BAB0AC"]

    fac_ids = sorted({s.assigned_factory_id for s in scheduled if s.assigned_factory_id is not None})
    fac_color = {fid: colors[i % len(colors)] for i, fid in enumerate(fac_ids)}

    for row, s in enumerate(scheduled):
        dur = s.end_cycle - s.start_cycle
        color = fac_color.get(s.assigned_factory_id, "#AAAAAA")
        ax.barh(row, dur, left=s.start_cycle, height=0.6, color=color, edgecolor="white")
        label = f"{s.demand_id}\n{s.pauli_label or ''}"
        ax.text(s.start_cycle + dur / 2, row, f"{s.start_cycle}–{s.end_cycle}",
                ha="center", va="center", fontsize=6, color="white", fontweight="bold")

    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{s.demand_id}" for s in scheduled], fontsize=7)
    ax.set_xlabel("EC cycle")
    ax.set_title(title or f"Schedule Gantt  (makespan={result.makespan_cycles})")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    if fac_ids:
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=fac_color[fid], label=f"Factory {fid}")
            for fid in fac_ids
        ]
        ax.legend(handles=legend_elements, loc="lower right", fontsize=8)

    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight", dpi=130)
    else:
        plt.show()
    plt.close(fig)


def plot_cumulative_supply_vs_demand(
    result: CPSATScheduleResult,
    path: str | None = None,
    title: str | None = None,
) -> None:
    """Step chart: cumulative supply vs cumulative scheduled demand."""
    supply_cycles = sorted(result.cumulative_supply_by_cycle)
    demand_cycles = sorted(result.cumulative_scheduled_demand_by_cycle)

    if not supply_cycles and not demand_cycles:
        return

    fig, ax = plt.subplots(figsize=(11, 4))

    if supply_cycles:
        sup_vals = [result.cumulative_supply_by_cycle[c] for c in supply_cycles]
        ax.step(supply_cycles, sup_vals, where="post",
                color="#4C78A8", linewidth=2, label="Cumulative supply")
        ax.fill_between(supply_cycles, sup_vals, step="post",
                        alpha=0.12, color="#4C78A8")

    if demand_cycles:
        dem_vals = [result.cumulative_scheduled_demand_by_cycle[c] for c in demand_cycles]
        ax.step(demand_cycles, dem_vals, where="post",
                color="#E45756", linewidth=2, label="Cumulative scheduled demand")
        ax.fill_between(demand_cycles, dem_vals, step="post",
                        alpha=0.12, color="#E45756")

    ax.set_xlabel("EC cycle")
    ax.set_ylabel("Cumulative count")
    ax.set_title(title or "Cumulative Supply vs Cumulative Scheduled T-demand")
    ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight", dpi=130)
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Magic-pressure metrics
# ---------------------------------------------------------------------------

def compute_unconstrained_makespan(
    ppr_sequence: list,
    cpsat_config: CPSATSchedulerConfig | None = None,
    ec_config: "ec.PPRToECDemandConfig | None" = None,
) -> int:
    """Compute M_0(c): makespan when factory supply is not a bottleneck.

    Runs CP-SAT with one token available every EC cycle for every demand
    (num_factories = N_T, period_cycles = 1), so the only binding constraints
    are the anti-commutation dependency edges.  The resulting makespan lower-
    bounds what any real factory configuration can achieve for circuit *c*.

    Parameters
    ----------
    ppr_sequence : list[PPR]
        Second-pass (Policy-A) flat PPR sequence.
    cpsat_config : CPSATSchedulerConfig | None
        Scheduler config; uses default if None.
    ec_config : PPRToECDemandConfig | None
        EC-demand config; uses default (code_distance=1, injection_cycles=0) if None.

    Returns
    -------
    int
        M_0: unconstrained makespan in EC cycles.
    """
    import math as _math

    if cpsat_config is None:
        cpsat_config = CPSATSchedulerConfig()
    if ec_config is None:
        ec_config = ec.PPRToECDemandConfig()

    ec_program = ec.convert_second_pass_to_ec_demands(ppr_sequence, config=ec_config)
    graphs = cg.build_ppr_constraint_graphs(ppr_sequence)

    N_T = len(ec_program.demands)
    if N_T == 0:
        return 0

    # Place all N_T tokens at t=0 via initial_inventory; horizon_cycles=0 so
    # no periodic factory tokens are generated, keeping the model small.
    unlimited_factory = SimpleMagicFactoryConfig(
        num_factories=1,
        period_cycles=1,
        batch_size=1,
        horizon_cycles=0,
        initial_inventory=N_T,
        factory_latency=0,
    )
    supply = generate_simple_magic_supply(unlimited_factory)

    result = solve_cp_sat_schedule(ec_program, graphs, supply, config=cpsat_config)
    return result.makespan_cycles


def magic_pressure(
    N_T: int,
    M0: int,
    factory_period: int,
    num_factories: int,
) -> float:
    """Compute the magic pressure μ for a circuit and factory configuration.

    Definition::

        μ = (N_T / M_0) * (p / F)

    where:
      - N_T  = total number of non-Clifford (T-like) PPR demands in the circuit
      - M_0  = unconstrained makespan (see compute_unconstrained_makespan)
      - p    = factory period in EC cycles
      - F    = number of factories (tokens produced per period)

    Interpretation:
      - N_T / M_0   ≈ average T-demand throughput when supply is unlimited
      - p / F        = EC cycles needed to produce one token per factory
      - μ < 1  → factory produces faster than the circuit needs; no bottleneck
      - μ = 1  → factory supply exactly matches the dependency-limited demand rate
      - μ > 1  → factory is the bottleneck; makespan will exceed M_0

    Parameters
    ----------
    N_T : int
        Number of T-like demands.
    M0 : int
        Unconstrained makespan in EC cycles.
    factory_period : int
        Magic-state factory period p in EC cycles.
    num_factories : int
        Number of parallel factories F.

    Returns
    -------
    float
        Magic pressure μ.  Returns inf if M0 == 0.
    """
    if M0 == 0:
        return float("inf")
    return (N_T / M0) * (factory_period / num_factories)

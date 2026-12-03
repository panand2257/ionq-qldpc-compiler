"""tests/test_cp_sat_scheduler.py

Tests for cp_sat_scheduler.py — CP-SAT T-PPR scheduler.

Categories:
  1. Single demand, single token
  2. Token readiness constraint
  3. Token capacity (infeasible: 2 demands, 1 token)
  4. Two tokens, two demands
  5. Dependency edge enforced
  6. Support no-overlap enforced
  7. Disjoint support allows parallelism
  8. Support + dependency together
  9. Objective minimizes makespan via parallelism
  10. Infeasible: insufficient tokens
  11. Integration test (full pipeline)
  12. Existing test suite unchanged (import smoke)
"""
from __future__ import annotations

import math
import pytest

import first_pass_ppr as fp
import ec_demand_pass as ec
import ppr_constraint_graphs as cg
from magic_state_supply import (
    SimpleMagicFactoryConfig,
    generate_simple_magic_supply,
    MagicSupplyToken,
)
from cp_sat_scheduler import (
    CPSATSchedulerConfig,
    CPSATScheduleResult,
    CPSATSchedulerError,
    SchedulerProblem,
    solve_cp_sat_schedule,
    solve_cp_sat_schedule_from_problem,
    schedule_to_dataframe,
    scheduled_profile_to_dataframe,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def load_qiskit():
    fp.load_qiskit_support()


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _make_demand(
    demand_id: str,
    seq_pos: int,
    pauli: str,
    duration: int,
    asap_start: int = 0,
    magic_type: str = "T_MAGIC",
) -> ec.ECNonCliffordPPRDemand:
    support = tuple(i for i, c in enumerate(pauli) if c != "I")
    weight = sum(1 for c in pauli if c != "I")
    return ec.ECNonCliffordPPRDemand(
        demand_id=demand_id,
        ppr_id=f"test_{demand_id}",
        sequence_position=seq_pos,
        pauli_word=pauli,
        pauli_label=pauli,
        angle=math.pi / 4,
        angle_units=1,
        support=support,
        pauli_weight=weight,
        num_x=pauli.count("X"),
        num_y=pauli.count("Y"),
        num_z=pauli.count("Z"),
        required_magic_state_type=magic_type,
        magic_states_required=1,
        ppm_cycles=duration,
        injection_cycles=0,
        feedforward_cycles=0,
        correction_cycles=0,
        duration_cycles=duration,
        start_cycle=asap_start,
        end_cycle=asap_start + duration,
        metadata={},
    )


def _make_ec_program(demands: list[ec.ECNonCliffordPPRDemand]) -> ec.ECDemandProgram:
    return ec.ECDemandProgram(
        demands=demands,
        flat_sequence=[],
        config=ec.PPRToECDemandConfig(),
        t_demand_by_cycle={d.start_cycle: 1 for d in demands},
        metrics={"num_nonclifford_pprs": len(demands)},
        logs=[],
    )


def _make_node(
    node_id: str,
    pauli: str,
    order_index: int,
) -> cg.TPPRNode:
    support = tuple(i for i, c in enumerate(pauli) if c != "I")
    return cg.TPPRNode(
        node_id=node_id,
        ppr_id=f"ppr_{node_id}",
        order_index=order_index,
        layer_index=None,
        pauli_word=pauli,
        pauli_label=pauli,
        angle=math.pi / 4,
        angle_units=1,
        support=support,
        pauli_weight=sum(1 for c in pauli if c != "I"),
        metadata={},
    )


def _make_graphs(
    demands: list[ec.ECNonCliffordPPRDemand],
    dependency_edges: set | None = None,
    support_edges: set | None = None,
) -> cg.PPRConstraintGraphs:
    """Build a minimal PPRConstraintGraphs from a list of demands."""
    nodes = [
        _make_node(f"t{i}", d.pauli_word, d.sequence_position)
        for i, d in enumerate(demands)
    ]
    node_by_id = {n.node_id: n for n in nodes}

    dep_edges: set[tuple[str, str]] = dependency_edges or set()
    sup_edges: set[tuple[str, str]] = support_edges or set()

    # Build per_qubit_nodes
    per_qubit: dict[int, list[str]] = {}
    for node in nodes:
        for q in node.support:
            per_qubit.setdefault(q, []).append(node.node_id)

    return cg.PPRConstraintGraphs(
        nodes=nodes,
        node_by_id=node_by_id,
        dependency_edges=dep_edges,
        anticommutation_edges=set(),
        support_constraint_edges=sup_edges,
        per_qubit_nodes=per_qubit,
        metrics={
            "num_nodes": len(nodes),
            "num_dependency_edges": len(dep_edges),
            "num_anticommutation_edges": 0,
            "num_support_constraint_edges": len(sup_edges),
        },
        logs=[],
    )


def _make_tokens(n: int, ready_cycle: int = 0) -> list[MagicSupplyToken]:
    return [
        MagicSupplyToken(
            token_id=f"tok_{i}",
            ready_cycle=ready_cycle,
            factory_id=0,
            magic_state_type="T_MAGIC",
            batch_index=i,
            token_index_in_batch=0,
            metadata={},
        )
        for i in range(n)
    ]


def _make_supply_from_tokens(tokens: list[MagicSupplyToken]):
    from magic_state_supply import MagicSupplyProfile, SimpleMagicFactoryConfig
    supply_by_cycle: dict[int, int] = {}
    for tok in tokens:
        supply_by_cycle[tok.ready_cycle] = supply_by_cycle.get(tok.ready_cycle, 0) + 1
    cum: dict[int, int] = {}
    running = 0
    for c in sorted(supply_by_cycle):
        running += supply_by_cycle[c]
        cum[c] = running
    cfg = SimpleMagicFactoryConfig(num_factories=1, period_cycles=10, horizon_cycles=100)
    return MagicSupplyProfile(
        config=cfg,
        tokens=tokens,
        supply_by_cycle=supply_by_cycle,
        cumulative_supply_by_cycle=cum,
        initial_inventory_tokens=[],
        metrics={"total_tokens": len(tokens)},
        logs=[],
    )


_CFG = CPSATSchedulerConfig(
    max_solve_time_seconds=10.0,
    num_search_workers=2,
    log_constraints=False,
)


# ---------------------------------------------------------------------------
# 1. Single demand, single token
# ---------------------------------------------------------------------------

def test_single_demand_single_token():
    """Single demand duration 5, token ready at 0. Expect feasible, makespan=5."""
    d = _make_demand("D0", 0, "Z", duration=5, asap_start=0)
    ec_prog = _make_ec_program([d])
    graphs = _make_graphs([d])
    supply = _make_supply_from_tokens(_make_tokens(1, ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.makespan_cycles == 5
    s = result.scheduled_demands[0]
    assert s.start_cycle >= 0
    assert s.end_cycle == s.start_cycle + 5


# ---------------------------------------------------------------------------
# 2. Token readiness constraint
# ---------------------------------------------------------------------------

def test_token_readiness_pushes_start():
    """Demand duration 5, token ready at cycle 10. Start must be >= 10."""
    d = _make_demand("D0", 0, "Z", duration=5, asap_start=0)
    ec_prog = _make_ec_program([d])
    graphs = _make_graphs([d])
    supply = _make_supply_from_tokens(_make_tokens(1, ready_cycle=10))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    s = result.scheduled_demands[0]
    assert s.start_cycle >= 10
    assert s.end_cycle >= 15


# ---------------------------------------------------------------------------
# 3. Token capacity: 2 demands, 1 token → infeasible
# ---------------------------------------------------------------------------

def test_two_demands_one_token_infeasible():
    """Two demands, one token — must be infeasible."""
    d0 = _make_demand("D0", 0, "X", duration=5)
    d1 = _make_demand("D1", 2, "Z", duration=5)
    ec_prog = _make_ec_program([d0, d1])
    graphs = _make_graphs([d0, d1])
    supply = _make_supply_from_tokens(_make_tokens(1, ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status == "INFEASIBLE"


# ---------------------------------------------------------------------------
# 4. Two tokens, two demands
# ---------------------------------------------------------------------------

def test_two_tokens_two_demands():
    """Two demands, two tokens. Each token used at most once."""
    d0 = _make_demand("D0", 0, "X", duration=5)
    d1 = _make_demand("D1", 2, "Z", duration=5)
    ec_prog = _make_ec_program([d0, d1])
    graphs = _make_graphs([d0, d1])
    supply = _make_supply_from_tokens(_make_tokens(2, ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert len(result.scheduled_demands) == 2
    # Each token used at most once
    used_tokens = list(result.token_assignments.values())
    assert len(used_tokens) == len(set(used_tokens)), "Token used more than once"


# ---------------------------------------------------------------------------
# 5. Dependency edge: start_j >= end_i
# ---------------------------------------------------------------------------

def test_dependency_edge_enforced():
    """i->j dependency edge. start_j >= end_i must hold."""
    d0 = _make_demand("D0", 0, "Z", duration=5, asap_start=0)
    d1 = _make_demand("D1", 2, "X", duration=5, asap_start=5)
    ec_prog = _make_ec_program([d0, d1])
    dep_edges = {("t0", "t1")}
    graphs = _make_graphs([d0, d1], dependency_edges=dep_edges)
    supply = _make_supply_from_tokens(_make_tokens(2, ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    s0 = result.demand_start_cycles["D0"]
    e0 = result.demand_end_cycles["D0"]
    s1 = result.demand_start_cycles["D1"]
    assert s1 >= e0, (
        f"Dependency violated: start_D1={s1} < end_D0={e0}"
    )


# ---------------------------------------------------------------------------
# 6. Support no-overlap
# ---------------------------------------------------------------------------

def test_support_no_overlap_enforced():
    """Two demands on the same qubit. Intervals must not overlap."""
    d0 = _make_demand("D0", 0, "Z", duration=5)
    d1 = _make_demand("D1", 2, "Z", duration=5)  # same qubit 0
    ec_prog = _make_ec_program([d0, d1])
    # Both touch qubit 0, so per_qubit_nodes[0] = ["t0", "t1"]
    sup_edges = {("t0", "t1")}
    graphs = _make_graphs([d0, d1], support_edges=sup_edges)
    supply = _make_supply_from_tokens(_make_tokens(2, ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    s0 = result.demand_start_cycles["D0"]
    e0 = result.demand_end_cycles["D0"]
    s1 = result.demand_start_cycles["D1"]
    e1 = result.demand_end_cycles["D1"]
    # Intervals must not overlap: one ends before the other starts
    non_overlap = (e0 <= s1) or (e1 <= s0)
    assert non_overlap, (
        f"Support no-overlap violated: D0=[{s0},{e0}), D1=[{s1},{e1})"
    )


# ---------------------------------------------------------------------------
# 7. Disjoint support allows parallelism
# ---------------------------------------------------------------------------

def test_disjoint_support_can_parallelize():
    """Two demands on different qubits with no dependency. May start at same cycle."""
    d0 = _make_demand("D0", 0, "ZI", duration=5)   # qubit 0
    d1 = _make_demand("D1", 2, "IZ", duration=5)   # qubit 1
    ec_prog = _make_ec_program([d0, d1])
    # No support edges (disjoint qubits), no dependency edges
    graphs = _make_graphs([d0, d1])
    supply = _make_supply_from_tokens(_make_tokens(2, ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    s0 = result.demand_start_cycles["D0"]
    s1 = result.demand_start_cycles["D1"]
    # Allowed to be parallel (we can't assert they ARE parallel in general,
    # but makespan should be <= 5 since no blocking constraint)
    assert result.makespan_cycles <= 5, (
        f"Expected makespan<=5 for parallel disjoint-support demands, "
        f"got {result.makespan_cycles}; s0={s0}, s1={s1}"
    )


# ---------------------------------------------------------------------------
# 8. Support + dependency together
# ---------------------------------------------------------------------------

def test_support_and_dependency_both_respected():
    """Demand pair: dependency i->j AND support conflict. Both constraints active."""
    d0 = _make_demand("D0", 0, "Z", duration=5)
    d1 = _make_demand("D1", 2, "Z", duration=5)
    ec_prog = _make_ec_program([d0, d1])
    dep_edges = {("t0", "t1")}
    sup_edges = {("t0", "t1")}
    graphs = _make_graphs([d0, d1], dependency_edges=dep_edges, support_edges=sup_edges)
    supply = _make_supply_from_tokens(_make_tokens(2, ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    s0 = result.demand_start_cycles["D0"]
    e0 = result.demand_end_cycles["D0"]
    s1 = result.demand_start_cycles["D1"]
    e1 = result.demand_end_cycles["D1"]
    assert s1 >= e0, f"Dependency violated: start_D1={s1} < end_D0={e0}"
    non_overlap = (e0 <= s1) or (e1 <= s0)
    assert non_overlap, f"Support overlap: D0=[{s0},{e0}), D1=[{s1},{e1})"


# ---------------------------------------------------------------------------
# 9. Objective minimizes makespan via parallelism
# ---------------------------------------------------------------------------

def test_objective_minimizes_makespan():
    """Three independent demands on disjoint qubits. CP-SAT should pack them
    in parallel. Expected makespan = max(duration) = 5, not sum = 15."""
    d0 = _make_demand("D0", 0, "ZII", duration=5)
    d1 = _make_demand("D1", 2, "IZI", duration=5)
    d2 = _make_demand("D2", 4, "IIZ", duration=5)
    ec_prog = _make_ec_program([d0, d1, d2])
    graphs = _make_graphs([d0, d1, d2])   # no edges: disjoint qubits, no deps
    supply = _make_supply_from_tokens(_make_tokens(3, ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    # All three can run in parallel since no support overlap and no dependency
    assert result.makespan_cycles <= 5, (
        f"Expected makespan<=5 for fully parallel demands, "
        f"got {result.makespan_cycles}"
    )


# ---------------------------------------------------------------------------
# 10. Infeasible: insufficient tokens
# ---------------------------------------------------------------------------

def test_insufficient_tokens_returns_infeasible():
    """Three demands, two tokens. Must be infeasible."""
    demands = [_make_demand(f"D{i}", i * 2, "Z", duration=5) for i in range(3)]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply_from_tokens(_make_tokens(2, ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status == "INFEASIBLE"
    assert result.makespan_cycles is None
    assert result.scheduled_demands == []


# ---------------------------------------------------------------------------
# 11. Integration test — full pipeline
# ---------------------------------------------------------------------------

def test_integration_toffoli_full_pipeline():
    """Full pipeline: Toffoli -> first pass -> second pass -> EC demands
    -> constraint graphs -> magic supply -> CP-SAT.
    7 T-gates; with F=2 factories, horizon=200 -> expect feasible result."""
    import second_pass_commutation as sp

    # Build Toffoli
    qc = fp.QuantumCircuit(3)
    qc.h(2)
    qc.cx(1, 2); qc.tdg(2)
    qc.cx(0, 2); qc.t(2)
    qc.cx(1, 2); qc.tdg(2)
    qc.cx(0, 2); qc.t(1); qc.t(2); qc.h(2)
    qc.cx(0, 1); qc.t(0); qc.tdg(1); qc.cx(0, 1)

    _, raw_seq = fp.expand_circuit_to_raw_pprs(qc)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)

    ec_prog = ec.convert_second_pass_to_ec_demands(
        final_seq, config=ec.PPRToECDemandConfig(code_distance=7)
    )
    graphs = cg.build_ppr_constraint_graphs(final_seq)
    cg.validate_ppr_constraint_graphs(graphs)

    supply_cfg = SimpleMagicFactoryConfig(
        num_factories=2, period_cycles=10, batch_size=1, horizon_cycles=200,
    )
    supply = generate_simple_magic_supply(supply_cfg)

    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)

    assert result.status in ("OPTIMAL", "FEASIBLE"), (
        f"Toffoli integration failed with status {result.status}. "
        f"Logs: {result.logs}"
    )
    n = len(ec_prog.demands)
    assert len(result.scheduled_demands) == n
    assert result.makespan_cycles is not None
    assert result.makespan_cycles > 0

    # All demands have a token assigned
    for s in result.scheduled_demands:
        assert s.assigned_token_id != "UNASSIGNED", (
            f"Demand {s.demand_id} has no token assigned"
        )

    # All demands start after their assigned token is ready
    for s in result.scheduled_demands:
        assert s.start_cycle >= s.token_ready_cycle, (
            f"Demand {s.demand_id} starts at {s.start_cycle} but "
            f"token ready at {s.token_ready_cycle}"
        )

    # Dependency edges respected
    node_to_idx = {graphs.nodes[i].node_id: i for i in range(n)}
    for src_nid, dst_nid in graphs.dependency_edges:
        src_i = node_to_idx[src_nid]
        dst_i = node_to_idx[dst_nid]
        src_end = result.scheduled_demands[src_i].end_cycle
        dst_start = result.scheduled_demands[dst_i].start_cycle
        assert dst_start >= src_end, (
            f"Dependency {src_nid}->{dst_nid} violated: "
            f"dst_start={dst_start} < src_end={src_end}"
        )


def test_integration_toffoli_undersupplied():
    """Intentionally give fewer tokens than demands: must be infeasible."""
    import second_pass_commutation as sp

    qc = fp.QuantumCircuit(3)
    qc.h(2); qc.cx(1, 2); qc.tdg(2); qc.cx(0, 2); qc.t(2)
    qc.cx(1, 2); qc.tdg(2); qc.cx(0, 2); qc.t(1); qc.t(2)
    qc.h(2); qc.cx(0, 1); qc.t(0); qc.tdg(1); qc.cx(0, 1)

    _, raw_seq = fp.expand_circuit_to_raw_pprs(qc)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)

    ec_prog = ec.convert_second_pass_to_ec_demands(final_seq)
    graphs = cg.build_ppr_constraint_graphs(final_seq)
    n = len(ec_prog.demands)

    # Only provide n-1 tokens
    supply = _make_supply_from_tokens(_make_tokens(max(0, n - 1), ready_cycle=0))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status == "INFEASIBLE"


# ---------------------------------------------------------------------------
# 12. Convenience API
# ---------------------------------------------------------------------------

def test_scheduler_problem_wrapper():
    """solve_cp_sat_schedule_from_problem is a thin wrapper."""
    d = _make_demand("D0", 0, "Z", duration=5)
    ec_prog = _make_ec_program([d])
    graphs = _make_graphs([d])
    supply = _make_supply_from_tokens(_make_tokens(1))
    problem = SchedulerProblem(ec_program=ec_prog, constraint_graphs=graphs)
    result = solve_cp_sat_schedule_from_problem(problem, supply, config=_CFG)
    assert result.status in ("OPTIMAL", "FEASIBLE")


# ---------------------------------------------------------------------------
# 13. DataFrame helpers
# ---------------------------------------------------------------------------

def test_schedule_to_dataframe():
    d = _make_demand("D0", 0, "Z", duration=5)
    ec_prog = _make_ec_program([d])
    graphs = _make_graphs([d])
    supply = _make_supply_from_tokens(_make_tokens(1))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    rows = schedule_to_dataframe(result)
    try:
        import pandas as pd
        assert isinstance(rows, pd.DataFrame)
        assert len(rows) == 1
        assert "start_cycle" in rows.columns
    except ImportError:
        assert isinstance(rows, list)
        assert len(rows) == 1


def test_scheduled_profile_to_dataframe():
    d = _make_demand("D0", 0, "Z", duration=5)
    ec_prog = _make_ec_program([d])
    graphs = _make_graphs([d])
    supply = _make_supply_from_tokens(_make_tokens(1))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    rows = scheduled_profile_to_dataframe(result)
    try:
        import pandas as pd
        assert isinstance(rows, pd.DataFrame)
        assert "ec_cycle" in rows.columns
    except ImportError:
        assert isinstance(rows, list)


# ---------------------------------------------------------------------------
# 14. Plot helpers do not crash
# ---------------------------------------------------------------------------

def test_plots_do_not_crash(tmp_path):
    from cp_sat_scheduler import (
        plot_scheduled_t_demand_vs_supply,
        plot_schedule_gantt,
        plot_cumulative_supply_vs_demand,
    )
    d0 = _make_demand("D0", 0, "ZI", duration=5)
    d1 = _make_demand("D1", 2, "IZ", duration=5)
    ec_prog = _make_ec_program([d0, d1])
    graphs = _make_graphs([d0, d1])
    supply = _make_supply_from_tokens(_make_tokens(2))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    if result.status not in ("OPTIMAL", "FEASIBLE"):
        pytest.skip("Skipping plot test: solver returned infeasible")

    for fn, name in [
        (plot_scheduled_t_demand_vs_supply, "demand_vs_supply.png"),
        (plot_schedule_gantt, "gantt.png"),
        (plot_cumulative_supply_vs_demand, "cumulative.png"),
    ]:
        out = str(tmp_path / name)
        fn(result, path=out)
        import os
        assert os.path.exists(out) and os.path.getsize(out) > 0


# ---------------------------------------------------------------------------
# 15. Config validation
# ---------------------------------------------------------------------------

def test_config_validation_max_solve_time():
    with pytest.raises(CPSATSchedulerError, match="max_solve_time"):
        CPSATSchedulerConfig(max_solve_time_seconds=0.0).validate()


def test_config_validation_workers():
    with pytest.raises(CPSATSchedulerError, match="num_search_workers"):
        CPSATSchedulerConfig(num_search_workers=0).validate()


def test_config_validation_horizon():
    with pytest.raises(CPSATSchedulerError, match="horizon_cycles"):
        CPSATSchedulerConfig(horizon_cycles=-1).validate()


def test_config_validation_bad_objective():
    with pytest.raises(CPSATSchedulerError, match="objective"):
        CPSATSchedulerConfig(objective="invalid").validate()


# ---------------------------------------------------------------------------
# 16. Empty demand list returns trivial optimal
# ---------------------------------------------------------------------------

def test_empty_demands_trivial_schedule():
    ec_prog = _make_ec_program([])
    graphs = _make_graphs([])
    supply = _make_supply_from_tokens(_make_tokens(2))
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)
    assert result.status == "OPTIMAL"
    assert result.makespan_cycles == 0
    assert result.scheduled_demands == []


# ---------------------------------------------------------------------------
# 17. Mismatched demand/node count raises clear error
# ---------------------------------------------------------------------------

def test_mismatched_demand_node_count():
    from cp_sat_scheduler import CPSATSchedulerError as E
    d0 = _make_demand("D0", 0, "Z", duration=5)
    d1 = _make_demand("D1", 2, "X", duration=5)
    ec_prog = _make_ec_program([d0, d1])
    # Graphs has only 1 node
    graphs = _make_graphs([d0])
    supply = _make_supply_from_tokens(_make_tokens(2))
    with pytest.raises(E, match="demands but constraint_graphs"):
        solve_cp_sat_schedule(ec_prog, graphs, supply, config=_CFG)


# ---------------------------------------------------------------------------
# IDF helpers
# ---------------------------------------------------------------------------

def _idf_cfg(**kwargs) -> CPSATSchedulerConfig:
    """CPSATSchedulerConfig with assume_identical_factories=True."""
    return CPSATSchedulerConfig(
        max_solve_time_seconds=10.0,
        num_search_workers=2,
        log_constraints=False,
        assume_identical_factories=True,
        **kwargs,
    )


def _make_supply_f_factories(
    F: int,
    period: int,
    n_periods: int,
    ready_cycle_offset: int = 0,
) -> "MagicSupplyProfile":
    """Create a supply with F identical factories, each producing 1 token every `period` cycles."""
    tokens = []
    idx = 0
    for period_k in range(n_periods):
        cycle = ready_cycle_offset + (period_k + 1) * period
        for f in range(F):
            tokens.append(MagicSupplyToken(
                token_id=f"tok_{idx}",
                ready_cycle=cycle,
                factory_id=f,
                magic_state_type="T_MAGIC",
                batch_index=period_k,
                token_index_in_batch=f,
                metadata={},
            ))
            idx += 1
    return _make_supply_from_tokens(tokens)


# ---------------------------------------------------------------------------
# 18. IDF — basic feasibility (single demand, single slot)
# ---------------------------------------------------------------------------

def test_idf_single_demand_single_slot():
    """IDF mode: one demand, F=1 factory, one period. Must schedule feasibly."""
    d = _make_demand("D0", 0, "Z", duration=1, asap_start=0)
    ec_prog = _make_ec_program([d])
    graphs = _make_graphs([d])
    supply = _make_supply_f_factories(F=1, period=5, n_periods=1)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_idf_cfg())
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert len(result.scheduled_demands) == 1
    s = result.scheduled_demands[0]
    assert s.start_cycle >= 5          # only slot is at cycle 5
    assert s.assigned_token_id != "UNASSIGNED"


# ---------------------------------------------------------------------------
# 19. IDF — readiness constraint pushes start to slot cycle
# ---------------------------------------------------------------------------

def test_idf_readiness_pushes_start_to_slot():
    """IDF mode: slot ready at cycle 10. Demand must start >= 10."""
    d = _make_demand("D0", 0, "Z", duration=1, asap_start=0)
    ec_prog = _make_ec_program([d])
    graphs = _make_graphs([d])
    supply = _make_supply_f_factories(F=2, period=10, n_periods=1)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_idf_cfg())
    assert result.status in ("OPTIMAL", "FEASIBLE")
    s = result.scheduled_demands[0]
    assert s.start_cycle >= 10
    assert s.token_ready_cycle == 10


# ---------------------------------------------------------------------------
# 20. IDF — slot capacity: 1 slot with cap=1 can't serve 2 demands simultaneously
# ---------------------------------------------------------------------------

def test_idf_slot_capacity_serialises_demands():
    """IDF mode: F=1 factory, 1 period → cap=1 per slot.
    2 demands both assigned to slot 0; they cannot both start there.
    With only one slot total, second demand has no slot → infeasible."""
    d0 = _make_demand("D0", 0, "ZI", duration=1)
    d1 = _make_demand("D1", 2, "IZ", duration=1)
    ec_prog = _make_ec_program([d0, d1])
    graphs = _make_graphs([d0, d1])
    # Only one slot, capacity 1 — cannot satisfy 2 demands
    supply = _make_supply_f_factories(F=1, period=5, n_periods=1)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_idf_cfg())
    assert result.status == "INFEASIBLE"


# ---------------------------------------------------------------------------
# 21. IDF — F=2 allows 2 demands in the same slot (parallel)
# ---------------------------------------------------------------------------

def test_idf_f2_allows_two_demands_same_slot():
    """IDF mode: F=2 factories, 1 period → slot capacity=2.
    2 independent demands can both use slot 0 and start at the same cycle."""
    d0 = _make_demand("D0", 0, "ZI", duration=1)
    d1 = _make_demand("D1", 2, "IZ", duration=1)
    ec_prog = _make_ec_program([d0, d1])
    graphs = _make_graphs([d0, d1])  # disjoint qubits, no dependency
    supply = _make_supply_f_factories(F=2, period=5, n_periods=1)
    result = solve_cp_sat_schedule(
        ec_prog, graphs, supply,
        config=_idf_cfg(resource_constraint_mode="commutativity_only"),
    )
    assert result.status in ("OPTIMAL", "FEASIBLE")
    # Both demands assigned to the single slot at cycle 5
    for s in result.scheduled_demands:
        assert s.start_cycle >= 5
    assert result.makespan_cycles is not None


# ---------------------------------------------------------------------------
# 22. IDF — dependency edges are respected
# ---------------------------------------------------------------------------

def test_idf_dependency_edge_respected():
    """IDF mode: dependency i->j must give start_j >= end_i."""
    d0 = _make_demand("D0", 0, "Z", duration=1, asap_start=0)
    d1 = _make_demand("D1", 2, "X", duration=1, asap_start=1)
    ec_prog = _make_ec_program([d0, d1])
    dep_edges = {("t0", "t1")}
    graphs = _make_graphs([d0, d1], dependency_edges=dep_edges)
    supply = _make_supply_f_factories(F=2, period=5, n_periods=4)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_idf_cfg())
    assert result.status in ("OPTIMAL", "FEASIBLE")
    e0 = result.demand_end_cycles["D0"]
    s1 = result.demand_start_cycles["D1"]
    assert s1 >= e0, f"Dependency violated: start_D1={s1} < end_D0={e0}"


# ---------------------------------------------------------------------------
# 23. IDF — real tokens assigned (not UNASSIGNED)
# ---------------------------------------------------------------------------

def test_idf_real_tokens_assigned():
    """IDF extraction must assign real token IDs, not UNASSIGNED."""
    demands = [_make_demand(f"D{i}", i * 2, "Z", duration=1) for i in range(4)]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply_f_factories(F=2, period=5, n_periods=3)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_idf_cfg())
    assert result.status in ("OPTIMAL", "FEASIBLE")
    for s in result.scheduled_demands:
        assert s.assigned_token_id != "UNASSIGNED", (
            f"Demand {s.demand_id} has no real token assigned"
        )
    # Token IDs must be distinct (each token used at most once)
    used = [s.assigned_token_id for s in result.scheduled_demands]
    assert len(used) == len(set(used)), "Same token assigned to multiple demands"


# ---------------------------------------------------------------------------
# 24. IDF — start_cycle >= token_ready_cycle for every demand
# ---------------------------------------------------------------------------

def test_idf_start_cycle_respects_token_ready():
    """Every demand in IDF mode must start at or after its token's ready_cycle."""
    demands = [_make_demand(f"D{i}", i * 2, "Z", duration=1) for i in range(3)]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply_f_factories(F=1, period=5, n_periods=5)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=_idf_cfg())
    assert result.status in ("OPTIMAL", "FEASIBLE")
    for s in result.scheduled_demands:
        assert s.start_cycle >= s.token_ready_cycle, (
            f"Demand {s.demand_id}: start {s.start_cycle} < "
            f"token_ready {s.token_ready_cycle}"
        )


# ---------------------------------------------------------------------------
# 25. IDF — makespan matches standard mode (Toffoli full pipeline)
# ---------------------------------------------------------------------------

def test_idf_makespan_matches_standard_toffoli():
    """IDF mode must produce the same optimal makespan as standard mode
    for Toffoli (7 T-gates) with F=2 factories.  Factories are identical
    (SimpleMagicFactoryConfig), so the IDF reformulation is exact."""
    import second_pass_commutation as sp

    qc = fp.QuantumCircuit(3)
    qc.h(2)
    qc.cx(1, 2); qc.tdg(2)
    qc.cx(0, 2); qc.t(2)
    qc.cx(1, 2); qc.tdg(2)
    qc.cx(0, 2); qc.t(1); qc.t(2); qc.h(2)
    qc.cx(0, 1); qc.t(0); qc.tdg(1); qc.cx(0, 1)

    _, raw_seq = fp.expand_circuit_to_raw_pprs(qc)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)

    ec_prog = ec.convert_second_pass_to_ec_demands(
        final_seq, config=ec.PPRToECDemandConfig(code_distance=7)
    )
    graphs = cg.build_ppr_constraint_graphs(final_seq)

    supply_cfg = SimpleMagicFactoryConfig(
        num_factories=2, period_cycles=10, batch_size=1, horizon_cycles=200,
    )
    supply = generate_simple_magic_supply(supply_cfg)

    base_cfg = CPSATSchedulerConfig(
        max_solve_time_seconds=10.0,
        num_search_workers=2,
        log_constraints=False,
        resource_constraint_mode="commutativity_only",
    )
    idf_cfg = CPSATSchedulerConfig(
        max_solve_time_seconds=10.0,
        num_search_workers=2,
        log_constraints=False,
        resource_constraint_mode="commutativity_only",
        assume_identical_factories=True,
    )

    r_std = solve_cp_sat_schedule(ec_prog, graphs, supply, config=base_cfg)
    r_idf = solve_cp_sat_schedule(ec_prog, graphs, supply, config=idf_cfg)

    assert r_std.status in ("OPTIMAL", "FEASIBLE"), f"Standard failed: {r_std.status}"
    assert r_idf.status in ("OPTIMAL", "FEASIBLE"), f"IDF failed: {r_idf.status}"
    assert r_idf.makespan_cycles == r_std.makespan_cycles, (
        f"Makespan mismatch: IDF={r_idf.makespan_cycles} vs std={r_std.makespan_cycles}"
    )

    # IDF schedule is internally consistent
    n = len(ec_prog.demands)
    assert len(r_idf.scheduled_demands) == n
    for s in r_idf.scheduled_demands:
        assert s.assigned_token_id != "UNASSIGNED"
        assert s.start_cycle >= s.token_ready_cycle
    # Dependency edges respected
    node_to_idx = {graphs.nodes[i].node_id: i for i in range(n)}
    for src_nid, dst_nid in graphs.dependency_edges:
        src_end = r_idf.scheduled_demands[node_to_idx[src_nid]].end_cycle
        dst_start = r_idf.scheduled_demands[node_to_idx[dst_nid]].start_cycle
        assert dst_start >= src_end, (
            f"IDF dependency {src_nid}->{dst_nid} violated"
        )

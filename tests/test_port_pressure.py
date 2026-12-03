"""tests/test_port_pressure.py

Tests for the port-pressure scheduling mode in cp_sat_scheduler.py.

Categories:
  1. Helper function correctness (local_pauli, consumes_x/z_port, port_access_profile)
  2. validate() rejects invalid resource_constraint_mode and budgets
  3. Y Pauli consumes both X and Z ports
  4. port_pressure mode: overlapping support is allowed when ports are free
  5. port_pressure mode: over-budget simultaneous access forces serialisation
  6. support_no_overlap mode: any support overlap forces serialisation (regression)
  7. budget sweep: tighter budget → equal-or-larger makespan
"""
from __future__ import annotations

import math
import pytest

import first_pass_ppr as fp
import ec_demand_pass as ec
import ppr_constraint_graphs as cg
from magic_state_supply import MagicSupplyProfile, MagicSupplyToken, SimpleMagicFactoryConfig
from cp_sat_scheduler import (
    CPSATSchedulerConfig,
    CPSATSchedulerError,
    solve_cp_sat_schedule,
    local_pauli,
    consumes_x_port,
    consumes_z_port,
    port_access_profile,
)


# ---------------------------------------------------------------------------
# Module-level fixture: load Qiskit lazily once
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def load_qiskit():
    fp.load_qiskit_support()


# ---------------------------------------------------------------------------
# Shared test helpers (copied from test_cp_sat_scheduler.py pattern)
# ---------------------------------------------------------------------------

def _make_demand(
    demand_id: str,
    seq_pos: int,
    pauli: str,
    duration: int = 1,
    asap_start: int = 0,
    magic_type: str = "T_MAGIC",
) -> ec.ECNonCliffordPPRDemand:
    support = tuple(i for i, c in enumerate(pauli) if c != "I")
    weight = sum(1 for c in pauli if c != "I")
    return ec.ECNonCliffordPPRDemand(
        demand_id=demand_id,
        ppr_id=f"ppr_{demand_id}",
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


def _make_node(node_id: str, pauli: str, order_index: int) -> cg.TPPRNode:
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
    nodes = [
        _make_node(f"t{i}", d.pauli_word, d.sequence_position)
        for i, d in enumerate(demands)
    ]
    node_by_id = {n.node_id: n for n in nodes}
    dep_edges: set[tuple[str, str]] = dependency_edges or set()
    sup_edges: set[tuple[str, str]] = support_edges or set()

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


def _make_supply(tokens: list[MagicSupplyToken]) -> MagicSupplyProfile:
    supply_by_cycle: dict[int, int] = {}
    for tok in tokens:
        supply_by_cycle[tok.ready_cycle] = supply_by_cycle.get(tok.ready_cycle, 0) + 1
    cum: dict[int, int] = {}
    running = 0
    for c in sorted(supply_by_cycle):
        running += supply_by_cycle[c]
        cum[c] = running
    cfg = SimpleMagicFactoryConfig(num_factories=1, period_cycles=10, horizon_cycles=200)
    return MagicSupplyProfile(
        config=cfg,
        tokens=tokens,
        supply_by_cycle=supply_by_cycle,
        cumulative_supply_by_cycle=cum,
        initial_inventory_tokens=[],
        metrics={"total_tokens": len(tokens)},
        logs=[],
    )


_BASE_CFG = CPSATSchedulerConfig(
    max_solve_time_seconds=10.0,
    num_search_workers=2,
    log_constraints=False,
    require_optimal=False,
)


def _pp_cfg(**kw) -> CPSATSchedulerConfig:
    """Return a port-pressure config with optional keyword overrides."""
    base = dict(
        max_solve_time_seconds=10.0,
        num_search_workers=2,
        log_constraints=False,
        require_optimal=False,
        resource_constraint_mode="port_pressure",
        x_port_budget=1,
        z_port_budget=1,
    )
    base.update(kw)
    return CPSATSchedulerConfig(**base)


# ---------------------------------------------------------------------------
# 1. Helper function correctness
# ---------------------------------------------------------------------------

class TestHelperFunctions:
    def test_local_pauli_basic(self):
        assert local_pauli("XIZYI", 0) == "X"
        assert local_pauli("XIZYI", 1) == "I"
        assert local_pauli("XIZYI", 2) == "Z"
        assert local_pauli("XIZYI", 3) == "Y"
        assert local_pauli("XIZYI", 4) == "I"

    def test_local_pauli_out_of_range(self):
        assert local_pauli("XZ", 5) == "I"
        assert local_pauli("XZ", -1) == "I"

    def test_consumes_x_port_x(self):
        assert consumes_x_port("XII", 0) is True
        assert consumes_x_port("XII", 1) is False

    def test_consumes_x_port_y(self):
        assert consumes_x_port("IYI", 1) is True

    def test_consumes_x_port_z(self):
        assert consumes_x_port("ZII", 0) is False

    def test_consumes_z_port_z(self):
        assert consumes_z_port("ZII", 0) is True
        assert consumes_z_port("ZII", 1) is False

    def test_consumes_z_port_y(self):
        assert consumes_z_port("IYI", 1) is True

    def test_consumes_z_port_x(self):
        assert consumes_z_port("XII", 0) is False

    def test_y_consumes_both_ports(self):
        pw = "IYI"
        assert consumes_x_port(pw, 1) is True
        assert consumes_z_port(pw, 1) is True

    def test_port_access_profile_x(self):
        profile = port_access_profile("XII")
        assert profile == {0: {"x_port": True, "z_port": False}}

    def test_port_access_profile_z(self):
        profile = port_access_profile("IZI")
        assert profile == {1: {"x_port": False, "z_port": True}}

    def test_port_access_profile_y(self):
        profile = port_access_profile("IYI")
        assert profile == {1: {"x_port": True, "z_port": True}}

    def test_port_access_profile_identity_excluded(self):
        profile = port_access_profile("III")
        assert profile == {}

    def test_port_access_profile_multi(self):
        profile = port_access_profile("XZY")
        assert profile[0] == {"x_port": True, "z_port": False}
        assert profile[1] == {"x_port": False, "z_port": True}
        assert profile[2] == {"x_port": True, "z_port": True}


# ---------------------------------------------------------------------------
# 2. validate() rejects invalid modes and budgets
# ---------------------------------------------------------------------------

class TestValidate:
    def test_invalid_mode_raises(self):
        cfg = CPSATSchedulerConfig(resource_constraint_mode="overlap")
        with pytest.raises(CPSATSchedulerError, match="resource_constraint_mode"):
            cfg.validate()

    def test_valid_modes_accepted(self):
        for mode in ("support_no_overlap", "port_pressure"):
            cfg = CPSATSchedulerConfig(resource_constraint_mode=mode)
            cfg.validate()  # must not raise

    def test_x_budget_zero_raises(self):
        cfg = CPSATSchedulerConfig(resource_constraint_mode="port_pressure", x_port_budget=0)
        with pytest.raises(CPSATSchedulerError, match="x_port_budget"):
            cfg.validate()

    def test_z_budget_zero_raises(self):
        cfg = CPSATSchedulerConfig(resource_constraint_mode="port_pressure", z_port_budget=0)
        with pytest.raises(CPSATSchedulerError, match="z_port_budget"):
            cfg.validate()

    def test_negative_budget_raises(self):
        cfg = CPSATSchedulerConfig(resource_constraint_mode="port_pressure", x_port_budget=-1)
        with pytest.raises(CPSATSchedulerError, match="x_port_budget"):
            cfg.validate()


# ---------------------------------------------------------------------------
# 3. Y Pauli consumes both X and Z ports — serialised by budget=1
# ---------------------------------------------------------------------------

def test_y_pauli_consumes_both_ports_serialised():
    """Three Y demands on q0. Budget=1 for both ports → sequential, makespan=3."""
    demands = [
        _make_demand("D0", 0, "Y", duration=1),
        _make_demand("D1", 1, "Y", duration=1),
        _make_demand("D2", 2, "Y", duration=1),
    ]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply(_make_tokens(3, ready_cycle=0))
    cfg = _pp_cfg(x_port_budget=1, z_port_budget=1)

    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=cfg)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.makespan_cycles == 3


# ---------------------------------------------------------------------------
# 4. port_pressure allows overlapping support when ports are free
# ---------------------------------------------------------------------------

def test_port_pressure_allows_parallel_x_and_z_on_same_qubit():
    """One X and one Z on the same qubit. Ports are different → can overlap.

    In support_no_overlap mode these would be forced sequential (makespan=2).
    In port_pressure mode with budget>=1 they can run in parallel (makespan=1).
    """
    d0 = _make_demand("D0", 0, "X", duration=1)
    d1 = _make_demand("D1", 1, "Z", duration=1)
    demands = [d0, d1]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply(_make_tokens(2, ready_cycle=0))

    pp_cfg = _pp_cfg(x_port_budget=1, z_port_budget=1)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=pp_cfg)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    # X and Z use different ports → can run simultaneously
    assert result.makespan_cycles == 1


def test_support_no_overlap_forces_sequential_x_and_z():
    """Same X/Z pair under support_no_overlap → makespan=2."""
    d0 = _make_demand("D0", 0, "X", duration=1)
    d1 = _make_demand("D1", 1, "Z", duration=1)
    demands = [d0, d1]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply(_make_tokens(2, ready_cycle=0))

    sno_cfg = CPSATSchedulerConfig(
        resource_constraint_mode="support_no_overlap",
        max_solve_time_seconds=10.0,
        num_search_workers=2,
        log_constraints=False,
    )
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=sno_cfg)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.makespan_cycles == 2


# ---------------------------------------------------------------------------
# 5. port_pressure: over-budget simultaneous access forces serialisation
# ---------------------------------------------------------------------------

def test_port_pressure_x_budget_1_forces_serial():
    """Two X demands on q0. x_port_budget=1 → sequential, makespan=2."""
    d0 = _make_demand("D0", 0, "X", duration=1)
    d1 = _make_demand("D1", 1, "X", duration=1)
    demands = [d0, d1]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply(_make_tokens(2, ready_cycle=0))

    cfg = _pp_cfg(x_port_budget=1, z_port_budget=1)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=cfg)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.makespan_cycles == 2


def test_port_pressure_x_budget_2_allows_parallel():
    """Two X demands on q0. x_port_budget=2 → can overlap, makespan=1."""
    d0 = _make_demand("D0", 0, "X", duration=1)
    d1 = _make_demand("D1", 1, "X", duration=1)
    demands = [d0, d1]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply(_make_tokens(2, ready_cycle=0))

    cfg = _pp_cfg(x_port_budget=2, z_port_budget=2)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=cfg)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.makespan_cycles == 1


def test_port_pressure_z_budget_1_forces_serial():
    """Two Z demands on q0. z_port_budget=1 → sequential, makespan=2."""
    d0 = _make_demand("D0", 0, "Z", duration=1)
    d1 = _make_demand("D1", 1, "Z", duration=1)
    demands = [d0, d1]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply(_make_tokens(2, ready_cycle=0))

    cfg = _pp_cfg(x_port_budget=1, z_port_budget=1)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=cfg)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.makespan_cycles == 2


# ---------------------------------------------------------------------------
# 6. support_no_overlap regression — must still block all overlap
# ---------------------------------------------------------------------------

def test_support_no_overlap_regression_two_x_on_same_qubit():
    """Two X demands on q0 under support_no_overlap → still sequential."""
    d0 = _make_demand("D0", 0, "X", duration=1)
    d1 = _make_demand("D1", 1, "X", duration=1)
    demands = [d0, d1]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply(_make_tokens(2, ready_cycle=0))

    cfg = CPSATSchedulerConfig(
        resource_constraint_mode="support_no_overlap",
        max_solve_time_seconds=10.0,
        num_search_workers=2,
        log_constraints=False,
    )
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=cfg)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.makespan_cycles == 2


# ---------------------------------------------------------------------------
# 7. Budget sweep: tighter budget → equal or larger makespan
# ---------------------------------------------------------------------------

def test_budget_sweep_monotone_makespan():
    """Three X demands on q0.  Makespan(budget=k) >= Makespan(budget=k+1)."""
    demands = [
        _make_demand(f"D{i}", i, "X", duration=1)
        for i in range(3)
    ]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply(_make_tokens(3, ready_cycle=0))

    makespans = []
    for budget in (1, 2, 3):
        cfg = _pp_cfg(x_port_budget=budget, z_port_budget=budget)
        result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=cfg)
        assert result.status in ("OPTIMAL", "FEASIBLE")
        makespans.append(result.makespan_cycles)

    # Larger budget must not increase makespan
    assert makespans[0] >= makespans[1] >= makespans[2]
    # budget=1: fully serial → makespan=3; budget=3: fully parallel → makespan=1
    assert makespans[0] == 3
    assert makespans[2] == 1


def test_constraint_summary_records_port_pressure_counts():
    """CPSATConstraintSummary should record non-zero port-pressure group counts."""
    demands = [
        _make_demand("D0", 0, "X", duration=1),
        _make_demand("D1", 1, "X", duration=1),
    ]
    ec_prog = _make_ec_program(demands)
    graphs = _make_graphs(demands)
    supply = _make_supply(_make_tokens(2, ready_cycle=0))

    cfg = _pp_cfg(x_port_budget=1, z_port_budget=1, log_constraints=True)
    result = solve_cp_sat_schedule(ec_prog, graphs, supply, config=cfg)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    cs = result.constraint_summary
    assert cs.num_port_pressure_x_constraints >= 1

"""Tests for efficient_scheduler.py"""
import math
import pytest
from efficient_scheduler import (
    EfficientDemand,
    EfficientScheduledDemand,
    EfficientSchedulerConfig,
    EfficientScheduleResult,
    simplified_slots_to_cliques,
    solve_efficient_schedule,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _demand(demand_id="D0", pauli="ZI", duration=1, angle=math.pi / 4):
    support = tuple(i for i, ch in enumerate(pauli) if ch != 'I')
    return EfficientDemand(
        demand_id=demand_id,
        pauli_label=pauli,
        support=support,
        duration_cycles=duration,
        qiskit_angle=angle,
    )


def _cfg(F, p):
    return EfficientSchedulerConfig(num_factories=F, factory_period=p)


# ---------------------------------------------------------------------------
# Basic result structure
# ---------------------------------------------------------------------------

def test_empty_cliques_returns_feasible():
    result = solve_efficient_schedule([], _cfg(F=4, p=5))
    assert result.status == "FEASIBLE"
    assert result.makespan_cycles is None
    assert result.scheduled_demands == []
    assert result.supply_by_cycle == {}
    assert result.num_supply_cycles_used == 0


def test_single_demand_single_clique():
    d = _demand("D0", "ZI", duration=3)
    result = solve_efficient_schedule([[d]], _cfg(F=4, p=10))
    assert len(result.scheduled_demands) == 1
    s = result.scheduled_demands[0]
    assert s.demand_id == "D0"
    assert s.start_cycle == 0
    assert s.end_cycle == 3
    assert s.duration_cycles == 3
    assert result.makespan_cycles == 3
    assert result.num_supply_cycles_used == 1


def test_result_fields_populated():
    cliques = [[_demand("A"), _demand("B")], [_demand("C")]]
    result = solve_efficient_schedule(cliques, _cfg(F=4, p=5))
    assert result.status == "FEASIBLE"
    assert result.num_cliques == 2
    assert result.scheduler_runtime_sec >= 0.0
    assert isinstance(result.metrics, dict)
    assert "makespan_cycles" in result.metrics
    assert "t_star" in result.metrics


# ---------------------------------------------------------------------------
# Case 1: F >= T* — every clique fits in one supply cycle
# ---------------------------------------------------------------------------

def test_case1_two_cliques_two_demands_each():
    # F=4, p=5, each clique has 2 demands  →  T*=2 <= F=4
    c0 = [_demand("A0"), _demand("A1")]
    c1 = [_demand("B0"), _demand("B1")]
    result = solve_efficient_schedule([c0, c1], _cfg(F=4, p=5))
    starts = {d.demand_id: d.start_cycle for d in result.scheduled_demands}
    assert starts["A0"] == 0   # supply cycle 0  →  EC 0*5=0
    assert starts["A1"] == 0
    assert starts["B0"] == 5   # supply cycle 1  →  EC 1*5=5
    assert starts["B1"] == 5
    assert result.num_supply_cycles_used == 2


def test_case1_makespan():
    # duration=2 per demand; p=10; 3 cliques of size 1 → T*=1 <= F=4
    cliques = [[_demand(f"D{i}", duration=2)] for i in range(3)]
    result = solve_efficient_schedule(cliques, _cfg(F=4, p=10))
    # start cycles: 0, 10, 20; end cycles: 2, 12, 22
    assert result.makespan_cycles == 22
    assert result.num_supply_cycles_used == 3


def test_case1_supply_by_cycle():
    cliques = [[_demand("A")], [_demand("B")], [_demand("C")]]
    result = solve_efficient_schedule(cliques, _cfg(F=4, p=7))
    # 3 supply cycles used → supply at 0, 7, 14
    assert result.supply_by_cycle == {0: 4, 7: 4, 14: 4}


def test_case1_exactly_f_demands_in_one_clique():
    # F=3, clique has exactly 3 demands — still fits in one supply cycle
    clique = [_demand(f"D{i}") for i in range(3)]
    result = solve_efficient_schedule([clique], _cfg(F=3, p=5))
    starts = {d.demand_id: d.start_cycle for d in result.scheduled_demands}
    assert all(v == 0 for v in starts.values())
    assert result.num_supply_cycles_used == 1


# ---------------------------------------------------------------------------
# Case 2: F < T* — some cliques overflow
# ---------------------------------------------------------------------------

def test_case2_single_overflow_clique():
    # F=2, p=5; clique has 5 demands → n_sub = ceil(5/2) = 3
    clique = [_demand(f"D{i}", duration=1) for i in range(5)]
    result = solve_efficient_schedule([clique], _cfg(F=2, p=5))
    starts = sorted(set(d.start_cycle for d in result.scheduled_demands))
    # sub-batches at EC 0, 5, 10
    assert starts == [0, 5, 10]
    assert result.num_supply_cycles_used == 3
    # 2 demands at 0, 2 at 5, 1 at 10
    counts = {}
    for d in result.scheduled_demands:
        counts[d.start_cycle] = counts.get(d.start_cycle, 0) + 1
    assert counts[0] == 2
    assert counts[5] == 2
    assert counts[10] == 1


def test_case2_exactly_divisible_overflow():
    # F=2, p=5; clique has 4 demands → n_sub = ceil(4/2) = 2 (no remainder)
    clique = [_demand(f"D{i}") for i in range(4)]
    result = solve_efficient_schedule([clique], _cfg(F=2, p=5))
    starts = sorted(set(d.start_cycle for d in result.scheduled_demands))
    assert starts == [0, 5]
    assert result.num_supply_cycles_used == 2
    counts = {s: 0 for s in starts}
    for d in result.scheduled_demands:
        counts[d.start_cycle] += 1
    assert counts[0] == 2
    assert counts[5] == 2


def test_case2_mixed_cliques():
    # F=2, p=5
    # Clique 0: 1 demand  → n_sub=1, c advances to 1
    # Clique 1: 3 demands → n_sub=2, c advances to 3
    # Clique 2: 2 demands → n_sub=1, c advances to 4
    c0 = [_demand("A")]
    c1 = [_demand(f"B{i}") for i in range(3)]
    c2 = [_demand(f"C{i}") for i in range(2)]
    result = solve_efficient_schedule([c0, c1, c2], _cfg(F=2, p=5))
    starts = {d.demand_id: d.start_cycle for d in result.scheduled_demands}
    # Clique 0 at supply cycle 0 → EC 0
    assert starts["A"] == 0
    # Clique 1: sub 0 (B0,B1) at supply cycle 1 → EC 5; sub 1 (B2) at supply cycle 2 → EC 10
    assert starts["B0"] == 5
    assert starts["B1"] == 5
    assert starts["B2"] == 10
    # Clique 2 at supply cycle 3 → EC 15
    assert starts["C0"] == 15
    assert starts["C1"] == 15
    assert result.num_supply_cycles_used == 4


def test_case2_t_star_in_metrics():
    cliques = [[_demand(f"D{i}") for i in range(3)], [_demand("E")]]
    result = solve_efficient_schedule(cliques, _cfg(F=2, p=5))
    assert result.metrics["t_star"] == 3


# ---------------------------------------------------------------------------
# Empty cliques are skipped
# ---------------------------------------------------------------------------

def test_empty_clique_in_list_is_skipped():
    c0 = [_demand("A")]
    c1 = []
    c2 = [_demand("B")]
    result = solve_efficient_schedule([c0, c1, c2], _cfg(F=4, p=5))
    # c1 is empty → skipped; c0 at supply 0, c2 at supply 1
    starts = {d.demand_id: d.start_cycle for d in result.scheduled_demands}
    assert starts["A"] == 0
    assert starts["B"] == 5
    assert result.num_supply_cycles_used == 2


# ---------------------------------------------------------------------------
# scheduled_t_demand_by_cycle
# ---------------------------------------------------------------------------

def test_scheduled_t_demand_by_cycle():
    c0 = [_demand("A"), _demand("B")]  # 2 at EC 0
    c1 = [_demand("C")]                # 1 at EC 5
    result = solve_efficient_schedule([c0, c1], _cfg(F=4, p=5))
    assert result.scheduled_t_demand_by_cycle[0] == 2
    assert result.scheduled_t_demand_by_cycle[5] == 1


# ---------------------------------------------------------------------------
# QLDPC compatibility: duck-type access pattern
# ---------------------------------------------------------------------------

def test_qldpc_duck_type_access():
    """Verify the fields the QLDPC optimizer accesses are present and correct."""
    cliques = [[_demand("X0", "XIZI", duration=2), _demand("X1", "IZXI", duration=2)]]
    result = solve_efficient_schedule(cliques, _cfg(F=4, p=10))

    # Top-level fields
    assert hasattr(result, "makespan_cycles")
    assert hasattr(result, "scheduled_demands")
    assert hasattr(result, "supply_by_cycle")

    for d in result.scheduled_demands:
        assert hasattr(d, "start_cycle")
        assert hasattr(d, "end_cycle")
        assert hasattr(d, "pauli_label")
        assert hasattr(d, "support")
        assert hasattr(d, "demand_id")
        assert d.end_cycle == d.start_cycle + d.duration_cycles


# ---------------------------------------------------------------------------
# simplified_slots_to_cliques
# ---------------------------------------------------------------------------

class _FakeECConfig:
    ppm_d_factor = 1
    code_distance = 1
    ppm_constant_cycles = 0
    injection_cycles = 0
    feedforward_cycles = 0
    correction_cycles = 0


def test_simplified_slots_to_cliques_basic():
    slots = {
        0: [("ZII", math.pi / 4), ("IXI", math.pi / 4)],
        2: [("IIZ", -math.pi / 4)],
    }
    cliques = simplified_slots_to_cliques(slots, _FakeECConfig())
    assert len(cliques) == 2  # cycle 0 and cycle 2
    assert len(cliques[0]) == 2
    assert len(cliques[1]) == 1

    d = cliques[0][0]
    assert d.pauli_label == "ZII"
    assert d.support == (0,)
    assert d.duration_cycles == 1
    assert abs(d.qiskit_angle - math.pi / 4) < 1e-12

    d2 = cliques[0][1]
    assert d2.pauli_label == "IXI"
    assert d2.support == (1,)


def test_simplified_slots_to_cliques_cycle_order():
    # Slots are in unsorted dict order — result must be sorted by cycle key
    slots = {5: [("XII", math.pi / 4)], 1: [("IZI", math.pi / 4)]}
    cliques = simplified_slots_to_cliques(slots, _FakeECConfig())
    # cycle 1 first, then cycle 5
    assert cliques[0][0].pauli_label == "IZI"
    assert cliques[1][0].pauli_label == "XII"


def test_simplified_slots_to_cliques_demand_ids_unique():
    slots = {0: [("ZII", math.pi / 4)] * 3}
    cliques = simplified_slots_to_cliques(slots, _FakeECConfig())
    ids = [d.demand_id for d in cliques[0]]
    assert len(set(ids)) == 3


def test_simplified_slots_to_cliques_duration_from_config():
    class _Cfg:
        ppm_d_factor = 2
        code_distance = 5
        ppm_constant_cycles = 1
        injection_cycles = 3
        feedforward_cycles = 0
        correction_cycles = 0
    # duration = 2*5 + 1 + 3 + 0 + 0 = 14
    slots = {0: [("ZI", math.pi / 4)]}
    cliques = simplified_slots_to_cliques(slots, _Cfg())
    assert cliques[0][0].duration_cycles == 14


def test_simplified_slots_to_cliques_empty_slots():
    cliques = simplified_slots_to_cliques({}, _FakeECConfig())
    assert cliques == []


# ---------------------------------------------------------------------------
# Invalid configs
# ---------------------------------------------------------------------------

def test_zero_factories_raises():
    with pytest.raises(ValueError, match="num_factories"):
        solve_efficient_schedule([[_demand()]], _cfg(F=0, p=5))


def test_zero_period_raises():
    with pytest.raises(ValueError, match="factory_period"):
        solve_efficient_schedule([[_demand()]], _cfg(F=4, p=0))

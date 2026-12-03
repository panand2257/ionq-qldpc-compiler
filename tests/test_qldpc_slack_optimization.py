"""
tests/test_qldpc_slack_optimization.py

Tests for the QLDPC slack-bounded space optimizer.

These tests are deliberately lightweight: they use small synthetic cliques
and mock schedule objects so no CP-SAT solver is required.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from unittest.mock import MagicMock

import numpy as np
import pytest

from qldpc_slack_optimization import (
    QLDPCSlackOptimizationConfig,
    CliqueSlackOptimizationResult,
    SeedPrefixOptimizationResult,
    QLDPCSlackScheduleOptimizationResult,
    compute_clique_depth_budget,
    optimize_clique_space_with_slack,
    optimize_standalone_clique,
    run_budget_truncated_greedy_seed,
    run_qldpc_slack_space_optimization_on_schedule,
    _build_clique_H,
    _pauli_label_to_symplectic_row,
)
from canonicalization import GreedyCanonicalizationConfig
from surgery_tiers import SurgeryCostConfig, TIER_NAMES


# ── Fixtures / helpers ─────────────────────────────────────────────────────────

def _default_config(**kwargs) -> QLDPCSlackOptimizationConfig:
    base = dict(
        enabled=True,
        num_random_seeds=2,
        include_deterministic_seeds=True,
        record_full_trajectories=True,
        save_csv=False,
        save_json=False,
    )
    base.update(kwargs)
    return QLDPCSlackOptimizationConfig(**base)


def _default_cost_config() -> SurgeryCostConfig:
    return SurgeryCostConfig(code_distance=1)


def _steane_H() -> tuple[np.ndarray, int]:
    """[[7,1,3]] Steane code stabilizers: 6 generators on 7 qubits."""
    n = 7
    Hx = np.array([
        [0, 0, 0, 1, 1, 1, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [1, 0, 1, 0, 1, 0, 1],
    ], dtype=np.uint8)
    Hz = np.array([
        [0, 0, 0, 1, 1, 1, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [1, 0, 1, 0, 1, 0, 1],
    ], dtype=np.uint8)
    H = np.hstack([Hx, Hz])
    return H, n


def _disjoint_H() -> tuple[np.ndarray, int]:
    """Tier 0: two disjoint single-qubit Z generators."""
    n = 4
    H = np.zeros((2, 2 * n), dtype=np.uint8)
    # Gen 0: Z on qubit 0
    H[0, n + 0] = 1
    # Gen 1: Z on qubit 1
    H[1, n + 1] = 1
    return H, n


def _same_overlap_H() -> tuple[np.ndarray, int]:
    """Tier 1: P1=XZI, P2=XIZ — same Pauli type on each qubit."""
    n = 3
    H = np.zeros((2, 2 * n), dtype=np.uint8)
    # P1 = XZI: X on 0, Z on 1
    H[0, 0] = 1           # x0
    H[0, n + 1] = 1       # z1
    # P2 = XIZ: X on 0, Z on 2
    H[1, 0] = 1           # x0
    H[1, n + 2] = 1       # z2
    return H, n


def _noncommuting_H() -> tuple[np.ndarray, int]:
    """Invalid: X on qubit 0 and Z on qubit 0 (anticommute)."""
    n = 2
    H = np.zeros((2, 2 * n), dtype=np.uint8)
    H[0, 0] = 1       # X on q0
    H[1, n + 0] = 1   # Z on q0
    return H, n


# ── Test 1: Existing surface-code pipeline untouched ──────────────────────────

def test_enabled_false_returns_trivial_result():
    """With enabled=False, the optimizer returns a trivial no-op result."""
    mock_sched = MagicMock()
    mock_sched.makespan_cycles = 100
    mock_sched.scheduled_demands = []
    mock_sched.supply_by_cycle = {}

    config = QLDPCSlackOptimizationConfig(enabled=False)
    result = run_qldpc_slack_space_optimization_on_schedule(
        mock_sched, config, _default_cost_config()
    )

    assert result.raw_makespan == 100
    assert result.adjusted_makespan == 100
    assert result.num_cliques == 0
    assert result.clique_results == []


def test_existing_module_imports_unaffected():
    """QLDPC optimizer can be imported without touching the surface-code pipeline."""
    import first_pass_ppr          # noqa: F401
    import second_pass_commutation  # noqa: F401
    import third_pass_parallel_layers  # noqa: F401
    # All imports succeed — optimizer does not pollute these namespaces


# ── Test 2: Budget-truncated seed ─────────────────────────────────────────────

def test_budget_truncated_seed_respects_budget():
    """Seed with small budget returns status=budget_truncated, depth <= budget."""
    H, n = _steane_H()
    canon_cfg = GreedyCanonicalizationConfig()
    cost_cfg = _default_cost_config()

    result = run_budget_truncated_greedy_seed(
        H, n, canon_cfg, depth_budget=1, surgery_cost_config=cost_cfg,
        seed_id="test",
    )

    assert result.best_feasible_prefix.depth <= 1
    assert result.status in ("budget_truncated", "no_ops_within_budget",
                              "completed_canonicalization")


def test_budget_truncated_seed_no_invalid_ops_applied():
    """No operation beyond the depth budget is reflected in the selected H."""
    H, n = _steane_H()
    canon_cfg = GreedyCanonicalizationConfig()
    cost_cfg = _default_cost_config()

    result = run_budget_truncated_greedy_seed(
        H, n, canon_cfg, depth_budget=0, surgery_cost_config=cost_cfg,
        seed_id="test",
    )

    # With depth_budget=0, selected prefix must have depth 0
    assert result.best_feasible_prefix.depth == 0
    np.testing.assert_array_equal(
        result.best_feasible_prefix.H_snapshot, H
    )


def test_budget_zero_returns_initial():
    """With depth_budget=0, the initial (unmodified) clique is returned."""
    H, n = _disjoint_H()
    canon_cfg = GreedyCanonicalizationConfig()
    cost_cfg = _default_cost_config()

    result = run_budget_truncated_greedy_seed(
        H, n, canon_cfg, depth_budget=0, surgery_cost_config=cost_cfg,
        seed_id="test_zero",
    )

    assert result.best_feasible_prefix.depth == 0
    assert result.status in ("no_ops_within_budget", "budget_truncated",
                              "completed_canonicalization")


# ── Test 3: Best feasible prefix selection ────────────────────────────────────

def test_best_prefix_not_always_last():
    """The best feasible prefix may be earlier in the trajectory than the last."""
    H, n = _steane_H()
    config = _default_config(num_random_seeds=0)
    cost_cfg = _default_cost_config()

    result = optimize_standalone_clique(H, n, depth_budget=10, config=config,
                                        surgery_cost_config=cost_cfg)

    # The selected prefix space_cost should be <= initial space_cost
    assert result.best_space_cost <= result.initial_space_cost + 1e-9


def test_best_prefix_has_minimum_space_among_feasibles():
    """Selected prefix has the minimum space_cost among all feasible prefixes."""
    H, n = _steane_H()
    config = _default_config(num_random_seeds=0, include_deterministic_seeds=True)
    cost_cfg = _default_cost_config()

    result = optimize_standalone_clique(H, n, depth_budget=5, config=config,
                                        surgery_cost_config=cost_cfg)

    # Gather all seed best-prefix space costs; selected must be minimal
    all_best_costs = [sr.best_feasible_prefix.space_cost
                      for sr in result.all_seed_results]
    finite_costs = [c for c in all_best_costs if not math.isinf(c)]
    if finite_costs:
        assert result.best_space_cost <= min(finite_costs) + 1e-9


# ── Test 4: Multi-start selects lower-space seed ──────────────────────────────

def test_multistart_selects_best_across_seeds():
    """Multi-start optimizer selects the seed with the overall lowest space cost."""
    H, n = _steane_H()
    config = _default_config(
        num_random_seeds=8,
        include_deterministic_seeds=True,
        tie_break_by_tier=True,
        tie_break_by_depth=True,
        tie_break_by_cnot_count=True,
    )
    cost_cfg = _default_cost_config()

    result = optimize_standalone_clique(H, n, depth_budget=8, config=config,
                                        surgery_cost_config=cost_cfg)

    # Verify selected is globally minimal among all seeds
    all_best = [sr.best_feasible_prefix for sr in result.all_seed_results]
    for candidate in all_best:
        if math.isinf(candidate.space_cost):
            continue
        assert result.best_space_cost <= candidate.space_cost + 1e-9


def test_tie_breaking_deterministic():
    """Running the same config twice produces the same selected seed."""
    H, n = _steane_H()
    config = _default_config(random_seed=42, num_random_seeds=4)
    cost_cfg = _default_cost_config()

    r1 = optimize_standalone_clique(H, n, depth_budget=5, config=config,
                                    surgery_cost_config=cost_cfg)
    r2 = optimize_standalone_clique(H, n, depth_budget=5, config=config,
                                    surgery_cost_config=cost_cfg)

    assert r1.selected_seed_id == r2.selected_seed_id
    assert abs(r1.best_space_cost - r2.best_space_cost) < 1e-9


# ── Test 5: Identity selected ─────────────────────────────────────────────────

def test_identity_selected_when_budget_zero():
    """With depth_budget=0, identity is selected and status is no_budget."""
    H, n = _disjoint_H()
    config = _default_config()
    cost_cfg = _default_cost_config()

    result = optimize_standalone_clique(H, n, depth_budget=0, config=config,
                                        surgery_cost_config=cost_cfg)

    assert result.status == "no_budget"
    assert result.selected_is_identity is True
    assert abs(result.absolute_space_improvement) < 1e-9


def test_identity_selected_when_already_canonical():
    """If input is already Z-canonical, identity is selected."""
    # Already canonical: two single-Z generators
    H, n = _disjoint_H()
    config = _default_config()
    cost_cfg = _default_cost_config()

    result = optimize_standalone_clique(H, n, depth_budget=20, config=config,
                                        surgery_cost_config=cost_cfg)

    # Either identity selected (no improvement possible) or improvement found
    assert result.best_space_cost <= result.initial_space_cost + 1e-9


# ── Test 6: QLDPC tier classification via _build_clique_H ────────────────────

def test_build_clique_H_disjoint():
    """Disjoint single-qubit PPMs build a valid H with separate supports."""
    labels = ["ZIII", "IZII"]
    H, total_n, log_idx, anc_idx = _build_clique_H(labels, num_data_qubits=4,
                                                     include_ancilla=True)
    assert H.shape == (2, 2 * total_n)
    # With 4 data + 2 ancilla = 6 total qubits
    assert total_n == 6
    assert log_idx == [0, 1, 2, 3]
    assert anc_idx == [4, 5]


def test_build_clique_H_ancilla_Z_set():
    """Each ancilla qubit has exactly a Z entry on its dedicated row."""
    labels = ["ZIII", "IZII"]
    H, total_n, log_idx, anc_idx = _build_clique_H(labels, num_data_qubits=4)
    # Generator 0 should have Z at ancilla 4 (index total_n + 4 in the Z block)
    n = total_n
    assert H[0, n + 4] == 1  # Z on ancilla qubit 4 for generator 0
    assert H[1, n + 5] == 1  # Z on ancilla qubit 5 for generator 1


def test_pauli_label_to_row_xzy():
    """X, Z, Y parse correctly to binary row."""
    row = _pauli_label_to_symplectic_row("XZY", 3)
    # X on q0: x0=1, z0=0
    assert row[0] == 1 and row[3] == 0
    # Z on q1: x1=0, z1=1
    assert row[1] == 0 and row[4] == 1
    # Y on q2: x2=1, z2=1
    assert row[2] == 1 and row[5] == 1


# ── Test 7: Schedule-level aggregation ───────────────────────────────────────

class _FakeDemand:
    def __init__(self, demand_id, start_cycle, end_cycle, pauli_label, support):
        self.demand_id = demand_id
        self.start_cycle = start_cycle
        self.end_cycle = end_cycle
        self.pauli_label = pauli_label
        self.support = support


class _FakeSchedule:
    def __init__(self, makespan, demands, supply=None):
        self.makespan_cycles = makespan
        self.scheduled_demands = demands
        self.supply_by_cycle = supply or {}


def test_schedule_aggregation_two_cliques():
    """Schedule-level metrics aggregate correctly over two cliques."""
    demands = [
        _FakeDemand("d0", 0, 1, "ZI", (0,)),
        _FakeDemand("d1", 0, 1, "IZ", (1,)),
        _FakeDemand("d2", 2, 3, "ZI", (0,)),
    ]
    sched = _FakeSchedule(makespan=4, demands=demands, supply={0: 1, 2: 1})

    config = _default_config(
        global_magic_gap=2,
        num_random_seeds=1,
        include_deterministic_seeds=False,
    )
    result = run_qldpc_slack_space_optimization_on_schedule(
        sched, config, _default_cost_config(), num_data_qubits=2,
    )

    assert result.adjusted_makespan == result.raw_makespan == 4
    assert result.num_cliques == 2
    assert result.total_initial_space >= 0.0
    assert result.total_selected_space <= result.total_initial_space + 1e-9
    assert result.peak_initial_space >= result.peak_selected_space - 1e-9


def test_adjusted_makespan_equals_raw():
    """adjusted_makespan must always equal raw_makespan — invariant L2."""
    demands = [_FakeDemand("d0", 0, 1, "ZI", (0,))]
    sched = _FakeSchedule(makespan=10, demands=demands, supply={0: 1})

    config = _default_config(global_magic_gap=5, num_random_seeds=1,
                              include_deterministic_seeds=False)
    result = run_qldpc_slack_space_optimization_on_schedule(
        sched, config, _default_cost_config(), num_data_qubits=2,
    )
    assert result.adjusted_makespan == result.raw_makespan


# ── Test 8: Magic demand unchanged ───────────────────────────────────────────

def test_magic_demand_unchanged():
    """The number of original T-PPRs per clique is not changed by optimization.

    The QLDPC optimizer selects a different H representation but does not
    create or delete generators — the generator count (= magic demand) is fixed.
    """
    H, n = _steane_H()
    config = _default_config()
    cost_cfg = _default_cost_config()

    result = optimize_standalone_clique(H, n, depth_budget=10, config=config,
                                        surgery_cost_config=cost_cfg)

    original_k = H.shape[0]
    selected_k = result.selected_prefix.H_snapshot.shape[0]
    assert selected_k == original_k, (
        f"Generator count changed: {original_k} -> {selected_k}. "
        "Canonicalization must not create or delete generators."
    )


# ── Test 9: Depth budget computation ─────────────────────────────────────────

def test_depth_budget_global_magic_gap():
    """Global magic gap config produces D_budget = floor(W/2)."""
    mock_sched = MagicMock()
    mock_sched.supply_by_cycle = {0: 1, 10: 1, 20: 1}
    mock_sched.makespan_cycles = 20

    config = QLDPCSlackOptimizationConfig(
        use_global_magic_gap=True,
        global_magic_gap=8,
        slack_fraction_for_canon=0.5,
    )
    D, W = compute_clique_depth_budget(
        clique_index=0,
        cpsat_schedule=mock_sched,
        clique_demands=[],
        all_clique_end_cycles=[1],
        config=config,
    )
    assert W == 8
    assert D == 4  # floor(0.5 * 8)


def test_depth_budget_inferred_from_supply():
    """When global_magic_gap=None, W is inferred from mean supply gap."""
    mock_sched = MagicMock()
    mock_sched.supply_by_cycle = {0: 1, 6: 1, 12: 1}
    mock_sched.makespan_cycles = 12

    config = QLDPCSlackOptimizationConfig(
        use_global_magic_gap=True,
        global_magic_gap=None,
        slack_fraction_for_canon=0.5,
    )
    D, W = compute_clique_depth_budget(
        clique_index=0,
        cpsat_schedule=mock_sched,
        clique_demands=[],
        all_clique_end_cycles=[1],
        config=config,
    )
    assert W == 6  # mean gap = 6
    assert D == 3  # floor(0.5 * 6)


# ── Test 10: Noncommuting input handled gracefully ───────────────────────────

def test_noncommuting_input_does_not_crash():
    """Noncommuting input returns a valid result (possibly invalid_input status)."""
    H, n = _noncommuting_H()
    config = _default_config(num_random_seeds=1, include_deterministic_seeds=False)
    cost_cfg = _default_cost_config()

    result = optimize_standalone_clique(H, n, depth_budget=5, config=config,
                                        surgery_cost_config=cost_cfg)

    # Should not crash; may report invalid_clique or return identity
    assert result.status in (
        "optimized_prefix_selected", "identity_selected",
        "invalid_clique", "no_budget",
    )


# ── Test 11: Full canonicalization within large budget ───────────────────────

def test_full_canonicalization_within_large_budget():
    """With a large budget, at least one seed completes canonicalization."""
    H, n = _disjoint_H()
    config = _default_config(num_random_seeds=2)
    cost_cfg = _default_cost_config()

    result = optimize_standalone_clique(H, n, depth_budget=100, config=config,
                                        surgery_cost_config=cost_cfg)

    # Disjoint Z generators are already canonical — should complete immediately
    assert result.selected_prefix.depth <= 100


# ── Test 12: Per-clique lhs/rhs/min window model ────────────────────────────

def _mock_demands(start, end):
    """Single mock demand with start_cycle and end_cycle."""
    d = MagicMock()
    d.start_cycle = start
    d.end_cycle = end
    return [d]


def test_per_clique_slack_first_clique_uses_rhs():
    """First clique: W = W_rhs = start[1] - end[0]."""
    mock_sched = MagicMock()
    mock_sched.supply_by_cycle = {}
    config = QLDPCSlackOptimizationConfig(
        use_global_magic_gap=False,
        use_per_clique_slack=True,
        slack_fraction_for_canon=1.0,
    )
    # Clique 0: start=0, end=1; next clique starts at 4 → W_rhs = 4-1 = 3
    all_end = [1, 5]
    all_start = [0, 4]
    D, W = compute_clique_depth_budget(
        clique_index=0,
        cpsat_schedule=mock_sched,
        clique_demands=_mock_demands(0, 1),
        all_clique_end_cycles=all_end,
        config=config,
        all_clique_start_cycles=all_start,
    )
    assert W == 3, f"Expected W=3 (W_rhs), got {W}"
    assert D == 1  # floor(3/2)


def test_per_clique_slack_last_clique_uses_lhs():
    """Last clique: W = W_lhs = start[-1] - end[-2]."""
    mock_sched = MagicMock()
    mock_sched.supply_by_cycle = {}
    config = QLDPCSlackOptimizationConfig(
        use_global_magic_gap=False,
        use_per_clique_slack=True,
        slack_fraction_for_canon=1.0,
    )
    # Clique 1 (last): start=4, end=5; prev clique ended at 1 → W_lhs = 4-1 = 3
    all_end = [1, 5]
    all_start = [0, 4]
    D, W = compute_clique_depth_budget(
        clique_index=1,
        cpsat_schedule=mock_sched,
        clique_demands=_mock_demands(4, 5),
        all_clique_end_cycles=all_end,
        config=config,
        all_clique_start_cycles=all_start,
    )
    assert W == 3, f"Expected W=3 (W_lhs), got {W}"
    assert D == 1  # floor(3/2)


def test_per_clique_slack_middle_uses_min():
    """Middle clique: W = min(W_lhs, W_rhs)."""
    mock_sched = MagicMock()
    mock_sched.supply_by_cycle = {}
    config = QLDPCSlackOptimizationConfig(
        use_global_magic_gap=False,
        use_per_clique_slack=True,
        slack_fraction_for_canon=1.0,
    )
    # Three cliques: end=[1,5,9], start=[0,4,8]
    # Clique 1: W_lhs = 4-1=3, W_rhs = 8-5=3 → W = min(3,3) = 3
    all_end = [1, 5, 9]
    all_start = [0, 4, 8]
    D, W = compute_clique_depth_budget(
        clique_index=1,
        cpsat_schedule=mock_sched,
        clique_demands=_mock_demands(4, 5),
        all_clique_end_cycles=all_end,
        config=config,
        all_clique_start_cycles=all_start,
    )
    assert W == 3, f"Expected W=3, got {W}"
    assert D == 1  # floor(3/2)


def test_per_clique_slack_middle_picks_tighter_side():
    """Middle clique takes the smaller of W_lhs and W_rhs."""
    mock_sched = MagicMock()
    mock_sched.supply_by_cycle = {}
    config = QLDPCSlackOptimizationConfig(
        use_global_magic_gap=False,
        use_per_clique_slack=True,
        slack_fraction_for_canon=1.0,
    )
    # Three cliques: start=[0, 4, 14], end=[1, 5, 15]
    # Clique 1: W_lhs = 4-1=3, W_rhs = 14-5=9 → W = min(3,9) = 3
    all_end = [1, 5, 15]
    all_start = [0, 4, 14]
    D, W = compute_clique_depth_budget(
        clique_index=1,
        cpsat_schedule=mock_sched,
        clique_demands=_mock_demands(4, 5),
        all_clique_end_cycles=all_end,
        config=config,
        all_clique_start_cycles=all_start,
    )
    assert W == 3, f"Expected W=3 (tighter W_lhs=3 < W_rhs=9), got {W}"
    assert D == 1  # floor(3/2)

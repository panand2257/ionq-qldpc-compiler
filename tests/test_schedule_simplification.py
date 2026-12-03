"""Tests for schedule_simplification.simplify_asap_slots."""
import math
import pytest
from schedule_simplification import simplify_asap_slots, SimplificationStats, nonempty_simplified

T  = math.pi / 4
TDG = -math.pi / 4


class _PPR:
    def __init__(self, pauli, qiskit_angle):
        self.pauli = pauli
        self.qiskit_angle = qiskit_angle


# ── helpers ────────────────────────────────────────────────────────────────────

def _pprs(*spec):
    """Build t_pprs list from (pauli, angle) pairs."""
    return [_PPR(p, a) for p, a in spec]


# ── singleton and no-op cases ─────────────────────────────────────────────────

def test_singleton_t_survives():
    t_pprs = _pprs(("ZII", T))
    s, stats = simplify_asap_slots({0: [0]}, t_pprs)
    assert s[0] == [("ZII", T)]
    assert stats.N_T_simplified == 1
    assert stats.n_removed_cancel == 0
    assert stats.n_removed_clifford == 0


def test_singleton_tdg_survives():
    t_pprs = _pprs(("ZII", TDG))
    s, stats = simplify_asap_slots({0: [0]}, t_pprs)
    assert s[0] == [("ZII", TDG)]
    assert stats.N_T_simplified == 1


def test_different_axes_both_survive():
    t_pprs = _pprs(("XII", T), ("IZI", T))
    s, stats = simplify_asap_slots({0: [0, 1]}, t_pprs)
    assert len(s[0]) == 2
    assert stats.N_T_simplified == 2
    assert stats.n_removed_cancel == 0
    assert stats.n_removed_clifford == 0


# ── cancellation (T · T† = I) ─────────────────────────────────────────────────

def test_t_and_tdg_cancel():
    t_pprs = _pprs(("ZII", T), ("ZII", TDG))
    s, stats = simplify_asap_slots({0: [0, 1]}, t_pprs)
    assert 0 not in s
    assert stats.n_removed_cancel == 2
    assert stats.n_removed_clifford == 0
    assert stats.N_T_simplified == 0


def test_two_cancel_pairs_same_axis():
    t_pprs = _pprs(("XII", T), ("XII", T), ("XII", TDG), ("XII", TDG))
    s, stats = simplify_asap_slots({0: [0, 1, 2, 3]}, t_pprs)
    assert 0 not in s
    assert stats.n_removed_cancel == 4
    assert stats.N_T_simplified == 0


# ── merging to Clifford (T · T = S) ──────────────────────────────────────────

def test_two_t_merge_to_clifford():
    t_pprs = _pprs(("IZI", T), ("IZI", T))
    s, stats = simplify_asap_slots({0: [0, 1]}, t_pprs)
    assert 0 not in s
    assert stats.n_removed_cancel == 0
    assert stats.n_removed_clifford == 2
    assert stats.N_T_simplified == 0


def test_two_tdg_merge_to_clifford():
    t_pprs = _pprs(("IZI", TDG), ("IZI", TDG))
    s, stats = simplify_asap_slots({0: [0, 1]}, t_pprs)
    assert 0 not in s
    assert stats.n_removed_clifford == 2
    assert stats.N_T_simplified == 0


# ── odd counts — one T survives ───────────────────────────────────────────────

def test_three_t_gates_one_survives():
    t_pprs = _pprs(("ZII", T), ("ZII", T), ("ZII", T))
    s, stats = simplify_asap_slots({0: [0, 1, 2]}, t_pprs)
    assert s[0] == [("ZII", T)]
    assert stats.n_removed_clifford == 2
    assert stats.n_removed_cancel == 0
    assert stats.N_T_simplified == 1


def test_three_tdg_gates_one_survives():
    t_pprs = _pprs(("ZII", TDG), ("ZII", TDG), ("ZII", TDG))
    s, stats = simplify_asap_slots({0: [0, 1, 2]}, t_pprs)
    assert s[0] == [("ZII", TDG)]
    assert stats.n_removed_clifford == 2
    assert stats.N_T_simplified == 1


def test_three_t_one_tdg_all_removed():
    # n_plus=3, n_minus=1: cancel 1 pair → n_plus=2; merge 1 pair → 0 left
    t_pprs = _pprs(("XII", T), ("XII", T), ("XII", T), ("XII", TDG))
    s, stats = simplify_asap_slots({0: [0, 1, 2, 3]}, t_pprs)
    assert 0 not in s
    assert stats.n_removed_cancel == 2
    assert stats.n_removed_clifford == 2
    assert stats.N_T_simplified == 0


def test_four_t_gates_all_merged():
    t_pprs = _pprs(("ZII", T), ("ZII", T), ("ZII", T), ("ZII", T))
    s, stats = simplify_asap_slots({0: [0, 1, 2, 3]}, t_pprs)
    assert 0 not in s
    assert stats.n_removed_clifford == 4
    assert stats.N_T_simplified == 0


# ── multiple axes in same cycle ───────────────────────────────────────────────

def test_mixed_axes_partial_simplification():
    # ZII: T+T → Clifford (removed); XII: T+TDG → I (removed); IZI: T → survives
    t_pprs = _pprs(
        ("ZII", T), ("ZII", T),
        ("XII", T), ("XII", TDG),
        ("IZI", T),
    )
    s, stats = simplify_asap_slots({0: [0, 1, 2, 3, 4]}, t_pprs)
    assert s[0] == [("IZI", T)]
    assert stats.n_removed_clifford == 2
    assert stats.n_removed_cancel == 2
    assert stats.N_T_simplified == 1


# ── multiple cycles ───────────────────────────────────────────────────────────

def test_multiple_cycles_independent():
    t_pprs = _pprs(("ZII", T), ("ZII", T), ("XII", T))
    # cycle 0: indices 0,1 → merge to Clifford → omitted; cycle 1: index 2 → survives
    slots = {0: [0, 1], 1: [2]}
    s, stats = simplify_asap_slots(slots, t_pprs)
    assert 0 not in s
    assert s[1] == [("XII", T)]
    assert stats.n_removed_clifford == 2
    assert stats.N_T_simplified == 1
    assert stats.n_empty_cycles == 1


# ── empty cycle handling ──────────────────────────────────────────────────────

def test_empty_input_cycle_omitted():
    # An input cycle with no PPRs should not appear in the output at all
    t_pprs = _pprs(("ZII", T))
    slots = {0: [], 1: [0]}
    s, stats = simplify_asap_slots(slots, t_pprs)
    assert 0 not in s
    assert s[1] == [("ZII", T)]
    assert stats.n_empty_cycles == 1


def test_all_cycles_empty_after_simplification():
    t_pprs = _pprs(("ZII", T), ("ZII", TDG))
    s, stats = simplify_asap_slots({0: [0, 1]}, t_pprs)
    assert 0 not in s
    assert stats.N_T_simplified == 0
    assert stats.n_empty_cycles == 1


# ── stats dataclass ───────────────────────────────────────────────────────────

def test_stats_is_frozen_dataclass():
    t_pprs = _pprs(("ZII", T))
    _, stats = simplify_asap_slots({0: [0]}, t_pprs)
    assert isinstance(stats, SimplificationStats)
    with pytest.raises((AttributeError, TypeError)):
        stats.N_T_simplified = 99


def test_empty_slots_returns_empty():
    _, stats = simplify_asap_slots({}, [])
    assert stats.N_T_simplified == 0
    assert stats.n_removed_cancel == 0
    assert stats.n_removed_clifford == 0
    assert stats.n_empty_cycles == 0


# ── nonempty_simplified — operates on externally constructed dicts ────────────

def test_nonempty_simplified_removes_empty_entries():
    d = {0: [("ZII", T)], 1: [], 2: [("XII", T)]}
    result = nonempty_simplified(d)
    assert 0 in result
    assert 1 not in result
    assert 2 in result


def test_nonempty_simplified_all_nonempty():
    d = {0: [("ZII", T)], 1: [("XII", T)]}
    assert nonempty_simplified(d) == d


def test_nonempty_simplified_all_empty():
    result = nonempty_simplified({0: [], 1: []})
    assert result == {}


def test_nonempty_simplified_does_not_mutate_original():
    d = {0: [("ZII", T)], 1: []}
    nonempty_simplified(d)
    assert 1 in d  # original dict unchanged

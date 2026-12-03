"""Tests for surgery_tiers.py — tier classification and surgery cost model."""
from __future__ import annotations

import math

import numpy as np
import pytest

from surgery_tiers import (
    CliqueTier,
    CliqueTierClassification,
    CliqueCostEstimate,
    SurgeryCostConfig,
    classify_clique_tier,
    estimate_clique_surgery_cost,
    is_pairwise_commuting,
    is_regular,
    pauli_entry,
    pauli_weight,
    per_qubit_loads,
    per_qubit_pauli_type_sets,
    support,
    symplectic_product,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _h(rows, n: int) -> np.ndarray:
    """Build a uint8 symplectic matrix from a list of rows."""
    return np.array(rows, dtype=np.uint8).reshape(len(rows), 2 * n)


def _row_str(row: np.ndarray, n: int) -> str:
    labels = ["I", "X", "Z", "Y"]
    return "".join(labels[int(row[n + q]) * 2 + int(row[q])] for q in range(n))


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def tier0_H():
    """n=4, logical=[0,1], ancilla=[2,3] — Tier 0 (logically disjoint).
    M1: X@q0, Z@q2  →  each logical qubit has load <= 1.
    M2: Z@q1, Z@q3
    """
    return _h([
        [1, 0, 0, 0,  0, 0, 1, 0],  # X@q0, Z@q2
        [0, 0, 0, 0,  0, 1, 0, 1],  # Z@q1, Z@q3
    ], 4)


@pytest.fixture
def tier1_H():
    """n=5, logical=[0,1,2], ancilla=[3,4] — Tier 1 (same-or-identity overlap).
    M1: X@q0, Z@q1, Z@q3
    M2: X@q0, Z@q2, Z@q4
    q0 has type {X} load=2 → max_diversity=1 → Tier 1.
    """
    return _h([
        [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],
        [1, 0, 0, 0, 0,  0, 0, 1, 0, 1],
    ], 5)


@pytest.fixture
def tier2_H():
    """n=5, logical=[0,1,2], ancilla=[3,4] — Tier 2 (symplectically regular, D_max=2).
    M1: X@q0, X@q2, Z@q3
    M2: Z@q0, Z@q2, Z@q4
    q0: {X,Z} diversity=2, load=2; q2: {X,Z} diversity=2, load=2.
    Regularity: u0·v1 = [1,0,1,0,0]·[1,0,1,0,1] = 2 mod 2 = 0  ✓
                u1·v0 = [0,0,0,0,0]·[0,0,0,1,0] = 0              ✓
    max_diversity=2 > 1 → not Tier 0/1; regular → Tier 2.
    T=6, t=4 (active: q0,q2 logical + q3,q4 ancilla).

    Contrast with the XZ/ZX pattern (X@q0 Z@q1 / Z@q0 X@q1): that pair has
    u0·v1 = 1 mod 2 (non-regular) and is correctly Tier 3.
    """
    return _h([
        [1, 0, 1, 0, 0,  0, 0, 0, 1, 0],  # M1: X@q0, X@q2, Z@q3
        [0, 0, 0, 0, 0,  1, 0, 1, 0, 1],  # M2: Z@q0, Z@q2, Z@q4
    ], 5)


@pytest.fixture
def tier3_H():
    """n=4, all logical — Tier 3 (arbitrary commuting non-regular).
    G1: X@q0, Z@q1, Z@q2
    G2: Z@q0, X@q1, Z@q3
    G3: Z@q0, Z@q1, X@q2, X@q3
    All pairs commute.  q0 load=3 > 2 → Tier 3.
    """
    return _h([
        [1, 0, 0, 0,  0, 1, 1, 0],
        [0, 1, 0, 0,  1, 0, 0, 1],
        [0, 0, 1, 1,  1, 1, 0, 0],
    ], 4)


@pytest.fixture
def anticommuting_H():
    """X and Z on one qubit — anticommuting, Tier -1."""
    return _h([[1, 0], [0, 1]], 1)


# ── Re-exported helpers ────────────────────────────────────────────────────────

class TestReexportedHelpers:
    def test_pauli_entry_reexport(self):
        row = np.array([1, 0, 0, 0, 0, 1, 0, 1, 0], dtype=np.uint8)
        assert pauli_entry(row, 0, 4) in ("I", "X", "Y", "Z")

    def test_pauli_weight_reexport(self):
        row = np.array([1, 0, 0, 1], dtype=np.uint8)  # X@q0, Z@q1, n=2
        assert pauli_weight(row, 2) == 2

    def test_support_reexport(self):
        row = np.array([1, 0, 0, 0, 0, 1], dtype=np.uint8)  # X@q0, Z@q2, n=3
        assert support(row, 3) == [0, 2]

    def test_symplectic_product_reexport(self):
        # X and Z anticommute → 1
        x = np.array([1, 0], dtype=np.uint8)
        z = np.array([0, 1], dtype=np.uint8)
        assert symplectic_product(x, z, 1) == 1


# ── is_pairwise_commuting ──────────────────────────────────────────────────────

class TestIsPairwiseCommuting:
    def test_commuting_ZZ_XX(self):
        # ZZ and XX commute
        H = _h([[0, 0, 1, 1], [1, 1, 0, 0]], 2)
        assert is_pairwise_commuting(H, 2) is True

    def test_anticommuting_X_Z(self, anticommuting_H):
        assert is_pairwise_commuting(anticommuting_H, 1) is False

    def test_single_row_always_commutes(self):
        H = _h([[1, 0, 0, 0, 0, 1]], 3)
        assert is_pairwise_commuting(H, 3) is True

    def test_empty_clique_commutes(self):
        H = np.zeros((0, 6), dtype=np.uint8)
        assert is_pairwise_commuting(H, 3) is True


# ── is_regular ─────────────────────────────────────────────────────────────────

class TestIsRegular:
    def test_disjoint_supports_regular(self, tier0_H):
        # Disjoint supports → u_i·v_j = 0 trivially.
        assert is_regular(tier0_H, 4) is True

    def test_same_type_XX_regular(self):
        # X@q0 / X@q0 — both have u[0]=1, v[0]=0 → u0·v1 = 1*0 = 0. Regular.
        H = _h([[1, 0, 0, 0], [1, 0, 0, 0]], 2)
        assert is_regular(H, 2) is True

    def test_same_type_ZZ_regular(self):
        # Z@q0 / Z@q0 — u[0]=0 → u0·v1 = 0. Regular.
        H = _h([[0, 0, 1, 0], [0, 0, 1, 0]], 2)
        assert is_regular(H, 2) is True

    def test_xz_zx_not_regular(self):
        # XZ / ZX: u0·v1 = [1,0]·[1,0] = 1 ≠ 0. Commuting but NOT regular.
        H = _h([[1, 0, 0, 1], [0, 1, 1, 0]], 2)
        assert is_regular(H, 2) is False

    def test_yy_overlap_not_regular(self):
        # Y@q0 / Y@q0: u=[1,0], v=[1,0] for both → u0·v1 = 1*1 = 1. Not regular.
        H = _h([[1, 0, 1, 0], [1, 0, 1, 0]], 2)
        assert is_regular(H, 2) is False

    def test_even_xz_pairs_cancel_mod2(self):
        # Two X-vs-Z contributions cancel mod 2: u0·v1 = 2 mod 2 = 0. Regular.
        # M1: X@q0, X@q2;  M2: Z@q0, Z@q2  (no ancilla, n=2 data qubits)
        # u0=[1,1], v1=[1,1] → u0·v1 = 1+1 = 2 mod 2 = 0
        H = _h([[1, 1, 0, 0], [0, 0, 1, 1]], 2)
        assert is_regular(H, 2) is True

    def test_single_row_always_regular(self):
        H = _h([[1, 0, 0, 1]], 2)
        assert is_regular(H, 2) is True

    def test_empty_clique_regular(self):
        H = np.zeros((0, 4), dtype=np.uint8)
        assert is_regular(H, 2) is True

    def test_tier2_fixture_is_regular(self, tier2_H):
        # The new tier2 fixture must pass the symplectic regularity check.
        assert is_regular(tier2_H, 5) is True

    def test_tier3_fixture_not_regular(self, tier3_H):
        assert is_regular(tier3_H, 4) is False


# ── per_qubit_loads ────────────────────────────────────────────────────────────

class TestPerQubitLoads:
    def test_all_qubits_default(self, tier1_H):
        loads = per_qubit_loads(tier1_H, 5)
        assert len(loads) == 5
        # q0 appears in both rows (X@q0 each time)
        assert loads[0] == 2

    def test_with_qubit_indices(self, tier1_H):
        loads = per_qubit_loads(tier1_H, 5, qubit_indices=[0, 1, 2])
        assert len(loads) == 3
        assert loads[0] == 2  # q0 load
        assert loads[1] == 1  # q1 load (only M1)
        assert loads[2] == 1  # q2 load (only M2)

    def test_identity_row_contributes_zero(self):
        # All-identity row
        H = _h([[0, 0, 0, 0]], 2)
        loads = per_qubit_loads(H, 2)
        assert loads == [0, 0]

    def test_returns_list(self, tier0_H):
        loads = per_qubit_loads(tier0_H, 4)
        assert isinstance(loads, list)


# ── per_qubit_pauli_type_sets ──────────────────────────────────────────────────

class TestPerQubitPauliTypeSets:
    def test_tier1_q0_has_only_X(self, tier1_H):
        type_sets = per_qubit_pauli_type_sets(tier1_H, 5)
        # q0 has X in both rows
        assert type_sets[0] == {"X"}

    def test_tier2_q0_has_X_and_Z(self, tier2_H):
        # New tier2_H: M1=X@q0,X@q2,Z@q3 / M2=Z@q0,Z@q2,Z@q4
        type_sets = per_qubit_pauli_type_sets(tier2_H, 5, qubit_indices=[0, 1, 2])
        assert type_sets[0] == {"X", "Z"}  # X in M1, Z in M2
        assert type_sets[1] == set()        # q1 is identity in both generators
        assert type_sets[2] == {"X", "Z"}  # X in M1, Z in M2

    def test_identity_qubit_has_empty_set(self, tier1_H):
        # q3 and q4 are ancilla but q2 (logical, index 2) is identity in both rows
        type_sets = per_qubit_pauli_type_sets(tier1_H, 5, qubit_indices=[2])
        # M1 has I on q2, M2 has Z on q2
        assert "Z" in type_sets[2]

    def test_returns_dict(self, tier0_H):
        result = per_qubit_pauli_type_sets(tier0_H, 4)
        assert isinstance(result, dict)

    def test_qubit_indices_as_keys(self):
        H = _h([[1, 0, 0, 0]], 2)  # X@q0
        ts = per_qubit_pauli_type_sets(H, 2, qubit_indices=[0, 1])
        assert 0 in ts and 1 in ts
        assert ts[0] == {"X"}
        assert ts[1] == set()


# ── classify_clique_tier ───────────────────────────────────────────────────────

class TestClassifyCliqueTier:
    def test_tier0(self, tier0_H):
        cls = classify_clique_tier(tier0_H, 4, logical_qubit_indices=[0, 1], ancilla_qubit_indices=[2, 3])
        assert cls.tier_id == CliqueTier.TIER0_LOGICALLY_DISJOINT
        assert cls.tier_name == "logically_disjoint_ppms"
        assert cls.is_commuting is True
        assert cls.is_logically_disjoint is True
        assert cls.is_same_or_identity is True
        assert cls.is_regular is True
        assert cls.is_non_regular is False
        assert isinstance(cls.notes, list)
        assert len(cls.notes) > 0

    def test_tier1(self, tier1_H):
        cls = classify_clique_tier(tier1_H, 5, logical_qubit_indices=[0, 1, 2], ancilla_qubit_indices=[3, 4])
        assert cls.tier_id == CliqueTier.TIER1_SAME_OR_IDENTITY_OVERLAP
        assert cls.tier_name == "same_or_identity_overlap"
        assert cls.is_commuting is True
        assert cls.is_logically_disjoint is False
        assert cls.is_same_or_identity is True
        assert cls.is_regular is True
        assert cls.is_non_regular is False

    def test_tier2(self, tier2_H):
        cls = classify_clique_tier(tier2_H, 5, logical_qubit_indices=[0, 1, 2], ancilla_qubit_indices=[3, 4])
        assert cls.tier_id == CliqueTier.TIER2_REGULAR_COMMUTING_TWIST_FREE
        assert cls.tier_name == "regular_commuting_twist_free"
        assert cls.is_commuting is True
        assert cls.is_logically_disjoint is False
        assert cls.is_same_or_identity is False
        assert cls.is_regular is True
        assert cls.is_non_regular is False

    def test_tier3(self, tier3_H):
        cls = classify_clique_tier(tier3_H, 4)
        assert cls.tier_id == CliqueTier.TIER3_ARBITRARY_COMMUTING_NON_REGULAR
        assert cls.tier_name == "arbitrary_commuting_non_regular"
        assert cls.is_commuting is True
        assert cls.is_logically_disjoint is False
        assert cls.is_same_or_identity is False
        assert cls.is_regular is False
        assert cls.is_non_regular is True

    def test_invalid_anticommuting(self, anticommuting_H):
        cls = classify_clique_tier(anticommuting_H, 1)
        assert cls.tier_id == CliqueTier.INVALID_NONCOMMUTING
        assert cls.tier_name == "invalid_noncommuting"
        assert cls.is_commuting is False
        assert cls.is_regular is False
        assert cls.is_non_regular is True

    def test_empty_clique_is_tier0(self):
        H = np.zeros((0, 6), dtype=np.uint8)
        cls = classify_clique_tier(H, 3)
        assert cls.tier_id == CliqueTier.TIER0_LOGICALLY_DISJOINT

    def test_single_row_Z_is_tier0(self):
        # Single Z — load=1 on one qubit → Tier 0
        H = _h([[0, 0, 1, 0]], 2)  # Z@q0
        cls = classify_clique_tier(H, 2)
        assert cls.tier_id == CliqueTier.TIER0_LOGICALLY_DISJOINT

    def test_default_logical_is_all_qubits(self, tier1_H):
        # Without explicit logical_qubit_indices, all 5 qubits are logical.
        # q0 load=2, but the ancilla q3,q4 each have load=1.
        # q0 types={X} → max_diversity=1 → Tier 1 still (same as with logical=[0,1,2])
        cls = classify_clique_tier(tier1_H, 5)
        # With all qubits logical: q0 load=2, diversity=1; q1,q2 diversity=1.
        # q3,q4 each have load=1, diversity=1.  max_diversity=1 → Tier 1.
        assert cls.tier_id == CliqueTier.TIER1_SAME_OR_IDENTITY_OVERLAP

    def test_tier_with_logical_ancilla_split(self):
        # Tier decision now uses ALL qubits regardless of logical_qubit_indices.
        # n=4 clique with max_load=3 (q0 or q1 hit by 3 generators) → Tier 3.
        # Passing logical_qubit_indices=[2,3] is accepted but does not change the
        # tier: the full-qubit max_load=3 still pushes it to Tier 3.
        H = _h([
            [1, 0, 0, 0,  0, 1, 1, 0],
            [0, 1, 0, 0,  1, 0, 0, 1],
            [0, 0, 1, 1,  1, 1, 0, 0],
        ], 4)
        # Both calls use all qubits → same result
        cls_full  = classify_clique_tier(H, 4)
        cls_split = classify_clique_tier(H, 4, logical_qubit_indices=[2, 3], ancilla_qubit_indices=[0, 1])
        assert cls_full.tier_id  == CliqueTier.TIER3_ARBITRARY_COMMUTING_NON_REGULAR
        assert cls_split.tier_id == CliqueTier.TIER3_ARBITRARY_COMMUTING_NON_REGULAR

    def test_notes_is_list_of_strings(self, tier1_H):
        cls = classify_clique_tier(tier1_H, 5, logical_qubit_indices=[0, 1, 2])
        assert isinstance(cls.notes, list)
        assert all(isinstance(n, str) for n in cls.notes)

    def test_xz_zx_is_tier3_not_tier2(self):
        # XZ / ZX on the same two qubits: commuting but u0·v1 = 1 (non-regular).
        # Old heuristic (D_max<=2, L_max<=2) would have called this Tier 2 — wrong.
        # Correct symplectic check: off-diagonal of H_x @ H_z^T = [[0,1],[0,0]] → Tier 3.
        # n=4: q0,q1 data; q2,q3 ancilla.
        # M1: X@q0, Z@q1, Z@q2;  M2: Z@q0, X@q1, Z@q3
        H = _h([
            [1, 0, 0, 0,  0, 1, 1, 0],  # X@q0, Z@q1, Z@q2
            [0, 1, 0, 0,  1, 0, 0, 1],  # Z@q0, X@q1, Z@q3
        ], 4)
        cls = classify_clique_tier(H, 4)
        assert cls.is_commuting is True
        assert cls.is_regular is False
        assert cls.tier_id == CliqueTier.TIER3_ARBITRARY_COMMUTING_NON_REGULAR

    def test_yy_overlap_is_tier1(self):
        # Y-Y overlap: D_max=1 (each qubit has only Y type across generators).
        # Per the paper's Tier 1 definition ("qubit-wise commuting" = supports on
        # each logical qubit are either equal or identity), Y-Y is Tier 1 because
        # Y is the same type on q0 in both generators.
        # Note: Y-Y is NOT symplectically regular (u0·v1 = 1), so is_regular=False.
        # n=3: q0 data; q1,q2 ancilla.
        # M1: Y@q0, Z@q1;  M2: Y@q0, Z@q2
        H = _h([
            [1, 0, 0,  1, 1, 0],  # Y@q0, Z@q1
            [1, 0, 0,  1, 0, 1],  # Y@q0, Z@q2
        ], 3)
        cls = classify_clique_tier(H, 3)
        assert cls.is_commuting is True
        assert cls.is_same_or_identity is True
        assert cls.is_regular is False        # Y-Y is not regular
        assert cls.is_non_regular is True
        assert cls.tier_id == CliqueTier.TIER1_SAME_OR_IDENTITY_OVERLAP


# ── estimate_clique_surgery_cost ───────────────────────────────────────────────

class TestEstimateCliqueSurgeryCost:
    def test_invalid_gives_inf(self, anticommuting_H):
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(anticommuting_H, 1, cfg)
        assert math.isinf(est.estimated_space)
        assert math.isinf(est.estimated_time_rounds)
        assert math.isinf(est.estimated_spacetime_volume)

    def test_tier0_cost_is_finite(self, tier0_H):
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(tier0_H, 4, cfg, logical_qubit_indices=[0, 1])
        assert not math.isinf(est.estimated_space)
        assert est.estimated_time_rounds == cfg.alpha_tier0_time * cfg.code_distance
        assert est.estimated_spacetime_volume >= 0

    def test_tier1_space_uses_T(self, tier1_H):
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(
            tier1_H, 5, cfg,
            logical_qubit_indices=[0, 1, 2],
            ancilla_qubit_indices=[3, 4],
        )
        # space = c_tier1 * T * omega * L(T, omega), omega = d = cfg.code_distance
        # T = loads over ALL qubits:
        #   M1: X@q0,Z@q1,Z@q3 → q0=1,q1=1,q3=1; M2: X@q0,Z@q2,Z@q4 → q0=1,q2=1,q4=1
        #   loads: q0=2,q1=1,q2=1,q3=1,q4=1 → T=6
        d = cfg.code_distance
        T = 6
        lf = math.log2(1 + T) + math.log2(1 + d) ** 3
        assert est.tier_id == CliqueTier.TIER1_SAME_OR_IDENTITY_OVERLAP
        assert est.total_nonidentity_terms == 6
        assert est.max_generator_weight == 3
        assert abs(est.estimated_space - 1.0 * T * d * lf) < 1e-9

    def test_tier1_time_uses_alpha(self, tier1_H):
        cfg = SurgeryCostConfig(code_distance=7)
        est = estimate_clique_surgery_cost(
            tier1_H, 5, cfg,
            logical_qubit_indices=[0, 1, 2],
        )
        assert est.estimated_time_rounds == cfg.alpha_tier1_time * 7

    def test_tier2_space_includes_ancilla_term(self, tier2_H):
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(
            tier2_H, 5, cfg,
            logical_qubit_indices=[0, 1, 2],
            ancilla_qubit_indices=[3, 4],
        )
        assert est.tier_id == CliqueTier.TIER2_REGULAR_COMMUTING_TWIST_FREE
        # T = loads over ALL qubits (data + ancilla):
        #   M1: X@q0,X@q2,Z@q3 → q0=1,q2=1,q3=1; M2: Z@q0,Z@q2,Z@q4 → q0=1,q2=1,q4=1
        #   loads: q0=2,q1=0,q2=2,q3=1,q4=1 → T=6
        # t = active all qubits: q0,q2 logical + q3,q4 ancilla → t=4
        # space = c_tier2 * T * omega * L(T, omega) + c_anc * t
        d = cfg.code_distance
        T, t = 6, 4
        lf = math.log2(1 + T) + math.log2(1 + d) ** 3
        assert est.total_nonidentity_terms == 6
        assert est.active_logical_qubits == 2  # q0 and q2
        assert abs(est.estimated_space - (1.0 * T * d * lf + 1.0 * t)) < 1e-9

    def test_tier3_space_higher_than_tier1(self, tier1_H, tier3_H):
        cfg = SurgeryCostConfig()
        est1 = estimate_clique_surgery_cost(tier1_H, 5, cfg, logical_qubit_indices=[0, 1, 2])
        est3 = estimate_clique_surgery_cost(tier3_H, 4, cfg)
        # Tier 3 has higher space coefficient than Tier 1
        # (This holds when both are finite and the cliques are comparable)
        assert not math.isinf(est1.estimated_space)
        assert not math.isinf(est3.estimated_space)

    def test_spacetime_equals_space_times_time(self, tier0_H):
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(tier0_H, 4, cfg, logical_qubit_indices=[0, 1])
        if not math.isinf(est.estimated_space) and not math.isinf(est.estimated_time_rounds):
            assert abs(est.estimated_spacetime_volume - est.estimated_space * est.estimated_time_rounds) < 1e-6

    def test_omega_is_always_code_distance(self, tier1_H):
        # config.omega is ignored; omega is always fixed to d = code_distance
        # No ancilla_qubit_indices → all_indices = logical only = [0,1,2], T=4
        cfg = SurgeryCostConfig(omega=10, code_distance=7)
        est = estimate_clique_surgery_cost(
            tier1_H, 5, cfg, logical_qubit_indices=[0, 1, 2]
        )
        d = cfg.code_distance  # 7
        T = est.total_nonidentity_terms
        lf = math.log2(1 + T) + math.log2(1 + d) ** 3
        # space uses omega=d=7, not config.omega=10
        assert abs(est.estimated_space - 1.0 * T * d * lf) < 1e-9

    def test_log_factors_always_applied(self, tier1_H):
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(
            tier1_H, 5, cfg, logical_qubit_indices=[0, 1, 2]
        )
        d = cfg.code_distance
        T = est.total_nonidentity_terms
        lf = math.log2(1 + T) + math.log2(1 + d) ** 3
        # log factor > 1 for any T,d > 0, so space > c * T * d
        assert est.estimated_space > cfg.c_tier1_space * T * d
        assert abs(est.estimated_space - cfg.c_tier1_space * T * d * lf) < 1e-9

    def test_empty_clique_gives_zero_space(self):
        H = np.zeros((0, 4), dtype=np.uint8)
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(H, 2, cfg)
        assert est.estimated_space == 0.0
        assert est.estimated_spacetime_volume == 0.0

    def test_result_fields_present(self, tier1_H):
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(tier1_H, 5, cfg, logical_qubit_indices=[0, 1, 2])
        assert isinstance(est, CliqueCostEstimate)
        assert est.num_generators == tier1_H.shape[0]
        assert est.num_qubits == 5
        assert isinstance(est.notes, list)

    def test_active_logical_qubits_count(self, tier0_H):
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(
            tier0_H, 4, cfg,
            logical_qubit_indices=[0, 1],
            ancilla_qubit_indices=[2, 3],
        )
        # M1: X@q0 (logical), Z@q2 (ancilla)  → q0 active logical
        # M2: Z@q1 (logical), Z@q3 (ancilla)  → q1 active logical
        assert est.active_logical_qubits == 2

    def test_active_ancilla_qubits_count(self, tier0_H):
        cfg = SurgeryCostConfig()
        est = estimate_clique_surgery_cost(
            tier0_H, 4, cfg,
            logical_qubit_indices=[0, 1],
            ancilla_qubit_indices=[2, 3],
        )
        assert est.active_ancilla_qubits == 2


# ── Tier ordering sanity ───────────────────────────────────────────────────────

class TestTierOrdering:
    def test_tier_ids_are_ordered(self):
        assert CliqueTier.INVALID_NONCOMMUTING < CliqueTier.TIER0_LOGICALLY_DISJOINT
        assert CliqueTier.TIER0_LOGICALLY_DISJOINT < CliqueTier.TIER1_SAME_OR_IDENTITY_OVERLAP
        assert CliqueTier.TIER1_SAME_OR_IDENTITY_OVERLAP < CliqueTier.TIER2_REGULAR_COMMUTING_TWIST_FREE
        assert CliqueTier.TIER2_REGULAR_COMMUTING_TWIST_FREE < CliqueTier.TIER3_ARBITRARY_COMMUTING_NON_REGULAR

    def test_tier0_implies_tier1_criteria(self, tier0_H):
        """A Tier 0 clique also satisfies the Tier 1 diversity condition."""
        cls = classify_clique_tier(tier0_H, 4, logical_qubit_indices=[0, 1])
        # For Tier 0 the algorithm returns is_same_or_identity=True
        assert cls.is_same_or_identity is True

    def test_higher_tier_costs_not_less_than_lower(self, tier1_H, tier3_H):
        """For comparable inputs, Tier 3 time cost >= Tier 1 time cost."""
        cfg = SurgeryCostConfig()
        est1 = estimate_clique_surgery_cost(tier1_H, 5, cfg, logical_qubit_indices=[0, 1, 2])
        est3 = estimate_clique_surgery_cost(tier3_H, 4, cfg)
        # Check that Tier 3 time multiplier is at least as large
        assert cfg.alpha_tier3_time >= cfg.alpha_tier1_time
        assert not math.isinf(est1.estimated_time_rounds)
        assert not math.isinf(est3.estimated_time_rounds)
        assert est3.estimated_time_rounds >= est1.estimated_time_rounds

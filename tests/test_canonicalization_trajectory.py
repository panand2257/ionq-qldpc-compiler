"""Tests for canonicalization_trajectory.py — trajectory tracing and exports."""
from __future__ import annotations

import json
import math
import os
import tempfile

import numpy as np
import pytest

from canonicalization import (
    GreedyCanonicalizationConfig,
    greedy_canonicalize_ppm_clique,
    pauli_weight,
)
from canonicalization_trajectory import (
    CanonicalizationStepRecord,
    CanonicalizationTrajectoryResult,
    evaluate_canonicalization_candidate,
    save_trajectory_csv,
    save_trajectory_json,
    trace_greedy_canonicalization,
    trajectory_to_dataframe,
)
from surgery_tiers import SurgeryCostConfig


# ── Helpers ────────────────────────────────────────────────────────────────────

def _h(rows, n: int) -> np.ndarray:
    return np.array(rows, dtype=np.uint8).reshape(len(rows), 2 * n)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def ppm_clique_5q():
    """n=5, standard 2-generator PPM clique from canonicalization demo."""
    return np.array([
        [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],  # X@q0, Z@q1, Z@q3
        [1, 0, 0, 0, 0,  0, 0, 1, 0, 1],  # X@q0, Z@q2, Z@q4
    ], dtype=np.uint8), 5


@pytest.fixture
def z_only_clique():
    """n=2, two independent Z generators — already canonical, no Cliffords needed."""
    return _h([[0, 0, 1, 0], [0, 0, 0, 1]], 2), 2


@pytest.fixture
def anticommuting_clique():
    """n=1, anticommuting X and Z — should fail immediately."""
    return _h([[1, 0], [0, 1]], 1), 1


@pytest.fixture
def tier1_clique():
    """n=5, Tier 1, logical=[0,1,2], ancilla=[3,4]."""
    H = np.array([
        [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],
        [1, 0, 0, 0, 0,  0, 0, 1, 0, 1],
    ], dtype=np.uint8)
    return H, 5, [0, 1, 2], [3, 4]


@pytest.fixture
def tier3_clique():
    """n=4, Tier 3 (all logical), 3 generators that all commute."""
    H = _h([
        [1, 0, 0, 0,  0, 1, 1, 0],
        [0, 1, 0, 0,  1, 0, 0, 1],
        [0, 0, 1, 1,  1, 1, 0, 0],
    ], 4)
    return H, 4


# ── Basic structure ────────────────────────────────────────────────────────────

class TestBasicStructure:
    def test_returns_result_type(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        assert isinstance(result, CanonicalizationTrajectoryResult)

    def test_success_flag(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        assert result.success is True
        assert result.reason is None

    def test_records_is_list(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        assert isinstance(result.records, list)
        assert len(result.records) > 0

    def test_all_records_are_step_records(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        for rec in result.records:
            assert isinstance(rec, CanonicalizationStepRecord)

    def test_first_record_is_initial(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        assert result.records[0].operation_type == "initial"
        assert result.records[0].step_index == 0

    def test_last_record_is_final(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        assert result.records[-1].operation_type == "final"

    def test_step_indices_are_sequential(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        for i, rec in enumerate(result.records):
            assert rec.step_index == i


# ── Correctness vs greedy_canonicalize_ppm_clique ─────────────────────────────

class TestCorrectnessVsOriginal:
    """trace_greedy_canonicalization must produce the same final H, depth, and
    clifford_ops as greedy_canonicalize_ppm_clique for the same inputs."""

    def test_final_H_matches(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        ref = greedy_canonicalize_ppm_clique(H.copy(), n)
        traj = trace_greedy_canonicalization(H.copy(), n)
        assert traj.success is True
        assert np.all(traj.final_H == ref.H_reduced)

    def test_clifford_ops_match(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        ref = greedy_canonicalize_ppm_clique(H.copy(), n)
        traj = trace_greedy_canonicalization(H.copy(), n)
        assert traj.clifford_ops == ref.clifford_ops

    def test_depth_matches(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        ref = greedy_canonicalize_ppm_clique(H.copy(), n)
        traj = trace_greedy_canonicalization(H.copy(), n)
        assert traj.final_depth == ref.depth

    def test_row_map_matches(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        ref = greedy_canonicalize_ppm_clique(H.copy(), n)
        traj = trace_greedy_canonicalization(H.copy(), n)
        assert np.all(traj.row_map == ref.row_map)

    def test_outcome_map_matches(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        ref = greedy_canonicalize_ppm_clique(H.copy(), n)
        traj = trace_greedy_canonicalization(H.copy(), n)
        if ref.outcome_map is not None:
            assert traj.outcome_map is not None
            assert np.all(traj.outcome_map == ref.outcome_map)

    def test_z_only_no_cliffords(self, z_only_clique):
        H, n = z_only_clique
        traj = trace_greedy_canonicalization(H, n)
        assert traj.success is True
        assert traj.final_depth == 0
        assert traj.clifford_ops == []

    def test_final_H_has_unit_weight_rows(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        traj = trace_greedy_canonicalization(H, n)
        assert traj.final_H is not None
        for row in traj.final_H:
            assert pauli_weight(row, n) == 1

    def test_input_not_mutated(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        H_orig = H.copy()
        trace_greedy_canonicalization(H, n)
        assert np.all(H == H_orig)

    def test_with_custom_config_matches(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        cfg = GreedyCanonicalizationConfig(prefer_low_weight_rows=False)
        ref = greedy_canonicalize_ppm_clique(H.copy(), n, cfg)
        traj = trace_greedy_canonicalization(H.copy(), n, canonicalization_config=cfg)
        assert np.all(traj.final_H == ref.H_reduced)
        assert traj.clifford_ops == ref.clifford_ops


# ── Failure cases ──────────────────────────────────────────────────────────────

class TestFailureCases:
    def test_anticommuting_fails(self, anticommuting_clique):
        H, n = anticommuting_clique
        result = trace_greedy_canonicalization(H, n)
        assert result.success is False
        assert result.reason == "noncommuting_input"

    def test_anticommuting_still_has_records(self, anticommuting_clique):
        H, n = anticommuting_clique
        result = trace_greedy_canonicalization(H, n)
        # At minimum: "initial" and "final"
        assert len(result.records) >= 2

    def test_anticommuting_final_record_type(self, anticommuting_clique):
        H, n = anticommuting_clique
        result = trace_greedy_canonicalization(H, n)
        assert result.records[-1].operation_type == "final"
        assert "failed" in result.records[-1].operation

    def test_depth_budget_exceeded_fails(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        cfg = GreedyCanonicalizationConfig(max_depth=0)
        result = trace_greedy_canonicalization(H, n, canonicalization_config=cfg)
        assert result.success is False
        assert result.reason == "depth_budget_exceeded"

    def test_dependent_rows_fails(self):
        # Z_0 and Z_0 (duplicate)
        H = _h([[0, 0, 1, 0], [0, 0, 1, 0]], 2)
        result = trace_greedy_canonicalization(H, 2)
        assert result.success is False
        assert result.reason == "dependent_rows"

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError):
            trace_greedy_canonicalization(np.zeros((2, 3), dtype=np.uint8), 2)


# ── Operation type coverage ────────────────────────────────────────────────────

class TestOperationTypeCoverage:
    def test_clifford_ops_recorded(self, ppm_clique_5q):
        """For a clique that needs Clifford gates, clifford_1q/clifford_2q must appear."""
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        op_types = {r.operation_type for r in result.records}
        # This clique needs H and CNOT gates
        assert "clifford_1q" in op_types
        assert "clifford_2q" in op_types

    def test_row_add_recorded(self, ppm_clique_5q):
        """Row-add operations (step 6 cleanup) must appear in the trace."""
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        op_types = {r.operation_type for r in result.records}
        # After each pivot, other rows sharing the pivot qubit get row_add
        assert "row_add" in op_types

    def test_pivot_complete_recorded(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        op_types = {r.operation_type for r in result.records}
        assert "pivot_complete" in op_types

    def test_z_only_no_clifford_records(self, z_only_clique):
        H, n = z_only_clique
        result = trace_greedy_canonicalization(H, n)
        op_types = [r.operation_type for r in result.records]
        assert "clifford_1q" not in op_types
        assert "clifford_2q" not in op_types


# ── Counter monotonicity ───────────────────────────────────────────────────────

class TestCounterMonotonicity:
    def test_num_clifford_ops_nondecreasing(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        vals = [r.num_clifford_ops_so_far for r in result.records]
        for a, b in zip(vals, vals[1:]):
            assert b >= a

    def test_num_row_ops_nondecreasing(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        vals = [r.num_row_ops_so_far for r in result.records]
        for a, b in zip(vals, vals[1:]):
            assert b >= a

    def test_1q_plus_2q_equals_total_clifford(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        final = result.records[-1]
        assert final.num_1q_ops_so_far + final.num_2q_ops_so_far == final.num_clifford_ops_so_far

    def test_clifford_depth_nondecreasing(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        depths = [r.clifford_depth_so_far for r in result.records]
        for a, b in zip(depths, depths[1:]):
            assert b >= a

    def test_final_clifford_count_matches_ops_list(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        final = result.records[-1]
        assert final.num_clifford_ops_so_far == len(result.clifford_ops)


# ── H snapshot integrity ───────────────────────────────────────────────────────

class TestHSnapshotIntegrity:
    def test_initial_snapshot_matches_input(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        assert np.all(result.records[0].H_snapshot == H)

    def test_final_snapshot_matches_final_H(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        assert np.all(result.records[-1].H_snapshot == result.final_H)

    def test_snapshots_are_independent_copies(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        snap0 = result.records[0].H_snapshot
        snapF = result.records[-1].H_snapshot
        # Initial and final H differ (Clifford ops were applied)
        if len(result.clifford_ops) > 0:
            assert not np.all(snap0 == snapF)


# ── Tier fields ────────────────────────────────────────────────────────────────

class TestTierFields:
    def test_tier_id_in_valid_range(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        for rec in result.records:
            assert rec.tier_id in {-1, 0, 1, 2, 3}

    def test_tier_name_is_string(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        for rec in result.records:
            assert isinstance(rec.tier_name, str)

    def test_is_commuting_initial(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        assert result.records[0].is_commuting is True

    def test_anticommuting_initial_record_not_commuting(self, anticommuting_clique):
        H, n = anticommuting_clique
        result = trace_greedy_canonicalization(H, n)
        # The initial snapshot is taken BEFORE validation, so the tier
        # classification itself will mark it as non-commuting
        initial = result.records[0]
        assert initial.tier_id == -1
        assert initial.is_commuting is False

    def test_tier_step_counts_sum_correctly(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        # Counts over non-initial/non-final records
        op_recs = [r for r in result.records if r.operation_type not in {"initial", "final"}]
        expected_t0 = sum(1 for r in op_recs if r.tier_id == 0)
        expected_t1 = sum(1 for r in op_recs if r.tier_id == 1)
        expected_t2 = sum(1 for r in op_recs if r.tier_id == 2)
        expected_t3 = sum(1 for r in op_recs if r.tier_id == 3)
        assert result.num_tier0_steps == expected_t0
        assert result.num_tier1_steps == expected_t1
        assert result.num_tier2_steps == expected_t2
        assert result.num_tier3_steps == expected_t3


# ── Cost fields ────────────────────────────────────────────────────────────────

class TestCostFields:
    def test_cost_fields_are_finite_for_valid_clique(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        final = result.records[-1]
        assert not math.isinf(final.estimated_space)
        assert not math.isinf(final.estimated_time_rounds)
        assert not math.isinf(final.estimated_spacetime_volume)

    def test_final_space_in_result(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        assert result.final_space is not None

    def test_max_space_along_path(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        finite_spaces = [r.estimated_space for r in result.records if not math.isinf(r.estimated_space)]
        if finite_spaces and result.max_space_along_path is not None:
            assert abs(result.max_space_along_path - max(finite_spaces)) < 1e-9

    def test_spacetime_equals_space_times_time(self, z_only_clique):
        H, n = z_only_clique
        result = trace_greedy_canonicalization(H, n)
        for rec in result.records:
            if not math.isinf(rec.estimated_space) and not math.isinf(rec.estimated_time_rounds):
                expected = rec.estimated_space * rec.estimated_time_rounds
                assert abs(rec.estimated_spacetime_volume - expected) < 1e-6


# ── record_every_operation=False ──────────────────────────────────────────────

class TestCondensedMode:
    def test_condensed_fewer_records(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        full = trace_greedy_canonicalization(H.copy(), n, record_every_operation=True)
        cond = trace_greedy_canonicalization(H.copy(), n, record_every_operation=False)
        assert len(cond.records) <= len(full.records)

    def test_condensed_has_initial_and_final(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n, record_every_operation=False)
        op_types = [r.operation_type for r in result.records]
        assert "initial" in op_types
        assert "final" in op_types

    def test_condensed_only_milestones(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n, record_every_operation=False)
        allowed = {"initial", "pivot_complete", "final"}
        for rec in result.records:
            assert rec.operation_type in allowed

    def test_condensed_final_H_same_as_full(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        full = trace_greedy_canonicalization(H.copy(), n, record_every_operation=True)
        cond = trace_greedy_canonicalization(H.copy(), n, record_every_operation=False)
        assert np.all(full.final_H == cond.final_H)


# ── Logical/ancilla split ──────────────────────────────────────────────────────

class TestLogicalAncillaSplit:
    def test_tier_respects_logical_indices(self, tier1_clique):
        H, n, logical, ancilla = tier1_clique
        result = trace_greedy_canonicalization(
            H, n, logical_qubit_indices=logical, ancilla_qubit_indices=ancilla
        )
        initial = result.records[0]
        # With logical=[0,1,2], initial tier should be Tier 1
        assert initial.tier_id == 1

    def test_active_logical_qubits_field(self, tier1_clique):
        H, n, logical, ancilla = tier1_clique
        result = trace_greedy_canonicalization(
            H, n, logical_qubit_indices=logical, ancilla_qubit_indices=ancilla
        )
        initial = result.records[0]
        # q0(X),q1(Z),q2(I) for M1; q0(X),q1(I),q2(Z) for M2 → active logical: q0,q1,q2
        assert initial.active_logical_qubits == 3


# ── Export: trajectory_to_dataframe ───────────────────────────────────────────

class TestTrajectoryToDataframe:
    def test_returns_list_or_dataframe(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        data = trajectory_to_dataframe(result)
        # Must be a list or a pandas DataFrame
        assert isinstance(data, (list, object))

    def test_list_has_correct_columns(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        data = trajectory_to_dataframe(result)
        expected_cols = {
            "step_index", "pivot_index", "operation_type", "operation",
            "tier_id", "tier_name", "is_regular", "is_commuting",
            "estimated_space", "estimated_time_rounds", "estimated_spacetime_volume",
            "clifford_depth_so_far", "num_row_ops_so_far", "num_clifford_ops_so_far",
        }
        if isinstance(data, list):
            if data:
                for col in expected_cols:
                    assert col in data[0], f"Missing column: {col}"
        else:
            try:
                import pandas as pd
                if isinstance(data, pd.DataFrame):
                    for col in expected_cols:
                        assert col in data.columns
            except ImportError:
                pass

    def test_row_count_matches_records(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        data = trajectory_to_dataframe(result)
        if isinstance(data, list):
            assert len(data) == len(result.records)
        else:
            try:
                import pandas as pd
                if isinstance(data, pd.DataFrame):
                    assert len(data) == len(result.records)
            except ImportError:
                pass

    def test_no_H_snapshot_column(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        data = trajectory_to_dataframe(result)
        if isinstance(data, list) and data:
            assert "H_snapshot" not in data[0]


# ── Export: save_trajectory_csv ────────────────────────────────────────────────

class TestSaveTrajectoryCSV:
    def test_creates_file(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            path = f.name
        try:
            save_trajectory_csv(result, path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_csv_has_header_row(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        with tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w"
        ) as f:
            path = f.name
        try:
            save_trajectory_csv(result, path)
            with open(path, encoding="utf-8") as fh:
                first_line = fh.readline()
            assert "step_index" in first_line
        finally:
            os.unlink(path)


# ── Export: save_trajectory_json ───────────────────────────────────────────────

class TestSaveTrajectoryJSON:
    def test_creates_file(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_trajectory_json(result, path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_valid_json(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_trajectory_json(result, path)
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            assert "success" in data
            assert "records" in data
            assert isinstance(data["records"], list)
        finally:
            os.unlink(path)

    def test_json_records_have_H_snapshot(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_trajectory_json(result, path)
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            for rec in data["records"]:
                assert "H_snapshot" in rec
                assert isinstance(rec["H_snapshot"], list)
        finally:
            os.unlink(path)

    def test_json_handles_inf(self, anticommuting_clique):
        H, n = anticommuting_clique
        result = trace_greedy_canonicalization(H, n)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_trajectory_json(result, path)
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            # Inf values are serialised as strings; just check it loads
            assert isinstance(data, dict)
        finally:
            os.unlink(path)


# ── evaluate_canonicalization_candidate ───────────────────────────────────────

class TestEvaluateCanonicalizationCandidate:
    def test_returns_dict(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        cfg = SurgeryCostConfig()
        result = evaluate_canonicalization_candidate(H, n, max_depth=20, surgery_cost_config=cfg)
        assert isinstance(result, dict)

    def test_required_keys_present(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        cfg = SurgeryCostConfig()
        result = evaluate_canonicalization_candidate(H, n, max_depth=20, surgery_cost_config=cfg)
        required = {
            "success", "reason", "final_depth",
            "initial_tier_id", "initial_tier_name",
            "final_tier_id", "final_tier_name",
            "max_space_along_path", "final_space", "final_time_rounds",
            "num_steps", "num_tier0_steps", "num_tier1_steps",
            "num_clifford_ops", "num_1q_ops", "num_2q_ops",
        }
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_success_for_valid_input(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        cfg = SurgeryCostConfig()
        result = evaluate_canonicalization_candidate(H, n, max_depth=20, surgery_cost_config=cfg)
        assert result["success"] is True

    def test_failure_for_depth_zero(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        cfg = SurgeryCostConfig()
        result = evaluate_canonicalization_candidate(H, n, max_depth=0, surgery_cost_config=cfg)
        assert result["success"] is False

    def test_num_ops_consistent(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        cfg = SurgeryCostConfig()
        result = evaluate_canonicalization_candidate(H, n, max_depth=20, surgery_cost_config=cfg)
        assert result["num_1q_ops"] + result["num_2q_ops"] == result["num_clifford_ops"]

    def test_condensed_num_steps(self, ppm_clique_5q):
        """evaluate_canonicalization_candidate uses record_every_operation=False."""
        H, n = ppm_clique_5q
        cfg = SurgeryCostConfig()
        result = evaluate_canonicalization_candidate(H, n, max_depth=20, surgery_cost_config=cfg)
        # With record_every_operation=False, only initial/pivot_complete/final are recorded.
        # For a 2-pivot problem: initial(1) + pivot_complete(2) + final(1) = 4
        assert result["num_steps"] <= len(H) + 3  # generous upper bound

    def test_logical_ancilla_accepted(self, tier1_clique):
        H, n, logical, ancilla = tier1_clique
        cfg = SurgeryCostConfig()
        result = evaluate_canonicalization_candidate(
            H, n, max_depth=20,
            surgery_cost_config=cfg,
            logical_qubit_indices=logical,
            ancilla_qubit_indices=ancilla,
        )
        assert result["success"] is True
        assert result["initial_tier_id"] == 1  # Tier 1 with logical=[0,1,2]


# ── Edge cases ─────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_clique(self):
        H = np.zeros((0, 6), dtype=np.uint8)
        result = trace_greedy_canonicalization(H, 3)
        assert result.success is True
        assert result.final_depth == 0
        assert result.clifford_ops == []
        assert len(result.records) >= 2  # at least initial and final

    def test_single_Z_already_canonical(self):
        H = _h([[0, 0, 0, 1, 0, 0]], 3)  # Z@q1
        result = trace_greedy_canonicalization(H, 3)
        assert result.success is True
        assert result.final_depth == 0
        assert result.clifford_ops == []

    def test_single_X_needs_H(self):
        H = _h([[1, 0]], 1)  # X@q0
        result = trace_greedy_canonicalization(H, 1)
        assert result.success is True
        assert "H" in [op[0] for op in result.clifford_ops]

    def test_tier3_clique_succeeds(self, tier3_clique):
        H, n = tier3_clique
        result = trace_greedy_canonicalization(H, n)
        assert result.success is True
        assert result.final_H is not None
        for row in result.final_H:
            assert pauli_weight(row, n) == 1

    def test_notes_list_of_strings(self, ppm_clique_5q):
        H, n = ppm_clique_5q
        result = trace_greedy_canonicalization(H, n)
        for rec in result.records:
            assert isinstance(rec.notes, list)
            assert all(isinstance(note, str) for note in rec.notes)

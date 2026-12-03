"""tests/test_clique_shuffler.py

Unit tests for clique_shuffler.py.

Tests cover:
  1. GF(2) algebra correctness (inverse, rank, matmul)
  2. layer_to_Hx_Hz encoding and round-trip
  3. Port-load computation and objective
  4. is_port_feasible
  5. shuffle_layer_from_matrices (greedy and exact) invertibility + improvement
  6. sign_offset computation
  7. shuffle_schedule_layers with a mock CPSATScheduleResult
"""
from __future__ import annotations

import math
from unittest.mock import MagicMock

import numpy as np
import pytest

from clique_shuffler import (
    CliqueShuffleConfig,
    LayerShuffleResult,
    ShuffledScheduleReport,
    BestScheduleResult,
    matmul_gf2,
    gf2_rank,
    gf2_is_invertible,
    gf2_inverse,
    int_to_binary_vector,
    binary_vector_to_int,
    row_weight,
    layer_to_Hx_Hz,
    Hx_Hz_to_pauli_words,
    compute_sign_offset,
    compute_port_loads,
    compute_shuffled_objective,
    is_port_feasible,
    shuffle_layer_from_matrices,
    shuffle_layer,
    shuffle_layer_exact_candidate_rows,
    shuffle_layer_greedy_row_ops,
    shuffle_schedule_layers,
    evaluate_schedules_with_shuffling,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_mock_schedule(demands_per_cycle: dict, makespan: int = 10):
    """Build a minimal mock CPSATScheduleResult."""
    scheduled = []
    for cycle, pauli_words in demands_per_cycle.items():
        for i, pw in enumerate(pauli_words):
            d = MagicMock()
            d.start_cycle = cycle
            d.pauli_label = pw
            d.pauli = pw
            scheduled.append(d)
    result = MagicMock()
    result.scheduled_demands = scheduled
    result.makespan_cycles = makespan
    result.demand_start_cycles = {
        f"D{i}": d.start_cycle for i, d in enumerate(scheduled)
    }
    return result


# ---------------------------------------------------------------------------
# Test 1: GF(2) algebra
# ---------------------------------------------------------------------------

class TestGF2Algebra:
    def test_matmul_identity(self):
        A = np.eye(3, dtype=np.uint8)
        B = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.uint8)
        assert np.array_equal(matmul_gf2(A, B), B)

    def test_matmul_mod2(self):
        A = np.array([[1, 1], [1, 0]], dtype=np.uint8)
        B = np.array([[1, 1], [1, 1]], dtype=np.uint8)
        C = matmul_gf2(A, B)
        assert np.array_equal(C, [[0, 0], [1, 1]])

    def test_gf2_rank_full(self):
        A = np.eye(4, dtype=np.uint8)
        assert gf2_rank(A) == 4

    def test_gf2_rank_singular(self):
        A = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], dtype=np.uint8)
        assert gf2_rank(A) == 2

    def test_gf2_is_invertible_true(self):
        A = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.uint8)
        assert gf2_is_invertible(A)

    def test_gf2_is_invertible_singular(self):
        A = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        assert not gf2_is_invertible(A)

    def test_gf2_inverse_identity(self):
        A = np.eye(3, dtype=np.uint8)
        Ai = gf2_inverse(A)
        assert np.array_equal(Ai, A)

    def test_gf2_inverse_round_trip(self):
        A = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=np.uint8)
        Ai = gf2_inverse(A)
        I = matmul_gf2(A, Ai)
        assert np.array_equal(I, np.eye(3, dtype=np.uint8))
        I2 = matmul_gf2(Ai, A)
        assert np.array_equal(I2, np.eye(3, dtype=np.uint8))

    def test_gf2_inverse_singular_raises(self):
        A = np.array([[1, 1], [1, 1]], dtype=np.uint8)
        with pytest.raises(ValueError, match="singular"):
            gf2_inverse(A)

    def test_int_to_binary_vector(self):
        v = int_to_binary_vector(5, 4)  # 5 = 0b0101 → [1,0,1,0] (LSB first)
        assert np.array_equal(v, [1, 0, 1, 0])

    def test_binary_vector_to_int(self):
        v = np.array([1, 0, 1, 0], dtype=np.uint8)
        assert binary_vector_to_int(v) == 5

    def test_row_weight(self):
        v = np.array([1, 0, 1, 1, 0], dtype=np.uint8)
        assert row_weight(v) == 3


# ---------------------------------------------------------------------------
# Test 2: Pauli encoding
# ---------------------------------------------------------------------------

class TestPauliEncoding:
    def test_layer_to_Hx_Hz_basic(self):
        words = ["XIZ", "IXZ", "ZII"]
        Hx, Hz = layer_to_Hx_Hz(words, 3)
        assert Hx.shape == (3, 3)
        assert Hz.shape == (3, 3)
        assert np.array_equal(Hx[0], [1, 0, 0])  # X on q0
        assert np.array_equal(Hz[0], [0, 0, 1])  # Z on q2
        assert np.array_equal(Hx[1], [0, 1, 0])  # X on q1
        assert np.array_equal(Hz[1], [0, 0, 1])  # Z on q2
        assert np.array_equal(Hx[2], [0, 0, 0])
        assert np.array_equal(Hz[2], [1, 0, 0])  # Z on q0

    def test_layer_to_Hx_Hz_Y(self):
        words = ["Y"]
        Hx, Hz = layer_to_Hx_Hz(words, 1)
        assert Hx[0, 0] == 1  # Y has X component
        assert Hz[0, 0] == 1  # Y has Z component

    def test_round_trip(self):
        words = ["XIZY", "IZZX", "YYYY"]
        Hx, Hz = layer_to_Hx_Hz(words, 4)
        words2 = Hx_Hz_to_pauli_words(Hx, Hz)
        assert words2 == words

    def test_identity_row(self):
        words = ["III"]
        Hx, Hz = layer_to_Hx_Hz(words, 3)
        assert Hx.sum() == 0
        assert Hz.sum() == 0


# ---------------------------------------------------------------------------
# Test 3: Port-load computation
# ---------------------------------------------------------------------------

class TestPortLoads:
    def test_identity_basis_loads(self):
        Hx = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        Hz = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        A = np.eye(2, dtype=np.uint8)
        dx, dz, az = compute_port_loads(Hx, Hz, A)
        assert np.array_equal(dx, Hx.sum(axis=0))
        assert np.array_equal(dz, Hz.sum(axis=0))
        assert np.array_equal(az, [1, 1])

    def test_shuffled_loads_reduce(self):
        # Two rows both with X on qubit 0; row op should spread load
        Hx = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        Hz = np.zeros((2, 2), dtype=np.uint8)
        A = np.array([[1, 1], [0, 1]], dtype=np.uint8)  # row 0 = gen0 XOR gen1
        dx, dz, az = compute_port_loads(Hx, Hz, A)
        assert dx[0] == 1  # gen0 XOR gen1 has X on q0 cancelled (1^1=0); gen1 has X on q0
        # Actually row 0 after A: [1,1]@[[1,1],[1,1]] cols: XOR = 0,0 → [0,0]; no X on q0
        # row 1: [0,1]@[[1,1],[1,1]] = [1,0] → X on q0
        # So dx[0] = 0+1 = 1 ≤ 2

    def test_ancilla_load_equals_column_weight(self):
        A = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.uint8)
        Hx = Hz = np.zeros((3, 2), dtype=np.uint8)
        _, _, az = compute_port_loads(Hx, Hz, A)
        # column weights: col0=2, col1=2, col2=2
        assert np.array_equal(az, A.sum(axis=0))


# ---------------------------------------------------------------------------
# Test 4: is_port_feasible
# ---------------------------------------------------------------------------

class TestPortFeasible:
    def test_identity_basis_all_ones_feasible(self):
        # Single qubit, budget=1: one row with X only
        Hx = np.array([[1]], dtype=np.uint8)
        Hz = np.zeros((1, 1), dtype=np.uint8)
        A = np.ones((1, 1), dtype=np.uint8)
        cfg = CliqueShuffleConfig(x_port_budget=1, z_port_budget=1, ancilla_port_budget=1)
        assert is_port_feasible(Hx, Hz, A, cfg)

    def test_overloaded_x_not_feasible(self):
        Hx = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        Hz = np.zeros((2, 2), dtype=np.uint8)
        A = np.eye(2, dtype=np.uint8)
        cfg = CliqueShuffleConfig(x_port_budget=1)
        assert not is_port_feasible(Hx, Hz, A, cfg)


# ---------------------------------------------------------------------------
# Test 5: shuffle_layer_from_matrices — invertibility + improvement
# ---------------------------------------------------------------------------

class TestShuffleLayerFromMatrices:
    def test_trivial_empty(self):
        Hx = np.zeros((0, 3), dtype=np.uint8)
        Hz = np.zeros((0, 3), dtype=np.uint8)
        cfg = CliqueShuffleConfig()
        r = shuffle_layer_from_matrices(Hx, Hz, cfg)
        assert r.k == 0
        assert r.is_feasible

    def test_single_row(self):
        Hx = np.array([[1, 0, 0]], dtype=np.uint8)
        Hz = np.zeros((1, 3), dtype=np.uint8)
        cfg = CliqueShuffleConfig()
        r = shuffle_layer_from_matrices(Hx, Hz, cfg)
        assert r.k == 1
        assert r.A.shape == (1, 1)
        assert r.A[0, 0] == 1

    def test_greedy_returns_invertible_A(self):
        Hx = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.uint8)
        Hz = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=np.uint8)
        cfg = CliqueShuffleConfig(method="greedy", greedy_restarts=2)
        r = shuffle_layer_from_matrices(Hx, Hz, cfg)
        assert gf2_is_invertible(r.A)
        I = matmul_gf2(r.A, r.A_inv)
        assert np.array_equal(I, np.eye(3, dtype=np.uint8))

    def test_exact_returns_invertible_A(self):
        Hx = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        Hz = np.array([[0, 1], [0, 0]], dtype=np.uint8)
        cfg = CliqueShuffleConfig(method="exact", max_row_weight=2,
                                  x_port_budget=1, z_port_budget=1)
        r = shuffle_layer_from_matrices(Hx, Hz, cfg)
        assert gf2_is_invertible(r.A)
        assert r.objective < 1025, "Exact should improve on identity"

    def test_Hx_shuf_equals_A_times_Hx(self):
        Hx = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]], dtype=np.uint8)
        Hz = np.zeros((3, 3), dtype=np.uint8)
        cfg = CliqueShuffleConfig(method="greedy", greedy_restarts=1)
        r = shuffle_layer_from_matrices(Hx, Hz, cfg)
        expected_Hx = matmul_gf2(r.A, Hx)
        assert np.array_equal(r.Hx_shuf, expected_Hx)

    def test_pauli_words_shuf_consistent(self):
        words = ["XIZ", "ZIX", "IYI"]
        Hx, Hz = layer_to_Hx_Hz(words, 3)
        cfg = CliqueShuffleConfig(method="greedy")
        r = shuffle_layer_from_matrices(Hx, Hz, cfg, pauli_words_orig=words)
        assert len(r.pauli_words_shuf) == 3
        # Verify round-trip from shuffled matrices
        expected = Hx_Hz_to_pauli_words(r.Hx_shuf, r.Hz_shuf)
        assert r.pauli_words_shuf == expected


# ---------------------------------------------------------------------------
# Test 6: sign_offset
# ---------------------------------------------------------------------------

class TestSignOffset:
    def test_identity_A_zero_offset(self):
        words = ["XIZ", "IXZ", "ZII"]
        A = np.eye(3, dtype=np.uint8)
        so = compute_sign_offset(words, A)
        assert np.array_equal(so, [0, 0, 0])

    def test_single_selected_zero_offset(self):
        # Row that selects exactly one generator: no phase accumulation
        words = ["XZ", "ZX"]
        A = np.array([[1, 0], [0, 1]], dtype=np.uint8)  # identity
        so = compute_sign_offset(words, A)
        assert np.array_equal(so, [0, 0])

    def test_two_generators_product_phase(self):
        # Row 0 selects both generators; the product phase may be nonzero
        # We check that sign_offset is a valid GF(2) vector
        words = ["XZ", "ZX"]
        A = np.array([[1, 1], [0, 1]], dtype=np.uint8)
        so = compute_sign_offset(words, A)
        assert so.dtype == np.uint8
        assert all(b in (0, 1) for b in so)


# ---------------------------------------------------------------------------
# Test 7: shuffle_schedule_layers
# ---------------------------------------------------------------------------

class TestShuffleScheduleLayers:
    def test_empty_schedule(self):
        result = MagicMock()
        result.scheduled_demands = []
        result.makespan_cycles = 0
        cfg = CliqueShuffleConfig()
        report = shuffle_schedule_layers(result, n_data_qubits=3, config=cfg)
        assert isinstance(report, ShuffledScheduleReport)
        assert len(report.layer_results) == 0
        assert report.n_feasible_layers == 0
        assert report.n_infeasible_layers == 0
        assert report.total_objective == 0.0

    def test_single_layer_single_ppr(self):
        result = make_mock_schedule({0: ["XZI"]}, makespan=8)
        cfg = CliqueShuffleConfig(x_port_budget=2, z_port_budget=2)
        report = shuffle_schedule_layers(result, n_data_qubits=3, config=cfg)
        assert len(report.layer_results) == 1
        assert 0 in report.layer_results
        lr = report.layer_results[0]
        assert isinstance(lr, LayerShuffleResult)
        assert lr.k == 1

    def test_two_layers(self):
        result = make_mock_schedule(
            {0: ["XIZ", "ZIX"], 8: ["IXZ"]},
            makespan=16,
        )
        cfg = CliqueShuffleConfig()
        report = shuffle_schedule_layers(result, n_data_qubits=3, config=cfg)
        assert len(report.layer_results) == 2
        assert report.n_feasible_layers + report.n_infeasible_layers == 2

    def test_score_formula(self):
        # With all feasible layers, score = makespan*1000 + total_obj
        result = make_mock_schedule({0: ["XZI"]}, makespan=5)
        cfg = CliqueShuffleConfig(x_port_budget=2, z_port_budget=2)
        report = shuffle_schedule_layers(result, n_data_qubits=3, config=cfg)
        assert report.n_infeasible_layers == 0
        assert abs(report.score - (5 * 1000 + report.total_objective)) < 1e-6

    def test_summary_returns_string(self):
        result = make_mock_schedule({0: ["XIZ"]}, makespan=8)
        report = shuffle_schedule_layers(result, n_data_qubits=3)
        s = report.summary()
        assert isinstance(s, str)
        assert "feasible" in s.lower()


# ---------------------------------------------------------------------------
# Test 8: evaluate_schedules_with_shuffling
# ---------------------------------------------------------------------------

class TestEvaluateSchedules:
    def test_single_schedule(self):
        s = make_mock_schedule({0: ["XIZ"]}, makespan=8)
        result = evaluate_schedules_with_shuffling([s], n_data_qubits=3)
        assert isinstance(result, BestScheduleResult)
        assert result.n_schedules == 1
        assert result.best_schedule is s

    def test_ranking_order(self):
        # Schedule with smaller makespan should score lower (all feasible)
        s_low = make_mock_schedule({0: ["XII"]}, makespan=4)
        s_high = make_mock_schedule({0: ["XII"]}, makespan=10)
        result = evaluate_schedules_with_shuffling([s_high, s_low], n_data_qubits=3)
        assert result.ranked_schedules[0] is s_low

    def test_empty_schedules(self):
        result = evaluate_schedules_with_shuffling([], n_data_qubits=3)
        assert result.n_schedules == 0
        assert result.best_report is None
        assert result.best_schedule is None

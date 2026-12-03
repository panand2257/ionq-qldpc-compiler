"""Tests for canonicalization.py — greedy PPM clique canonicalization."""
from __future__ import annotations

import numpy as np
import pytest

from canonicalization import (
    GreedyCanonicalizationConfig,
    GreedyCanonicalizationResult,
    apply_CNOT_column,
    apply_H_column,
    apply_S_column,
    gf2_inverse,
    greedy_canonicalize_ppm_clique,
    pauli_entry,
    pauli_weight,
    row_add,
    row_swap,
    support,
    symplectic_product,
    validate_commuting,
    validate_independent_rows,
)
from clique_shuffler import matmul_gf2


# ── Helpers ────────────────────────────────────────────────────────────────────

def _row_str(row: np.ndarray, n: int) -> str:
    """Convert a binary symplectic row to a Pauli string (e.g. 'XIZIY')."""
    labels = ["I", "X", "Z", "Y"]
    return "".join(labels[int(row[n + q]) * 2 + int(row[q])] for q in range(n))


def _h(rows: list[list[int]], n: int) -> np.ndarray:
    """Build a uint8 symplectic matrix from a list of integer rows."""
    return np.array(rows, dtype=np.uint8).reshape(len(rows), 2 * n)


def _assert_success_invariants(res: GreedyCanonicalizationResult, k: int, n: int) -> None:
    """Shared invariant checks for all successful canonicalization results."""
    assert res.success, f"Expected success but got reason={res.reason!r}"
    assert res.H_reduced.shape == (k, 2 * n)
    assert len(res.pivot_qubits) == k
    assert len(res.pivot_rows) == k
    assert len(set(res.pivot_qubits)) == k, "Pivot qubits must be distinct"

    for pr, pq in zip(res.pivot_rows, res.pivot_qubits):
        row = res.H_reduced[pr]
        assert pauli_entry(row, pq, n) == "Z", (
            f"Row {pr} should be Z at pivot qubit {pq}, got {_row_str(row, n)}"
        )
        assert pauli_weight(row, n) == 1, (
            f"Row {pr} should have weight 1, got {pauli_weight(row, n)}: {_row_str(row, n)}"
        )

    assert res.row_map.shape == (k, k)

    if res.outcome_map is not None:
        product = matmul_gf2(res.row_map, res.outcome_map)
        assert np.all(product == np.eye(k, dtype=np.uint8)), (
            "outcome_map is not GF(2) inverse of row_map"
        )


# ── Helper unit tests ──────────────────────────────────────────────────────────

class TestSymplecticProduct:
    def test_commuting_Z_Z(self):
        # Z_0 and Z_0 commute (same Pauli → symplectic product = 0)
        row = np.array([0, 1], dtype=np.uint8)
        assert symplectic_product(row, row, 1) == 0

    def test_anticommuting_X_Z(self):
        # X and Z anticommute → symplectic product = 1
        x = np.array([1, 0], dtype=np.uint8)
        z = np.array([0, 1], dtype=np.uint8)
        assert symplectic_product(x, z, 1) == 1

    def test_commuting_XX_ZZ_two_qubits(self):
        # XX and ZZ commute (Λ = 1*1 + 1*1 = 0 mod 2)
        xx = np.array([1, 1, 0, 0], dtype=np.uint8)
        zz = np.array([0, 0, 1, 1], dtype=np.uint8)
        assert symplectic_product(xx, zz, 2) == 0

    def test_anticommuting_XI_ZI(self):
        # X on q0 anticommutes with Z on q0; row format [x0,x1,z0,z1] for n=2
        xi = np.array([1, 0, 0, 0], dtype=np.uint8)  # X on q0, I on q1
        zi = np.array([0, 0, 1, 0], dtype=np.uint8)  # Z on q0, I on q1
        assert symplectic_product(xi, zi, 2) == 1


class TestValidateCommuting:
    def test_single_row(self):
        H = _h([[1, 0]], 1)
        assert validate_commuting(H, 1) is True

    def test_two_commuting(self):
        # Z_0 Z_1 and X_0 X_1 commute
        H = _h([[0, 0, 1, 1], [1, 1, 0, 0]], 2)
        assert validate_commuting(H, 2) is True

    def test_two_anticommuting(self):
        # X_0 and Z_0 anticommute
        H = _h([[1, 0], [0, 1]], 1)
        assert validate_commuting(H, 1) is False


class TestPauliEntry:
    def test_all_types(self):
        # Row: X on q0, Z on q1, Y on q2, I on q3  (n=4)
        # x bits: [1,0,1,0]; z bits: [0,1,1,0]
        row = np.array([1, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
        n = 4
        assert pauli_entry(row, 0, n) == "X"
        assert pauli_entry(row, 1, n) == "Z"
        assert pauli_entry(row, 2, n) == "Y"
        assert pauli_entry(row, 3, n) == "I"


class TestPauliWeight:
    def test_weight(self):
        row = np.array([1, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)  # X Z Y I
        assert pauli_weight(row, 4) == 3

    def test_identity_row(self):
        row = np.zeros(6, dtype=np.uint8)
        assert pauli_weight(row, 3) == 0


class TestSupport:
    def test_support(self):
        # X on q0, Y on q2: x=[1,0,1], z=[0,0,1] → [1,0,1,0,0,1]
        row = np.array([1, 0, 1, 0, 0, 1], dtype=np.uint8)
        assert support(row, 3) == [0, 2]

    def test_empty_support(self):
        assert support(np.zeros(4, dtype=np.uint8), 2) == []


class TestColumnOps:
    def test_H_converts_X_to_Z(self):
        H = _h([[1, 0]], 1)  # X
        apply_H_column(H, 0, 1)
        assert pauli_entry(H[0], 0, 1) == "Z"

    def test_H_converts_Z_to_X(self):
        H = _h([[0, 1]], 1)  # Z
        apply_H_column(H, 0, 1)
        assert pauli_entry(H[0], 0, 1) == "X"

    def test_S_converts_X_to_Y(self):
        H = _h([[1, 0]], 1)  # X
        apply_S_column(H, 0, 1)
        assert pauli_entry(H[0], 0, 1) == "Y"

    def test_S_converts_Y_to_X(self):
        H = _h([[1, 1]], 1)  # Y (x=1, z=1)
        apply_S_column(H, 0, 1)
        assert pauli_entry(H[0], 0, 1) == "X"

    def test_SH_converts_Y_to_Z(self):
        H = _h([[1, 1]], 1)  # Y
        apply_S_column(H, 0, 1)  # Y → X
        apply_H_column(H, 0, 1)  # X → Z
        assert pauli_entry(H[0], 0, 1) == "Z"

    def test_CNOT_clears_Z_control_given_Z_target(self):
        # Row: Z_c Z_t; after CNOT(c→t) z_c ^= z_t → z_c = 0; row = Z_t
        n = 2
        H = _h([[0, 0, 1, 1]], n)  # Z on q0 and q1
        apply_CNOT_column(H, control=0, target=1, n=n)
        assert pauli_entry(H[0], 0, n) == "I"
        assert pauli_entry(H[0], 1, n) == "Z"

    def test_CNOT_propagates_X_forward(self):
        # X_c → X_c X_t
        n = 2
        H = _h([[1, 0, 0, 0]], n)  # X on q0 only
        apply_CNOT_column(H, control=0, target=1, n=n)
        assert pauli_entry(H[0], 0, n) == "X"
        assert pauli_entry(H[0], 1, n) == "X"


class TestRowOps:
    def test_row_add_clears_Z(self):
        n = 2
        H = _h([[0, 0, 1, 0], [0, 0, 1, 1]], n)  # Z_0 and Z_0 Z_1
        R = np.eye(2, dtype=np.uint8)
        row_add(H, R, target=1, source=0)
        assert pauli_weight(H[1], n) == 1  # Z_1 only
        assert pauli_entry(H[1], 1, n) == "Z"
        assert np.all(R[1] == np.array([1, 1], dtype=np.uint8))

    def test_row_swap(self):
        n = 2
        H = _h([[1, 0, 0, 0], [0, 0, 1, 0]], n)  # X_0, Z_0
        R = np.eye(2, dtype=np.uint8)
        row_swap(H, R, 0, 1)
        assert pauli_entry(H[0], 0, n) == "Z"
        assert pauli_entry(H[1], 0, n) == "X"
        assert np.all(R == np.array([[0, 1], [1, 0]], dtype=np.uint8))


# ── Canonicalization tests (Tests 1-6 from spec) ──────────────────────────────

class TestSingleRowReduction:
    """Test 1: one row with mixed Pauli support (X Z Z)."""

    def test_basic_success(self):
        # G = X_0 Z_1 Z_2, n=3
        n = 3
        H = _h([[1, 0, 0,  0, 1, 1]], n)
        res = greedy_canonicalize_ppm_clique(H, n)
        _assert_success_invariants(res, 1, n)

    def test_depth_finite(self):
        n = 3
        H = _h([[1, 0, 0,  0, 1, 1]], n)
        res = greedy_canonicalize_ppm_clique(H, n)
        assert res.depth >= 1, "Depth should be at least 1 (H gate needed to convert X)"
        assert res.depth < 20, "Depth should be small for a 3-qubit input"

    def test_clifford_ops_nonempty(self):
        n = 3
        H = _h([[1, 0, 0,  0, 1, 1]], n)
        res = greedy_canonicalize_ppm_clique(H, n)
        assert len(res.clifford_ops) > 0

    def test_H_gate_present(self):
        # X requires H gate to convert to Z
        n = 3
        H = _h([[1, 0, 0,  0, 1, 1]], n)
        res = greedy_canonicalize_ppm_clique(H, n)
        op_names = [op[0] for op in res.clifford_ops]
        assert "H" in op_names, f"Expected H gate, got ops: {res.clifford_ops}"

    def test_CNOT_present(self):
        n = 3
        H = _h([[1, 0, 0,  0, 1, 1]], n)
        res = greedy_canonicalize_ppm_clique(H, n)
        op_names = [op[0] for op in res.clifford_ops]
        assert "CNOT" in op_names

    def test_pure_Z_row_no_clifford_needed(self):
        # Single Z_0 — no Clifford gates required
        n = 3
        H = _h([[0, 0, 0,  1, 0, 0]], n)
        res = greedy_canonicalize_ppm_clique(H, n)
        _assert_success_invariants(res, 1, n)
        assert res.depth == 0
        assert res.clifford_ops == []


class TestRowCleanup:
    """Test 2: G1 = Z_0, G2 = Z_0 Z_1 — only row operations needed."""

    def _make_H(self) -> tuple[np.ndarray, int]:
        n = 2
        # G1 = Z_0: x=[0,0], z=[1,0]; G2 = Z_0 Z_1: x=[0,0], z=[1,1]
        H = _h([[0, 0, 1, 0], [0, 0, 1, 1]], n)
        return H, n

    def test_success(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        _assert_success_invariants(res, 2, n)

    def test_no_clifford_gates(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        assert res.depth == 0
        assert res.clifford_ops == []

    def test_reduced_rows_are_Z0_and_Z1(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        reduced_strs = {_row_str(res.H_reduced[i], n) for i in range(2)}
        assert reduced_strs == {"ZI", "IZ"}, f"Got: {reduced_strs}"

    def test_row_map_nontrivial(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        # Row map must differ from identity (row_add was applied)
        assert not np.all(res.row_map == np.eye(2, dtype=np.uint8))

    def test_outcome_map_inverts_row_map(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        assert res.outcome_map is not None
        product = matmul_gf2(res.row_map, res.outcome_map)
        assert np.all(product == np.eye(2, dtype=np.uint8))


class TestPPMCliqueBasic:
    """Test 3: M1 = X_0 Z_1 Z_3, M2 = X_0 Z_2 Z_4 on 5 qubits."""

    def _make_H(self) -> tuple[np.ndarray, int]:
        n = 5
        H = np.array([
            [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],  # M1: X_0 Z_1 Z_3
            [1, 0, 0, 0, 0,  0, 0, 1, 0, 1],  # M2: X_0 Z_2 Z_4
        ], dtype=np.uint8)
        return H, n

    def test_success(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        _assert_success_invariants(res, 2, n)

    def test_two_pivot_qubits(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        assert len(res.pivot_qubits) == 2

    def test_row_map_invertible(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        product = matmul_gf2(res.row_map, res.outcome_map)
        assert np.all(product == np.eye(2, dtype=np.uint8))


class TestShuffledPPMClique:
    """Test 4: G1=M1, G2=M1*M2=Z_1 Z_2 Z_3 Z_4."""

    def _make_H(self) -> tuple[np.ndarray, int]:
        n = 5
        H = np.array([
            [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],  # M1
            [0, 0, 0, 0, 0,  0, 1, 1, 1, 1],  # M1*M2 = Z_1 Z_2 Z_3 Z_4
        ], dtype=np.uint8)
        return H, n

    def test_success(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        _assert_success_invariants(res, 2, n)

    def test_outcome_map_present(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        assert res.outcome_map is not None

    def test_two_single_Z_rows(self):
        H, n = self._make_H()
        res = greedy_canonicalize_ppm_clique(H, n)
        for i in range(2):
            assert pauli_weight(res.H_reduced[i], n) == 1


class TestDepthBudgetExceeded:
    """Test 5: depth budget 0 or 1 on a nontrivial input."""

    def test_budget_zero_fails(self):
        # Any non-trivial input needs at least 1 Clifford gate
        n = 3
        H = _h([[1, 0, 0,  0, 1, 1]], n)  # X_0 Z_1 Z_2
        cfg = GreedyCanonicalizationConfig(max_depth=0)
        res = greedy_canonicalize_ppm_clique(H, n, cfg)
        assert not res.success
        assert res.reason == "depth_budget_exceeded"

    def test_budget_failure_no_crash(self):
        n = 5
        H = np.array([
            [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],
            [1, 0, 0, 0, 0,  0, 0, 1, 0, 1],
        ], dtype=np.uint8)
        cfg = GreedyCanonicalizationConfig(max_depth=1)
        res = greedy_canonicalize_ppm_clique(H, n, cfg)
        # May or may not fail depending on circuit depth; just must not crash
        assert isinstance(res, GreedyCanonicalizationResult)
        assert isinstance(res.success, bool)

    def test_large_budget_succeeds(self):
        n = 3
        H = _h([[1, 0, 0,  0, 1, 1]], n)
        cfg = GreedyCanonicalizationConfig(max_depth=100)
        res = greedy_canonicalize_ppm_clique(H, n, cfg)
        _assert_success_invariants(res, 1, n)


class TestNoncommutingValidation:
    """Test 6: rows X_0 and Z_0 anticommute — should return structured failure."""

    def test_structured_failure(self):
        n = 1
        H = _h([[1, 0], [0, 1]], n)  # X, Z
        res = greedy_canonicalize_ppm_clique(H, n)
        assert not res.success
        assert res.reason == "noncommuting_input"

    def test_validation_disabled_does_not_raise(self):
        n = 1
        H = _h([[1, 0], [0, 1]], n)  # X, Z
        cfg = GreedyCanonicalizationConfig(validate_commutation=False)
        # With validation off the algorithm may succeed or fail — just must not raise
        res = greedy_canonicalize_ppm_clique(H, n, cfg)
        assert isinstance(res, GreedyCanonicalizationResult)


# ── Additional edge-case tests ─────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_clique(self):
        n = 3
        H = np.zeros((0, 6), dtype=np.uint8)
        res = greedy_canonicalize_ppm_clique(H, n)
        assert res.success
        assert res.depth == 0
        assert res.clifford_ops == []
        assert res.pivot_qubits == []

    def test_single_Z_already_canonical(self):
        n = 4
        H = _h([[0, 0, 0, 0,  0, 1, 0, 0]], n)  # Z_1 only
        res = greedy_canonicalize_ppm_clique(H, n)
        _assert_success_invariants(res, 1, n)
        assert res.depth == 0
        assert res.clifford_ops == []
        assert res.pivot_qubits == [1]

    def test_already_canonical_two_rows(self):
        # Z_0, Z_2 — already canonical
        n = 3
        H = _h([[0, 0, 0,  1, 0, 0], [0, 0, 0,  0, 0, 1]], n)
        res = greedy_canonicalize_ppm_clique(H, n)
        _assert_success_invariants(res, 2, n)
        assert res.depth == 0
        assert res.clifford_ops == []

    def test_Y_conversion(self):
        # Single Y_0 — needs S then H
        n = 2
        H = _h([[1, 0,  1, 0]], n)  # Y on q0
        res = greedy_canonicalize_ppm_clique(H, n)
        _assert_success_invariants(res, 1, n)
        op_names = [op[0] for op in res.clifford_ops]
        assert "S" in op_names, "Y conversion requires S gate"
        assert "H" in op_names, "Y conversion requires H gate"

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError):
            greedy_canonicalize_ppm_clique(np.zeros((2, 3), dtype=np.uint8), 2)

    def test_determinism(self):
        """Same input always produces the same output."""
        n = 5
        H = np.array([
            [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],
            [1, 0, 0, 0, 0,  0, 0, 1, 0, 1],
        ], dtype=np.uint8)
        res1 = greedy_canonicalize_ppm_clique(H, n)
        res2 = greedy_canonicalize_ppm_clique(H, n)
        assert res1.clifford_ops == res2.clifford_ops
        assert np.all(res1.H_reduced == res2.H_reduced)
        assert res1.depth == res2.depth

    def test_input_not_mutated(self):
        """The input H must not be modified by the function."""
        n = 3
        H = _h([[1, 0, 0,  0, 1, 1]], n)
        H_copy = H.copy()
        greedy_canonicalize_ppm_clique(H, n)
        assert np.all(H == H_copy)

    def test_dependent_rows_fails(self):
        n = 2
        # Z_0 and Z_0 (duplicate) — dependent
        H = _h([[0, 0, 1, 0], [0, 0, 1, 0]], n)
        res = greedy_canonicalize_ppm_clique(H, n)
        assert not res.success
        assert res.reason == "dependent_rows"

    def test_outcome_map_row_map_inverse(self):
        """R @ R^{-1} = I for all 6 test cases."""
        cases = [
            (_h([[1, 0, 0,  0, 1, 1]], 3), 3),
            (_h([[0, 0, 1, 0], [0, 0, 1, 1]], 2), 2),
            (np.array([[1,0,0,0,0,0,1,0,1,0],[1,0,0,0,0,0,0,1,0,1]], np.uint8), 5),
            (np.array([[1,0,0,0,0,0,1,0,1,0],[0,0,0,0,0,0,1,1,1,1]], np.uint8), 5),
        ]
        for H, n in cases:
            res = greedy_canonicalize_ppm_clique(H, n)
            if res.success and res.outcome_map is not None:
                k = H.shape[0]
                product = matmul_gf2(res.row_map, res.outcome_map)
                assert np.all(product == np.eye(k, dtype=np.uint8)), (
                    f"R @ R^{{-1}} != I for n={n}"
                )


class TestDepthModel:
    def test_per_qubit_depth_length(self):
        n = 3
        H = _h([[1, 0, 0,  0, 1, 1]], n)
        res = greedy_canonicalize_ppm_clique(H, n)
        assert len(res.per_qubit_depth) == n

    def test_depth_equals_max_per_qubit(self):
        n = 5
        H = np.array([
            [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],
            [1, 0, 0, 0, 0,  0, 0, 1, 0, 1],
        ], dtype=np.uint8)
        res = greedy_canonicalize_ppm_clique(H, n)
        assert res.depth == max(res.per_qubit_depth)

    def test_one_qubit_no_clifford_zero_depth(self):
        n = 1
        H = _h([[0, 1]], n)  # Z only
        res = greedy_canonicalize_ppm_clique(H, n)
        assert res.depth == 0
        assert all(d == 0 for d in res.per_qubit_depth)


# ── Frozen qubit (ancilla) tests ───────────────────────────────────────────────

class TestFrozenQubits:
    """Magic-state ancilla qubits must not receive Clifford column operations.

    Structure mirrors the PPM pipeline: n data qubits (indices 0..n-1) plus
    k ancilla qubits (indices n..n+k-1), one per generator.  Each generator
    has Z on its dedicated ancilla qubit plus some Pauli on the data qubits.

    With frozen_qubit_indices = {n, n+1, ...}, the algorithm must:
      - Never select an ancilla qubit as a pivot.
      - Never apply H, S, or CNOT to an ancilla qubit.
      - Succeed by reducing the non-frozen (data) part to a single-Z pivot.
      - Allow ancilla Z entries to remain in canonical rows.
    """

    def _ppm_matrix(self, data_labels: list[str], n_data: int) -> tuple[np.ndarray, int, list[int]]:
        """Build a PPM H matrix from data-qubit Pauli labels.

        Returns (H, total_n, ancilla_indices) where ancilla_indices = [n_data, n_data+1, ...].
        """
        k = len(data_labels)
        total_n = n_data + k
        H = np.zeros((k, 2 * total_n), dtype=np.uint8)
        _BITS = {'I': (0, 0), 'X': (1, 0), 'Y': (1, 1), 'Z': (0, 1)}
        for r, label in enumerate(data_labels):
            for q, ch in enumerate(label):
                xb, zb = _BITS[ch]
                H[r, q] = xb
                H[r, total_n + q] = zb
            H[r, total_n + n_data + r] = 1  # Z on dedicated ancilla qubit r
        return H, total_n, list(range(n_data, total_n))

    def test_no_clifford_ops_on_ancilla_toffoli3(self):
        """Toffoli3 PPM clique: ancilla qubits must not appear in clifford_ops."""
        # M1 = X_0 Z_1 Z_3, M2 = X_0 Z_2 Z_4  (n_data=3, ancillas={3,4})
        n_data = 3
        H, n, ancilla_idx = self._ppm_matrix(["XZI", "XIZ"], n_data)
        cfg = GreedyCanonicalizationConfig(frozen_qubit_indices=frozenset(ancilla_idx))
        res = greedy_canonicalize_ppm_clique(H, n, cfg)

        assert res.success, f"Expected success, got reason={res.reason}"
        ancilla_set = set(ancilla_idx)
        for op in res.clifford_ops:
            if op[0] in ("H", "S"):
                assert op[1] not in ancilla_set, f"Column op {op} touches ancilla"
            elif op[0] == "CNOT":
                assert op[1] not in ancilla_set, f"CNOT control {op[1]} is ancilla"
                assert op[2] not in ancilla_set, f"CNOT target {op[2]} is ancilla"

    def test_pivot_qubits_are_data_qubits_only(self):
        """All pivot qubits must be data qubits when ancillas are frozen."""
        n_data = 3
        H, n, ancilla_idx = self._ppm_matrix(["XZI", "XIZ"], n_data)
        cfg = GreedyCanonicalizationConfig(frozen_qubit_indices=frozenset(ancilla_idx))
        res = greedy_canonicalize_ppm_clique(H, n, cfg)

        assert res.success
        ancilla_set = set(ancilla_idx)
        for pq in res.pivot_qubits:
            assert pq not in ancilla_set, f"Pivot qubit {pq} is an ancilla"

    def test_canonical_rows_have_single_data_pivot(self):
        """Each canonical row has exactly one data qubit in its non-frozen support."""
        n_data = 3
        H, n, ancilla_idx = self._ppm_matrix(["XZI", "XIZ"], n_data)
        cfg = GreedyCanonicalizationConfig(frozen_qubit_indices=frozenset(ancilla_idx))
        res = greedy_canonicalize_ppm_clique(H, n, cfg)

        assert res.success
        ancilla_set = set(ancilla_idx)
        for pr, pq in zip(res.pivot_rows, res.pivot_qubits):
            row = res.H_reduced[pr]
            data_supp = [q for q in range(n) if (row[q] or row[n + q]) and q not in ancilla_set]
            assert data_supp == [pq], (
                f"Row {pr}: expected data support [{pq}], got {data_supp}"
            )
            assert pauli_entry(row, pq, n) == "Z"

    def test_algebraic_invariant_holds_with_frozen(self):
        """H_reduced == row_map @ col_ops(H_initial) even with frozen ancillas."""
        from canonicalization import apply_H_column, apply_S_column, apply_CNOT_column
        from clique_shuffler import matmul_gf2

        n_data = 3
        H, n, ancilla_idx = self._ppm_matrix(["XZI", "XIZ"], n_data)
        cfg = GreedyCanonicalizationConfig(frozen_qubit_indices=frozenset(ancilla_idx))
        res = greedy_canonicalize_ppm_clique(H, n, cfg)

        assert res.success
        H_c = res.H_initial.copy()
        for op in res.clifford_ops:
            if op[0] == "H":    apply_H_column(H_c, op[1], n)
            elif op[0] == "S":  apply_S_column(H_c, op[1], n)
            elif op[0] == "CNOT": apply_CNOT_column(H_c, op[1], op[2], n)
        H_expected = matmul_gf2(res.row_map, H_c)
        assert np.all(H_expected == res.H_reduced)

    def test_single_generator_with_ancilla(self):
        """Single PPM M = X_0 Z_1 ⊗ Z_{a0}: ancilla must be untouched."""
        # n_data=2, ancilla={2}
        H, n, ancilla_idx = self._ppm_matrix(["XZ"], 2)
        cfg = GreedyCanonicalizationConfig(frozen_qubit_indices=frozenset(ancilla_idx))
        res = greedy_canonicalize_ppm_clique(H, n, cfg)

        assert res.success
        for op in res.clifford_ops:
            q = op[1]
            assert q not in set(ancilla_idx), f"Op {op} touches ancilla"

    def test_no_frozen_unchanged_behavior(self):
        """Without frozen_qubit_indices, algorithm behavior is unchanged."""
        n_data = 3
        H_arr = np.array([
            [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],
            [1, 0, 0, 0, 0,  0, 0, 1, 0, 1],
        ], dtype=np.uint8)
        n = 5
        res_default = greedy_canonicalize_ppm_clique(H_arr, n)
        res_empty = greedy_canonicalize_ppm_clique(
            H_arr, n, GreedyCanonicalizationConfig(frozen_qubit_indices=frozenset())
        )
        assert res_default.clifford_ops == res_empty.clifford_ops
        assert np.all(res_default.H_reduced == res_empty.H_reduced)

    def test_larger_clique_no_ancilla_ops(self):
        """4-generator clique on 4 data + 4 ancilla qubits: ancillas untouched.

        Uses {XX, ZZ} ⊗ {II, II} style pairwise-commuting generators so the
        algorithm has X entries to convert (requiring H gates on data qubits).
        """
        n_data = 4
        # XXII,ZZII commute (same support, products are even weight).
        # IIXX,IIZZ commute. Cross-pairs commute (disjoint support).
        labels = ["XXII", "ZZII", "IIXX", "IIZZ"]
        H, n, ancilla_idx = self._ppm_matrix(labels, n_data)
        cfg = GreedyCanonicalizationConfig(frozen_qubit_indices=frozenset(ancilla_idx))
        res = greedy_canonicalize_ppm_clique(H, n, cfg)

        assert res.success
        ancilla_set = set(ancilla_idx)
        for op in res.clifford_ops:
            touched = [op[1]] if op[0] in ("H", "S") else [op[1], op[2]]
            for q in touched:
                assert q not in ancilla_set, f"Op {op} touches ancilla {q}"

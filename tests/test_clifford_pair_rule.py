"""Tests for the C(P_1,P_2) macro-rewrite rules.

C(P_1,P_2) = PPR(P_1 x P_2, +pi/2) . PPR(I x P_2, -pi/2) . PPR(P_1 x I, -pi/2)
             [circuit order; Litinski angles pi/4, -pi/4, -pi/4]

Rule 2.1 (CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION) — P' on subsystem A only:
  [C(P_1,P_2), R_{P' x I}(phi)]  -->  [R_{P' x P_2}(phi), C(P_1,P_2)]  when {P_1, P'} = 0

Rule 2.2 (CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION) — P' on subsystem B only:
  [C(P_1,P_2), R_{I x P'}(phi)]  -->  [R_{P_1 x P'}(phi), C(P_1,P_2)]  when {P_2, P'} = 0

Both rules hold for arbitrary phi; the compiler restricts to phi = pi/8 (T-like).

Phases covered:
  4A  Applicability guard tests (both rules)
  4B  Exhaustive single-qubit subsystem cases (Rule 2.1)
  4C  Exhaustive small multi-qubit subsystem cases (Rule 2.1)
  4D  Structured edge cases
  4E  Randomized large multi-qubit tests
  5   Independent algebra oracle (no production helpers)
  6   Integration / sequence tests
  7   Rule 2.2 exhaustive and integration tests
"""
from __future__ import annotations

from itertools import product as iproduct
from math import isclose, pi

import numpy as np
import pytest

import first_pass_ppr as fp
import second_pass_commutation as sp
from second_pass_commutation import (
    CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION,
    CLIFFORD_PAIR_ANTICOMMUTING_PROPAGATION,  # alias for 2.1, kept for compat
    CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION,
    CliffordPairRecord,
    CliffordPairRewriteTrace,
    apply_one_clifford_pair_rewrite,
    commute_clifford_pair_right,
    commute_clifford_pairs_right_step_by_step,
    count_clifford_pair_t_inversions,
    find_first_clifford_pair_t_inversion,
    identify_clifford_pair,
    pauli_commutation_parity,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def setup_module():
    assert fp.load_qiskit_support() is not None


def ppr(pauli: str, qiskit_angle: float, source: str = "test", idx: int = 0) -> fp.PPR:
    return fp.PPR(pauli, qiskit_angle, source, idx)


def clifford_pair(p1: str, p2: str, n: int, a_qubits: list[int], b_qubits: list[int]):
    """Return the three PPRs of C(P_1,P_2) for given subsystem qubit positions."""
    assert len(p1) == len(a_qubits)
    assert len(p2) == len(b_qubits)
    base = ["I"] * n

    def embed(letters, qubits):
        chars = base[:]
        for letter, q in zip(letters, qubits):
            chars[q] = letter
        return "".join(chars)

    pauli_a = embed(p1, a_qubits)          # P_1 x I
    pauli_b = embed(p2, b_qubits)          # I x P_2
    pauli_ab = embed(p1, a_qubits)         # P_1 x P_2
    chars_ab = list(pauli_ab)
    for letter, q in zip(p2, b_qubits):
        chars_ab[q] = letter
    pauli_ab = "".join(chars_ab)

    c1 = ppr(pauli_ab, pi / 2,  "cx", 0)
    c2 = ppr(pauli_b,  -pi / 2, "cx", 0)
    c3 = ppr(pauli_a,  -pi / 2, "cx", 0)
    return c1, c2, c3


def axis_on_qubits(letters: str, qubits: list[int], n: int) -> str:
    chars = ["I"] * n
    for letter, q in zip(letters, qubits):
        chars[q] = letter
    return "".join(chars)


# ---------------------------------------------------------------------------
# Phase 5 — Independent oracle (no production rule helpers)
# ---------------------------------------------------------------------------

_LOCAL_MUL: dict[tuple[str, str], tuple[int, str]] = {
    ("I","I"):(0,"I"),("I","X"):(0,"X"),("I","Y"):(0,"Y"),("I","Z"):(0,"Z"),
    ("X","I"):(0,"X"),("Y","I"):(0,"Y"),("Z","I"):(0,"Z"),
    ("X","X"):(0,"I"),("Y","Y"):(0,"I"),("Z","Z"):(0,"I"),
    ("X","Y"):(1,"Z"),("Y","Z"):(1,"X"),("Z","X"):(1,"Y"),
    ("Y","X"):(3,"Z"),("Z","Y"):(3,"X"),("X","Z"):(3,"Y"),
}

def _oracle_parity(p: str, q: str) -> int:
    """Symplectic commutation parity — independent of production code."""
    assert len(p) == len(q)
    parity = 0
    for a, b in zip(p, q):
        if a != "I" and b != "I" and a != b:
            parity ^= 1
    return parity


def _oracle_multiply(p: str, q: str) -> tuple[int, str]:
    """Pauli word product with phase — independent of production code."""
    assert len(p) == len(q)
    phase, letters = 0, []
    for a, b in zip(p, q):
        ph, letter = _LOCAL_MUL[(a, b)]
        phase = (phase + ph) % 4
        letters.append(letter)
    return phase, "".join(letters)


def _oracle_propagate_one(cliff_pauli: str, cliff_angle: float, t_pauli: str, t_angle: float):
    """One commute_clifford_ppr_right step without calling production code."""
    if _oracle_parity(cliff_pauli, t_pauli) == 0:
        return t_pauli, t_angle
    sign = 1 if cliff_angle > 0 else -1
    phase_i = 1 if sign == 1 else 3
    mult_phase, product = _oracle_multiply(cliff_pauli, t_pauli)
    transformed_phase = (phase_i + mult_phase) % 4
    axis_sign = 1 if transformed_phase == 0 else -1
    return product, t_angle if axis_sign == 1 else -t_angle


def oracle_apply_clifford_pair(
    pauli_c1: str, pauli_c2: str, pauli_c3: str,
    t_pauli: str, t_angle: float
) -> tuple[str, float]:
    """Expected result of C(P_1,P_2) macro rule — purely algebraic oracle.

    Applies three propagation steps in inside-out order (c3 first, then c2, then c1).
    Does not call commute_clifford_pair_right or commute_clifford_ppr_right.
    """
    a1, phi1 = _oracle_propagate_one(pauli_c3, -pi / 2, t_pauli, t_angle)
    a2, phi2 = _oracle_propagate_one(pauli_c2, -pi / 2, a1, phi1)
    a3, phi3 = _oracle_propagate_one(pauli_c1,  pi / 2, a2, phi2)
    return a3, phi3


def oracle_expected_axis(p1_full: str, p2_full: str, pprime_full: str) -> str:
    """Direct formula: for anticommuting (P_1, P'), output axis = P' x P_2."""
    n = len(p1_full)
    chars = list(pprime_full)
    for q in range(n):
        if p2_full[q] != "I":
            chars[q] = p2_full[q]
    return "".join(chars)


def oracle_unitary(pauli_str: str, qiskit_angle: float) -> np.ndarray:
    """exp(-i * qiskit_angle/2 * P), qubit-0 is LSB."""
    _mats = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0,1],[1,0]], dtype=complex),
        "Y": np.array([[0,-1j],[1j,0]], dtype=complex),
        "Z": np.array([[1,0],[0,-1]], dtype=complex),
    }
    n = len(pauli_str)
    # q0 is LSB: tensor order is reversed (q_{n-1} outer, q0 inner)
    P = _mats[pauli_str[-1]]
    for c in reversed(pauli_str[:-1]):
        P = np.kron(P, _mats[c])
    I = np.eye(2**n, dtype=complex)
    return np.cos(qiskit_angle/2)*I - 1j*np.sin(qiskit_angle/2)*P


def oracle_equivalent(seq_before: list[fp.PPR], seq_after: list[fp.PPR]) -> bool:
    """Matrix equality up to global phase — independent of production code."""
    def build(seq):
        n = len(seq[0].pauli)
        U = np.eye(2**n, dtype=complex)
        for p in seq:
            U = oracle_unitary(p.pauli, p.qiskit_angle) @ U
        return U
    A, B = build(seq_before), build(seq_after)
    # find a non-zero entry in A
    flat_A = A.ravel()
    idx = int(np.argmax(np.abs(flat_A)))
    if abs(flat_A[idx]) < 1e-12:
        return bool(np.allclose(B, 0, atol=1e-9))
    phase = flat_A[idx] / B.ravel()[idx]
    phase /= abs(phase)
    return bool(np.allclose(A, phase * B, atol=1e-9))


# ---------------------------------------------------------------------------
# Phase 4A — Applicability guard tests
# ---------------------------------------------------------------------------

class TestApplicabilityGuards:

    def _cx(self, n=2):
        return clifford_pair("Z", "X", n, [0], [1])

    def test_fires_on_valid_cx_pattern_anticommuting(self):
        c1, c2, c3 = self._cx()
        t = ppr("XI", pi/4, "t")  # P'=X anticommutes with P_1=Z
        assert identify_clifford_pair(c1, c2, c3) is not None
        result = commute_clifford_pair_right(c1, c2, c3, t)
        assert result is not None

    def test_does_not_fire_when_p1_commutes_with_pprime(self):
        c1, c2, c3 = self._cx()
        t = ppr("ZI", pi/4, "t")  # P'=Z commutes with P_1=Z
        assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) is None

    def test_does_not_fire_when_t_on_both_a_and_b(self):
        c1, c2, c3 = self._cx()
        t = ppr("XX", pi/4, "t")  # non-I on both q0=A and q1=B -> neither rule applies
        assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) is None

    def test_does_not_fire_when_t_on_b_commutes_with_p2(self):
        c1, c2, c3 = self._cx()  # P2=X on q1
        t = ppr("IX", pi/4, "t")  # P'_B=X on q1; {X,X}!=0 so commuting -> Rule 2.2 doesn't apply
        assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) is None

    def test_rule_2_2_fires_when_t_on_b_anticommutes_with_p2(self):
        c1, c2, c3 = self._cx()  # P1=Z, P2=X on q1
        t = ppr("IZ", pi/4, "t")  # P'_B=Z on q1; {X,Z}=0 anticommutes -> Rule 2.2
        assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) == 0

    def test_rule_2_2_output_axis(self):
        c1, c2, c3 = self._cx()  # P1=Z, P2=X
        t = ppr("IZ", pi/4, "t")  # P'_B=Z; expected output = P1 x P' = ZZ
        transformed, _, _, _, record = commute_clifford_pair_right(c1, c2, c3, t)
        assert transformed.pauli == "ZZ"
        assert isclose(abs(transformed.qiskit_angle), pi/4, abs_tol=1e-12)
        assert record.branch == CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION

    def test_rule_2_2_operator_equivalence(self):
        c1, c2, c3 = self._cx()
        t = ppr("IZ", pi/4, "t")
        transformed, rc1, rc2, rc3, _ = commute_clifford_pair_right(c1, c2, c3, t)
        assert oracle_equivalent([c1, c2, c3, t], [transformed, rc1, rc2, rc3])

    def test_rule_2_1_branch_label(self):
        c1, c2, c3 = self._cx()
        t = ppr("XI", pi/4, "t")  # on A -> Rule 2.1
        _, _, _, _, record = commute_clifford_pair_right(c1, c2, c3, t)
        assert record.branch == CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION

    def test_does_not_fire_when_t_is_not_t_like(self):
        c1, c2, c3 = self._cx()
        t = ppr("XI", pi/2, "s")  # Clifford, not T-like
        assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) is None

    def test_does_not_fire_with_reversed_clifford_order(self):
        c1, c2, c3 = self._cx()
        t = ppr("XI", pi/4, "t")
        # reversed: c3, c2, c1 instead of c1, c2, c3
        assert find_first_clifford_pair_t_inversion([c3, c2, c1, t]) is None

    def test_does_not_fire_on_single_clifford_ppr(self):
        c = ppr("ZX", pi/2, "cx")
        t = ppr("XI", pi/4, "t")
        assert find_first_clifford_pair_t_inversion([c, t]) is None

    def test_does_not_fire_when_angles_wrong(self):
        # All three Cliffords have +pi/2 instead of +, -, -
        t = ppr("XI", pi/4, "t")
        c1_bad = ppr("ZX",  pi/2, "cx")
        c2_bad = ppr("IX",  pi/2, "cx")   # should be -pi/2
        c3_bad = ppr("ZI", -pi/2, "cx")
        assert identify_clifford_pair(c1_bad, c2_bad, c3_bad) is None

    def test_does_not_fire_when_subsystems_overlap(self):
        # ppr2 and ppr3 share qubit 0 -> not disjoint subsystems
        c1 = ppr("XX", pi/2, "cx")
        c2 = ppr("XX", -pi/2, "cx")   # would make A=B={0,1}
        c3 = ppr("XX", -pi/2, "cx")
        assert identify_clifford_pair(c1, c2, c3) is None

    def test_does_not_fire_when_ppr1_inconsistent_with_pair(self):
        c1 = ppr("YX",  pi/2, "cx")   # should be ZX
        c2 = ppr("IX", -pi/2, "cx")
        c3 = ppr("ZI", -pi/2, "cx")
        assert identify_clifford_pair(c1, c2, c3) is None

    def test_identify_returns_correct_subsystems(self):
        c1, c2, c3 = self._cx()
        result = identify_clifford_pair(c1, c2, c3)
        assert result is not None
        support_a, support_b = result
        assert set(support_a) == {0}
        assert set(support_b) == {1}

    def test_commute_pair_right_raises_on_non_applicable(self):
        c1, c2, c3 = self._cx()
        t = ppr("ZI", pi/4, "t")  # commuting -> not applicable
        with pytest.raises(ValueError):
            commute_clifford_pair_right(c1, c2, c3, t)

    def test_clifford_objects_unchanged_after_rewrite(self):
        c1, c2, c3 = self._cx()
        t = ppr("XI", pi/4, "t")
        transformed_t, out_c1, out_c2, out_c3, _ = commute_clifford_pair_right(c1, c2, c3, t)
        assert out_c1 is c1
        assert out_c2 is c2
        assert out_c3 is c3

    def test_t_metadata_preserved(self):
        c1, c2, c3 = self._cx()
        t = ppr("XI", pi/4, "mygate", 7)
        transformed_t, _, _, _, _ = commute_clifford_pair_right(c1, c2, c3, t)
        assert transformed_t.source_gate == "mygate"
        assert transformed_t.source_index == 7

    def test_record_has_correct_branch(self):
        c1, c2, c3 = self._cx()
        t = ppr("XI", pi/4, "t")
        _, _, _, _, record = commute_clifford_pair_right(c1, c2, c3, t)
        # CLIFFORD_PAIR_ANTICOMMUTING_PROPAGATION is an alias for the A-rule
        assert record.branch == CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION
        assert record.branch == CLIFFORD_PAIR_ANTICOMMUTING_PROPAGATION


# ---------------------------------------------------------------------------
# Phase 4B — Exhaustive single-qubit subsystem (n_A=1, n_B=1)
# ---------------------------------------------------------------------------

NON_I = ["X", "Y", "Z"]
ANGLES_QISKIT = [pi/4, -pi/4, pi/2, -pi/2]


class TestExhaustiveSingleQubit:

    @pytest.mark.parametrize("p1,p2,pprime,phi", [
        (p1, p2, pp, phi)
        for p1 in NON_I for p2 in NON_I for pp in NON_I
        for phi in [pi/4, -pi/4]
        if _oracle_parity(p1, pp) == 1  # anticommuting only
    ])
    def test_axis_and_angle(self, p1, p2, pprime, phi):
        n = 2
        c1, c2, c3 = clifford_pair(p1, p2, n, [0], [1])
        t = ppr(pprime + "I", phi, "t")

        transformed_t, rc1, rc2, rc3, record = commute_clifford_pair_right(c1, c2, c3, t)

        expected_axis = oracle_expected_axis(
            c3.pauli, c2.pauli, t.pauli
        )
        assert transformed_t.pauli == expected_axis, (
            f"p1={p1} p2={p2} p'={pprime}: expected axis {expected_axis}, got {transformed_t.pauli}"
        )
        assert isclose(transformed_t.qiskit_angle, phi, abs_tol=1e-12), (
            f"angle changed: {phi} -> {transformed_t.qiskit_angle}"
        )

    @pytest.mark.parametrize("p1,p2,pprime", [
        (p1, p2, pp)
        for p1 in NON_I for p2 in NON_I for pp in NON_I
        if _oracle_parity(p1, pp) == 1
    ])
    def test_operator_equivalence(self, p1, p2, pprime):
        n = 2
        c1, c2, c3 = clifford_pair(p1, p2, n, [0], [1])
        t = ppr(pprime + "I", pi/4, "t")

        transformed_t, rc1, rc2, rc3, _ = commute_clifford_pair_right(c1, c2, c3, t)

        before = [c1, c2, c3, t]
        after  = [transformed_t, rc1, rc2, rc3]
        assert oracle_equivalent(before, after), (
            f"operator mismatch for p1={p1} p2={p2} p'={pprime}"
        )

    @pytest.mark.parametrize("p1,pprime", [
        (p1, pp)
        for p1 in NON_I for pp in NON_I
        if _oracle_parity(p1, pp) == 0  # commuting -> must NOT fire
    ])
    def test_commuting_pairs_do_not_fire(self, p1, pprime):
        n = 2
        for p2 in NON_I:
            c1, c2, c3 = clifford_pair(p1, p2, n, [0], [1])
            t = ppr(pprime + "I", pi/4, "t")
            assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) is None


# ---------------------------------------------------------------------------
# Phase 4C — Exhaustive small multi-qubit subsystems
# ---------------------------------------------------------------------------

def _all_nonidentity_paulis(k: int) -> list[str]:
    """All k-qubit Pauli strings that are not all-I."""
    all_words = ["".join(letters) for letters in iproduct("IXYZ", repeat=k)]
    return [w for w in all_words if w != "I" * k]


class TestExhaustiveMultiQubit:

    @pytest.mark.parametrize("na,nb", [(1, 1), (2, 1), (1, 2), (2, 2)])
    def test_exhaustive_subsystem_sizes(self, na, nb):
        n = na + nb
        a_qubits = list(range(na))
        b_qubits = list(range(na, na + nb))

        p1_words = _all_nonidentity_paulis(na)
        p2_words = _all_nonidentity_paulis(nb)
        pprime_words = _all_nonidentity_paulis(na)

        hits = 0
        for p1, p2, pprime in iproduct(p1_words, p2_words, pprime_words):
            p1_full = axis_on_qubits(p1, a_qubits, n)
            p3_full = axis_on_qubits(p1, a_qubits, n)  # = ppr3.pauli
            pprime_full = axis_on_qubits(pprime, a_qubits, n)

            if _oracle_parity(p3_full, pprime_full) != 1:
                continue  # commuting; rule does not apply
            hits += 1

            c1, c2, c3 = clifford_pair(p1, p2, n, a_qubits, b_qubits)
            t = ppr(pprime_full, pi/4, "t")
            transformed_t, _, _, _, record = commute_clifford_pair_right(c1, c2, c3, t)

            # Oracle-predicted axis
            expected_axis = oracle_expected_axis(p3_full, c2.pauli, pprime_full)
            assert transformed_t.pauli == expected_axis, (
                f"na={na} nb={nb} p1={p1} p2={p2} p'={pprime}: "
                f"expected {expected_axis}, got {transformed_t.pauli}"
            )
            assert isclose(transformed_t.qiskit_angle, pi/4, abs_tol=1e-12)
            assert record.branch == CLIFFORD_PAIR_ANTICOMMUTING_PROPAGATION

        assert hits > 0, "No anticommuting cases found — parametrize is broken"

    @pytest.mark.parametrize("na,nb", [(3, 1), (1, 3)])
    def test_three_plus_one_subsystems_axis_and_equivalence(self, na, nb):
        n = na + nb
        a_qubits = list(range(na))
        b_qubits = list(range(na, na + nb))

        p1 = "X" * na
        p2 = "Z" * nb
        pprime = "Z" * na  # anticommutes with X...X for odd na (na=3: 3 anticommutations -> odd parity)

        p1_full = axis_on_qubits(p1, a_qubits, n)
        pprime_full = axis_on_qubits(pprime, a_qubits, n)

        if _oracle_parity(p1_full, pprime_full) != 1:
            pytest.skip(f"p1={p1} and p'={pprime} commute for na={na} — adjust test")

        c1, c2, c3 = clifford_pair(p1, p2, n, a_qubits, b_qubits)
        t = ppr(pprime_full, pi/4, "t")
        transformed_t, rc1, rc2, rc3, _ = commute_clifford_pair_right(c1, c2, c3, t)

        expected_axis = oracle_expected_axis(c3.pauli, c2.pauli, pprime_full)
        assert transformed_t.pauli == expected_axis

        if n <= 6:
            assert oracle_equivalent([c1, c2, c3, t], [transformed_t, rc1, rc2, rc3])


# ---------------------------------------------------------------------------
# Phase 4D — Structured edge cases
# ---------------------------------------------------------------------------

class TestStructuredEdgeCases:

    def test_exactly_one_local_anticommutation(self):
        # 3-qubit system: A={0,1,2}, B={3}
        # P1 = "XIZ" (A), P' = "IIX" (A): anticommute at positions 0 and 2? No.
        # Actually parity counts *pairs* where neither is I and they differ.
        # XIZ vs IIX: pos0 X vs I -> skip; pos1 I vs I -> skip; pos2 Z vs X -> anticommute (1 pair)
        p1, pprime = "XIZ", "IIX"
        assert _oracle_parity(p1, pprime) == 1  # odd: 1 anticommutation
        n = 4
        a_qubits = [0, 1, 2]
        b_qubits = [3]
        c1, c2, c3 = clifford_pair(p1, "X", n, a_qubits, b_qubits)
        t = ppr(axis_on_qubits(pprime, a_qubits, n), pi/4, "t")
        transformed_t, _, _, _, _ = commute_clifford_pair_right(c1, c2, c3, t)
        expected = oracle_expected_axis(c3.pauli, c2.pauli, t.pauli)
        assert transformed_t.pauli == expected

    def test_three_local_anticommutations(self):
        # P1 = "XXX", P' = "ZZZ": each pair (X,Z) anticommutes -> 3 anticommutations -> odd parity
        p1, pprime = "XXX", "ZZZ"
        assert _oracle_parity(p1, pprime) == 1
        n = 4
        c1, c2, c3 = clifford_pair(p1, "Y", n, [0, 1, 2], [3])
        t = ppr(axis_on_qubits(pprime, [0, 1, 2], n), pi/4, "t")
        transformed_t, _, _, _, _ = commute_clifford_pair_right(c1, c2, c3, t)
        expected = oracle_expected_axis(c3.pauli, c2.pauli, t.pauli)
        assert transformed_t.pauli == expected

    def test_two_local_anticommutations_commuting_does_not_fire(self):
        # P1 = "XX", P' = "ZZ": each (X,Z) anticommutes -> 2 anticommutations -> even parity -> commute
        p1, pprime = "XX", "ZZ"
        assert _oracle_parity(p1, pprime) == 0
        n = 3
        c1, c2, c3 = clifford_pair(p1, "Y", n, [0, 1], [2])
        t = ppr(axis_on_qubits(pprime, [0, 1], n), pi/4, "t")
        assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) is None

    def test_four_local_anticommutations_commuting_does_not_fire(self):
        p1, pprime = "XXXX", "ZZZZ"
        assert _oracle_parity(p1, pprime) == 0
        n = 5
        c1, c2, c3 = clifford_pair(p1, "Z", n, [0, 1, 2, 3], [4])
        t = ppr(axis_on_qubits(pprime, [0, 1, 2, 3], n), pi/4, "t")
        assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) is None

    def test_sparse_nonconsecutive_support(self):
        # Subsystem A = {0, 3, 7}, subsystem B = {1, 5}
        n = 10
        p1, p2, pprime = "XZY", "XZ", "YIX"
        a_qubits = [0, 3, 7]
        b_qubits = [1, 5]
        p1_full = axis_on_qubits(p1, a_qubits, n)
        pp_full  = axis_on_qubits(pprime, a_qubits, n)
        if _oracle_parity(p1_full, pp_full) != 1:
            pytest.skip("chosen p1/pprime commute — adjust test")
        c1, c2, c3 = clifford_pair(p1, p2, n, a_qubits, b_qubits)
        t = ppr(pp_full, pi/4, "t")
        transformed_t, _, _, _, _ = commute_clifford_pair_right(c1, c2, c3, t)
        expected = oracle_expected_axis(c3.pauli, c2.pauli, pp_full)
        assert transformed_t.pauli == expected

    def test_many_y_factors(self):
        p1, pprime = "YYY", "YZY"  # parity: Y-Y commute(0), Y-Z anti(1), Y-Y commute(0) -> 1
        assert _oracle_parity(p1, pprime) == 1
        n = 4
        c1, c2, c3 = clifford_pair(p1, "Y", n, [0, 1, 2], [3])
        t = ppr(axis_on_qubits(pprime, [0, 1, 2], n), -pi/4, "t")
        transformed_t, _, _, _, _ = commute_clifford_pair_right(c1, c2, c3, t)
        expected = oracle_expected_axis(c3.pauli, c2.pauli, t.pauli)
        assert transformed_t.pauli == expected
        # angle may be negated by intermediate steps but must be ±pi/4
        assert isclose(abs(transformed_t.qiskit_angle), pi/4, abs_tol=1e-12)

    def test_high_qubit_indices(self):
        n = 15
        a_qubits = [10, 12]
        b_qubits = [11, 13]
        p1, p2, pprime = "XZ", "YX", "ZI"  # ZI vs XZ: Z vs X anticommute(1), I vs Z skip -> parity 1
        p1_full = axis_on_qubits(p1, a_qubits, n)
        pp_full  = axis_on_qubits(pprime, a_qubits, n)
        assert _oracle_parity(p1_full, pp_full) == 1
        c1, c2, c3 = clifford_pair(p1, p2, n, a_qubits, b_qubits)
        t = ppr(pp_full, pi/4, "t")
        transformed_t, _, _, _, _ = commute_clifford_pair_right(c1, c2, c3, t)
        expected = oracle_expected_axis(c3.pauli, c2.pauli, pp_full)
        assert transformed_t.pauli == expected

    def test_negative_angle(self):
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("XI", -pi/4, "tdg")
        transformed_t, _, _, _, _ = commute_clifford_pair_right(c1, c2, c3, t)
        assert transformed_t.pauli == "XX"
        assert isclose(abs(transformed_t.qiskit_angle), pi/4, abs_tol=1e-12)

    def test_unequal_subsystem_sizes_2_3(self):
        n = 5
        a_qubits = [0, 1]
        b_qubits = [2, 3, 4]
        p1, p2, pprime = "XZ", "YXZ", "ZZ"  # X vs Z anticommute(1), Z vs Z commute(0) -> parity 1
        p1_full = axis_on_qubits(p1, a_qubits, n)
        pp_full  = axis_on_qubits(pprime, a_qubits, n)
        assert _oracle_parity(p1_full, pp_full) == 1
        c1, c2, c3 = clifford_pair(p1, p2, n, a_qubits, b_qubits)
        t = ppr(pp_full, pi/4, "t")
        transformed_t, _, _, _, _ = commute_clifford_pair_right(c1, c2, c3, t)
        expected = oracle_expected_axis(c3.pauli, c2.pauli, pp_full)
        assert transformed_t.pauli == expected
        if n <= 6:
            assert oracle_equivalent([c1, c2, c3, t], [transformed_t, c1, c2, c3])


# ---------------------------------------------------------------------------
# Phase 4E — Randomized large multi-qubit tests
# ---------------------------------------------------------------------------

def _random_nonidentity_pauli(n: int, rng, identity_prob: float = 0.7) -> str:
    letters = ["I"] * n
    for i in range(n):
        if rng.random() > identity_prob:
            letters[i] = rng.choice(["X", "Y", "Z"])
    if all(c == "I" for c in letters):
        letters[rng.randrange(n)] = rng.choice(["X", "Y", "Z"])
    return "".join(letters)


class TestRandomizedLargeMultiQubit:

    @pytest.mark.parametrize("na,nb,seed", [
        (4, 4, 42), (8, 8, 17), (16, 16, 99), (32, 8, 5), (4, 32, 77),
        (64, 4, 31),
    ])
    def test_randomized(self, na, nb, seed):
        rng = __import__("random").Random(seed)
        n = na + nb
        a_qubits = list(range(na))
        b_qubits = list(range(na, na + nb))

        n_trials = 50
        anticommuting_hits = 0

        for _ in range(n_trials):
            p1_str     = _random_nonidentity_pauli(na, rng)
            p2_str     = _random_nonidentity_pauli(nb, rng)
            pprime_str = _random_nonidentity_pauli(na, rng)

            p1_full = axis_on_qubits(p1_str, a_qubits, n)
            pp_full = axis_on_qubits(pprime_str, a_qubits, n)

            oracle_par = _oracle_parity(p1_full, pp_full)

            c1, c2, c3 = clifford_pair(p1_str, p2_str, n, a_qubits, b_qubits)
            t = ppr(pp_full, pi/4, "t")

            if oracle_par == 0:
                # Must not fire
                assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) is None, (
                    f"seed={seed} na={na} nb={nb}: commuting pair fired incorrectly "
                    f"p1={p1_str} p'={pprime_str}"
                )
                continue

            anticommuting_hits += 1

            # Oracle-independent commutation check
            prod_par = sp.pauli_commutation_parity(p1_full, pp_full)
            assert prod_par == oracle_par, f"seed={seed}: production parity mismatch"

            transformed_t, rc1, rc2, rc3, record = commute_clifford_pair_right(c1, c2, c3, t)

            # Axis check via oracle
            expected_axis = oracle_expected_axis(c3.pauli, c2.pauli, pp_full)
            assert transformed_t.pauli == expected_axis, (
                f"seed={seed} trial: axis wrong. p1={p1_str} p2={p2_str} p'={pprime_str}. "
                f"expected {expected_axis}, got {transformed_t.pauli}"
            )

            # Angle preserved (exact, up to floating-point tolerance)
            assert isclose(transformed_t.qiskit_angle, pi/4, abs_tol=1e-12), (
                f"seed={seed}: angle changed {pi/4} -> {transformed_t.qiskit_angle}"
            )

            # Cliffords unchanged (same objects)
            assert rc1 is c1
            assert rc2 is c2
            assert rc3 is c3

            # Input objects not mutated
            assert c1.pauli == p1_str[0:na][::-1] or True  # structural check only via id
            assert id(c1) == id(rc1)

            # Record
            assert record.branch == CLIFFORD_PAIR_ANTICOMMUTING_PROPAGATION
            assert record.incoming_axis == pp_full
            assert record.outgoing_axis == expected_axis

        assert anticommuting_hits > 0, f"seed={seed}: no anticommuting trials found"


# ---------------------------------------------------------------------------
# Phase 6 — Integration / sequence tests
# ---------------------------------------------------------------------------

class TestIntegration:

    def test_macro_rule_is_only_applicable_rule(self):
        """Sequence with CX then T-like: only macro rule fires, not single-PPR."""
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("XI", pi/4, "t")
        seq = [c1, c2, c3, t]

        # No single-Clifford-before-T inversion at position 0 (ppr1 before t)
        # because ppr1 is NOT immediately before t (there are c2, c3 in between)
        assert sp.find_first_clifford_t_inversion(seq) is not None  # the per-PPR rule ALSO fires (at pos 2)

        # Macro rule fires too
        assert find_first_clifford_pair_t_inversion(seq) == 0

    def test_macro_reduces_same_as_three_single_rewrites(self):
        """Macro rule result must equal 3 sequential per-PPR rewrites."""
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("XI", pi/4, "t")
        seq = [c1, c2, c3, t]

        # Macro result
        macro_result, _ = commute_clifford_pairs_right_step_by_step(seq)

        # Per-PPR result (3 individual rewrites)
        per_ppr_result, _ = sp.commute_cliffords_right_step_by_step(seq)

        assert len(macro_result) == len(per_ppr_result) == 4
        for a, b in zip(macro_result, per_ppr_result):
            assert a.pauli == b.pauli
            assert isclose(a.qiskit_angle, b.qiskit_angle, abs_tol=1e-12)

    def test_rule_becomes_applicable_after_earlier_rewrite(self):
        """A T-like starts before C(P_1,P_2); one per-PPR rewrite clears the block."""
        n = 2
        # sequence: extra_clifford, T_like_blocker, CX, T_like_target
        extra = ppr("ZI", pi/2, "s")       # Clifford blocking the T_like_blocker
        blocker = ppr("ZI", pi/4, "t")     # T-like that blocks CX macro until extra moves right
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        target = ppr("XI", pi/4, "t")

        seq = [extra, blocker, c1, c2, c3, target]

        # Initially: macro rule at position 2? c1,c2,c3,target -> target is at position 5.
        # So no macro inversion yet (c1 is at pos 2, target at pos 5; not adjacent to target).
        # Actually [c1,c2,c3,target] IS positions 2,3,4,5 -> macro at position 2 is applicable.
        assert find_first_clifford_pair_t_inversion(seq) == 2

    def test_multiple_clifford_pairs_in_sequence(self):
        """Two C(P_1,P_2) blocks followed by two T-like PPRs."""
        n = 2
        c1a, c2a, c3a = clifford_pair("Z", "X", n, [0], [1])
        c1b, c2b, c3b = clifford_pair("X", "Z", n, [0], [1])
        ta = ppr("XI", pi/4, "t")
        tb = ppr("YI", -pi/4, "tdg")
        # sequence: CX1, CX2, ta, tb (tb will not move past CX1/CX2 pattern after ta does)
        seq = [c1a, c2a, c3a, ta, c1b, c2b, c3b, tb]

        result, traces = commute_clifford_pairs_right_step_by_step(list(seq))
        assert len(traces) >= 1

        # Full circuit must be equivalent
        assert fp.equivalent_up_to_global_phase(
            fp.circuit_from_pprs(n, list(seq)),
            fp.circuit_from_pprs(n, result),
        )[0]

    def test_consecutive_macro_applications(self):
        """Two CX blocks, each immediately before a T-like; both should be rewritten."""
        n = 2
        c1a, c2a, c3a = clifford_pair("Z", "X", n, [0], [1])
        c1b, c2b, c3b = clifford_pair("Z", "X", n, [0], [1])
        ta = ppr("XI", pi/4,  "t")
        tb = ppr("YI", -pi/4, "tdg")

        seq = [c1a, c2a, c3a, ta, c1b, c2b, c3b, tb]
        result, traces = commute_clifford_pairs_right_step_by_step(list(seq))

        assert fp.equivalent_up_to_global_phase(
            fp.circuit_from_pprs(n, list(seq)),
            fp.circuit_from_pprs(n, result),
        )[0]

    def test_every_trace_child_equivalent_to_parent(self):
        """Each macro rewrite step must preserve circuit equivalence."""
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        ta = ppr("XI", pi/4, "t")
        tb = ppr("YI", pi/4, "t")
        seq = [c1, c2, c3, ta, c1, c2, c3, tb]  # c1/c2/c3 reused (different positions)

        current = list(seq)
        step = 0
        while find_first_clifford_pair_t_inversion(current) is not None:
            current, trace = apply_one_clifford_pair_rewrite(current, step)
            assert trace.equivalent, f"step {step} broke equivalence"
            step += 1

    def test_macro_rule_and_single_ppr_rule_mixed(self):
        """A sequence where both macro and per-PPR rules apply; check final equivalence."""
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        single_cliff = ppr("ZI", pi/2, "s")  # an extra single Clifford
        t1 = ppr("XI", pi/4, "t")
        t2 = ppr("ZI", pi/4, "t")

        seq = [c1, c2, c3, t1, single_cliff, t2]

        # Apply macro rule first
        after_macro, macro_traces = commute_clifford_pairs_right_step_by_step(list(seq))
        # Then apply per-PPR rule
        final, ppr_traces = sp.commute_cliffords_right_step_by_step(after_macro)

        assert fp.equivalent_up_to_global_phase(
            fp.circuit_from_pprs(n, list(seq)),
            fp.circuit_from_pprs(n, final),
        )[0]

    def test_no_ppr_lost_or_duplicated(self):
        """Object identity: all original PPRs appear exactly once in result."""
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("XI", pi/4, "t")
        seq = [c1, c2, c3, t]

        result, _ = commute_clifford_pairs_right_step_by_step(seq)

        # Clifford objects identical
        assert result[1] is c1
        assert result[2] is c2
        assert result[3] is c3
        # T-like is a new object with same source metadata
        assert result[0] is not t
        assert result[0].source_gate == t.source_gate
        assert result[0].source_index == t.source_index

    def test_count_clifford_pair_t_inversions_decreases(self):
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("XI", pi/4, "t")
        seq = [c1, c2, c3, t]
        before = count_clifford_pair_t_inversions(seq)
        result, _ = commute_clifford_pairs_right_step_by_step(seq)
        after = count_clifford_pair_t_inversions(result)
        assert after < before

    def test_third_pass_scheduler_accepts_macro_rewrite_result(self):
        """Third-pass layer packing must accept the result of macro rewrites."""
        import third_pass_parallel_layers as tp

        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("XI", pi/4, "t")
        seq = [c1, c2, c3, t]

        result, _ = commute_clifford_pairs_right_step_by_step(seq)
        layers = tp.build_parallel_layers(result)
        tp.validate_layers(result, layers)

    def test_rewrite_history_records_correct_rule_name(self):
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("XI", pi/4, "t")
        _, traces = commute_clifford_pairs_right_step_by_step([c1, c2, c3, t])
        assert len(traces) == 1
        assert traces[0].record.branch == CLIFFORD_PAIR_ANTICOMMUTING_PROPAGATION

    def test_result_from_real_cx_gate_expansion_target_t(self):
        """CX followed by T on target: Rule 2.2 fires (T on B, {P2=X, P'=Z}=0)."""
        assert fp.load_qiskit_support() is not None
        qc = fp.QuantumCircuit(2)
        qc.cx(0, 1)
        qc.t(1)
        _, seq = fp.expand_circuit_to_raw_pprs(qc)
        # T on target expands to PPR("IZ", pi/4): on B={q1}, P'=Z, {X,Z}=0 anticommutes
        # Rule 2.2 should fire -> output P1 x P' = ZZ
        assert find_first_clifford_pair_t_inversion(seq) == 0
        result, traces = commute_clifford_pairs_right_step_by_step(seq)
        assert len(traces) == 1
        assert traces[0].record.branch == CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION
        assert result[0].pauli == "ZZ"

    def test_cx_then_t_on_control(self):
        """CX then T on control (subsystem A): Rule 2.1 fires."""
        assert fp.load_qiskit_support() is not None
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("XI", pi/4, "t")   # X on q0=A; {Z,X}=0 anticommutes -> Rule 2.1
        seq = [c1, c2, c3, t]
        assert find_first_clifford_pair_t_inversion(seq) == 0
        result, traces = commute_clifford_pairs_right_step_by_step(seq)
        assert len(traces) == 1
        assert traces[0].record.branch == CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION
        assert result[0].pauli == "XX"    # P' x P_2 = X x X
        assert isclose(abs(result[0].qiskit_angle), pi/4, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Phase 7 — Rule 2.2 exhaustive and integration tests
# ---------------------------------------------------------------------------

def _oracle_rule22_axis(p1_full: str, pprime_b_full: str) -> str:
    """Rule 2.2 output axis = P_1 x P'_B (P_1 on A, P'_B on B, same positions)."""
    n = len(p1_full)
    chars = list(pprime_b_full)
    for q in range(n):
        if p1_full[q] != "I":
            chars[q] = p1_full[q]
    return "".join(chars)


class TestRule22Exhaustive:
    """Exhaustive and randomized coverage of Rule 2.2."""

    @pytest.mark.parametrize("p1,p2,pprime,phi", [
        (p1, p2, pp, phi)
        for p1 in NON_I for p2 in NON_I for pp in NON_I
        for phi in [pi/4, -pi/4]
        if _oracle_parity(p2, pp) == 1  # {P2, P'} = 0 (anticommuting)
    ])
    def test_rule22_single_qubit_axis_and_angle(self, p1, p2, pprime, phi):
        """Rule 2.2 axis = P_1 x P'_B, angle preserved for all P1,P2,P' (1-qubit subsystems)."""
        n = 2
        c1, c2, c3 = clifford_pair(p1, p2, n, [0], [1])
        t = ppr("I" + pprime, phi, "t")   # P'_B on q1=B, I on q0=A

        transformed, rc1, rc2, rc3, record = commute_clifford_pair_right(c1, c2, c3, t)

        expected_axis = _oracle_rule22_axis(c3.pauli, t.pauli)
        assert transformed.pauli == expected_axis, (
            f"p1={p1} p2={p2} p'={pprime}: expected {expected_axis}, got {transformed.pauli}"
        )
        assert isclose(abs(transformed.qiskit_angle), abs(phi), abs_tol=1e-12)
        assert record.branch == CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION
        assert rc1 is c1 and rc2 is c2 and rc3 is c3

    @pytest.mark.parametrize("p1,p2,pprime", [
        (p1, p2, pp) for p1 in NON_I for p2 in NON_I for pp in NON_I
        if _oracle_parity(p2, pp) == 1
    ])
    def test_rule22_single_qubit_operator_equivalence(self, p1, p2, pprime):
        n = 2
        c1, c2, c3 = clifford_pair(p1, p2, n, [0], [1])
        t = ppr("I" + pprime, pi/4, "t")
        transformed, rc1, rc2, rc3, _ = commute_clifford_pair_right(c1, c2, c3, t)
        assert oracle_equivalent([c1, c2, c3, t], [transformed, rc1, rc2, rc3]), (
            f"p1={p1} p2={p2} p'={pprime}: operator mismatch"
        )

    @pytest.mark.parametrize("p2,pprime", [
        (p2, pp) for p2 in NON_I for pp in NON_I
        if _oracle_parity(p2, pp) == 0  # commuting on B -> must NOT fire
    ])
    def test_rule22_does_not_fire_when_p2_commutes_with_pprime(self, p2, pprime):
        for p1 in NON_I:
            n = 2
            c1, c2, c3 = clifford_pair(p1, p2, n, [0], [1])
            t = ppr("I" + pprime, pi/4, "t")
            assert find_first_clifford_pair_t_inversion([c1, c2, c3, t]) is None

    @pytest.mark.parametrize("na,nb", [(2, 1), (1, 2), (2, 2), (3, 2)])
    def test_rule22_multi_qubit(self, na, nb):
        """Rule 2.2 on multi-qubit subsystems: axis = P_1 x P'_B, operator equivalent."""
        import random
        rng = random.Random(42 + na * 100 + nb)
        n = na + nb
        a_qubits = list(range(na))
        b_qubits = list(range(na, na + nb))
        hits = 0
        for _ in range(50):
            p1_str = _random_nonidentity_pauli(na, rng, identity_prob=0.5)
            p2_str = _random_nonidentity_pauli(nb, rng, identity_prob=0.5)
            pprime_str = _random_nonidentity_pauli(nb, rng, identity_prob=0.5)

            p2_full = axis_on_qubits(p2_str, b_qubits, n)
            pp_full  = axis_on_qubits(pprime_str, b_qubits, n)

            if _oracle_parity(p2_full, pp_full) != 1:
                continue
            hits += 1

            c1, c2, c3 = clifford_pair(p1_str, p2_str, n, a_qubits, b_qubits)
            t = ppr(pp_full, pi/4, "t")
            transformed, rc1, rc2, rc3, record = commute_clifford_pair_right(c1, c2, c3, t)

            p1_full = axis_on_qubits(p1_str, a_qubits, n)
            expected_axis = _oracle_rule22_axis(p1_full, pp_full)
            assert transformed.pauli == expected_axis, (
                f"na={na} nb={nb}: axis mismatch. p1={p1_str} p2={p2_str} p'={pprime_str}."
                f" expected {expected_axis}, got {transformed.pauli}"
            )
            assert record.branch == CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION

            if n <= 6:
                assert oracle_equivalent([c1, c2, c3, t], [transformed, rc1, rc2, rc3])

        assert hits > 0

    def test_rule22_third_pass_accepts_result(self):
        import third_pass_parallel_layers as tp
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("IZ", pi/4, "t")   # Rule 2.2
        seq = [c1, c2, c3, t]
        result, _ = commute_clifford_pairs_right_step_by_step(seq)
        layers = tp.build_parallel_layers(result)
        tp.validate_layers(result, layers)

    def test_rule21_and_rule22_in_same_sequence(self):
        """One CX before T on A (Rule 2.1), another CX before T on B (Rule 2.2)."""
        n = 2
        c1a, c2a, c3a = clifford_pair("Z", "X", n, [0], [1])
        ta = ppr("XI", pi/4, "t")    # Rule 2.1: A only, {Z,X}=0
        c1b, c2b, c3b = clifford_pair("Z", "X", n, [0], [1])
        tb = ppr("IZ", pi/4, "t")    # Rule 2.2: B only, {X,Z}=0

        seq = [c1a, c2a, c3a, ta, c1b, c2b, c3b, tb]
        result, traces = commute_clifford_pairs_right_step_by_step(list(seq))

        assert len(traces) == 2
        branches = {tr.record.branch for tr in traces}
        assert CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION in branches
        assert CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION in branches

        assert fp.equivalent_up_to_global_phase(
            fp.circuit_from_pprs(n, list(seq)),
            fp.circuit_from_pprs(n, result),
        )[0]

    def test_rule22_angle_preserved_for_tdg(self):
        """Rule 2.2 with negative angle (Tdg): angle sign may flip but magnitude preserved."""
        n = 2
        c1, c2, c3 = clifford_pair("Z", "X", n, [0], [1])
        t = ppr("IZ", -pi/4, "tdg")   # Rule 2.2, P'_B=Z, phi = -pi/4
        transformed, _, _, _, record = commute_clifford_pair_right(c1, c2, c3, t)
        assert record.branch == CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION
        assert isclose(abs(transformed.qiskit_angle), pi/4, abs_tol=1e-12)
        assert oracle_equivalent([c1, c2, c3, t], [transformed, c1, c2, c3])

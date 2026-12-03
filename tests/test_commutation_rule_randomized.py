from math import pi
import random

import first_pass_ppr as fp
import second_pass_commutation as sp


PHASE_FOR_I_TIMES_SIGN = {1: 1, -1: 3}


def assert_commutation_symmetry(p: str, q: str) -> None:
    assert sp.pauli_commutes(p, q) == sp.pauli_commutes(q, p)


def assert_multiplication_reversal(p: str, q: str) -> None:
    pq_phase, pq_label = sp._multiply_pauli_words_phase(p, q)
    qp_phase, qp_label = sp._multiply_pauli_words_phase(q, p)

    assert pq_label == qp_label
    if sp.pauli_commutes(p, q):
        assert pq_phase == qp_phase
    else:
        assert (pq_phase - qp_phase) % 4 == 2


def assert_support_containment(p: str, q: str, transformed: str) -> None:
    for p_letter, q_letter, transformed_letter in zip(p, q, transformed):
        if transformed_letter != "I":
            assert p_letter != "I" or q_letter != "I"


def assert_involutive_recovery(clifford: fp.PPR, right: fp.PPR, transformed_right: fp.PPR) -> None:
    inverse_clifford = fp.PPR(clifford.pauli, -clifford.qiskit_angle, clifford.source_gate, clifford.source_index)
    recovered_right, _, _ = sp.commute_clifford_ppr_right(inverse_clifford, transformed_right)
    assert recovered_right == right


def assert_rewrite_properties(clifford_pauli: str, right_pauli: str, sign: int, right_angle: float) -> None:
    clifford = fp.PPR(clifford_pauli, sign * pi / 2, "clifford", 0)
    right = fp.PPR(right_pauli, right_angle, "right", 1)

    transformed_right, moved_clifford, record = sp.commute_clifford_ppr_right(clifford, right)

    assert moved_clifford is clifford
    assert_commutation_symmetry(clifford_pauli, right_pauli)
    assert_multiplication_reversal(clifford_pauli, right_pauli)
    assert_support_containment(clifford_pauli, right_pauli, transformed_right.pauli)
    assert_involutive_recovery(clifford, right, transformed_right)

    if sp.pauli_commutes(clifford_pauli, right_pauli):
        assert transformed_right is right
        assert record.branch == sp.COMMUTING_SWAP
        assert record.pauli_product is None
        assert record.multiplication_phase is None
    else:
        multiplication_phase, product = sp._multiply_pauli_words_phase(clifford_pauli, right_pauli)
        transformed_phase = (PHASE_FOR_I_TIMES_SIGN[sign] + multiplication_phase) % 4
        expected_axis_sign = 1 if transformed_phase == 0 else -1

        assert transformed_phase in (0, 2)
        assert transformed_right.pauli == product
        assert record.branch == sp.ANTICOMMUTING_PROPAGATION
        assert record.pauli_product == product
        assert record.transformed_axis_sign == expected_axis_sign
        assert transformed_right.qiskit_angle == (right_angle if expected_axis_sign == 1 else -right_angle)


def test_structured_random_generators_return_requested_branch():
    rng = random.Random(20260612)
    for width in (10, 100, 1_000):
        commuting = sp.random_commuting_pair(width, rng=rng, identity_probability=0.92)
        anticommuting = sp.random_anticommuting_pair(width, rng=rng, identity_probability=0.92)

        assert sp.pauli_commutes(*commuting)
        assert not sp.pauli_commutes(*anticommuting)
        assert len(commuting[0]) == len(commuting[1]) == width
        assert len(anticommuting[0]) == len(anticommuting[1]) == width


def test_randomized_commuting_and_anticommuting_rewrite_properties():
    rng = random.Random(8675309)
    sizes = (10, 100, 1_000, 10_000)
    right_angles = (0.123, -0.417)

    for width in sizes:
        for _ in range(3):
            commuting_p, commuting_q = sp.random_commuting_pair(width, rng=rng, identity_probability=0.85)
            anticommuting_p, anticommuting_q = sp.random_anticommuting_pair(width, rng=rng, identity_probability=0.85)

            for sign in (1, -1):
                for right_angle in right_angles:
                    assert_rewrite_properties(commuting_p, commuting_q, sign, right_angle)
                    assert_rewrite_properties(anticommuting_p, anticommuting_q, sign, right_angle)

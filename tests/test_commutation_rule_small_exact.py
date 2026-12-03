from itertools import product
from math import pi

import numpy as np

import first_pass_ppr as fp
import second_pass_commutation as sp


RIGHT_ROTATION_ANGLES = [pi / 4, -pi / 4, pi / 2, -pi / 2, 0.123, -0.417]


def setup_module():
    assert fp.load_qiskit_support() is not None


def ppr(pauli: str, angle: float, source: str = "test") -> fp.PPR:
    return fp.PPR(pauli, angle, source, 0)


def assert_sequences_equivalent(before: list[fp.PPR], after: list[fp.PPR]) -> None:
    equivalent, phase = sp._sequence_equivalent(before, after, len(before[0].pauli))
    assert equivalent, f"not equivalent up to global phase; measured phase={phase}"


def all_pauli_words(width: int) -> list[str]:
    return ["".join(letters) for letters in product("IXYZ", repeat=width)]


def test_all_single_qubit_pairs_match_qiskit_operator_validation():
    for clifford_pauli, right_pauli, sign, right_angle in product("XYZ", "XYZ", (1, -1), RIGHT_ROTATION_ANGLES):
        clifford = ppr(clifford_pauli, sign * pi / 2, "clifford")
        right = ppr(right_pauli, right_angle, "right")

        transformed_right, moved_clifford, record = sp.commute_clifford_ppr_right(clifford, right)

        assert moved_clifford is clifford
        assert record.clifford_pauli == clifford_pauli
        assert record.clifford_angle == sign * pi / 2
        assert record.right_pauli_before == right_pauli
        assert record.right_angle_before == right_angle
        if sp.pauli_commutes(clifford_pauli, right_pauli):
            assert transformed_right is right
            assert record.branch == sp.COMMUTING_SWAP
            assert record.commute
        else:
            assert transformed_right is not right
            assert record.branch == sp.ANTICOMMUTING_PROPAGATION
            assert not record.commute
            assert record.pauli_product == transformed_right.pauli
            assert record.transformed_axis_sign in (1, -1)
        assert_sequences_equivalent([clifford, right], [transformed_right, moved_clifford])


def test_all_two_qubit_nonidentity_pairs_match_qiskit_operator_validation():
    words = [word for word in all_pauli_words(2) if word != "II"]
    for clifford_pauli, right_pauli, sign, right_angle in product(words, words, (1, -1), RIGHT_ROTATION_ANGLES):
        clifford = ppr(clifford_pauli, sign * pi / 2, "clifford")
        right = ppr(right_pauli, right_angle, "right")

        transformed_right, moved_clifford, _ = sp.commute_clifford_ppr_right(clifford, right)

        assert moved_clifford is clifford
        assert_sequences_equivalent([clifford, right], [transformed_right, moved_clifford])


def test_required_single_qubit_x_z_axis_signs_match_direct_matrix_conjugation():
    matrices = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }
    right = ppr("Z", 0.123, "right")

    for sign, expected_angle in ((1, 0.123), (-1, -0.123)):
        clifford = ppr("X", sign * pi / 2, "clifford")
        transformed_right, _, record = sp.commute_clifford_ppr_right(clifford, right)
        unitary = np.cos(pi / 4) * matrices["I"] - 1j * sign * np.sin(pi / 4) * matrices["X"]
        conjugated_axis = unitary.conj().T @ matrices["Z"] @ unitary

        assert transformed_right.pauli == "Y"
        assert transformed_right.qiskit_angle == expected_angle
        assert np.allclose(conjugated_axis, record.transformed_axis_sign * matrices[record.right_pauli_after])

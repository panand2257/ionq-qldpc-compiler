from math import pi

import first_pass_ppr as fp
import second_pass_commutation as sp


def word(num_qubits: int, factors: dict[int, str]) -> str:
    letters = ["I"] * num_qubits
    for index, letter in factors.items():
        letters[index] = letter
    return "".join(letters)


def assert_identity_outside(pauli: str, active_positions: set[int]) -> None:
    for index, letter in enumerate(pauli):
        if index not in active_positions:
            assert letter == "I"


def test_required_commuting_z0_z0_is_pure_swap():
    clifford = fp.PPR("Z", pi / 2, "clifford", 0)
    right = fp.PPR("Z", 0.123, "right", 1)

    transformed_right, moved_clifford, record = sp.commute_clifford_ppr_right(clifford, right)

    assert transformed_right is right
    assert moved_clifford is clifford
    assert record.branch == sp.COMMUTING_SWAP


def test_required_disjoint_commuting_10000_qubits_is_pure_swap():
    clifford = fp.PPR(word(10_000, {0: "X"}), pi / 2, "clifford", 0)
    right = fp.PPR(word(10_000, {9_999: "Z"}), -0.417, "right", 1)

    transformed_right, moved_clifford, record = sp.commute_clifford_ppr_right(clifford, right)

    assert transformed_right is right
    assert moved_clifford is clifford
    assert record.branch == sp.COMMUTING_SWAP


def test_required_even_local_anticommutations_commute_globally():
    clifford = fp.PPR("XZ", pi / 2, "clifford", 0)
    right = fp.PPR("ZX", pi / 4, "right", 1)

    transformed_right, _, record = sp.commute_clifford_ppr_right(clifford, right)

    assert transformed_right is right
    assert record.branch == sp.COMMUTING_SWAP


def test_required_odd_local_anticommutations_propagate():
    clifford = fp.PPR("XZ", pi / 2, "clifford", 0)
    right = fp.PPR("ZZ", pi / 4, "right", 1)

    transformed_right, _, record = sp.commute_clifford_ppr_right(clifford, right)

    assert transformed_right is not right
    assert record.branch == sp.ANTICOMMUTING_PROPAGATION
    assert transformed_right.pauli == "YI"


def test_large_sparse_anticommuting_100000_qubits():
    clifford_pauli = word(100_000, {5: "X", 200: "Z", 99_999: "Y"})
    right_pauli = word(100_000, {5: "Z", 200: "Z"})
    clifford = fp.PPR(clifford_pauli, pi / 2, "clifford", 0)
    right = fp.PPR(right_pauli, 0.123, "right", 1)

    transformed_right, moved_clifford, record = sp.commute_clifford_ppr_right(clifford, right)

    assert moved_clifford is clifford
    assert record.branch == sp.ANTICOMMUTING_PROPAGATION
    assert record.transformed_axis_sign == 1
    assert transformed_right.qiskit_angle == right.qiskit_angle
    assert transformed_right.pauli[5] == "Y"
    assert transformed_right.pauli[200] == "I"
    assert transformed_right.pauli[99_999] == "Y"
    assert_identity_outside(transformed_right.pauli, {5, 99_999})


def test_100000_qubit_sparse_weights_1_10_100():
    for weight in (1, 10, 100):
        positions = list(range(0, weight * 997, 997))
        clifford_pauli = word(100_000, {position: "X" for position in positions})
        right_pauli = word(100_000, {position: ("Z" if index == 0 else "X") for index, position in enumerate(positions)})
        clifford = fp.PPR(clifford_pauli, -pi / 2, "clifford", 0)
        right = fp.PPR(right_pauli, -0.417, "right", 1)

        transformed_right, _, record = sp.commute_clifford_ppr_right(clifford, right)

        assert record.branch == sp.ANTICOMMUTING_PROPAGATION
        assert not sp.pauli_commutes(clifford_pauli, right_pauli)
        assert set(index for index, letter in enumerate(transformed_right.pauli) if letter != "I").issubset(set(positions))


def test_embedded_local_pattern_has_no_qubit_count_dependence():
    for width in (2, 20, 2_000):
        clifford = fp.PPR(word(width, {0: "X", 1: "Z"}), pi / 2, "clifford", 0)
        right = fp.PPR(word(width, {0: "Z"}), 0.123, "right", 1)

        transformed_right, _, record = sp.commute_clifford_ppr_right(clifford, right)

        assert record.branch == sp.ANTICOMMUTING_PROPAGATION
        assert transformed_right.pauli[0] == "Y"
        assert transformed_right.pauli[1] == "Z"
        assert_identity_outside(transformed_right.pauli, {0, 1})

from math import pi

import first_pass_ppr as fp
import second_pass_commutation as sp


def setup_module():
    assert fp.load_qiskit_support() is not None


def ppr(pauli: str, angle: float, source: str) -> fp.PPR:
    return fp.PPR(pauli, angle, source, 0)


def assert_sequences_equivalent(before, after):
    equivalent, _ = sp._sequence_equivalent(before, after, len(before[0].pauli))
    assert equivalent


def test_commuting_single_qubit_pair_rewrites_by_swap_only():
    before = [ppr("Z", pi / 2, "s"), ppr("Z", pi / 4, "t")]
    after, trace = sp.apply_one_rewrite(before)

    assert [item.source_gate for item in after] == ["t", "s"]
    assert [item.pauli for item in after] == ["Z", "Z"]
    assert [item.qiskit_angle for item in after] == [pi / 4, pi / 2]
    assert trace.before_inversions - trace.after_inversions == 1
    assert trace.equivalent
    assert_sequences_equivalent(before, after)


def test_anticommuting_single_qubit_positive_clifford_angle():
    before = [ppr("Z", pi / 2, "s"), ppr("X", pi / 4, "t")]
    after, trace = sp.apply_one_rewrite(before)

    assert after[0] == fp.PPR("Y", -pi / 4, "t", 0)
    assert after[1] == before[0]
    assert trace.rule == "anticommuting -axis"
    assert trace.equivalent
    assert_sequences_equivalent(before, after)


def test_anticommuting_single_qubit_negative_clifford_angle():
    before = [ppr("Z", -pi / 2, "sdg"), ppr("X", pi / 4, "t")]
    after, trace = sp.apply_one_rewrite(before)

    assert after[0] == fp.PPR("Y", pi / 4, "t", 0)
    assert after[1] == before[0]
    assert trace.rule == "anticommuting +axis"
    assert trace.equivalent
    assert_sequences_equivalent(before, after)


def test_multi_qubit_anticommuting_pair():
    before = [ppr("ZX", pi / 2, "cx"), ppr("XI", pi / 4, "t")]
    after, trace = sp.apply_one_rewrite(before)

    assert after[0] == fp.PPR("YX", -pi / 4, "t", 0)
    assert after[1] == before[0]
    assert trace.equivalent
    assert_sequences_equivalent(before, after)


def test_procedural_pass_removes_inversions_step_by_step():
    original = fp.create_test_circuit()
    _, raw = fp.expand_circuit_to_raw_pprs(original)
    initial_inversions = sp.count_clifford_t_inversions(raw)
    final, traces = sp.commute_cliffords_right_step_by_step(raw)

    assert initial_inversions == 10
    assert len(traces) == initial_inversions
    assert sp.count_clifford_t_inversions(final) == 0
    assert sum(sp._is_t_like(ppr) for ppr in final) == sum(sp._is_t_like(ppr) for ppr in raw)
    for trace in traces:
        assert trace.before_inversions - trace.after_inversions == 1
        assert trace.equivalent

    t_positions = [index for index, item in enumerate(final) if sp._is_t_like(item)]
    clifford_positions = [index for index, item in enumerate(final) if sp._is_clifford_quarter_turn(item)]
    assert max(t_positions) < min(clifford_positions)
    assert_sequences_equivalent(raw, final)


def test_second_pass_does_not_mutate_first_pass_sequence_or_objects():
    _, raw = fp.expand_circuit_to_raw_pprs(fp.create_test_circuit())
    snapshot = list(raw)
    object_ids = [id(item) for item in raw]

    final, traces = sp.commute_cliffords_right_step_by_step(raw)

    assert raw == snapshot
    assert [id(item) for item in raw] == object_ids
    assert final is not raw
    assert traces

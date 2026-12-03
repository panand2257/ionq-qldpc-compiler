"""tests/test_critical_path_kahn_schedules.py

Tests for the K-schedule greedy Kahn extension in critical_path_dp.py.

Five tests:
  1. Backward compatibility — compute_asap_slots unchanged; K=1 ASAP-like matches it.
  2. Three-node example — one chain node + one independent node, K=5 → 2 unique schedules.
  3. More involved DAG — two independent chains plus two optional nodes, K=5 → 3 unique schedules.
  4. All generated schedules pass validate_min_depth_schedule.
  5. Empty input — no nodes, K=5 returns a single empty schedule.
"""
import pytest

import second_pass_commutation as _sp

from critical_path_dp import (
    compute_asap_slots,
    compute_asap_alap_windows,
    generate_k_deterministic_min_depth_schedules,
    validate_min_depth_schedule,
    compute_candidate_slots,
    greedy_parallel_slots,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _pauli_list(*strings):
    """Return a list of Pauli strings (convenience wrapper)."""
    return list(strings)


# ---------------------------------------------------------------------------
# Test 1 — backward compatibility
# ---------------------------------------------------------------------------

class TestBackwardCompat:
    """K=1 ASAP-like schedule must match compute_asap_slots exactly."""

    def test_chain_k1_matches_asap_slots(self):
        # T1="ZI" -> T2="XI" -> T3="YI" (3-element chain on qubit 0)
        # ZI anticommutes XI (Z,X on q0); XI anticommutes YI (X,Y on q0);
        # ZI anticommutes YI (Z,Y on q0).
        # So it's a 3-clique, not just a chain — but that's fine for backward compat.
        pauli = _pauli_list("ZI", "XI", "YI")

        old = compute_asap_slots(pauli)
        new = generate_k_deterministic_min_depth_schedules(pauli, K=1)

        assert len(new.schedules) == 1
        sched = new.schedules[0]
        assert sched.name == "asap_like"
        assert sched.makespan == old.M0
        assert sched.slots == old.slots

    def test_independent_node_k1_matches_asap_slots(self):
        # T1="ZI" -> T2="XI", T3="IZ" independent.
        # compute_asap_slots puts T1,T3 in slot 0; T2 in slot 1.
        pauli = _pauli_list("ZI", "XI", "IZ")

        old = compute_asap_slots(pauli)
        new = generate_k_deterministic_min_depth_schedules(pauli, K=1)

        sched = new.schedules[0]
        assert sched.slots == old.slots

    def test_compute_candidate_slots_k1_unchanged(self):
        pauli = _pauli_list("ZI", "XI", "IZ")
        old_slots = compute_asap_slots(pauli).slots
        cand = compute_candidate_slots(pauli, num_candidates=1)
        assert len(cand) == 1
        assert cand[0] == old_slots


# ---------------------------------------------------------------------------
# Test 2 — three-node example
# ---------------------------------------------------------------------------

class TestThreeNodeExample:
    """T1->T2 chain, T3 independent.  K=5 should yield exactly 2 unique schedules."""

    # T1="ZI" anticommutes T2="XI"; T3="IZ" commutes both.
    PAULI = _pauli_list("ZI", "XI", "IZ")

    def test_window_values(self):
        win = compute_asap_alap_windows(self.PAULI)
        assert win.M0 == 2
        assert win.asap == [0, 1, 0]
        assert win.alap == [0, 1, 1]
        # T1 is forced (alap=asap=0); T2 forced (alap=asap=1); T3 has slack.
        assert win.preds == {0: [], 1: [0], 2: []}
        assert win.succs == {0: [1], 1: [], 2: []}

    def test_k5_produces_two_unique_schedules(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=5)
        assert result.n_candidates == 5
        assert result.n_unique == 2

    def test_alap_like_schedule(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=5)
        alap_sched = next(s for s in result.schedules if s.name == "alap_like")
        # T1=slot0, T3=slot1 (deferred), T2=slot1
        assert alap_sched.assignment == [0, 1, 1]
        assert alap_sched.slots == {0: [0], 1: [1, 2]}

    def test_asap_like_schedule(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=5)
        asap_sched = next(s for s in result.schedules if s.name == "asap_like")
        # T1=slot0, T3=slot0 (promoted), T2=slot1
        assert asap_sched.assignment == [0, 1, 0]
        assert asap_sched.slots == {0: [0, 2], 1: [1]}

    def test_k2_produces_two_unique_schedules(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=2)
        assert result.n_unique == 2
        names = {s.name for s in result.schedules}
        assert "alap_like" in names
        assert "asap_like" in names

    def test_makespan_preserved(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=5)
        for sched in result.schedules:
            assert sched.makespan == 2


# ---------------------------------------------------------------------------
# Test 3 — more involved DAG
# ---------------------------------------------------------------------------

class TestMoreInvolvedDag:
    """T1->T2 (chain A), T3->T4 (chain B), T5 and T6 both independent.

    T1="ZII", T2="XII", T3="IZI", T4="IXI", T5="IIZ", T6="IIY"

    Edges: T1->T2 (ZII anticommutes XII on q0),
           T3->T4 (IZI anticommutes IXI on q1),
           T5 anticommutes T6 (IIZ anticommutes IIY on q2).

    Wait — IIZ and IIY: qubit 2: Z vs Y.
    Z=(x=0,z=1), Y=(x=1,z=1). parity = x_Z*z_Y ^ z_Z*x_Y = 0*1 ^ 1*1 = 1 -> anticommute.
    That creates T5->T6, so T6 is not fully independent.

    Use T5="IIZ", T6="IIZ" -- same string, commute. Or use T5="IIZ", T6="ZZI":
    IIZ vs ZZI: q0: I,Z commute; q1: I,Z commute; q2: Z,I commute. Commute. ✓
    ZZI vs ZII: q0: Z,Z commute; q1: Z,I commute; q2: I,I commute. Commute. ✓
    ZZI vs XII: q0: Z,X anticommute. Anticommutes! Creates T6->T2 if T6 comes before T2.
    Not what we want. Let me use T6="IIX":
    IIX vs ZII: commute (different qubits). ✓
    IIX vs XII: q0: I,X commute; q1: I,I commute; q2: X,I commute. Commute. ✓
    IIX vs IZI: commute. ✓
    IIX vs IXI: commute. ✓
    IIX vs IIZ: q2: X,Z anticommute. -> T5->T6 edge again!

    I need T5 and T6 both commuting with everything (T1..T4) AND commuting with each other.
    Use T5="IIIZ" and T6="IIIY" on 4 qubits... but that changes all string lengths.

    Simplest fix: use T5="ZII" — same as T1, so they commute (ZZ commutes). T6="ZII" same.
    Same-string nodes commute. ZII vs ZII: Z,Z commute; I,I; I,I. ✓
    ZII vs XII: q0 Z,X anticommute. T5->T2 edge!

    OK let me think differently. I want two optional nodes (asap=0, alap=1) with a
    forced chain T1->[T2 forced at slot 1], T3->[T4 forced at slot 1].
    The optional nodes must commute with T1,T2,T3,T4.

    If the optional nodes have support only on qubit 2 and use Z:
    T5="IIZ", T6="IIZ" — same string, commute with each other. ✓
    IIZ commutes ZII ✓, IIZ commutes XII ✓, IIZ commutes IZI ✓, IIZ commutes IXI ✓.
    But T5 and T6 are identical strings so they commute and both have asap=0, no edges.

    Let's just use T5="IIZ" and T6="IIZ" — but wait, duplicate Pauli strings are fine.
    Actually they need to be distinguishable by index. T5 at index 4, T6 at index 5.
    pauli_strings[4]="IIZ" and pauli_strings[5]="IIZ" commute. Both have asap=0, alap=1.
    Both are optional at slot 0. K=5 gives 3 distinct schedules.

    Let's verify the 3-schedule case with T5="IIZ", T6="IIZ".
    At slot 0: forced={T1(alap=0),T3(alap=0)}, optional={T5,T6}(alap=1,sorted by (1,4),(1,5)).
    alpha=0.0: n_opt=0. Assign T1,T3. Ready: T2,T4,T5,T6.
    slot 1: forced={T2,T4,T5,T6} (all alap=1). Assign all.
    assignment=[0,1,0,1,1,1].

    alpha=0.5: int(0.5*2)=1. Assign T1,T3,T5.
    slot 1: T2,T4,T6 forced. Assign.
    assignment=[0,1,0,1,0,1].

    alpha=1.0: int(1.0*2)=2. Assign T1,T3,T5,T6.
    slot 1: T2,T4.
    assignment=[0,1,0,1,0,0].

    3 unique schedules.
    """

    PAULI = _pauli_list("ZII", "XII", "IZI", "IXI", "IIZ", "IIZ")

    def test_window_values(self):
        win = compute_asap_alap_windows(self.PAULI)
        assert win.M0 == 2
        assert win.asap == [0, 1, 0, 1, 0, 0]
        assert win.alap == [0, 1, 0, 1, 1, 1]

    def test_k5_produces_three_unique_schedules(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=5)
        assert result.n_unique == 3

    def test_alap_schedule(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=5)
        alap = next(s for s in result.schedules if s.name == "alap_like")
        # T5, T6 both deferred to slot 1
        assert alap.assignment == [0, 1, 0, 1, 1, 1]

    def test_asap_schedule(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=5)
        asap = next(s for s in result.schedules if s.name == "asap_like")
        # T5, T6 both promoted to slot 0
        assert asap.assignment == [0, 1, 0, 1, 0, 0]

    def test_intermediate_schedule(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=5)
        # alpha=0.5: int(0.5*2)=1 optional promoted; T5 (index 4) comes first
        mid = next(s for s in result.schedules if s.name not in ("alap_like", "asap_like"))
        assert mid.assignment == [0, 1, 0, 1, 0, 1]

    def test_all_makespan_correct(self):
        result = generate_k_deterministic_min_depth_schedules(self.PAULI, K=5)
        for sched in result.schedules:
            assert sched.makespan == 2


# ---------------------------------------------------------------------------
# Test 4 — validate all generated schedules
# ---------------------------------------------------------------------------

class TestValidateAllSchedules:
    """validate_min_depth_schedule must pass for every schedule on several inputs."""

    @pytest.mark.parametrize("pauli, K", [
        (_pauli_list("ZI", "XI", "IZ"), 5),
        (_pauli_list("ZII", "XII", "IZI", "IXI", "IIZ", "IIZ"), 5),
        (_pauli_list("Z", "X", "Y"), 5),          # 3-clique, M0=3
        (_pauli_list("ZI", "XI"), 3),              # single-chain K=3
        (_pauli_list("ZI", "ZI", "ZI"), 5),        # all commute, M0=1
    ])
    def test_validate_passes(self, pauli, K):
        result = generate_k_deterministic_min_depth_schedules(pauli, K=K)
        win = result.window
        for sched in result.schedules:
            validate_min_depth_schedule(sched, win)  # must not raise

    def test_invalid_window_violation_raises(self):
        pauli = _pauli_list("ZI", "XI", "IZ")
        result = generate_k_deterministic_min_depth_schedules(pauli, K=1)
        sched = result.schedules[0]
        win = result.window
        # Corrupt one assignment to violate the window
        bad_assignment = list(sched.assignment)
        bad_assignment[1] = 0  # T2 must be in slot 1, placing it at 0 violates DAG
        bad_sched = type(sched)(
            assignment=bad_assignment,
            makespan=sched.makespan,
            alpha=sched.alpha,
            name=sched.name,
            slots=sched.slots,
        )
        with pytest.raises(ValueError):
            validate_min_depth_schedule(bad_sched, win)


# ---------------------------------------------------------------------------
# Test 5 — empty input
# ---------------------------------------------------------------------------

class TestEmptyInput:
    """Empty pauli_strings list: K=5 returns a single empty schedule."""

    def test_window_is_empty(self):
        win = compute_asap_alap_windows([])
        assert win.n == 0
        assert win.M0 == 0
        assert win.asap == []
        assert win.alap == []

    def test_generate_k5_empty(self):
        result = generate_k_deterministic_min_depth_schedules([], K=5)
        assert result.n_candidates == 5
        assert result.n_unique == 1  # all K alpha values produce the same empty schedule
        sched = result.schedules[0]
        assert sched.assignment == []
        assert sched.makespan == 0
        assert sched.slots == {}

    def test_validate_empty_schedule(self):
        result = generate_k_deterministic_min_depth_schedules([], K=5)
        validate_min_depth_schedule(result.schedules[0], result.window)  # must not raise

    def test_compute_candidate_slots_empty(self):
        cands = compute_candidate_slots([], num_candidates=3)
        assert len(cands) == 1
        assert cands[0] == {}


# ---------------------------------------------------------------------------
# Test 6 — greedy_parallel_slots
# ---------------------------------------------------------------------------

class TestGreedyParallelSlots:
    """Tests for the greedy left-to-right parallelizer baseline."""

    def test_empty_input(self):
        assert greedy_parallel_slots([]) == {}

    def test_all_commuting_in_one_slot(self):
        # "IZ", "ZI", "IZ" — all commute pairwise (disjoint or same axis)
        # IZ vs ZI: q0 I,Z commute; q1 Z,I commute. Commute.
        # IZ vs IZ: identical. Commute.
        # ZI vs IZ: same as above. Commute.
        result = greedy_parallel_slots(["IZ", "ZI", "IZ"])
        assert len(result) == 1
        assert set(result[0]) == {0, 1, 2}

    def test_all_anticommuting_chain(self):
        # "Z", "X", "Y" on 1 qubit — each pair anticommutes.
        # T0→slot0; T1 anticommutes T0→slot1; T2 anticommutes T1→slot2.
        result = greedy_parallel_slots(["Z", "X", "Y"])
        assert len(result) == 3
        assert result[0] == [0]
        assert result[1] == [1]
        assert result[2] == [2]

    def test_counterexample_greedy_exceeds_m0(self):
        # T0="ZI", T1="XI", T2="IZ", T3="IY"
        # Anticommutation: T0-T1 (ZX on q0), T2-T3 (ZY on q1). No others.
        # M0 = 2 (T0+T2 || T1+T3).
        # Greedy: T0→slot0; T1 anticommutes T0→slot1; T2 commutes T1→slot1;
        #         T3 anticommutes T2 in slot1→slot2. Makespan=3 > M0=2.
        result = greedy_parallel_slots(["ZI", "XI", "IZ", "IY"])
        assert max(result.keys()) + 1 == 3  # makespan = 3

    def test_no_anticommuting_pair_in_same_slot(self):
        import second_pass_commutation as sp

        def anticommutes(a, b):
            return not sp.pauli_commutes(a, b)

        pauli = ["ZI", "XI", "IZ", "IY", "ZZ", "XX"]
        result = greedy_parallel_slots(pauli)
        for slot_idx, indices in result.items():
            for ii in range(len(indices)):
                for jj in range(ii + 1, len(indices)):
                    pi = pauli[indices[ii]]
                    pj = pauli[indices[jj]]
                    assert not anticommutes(pi, pj), (
                        f"Slot {slot_idx}: {pi} and {pj} anticommute but share a slot"
                    )

    def test_sequence_ordering_respected(self):
        # If i < j and pauli[i] anticommutes pauli[j], then slot[i] < slot[j].
        import second_pass_commutation as sp

        pauli = ["ZI", "XI", "IZ", "IY", "ZZ", "XX"]
        result = greedy_parallel_slots(pauli)

        # Build reverse map: T-index → slot
        assignment = {}
        for slot_idx, indices in result.items():
            for idx in indices:
                assignment[idx] = slot_idx

        n = len(pauli)
        for i in range(n):
            for j in range(i + 1, n):
                if not sp.pauli_commutes(pauli[i], pauli[j]):
                    assert assignment[i] < assignment[j], (
                        f"T{i} (slot {assignment[i]}) should precede T{j} "
                        f"(slot {assignment[j]}) but doesn't"
                    )

    def test_all_indices_present_exactly_once(self):
        pauli = ["ZI", "XI", "IZ", "IY", "ZZ", "XX"]
        result = greedy_parallel_slots(pauli)
        all_indices = [idx for indices in result.values() for idx in indices]
        assert sorted(all_indices) == list(range(len(pauli)))

    def test_slot_keys_are_contiguous(self):
        pauli = ["Z", "X", "Y"]
        result = greedy_parallel_slots(pauli)
        assert sorted(result.keys()) == list(range(len(result)))

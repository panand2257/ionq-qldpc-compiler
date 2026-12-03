from __future__ import annotations

from dataclasses import dataclass
from math import isclose, pi
from typing import Sequence

import first_pass_ppr as fp


T_LIKE = "T-like non-Clifford PPR"
CLIFFORD_QUARTER = "Clifford quarter-turn PPR"
COMMUTING_SWAP = "COMMUTING_SWAP"
ANTICOMMUTING_PROPAGATION = "ANTICOMMUTING_PROPAGATION"
CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION = "CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION"
CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION = "CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION"
# Backward-compat alias: Rule 2.1 was previously the only pair rule.
CLIFFORD_PAIR_ANTICOMMUTING_PROPAGATION = CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION

_VALID_PAULI_LETTERS = frozenset({"I", "X", "Y", "Z"})
_PHASE_TO_COMPLEX = {
    0: 1,
    1: 1j,
    2: -1,
    3: -1j,
}
_PHASE_TO_TEXT = {
    0: "+1",
    1: "+i",
    2: "-1",
    3: "-i",
}
_LOCAL_MULTIPLICATION: dict[tuple[str, str], tuple[int, str]] = {
    ("I", "I"): (0, "I"),
    ("I", "X"): (0, "X"),
    ("I", "Y"): (0, "Y"),
    ("I", "Z"): (0, "Z"),
    ("X", "I"): (0, "X"),
    ("Y", "I"): (0, "Y"),
    ("Z", "I"): (0, "Z"),
    ("X", "X"): (0, "I"),
    ("Y", "Y"): (0, "I"),
    ("Z", "Z"): (0, "I"),
    ("X", "Y"): (1, "Z"),
    ("Y", "Z"): (1, "X"),
    ("Z", "X"): (1, "Y"),
    ("Y", "X"): (3, "Z"),
    ("Z", "Y"): (3, "X"),
    ("X", "Z"): (3, "Y"),
}


@dataclass(frozen=True)
class RewriteTrace:
    step: int
    position: int
    before_pair: tuple[fp.PPR, fp.PPR]
    after_pair: tuple[fp.PPR, fp.PPR]
    before_inversions: int
    after_inversions: int
    before_metrics: dict[str, float | int]
    after_metrics: dict[str, float | int]
    equivalent: bool
    global_phase: float
    rule: str
    commutation: CommutationRecord


@dataclass(frozen=True)
class CommutationRecord:
    branch: str
    clifford_pauli: str
    clifford_angle: float
    right_pauli_before: str
    right_angle_before: float
    commute: bool
    pauli_product: str | None
    multiplication_phase: str | None
    transformed_axis_sign: int
    right_pauli_after: str
    right_angle_after: float


def _is_t_like(ppr: fp.PPR) -> bool:
    return fp.angle_classification(ppr.qiskit_angle) == T_LIKE


def _is_clifford_quarter_turn(ppr: fp.PPR) -> bool:
    return fp.angle_classification(ppr.qiskit_angle) == CLIFFORD_QUARTER


def _validate_pauli_word(pauli: str) -> None:
    invalid = set(pauli) - _VALID_PAULI_LETTERS
    if invalid:
        raise ValueError(f"Invalid Pauli letter(s) {sorted(invalid)!r} in {pauli!r}.")


def _validate_same_width_paulis(p: str, q: str) -> None:
    if len(p) != len(q):
        raise ValueError("Pauli labels must have the same width.")
    _validate_pauli_word(p)
    _validate_pauli_word(q)


def pauli_commutation_parity(p: str, q: str) -> int:
    _validate_same_width_paulis(p, q)
    parity = 0
    for left, right in zip(p, q):
        if left != "I" and right != "I" and left != right:
            parity ^= 1
    return parity


def pauli_commutes(p: str, q: str) -> bool:
    return pauli_commutation_parity(p, q) == 0


def _multiply_pauli_words_phase(p: str, q: str) -> tuple[int, str]:
    _validate_same_width_paulis(p, q)
    phase = 0
    letters: list[str] = []
    for left, right in zip(p, q):
        local_phase, letter = _LOCAL_MULTIPLICATION[(left, right)]
        phase = (phase + local_phase) % 4
        letters.append(letter)
    return phase, "".join(letters)


def multiply_pauli_words(p: str, q: str) -> tuple[complex, str]:
    phase, product = _multiply_pauli_words_phase(p, q)
    return _PHASE_TO_COMPLEX[phase], product


def multiply_paulis(p: str, q: str) -> tuple[complex, str]:
    return multiply_pauli_words(p, q)


def random_pauli_word(
    num_qubits: int,
    *,
    rng,
    identity_probability: float = 0.7,
    require_nonidentity: bool = True,
) -> str:
    if num_qubits <= 0:
        raise ValueError("num_qubits must be positive.")
    if not 0 <= identity_probability <= 1:
        raise ValueError("identity_probability must be between 0 and 1.")

    letters = ["I"] * num_qubits
    for index in range(num_qubits):
        if rng.random() >= identity_probability:
            letters[index] = rng.choice(("X", "Y", "Z"))

    if require_nonidentity and all(letter == "I" for letter in letters):
        letters[rng.randrange(num_qubits)] = rng.choice(("X", "Y", "Z"))
    return "".join(letters)


def _toggle_local_commutation(p_letter: str, q_letter: str, *, rng) -> str:
    if p_letter == "I":
        raise ValueError("Cannot toggle local commutation against identity.")
    if q_letter != "I" and q_letter != p_letter:
        return p_letter
    return rng.choice(tuple(letter for letter in ("X", "Y", "Z") if letter != p_letter))


def _random_pair_with_commutation_parity(
    num_qubits: int,
    *,
    rng,
    parity: int,
    identity_probability: float = 0.7,
) -> tuple[str, str]:
    p = random_pauli_word(
        num_qubits,
        rng=rng,
        identity_probability=identity_probability,
        require_nonidentity=True,
    )
    q = random_pauli_word(
        num_qubits,
        rng=rng,
        identity_probability=identity_probability,
        require_nonidentity=True,
    )
    if pauli_commutation_parity(p, q) != parity:
        p_support = [index for index, letter in enumerate(p) if letter != "I"]
        index = rng.choice(p_support)
        q_letters = list(q)
        q_letters[index] = _toggle_local_commutation(p[index], q_letters[index], rng=rng)
        q = "".join(q_letters)
    assert pauli_commutation_parity(p, q) == parity
    return p, q


def random_commuting_pair(
    num_qubits: int,
    *,
    rng,
    identity_probability: float = 0.7,
) -> tuple[str, str]:
    return _random_pair_with_commutation_parity(
        num_qubits,
        rng=rng,
        parity=0,
        identity_probability=identity_probability,
    )


def random_anticommuting_pair(
    num_qubits: int,
    *,
    rng,
    identity_probability: float = 0.7,
) -> tuple[str, str]:
    return _random_pair_with_commutation_parity(
        num_qubits,
        rng=rng,
        parity=1,
        identity_probability=identity_probability,
    )


def count_clifford_t_inversions(sequence: Sequence[fp.PPR]) -> int:
    inversions = 0
    t_seen_to_right = 0
    for ppr in reversed(sequence):
        if _is_t_like(ppr):
            t_seen_to_right += 1
        elif _is_clifford_quarter_turn(ppr):
            inversions += t_seen_to_right
    return inversions


def find_first_clifford_t_inversion(sequence: Sequence[fp.PPR]) -> int | None:
    for index in range(len(sequence) - 1):
        if _is_clifford_quarter_turn(sequence[index]) and _is_t_like(sequence[index + 1]):
            return index
    return None


def sequence_metrics(sequence: Sequence[fp.PPR]) -> dict[str, float | int]:
    weights = [fp.pauli_weight(ppr.pauli) for ppr in sequence]
    t_like = sum(_is_t_like(ppr) for ppr in sequence)
    clifford = sum(_is_clifford_quarter_turn(ppr) for ppr in sequence)
    return {
        "ppr_count": len(sequence),
        "t_like_count": t_like,
        "clifford_quarter_turn_count": clifford,
        "max_pauli_weight": max(weights, default=0),
        "mean_pauli_weight": sum(weights) / len(weights) if weights else 0.0,
        "clifford_t_inversions": count_clifford_t_inversions(sequence),
    }


def _quarter_turn_sign(angle: float) -> int:
    reduced = ((angle + pi) % (2 * pi)) - pi
    if isclose(reduced, pi / 2, abs_tol=1e-10):
        return 1
    if isclose(reduced, -pi / 2, abs_tol=1e-10):
        return -1
    raise ValueError(f"Expected a signed Clifford quarter-turn angle, got {angle!r}.")


def _phase_for_i_times_sign(sign: int) -> int:
    if sign == 1:
        return 1
    if sign == -1:
        return 3
    raise ValueError(f"Expected sign +1 or -1, got {sign!r}.")


def _legacy_rule_label(record: CommutationRecord) -> str:
    if record.branch == COMMUTING_SWAP:
        return "commuting"
    axis = "+axis" if record.transformed_axis_sign == 1 else "-axis"
    return f"anticommuting {axis}"


def _new_ppr_like(ppr: fp.PPR, pauli: str, angle: float) -> fp.PPR:
    return ppr.__class__(pauli, angle, ppr.source_gate, ppr.source_index)


def commute_clifford_ppr_right(
    clifford_ppr: fp.PPR,
    right_ppr: fp.PPR,
) -> tuple[fp.PPR, fp.PPR, CommutationRecord]:
    """Rewrite [clifford_ppr, right_ppr] as [transformed_right_ppr, clifford_ppr]."""
    if not _is_clifford_quarter_turn(clifford_ppr):
        raise ValueError(f"Left PPR must be a Clifford quarter-turn, got {clifford_ppr!r}.")

    _validate_same_width_paulis(clifford_ppr.pauli, right_ppr.pauli)
    commute = pauli_commutes(clifford_ppr.pauli, right_ppr.pauli)
    if commute:
        record = CommutationRecord(
            branch=COMMUTING_SWAP,
            clifford_pauli=clifford_ppr.pauli,
            clifford_angle=clifford_ppr.qiskit_angle,
            right_pauli_before=right_ppr.pauli,
            right_angle_before=right_ppr.qiskit_angle,
            commute=True,
            pauli_product=None,
            multiplication_phase=None,
            transformed_axis_sign=1,
            right_pauli_after=right_ppr.pauli,
            right_angle_after=right_ppr.qiskit_angle,
        )
        return right_ppr, clifford_ppr, record

    clifford_sign = _quarter_turn_sign(clifford_ppr.qiskit_angle)
    multiplication_phase, product = _multiply_pauli_words_phase(clifford_ppr.pauli, right_ppr.pauli)
    transformed_phase = (_phase_for_i_times_sign(clifford_sign) + multiplication_phase) % 4
    if transformed_phase not in (0, 2):
        raise AssertionError(
            "Anticommuting Clifford propagation should produce a real Hermitian axis "
            f"phase, got {_PHASE_TO_TEXT[transformed_phase]} for {clifford_ppr.pauli!r}, {right_ppr.pauli!r}."
        )

    transformed_axis_sign = 1 if transformed_phase == 0 else -1
    transformed_angle = right_ppr.qiskit_angle if transformed_axis_sign == 1 else -right_ppr.qiskit_angle
    transformed_right = _new_ppr_like(right_ppr, product, transformed_angle)
    record = CommutationRecord(
        branch=ANTICOMMUTING_PROPAGATION,
        clifford_pauli=clifford_ppr.pauli,
        clifford_angle=clifford_ppr.qiskit_angle,
        right_pauli_before=right_ppr.pauli,
        right_angle_before=right_ppr.qiskit_angle,
        commute=False,
        pauli_product=product,
        multiplication_phase=_PHASE_TO_TEXT[multiplication_phase],
        transformed_axis_sign=transformed_axis_sign,
        right_pauli_after=transformed_right.pauli,
        right_angle_after=transformed_right.qiskit_angle,
    )
    return transformed_right, clifford_ppr, record


def _transform_t_like_under_clifford(clifford: fp.PPR, t_like: fp.PPR) -> tuple[fp.PPR, str]:
    # Existing first-pass convention discovered from first_pass_ppr.py:
    # - labels are logical q0,q1,... dense words such as ZI or ZX;
    # - executable angles are Qiskit half-angle values;
    # - negative Pauli signs are represented by negating qiskit_angle;
    # - global phase is not stored in PPR records.
    transformed, _, record = commute_clifford_ppr_right(clifford, t_like)
    return transformed, _legacy_rule_label(record)


def _infer_num_qubits(sequence: Sequence[fp.PPR]) -> int:
    if not sequence:
        raise ValueError("Cannot infer qubit count from an empty PPR sequence.")
    return len(sequence[0].pauli)


def _sequence_equivalent(before: Sequence[fp.PPR], after: Sequence[fp.PPR], num_qubits: int) -> tuple[bool, float]:
    before_circuit = fp.circuit_from_pprs(num_qubits, list(before))
    after_circuit = fp.circuit_from_pprs(num_qubits, list(after))
    return fp.equivalent_up_to_global_phase(before_circuit, after_circuit)


def apply_one_rewrite(sequence: Sequence[fp.PPR], step: int = 0, *, verify: bool = True) -> tuple[list[fp.PPR], RewriteTrace]:
    position = find_first_clifford_t_inversion(sequence)
    if position is None:
        raise ValueError("No adjacent Clifford-before-T inversion is available to rewrite.")

    current = list(sequence)
    clifford = current[position]
    t_like = current[position + 1]
    before_inversions = count_clifford_t_inversions(current)
    before_metrics = sequence_metrics(current)
    transformed_t, moved_clifford, commutation = commute_clifford_ppr_right(clifford, t_like)
    rule = _legacy_rule_label(commutation)
    assert moved_clifford is clifford
    rewritten = current[:position] + [transformed_t, clifford] + current[position + 2 :]
    after_inversions = count_clifford_t_inversions(rewritten)
    if verify:
        equivalent, global_phase = _sequence_equivalent(current, rewritten, _infer_num_qubits(current))
        assert equivalent
    else:
        equivalent, global_phase = True, 0.0
    assert after_inversions == before_inversions - 1
    trace = RewriteTrace(
        step=step,
        position=position,
        before_pair=(clifford, t_like),
        after_pair=(transformed_t, clifford),
        before_inversions=before_inversions,
        after_inversions=after_inversions,
        before_metrics=before_metrics,
        after_metrics=sequence_metrics(rewritten),
        equivalent=equivalent,
        global_phase=global_phase,
        rule=rule,
        commutation=commutation,
    )
    return rewritten, trace


def commute_cliffords_right_step_by_step(sequence: Sequence[fp.PPR], *, max_steps: int = 10_000, verify: bool = True) -> tuple[list[fp.PPR], list[RewriteTrace]]:
    initial_sequence = list(sequence)
    current_sequence = list(initial_sequence)
    traces: list[RewriteTrace] = []
    while find_first_clifford_t_inversion(current_sequence) is not None:
        if len(traces) >= max_steps:
            raise RuntimeError(f"Exceeded max_steps={max_steps}.")
        current_sequence, trace = apply_one_rewrite(current_sequence, len(traces), verify=verify)
        traces.append(trace)
    return current_sequence, traces


@dataclass(frozen=True)
class CliffordPairRecord:
    """Record of a single C(P_1,P_2) macro-rewrite step.

    C(P_1,P_2) = R_{P_1 x P_2}(+pi/4) . R_{I x P_2}(-pi/4) . R_{P_1 x I}(-pi/4)
    (Litinski angles; qiskit_angle = 2 * Litinski angle).

    Two sub-rules, both valid for arbitrary phi:

    Rule 2.1 (CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION):
      [C(P_1,P_2), R_{P' x I}(phi)] --> [R_{P' x P_2}(phi), C(P_1,P_2)]
      fires when {P_1, P'} = 0 (right PPR is I on subsystem B).

    Rule 2.2 (CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION):
      [C(P_1,P_2), R_{I x P'}(phi)] --> [R_{P_1 x P'}(phi), C(P_1,P_2)]
      fires when {P_2, P'} = 0 (right PPR is I on subsystem A).
    """
    branch: str
    subsystem_a: tuple[int, ...]
    subsystem_b: tuple[int, ...]
    incoming_axis: str
    incoming_angle: float
    outgoing_axis: str
    outgoing_angle: float
    step_records: tuple[CommutationRecord, CommutationRecord, CommutationRecord]


@dataclass(frozen=True)
class CliffordPairRewriteTrace:
    """Trace of one C(P_1,P_2) macro-rewrite applied to a sequence."""
    step: int
    position: int
    before_quad: tuple[fp.PPR, fp.PPR, fp.PPR, fp.PPR]
    after_quad: tuple[fp.PPR, fp.PPR, fp.PPR, fp.PPR]
    before_pair_inversions: int
    after_pair_inversions: int
    before_metrics: dict
    after_metrics: dict
    equivalent: bool
    global_phase: float
    record: CliffordPairRecord


def identify_clifford_pair(
    ppr1: fp.PPR,
    ppr2: fp.PPR,
    ppr3: fp.PPR,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Check whether [ppr1, ppr2, ppr3] forms C(P_1, P_2) in circuit order.

    C(P_1,P_2) = PPR(P_1 x P_2, +pi/2)  PPR(I x P_2, -pi/2)  PPR(P_1 x I, -pi/2).

    Returns (subsystem_a, subsystem_b) on success, None otherwise.
    subsystem_a = sorted qubit indices where P_1 acts (= support of ppr3).
    subsystem_b = sorted qubit indices where P_2 acts (= support of ppr2).
    """
    n = len(ppr1.pauli)
    if len(ppr2.pauli) != n or len(ppr3.pauli) != n:
        return None
    if not isclose(ppr1.qiskit_angle, pi / 2, abs_tol=1e-10):
        return None
    if not isclose(ppr2.qiskit_angle, -pi / 2, abs_tol=1e-10):
        return None
    if not isclose(ppr3.qiskit_angle, -pi / 2, abs_tol=1e-10):
        return None

    support_b = tuple(q for q in range(n) if ppr2.pauli[q] != "I")
    support_a = tuple(q for q in range(n) if ppr3.pauli[q] != "I")

    if not support_a or not support_b:
        return None
    if set(support_a) & set(support_b):
        return None

    set_a, set_b = set(support_a), set(support_b)
    for q in range(n):
        if q in set_a:
            if ppr2.pauli[q] != "I" or ppr1.pauli[q] != ppr3.pauli[q]:
                return None
        elif q in set_b:
            if ppr3.pauli[q] != "I" or ppr1.pauli[q] != ppr2.pauli[q]:
                return None
        else:
            if ppr1.pauli[q] != "I":
                return None

    return support_a, support_b


def _clifford_pair_applicable(
    ppr1: fp.PPR,
    ppr2: fp.PPR,
    ppr3: fp.PPR,
    right_ppr: fp.PPR,
) -> tuple[tuple[int, ...], tuple[int, ...], str] | None:
    """Return (subsystem_a, subsystem_b, branch) if a macro rule applies, else None.

    No restriction on right_ppr.qiskit_angle: both rules hold for arbitrary phi.
    The T-like guard for scheduling purposes lives in the callers that need it.

    Rule 2.1 (CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION):
      right_ppr has I on all support_b qubits; {P_1, P'_A} = 0 on subsystem A.

    Rule 2.2 (CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION):
      right_ppr has I on all support_a qubits; {P_2, P'_B} = 0 on subsystem B.
    """
    result = identify_clifford_pair(ppr1, ppr2, ppr3)
    if result is None:
        return None
    support_a, support_b = result

    right_nonI_on_a = any(right_ppr.pauli[q] != "I" for q in support_a)
    right_nonI_on_b = any(right_ppr.pauli[q] != "I" for q in support_b)

    if right_nonI_on_a and not right_nonI_on_b:
        # Rule 2.1: P' on A only — check anticommutation with P_1 (= ppr3.pauli).
        if pauli_commutation_parity(ppr3.pauli, right_ppr.pauli) == 1:
            return support_a, support_b, CLIFFORD_PAIR_A_ANTICOMMUTING_PROPAGATION

    if right_nonI_on_b and not right_nonI_on_a:
        # Rule 2.2: P' on B only — check anticommutation with P_2 (= ppr2.pauli).
        if pauli_commutation_parity(ppr2.pauli, right_ppr.pauli) == 1:
            return support_a, support_b, CLIFFORD_PAIR_B_ANTICOMMUTING_PROPAGATION

    return None


def commute_clifford_pair_right(
    ppr1: fp.PPR,
    ppr2: fp.PPR,
    ppr3: fp.PPR,
    right_ppr: fp.PPR,
) -> tuple[fp.PPR, fp.PPR, fp.PPR, fp.PPR, CliffordPairRecord]:
    """Apply the C(P_1,P_2) macro rule for arbitrary phi.

    Rule 2.1: [C(P_1,P_2), R_{P' x I}(phi)] -> [R_{P' x P_2}(phi), C(P_1,P_2)]
              when {P_1, P'} = 0 (right_ppr has I on subsystem B).

    Rule 2.2: [C(P_1,P_2), R_{I x P'}(phi)] -> [R_{P_1 x P'}(phi), C(P_1,P_2)]
              when {P_2, P'} = 0 (right_ppr has I on subsystem A).

    In both cases the implementation is three sequential applications of
    commute_clifford_ppr_right in inside-out order (ppr3 first, then ppr2, then
    ppr1).  The Clifford objects ppr1, ppr2, ppr3 are returned as the same Python
    objects (unchanged).  The outgoing PPR has the original source_gate and
    source_index of right_ppr.

    Returns (transformed_right, ppr1, ppr2, ppr3, record).
    """
    pair_info = _clifford_pair_applicable(ppr1, ppr2, ppr3, right_ppr)
    if pair_info is None:
        raise ValueError(
            "Macro rule not applicable: verify [ppr1,ppr2,ppr3] = C(P_1,P_2) and "
            "either Rule 2.1 ({P_1,P'}=0, I on B) or Rule 2.2 ({P_2,P'}=0, I on A) holds."
        )
    support_a, support_b, branch = pair_info

    t1, c3_out, rec3 = commute_clifford_ppr_right(ppr3, right_ppr)
    t2, c2_out, rec2 = commute_clifford_ppr_right(ppr2, t1)
    t3, c1_out, rec1 = commute_clifford_ppr_right(ppr1, t2)
    assert c3_out is ppr3 and c2_out is ppr2 and c1_out is ppr1

    record = CliffordPairRecord(
        branch=branch,
        subsystem_a=support_a,
        subsystem_b=support_b,
        incoming_axis=right_ppr.pauli,
        incoming_angle=right_ppr.qiskit_angle,
        outgoing_axis=t3.pauli,
        outgoing_angle=t3.qiskit_angle,
        step_records=(rec3, rec2, rec1),
    )
    return t3, ppr1, ppr2, ppr3, record


def count_clifford_pair_t_inversions(sequence: Sequence[fp.PPR]) -> int:
    """Count adjacent C(P_1,P_2)-before-T-like macro inversions in the sequence.

    Restricts to T-like right_ppr (|qiskit_angle| ~= pi/4) for scheduling
    purposes.  The underlying rules hold for arbitrary phi.
    """
    return sum(
        1
        for i in range(len(sequence) - 3)
        if _is_t_like(sequence[i + 3])
        and _clifford_pair_applicable(sequence[i], sequence[i + 1], sequence[i + 2], sequence[i + 3]) is not None
    )


def find_first_clifford_pair_t_inversion(sequence: Sequence[fp.PPR]) -> int | None:
    """Return the index of the first C(P_1,P_2)-before-T-like macro inversion.

    Restricts to T-like right_ppr for scheduling purposes.
    """
    for i in range(len(sequence) - 3):
        if _is_t_like(sequence[i + 3]) and \
                _clifford_pair_applicable(sequence[i], sequence[i + 1], sequence[i + 2], sequence[i + 3]) is not None:
            return i
    return None


def apply_one_clifford_pair_rewrite(
    sequence: Sequence[fp.PPR],
    step: int = 0,
) -> tuple[list[fp.PPR], CliffordPairRewriteTrace]:
    """Apply one C(P_1,P_2) macro-rewrite step to the sequence."""
    position = find_first_clifford_pair_t_inversion(sequence)
    if position is None:
        raise ValueError("No C(P_1,P_2)-before-T inversion is available to rewrite.")

    current = list(sequence)
    p1, p2, p3, t = current[position], current[position + 1], current[position + 2], current[position + 3]
    before_inv = count_clifford_pair_t_inversions(current)
    before_met = sequence_metrics(current)

    transformed_t, c1, c2, c3, record = commute_clifford_pair_right(p1, p2, p3, t)
    rewritten = current[:position] + [transformed_t, c1, c2, c3] + current[position + 4:]

    after_inv = count_clifford_pair_t_inversions(rewritten)
    equivalent, global_phase = _sequence_equivalent(current, rewritten, _infer_num_qubits(current))
    assert equivalent, f"Macro rewrite at step {step} broke circuit equivalence."

    trace = CliffordPairRewriteTrace(
        step=step,
        position=position,
        before_quad=(p1, p2, p3, t),
        after_quad=(transformed_t, c1, c2, c3),
        before_pair_inversions=before_inv,
        after_pair_inversions=after_inv,
        before_metrics=before_met,
        after_metrics=sequence_metrics(rewritten),
        equivalent=equivalent,
        global_phase=global_phase,
        record=record,
    )
    return rewritten, trace


def commute_clifford_pairs_right_step_by_step(
    sequence: Sequence[fp.PPR],
    *,
    max_steps: int = 10_000,
) -> tuple[list[fp.PPR], list[CliffordPairRewriteTrace]]:
    """Commute all C(P_1,P_2) blocks rightward past adjacent T-like PPRs.

    Applies the macro rule repeatedly.  Falls back naturally when the 3-PPR
    C(P_1,P_2) pattern is disrupted by prior rewrites, because the pattern
    check is structural (Pauli + angle), not source-gate–based.
    """
    current = list(sequence)
    traces: list[CliffordPairRewriteTrace] = []
    while find_first_clifford_pair_t_inversion(current) is not None:
        if len(traces) >= max_steps:
            raise RuntimeError(f"Exceeded max_steps={max_steps}.")
        current, trace = apply_one_clifford_pair_rewrite(current, len(traces))
        traces.append(trace)
    return current, traces


def _print_sequence(title: str, sequence: Sequence[fp.PPR]) -> None:
    print(f"\n=== {title} ===")
    for index, ppr in enumerate(sequence):
        print(
            f"{index}: source={ppr.source_gate}[{ppr.source_index}], "
            f"P={ppr.pauli}, litinski_theta={fp.angle_symbol(fp.litinski_angle(ppr.qiskit_angle))}, "
            f"qiskit_theta={fp.angle_symbol(ppr.qiskit_angle)}, type={fp.angle_classification(ppr.qiskit_angle)}"
        )


def main() -> int:
    if fp.load_qiskit_support() is None:
        return 1
    original = fp.create_test_circuit()
    expanded, raw_sequence = fp.expand_circuit_to_raw_pprs(original)
    _print_sequence("Unchanged raw first-pass PPR sequence", raw_sequence)
    initial_metrics = sequence_metrics(raw_sequence)
    final_sequence, traces = commute_cliffords_right_step_by_step(raw_sequence)
    print("\n=== Step-by-step rewrites ===")
    for trace in traces:
        before_left, before_right = trace.before_pair
        after_left, after_right = trace.after_pair
        print(
            f"step {trace.step}: pos {trace.position}, {trace.rule}, "
            f"[{before_left.pauli}, {before_right.pauli}] -> [{after_left.pauli}, {after_right.pauli}], "
            f"inversions {trace.before_inversions}->{trace.after_inversions}, "
            f"equivalent={trace.equivalent}"
        )
    _print_sequence("Final reordered PPR sequence", final_sequence)
    final_metrics = sequence_metrics(final_sequence)
    initial_vs_final, phase = _sequence_equivalent(raw_sequence, final_sequence, _infer_num_qubits(raw_sequence))
    print("\n=== Initial-versus-final metrics ===")
    print(f"initial: {initial_metrics}")
    print(f"final:   {final_metrics}")
    print(f"procedural rewrites: {len(traces)}")
    print(f"initial versus final equivalence: {'PASS' if initial_vs_final else 'FAIL'} (global phase {phase:+.12g} rad)")
    original_still_ok, _ = fp.equivalent_up_to_global_phase(original, expanded)
    print(f"first-pass original equivalence: {'PASS' if original_still_ok else 'FAIL'}")
    return 0 if initial_vs_final and original_still_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

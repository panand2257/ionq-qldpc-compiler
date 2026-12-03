"""Policy A: Left-Sweep Canonical Policy.

For each non-Clifford (T-like, |qiskit_angle| ≈ π/4) PPR in original
left-to-right order, sweep it leftward one rule application at a time until
it sits immediately right of the already-frozen non-Clifford block.

  Rule 1 (single Clifford neighbor): tried first.
  Rule 2 (C(P1,P2) macro): fallback when Rule 1 does not apply.

Clifford quarter-turns (|angle| ≈ π/2) and Pauli rotations (|angle| ≈ π)
are both treated as obstacles.  If neither rule applies, BlockedSweepError
is raised.

Usage::

    import first_pass_ppr as fp
    import policy_a_left_sweep as pa

    _, seq = fp.expand_circuit_to_raw_pprs(qc)
    result = pa.apply_policy_a_left_sweep(seq)
    print(result.metrics_before)
    print(result.metrics_after)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import first_pass_ppr as fp
import second_pass_commutation as sp
import third_pass_parallel_layers as tp


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class BlockedSweepError(Exception):
    """Raised when a T-like PPR cannot be swept further left.

    Occurs when the immediate left neighbor is neither a Clifford quarter-turn
    (Rule 1) nor the last PPR of a C(P1,P2) triple satisfying Rule 2.
    The typical cause is a Pauli rotation (|angle| ≈ π) in the way.
    """


# ---------------------------------------------------------------------------
# Internal tracking wrapper
# ---------------------------------------------------------------------------

@dataclass
class _TrackedPPR:
    """Stable-identity wrapper around a PPR.

    sweep_id is assigned once from the original sequence position and never
    changes even when the PPR's Pauli axis is transformed by Rule 1.2.
    """
    sweep_id: int
    ppr: fp.PPR   # may be replaced under anticommuting Rule 1.2 rewrites


# ---------------------------------------------------------------------------
# Log records (exported for inspection / testing)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SweepStep:
    """Record of one rule application during Policy A.

    Fields
    ------
    step_index        : sequential counter across the whole sweep.
    selected_id       : sweep_id of the T-like being moved.
    old_seq_index     : position of the T-like before the step.
    new_seq_index     : position of the T-like after the step.
    rule_applied      : "rule1_commuting", "rule1_anticommuting", or "rule2".
    left_neighbor_id  : sweep_id of the immediate left neighbor that was
                        stepped over (ppr3 for Rule 2).
    left_neighbor_pauli: Pauli string of that left neighbor (unchanged by step).
    old_pauli         : T-like Pauli axis before the step.
    new_pauli         : T-like Pauli axis after the step.
    old_angle         : T-like qiskit_angle before the step.
    new_angle         : T-like qiskit_angle after the step.
    old_weight        : Pauli weight before the step.
    new_weight        : Pauli weight after the step.
    delta_weight      : new_weight - old_weight.
    support_before    : qubit support of T-like before the step.
    support_after     : qubit support of T-like after the step.
    frozen_ids        : sweep_ids of already-frozen T-likes at step start.
    """
    step_index: int
    selected_id: int
    old_seq_index: int
    new_seq_index: int
    rule_applied: str
    left_neighbor_id: int
    left_neighbor_pauli: str
    old_pauli: str
    new_pauli: str
    old_angle: float
    new_angle: float
    old_weight: int
    new_weight: int
    delta_weight: int
    support_before: frozenset
    support_after: frozenset
    frozen_ids: frozenset


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PolicyAResult:
    """Return value of apply_policy_a_left_sweep.

    Attributes
    ----------
    final_sequence        : PPR list after all sweeps.
    steps                 : SweepStep log (empty if collect_logs=False).
    metrics_before        : sequence_metrics() on the input.
    metrics_after         : sequence_metrics() on final_sequence.
    nonclifford_ids_before: sweep_ids of T-likes in original left-to-right order.
    nonclifford_ids_after : sweep_ids of T-likes in final sequence order
                            (should equal nonclifford_ids_before as a set).
    """
    final_sequence: list[fp.PPR]
    steps: list[SweepStep]
    metrics_before: dict
    metrics_after: dict
    nonclifford_ids_before: list[int]
    nonclifford_ids_after: list[int]


# ---------------------------------------------------------------------------
# PPR classification helpers
# ---------------------------------------------------------------------------

def _is_t_like(ppr: fp.PPR) -> bool:
    return fp.angle_classification(ppr.qiskit_angle) == sp.T_LIKE


def _is_clifford_quarter_turn(ppr: fp.PPR) -> bool:
    return fp.angle_classification(ppr.qiskit_angle) == sp.CLIFFORD_QUARTER


# ---------------------------------------------------------------------------
# Sequence helpers
# ---------------------------------------------------------------------------

def _find_index_by_id(tracked: list[_TrackedPPR], sweep_id: int) -> int:
    for i, t in enumerate(tracked):
        if t.sweep_id == sweep_id:
            return i
    raise KeyError(f"sweep_id {sweep_id} not found in tracked sequence")


# ---------------------------------------------------------------------------
# Rule applicability checks
# ---------------------------------------------------------------------------

def _can_apply_rule1(left: _TrackedPPR) -> bool:
    """Rule 1 requires the left neighbor to be a Clifford quarter-turn."""
    return _is_clifford_quarter_turn(left.ppr)


def _can_apply_rule2(tracked: list[_TrackedPPR], target_index: int) -> bool:
    """Rule 2 requires [target_index-3, -2, -1] to form C(P1,P2) and the
    T-like to satisfy Rule 2.1 or 2.2.

    In the current gate set all C(P1,P2) PPRs are Clifford quarter-turns, so
    Rule 1 always applies first and this fallback is rarely reached.  It is
    kept for correctness and future extensibility.
    """
    if target_index < 3:
        return False
    return sp._clifford_pair_applicable(
        tracked[target_index - 3].ppr,
        tracked[target_index - 2].ppr,
        tracked[target_index - 1].ppr,
        tracked[target_index].ppr,
    ) is not None


# ---------------------------------------------------------------------------
# Rule application (in-place mutations on tracked list)
# ---------------------------------------------------------------------------

def _apply_rule1_step(
    tracked: list[_TrackedPPR],
    target_index: int,
    step_index: int,
    frozen_ids: frozenset,
) -> SweepStep:
    """Apply Rule 1 between tracked[target_index-1] and tracked[target_index].

    Swaps their positions.  If anticommuting, updates target's ppr (new axis).
    Returns a SweepStep log entry.
    """
    left = tracked[target_index - 1]
    target = tracked[target_index]

    old_pauli = target.ppr.pauli
    old_angle = target.ppr.qiskit_angle
    old_weight = fp.pauli_weight(old_pauli)
    support_before = tp.pauli_support(target.ppr)

    new_target_ppr, _, record = sp.commute_clifford_ppr_right(left.ppr, target.ppr)

    rule_label = (
        "rule1_commuting" if record.branch == sp.COMMUTING_SWAP
        else "rule1_anticommuting"
    )
    left_id = left.sweep_id
    left_pauli = left.ppr.pauli   # captured before swap (Clifford axis is unchanged)

    target.ppr = new_target_ppr
    tracked[target_index - 1], tracked[target_index] = (
        tracked[target_index],
        tracked[target_index - 1],
    )

    new_pauli = target.ppr.pauli
    new_angle = target.ppr.qiskit_angle
    new_weight = fp.pauli_weight(new_pauli)
    support_after = tp.pauli_support(target.ppr)

    return SweepStep(
        step_index=step_index,
        selected_id=target.sweep_id,
        old_seq_index=target_index,
        new_seq_index=target_index - 1,
        rule_applied=rule_label,
        left_neighbor_id=left_id,
        left_neighbor_pauli=left_pauli,
        old_pauli=old_pauli,
        new_pauli=new_pauli,
        old_angle=old_angle,
        new_angle=new_angle,
        old_weight=old_weight,
        new_weight=new_weight,
        delta_weight=new_weight - old_weight,
        support_before=support_before,
        support_after=support_after,
        frozen_ids=frozen_ids,
    )


def _apply_rule2_step(
    tracked: list[_TrackedPPR],
    target_index: int,
    step_index: int,
    frozen_ids: frozenset,
) -> SweepStep:
    """Apply Rule 2 (C(P1,P2) macro): T-like at target_index jumps 3 positions left.

    The three Clifford TrackedPPRs at target_index-3, -2, -1 slide one position
    right each.  Updates target's ppr (new axis).
    Returns a SweepStep log entry.
    """
    tp1 = tracked[target_index - 3]
    tp2 = tracked[target_index - 2]
    tp3 = tracked[target_index - 1]
    target = tracked[target_index]

    old_pauli = target.ppr.pauli
    old_angle = target.ppr.qiskit_angle
    old_weight = fp.pauli_weight(old_pauli)
    support_before = tp.pauli_support(target.ppr)
    left_id = tp3.sweep_id
    left_pauli = tp3.ppr.pauli   # immediate left neighbor; Clifford axis is unchanged

    transformed_t, c1, c2, c3, _ = sp.commute_clifford_pair_right(
        tp1.ppr, tp2.ppr, tp3.ppr, target.ppr
    )
    # commute_clifford_pair_right guarantees same Python objects for Clifford PPRs
    assert c1 is tp1.ppr and c2 is tp2.ppr and c3 is tp3.ppr

    target.ppr = transformed_t

    # [tp1, tp2, tp3, target] -> [target, tp1, tp2, tp3]
    (
        tracked[target_index - 3],
        tracked[target_index - 2],
        tracked[target_index - 1],
        tracked[target_index],
    ) = (target, tp1, tp2, tp3)

    new_pauli = target.ppr.pauli
    new_angle = target.ppr.qiskit_angle
    new_weight = fp.pauli_weight(new_pauli)
    support_after = tp.pauli_support(target.ppr)

    return SweepStep(
        step_index=step_index,
        selected_id=target.sweep_id,
        old_seq_index=target_index,
        new_seq_index=target_index - 3,
        rule_applied="rule2",
        left_neighbor_id=left_id,
        left_neighbor_pauli=left_pauli,
        old_pauli=old_pauli,
        new_pauli=new_pauli,
        old_angle=old_angle,
        new_angle=new_angle,
        old_weight=old_weight,
        new_weight=new_weight,
        delta_weight=new_weight - old_weight,
        support_before=support_before,
        support_after=support_after,
        frozen_ids=frozen_ids,
    )


# ---------------------------------------------------------------------------
# Sequence metrics
# ---------------------------------------------------------------------------

def count_nonclifford_pprs(sequence: Sequence[fp.PPR]) -> int:
    """Count T-like PPRs (|qiskit_angle| ≈ π/4) in the sequence."""
    return sum(1 for p in sequence if _is_t_like(p))


def total_pauli_weight(sequence: Sequence[fp.PPR]) -> int:
    """Sum of Pauli weights across all PPRs."""
    return sum(fp.pauli_weight(p.pauli) for p in sequence)


def max_pauli_weight(sequence: Sequence[fp.PPR]) -> int:
    """Maximum Pauli weight across all PPRs (0 if empty)."""
    return max((fp.pauli_weight(p.pauli) for p in sequence), default=0)


def average_pauli_weight(sequence: Sequence[fp.PPR]) -> float:
    """Mean Pauli weight across all PPRs (0.0 if empty)."""
    weights = [fp.pauli_weight(p.pauli) for p in sequence]
    return sum(weights) / len(weights) if weights else 0.0


def support_overlap_edges(sequence: Sequence[fp.PPR]) -> list[tuple[int, int]]:
    """All index pairs (i, j) with i < j where qubit supports overlap."""
    pprs = list(sequence)
    return [
        (i, j)
        for i in range(len(pprs))
        for j in range(i + 1, len(pprs))
        if not tp.pauli_support(pprs[i]).isdisjoint(tp.pauli_support(pprs[j]))
    ]


def support_overlap_density(sequence: Sequence[fp.PPR]) -> float:
    """Fraction of all PPR pairs with overlapping qubit support (0.0 if n < 2)."""
    n = len(sequence)
    max_edges = n * (n - 1) // 2
    if max_edges == 0:
        return 0.0
    return len(support_overlap_edges(sequence)) / max_edges


def sequence_metrics(sequence: Sequence[fp.PPR]) -> dict:
    """Aggregate metrics for a PPR sequence."""
    return {
        "ppr_count": len(sequence),
        "nonclifford_count": count_nonclifford_pprs(sequence),
        "total_pauli_weight": total_pauli_weight(sequence),
        "max_pauli_weight": max_pauli_weight(sequence),
        "average_pauli_weight": average_pauli_weight(sequence),
        "support_overlap_edges": len(support_overlap_edges(sequence)),
        "support_overlap_density": support_overlap_density(sequence),
    }


# ---------------------------------------------------------------------------
# Main Policy A entry point
# ---------------------------------------------------------------------------

def apply_policy_a_left_sweep(
    sequence: Sequence[fp.PPR],
    *,
    verbose: bool = False,
    collect_logs: bool = True,
) -> PolicyAResult:
    """Apply Policy A Left-Sweep to a first-pass PPR sequence.

    For each T-like PPR in original left-to-right order, sweep it left until
    it is immediately right of the frozen non-Clifford block.  Rule 1 is tried
    first; Rule 2 is the fallback.  Raises BlockedSweepError if stuck.

    Parameters
    ----------
    sequence     : First-pass PPR sequence (list of PPR objects).
    verbose      : Print one line per sweep step to stdout.
    collect_logs : Populate PolicyAResult.steps.  Set False for large benchmarks.

    Returns
    -------
    PolicyAResult with final_sequence, steps, before/after metrics, and
    the sweep_id ordering of non-Clifford PPRs.
    """
    tracked = [_TrackedPPR(sweep_id=i, ppr=p) for i, p in enumerate(sequence)]
    nonclifford_ids_original = [t.sweep_id for t in tracked if _is_t_like(t.ppr)]
    metrics_before = sequence_metrics(sequence)

    steps: list[SweepStep] = []
    step_index = 0
    frozen_ids: set[int] = set()

    for target_id in nonclifford_ids_original:
        # All frozen T-likes occupy indices 0 .. len(frozen_ids)-1 (in order of
        # processing), so the boundary for the current target is len(frozen_ids).
        processed_boundary = len(frozen_ids)

        while True:
            current_index = _find_index_by_id(tracked, target_id)
            if current_index == processed_boundary:
                break  # reached the front of the unprocessed region — freeze

            assert current_index > 0, "current_index must be > 0 when not at boundary"

            left = tracked[current_index - 1]

            # Frozen T-likes must never appear to the left of the boundary
            if left.sweep_id in frozen_ids:
                raise BlockedSweepError(
                    f"T-like id={target_id} directly right of frozen T-like "
                    f"id={left.sweep_id}; processed_boundary logic is inconsistent."
                )

            if _can_apply_rule1(left):
                step = _apply_rule1_step(
                    tracked, current_index, step_index, frozenset(frozen_ids)
                )
            elif _can_apply_rule2(tracked, current_index):
                step = _apply_rule2_step(
                    tracked, current_index, step_index, frozenset(frozen_ids)
                )
            else:
                curr = tracked[current_index].ppr
                raise BlockedSweepError(
                    f"Cannot sweep T-like id={target_id} "
                    f"(pauli={curr.pauli}, angle={curr.qiskit_angle:.6g}) "
                    f"left past id={left.sweep_id} "
                    f"(pauli={left.ppr.pauli}, angle={left.ppr.qiskit_angle:.6g}) "
                    f"at index {current_index - 1}. "
                    f"Neither Rule 1 nor Rule 2 is applicable. "
                    f"frozen_ids={frozen_ids}"
                )

            if collect_logs:
                steps.append(step)
            if verbose:
                print(
                    f"  step {step_index}: id={target_id} "
                    f"pos {step.old_seq_index}→{step.new_seq_index} "
                    f"{step.rule_applied} "
                    f"pauli {step.old_pauli}→{step.new_pauli}"
                )
            step_index += 1

        frozen_ids.add(target_id)
        if verbose:
            pos = _find_index_by_id(tracked, target_id)
            print(f"Frozen id={target_id} at position {pos}")

    final_sequence = [t.ppr for t in tracked]
    nonclifford_ids_after = [t.sweep_id for t in tracked if _is_t_like(t.ppr)]

    assert set(nonclifford_ids_original) == set(nonclifford_ids_after), (
        "Non-Clifford PPR IDs changed — internal bookkeeping error."
    )
    assert count_nonclifford_pprs(final_sequence) == len(nonclifford_ids_original), (
        "Non-Clifford PPR count changed — internal bookkeeping error."
    )

    return PolicyAResult(
        final_sequence=final_sequence,
        steps=steps,
        metrics_before=metrics_before,
        metrics_after=sequence_metrics(final_sequence),
        nonclifford_ids_before=nonclifford_ids_original,
        nonclifford_ids_after=nonclifford_ids_after,
    )


# ---------------------------------------------------------------------------
# Demo / smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import math
    from qiskit import QuantumCircuit

    fp.load_qiskit_support()

    qc = QuantumCircuit(3)
    qc.h(0); qc.t(0); qc.cx(0, 1); qc.t(1); qc.h(1); qc.t(2); qc.cx(1, 2); qc.t(2)

    _, seq = fp.expand_circuit_to_raw_pprs(qc)

    print("=== First-pass PPR sequence ===")
    for i, ppr in enumerate(seq):
        print(f"  [{i:2d}] {ppr.pauli:>12s}  angle={ppr.qiskit_angle/math.pi:.4f}π  ({ppr.source_gate})")

    print("\n=== Policy A Left-Sweep ===")
    result = apply_policy_a_left_sweep(seq, verbose=True)

    print(f"\nTotal steps: {len(result.steps)}")
    print(f"Metrics before: {result.metrics_before}")
    print(f"Metrics after:  {result.metrics_after}")
    print("\nFinal sequence (T-likes at front):")
    for i, ppr in enumerate(result.final_sequence):
        tag = "T" if _is_t_like(ppr) else " "
        print(f"  [{i:2d}] {tag} {ppr.pauli:>12s}  angle={ppr.qiskit_angle/math.pi:.4f}π")

"""schedule_simplification.py

Within-cycle simplification of ASAP T-like PPR schedules.

For each cycle in an ASAP allocation, T-like PPRs that share the same Pauli
axis can be composed (they commute with all other PPRs in the cycle by the
ASAP DP construction):

    P(+π/4) · P(+π/4)  →  P(+π/2)  Clifford S    remove both
    P(-π/4) · P(-π/4)  →  P(-π/2)  Clifford Sdg   remove both
    P(+π/4) · P(-π/4)  →  identity                 remove both

At most one T-like PPR per Pauli axis per cycle survives.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SimplificationStats:
    n_removed_cancel: int    # PPRs removed by T·T† = I cancellation
    n_removed_clifford: int  # PPRs removed by T·T = S merging
    N_T_simplified: int      # surviving T-like PPR count
    n_empty_cycles: int      # cycles with no surviving T-like PPRs


def simplify_asap_slots(slots, t_pprs):
    """Apply within-cycle Pauli simplification to an ASAP allocation.

    Within each cycle, same-axis T-like PPRs are composed pairwise.  The
    result contains at most one T-like PPR per Pauli axis per cycle.

    Parameters
    ----------
    slots : dict[int, list[int]]
        ASAP cycle allocation: cycle index → list of indices into *t_pprs*.
        Produced by the critical-path DP (``asap[j] = dp[j] - 1``).
    t_pprs : list
        T-like PPR objects.  Each must expose:
            .pauli        : str   — Pauli axis string (logical qubit order)
            .qiskit_angle : float — rotation angle (|angle| ≈ π/4 for T-like)

    Returns
    -------
    simplified_slots : dict[int, list[tuple[str, float]]]
        Cycle index → list of ``(pauli_str, qiskit_angle)`` for surviving
        T-like PPRs.  Keys match those in *slots*; empty cycles map to ``[]``.
    stats : SimplificationStats
        Breakdown of how many PPRs were removed and why.
    """
    simplified_slots = {}
    n_removed_cancel = 0
    n_removed_clifford = 0

    for c, idxs in slots.items():
        if not idxs:
            continue  # empty input cycle — omit from output

        axis_angles = {}
        for j in idxs:
            p = t_pprs[j].pauli
            axis_angles.setdefault(p, []).append(t_pprs[j].qiskit_angle)

        surviving = []
        for p, angles in axis_angles.items():
            n_plus  = sum(1 for a in angles if a > 0)
            n_minus = len(angles) - n_plus

            # Cancel opposite-sign pairs  (T · T† = I)
            n_cancel = min(n_plus, n_minus)
            n_plus  -= n_cancel
            n_minus -= n_cancel
            n_removed_cancel += 2 * n_cancel

            # Merge same-sign pairs  (T · T = S,  Tdg · Tdg = Sdg)
            n_plus_merged  = n_plus  // 2
            n_minus_merged = n_minus // 2
            n_removed_clifford += 2 * n_plus_merged + 2 * n_minus_merged
            n_plus  -= 2 * n_plus_merged
            n_minus -= 2 * n_minus_merged

            if n_plus == 1:
                surviving.append((p, math.pi / 4))
            elif n_minus == 1:
                surviving.append((p, -math.pi / 4))

        if surviving:
            simplified_slots[c] = surviving
        # else: fully simplified away — omit from output

    N_T_simplified = sum(len(v) for v in simplified_slots.values())
    n_empty_cycles  = len(slots) - len(simplified_slots)

    return simplified_slots, SimplificationStats(
        n_removed_cancel=n_removed_cancel,
        n_removed_clifford=n_removed_clifford,
        N_T_simplified=N_T_simplified,
        n_empty_cycles=n_empty_cycles,
    )


def nonempty_simplified(simplified_slots):
    """Return simplified_slots with zero-entry cycles removed.

    Parameters
    ----------
    simplified_slots : dict[int, list[tuple[str, float]]]
        Output of :func:`simplify_asap_slots`.

    Returns
    -------
    dict[int, list[tuple[str, float]]]
        Same mapping with all ``[]``-valued entries dropped.
    """
    return {c: v for c, v in simplified_slots.items() if v}

"""critical_path_dp.py

Topological critical-path DP for unconstrained ASAP slot assignment of T-like
Pauli-product rotations.

The dependency DAG has an edge (i → j) whenever {P_i, P_j} ≠ 0 (anticommute)
and i < j in sequence order.  The DP computes the longest anticommuting chain
ending at each node:

    dp[j] = 1 + max(dp[i]  for i < j  with  {P_i, P_j} ≠ 0)   (or 1 if none)
    asap[j] = dp[j] - 1       (0-indexed ASAP slot)
    M0 = max(dp)               (unconstrained makespan = number of non-empty slots)

Complexity: O(N_T²) anticommutation checks.

Extended with K deterministic minimum-depth greedy Kahn schedules
(compute_asap_alap_windows + generate_k_deterministic_min_depth_schedules).
Each schedule is valid: window-bounds-respecting, DAG-consistent, makespan=M0.
The alpha parameter interpolates from ALAP-like (0.0) to ASAP-like (1.0).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import second_pass_commutation as sp


@dataclass
class CriticalPathResult:
    """Output of compute_asap_slots."""
    M0: int                        # unconstrained makespan (number of non-empty ASAP slots)
    dp: list                       # dp[j] = longest anticomm chain length ending at j
    asap: list                     # 0-indexed ASAP slot for each T-PPR
    slots: dict                    # slot_index -> list of T-PPR indices (into input list)
    wall_time_s: float = 0.0       # DP wall-clock time in seconds


def compute_asap_slots(pauli_strings: list) -> CriticalPathResult:
    """Run the critical-path DP and return the ASAP slot assignment.

    Parameters
    ----------
    pauli_strings : list[str]
        Ordered Pauli strings of the T-like PPR sequence.  Index order must
        reflect the anticommutation dependency order (earlier index = earlier
        in sequence).

    Returns
    -------
    CriticalPathResult
        M0, dp, asap, slots, wall_time_s.
    """
    n = len(pauli_strings)
    if n == 0:
        return CriticalPathResult(M0=0, dp=[], asap=[], slots={}, wall_time_s=0.0)

    t_start = time.perf_counter()
    dp = [1] * n
    for j in range(n):
        pj = pauli_strings[j]
        for i in range(j):
            if not sp.pauli_commutes(pauli_strings[i], pj):
                if dp[i] + 1 > dp[j]:
                    dp[j] = dp[i] + 1
    wall_time = time.perf_counter() - t_start

    M0 = max(dp)
    asap = [v - 1 for v in dp]

    slots: dict = {}
    for j, s in enumerate(asap):
        slots.setdefault(s, []).append(j)

    return CriticalPathResult(
        M0=M0,
        dp=dp,
        asap=asap,
        slots=slots,
        wall_time_s=wall_time,
    )


# ---------------------------------------------------------------------------
# ASAP / ALAP window computation
# ---------------------------------------------------------------------------

@dataclass
class CriticalPathWindowResult:
    """ASAP and ALAP windows for each node, plus the full DAG.

    Used by the greedy Kahn scheduler to generate K diverse minimum-depth
    schedules.

    Attributes
    ----------
    M0        : unconstrained makespan (= max ASAP slot + 1).
    dp        : forward DP values; dp[j] = longest anticomm chain ending at j.
    dp_rev    : reverse DP values; dp_rev[j] = longest chain starting at j.
    asap      : 0-indexed earliest slot for each node (= dp[j] - 1).
    alap      : 0-indexed latest slot that keeps makespan = M0 (= M0 - dp_rev[j]).
    preds     : preds[j] = list of predecessor indices (i < j, anticommutes j).
    succs     : succs[j] = list of successor indices (k > j, anticommutes j).
    n         : number of nodes.
    wall_time_s : DP wall-clock time in seconds.
    """
    M0: int
    dp: list
    dp_rev: list
    asap: list
    alap: list
    preds: dict
    succs: dict
    n: int
    wall_time_s: float = 0.0


def compute_asap_alap_windows(pauli_strings: list) -> CriticalPathWindowResult:
    """Compute ASAP/ALAP scheduling windows for all T-like PPRs.

    Runs both a forward and a reverse critical-path DP to determine the
    earliest and latest slot each node can occupy while keeping makespan = M0.

    Parameters
    ----------
    pauli_strings : list[str]
        Ordered Pauli strings of the T-like PPR sequence.

    Returns
    -------
    CriticalPathWindowResult
    """
    n = len(pauli_strings)
    if n == 0:
        return CriticalPathWindowResult(
            M0=0, dp=[], dp_rev=[], asap=[], alap=[],
            preds={}, succs={}, n=0, wall_time_s=0.0,
        )

    t_start = time.perf_counter()

    # Build adjacency lists in one O(N_T²) pass
    preds: dict = {j: [] for j in range(n)}
    succs: dict = {j: [] for j in range(n)}
    for j in range(n):
        pj = pauli_strings[j]
        for i in range(j):
            if not sp.pauli_commutes(pauli_strings[i], pj):
                preds[j].append(i)
                succs[i].append(j)

    # Forward DP — longest anticomm chain ending at j
    dp = [1] * n
    for j in range(n):
        for i in preds[j]:
            if dp[i] + 1 > dp[j]:
                dp[j] = dp[i] + 1
    M0 = max(dp)
    asap = [v - 1 for v in dp]

    # Reverse DP — longest anticomm chain starting at j
    dp_rev = [1] * n
    for j in range(n - 1, -1, -1):
        for k in succs[j]:
            if dp_rev[k] + 1 > dp_rev[j]:
                dp_rev[j] = dp_rev[k] + 1
    alap = [M0 - v for v in dp_rev]

    wall_time = time.perf_counter() - t_start

    return CriticalPathWindowResult(
        M0=M0, dp=dp, dp_rev=dp_rev, asap=asap, alap=alap,
        preds=preds, succs=succs, n=n, wall_time_s=wall_time,
    )


# ---------------------------------------------------------------------------
# Greedy Kahn schedule types
# ---------------------------------------------------------------------------

@dataclass
class GreedyKahnSchedule:
    """One deterministic minimum-depth schedule produced by greedy Kahn.

    Attributes
    ----------
    assignment : assignment[j] = 0-indexed slot assigned to node j.
    makespan   : number of occupied slots (equals window.M0 for valid schedules).
    alpha      : the interpolation parameter used to produce this schedule.
    name       : human-readable label ("alap_like", "asap_like", or "alpha_X.XX").
    slots      : slots[s] = list of node indices assigned to slot s.
    """
    assignment: list
    makespan: int
    alpha: float
    name: str
    slots: dict


@dataclass
class GreedyKahnSchedulesResult:
    """Output of generate_k_deterministic_min_depth_schedules.

    Attributes
    ----------
    schedules               : Deduplicated list of unique schedules (up to K).
    window                  : The ASAP/ALAP window used to generate them.
    n_candidates            : K requested.
    n_unique                : Number of distinct schedules found (≤ K).
    selected_schedule_index : Filled in by downstream after space-cost evaluation.
    candidate_space_costs   : Filled in by downstream after space-cost evaluation.
    """
    schedules: list
    window: CriticalPathWindowResult
    n_candidates: int
    n_unique: int
    selected_schedule_index: Optional[int] = None
    candidate_space_costs: Optional[list] = None


# ---------------------------------------------------------------------------
# Internal greedy Kahn helper
# ---------------------------------------------------------------------------

def _deterministic_greedy_kahn_schedule(
    window: CriticalPathWindowResult,
    alpha: float,
) -> GreedyKahnSchedule:
    """Produce one deterministic minimum-depth schedule via greedy Kahn topological sort.

    At each slot s, nodes are split into *forced* (alap == s, must be placed now)
    and *optional* (alap > s, could be deferred).  All forced nodes are always
    assigned.  Among optional nodes, sorted by (alap, index) for stability, the
    first floor(alpha * len(optional)) are also assigned.

    alpha = 0.0 → pure ALAP-like (defer all optional nodes).
    alpha = 1.0 → pure ASAP-like (schedule all optional nodes as early as possible).

    The resulting schedule always achieves makespan = window.M0.
    """
    n = window.n
    M0 = window.M0
    alap = window.alap
    preds = window.preds
    succs = window.succs

    if alpha <= 0.0:
        name = "alap_like"
    elif alpha >= 1.0:
        name = "asap_like"
    else:
        name = f"alpha_{alpha:.2f}"

    if n == 0:
        return GreedyKahnSchedule(
            assignment=[], makespan=0, alpha=alpha, name=name, slots={},
        )

    assignment = [-1] * n
    in_degree = [len(preds[j]) for j in range(n)]

    # Nodes with no predecessors are immediately ready
    ready = [j for j in range(n) if in_degree[j] == 0]

    for s in range(M0):
        # Split currently ready nodes by whether deferral is still possible
        forced = [j for j in ready if alap[j] == s]
        optional = [j for j in ready if alap[j] > s]

        # Stable ordering for optional: latest-alap-last, tie-break by index
        optional.sort(key=lambda j: (alap[j], j))

        # How many optional to promote to this slot
        if alpha >= 1.0:
            n_opt = len(optional)
        elif alpha <= 0.0:
            n_opt = 0
        else:
            n_opt = int(alpha * len(optional))

        to_assign = forced + optional[:n_opt]
        assigned_set = set(to_assign)

        for j in to_assign:
            assignment[j] = s
            for k in succs[j]:
                in_degree[k] -= 1
                if in_degree[k] == 0:
                    ready.append(k)

        ready = [j for j in ready if j not in assigned_set]

    # Build slots dict from assignment
    slots: dict = {}
    for j, s in enumerate(assignment):
        slots.setdefault(s, []).append(j)

    return GreedyKahnSchedule(
        assignment=assignment, makespan=M0, alpha=alpha, name=name, slots=slots,
    )


# ---------------------------------------------------------------------------
# K-schedule generation
# ---------------------------------------------------------------------------

def generate_k_deterministic_min_depth_schedules(
    pauli_strings: list,
    K: int = 5,
) -> GreedyKahnSchedulesResult:
    """Generate up to K deterministic minimum-depth greedy Kahn schedules.

    Produces K evenly-spaced alpha values in [0.0, 1.0] (ALAP-like to ASAP-like)
    and runs _deterministic_greedy_kahn_schedule for each.  Duplicate schedules
    (identical assignment tuples) are removed; the returned list contains only
    unique schedules.

    For K=1 only alpha=1.0 (ASAP-like) is generated, matching compute_asap_slots.
    For K=2 alphas are [0.0, 1.0].  For K≥3 alphas are evenly spaced.

    Parameters
    ----------
    pauli_strings : list[str]
        Ordered Pauli strings of the T-like PPR sequence.
    K : int
        Number of candidate alpha values to try (>= 1).

    Returns
    -------
    GreedyKahnSchedulesResult
    """
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")

    window = compute_asap_alap_windows(pauli_strings)

    if K == 1:
        alphas = [1.0]
    elif K == 2:
        alphas = [0.0, 1.0]
    else:
        alphas = [i / (K - 1) for i in range(K)]

    seen: set = set()
    schedules: list = []

    for alpha in alphas:
        sched = _deterministic_greedy_kahn_schedule(window, alpha)
        key = tuple(sched.assignment)
        if key not in seen:
            seen.add(key)
            schedules.append(sched)

    return GreedyKahnSchedulesResult(
        schedules=schedules,
        window=window,
        n_candidates=K,
        n_unique=len(schedules),
    )


# ---------------------------------------------------------------------------
# Schedule validation
# ---------------------------------------------------------------------------

def validate_min_depth_schedule(
    schedule: GreedyKahnSchedule,
    window: CriticalPathWindowResult,
) -> None:
    """Validate a minimum-depth schedule against its window.

    Checks:
    1. Every node 0..n-1 has been assigned (no -1 entries).
    2. assignment[j] ∈ [window.asap[j], window.alap[j]] for all j.
    3. For every DAG edge (i → j): assignment[i] < assignment[j].
    4. Achieved makespan equals window.M0.

    Parameters
    ----------
    schedule : GreedyKahnSchedule
    window   : CriticalPathWindowResult

    Raises
    ------
    ValueError
        On the first detected violation.
    """
    n = window.n
    assignment = schedule.assignment

    if len(assignment) != n:
        raise ValueError(
            f"assignment length {len(assignment)} != n={n}"
        )

    if n == 0:
        if schedule.makespan != 0:
            raise ValueError(
                f"Empty schedule must have makespan 0, got {schedule.makespan}"
            )
        return

    # Check all nodes are assigned
    for j in range(n):
        if assignment[j] < 0:
            raise ValueError(f"Node {j} not assigned (slot {assignment[j]})")

    # Check window bounds
    for j in range(n):
        lo, hi = window.asap[j], window.alap[j]
        if not (lo <= assignment[j] <= hi):
            raise ValueError(
                f"Node {j}: slot {assignment[j]} outside window [{lo}, {hi}]"
            )

    # Check DAG ordering: every predecessor must be in a strictly earlier slot
    for j in range(n):
        for i in window.preds[j]:
            if assignment[i] >= assignment[j]:
                raise ValueError(
                    f"DAG violation: node {i} (slot {assignment[i]}) "
                    f"→ node {j} (slot {assignment[j]}), need strict '<'"
                )

    # Check makespan
    actual_makespan = max(assignment) + 1
    if actual_makespan != window.M0:
        raise ValueError(
            f"Achieved makespan {actual_makespan} != M0={window.M0}"
        )


# ---------------------------------------------------------------------------
# Convenience: multi-candidate slots for downstream pipeline integration
# ---------------------------------------------------------------------------

def compute_candidate_slots(
    pauli_strings: list,
    num_candidates: int = 1,
) -> list:
    """Return a list of slots dicts for downstream schedule evaluation.

    For num_candidates == 1 (default), uses compute_asap_slots to preserve
    existing behavior exactly.  For num_candidates > 1, generates K greedy
    Kahn schedules and returns one slots dict per unique schedule.

    Each returned dict has the same format as CriticalPathResult.slots:
        slot_index -> list of T-PPR indices (into the input pauli_strings list).

    Parameters
    ----------
    pauli_strings   : list[str]
    num_candidates  : int (>= 1)

    Returns
    -------
    list[dict]
        Length == 1 for num_candidates=1, otherwise == n_unique (≤ num_candidates).
    """
    if num_candidates < 1:
        raise ValueError(f"num_candidates must be >= 1, got {num_candidates}")
    if num_candidates == 1:
        return [compute_asap_slots(pauli_strings).slots]
    result = generate_k_deterministic_min_depth_schedules(
        pauli_strings, K=num_candidates,
    )
    return [s.slots for s in result.schedules]


# ---------------------------------------------------------------------------
# Greedy parallelizer baseline (no DAG construction)
# ---------------------------------------------------------------------------

def greedy_parallel_slots(pauli_strings: list) -> dict:
    """Greedy left-to-right slot assignment without DAG construction.

    Scans T-PPRs in sequence order.  Each T_i is placed in the current slot
    if it commutes with ALL gates already in that slot; otherwise a new slot
    is opened and T_i is placed there.

    This respects the anticommutation ordering constraint (no two anticommuting
    gates share a slot) and preserves sequence order for anticommuting pairs.
    It does NOT construct the full anticommutation DAG, so the resulting
    makespan may be larger than M0 (the ASAP DP minimum).

    Used as a naive baseline for depth-reduction comparison with the DAG-based
    Kahn schedule approach.

    Parameters
    ----------
    pauli_strings : list[str]
        Ordered Pauli strings of the T-like PPR sequence.

    Returns
    -------
    dict
        slot_index -> list of T-PPR indices (same format as
        CriticalPathResult.slots).
    """
    n = len(pauli_strings)
    if n == 0:
        return {}

    current_slot = 0
    slots: dict = {0: []}

    for j in range(n):
        pj = pauli_strings[j]
        fits = all(
            sp.pauli_commutes(pauli_strings[i], pj)
            for i in slots[current_slot]
        )
        if not fits:
            current_slot += 1
            slots[current_slot] = []
        slots[current_slot].append(j)

    return slots

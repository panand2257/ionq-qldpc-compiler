"""
canonicalization_trajectory.py — Diagnostic trajectory for greedy canonicalization.

Traces every row and column operation, recording the current clique H,
tier classification, and surgery cost estimate at each step.

HEURISTIC DIAGNOSTIC — see surgery_tiers.py disclaimer.

Public API
----------
CanonicalizationStepRecord
CanonicalizationTrajectoryResult
trace_greedy_canonicalization
trajectory_to_dataframe
save_trajectory_csv
save_trajectory_json
plot_space_time_trajectory      (optional, requires matplotlib)
plot_spacetime_vs_step          (optional, requires matplotlib)
evaluate_canonicalization_candidate
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from canonicalization import (
    GreedyCanonicalizationConfig,
    apply_CNOT_column,
    apply_H_column,
    apply_S_column,
    gf2_inverse as _gf2_inverse,
    pauli_entry,
    row_add,
    row_swap,
    support,
    validate_commuting,
    validate_independent_rows,
)
from surgery_tiers import (
    SurgeryCostConfig,
    classify_clique_tier,
    estimate_clique_surgery_cost,
)


# ── Dataclasses ────────────────────────────────────────────────────────────────

@dataclass
class CanonicalizationStepRecord:
    step_index: int
    pivot_index: int | None    # which pivot (0-indexed), None for initial/final
    operation_type: str        # "initial","row_swap","row_add","clifford_1q","clifford_2q","pivot_complete","final"
    operation: str             # human-readable, e.g. "H(2)", "CNOT(1,3)"

    H_snapshot: np.ndarray     # copy of H at this step

    tier_id: int
    tier_name: str
    is_regular: bool
    is_commuting: bool

    estimated_space: float
    estimated_time_rounds: float
    estimated_spacetime_volume: float

    clifford_depth_so_far: int
    per_qubit_depth: list      # list[int]

    num_row_ops_so_far: int
    num_clifford_ops_so_far: int
    num_1q_ops_so_far: int
    num_2q_ops_so_far: int

    max_generator_weight: int
    mean_generator_weight: float
    max_qubit_load: int
    mean_qubit_load: float
    active_logical_qubits: int
    active_ancilla_qubits: int
    total_nonidentity_terms: int

    notes: list  # list[str]


@dataclass
class CanonicalizationTrajectoryResult:
    success: bool
    reason: str | None

    initial_H: np.ndarray
    final_H: np.ndarray | None

    records: list  # list[CanonicalizationStepRecord]

    final_depth: int
    final_space: float | None
    final_time_rounds: float | None
    final_spacetime_volume: float | None

    max_space_along_path: float | None
    max_time_along_path: float | None
    max_spacetime_along_path: float | None

    num_tier0_steps: int
    num_tier1_steps: int
    num_tier2_steps: int
    num_tier3_steps: int

    row_map: np.ndarray | None
    outcome_map: np.ndarray | None
    clifford_ops: list


# ── Main tracing function ──────────────────────────────────────────────────────

def trace_greedy_canonicalization(
    H: np.ndarray,
    num_qubits: int,
    canonicalization_config=None,   # GreedyCanonicalizationConfig | None
    surgery_cost_config=None,       # SurgeryCostConfig | None
    logical_qubit_indices=None,     # list[int] | None
    ancilla_qubit_indices=None,     # list[int] | None
    record_every_operation: bool = True,
) -> CanonicalizationTrajectoryResult:
    """Trace the greedy canonicalization algorithm, recording a step at each operation.

    Mirrors greedy_canonicalize_ppm_clique exactly (same logic, same final state),
    but snapshots H, tier, and cost at every row/column operation.

    Parameters
    ----------
    H : np.ndarray, shape (k, 2*num_qubits), dtype uint8
        Binary symplectic matrix [Hx | Hz].
    num_qubits : int
        Number of qubits n.
    canonicalization_config : GreedyCanonicalizationConfig | None
        Algorithm knobs; uses defaults if None.
    surgery_cost_config : SurgeryCostConfig | None
        Cost-model parameters; uses defaults if None.
    logical_qubit_indices : list[int] | None
        Qubit indices treated as logical for tier classification.
        Defaults to all qubits.
    ancilla_qubit_indices : list[int] | None
        Qubit indices treated as ancilla.  Defaults to [].
    record_every_operation : bool
        If True, record every row/column operation.
        If False, record only "initial", "pivot_complete", and "final" steps.

    Returns
    -------
    CanonicalizationTrajectoryResult
    """
    if canonicalization_config is None:
        canonicalization_config = GreedyCanonicalizationConfig()
    if surgery_cost_config is None:
        surgery_cost_config = SurgeryCostConfig()

    config = canonicalization_config
    n = num_qubits
    H = np.array(H, dtype=np.uint8)
    k = H.shape[0]

    if H.ndim != 2 or H.shape[1] != 2 * n:
        raise ValueError(
            f"H must have shape (k, 2*num_qubits); got {H.shape} with num_qubits={n}"
        )

    H_initial = H.copy()

    # ── Mutable state ──────────────────────────────────────────────────────────
    permanent_frozen: frozenset = frozenset(config.frozen_qubit_indices)
    R: np.ndarray = np.eye(k, dtype=np.uint8)
    clifford_ops: list = []
    per_qubit_depth: list = [0] * n
    pivot_qubits: list = []
    pivot_rows: list = []
    frozen: set = set(permanent_frozen)

    # Counters held in a simple namespace so closures can mutate them
    class _Counters:
        step_index = 0
        num_row_ops = 0
        num_clifford_ops = 0
        num_1q_ops = 0
        num_2q_ops = 0

    cnt = _Counters()
    records: list = []

    # ── Snapshot helper ────────────────────────────────────────────────────────

    def _should_record(op_type: str) -> bool:
        if record_every_operation:
            return True
        return op_type in {"initial", "pivot_complete", "final"}

    def _snapshot(op_type: str, operation: str, pivot_index) -> None:
        if not _should_record(op_type):
            return

        tier_cls = classify_clique_tier(
            H, n, logical_qubit_indices, ancilla_qubit_indices
        )
        cost_est = estimate_clique_surgery_cost(
            H, n, surgery_cost_config, logical_qubit_indices, ancilla_qubit_indices
        )

        rec = CanonicalizationStepRecord(
            step_index=cnt.step_index,
            pivot_index=pivot_index,
            operation_type=op_type,
            operation=operation,
            H_snapshot=H.copy(),
            tier_id=tier_cls.tier_id,
            tier_name=tier_cls.tier_name,
            is_regular=tier_cls.is_regular,
            is_commuting=tier_cls.is_commuting,
            estimated_space=cost_est.estimated_space,
            estimated_time_rounds=cost_est.estimated_time_rounds,
            estimated_spacetime_volume=cost_est.estimated_spacetime_volume,
            clifford_depth_so_far=max(per_qubit_depth) if per_qubit_depth else 0,
            per_qubit_depth=list(per_qubit_depth),
            num_row_ops_so_far=cnt.num_row_ops,
            num_clifford_ops_so_far=cnt.num_clifford_ops,
            num_1q_ops_so_far=cnt.num_1q_ops,
            num_2q_ops_so_far=cnt.num_2q_ops,
            max_generator_weight=cost_est.max_generator_weight,
            mean_generator_weight=cost_est.mean_generator_weight,
            max_qubit_load=cost_est.max_qubit_load,
            mean_qubit_load=cost_est.mean_qubit_load,
            active_logical_qubits=cost_est.active_logical_qubits,
            active_ancilla_qubits=cost_est.active_ancilla_qubits,
            total_nonidentity_terms=cost_est.total_nonidentity_terms,
            notes=list(tier_cls.notes) + list(cost_est.notes),
        )
        records.append(rec)
        cnt.step_index += 1

    # ── Result builder ─────────────────────────────────────────────────────────

    def _build_result(
        success: bool,
        reason,
        final_H,
        outcome_map,
    ) -> CanonicalizationTrajectoryResult:
        depth = max(per_qubit_depth) if per_qubit_depth else 0

        final_rec = records[-1] if records else None
        final_space = getattr(final_rec, "estimated_space", None)
        final_time = getattr(final_rec, "estimated_time_rounds", None)
        final_sv = getattr(final_rec, "estimated_spacetime_volume", None)

        finite_spaces = [
            r.estimated_space for r in records
            if not math.isinf(r.estimated_space)
        ]
        finite_times = [
            r.estimated_time_rounds for r in records
            if not math.isinf(r.estimated_time_rounds)
        ]
        finite_svs = [
            r.estimated_spacetime_volume for r in records
            if not math.isinf(r.estimated_spacetime_volume)
        ]

        max_space = max(finite_spaces) if finite_spaces else None
        max_time = max(finite_times) if finite_times else None
        max_sv = max(finite_svs) if finite_svs else None

        # Count tier steps: all records except "initial" and "final"
        op_recs = [r for r in records if r.operation_type not in {"initial", "final"}]
        n_t0 = sum(1 for r in op_recs if r.tier_id == 0)
        n_t1 = sum(1 for r in op_recs if r.tier_id == 1)
        n_t2 = sum(1 for r in op_recs if r.tier_id == 2)
        n_t3 = sum(1 for r in op_recs if r.tier_id == 3)

        return CanonicalizationTrajectoryResult(
            success=success,
            reason=reason,
            initial_H=H_initial,
            final_H=final_H,
            records=records,
            final_depth=depth,
            final_space=final_space,
            final_time_rounds=final_time,
            final_spacetime_volume=final_sv,
            max_space_along_path=max_space,
            max_time_along_path=max_time,
            max_spacetime_along_path=max_sv,
            num_tier0_steps=n_t0,
            num_tier1_steps=n_t1,
            num_tier2_steps=n_t2,
            num_tier3_steps=n_t3,
            row_map=R.copy() if k > 0 else np.zeros((0, 0), dtype=np.uint8),
            outcome_map=outcome_map,
            clifford_ops=list(clifford_ops),
        )

    def _fail(reason: str) -> CanonicalizationTrajectoryResult:
        _snapshot("final", f"failed:{reason}", None)
        om = None
        if config.track_row_map and k > 0:
            try:
                om = _gf2_inverse(R)
            except Exception:
                pass
        return _build_result(False, reason, H.copy(), om)

    # ── Initial snapshot ───────────────────────────────────────────────────────
    _snapshot("initial", "initial", None)

    # ── Input validation (mirrors greedy_canonicalize_ppm_clique) ──────────────
    if config.validate_commutation and not validate_commuting(H, n):
        return _fail("noncommuting_input")

    if config.validate_independent_rows and not validate_independent_rows(H):
        return _fail("dependent_rows")

    # ── Main pivot loop ────────────────────────────────────────────────────────

    def _nonfrozen_support(i: int):
        return [q for q in support(H[i], n) if q not in frozen]

    def _depth() -> int:
        return max(per_qubit_depth) if per_qubit_depth else 0

    def _add_1q(q: int, op: tuple, pivot_idx) -> bool:
        """Apply 1q Clifford op (already applied to H), update state, snapshot."""
        clifford_ops.append(op)
        per_qubit_depth[q] += 1
        cnt.num_clifford_ops += 1
        cnt.num_1q_ops += 1
        op_str = f"{op[0]}({op[1]})"
        _snapshot("clifford_1q", op_str, pivot_idx)
        if config.max_depth is not None and per_qubit_depth[q] > config.max_depth:
            return False
        return True

    def _add_cnot(c: int, t: int, pivot_idx) -> bool:
        """Apply CNOT op (already applied to H), update state, snapshot."""
        new_d = max(per_qubit_depth[c], per_qubit_depth[t]) + 1
        per_qubit_depth[c] = new_d
        per_qubit_depth[t] = new_d
        clifford_ops.append(("CNOT", c, t))
        cnt.num_clifford_ops += 1
        cnt.num_2q_ops += 1
        op_str = f"CNOT({c},{t})"
        _snapshot("clifford_2q", op_str, pivot_idx)
        if config.max_depth is not None and new_d > config.max_depth:
            return False
        return True

    for r in range(k):
        # ── Step 1: choose pivot row ───────────────────────────────────────────
        valid_rows = [i for i in range(r, k) if _nonfrozen_support(i)]

        if not valid_rows:
            return _fail("no_valid_pivot_row")

        if config.prefer_low_weight_rows:
            best_row = min(valid_rows, key=lambda i: (len(_nonfrozen_support(i)), i))
        else:
            best_row = valid_rows[0]

        if config.allow_row_swaps and best_row != r:
            row_swap(H, R, r, best_row)
            cnt.num_row_ops += 1
            _snapshot("row_swap", f"row_swap({r},{best_row})", r)

        # ── Step 2: choose pivot qubit ─────────────────────────────────────────
        nonfrozen_supp = _nonfrozen_support(r)

        if not nonfrozen_supp:
            return _fail("no_valid_pivot_qubit")

        if config.prefer_low_depth_pivots:
            pivot_q = min(nonfrozen_supp, key=lambda q: (per_qubit_depth[q], q))
        else:
            pivot_q = nonfrozen_supp[0]

        # ── Step 3: convert pivot entry at pivot_q to Z ───────────────────────
        entry = pauli_entry(H[r], pivot_q, n)
        if entry == "X":
            apply_H_column(H, pivot_q, n)
            if not _add_1q(pivot_q, ("H", pivot_q), r):
                return _fail("depth_budget_exceeded")
        elif entry == "Y":
            apply_S_column(H, pivot_q, n)
            if not _add_1q(pivot_q, ("S", pivot_q), r):
                return _fail("depth_budget_exceeded")
            apply_H_column(H, pivot_q, n)
            if not _add_1q(pivot_q, ("H", pivot_q), r):
                return _fail("depth_budget_exceeded")
        # "Z": nothing to do

        # ── Step 4: clear extra support from pivot row ─────────────────────────
        extra = [q for q in nonfrozen_supp if q != pivot_q]
        extra.sort(key=lambda q: (per_qubit_depth[q], q))

        for p in extra:
            p_entry = pauli_entry(H[r], p, n)

            if p_entry == "I":
                continue

            # 4a: convert p entry to Z
            if p_entry == "X":
                apply_H_column(H, p, n)
                if not _add_1q(p, ("H", p), r):
                    return _fail("depth_budget_exceeded")
            elif p_entry == "Y":
                apply_S_column(H, p, n)
                if not _add_1q(p, ("S", p), r):
                    return _fail("depth_budget_exceeded")
                apply_H_column(H, p, n)
                if not _add_1q(p, ("H", p), r):
                    return _fail("depth_budget_exceeded")

            # 4b: CNOT(p → pivot_q) clears Z_p from pivot row
            apply_CNOT_column(H, p, pivot_q, n)
            if not _add_cnot(p, pivot_q, r):
                return _fail("depth_budget_exceeded")

        # ── Step 5: assert non-frozen support of row r is exactly [pivot_q] ───
        row_supp = support(H[r], n)
        nonfrozen_row_supp = [q for q in row_supp if q not in permanent_frozen]
        if nonfrozen_row_supp != [pivot_q]:
            return _fail("pivot_row_not_canonical")

        # ── Step 6: clear pivot_q from all other rows via row operations ───────
        for j in range(k):
            if j == r:
                continue
            j_entry = pauli_entry(H[j], pivot_q, n)
            if j_entry == "Z":
                row_add(H, R, j, r)
                cnt.num_row_ops += 1
                _snapshot("row_add", f"row_add({j},{r})", r)
            elif j_entry != "I":
                return _fail("commutation_invariant_broken")

        pivot_qubits.append(pivot_q)
        pivot_rows.append(r)
        frozen.add(pivot_q)

        _snapshot("pivot_complete", f"pivot_complete(row={r},q={pivot_q})", r)

    # ── Compute outcome_map ────────────────────────────────────────────────────
    outcome_map = None
    if config.track_row_map and k > 0:
        try:
            outcome_map = _gf2_inverse(R)
        except Exception:
            outcome_map = None

    # ── Final snapshot ─────────────────────────────────────────────────────────
    _snapshot("final", "final", None)

    return _build_result(True, None, H.copy(), outcome_map)


# ── Export helpers ─────────────────────────────────────────────────────────────

def trajectory_to_dataframe(result: CanonicalizationTrajectoryResult):
    """Return a pandas DataFrame (if available) or list of dicts.

    Scalar columns only — H_snapshot and per_qubit_depth are excluded.
    """
    cols = [
        "step_index", "pivot_index", "operation_type", "operation",
        "tier_id", "tier_name", "is_regular", "is_commuting",
        "estimated_space", "estimated_time_rounds", "estimated_spacetime_volume",
        "clifford_depth_so_far", "num_row_ops_so_far", "num_clifford_ops_so_far",
        "num_1q_ops_so_far", "num_2q_ops_so_far",
        "max_generator_weight", "mean_generator_weight",
        "max_qubit_load", "mean_qubit_load",
        "active_logical_qubits", "active_ancilla_qubits", "total_nonidentity_terms",
    ]
    rows = []
    for rec in result.records:
        rows.append({c: getattr(rec, c) for c in cols})
    try:
        import pandas as pd
        return pd.DataFrame(rows, columns=cols)
    except ImportError:
        return rows


def save_trajectory_csv(result: CanonicalizationTrajectoryResult, path: str) -> None:
    """Save scalar trajectory data to CSV.  H_snapshots are not included."""
    data = trajectory_to_dataframe(result)
    try:
        import pandas as pd
        if isinstance(data, pd.DataFrame):
            data.to_csv(path, index=False)
            return
    except ImportError:
        pass
    import csv
    if not data:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        writer.writeheader()
        writer.writerows(data)


def _json_float(v: float):
    """Convert float to a JSON-safe value (stringify inf/nan)."""
    if math.isinf(v) or math.isnan(v):
        return str(v)
    return v


def save_trajectory_json(result: CanonicalizationTrajectoryResult, path: str) -> None:
    """Save full trajectory to JSON, including H_snapshots as nested lists."""
    import json
    out = {
        "success": result.success,
        "reason": result.reason,
        "final_depth": result.final_depth,
        "final_space": _json_float(result.final_space) if result.final_space is not None else None,
        "final_time_rounds": _json_float(result.final_time_rounds) if result.final_time_rounds is not None else None,
        "final_spacetime_volume": _json_float(result.final_spacetime_volume) if result.final_spacetime_volume is not None else None,
        "max_space_along_path": _json_float(result.max_space_along_path) if result.max_space_along_path is not None else None,
        "max_time_along_path": _json_float(result.max_time_along_path) if result.max_time_along_path is not None else None,
        "max_spacetime_along_path": _json_float(result.max_spacetime_along_path) if result.max_spacetime_along_path is not None else None,
        "num_tier0_steps": result.num_tier0_steps,
        "num_tier1_steps": result.num_tier1_steps,
        "num_tier2_steps": result.num_tier2_steps,
        "num_tier3_steps": result.num_tier3_steps,
        "records": [
            {
                "step_index": r.step_index,
                "pivot_index": r.pivot_index,
                "operation_type": r.operation_type,
                "operation": r.operation,
                "H_snapshot": r.H_snapshot.tolist(),
                "tier_id": r.tier_id,
                "tier_name": r.tier_name,
                "is_regular": r.is_regular,
                "is_commuting": r.is_commuting,
                "estimated_space": _json_float(r.estimated_space),
                "estimated_time_rounds": _json_float(r.estimated_time_rounds),
                "estimated_spacetime_volume": _json_float(r.estimated_spacetime_volume),
                "clifford_depth_so_far": r.clifford_depth_so_far,
                "per_qubit_depth": r.per_qubit_depth,
                "num_row_ops_so_far": r.num_row_ops_so_far,
                "num_clifford_ops_so_far": r.num_clifford_ops_so_far,
                "num_1q_ops_so_far": r.num_1q_ops_so_far,
                "num_2q_ops_so_far": r.num_2q_ops_so_far,
                "max_generator_weight": r.max_generator_weight,
                "mean_generator_weight": r.mean_generator_weight,
                "max_qubit_load": r.max_qubit_load,
                "mean_qubit_load": r.mean_qubit_load,
                "active_logical_qubits": r.active_logical_qubits,
                "active_ancilla_qubits": r.active_ancilla_qubits,
                "total_nonidentity_terms": r.total_nonidentity_terms,
                "notes": r.notes,
            }
            for r in result.records
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


# ── Plotting ───────────────────────────────────────────────────────────────────

TIER_COLORS = {-1: "#888888", 0: "#54A24B", 1: "#4C78A8", 2: "#F58518", 3: "#E45756"}
TIER_MARKERS = {-1: "x", 0: "o", 1: "s", 2: "^", 3: "D"}


def plot_space_time_trajectory(
    result: CanonicalizationTrajectoryResult,
    output_path=None,
    show: bool = False,
) -> None:
    """Plot space vs time for each step, coloured and shaped by tier.

    x = estimated_time_rounds, y = estimated_space.
    Points are annotated with their step_index.
    Requires matplotlib; silently returns if unavailable.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_facecolor("#FAFAFA")

    for rec in result.records:
        if math.isinf(rec.estimated_space) or math.isinf(rec.estimated_time_rounds):
            continue
        color = TIER_COLORS.get(rec.tier_id, "#333333")
        marker = TIER_MARKERS.get(rec.tier_id, "o")
        ax.scatter(
            rec.estimated_time_rounds, rec.estimated_space,
            color=color, marker=marker, s=60, zorder=3,
        )
        ax.annotate(
            str(rec.step_index),
            (rec.estimated_time_rounds, rec.estimated_space),
            fontsize=7, ha="left", va="bottom", color=color,
        )

    ax.set_xlabel("Estimated time rounds", fontsize=11)
    ax.set_ylabel("Estimated space (logical qubits)", fontsize=11)
    ax.set_title(
        "Canonicalization Trajectory: Space vs Time",
        fontsize=13, fontweight="bold",
    )
    legend_handles = [
        mpatches.Patch(
            color=TIER_COLORS[t],
            label=f"Tier {t}" if t >= 0 else "Invalid",
        )
        for t in sorted(TIER_COLORS)
    ]
    ax.legend(handles=legend_handles, fontsize=9)
    ax.grid(alpha=0.3, zorder=0)
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_spacetime_vs_step(
    result: CanonicalizationTrajectoryResult,
    output_path=None,
    show: bool = False,
) -> None:
    """Plot space-time volume vs step index, coloured and shaped by tier.

    Requires matplotlib; silently returns if unavailable.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_facecolor("#FAFAFA")

    xs, ys, colors, markers = [], [], [], []
    for rec in result.records:
        if math.isinf(rec.estimated_spacetime_volume):
            continue
        xs.append(rec.step_index)
        ys.append(rec.estimated_spacetime_volume)
        colors.append(TIER_COLORS.get(rec.tier_id, "#333333"))
        markers.append(TIER_MARKERS.get(rec.tier_id, "o"))

    if xs:
        ax.plot(xs, ys, color="#CCCCCC", lw=1.0, zorder=1)
    for x, y, c, m in zip(xs, ys, colors, markers):
        ax.scatter(x, y, color=c, marker=m, s=50, zorder=3)

    ax.set_xlabel("Step index", fontsize=11)
    ax.set_ylabel("Space × Time volume", fontsize=11)
    ax.set_title(
        "Canonicalization Trajectory: Space-Time Volume vs Step",
        fontsize=13, fontweight="bold",
    )
    legend_handles = [
        mpatches.Patch(
            color=TIER_COLORS[t],
            label=f"Tier {t}" if t >= 0 else "Invalid",
        )
        for t in sorted(TIER_COLORS)
    ]
    ax.legend(handles=legend_handles, fontsize=9)
    ax.grid(alpha=0.3, zorder=0)
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


# ── Integration hook ───────────────────────────────────────────────────────────

def evaluate_canonicalization_candidate(
    H: np.ndarray,
    num_qubits: int,
    max_depth: int,
    surgery_cost_config: SurgeryCostConfig,
    logical_qubit_indices=None,
    ancilla_qubit_indices=None,
) -> dict:
    """Run the trajectory with a depth budget and return a summary dict.

    Intended as an integration hook for comparing canonicalization candidates.
    """
    cfg = GreedyCanonicalizationConfig(max_depth=max_depth)
    result = trace_greedy_canonicalization(
        H, num_qubits,
        canonicalization_config=cfg,
        surgery_cost_config=surgery_cost_config,
        logical_qubit_indices=logical_qubit_indices,
        ancilla_qubit_indices=ancilla_qubit_indices,
        record_every_operation=False,
    )

    initial = result.records[0] if result.records else None
    final = result.records[-1] if result.records else None

    num_row = final.num_row_ops_so_far if final else 0
    num_cliff = final.num_clifford_ops_so_far if final else 0
    num_1q = final.num_1q_ops_so_far if final else 0
    num_2q = final.num_2q_ops_so_far if final else 0

    return {
        "success": result.success,
        "reason": result.reason,
        "final_depth": result.final_depth,
        "initial_tier_id": initial.tier_id if initial else -1,
        "initial_tier_name": initial.tier_name if initial else "unknown",
        "final_tier_id": final.tier_id if final else -1,
        "final_tier_name": final.tier_name if final else "unknown",
        "max_space_along_path": result.max_space_along_path,
        "max_time_along_path": result.max_time_along_path,
        "max_spacetime_along_path": result.max_spacetime_along_path,
        "final_space": result.final_space,
        "final_time_rounds": result.final_time_rounds,
        "final_spacetime_volume": result.final_spacetime_volume,
        "num_steps": len(result.records),
        "num_tier0_steps": result.num_tier0_steps,
        "num_tier1_steps": result.num_tier1_steps,
        "num_tier2_steps": result.num_tier2_steps,
        "num_tier3_steps": result.num_tier3_steps,
        "num_row_ops": num_row,
        "num_clifford_ops": num_cliff,
        "num_1q_ops": num_1q,
        "num_2q_ops": num_2q,
    }

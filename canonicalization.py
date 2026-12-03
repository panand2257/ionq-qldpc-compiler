"""
canonicalization.py — Greedy canonicalization of a commuting PPM clique.

Reduces k mutually-commuting PPM generators, given as rows of a binary
symplectic matrix H = [Hx | Hz] of shape (k, 2*n), to canonical single-Z
generators using:

  * Row operations  (GF(2) row additions) — generator basis changes, no depth.
  * Column operations (H, S, CNOT)       — Clifford conjugations, add depth.

Invariant maintained throughout:

    H_current = R @ H_initial @ (accumulated column ops)   (over GF(2))

where R is the row-operation map and column ops are tracked via clifford_ops.

Public API
----------
greedy_canonicalize_ppm_clique(H, num_qubits, config) -> GreedyCanonicalizationResult
demo_greedy_canonicalization()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Reuse GF(2) utilities already in the repo
from clique_shuffler import gf2_rank, gf2_inverse as _gf2_inverse


# ── Public re-exports ──────────────────────────────────────────────────────────

def gf2_inverse(M: np.ndarray) -> np.ndarray:
    """GF(2) inverse of a square invertible matrix (delegates to clique_shuffler)."""
    return _gf2_inverse(M)


# ── Config / Result dataclasses ────────────────────────────────────────────────

@dataclass
class GreedyCanonicalizationConfig:
    max_depth: int | None = None
    prefer_low_weight_rows: bool = True
    prefer_low_depth_pivots: bool = True
    allow_row_swaps: bool = True
    validate_commutation: bool = True
    validate_independent_rows: bool = True
    track_row_map: bool = True
    frozen_qubit_indices: frozenset = frozenset()
    # Qubits that must never be touched by column operations (H, S, CNOT) or
    # selected as pivot qubits.  Pass frozenset(ancilla_qubit_indices) to
    # prevent Clifford gates from acting on magic-state ancilla qubits.
    # These qubits may still appear in the support of canonical rows (as Z
    # entries carried through row operations) — that is intentional and
    # physically correct.
    verbose: bool = False


@dataclass
class GreedyCanonicalizationResult:
    success: bool
    reason: str | None

    H_initial: np.ndarray
    H_reduced: np.ndarray

    row_map: np.ndarray
    # row_map R satisfies H_reduced = R @ H_initial (mod 2) when no column ops are
    # needed; in the general case R encodes only the row-operation component while
    # clifford_ops encodes the column-operation component.

    clifford_ops: list
    # List of tuples:  ("H", q)  |  ("S", q)  |  ("CNOT", control, target)

    depth: int
    per_qubit_depth: list

    pivot_qubits: list
    pivot_rows: list

    outcome_map: np.ndarray | None
    # GF(2) inverse of row_map, i.e. R^{-1}.  None when row_map is singular
    # (should not happen for valid independent inputs).


# ── Low-level symplectic helpers ───────────────────────────────────────────────

def symplectic_product(row_a: np.ndarray, row_b: np.ndarray, n: int) -> int:
    """
    Symplectic inner product of two binary Pauli rows of length 2n.

    Returns 0 if the corresponding Paulis commute, 1 if they anticommute.
    """
    ax = row_a[:n].astype(np.int64)
    az = row_a[n:].astype(np.int64)
    bx = row_b[:n].astype(np.int64)
    bz = row_b[n:].astype(np.int64)
    return int((np.dot(ax, bz) + np.dot(az, bx)) % 2)


def validate_commuting(H: np.ndarray, n: int) -> bool:
    """Return True iff all rows of H commute pairwise."""
    k = H.shape[0]
    for i in range(k):
        for j in range(i + 1, k):
            if symplectic_product(H[i], H[j], n) != 0:
                return False
    return True


def is_regular(H: np.ndarray, n: int) -> bool:
    """Return True iff the clique is symplectically regular.

    A clique is regular iff  u_i · v_j = 0 (mod 2)  for every ordered pair
    i != j, where row i of H is (u_i | v_i) over all n qubits (data + ancilla).

    This is strictly stronger than commutativity.  Commutativity requires
    u_i·v_j + u_j·v_i = 0; regularity requires each cross-term to be zero
    individually.  A commuting pair with u_i·v_j = u_j·v_i = 1 (e.g. XZ / ZX)
    is commuting but NOT regular.

    Computed as: cross = H_x @ H_z^T mod 2; regular iff all off-diagonal
    entries of cross are 0.
    """
    k = H.shape[0]
    if k <= 1:
        return True
    H_x = H[:, :n].astype(np.int64)
    H_z = H[:, n:2 * n].astype(np.int64)
    cross = (H_x @ H_z.T) % 2
    np.fill_diagonal(cross, 0)
    return bool(np.all(cross == 0))


def validate_independent_rows(H: np.ndarray) -> bool:
    """Return True iff the rows of H are linearly independent over GF(2)."""
    return gf2_rank(H) == H.shape[0]


def pauli_entry(row: np.ndarray, q: int, n: int) -> str:
    """Return 'I', 'X', 'Y', or 'Z' for qubit q in binary row [x|z] of length 2n."""
    x = int(row[q])
    z = int(row[n + q])
    return ("I", "X", "Z", "Y")[z * 2 + x]
    # x=0,z=0→"I"; x=1,z=0→"X"; x=0,z=1→"Z"; x=1,z=1→"Y"


def pauli_weight(row: np.ndarray, n: int) -> int:
    """Number of non-identity Pauli entries in a binary row [x|z] of length 2n."""
    return int(np.sum((row[:n] | row[n:]).astype(bool)))


def support(row: np.ndarray, n: int) -> list[int]:
    """Sorted list of qubit indices where the Pauli entry is non-identity."""
    return [q for q in range(n) if row[q] or row[n + q]]


# ── Column operations (Clifford conjugations, act on all rows) ─────────────────

def apply_H_column(H: np.ndarray, q: int, n: int) -> None:
    """H gate on qubit q: swap x_q ↔ z_q for every row (in-place)."""
    tmp = H[:, q].copy()
    H[:, q] = H[:, n + q]
    H[:, n + q] = tmp


def apply_S_column(H: np.ndarray, q: int, n: int) -> None:
    """S gate on qubit q: z_q ^= x_q for every row (in-place).

    Mapping: X→Y, Y→X, Z→Z  (symplectic, phases ignored).
    """
    H[:, n + q] ^= H[:, q]


def apply_CNOT_column(H: np.ndarray, control: int, target: int, n: int) -> None:
    """CNOT(control→target) column operation (in-place).

    Row-vector Clifford convention:
        x_target ^= x_control   (X propagates forward to target)
        z_control ^= z_target   (Z propagates backward to control)
    """
    H[:, target] ^= H[:, control]
    H[:, n + control] ^= H[:, n + target]


# ── Row operations (GF(2) row algebra, do not add depth) ──────────────────────

def row_swap(H: np.ndarray, R: np.ndarray, i: int, j: int) -> None:
    """Swap rows i and j in H and R (in-place)."""
    H[[i, j]] = H[[j, i]]
    R[[i, j]] = R[[j, i]]


def row_add(H: np.ndarray, R: np.ndarray, target: int, source: int) -> None:
    """H[target] ^= H[source]; R[target] ^= R[source]  (GF(2), in-place)."""
    H[target] ^= H[source]
    R[target] ^= R[source]


# ── Main canonicalization function ─────────────────────────────────────────────

def greedy_canonicalize_ppm_clique(
    H: np.ndarray,
    num_qubits: int,
    config: GreedyCanonicalizationConfig | None = None,
) -> GreedyCanonicalizationResult:
    """
    Greedy canonicalization of a commuting PPM clique.

    Reduces H (shape k × 2n, entries 0/1) to a matrix whose k rows are
    single-qubit Z generators on distinct pivot qubits, using row operations
    and Clifford column operations.

    Parameters
    ----------
    H : np.ndarray, shape (k, 2*num_qubits), dtype uint8 (or any int)
        Binary symplectic matrix [Hx | Hz].  Columns 0..n-1 are X bits,
        columns n..2n-1 are Z bits.
    num_qubits : int
        Number of qubits n.
    config : GreedyCanonicalizationConfig | None
        Algorithm knobs; uses defaults if None.

    Returns
    -------
    GreedyCanonicalizationResult
        success=True  when all k rows are reduced to single-Z generators.
        success=False when validation fails or the depth budget is exceeded.
    """
    if config is None:
        config = GreedyCanonicalizationConfig()

    n = num_qubits
    H = np.array(H, dtype=np.uint8)
    k = H.shape[0]

    if H.ndim != 2 or H.shape[1] != 2 * n:
        raise ValueError(
            f"H must have shape (k, 2*num_qubits); got {H.shape} with num_qubits={n}"
        )

    H_initial = H.copy()

    # ── Input validation ───────────────────────────────────────────────────────
    if config.validate_commutation and not validate_commuting(H, n):
        return _failure(
            "noncommuting_input", H_initial, H,
            np.eye(k, dtype=np.uint8), [], [0] * n, [], [],
        )

    if config.validate_independent_rows and not validate_independent_rows(H):
        return _failure(
            "dependent_rows", H_initial, H,
            np.eye(k, dtype=np.uint8), [], [0] * n, [], [],
        )

    # ── State ──────────────────────────────────────────────────────────────────
    # permanent_frozen: qubits that must never receive column ops (e.g. ancillas)
    permanent_frozen: frozenset = frozenset(config.frozen_qubit_indices)
    R: np.ndarray = np.eye(k, dtype=np.uint8)
    clifford_ops: list = []
    per_qubit_depth: list[int] = [0] * n
    pivot_qubits: list[int] = []
    pivot_rows: list[int] = []
    frozen: set[int] = set(permanent_frozen)  # grows as pivots are canonicalized

    # ── Helpers (closures over local state) ────────────────────────────────────

    def _depth() -> int:
        return max(per_qubit_depth) if per_qubit_depth else 0

    def _add_1q(q: int, op: tuple) -> bool:
        """Apply a single-qubit Clifford column op; return False on depth overrun."""
        clifford_ops.append(op)
        per_qubit_depth[q] += 1
        if config.max_depth is not None and per_qubit_depth[q] > config.max_depth:
            return False
        return True

    def _add_cnot(c: int, t: int) -> bool:
        """Apply CNOT column op; return False on depth overrun."""
        new_d = max(per_qubit_depth[c], per_qubit_depth[t]) + 1
        per_qubit_depth[c] = new_d
        per_qubit_depth[t] = new_d
        clifford_ops.append(("CNOT", c, t))
        if config.max_depth is not None and new_d > config.max_depth:
            return False
        return True

    def _make_fail(reason: str) -> GreedyCanonicalizationResult:
        return _failure(
            reason, H_initial, H, R, clifford_ops,
            per_qubit_depth, pivot_qubits, pivot_rows,
        )

    # ── Main pivot loop ────────────────────────────────────────────────────────
    for r in range(k):
        # ── Step 1: choose pivot row ──────────────────────────────────────────
        #    Among rows i >= r that have at least one non-frozen support qubit.
        def _nonfrozen_support(i: int) -> list[int]:
            return [q for q in support(H[i], n) if q not in frozen]

        valid_rows = [i for i in range(r, k) if _nonfrozen_support(i)]

        if not valid_rows:
            # Rows are not independent (shouldn't happen after validation)
            return _make_fail("no_valid_pivot_row")

        if config.prefer_low_weight_rows:
            best_row = min(valid_rows, key=lambda i: (len(_nonfrozen_support(i)), i))
        else:
            best_row = valid_rows[0]

        if config.allow_row_swaps and best_row != r:
            row_swap(H, R, r, best_row)
            if config.verbose:
                print(f"[canonicalize] row {r}: swapped with row {best_row}")

        # ── Step 2: choose pivot qubit ────────────────────────────────────────
        nonfrozen_supp = _nonfrozen_support(r)
        if not nonfrozen_supp:
            return _make_fail("no_valid_pivot_qubit")

        if config.prefer_low_depth_pivots:
            pivot_q = min(nonfrozen_supp, key=lambda q: (per_qubit_depth[q], q))
        else:
            pivot_q = nonfrozen_supp[0]

        if config.verbose:
            print(
                f"[canonicalize] row {r}: pivot_q={pivot_q}  "
                f"entry={pauli_entry(H[r], pivot_q, n)}  "
                f"support={nonfrozen_supp}"
            )

        # ── Step 3: convert pivot entry at pivot_q to Z ───────────────────────
        entry = pauli_entry(H[r], pivot_q, n)
        if entry == "X":
            apply_H_column(H, pivot_q, n)
            if not _add_1q(pivot_q, ("H", pivot_q)):
                return _make_fail("depth_budget_exceeded")
        elif entry == "Y":
            apply_S_column(H, pivot_q, n)
            if not _add_1q(pivot_q, ("S", pivot_q)):
                return _make_fail("depth_budget_exceeded")
            apply_H_column(H, pivot_q, n)
            if not _add_1q(pivot_q, ("H", pivot_q)):
                return _make_fail("depth_budget_exceeded")
        # "Z": nothing to do

        # ── Step 4: clear all other support from pivot row r ─────────────────
        #    Extra = non-frozen, non-pivot_q support (computed BEFORE column ops
        #    because those ops never add new support in the pivot row).
        extra = [q for q in nonfrozen_supp if q != pivot_q]

        # Process in order of increasing current depth (greedy depth heuristic)
        extra.sort(key=lambda q: (per_qubit_depth[q], q))

        for p in extra:
            p_entry = pauli_entry(H[r], p, n)  # re-read from current H

            if p_entry == "I":
                continue  # cleared by a prior column op (defensive)

            # 4a: convert entry at p in ALL rows to Z_p
            if p_entry == "X":
                apply_H_column(H, p, n)
                if not _add_1q(p, ("H", p)):
                    return _make_fail("depth_budget_exceeded")
            elif p_entry == "Y":
                apply_S_column(H, p, n)
                if not _add_1q(p, ("S", p)):
                    return _make_fail("depth_budget_exceeded")
                apply_H_column(H, p, n)
                if not _add_1q(p, ("H", p)):
                    return _make_fail("depth_budget_exceeded")
            # "Z": already Z, no conversion

            # 4b: CNOT(p → pivot_q) clears Z_p from row r
            #     (z_p[r] = 1, z_pivot_q[r] = 1  →  z_p[r] = 1 XOR 1 = 0)
            apply_CNOT_column(H, p, pivot_q, n)
            if not _add_cnot(p, pivot_q):
                return _make_fail("depth_budget_exceeded")

        # ── Step 5: assert non-frozen support of row r is exactly [pivot_q] ──
        # Permanently frozen qubits (ancillas) may still carry Z entries — that
        # is correct: they are not pivot candidates and no column op clears them.
        row_supp = support(H[r], n)
        nonfrozen_row_supp = [q for q in row_supp if q not in permanent_frozen]
        if nonfrozen_row_supp != [pivot_q]:
            return _make_fail("pivot_row_not_canonical")

        # ── Step 6: clear pivot_q from all other rows via row operations ──────
        for j in range(k):
            if j == r:
                continue
            j_entry = pauli_entry(H[j], pivot_q, n)
            if j_entry == "Z":
                row_add(H, R, j, r)
            elif j_entry != "I":
                # Pairwise commutation guarantees this cannot happen for valid inputs
                return _make_fail("commutation_invariant_broken")

        pivot_qubits.append(pivot_q)
        pivot_rows.append(r)
        frozen.add(pivot_q)

        if config.verbose:
            print(
                f"[canonicalize]   → done  pivot_q={pivot_q}  depth={_depth()}"
            )

    # ── Compute outcome_map = R^{-1} ──────────────────────────────────────────
    outcome_map: np.ndarray | None = None
    if config.track_row_map and k > 0:
        try:
            outcome_map = _gf2_inverse(R)
        except Exception:
            outcome_map = None

    return GreedyCanonicalizationResult(
        success=True,
        reason=None,
        H_initial=H_initial,
        H_reduced=H.copy(),
        row_map=R.copy(),
        clifford_ops=list(clifford_ops),
        depth=_depth(),
        per_qubit_depth=list(per_qubit_depth),
        pivot_qubits=list(pivot_qubits),
        pivot_rows=list(pivot_rows),
        outcome_map=outcome_map,
    )


# ── Module-level failure constructor (not a method — avoids closure capture) ──

def _failure(
    reason: str,
    H_initial: np.ndarray,
    H_current: np.ndarray,
    R: np.ndarray,
    clifford_ops: list,
    per_qubit_depth: list,
    pivot_qubits: list,
    pivot_rows: list,
) -> GreedyCanonicalizationResult:
    k = H_initial.shape[0]
    depth = max(per_qubit_depth) if per_qubit_depth else 0
    return GreedyCanonicalizationResult(
        success=False,
        reason=reason,
        H_initial=H_initial,
        H_reduced=H_current.copy(),
        row_map=R.copy(),
        clifford_ops=list(clifford_ops),
        depth=depth,
        per_qubit_depth=list(per_qubit_depth),
        pivot_qubits=list(pivot_qubits),
        pivot_rows=list(pivot_rows),
        outcome_map=None,
    )


# ── Demo ───────────────────────────────────────────────────────────────────────

def demo_greedy_canonicalization() -> None:
    """Print a demonstration of the greedy canonicalization algorithm.

    Uses a 2-generator commuting clique on 5 qubits (q0..q4 = q1,q2,q3,a1,a2)
    matching the pipeline's toffoli3 PPM pattern.
    """
    n = 5
    # M1 = X_0 Z_1 Z_3  (X on data q0, Z on data q1, Z on ancilla q3)
    # M2 = X_0 Z_2 Z_4
    H = np.array([
        [1, 0, 0, 0, 0,  0, 1, 0, 1, 0],
        [1, 0, 0, 0, 0,  0, 0, 1, 0, 1],
    ], dtype=np.uint8)

    def _row_to_str(row: np.ndarray) -> str:
        labels = ["I", "X", "Z", "Y"]
        return "".join(labels[int(row[n + q]) * 2 + int(row[q])] for q in range(n))

    print("=== Greedy PPM Clique Canonicalization Demo ===")
    print(f"Qubits: {n}")
    print("Input clique (Pauli strings):")
    for i, row in enumerate(H):
        print(f"  G{i+1} = {_row_to_str(row)}")

    cfg = GreedyCanonicalizationConfig(verbose=False)
    res = greedy_canonicalize_ppm_clique(H, n, cfg)

    print(f"\nsuccess : {res.success}  reason : {res.reason}")
    print(f"depth   : {res.depth}  per-qubit : {res.per_qubit_depth}")
    print(f"pivots  : qubits={res.pivot_qubits}  rows={res.pivot_rows}")
    print("\nReduced clique (Pauli strings):")
    for i, row in enumerate(res.H_reduced):
        print(f"  R{i+1} = {_row_to_str(row)}")
    print("\nClifford ops:")
    for op in res.clifford_ops:
        print(f"  {op}")
    print("\nRow map R (H_reduced = R @ H_initial, ignoring column ops):")
    print(res.row_map)
    print("\nOutcome map R^{-1}:")
    print(res.outcome_map)


if __name__ == "__main__":
    demo_greedy_canonicalization()

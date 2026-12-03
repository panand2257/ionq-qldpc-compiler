"""clique_shuffler.py

Post-CP-SAT clique shuffler pass.

For each layer in a CP-SAT schedule, finds an invertible matrix A in GL(k, GF(2))
such that the transformed PPM generator basis is physically port-feasible — i.e.,
per-qubit X-port and Z-port loads stay within hardware budgets.

Mathematical background::

    Each CP-SAT layer L contains k T-like PPRs with Pauli words P_1, ..., P_k
    on n_data_qubits data qubits.  The PPM generators are M_i = P_i ⊗ Z_{a_i}.

    A basis change A ∈ GL(k, GF(2)) replaces M_r' = ∏_{i: A[r,i]=1} M_i.
    In matrix form (all mod 2):

        Hx_shuf = A @ Hx          (X-component of data Paulis)
        Hz_shuf = A @ Hz          (Z-component of data Paulis)
        Hz_anc  = A               (ancilla Z-component)

    Port loads:
        data_x_load[q] = sum_r Hx_shuf[r, q]
        data_z_load[q] = sum_r Hz_shuf[r, q]
        ancilla_z_load[j] = column-weight of A[:, j]

    Feasibility:
        data_x_load[q] <= x_port_budget  for all q
        data_z_load[q] <= z_port_budget  for all q
        ancilla_z_load[j] <= ancilla_port_budget  for all j

    Outcome reconstruction:
        s_orig = A_inv @ (s_tilde XOR sign_offset) mod 2

Usage::

    from clique_shuffler import CliqueShuffleConfig, shuffle_schedule_layers
    from clique_shuffler import evaluate_schedules_with_shuffling

    cfg = CliqueShuffleConfig(x_port_budget=2, z_port_budget=2)
    report = shuffle_schedule_layers(schedule_result, n_data_qubits=6, config=cfg)
    print(report.summary())
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from first_pass_ppr import PPR
from cp_sat_scheduler import CPSATScheduleResult, ScheduledTPPR


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class CliqueShuffleConfig:
    """Configuration for the clique shuffler.

    method              : "greedy" (default), "exact", or "auto" (exact for k<=6).
    x_port_budget       : Max X-port load per data qubit per cycle.
    z_port_budget       : Max Z-port load per data qubit per cycle.
    ancilla_port_budget : Max Z-port load per ancilla qubit per cycle.
    max_row_weight      : Max Hamming weight of any row in A (exact method only).
    overload_weight     : Penalty per unit of port overload.
    maxload_weight      : Penalty for the maximum per-qubit load.
    total_data_weight_weight : Coefficient for total data Pauli weight term.
    ancilla_weight_weight    : Coefficient for total ancilla Z weight term.
    greedy_restarts          : Number of random restarts for greedy search.
    greedy_max_iterations    : Max row-op iterations per restart.
    """
    method: str = "greedy"

    x_port_budget: int = 2
    z_port_budget: int = 2
    ancilla_port_budget: int = 2

    max_row_weight: int = 4
    overload_weight: float = 1000.0
    maxload_weight: float = 10.0
    total_data_weight_weight: float = 1.0
    ancilla_weight_weight: float = 1.0

    greedy_restarts: int = 3
    greedy_max_iterations: int = 200


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class LayerShuffleResult:
    """Result of shuffling a single CP-SAT layer.

    Fields
    ------
    k               : Number of PPRs in the layer.
    n_data_qubits   : Number of data qubits.
    A               : Invertible k×k GF(2) matrix for the basis change.
    A_inv           : Inverse of A over GF(2).
    Hx_orig / Hz_orig : Original k×n X/Z-component matrices.
    Hx_shuf / Hz_shuf : Shuffled matrices: A @ Hx_orig mod 2.
    data_x_load     : Per-qubit X-port load after shuffling (length n).
    data_z_load     : Per-qubit Z-port load after shuffling (length n).
    ancilla_z_load  : Per-ancilla Z-port load = col weights of A (length k).
    objective       : Scalar objective (lower is better).
    is_feasible     : True if all port loads are within budgets.
    method_used     : "greedy", "exact", or "trivial".
    pauli_words_orig: Original Pauli strings.
    pauli_words_shuf: Shuffled Pauli strings.
    sign_offset     : GF(2) vector of phase bits for outcome reconstruction.
    """
    k: int
    n_data_qubits: int
    A: np.ndarray
    A_inv: np.ndarray
    Hx_orig: np.ndarray
    Hz_orig: np.ndarray
    Hx_shuf: np.ndarray
    Hz_shuf: np.ndarray
    data_x_load: np.ndarray
    data_z_load: np.ndarray
    ancilla_z_load: np.ndarray
    objective: float
    is_feasible: bool
    method_used: str
    pauli_words_orig: list
    pauli_words_shuf: list
    sign_offset: np.ndarray


@dataclass
class ShuffledScheduleReport:
    """Result of shuffling all layers in a CP-SAT schedule.

    Fields
    ------
    layer_results       : {start_cycle: LayerShuffleResult}.
    n_feasible_layers   : Layers where is_feasible=True.
    n_infeasible_layers : Layers where is_feasible=False.
    total_objective     : Sum of per-layer objectives.
    makespan_cycles     : Makespan from the original schedule.
    score               : Composite ranking score (lower is better).
    n_data_qubits       : Data qubit count.
    config              : Config used.
    """
    layer_results: dict
    n_feasible_layers: int
    n_infeasible_layers: int
    total_objective: float
    makespan_cycles: int | None
    score: float
    n_data_qubits: int
    config: CliqueShuffleConfig

    def summary(self) -> str:
        lines = [
            "ShuffledScheduleReport:",
            f"  layers total:      {len(self.layer_results)}",
            f"  feasible layers:   {self.n_feasible_layers}",
            f"  infeasible layers: {self.n_infeasible_layers}",
            f"  total_objective:   {self.total_objective:.2f}",
            f"  makespan_cycles:   {self.makespan_cycles}",
            f"  score:             {self.score:.2f}",
        ]
        return "\n".join(lines)


@dataclass
class BestScheduleResult:
    """Result of evaluating and ranking multiple shuffled schedules.

    Fields
    ------
    ranked_reports   : ShuffledScheduleReports ordered by score (best first).
    ranked_schedules : CPSATScheduleResults in the same order.
    best_report      : Report with the lowest score.
    best_schedule    : Corresponding CPSATScheduleResult.
    n_schedules      : Total number of schedules evaluated.
    """
    ranked_reports: list
    ranked_schedules: list
    best_report: ShuffledScheduleReport | None
    best_schedule: CPSATScheduleResult | None
    n_schedules: int


# ---------------------------------------------------------------------------
# GF(2) utilities
# ---------------------------------------------------------------------------

def matmul_gf2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix-multiply A @ B over GF(2). Inputs must be uint8."""
    return (A.astype(np.int32) @ B.astype(np.int32) % 2).astype(np.uint8)


def gf2_rank(M: np.ndarray) -> int:
    """Return the GF(2) rank of M."""
    mat = M.astype(np.uint8).copy()
    rows, cols = mat.shape
    pivot_row = 0
    for col in range(cols):
        found = -1
        for r in range(pivot_row, rows):
            if mat[r, col]:
                found = r
                break
        if found == -1:
            continue
        mat[[pivot_row, found]] = mat[[found, pivot_row]]
        for r in range(rows):
            if r != pivot_row and mat[r, col]:
                mat[r] = (mat[r] ^ mat[pivot_row])
        pivot_row += 1
    return pivot_row


def gf2_is_invertible(M: np.ndarray) -> bool:
    """Return True if square matrix M is invertible over GF(2)."""
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        return False
    return gf2_rank(M) == M.shape[0]


def gf2_inverse(M: np.ndarray) -> np.ndarray:
    """Return the GF(2) inverse of square matrix M. Raises ValueError if singular."""
    k = M.shape[0]
    if M.shape != (k, k):
        raise ValueError(f"gf2_inverse: expected square matrix, got {M.shape}")
    aug = np.zeros((k, 2 * k), dtype=np.uint8)
    aug[:, :k] = M.astype(np.uint8)
    aug[:, k:] = np.eye(k, dtype=np.uint8)
    for col in range(k):
        found = -1
        for r in range(col, k):
            if aug[r, col]:
                found = r
                break
        if found == -1:
            raise ValueError("gf2_inverse: matrix is singular")
        aug[[col, found]] = aug[[found, col]]
        for r in range(k):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    return aug[:, k:].astype(np.uint8)


def int_to_binary_vector(n: int, k: int) -> np.ndarray:
    """Convert integer n to a GF(2) row vector of length k (LSB = index 0)."""
    return np.array([(n >> i) & 1 for i in range(k)], dtype=np.uint8)


def binary_vector_to_int(v: np.ndarray) -> int:
    """Convert a GF(2) row vector to an integer (LSB = index 0)."""
    result = 0
    for i, bit in enumerate(v):
        if bit:
            result |= (1 << i)
    return result


def row_weight(v: np.ndarray) -> int:
    """Return the Hamming weight of a binary vector."""
    return int(np.sum(v != 0))


# ---------------------------------------------------------------------------
# Pauli encoding
# ---------------------------------------------------------------------------

_PAULI_TO_XZ: dict = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "Y": (1, 1)}
_XZ_TO_PAULI: dict = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}

# Phase exponent mod 4 for P * Q → i^phase * R
_PAULI_MULT_PHASE: dict = {
    ("X", "Y"): 1, ("Y", "X"): 3,
    ("Y", "Z"): 1, ("Z", "Y"): 3,
    ("Z", "X"): 1, ("X", "Z"): 3,
}


def _single_qubit_product_phase(p1: str, p2: str) -> int:
    """Phase exponent mod 4 from p1 * p2 (single-qubit Paulis)."""
    if p1 == "I" or p2 == "I" or p1 == p2:
        return 0
    return _PAULI_MULT_PHASE.get((p1, p2), 0)


def layer_to_Hx_Hz(pauli_words: list, n_data_qubits: int) -> tuple:
    """Convert Pauli words to GF(2) X/Z-component matrices.

    Returns (Hx, Hz) of shape (k, n_data_qubits) with dtype uint8.
    Hx[r, q] = 1 iff row r has X or Y on qubit q.
    Hz[r, q] = 1 iff row r has Z or Y on qubit q.
    """
    k = len(pauli_words)
    Hx = np.zeros((k, n_data_qubits), dtype=np.uint8)
    Hz = np.zeros((k, n_data_qubits), dtype=np.uint8)
    for r, pw in enumerate(pauli_words):
        for q in range(min(len(pw), n_data_qubits)):
            xb, zb = _PAULI_TO_XZ.get(pw[q], (0, 0))
            Hx[r, q] = xb
            Hz[r, q] = zb
    return Hx, Hz


def Hx_Hz_to_pauli_words(Hx: np.ndarray, Hz: np.ndarray) -> list:
    """Convert GF(2) X/Z matrices back to Pauli strings."""
    k, n = Hx.shape
    return [
        "".join(_XZ_TO_PAULI.get((int(Hx[r, q]), int(Hz[r, q])), "I") for q in range(n))
        for r in range(k)
    ]


def compute_sign_offset(pauli_words: list, A: np.ndarray) -> np.ndarray:
    """Compute the GF(2) sign offset vector for outcome reconstruction.

    sign_offset[r] = 1 iff the product of the selected original generators
    has overall phase factor -1 (i.e., total phase exponent mod 4 == 2).

    Parameters
    ----------
    pauli_words : Original k Pauli strings (length = n_data_qubits each).
    A           : k×k GF(2) matrix.
    """
    k = len(pauli_words)
    n = len(pauli_words[0]) if pauli_words else 0
    sign_offset = np.zeros(k, dtype=np.uint8)

    for r in range(k):
        selected = [i for i in range(k) if A[r, i]]
        if len(selected) <= 1:
            continue  # single generator: no phase accumulation

        total_phase = 0
        for q in range(n):
            letters = [
                (pauli_words[i][q] if q < len(pauli_words[i]) else "I")
                for i in selected
            ]
            # Multiply letters left to right, accumulating phase
            current = "I"
            phase = 0
            for letter in letters:
                phase = (phase + _single_qubit_product_phase(current, letter)) % 4
                xc, zc = _PAULI_TO_XZ.get(current, (0, 0))
                xl, zl = _PAULI_TO_XZ.get(letter, (0, 0))
                current = _XZ_TO_PAULI.get((xc ^ xl, zc ^ zl), "I")
            total_phase = (total_phase + phase) % 4

        sign_offset[r] = 1 if total_phase == 2 else 0

    return sign_offset


# ---------------------------------------------------------------------------
# Port-load and objective
# ---------------------------------------------------------------------------

def compute_port_loads(
    Hx: np.ndarray, Hz: np.ndarray, A: np.ndarray
) -> tuple:
    """Return (data_x_load, data_z_load, ancilla_z_load) for basis A.

    data_x_load[q]    = X-port demand on qubit q  (sum over shuffled rows)
    data_z_load[q]    = Z-port demand on qubit q
    ancilla_z_load[j] = Z-port demand on ancilla j = column weight of A
    """
    Hx_shuf = matmul_gf2(A, Hx)
    Hz_shuf = matmul_gf2(A, Hz)
    return (
        Hx_shuf.sum(axis=0).astype(np.uint8),
        Hz_shuf.sum(axis=0).astype(np.uint8),
        A.sum(axis=0).astype(np.uint8),
    )


def compute_shuffled_objective(
    Hx: np.ndarray,
    Hz: np.ndarray,
    A: np.ndarray,
    config: CliqueShuffleConfig,
) -> float:
    """Scalar objective for matrix A given Hx, Hz, and config (lower is better)."""
    data_x_load, data_z_load, ancilla_z_load = compute_port_loads(Hx, Hz, A)
    Hx_shuf = matmul_gf2(A, Hx)
    Hz_shuf = matmul_gf2(A, Hz)

    x_overload = float(np.sum(np.maximum(0, data_x_load.astype(int) - config.x_port_budget)))
    z_overload = float(np.sum(np.maximum(0, data_z_load.astype(int) - config.z_port_budget)))
    a_overload = float(np.sum(np.maximum(0, ancilla_z_load.astype(int) - config.ancilla_port_budget)))
    overload = x_overload + z_overload + a_overload

    max_load = 0.0
    if len(data_x_load):
        max_load = max(max_load, float(data_x_load.max()))
    if len(data_z_load):
        max_load = max(max_load, float(data_z_load.max()))
    if len(ancilla_z_load):
        max_load = max(max_load, float(ancilla_z_load.max()))

    total_data_weight = float(Hx_shuf.sum() + Hz_shuf.sum())
    total_ancilla_weight = float(A.sum())

    return (
        config.overload_weight * overload
        + config.maxload_weight * max_load
        + config.total_data_weight_weight * total_data_weight
        + config.ancilla_weight_weight * total_ancilla_weight
    )


def is_port_feasible(
    Hx: np.ndarray,
    Hz: np.ndarray,
    A: np.ndarray,
    config: CliqueShuffleConfig,
) -> bool:
    """Return True if all port loads are within budgets."""
    dx, dz, az = compute_port_loads(Hx, Hz, A)
    return (
        bool(np.all(dx <= config.x_port_budget))
        and bool(np.all(dz <= config.z_port_budget))
        and bool(np.all(az <= config.ancilla_port_budget))
    )


# ---------------------------------------------------------------------------
# GF(2) basis tracker for DFS
# ---------------------------------------------------------------------------

class _GF2Basis:
    """Maintains a reduced GF(2) basis with O(k^2) try_add/pop operations."""

    def __init__(self, k: int) -> None:
        self._k = k
        self._basis: list = []
        self._stack: list = []  # (op, saved_basis)

    def rank(self) -> int:
        return len(self._basis)

    def try_add(self, v: np.ndarray) -> bool:
        """Reduce v against the basis. If nonzero, add to basis and return True.

        If this returns False the stack is NOT modified; do NOT call pop().
        If this returns True the caller MUST call pop() exactly once to undo.
        """
        reduced = v.copy()
        for b in self._basis:
            lead = int(np.argmax(b)) if b.any() else -1
            if lead >= 0 and reduced[lead]:
                reduced ^= b
        if not reduced.any():
            return False
        # Insert maintaining sorted order by leading-bit position
        saved = [row.copy() for row in self._basis]
        lead = int(np.argmax(reduced))
        new_basis = [row ^ reduced if row[lead] else row.copy() for row in self._basis]
        new_basis.append(reduced.copy())
        new_basis.sort(key=lambda x: int(np.argmax(x)) if x.any() else self._k)
        self._stack.append(saved)
        self._basis = new_basis
        return True

    def pop(self) -> None:
        """Undo the last successful try_add call."""
        self._basis = self._stack.pop()


# ---------------------------------------------------------------------------
# Exact method: DFS over candidate row vectors
# ---------------------------------------------------------------------------

def _enumerate_candidates(k: int, max_weight: int) -> list:
    """All nonzero GF(2) vectors of length k with weight <= max_weight, sorted by weight."""
    candidates = []
    for n in range(1, 2 ** k):
        v = int_to_binary_vector(n, k)
        w = row_weight(v)
        if w <= max_weight:
            candidates.append(v)
    candidates.sort(key=row_weight)
    return candidates


def shuffle_layer_exact_candidate_rows(
    Hx: np.ndarray,
    Hz: np.ndarray,
    config: CliqueShuffleConfig,
) -> tuple:
    """Find best A ∈ GL(k, GF(2)) via DFS over candidate row vectors.

    Practical for k ≤ 6 (2^6 = 64 candidate vectors, 64^6 ≈ 7e10 ordered
    tuples pruned by the rank check — in practice much smaller).
    Returns (best_A, best_objective).
    """
    k = Hx.shape[0]
    if k == 0:
        return np.zeros((0, 0), dtype=np.uint8), 0.0

    A_id = np.eye(k, dtype=np.uint8)
    best_A = A_id.copy()
    best_obj = compute_shuffled_objective(Hx, Hz, best_A, config)

    candidates = _enumerate_candidates(k, config.max_row_weight)
    if not candidates:
        return best_A, best_obj

    basis = _GF2Basis(k)
    current_rows: list = []

    def dfs(row_idx: int) -> None:
        nonlocal best_A, best_obj
        if row_idx == k:
            A = np.array(current_rows, dtype=np.uint8)
            obj = compute_shuffled_objective(Hx, Hz, A, config)
            if obj < best_obj:
                best_obj = obj
                best_A = A.copy()
            return
        for v in candidates:
            if not basis.try_add(v):
                continue
            current_rows.append(v.copy())
            dfs(row_idx + 1)
            current_rows.pop()
            basis.pop()

    dfs(0)
    return best_A, best_obj


# ---------------------------------------------------------------------------
# Greedy method: local row-operation search
# ---------------------------------------------------------------------------

def shuffle_layer_greedy_row_ops(
    Hx: np.ndarray,
    Hz: np.ndarray,
    config: CliqueShuffleConfig,
) -> tuple:
    """Find a good A ∈ GL(k, GF(2)) via greedy row-operation local search.

    Starting from A = I (and random invertible matrices for restarts),
    repeatedly applies the row operation A[i] ^= A[j] that most reduces
    the objective.  Elementary row ops preserve invertibility.
    Returns (best_A, best_objective).
    """
    k = Hx.shape[0]
    if k == 0:
        return np.zeros((0, 0), dtype=np.uint8), 0.0

    best_A = np.eye(k, dtype=np.uint8).copy()
    best_obj = compute_shuffled_objective(Hx, Hz, best_A, config)

    for restart in range(max(1, config.greedy_restarts)):
        if restart == 0:
            A = np.eye(k, dtype=np.uint8).copy()
        else:
            A = np.eye(k, dtype=np.uint8).copy()
            rng = np.random.default_rng(restart * 7919 + 1)
            for _ in range(k * 3):
                i, j = rng.integers(0, k, size=2)
                if i != j:
                    A[i] ^= A[j]

        obj = compute_shuffled_objective(Hx, Hz, A, config)

        for _ in range(config.greedy_max_iterations):
            best_delta = 0.0
            best_ij = None
            for i in range(k):
                for j in range(k):
                    if i == j:
                        continue
                    A[i] ^= A[j]
                    new_obj = compute_shuffled_objective(Hx, Hz, A, config)
                    delta = obj - new_obj
                    if delta > best_delta:
                        best_delta = delta
                        best_ij = (i, j)
                    A[i] ^= A[j]  # undo

            if best_ij is None:
                break
            i, j = best_ij
            A[i] ^= A[j]
            obj = compute_shuffled_objective(Hx, Hz, A, config)

        if obj < best_obj:
            best_obj = obj
            best_A = A.copy()

    return best_A, best_obj


# ---------------------------------------------------------------------------
# Main layer-level API
# ---------------------------------------------------------------------------

def _trivial_result(
    k: int, n: int, Hx: np.ndarray, Hz: np.ndarray,
    config: CliqueShuffleConfig, pauli_words: list,
) -> LayerShuffleResult:
    if k == 0:
        A = np.zeros((0, 0), dtype=np.uint8)
        return LayerShuffleResult(
            k=0, n_data_qubits=n, A=A, A_inv=A,
            Hx_orig=Hx, Hz_orig=Hz, Hx_shuf=Hx, Hz_shuf=Hz,
            data_x_load=np.zeros(n, dtype=np.uint8),
            data_z_load=np.zeros(n, dtype=np.uint8),
            ancilla_z_load=np.zeros(0, dtype=np.uint8),
            objective=0.0, is_feasible=True, method_used="trivial",
            pauli_words_orig=pauli_words, pauli_words_shuf=list(pauli_words),
            sign_offset=np.zeros(0, dtype=np.uint8),
        )
    # k == 1
    A = np.ones((1, 1), dtype=np.uint8)
    dx, dz, az = compute_port_loads(Hx, Hz, A)
    obj = compute_shuffled_objective(Hx, Hz, A, config)
    return LayerShuffleResult(
        k=1, n_data_qubits=n, A=A, A_inv=A,
        Hx_orig=Hx, Hz_orig=Hz, Hx_shuf=Hx.copy(), Hz_shuf=Hz.copy(),
        data_x_load=dx, data_z_load=dz, ancilla_z_load=az,
        objective=obj, is_feasible=is_port_feasible(Hx, Hz, A, config),
        method_used="trivial",
        pauli_words_orig=pauli_words, pauli_words_shuf=list(pauli_words),
        sign_offset=np.zeros(1, dtype=np.uint8),
    )


def shuffle_layer_from_matrices(
    Hx: np.ndarray,
    Hz: np.ndarray,
    config: CliqueShuffleConfig,
    pauli_words_orig: list | None = None,
) -> LayerShuffleResult:
    """Shuffle a single layer given its Hx/Hz matrices.

    Method selection:
        "exact"  — DFS (practical for k ≤ 6)
        "greedy" — local search (scalable for all k)
        "auto"   — exact if k ≤ 6, greedy otherwise

    Returns LayerShuffleResult.
    """
    k = Hx.shape[0]
    n = Hx.shape[1] if Hx.ndim == 2 else 0

    if pauli_words_orig is None:
        pauli_words_orig = Hx_Hz_to_pauli_words(Hx, Hz)

    if k <= 1:
        return _trivial_result(k, n, Hx, Hz, config, pauli_words_orig)

    method = config.method
    if method == "auto":
        method = "exact" if k <= 6 else "greedy"

    if method == "exact":
        A, obj = shuffle_layer_exact_candidate_rows(Hx, Hz, config)
        method_used = "exact"
    else:
        A, obj = shuffle_layer_greedy_row_ops(Hx, Hz, config)
        method_used = "greedy"

    A_inv = gf2_inverse(A)
    Hx_shuf = matmul_gf2(A, Hx)
    Hz_shuf = matmul_gf2(A, Hz)
    dx, dz, az = compute_port_loads(Hx, Hz, A)

    return LayerShuffleResult(
        k=k, n_data_qubits=n, A=A, A_inv=A_inv,
        Hx_orig=Hx, Hz_orig=Hz, Hx_shuf=Hx_shuf, Hz_shuf=Hz_shuf,
        data_x_load=dx, data_z_load=dz, ancilla_z_load=az,
        objective=obj, is_feasible=is_port_feasible(Hx, Hz, A, config),
        method_used=method_used,
        pauli_words_orig=pauli_words_orig,
        pauli_words_shuf=Hx_Hz_to_pauli_words(Hx_shuf, Hz_shuf),
        sign_offset=compute_sign_offset(pauli_words_orig, A),
    )


def shuffle_layer(
    layer_pprs: list,
    n_data_qubits: int,
    config: CliqueShuffleConfig,
) -> LayerShuffleResult:
    """Shuffle a single layer given a list of PPR or ScheduledTPPR objects.

    Parameters
    ----------
    layer_pprs    : Objects with .pauli (PPR) or .pauli_label (ScheduledTPPR).
    n_data_qubits : Number of data qubits.
    config        : Clique shuffle configuration.
    """
    pauli_words = []
    for p in layer_pprs:
        if hasattr(p, "pauli"):
            pw = p.pauli
        elif hasattr(p, "pauli_label") and p.pauli_label is not None:
            pw = p.pauli_label
        else:
            pw = "I" * n_data_qubits
        pw = pw.ljust(n_data_qubits, "I")[:n_data_qubits]
        pauli_words.append(pw)

    Hx, Hz = layer_to_Hx_Hz(pauli_words, n_data_qubits)
    return shuffle_layer_from_matrices(Hx, Hz, config, pauli_words_orig=pauli_words)


# ---------------------------------------------------------------------------
# Schedule-level API
# ---------------------------------------------------------------------------

def shuffle_schedule_layers(
    schedule: CPSATScheduleResult,
    n_data_qubits: int,
    config: CliqueShuffleConfig | None = None,
) -> ShuffledScheduleReport:
    """Shuffle all layers in a CP-SAT schedule.

    Groups ScheduledTPPR objects by start_cycle and runs the shuffler on each.

    Parameters
    ----------
    schedule        : CPSATScheduleResult from solve_cp_sat_schedule.
    n_data_qubits   : Number of data qubits in the circuit.
    config          : Clique shuffle configuration (defaults to CliqueShuffleConfig()).

    Returns
    -------
    ShuffledScheduleReport with per-layer results and aggregate metrics.
    """
    if config is None:
        config = CliqueShuffleConfig()

    layers_by_cycle: dict = {}
    for d in schedule.scheduled_demands:
        c = d.start_cycle
        layers_by_cycle.setdefault(c, []).append(d)

    layer_results: dict = {}
    total_obj = 0.0
    n_feasible = 0
    n_infeasible = 0

    for cycle in sorted(layers_by_cycle):
        result = shuffle_layer(layers_by_cycle[cycle], n_data_qubits, config)
        layer_results[cycle] = result
        total_obj += result.objective
        if result.is_feasible:
            n_feasible += 1
        else:
            n_infeasible += 1

    INFEASIBLE_PENALTY = 1_000_000.0
    makespan = schedule.makespan_cycles or 0
    score = INFEASIBLE_PENALTY * n_infeasible + makespan * 1000.0 + total_obj

    return ShuffledScheduleReport(
        layer_results=layer_results,
        n_feasible_layers=n_feasible,
        n_infeasible_layers=n_infeasible,
        total_objective=total_obj,
        makespan_cycles=schedule.makespan_cycles,
        score=score,
        n_data_qubits=n_data_qubits,
        config=config,
    )


# ---------------------------------------------------------------------------
# Schedule ranking
# ---------------------------------------------------------------------------

def evaluate_schedules_with_shuffling(
    schedules: list,
    n_data_qubits: int,
    config: CliqueShuffleConfig | None = None,
) -> BestScheduleResult:
    """Evaluate and rank CP-SAT schedules by their post-shuffle port feasibility.

    Parameters
    ----------
    schedules     : list[CPSATScheduleResult] from enumerate_cpsat_schedules.
    n_data_qubits : Number of data qubits.
    config        : Clique shuffle configuration.

    Returns
    -------
    BestScheduleResult with schedules ranked by score (lower is better).
    Score = 1e6 * n_infeasible_layers + makespan * 1000 + total_objective.
    """
    if config is None:
        config = CliqueShuffleConfig()

    pairs = [
        (shuffle_schedule_layers(sched, n_data_qubits, config), sched)
        for sched in schedules
    ]
    pairs.sort(key=lambda x: x[0].score)

    ranked_reports = [r for r, _ in pairs]
    ranked_schedules = [s for _, s in pairs]

    return BestScheduleResult(
        ranked_reports=ranked_reports,
        ranked_schedules=ranked_schedules,
        best_report=ranked_reports[0] if ranked_reports else None,
        best_schedule=ranked_schedules[0] if ranked_schedules else None,
        n_schedules=len(schedules),
    )

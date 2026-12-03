"""
surgery_tiers.py — Tier-based surgery cost model for PPM cliques.

HEURISTIC DIAGNOSTIC — not a theorem-level resource estimator.
Tier/cost values are compiler diagnostics for comparing canonicalization paths.

Public API
----------
CliqueTier
CliqueTierClassification
SurgeryCostConfig
CliqueCostEstimate
pauli_entry, pauli_weight, support, symplectic_product  (re-exported)
is_pairwise_commuting
per_qubit_loads
per_qubit_pauli_type_sets
classify_clique_tier
estimate_clique_surgery_cost
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from canonicalization import (
    pauli_entry,
    pauli_weight,
    support,
    symplectic_product,
    validate_commuting,
    is_regular,
)

__all__ = [
    "CliqueTier",
    "CliqueTierClassification",
    "SurgeryCostConfig",
    "CliqueCostEstimate",
    "pauli_entry",
    "pauli_weight",
    "support",
    "symplectic_product",
    "is_pairwise_commuting",
    "is_regular",
    "per_qubit_loads",
    "per_qubit_pauli_type_sets",
    "classify_clique_tier",
    "estimate_clique_surgery_cost",
    "build_alpha_by_tier",
]


# ── Enum ───────────────────────────────────────────────────────────────────────

class CliqueTier(IntEnum):
    INVALID_NONCOMMUTING = -1
    TIER0_LOGICALLY_DISJOINT = 0
    TIER1_SAME_OR_IDENTITY_OVERLAP = 1
    TIER2_REGULAR_COMMUTING_TWIST_FREE = 2
    TIER3_ARBITRARY_COMMUTING_NON_REGULAR = 3


TIER_NAMES = {
    -1: "invalid_noncommuting",
    0:  "logically_disjoint_ppms",
    1:  "same_or_identity_overlap",
    2:  "regular_commuting_twist_free",
    3:  "arbitrary_commuting_non_regular",
}


# ── Dataclasses ────────────────────────────────────────────────────────────────

@dataclass
class CliqueTierClassification:
    tier_id: int
    tier_name: str
    is_commuting: bool
    is_logically_disjoint: bool
    is_same_or_identity: bool
    is_regular: bool
    is_non_regular: bool
    notes: list  # list[str]


@dataclass
class SurgeryCostConfig:
    code_distance: int = 15
    omega: int | None = None
    c_tier0_space: float = 1.0
    c_tier1_space: float = 1.0
    c_tier2_space: float = 1.0
    c_tier3_space: float = 1.0
    alpha_tier0_time: float = 1.0
    alpha_tier1_time: float = 1.0
    alpha_tier2_time: float = 2.0
    alpha_tier3_time: float = 4.0
    c_logical_ancilla_tier2: float = 1.0
    c_logical_ancilla_tier3: float = 2.0
    log_base: float = 2.0
    regularity_penalty: float = 1.25
    nonregular_penalty: float = 2.0


@dataclass
class CliqueCostEstimate:
    tier_id: int
    tier_name: str
    is_commuting: bool
    is_regular: bool
    num_generators: int
    num_qubits: int
    active_logical_qubits: int
    active_ancilla_qubits: int
    total_nonidentity_terms: int
    max_generator_weight: int
    mean_generator_weight: float
    max_qubit_load: int
    mean_qubit_load: float
    max_pauli_diversity: int
    estimated_space: float
    estimated_time_rounds: float
    estimated_spacetime_volume: float
    notes: list  # list[str]


# ── Helpers ────────────────────────────────────────────────────────────────────

def is_pairwise_commuting(H: np.ndarray, num_qubits: int) -> bool:
    """Return True iff all rows of H commute pairwise.

    Delegates to validate_commuting from canonicalization.
    """
    return validate_commuting(H, num_qubits)


def per_qubit_loads(
    H: np.ndarray,
    num_qubits: int,
    qubit_indices=None,
) -> list:
    """Return per-qubit non-identity load counts.

    Returns a list in the order of qubit_indices (or 0..n-1 if None).
    load(q) = number of rows r where pauli_entry(H[r], q, n) != "I".
    """
    n = num_qubits
    k = H.shape[0]
    indices = qubit_indices if qubit_indices is not None else list(range(n))
    loads = []
    for q in indices:
        cnt = sum(1 for r in range(k) if pauli_entry(H[r], q, n) != "I")
        loads.append(cnt)
    return loads


def per_qubit_pauli_type_sets(
    H: np.ndarray,
    num_qubits: int,
    qubit_indices=None,
) -> dict:
    """Return dict[qubit_index, set[str]] of non-identity Pauli types per qubit.

    Keys are actual qubit indices (from qubit_indices or 0..n-1).
    Values are sets of Pauli letters ("X", "Y", "Z") seen on that qubit.
    """
    n = num_qubits
    k = H.shape[0]
    indices = qubit_indices if qubit_indices is not None else list(range(n))
    result: dict = {}
    for q in indices:
        types: set = set()
        for r in range(k):
            p = pauli_entry(H[r], q, n)
            if p != "I":
                types.add(p)
        result[q] = types
    return result


# ── Tier classification ────────────────────────────────────────────────────────

def classify_clique_tier(
    H: np.ndarray,
    num_qubits: int,
    logical_qubit_indices=None,   # list[int] | None
    ancilla_qubit_indices=None,   # list[int] | None
) -> CliqueTierClassification:
    """Classify a PPM clique into a surgery tier.

    Uses ALL qubits (data + ancilla) for max_load and max_diversity, since
    ancilla qubits form part of the full PPM support.
    logical_qubit_indices / ancilla_qubit_indices are accepted for API
    compatibility but do not restrict the tier decision.
    """
    n = num_qubits
    k = H.shape[0]

    logical_indices = (
        list(logical_qubit_indices) if logical_qubit_indices is not None
        else list(range(n))
    )
    notes: list = []

    # Step 1: check pairwise commutativity via symplectic inner product.
    # u_i·v_j + u_j·v_i = 0 mod 2 for all i != j.
    commuting = is_pairwise_commuting(H, n)
    if not commuting:
        notes.append("Generators do not commute pairwise — invalid clique.")
        return CliqueTierClassification(
            tier_id=CliqueTier.INVALID_NONCOMMUTING,
            tier_name=TIER_NAMES[-1],
            is_commuting=False,
            is_logically_disjoint=False,
            is_same_or_identity=False,
            is_regular=False,
            is_non_regular=True,
            notes=notes,
        )

    # Compute loads and type sets over ALL qubits (data + ancilla form full PPM support).
    all_qubit_indices = list(range(n))
    all_loads     = per_qubit_loads(H, n, all_qubit_indices)
    all_type_sets = per_qubit_pauli_type_sets(H, n, all_qubit_indices)

    max_load      = max(all_loads) if all_loads else 0
    max_diversity = max((len(ts) for ts in all_type_sets.values()), default=0)

    # Step 2: Tier 0 — logically disjoint.
    # Each qubit appears in at most one generator (max_load <= 1 over all n qubits).
    # Disjoint supports imply u_i·v_j = 0 trivially → always regular.
    if max_load <= 1:
        notes.append(
            f"Tier 0: max qubit load = {max_load} <= 1 (logically disjoint PPMs)."
        )
        return CliqueTierClassification(
            tier_id=CliqueTier.TIER0_LOGICALLY_DISJOINT,
            tier_name=TIER_NAMES[0],
            is_commuting=True,
            is_logically_disjoint=True,
            is_same_or_identity=True,
            is_regular=True,
            is_non_regular=False,
            notes=notes,
        )

    # Step 3: Symplectic regularity check.
    # A clique is regular iff u_i · v_j = 0 mod 2 for every ordered pair i != j,
    # i.e. the off-diagonal entries of H_x @ H_z^T are all zero mod 2.
    # This is strictly stronger than commutativity (which only requires
    # u_i·v_j + u_j·v_i = 0). Example of commuting-but-not-regular: XZ/ZX,
    # where u_i·v_j = u_j·v_i = 1, sum = 0. Also, Y-Y overlap with load > 1
    # gives u_i·v_j = 1 (non-regular) even though D_max = 1.
    regular = is_regular(H, n)

    # Step 4: Tier 1 — qubit-wise commuting (same-type overlap).
    # Each logical qubit's support across all generators is either identity or
    # the same Pauli type: D_max <= 1.
    # Note: Y-Y overlap satisfies this (same type = Y) and is Tier 1 even though
    # it is not symplectically regular (u_i·v_j = 1 for Y-Y pairs).
    # is_regular is reported accurately but does not gate the tier assignment.
    if max_diversity <= 1:
        notes.append(
            f"Tier 1: max Pauli diversity = {max_diversity} <= 1 "
            f"(qubit-wise commuting; max load = {max_load}; regular={regular})."
        )
        return CliqueTierClassification(
            tier_id=CliqueTier.TIER1_SAME_OR_IDENTITY_OVERLAP,
            tier_name=TIER_NAMES[1],
            is_commuting=True,
            is_logically_disjoint=False,
            is_same_or_identity=True,
            is_regular=regular,
            is_non_regular=not regular,
            notes=notes,
        )

    # Step 5: Tier 2 — general regular (symplectic condition holds, not Tier 0/1).
    # Off-diagonal entries of H_x @ H_z^T are all zero mod 2.
    if regular:
        notes.append(
            f"Tier 2: regular commuting (u_i·v_j=0 for all i!=j); "
            f"max_diversity={max_diversity}, max_load={max_load}."
        )
        return CliqueTierClassification(
            tier_id=CliqueTier.TIER2_REGULAR_COMMUTING_TWIST_FREE,
            tier_name=TIER_NAMES[2],
            is_commuting=True,
            is_logically_disjoint=False,
            is_same_or_identity=False,
            is_regular=True,
            is_non_regular=False,
            notes=notes,
        )

    # Step 6: Tier 3 — commuting but not regular.
    # Some off-diagonal entry of H_x @ H_z^T is nonzero mod 2.
    notes.append(
        f"Tier 3: commuting but not regular (some u_i·v_j != 0); "
        f"max_diversity={max_diversity}, max_load={max_load}."
    )
    return CliqueTierClassification(
        tier_id=CliqueTier.TIER3_ARBITRARY_COMMUTING_NON_REGULAR,
        tier_name=TIER_NAMES[3],
        is_commuting=True,
        is_logically_disjoint=False,
        is_same_or_identity=False,
        is_regular=False,
        is_non_regular=True,
        notes=notes,
    )


# ── Alpha-by-tier helper ──────────────────────────────────────────────────────

def build_alpha_by_tier(config: SurgeryCostConfig) -> dict:
    """Return {tier_id: alpha_time_coefficient} from a SurgeryCostConfig.

    Keys are int CliqueTier values. Used for tier-dependent Clifford depth
    budget computation: budget = floor((p - (alpha*d) % p) / 2) if (alpha*d)%p != 0 else 0.
    """
    return {
        int(CliqueTier.TIER0_LOGICALLY_DISJOINT):            config.alpha_tier0_time,
        int(CliqueTier.TIER1_SAME_OR_IDENTITY_OVERLAP):      config.alpha_tier1_time,
        int(CliqueTier.TIER2_REGULAR_COMMUTING_TWIST_FREE):  config.alpha_tier2_time,
        int(CliqueTier.TIER3_ARBITRARY_COMMUTING_NON_REGULAR): config.alpha_tier3_time,
    }


# ── Surgery cost estimation ────────────────────────────────────────────────────

def estimate_clique_surgery_cost(
    H: np.ndarray,
    num_qubits: int,
    config: SurgeryCostConfig,
    logical_qubit_indices=None,
    ancilla_qubit_indices=None,
) -> CliqueCostEstimate:
    """Estimate heuristic surgery cost for a PPM clique.

    HEURISTIC DIAGNOSTIC — not a theorem-level resource estimate.
    """
    n = num_qubits
    k = H.shape[0]

    logical_indices = (
        list(logical_qubit_indices) if logical_qubit_indices is not None
        else list(range(n))
    )
    ancilla_indices = (
        list(ancilla_qubit_indices) if ancilla_qubit_indices is not None
        else []
    )

    # Classify tier
    tier_cls = classify_clique_tier(H, n, logical_qubit_indices, ancilla_qubit_indices)
    tier_id = tier_cls.tier_id

    notes: list = []

    # Active logical qubits: those where any generator is non-identity
    active_logical = [
        q for q in logical_indices
        if any(pauli_entry(H[r], q, n) != "I" for r in range(k))
    ]

    # Active ancilla qubits
    active_ancilla = [
        q for q in ancilla_indices
        if any(pauli_entry(H[r], q, n) != "I" for r in range(k))
    ]
    a = len(active_ancilla)

    # t = active qubits across all (data + ancilla) — used in space cost formulas
    t = len(active_logical) + a

    # Per-qubit metrics over ALL qubits (data + ancilla) for cost formulas
    all_indices = logical_indices + ancilla_indices
    all_loads = per_qubit_loads(H, n, all_indices)

    # T = total non-identity Pauli terms over all qubits (data + ancilla)
    T = sum(all_loads)

    # Logical-only metrics kept for diagnostics
    logical_loads = per_qubit_loads(H, n, logical_indices)
    logical_type_sets = per_qubit_pauli_type_sets(H, n, logical_indices)
    max_load = max(logical_loads) if logical_loads else 0
    mean_load = sum(logical_loads) / len(logical_loads) if logical_loads else 0.0
    max_diversity = max((len(ts) for ts in logical_type_sets.values()), default=0)

    # Generator weights (kept for diagnostics/reporting only)
    weights = [pauli_weight(H[r], n) for r in range(k)]
    max_w = max(weights) if weights else 0
    mean_w = sum(weights) / k if k > 0 else 0.0

    d = config.code_distance
    # omega fixed to code distance for simplicity (config.omega is ignored)
    omega = d

    def _log_factor(x: float, omega_val: int) -> float:
        base = config.log_base
        return math.log(1 + x, base) + math.log(1 + omega_val, base) ** 3

    # Compute estimated space, time, and spacetime volume
    if tier_id == CliqueTier.INVALID_NONCOMMUTING:
        space = math.inf
        time_rounds = math.inf
        notes.append("Invalid non-commuting clique: surgery cost is undefined (inf).")
    elif tier_id == CliqueTier.TIER0_LOGICALLY_DISJOINT:
        lf = _log_factor(t, omega)
        space = config.c_tier0_space * t * omega * lf
        time_rounds = config.alpha_tier0_time * d
        notes.append(
            f"Tier 0 cost: space = c_tier0({config.c_tier0_space}) * t({t}) "
            f"* omega({omega}) * log_factor({lf:.3f}) = {space:.3f}."
        )
    elif tier_id == CliqueTier.TIER1_SAME_OR_IDENTITY_OVERLAP:
        lf = _log_factor(T, omega)
        space = config.c_tier1_space * T * omega * lf
        time_rounds = config.alpha_tier1_time * d
        notes.append(
            f"Tier 1 cost: space = c_tier1({config.c_tier1_space}) * T({T}) "
            f"* omega({omega}) * log_factor({lf:.3f}) = {space:.3f}."
        )
    elif tier_id == CliqueTier.TIER2_REGULAR_COMMUTING_TWIST_FREE:
        lf = _log_factor(T, omega)
        space = (
            config.c_tier2_space * T * omega * lf
            + config.c_logical_ancilla_tier2 * t
        )
        time_rounds = config.alpha_tier2_time * d
        notes.append(
            f"Tier 2 cost: space = c_tier2({config.c_tier2_space}) * T({T}) "
            f"* omega({omega}) * log_factor({lf:.3f}) + c_anc({config.c_logical_ancilla_tier2}) "
            f"* t({t}) = {space:.3f}."
        )
    else:  # TIER3_ARBITRARY_COMMUTING_NON_REGULAR
        lf = _log_factor(T, omega)
        space = (
            config.c_tier3_space * T * omega * lf
            + config.c_logical_ancilla_tier3 * t
        )
        time_rounds = config.alpha_tier3_time * d
        notes.append(
            f"Tier 3 cost: space = c_tier3({config.c_tier3_space}) * T({T}) "
            f"* omega({omega}) * log_factor({lf:.3f}) + c_anc({config.c_logical_ancilla_tier3}) "
            f"* t({t}) = {space:.3f}."
        )

    if math.isinf(space) or math.isinf(time_rounds):
        spacetime = math.inf
    else:
        spacetime = space * time_rounds

    notes.append(
        f"Parameters: k={k}, n={n}, t={t} active total (logical+ancilla), a={a} active ancilla, "
        f"T={T} total nonidentity terms (all qubits), omega={omega}, d={d}."
    )

    return CliqueCostEstimate(
        tier_id=tier_id,
        tier_name=tier_cls.tier_name,
        is_commuting=tier_cls.is_commuting,
        is_regular=tier_cls.is_regular,
        num_generators=k,
        num_qubits=n,
        active_logical_qubits=len(active_logical),
        active_ancilla_qubits=a,
        total_nonidentity_terms=T,
        max_generator_weight=max_w,
        mean_generator_weight=mean_w,
        max_qubit_load=max_load,
        mean_qubit_load=mean_load,
        max_pauli_diversity=max_diversity,
        estimated_space=space,
        estimated_time_rounds=time_rounds,
        estimated_spacetime_volume=spacetime,
        notes=notes,
    )

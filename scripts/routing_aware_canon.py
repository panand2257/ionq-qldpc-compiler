"""routing_aware_canon.py — STANDALONE routing-aware PPM clique canonicalization.

Read-only with respect to the benchmarked pipeline.  It imports the GF(2)/
symplectic primitives from canonicalization.py (apply_H_column, apply_S_column,
apply_CNOT_column, row_add, row_swap, support, pauli_entry) but re-implements
only the *control flow* of the greedy pivot loop so that pivot choices can be
made routing-aware.  No pipeline module is modified.

Module model
------------
Only DATA qubits belong to modules; ancilla qubits are module-free (a magic
state can be delivered anywhere).  mu : data qubit -> module index.

Three cost terms (cf. the extended cost model)
----------------------------------------------
  (1) surgery      S_tau(H)        tier-based space cost  [unchanged machinery]
  (2) PPM routing  R_meas(H)   = sum_r (#modules touched by row r - 1)
  (3) canon routing R_circ(C)  = # CNOTs with mu(control) != mu(target)

Routed depth
------------
An inter-module CNOT is lattice surgery through a corridor, so it is charged
BETA layers instead of 1:

    depth[p], depth[q] <- max(depth[p], depth[q]) + (1 if same module else BETA)

Policies
--------
pivot_policy
    "min_depth"        pick pivot qubit minimising (depth, index)     [baseline]
    "majority_module"  pick pivot qubit in the module holding the most of this
                       row's remaining support, tie-break (depth, index).
                       Clearing the row then needs one inter-module CNOT per
                       minority-module support qubit, which this minimises.
row_policy
    "min_weight"       fewest non-frozen support qubits               [baseline]
    "min_spread"       fewest distinct modules, tie-break by weight
clear_order
    "depth"            clear extra support by (depth, index)          [baseline]
    "intra_first"      clear same-module support first, cross-module last

Setting pivot_policy="min_depth", row_policy="min_weight", clear_order="depth",
beta=1 reproduces canonicalization_trajectory.trace_greedy_canonicalization
exactly; validate_against_baseline() asserts this.
"""
from __future__ import annotations

import pathlib
import sys
from dataclasses import dataclass, field

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canonicalization import (                                   # noqa: E402
    apply_CNOT_column, apply_H_column, apply_S_column,
    pauli_entry, row_add, row_swap, support,
    validate_commuting, validate_independent_rows,
)
from clique_shuffler import gf2_rank                             # noqa: E402
from surgery_tiers import (                                      # noqa: E402
    SurgeryCostConfig, classify_clique_tier, estimate_clique_surgery_cost,
)


# ── Records ───────────────────────────────────────────────────────────────────

@dataclass
class Step:
    index: int
    op: str
    op_type: str                 # row_swap | row_add | clifford_1q | clifford_2q | initial | final
    H: np.ndarray
    depth: int                   # routed depth so far (max over qubits)
    xm_cnots: int                # inter-module CNOTs so far
    crossings: int               # (2) R_meas
    tier_id: int = -99
    space: float = float("nan")  # (1) S_tau


@dataclass
class Result:
    success: bool
    reason: str | None
    steps: list = field(default_factory=list)
    final_H: np.ndarray | None = None


# ── Metrics ───────────────────────────────────────────────────────────────────

def data_modules(row, n_data, total_n, mu):
    return {mu[q] for q in range(n_data) if pauli_entry(row, q, total_n) != "I"}


def r_meas(H, n_data, total_n, mu) -> int:
    """(2) sum_r (#modules touched - 1); 0 for a fully module-local clique."""
    return sum(max(0, len(data_modules(H[r], n_data, total_n, mu)) - 1)
               for r in range(H.shape[0]))


def locality_defect(H, n_data, total_n, mu, n_modules) -> int:
    """delta: minimum crossings reachable by ROW OPERATIONS ALONE (free)."""
    cols = list(range(n_data)) + [total_n + q for q in range(n_data)]
    D = H[:, cols].astype(np.uint8)
    rank_D = gf2_rank(D)
    tot = 0
    for m in range(n_modules):
        out = [j for q in range(n_data) if mu[q] != m for j in (q, n_data + q)]
        tot += rank_D - (gf2_rank(D[:, out]) if out else 0)
    return rank_D - tot


# ── Routing-aware greedy canonicalization ────────────────────────────────────

def routing_aware_trace(
    H_in: np.ndarray,
    total_n: int,
    n_data: int,
    mu: list,
    *,
    frozen_qubits=frozenset(),
    pivot_policy: str = "majority_module",
    row_policy: str = "min_spread",
    clear_order: str = "intra_first",
    beta: int = 1,
    allow_row_swaps: bool = True,
    max_routed_depth: int | None = None,
    surgery_cost_config: SurgeryCostConfig | None = None,
    score_cost: bool = False,
) -> Result:
    """Greedy pivot canonicalization with routing-aware choices.

    Mirrors canonicalization_trajectory.trace_greedy_canonicalization's control
    flow; only pivot-row / pivot-qubit / clear-order selection and the depth
    charge differ.  Algebra primitives are imported, not re-implemented.
    """
    H = np.array(H_in, dtype=np.uint8)
    k = H.shape[0]
    n = total_n
    R = np.eye(k, dtype=np.uint8)

    permanent_frozen = frozenset(frozen_qubits)
    frozen = set(permanent_frozen)
    depth = [0] * n
    steps: list[Step] = []
    state = {"i": 0, "xm": 0}

    def _nonfrozen_support(i):
        return [q for q in support(H[i], n) if q not in frozen]

    def _snap(op, op_type):
        rec = Step(
            index=state["i"], op=op, op_type=op_type, H=H.copy(),
            depth=max(depth) if depth else 0, xm_cnots=state["xm"],
            crossings=r_meas(H, n_data, n, mu),
        )
        if score_cost:
            cfg = surgery_cost_config or SurgeryCostConfig()
            rec.tier_id = int(classify_clique_tier(H, n).tier_id)
            rec.space = estimate_clique_surgery_cost(H, n, cfg).estimated_space
        steps.append(rec)
        state["i"] += 1

    def _add_1q(q, name):
        depth[q] += 1
        _snap(f"{name}({q})", "clifford_1q")
        return max_routed_depth is None or depth[q] <= max_routed_depth

    def _add_cnot(c, t):
        cross = (c < n_data and t < n_data and mu[c] != mu[t])
        charge = beta if cross else 1
        nd = max(depth[c], depth[t]) + charge
        depth[c] = depth[t] = nd
        if cross:
            state["xm"] += 1
        _snap(f"CNOT({c},{t})", "clifford_2q")
        return max_routed_depth is None or nd <= max_routed_depth

    def _fail(reason):
        _snap(f"failed:{reason}", "final")
        return Result(False, reason, steps, H.copy())

    _snap("initial", "initial")
    if not validate_commuting(H, n):
        return _fail("noncommuting_input")
    if not validate_independent_rows(H):
        return _fail("dependent_rows")

    for r in range(k):
        # ── pivot row ─────────────────────────────────────────────────────────
        valid = [i for i in range(r, k) if _nonfrozen_support(i)]
        if not valid:
            return _fail("no_valid_pivot_row")

        if row_policy == "min_spread":
            def _rk(i):
                s = _nonfrozen_support(i)
                return (len({mu[q] for q in s if q < n_data}), len(s), i)
            best = min(valid, key=_rk)
        elif row_policy == "first_index":        # prefer_low_weight_rows=False
            best = valid[0]
        else:                                    # "min_weight" (baseline)
            best = min(valid, key=lambda i: (len(_nonfrozen_support(i)), i))

        if allow_row_swaps and best != r:
            row_swap(H, R, r, best)
            _snap(f"row_swap({r},{best})", "row_swap")

        # ── pivot qubit ───────────────────────────────────────────────────────
        supp = _nonfrozen_support(r)
        if not supp:
            return _fail("no_valid_pivot_qubit")

        if pivot_policy == "majority_module":
            dsupp = [q for q in supp if q < n_data]
            if dsupp:
                counts = {}
                for q in dsupp:
                    counts[mu[q]] = counts.get(mu[q], 0) + 1
                # most-populated module; prefer it so cross-module CNOTs are few
                pivot_q = min(
                    dsupp,
                    key=lambda q: (-counts[mu[q]], depth[q], q),
                )
            else:
                pivot_q = min(supp, key=lambda q: (depth[q], q))
        elif pivot_policy == "index":            # prefer_low_depth_pivots=False
            pivot_q = supp[0]
        else:                                    # "min_depth" (baseline)
            pivot_q = min(supp, key=lambda q: (depth[q], q))

        # ── pivot entry -> Z ──────────────────────────────────────────────────
        e = pauli_entry(H[r], pivot_q, n)
        if e == "X":
            apply_H_column(H, pivot_q, n)
            if not _add_1q(pivot_q, "H"):
                return _fail("depth_budget_exceeded")
        elif e == "Y":
            apply_S_column(H, pivot_q, n)
            if not _add_1q(pivot_q, "S"):
                return _fail("depth_budget_exceeded")
            apply_H_column(H, pivot_q, n)
            if not _add_1q(pivot_q, "H"):
                return _fail("depth_budget_exceeded")

        # ── clear the rest of the pivot row ───────────────────────────────────
        extra = [q for q in supp if q != pivot_q]
        if clear_order == "intra_first":
            def _ck(q):
                cross = 1 if (q < n_data and pivot_q < n_data
                              and mu[q] != mu[pivot_q]) else 0
                return (cross, depth[q], q)
        else:                                    # "depth" (baseline)
            def _ck(q):
                return (depth[q], q)
        extra.sort(key=_ck)

        for p in extra:
            pe = pauli_entry(H[r], p, n)
            if pe == "I":
                continue
            if pe == "X":
                apply_H_column(H, p, n)
                if not _add_1q(p, "H"):
                    return _fail("depth_budget_exceeded")
            elif pe == "Y":
                apply_S_column(H, p, n)
                if not _add_1q(p, "S"):
                    return _fail("depth_budget_exceeded")
                apply_H_column(H, p, n)
                if not _add_1q(p, "H"):
                    return _fail("depth_budget_exceeded")
            apply_CNOT_column(H, p, pivot_q, n)
            if not _add_cnot(p, pivot_q):
                return _fail("depth_budget_exceeded")

        rs = [q for q in support(H[r], n) if q not in permanent_frozen]
        if rs != [pivot_q]:
            return _fail("pivot_row_not_canonical")

        # ── clear pivot column from other rows (free row ops) ─────────────────
        for j in range(k):
            if j == r:
                continue
            je = pauli_entry(H[j], pivot_q, n)
            if je == "Z":
                row_add(H, R, j, r)
                _snap(f"row_add({j},{r})", "row_add")
            elif je != "I":
                return _fail("commutation_invariant_broken")

        frozen.add(pivot_q)
        _snap(f"pivot_complete(row={r},q={pivot_q})", "pivot_complete")

    _snap("final", "final")
    return Result(True, None, steps, H.copy())


# ── Equivalence check against the untouched baseline ─────────────────────────

def validate_against_baseline(H, total_n, n_data, mu, ancilla) -> bool:
    """With baseline policies this tracer must match the pipeline's exactly."""
    from canonicalization import GreedyCanonicalizationConfig
    from canonicalization_trajectory import trace_greedy_canonicalization

    ref = trace_greedy_canonicalization(
        H, total_n,
        canonicalization_config=GreedyCanonicalizationConfig(
            frozen_qubit_indices=frozenset(ancilla)),
        logical_qubit_indices=list(range(n_data)),
        ancilla_qubit_indices=list(ancilla),
        record_every_operation=True,
    )
    mine = routing_aware_trace(
        H, total_n, n_data, mu,
        frozen_qubits=frozenset(ancilla),
        pivot_policy="min_depth", row_policy="min_weight",
        clear_order="depth", beta=1,
    )
    if ref.success != mine.success:
        return False
    ref_ops = [(r.operation_type, r.operation) for r in ref.records]
    my_ops = [(s.op_type, s.op) for s in mine.steps]
    if ref_ops != my_ops:
        return False
    return np.array_equal(np.asarray(ref.final_H), np.asarray(mine.final_H))


# ── Three-term cost model + budget-truncated prefix selection ────────────────

@dataclass
class CostWeights:
    """Weights for  Cost = S_tau + lam_meas * R_meas + lam_circ * R_circ.

    lam_meas / lam_circ default to  d * log2(1+d)^3, the same scale as the
    tier space term's log factor, so the three terms are commensurate.
    A crossing PPM holds an inter-module corridor for its measurement; a
    crossing CNOT holds one for its surgery.
    """
    surgery: SurgeryCostConfig = field(default_factory=SurgeryCostConfig)
    lam_meas: float | None = None
    lam_circ: float | None = None

    def resolve(self):
        import math
        d = self.surgery.code_distance
        base = d * (math.log2(1 + d) ** 3)
        return (self.lam_meas if self.lam_meas is not None else base,
                self.lam_circ if self.lam_circ is not None else base)


def score_steps(result: Result, n_data: int, total_n: int, mu: list,
                weights: CostWeights) -> list[dict]:
    """Attach the three cost terms to every trajectory snapshot."""
    lam_m, lam_c = weights.resolve()
    out = []
    for s in result.steps:
        tier = int(classify_clique_tier(s.H, total_n).tier_id)
        s_tau = estimate_clique_surgery_cost(s.H, total_n, weights.surgery).estimated_space
        rm, rc = s.crossings, s.xm_cnots
        out.append({
            "step": s.index, "op": s.op, "op_type": s.op_type,
            "tier": tier, "depth": s.depth,
            "surgery": s_tau, "r_meas": rm, "r_circ": rc,
            "cost": s_tau + lam_m * rm + lam_c * rc,
        })
    return out


def tier_budget(tier_id: int, surgery: SurgeryCostConfig, factory_period: int) -> int:
    """The pipeline's tier-dependent Clifford depth budget (imported, not re-derived)."""
    from qldpc_slack_optimization import _tier_depth_budget
    from surgery_tiers import build_alpha_by_tier
    return _tier_depth_budget(tier_id, build_alpha_by_tier(surgery),
                              factory_period, surgery.code_distance)


def select_prefix(scored: list[dict], surgery: SurgeryCostConfig,
                  factory_period: int, dynamic: bool = True) -> dict:
    """Min-cost snapshot whose ROUTED depth fits the (tier-dependent) budget.

    Mirrors run_budget_truncated_greedy_seed, but the depth is beta-weighted
    and the objective carries the two routing terms.
    """
    feas = [e for e in scored
            if e["depth"] <= (tier_budget(e["tier"], surgery, factory_period)
                              if dynamic else 10 ** 9)]
    if not feas:
        feas = [scored[0]]
    return min(feas, key=lambda e: (e["cost"], e["tier"], e["depth"], e["r_circ"]))


POLICY_SETS = {
    "baseline":      dict(pivot_policy="min_depth",       row_policy="min_weight",
                          clear_order="depth"),
    "routing_aware": dict(pivot_policy="majority_module", row_policy="min_spread",
                          clear_order="intra_first"),
}


# The pipeline's 9 deterministic seeds (_make_deterministic_seed_configs),
# expressed in this tracer's vocabulary.  reverse=True feeds H with rows
# reversed, matching the pipeline's H[::-1] variants.
#   prefer_low_weight_rows=False  <->  row_policy="first_index"
#   prefer_low_depth_pivots=False <->  pivot_policy="index"
DET_SEEDS = [
    ("det_default",             "min_weight",  "min_depth", True,  False),
    ("det_max_weight_row",      "first_index", "min_depth", True,  False),
    ("det_natural_order",       "min_weight",  "min_depth", False, False),
    ("det_reverse_order",       "min_weight",  "min_depth", False, True),
    ("det_max_weight_no_swap",  "first_index", "min_depth", False, False),
    ("det_no_depth_pref",       "min_weight",  "index",     True,  False),
    ("det_max_weight_no_depth", "first_index", "index",     True,  False),
    ("det_reverse_max_weight",  "first_index", "min_depth", False, True),
    ("det_no_pref",             "first_index", "index",     False, False),
]


def pipeline_seed_set(H: np.ndarray, n_random: int = 8, rng_seed: int = 0,
                      clear_order: str = "depth"):
    """The pipeline's full 17-seed set: 9 deterministic + n_random permutations.

    Returns [(seed_id, H_variant, kwargs_for_routing_aware_trace), ...].
    Random seeds alternate prefer_low_depth_pivots, as _make_random_seed_configs
    does (even index -> min_depth, odd -> index).
    """
    out = []
    H_rev = H[::-1].copy()
    for sid, rowp, pivp, swaps, rev in DET_SEEDS:
        out.append((sid, H_rev if rev else H.copy(),
                    dict(row_policy=rowp, pivot_policy=pivp,
                         allow_row_swaps=swaps, clear_order=clear_order)))
    rng = np.random.default_rng(rng_seed)
    k = H.shape[0]
    for i in range(n_random):
        out.append((f"rand_{i:03d}", H[rng.permutation(k)].copy(),
                    dict(row_policy="min_weight",
                         pivot_policy="min_depth" if i % 2 == 0 else "index",
                         allow_row_swaps=True, clear_order=clear_order)))
    return out


def validate_all_deterministic(H, total_n, n_data, mu, ancilla) -> list:
    """Check every deterministic seed against the pipeline's own tracer.

    Returns a list of (seed_id, matched: bool).
    """
    from canonicalization import GreedyCanonicalizationConfig
    from canonicalization_trajectory import trace_greedy_canonicalization

    H_rev = H[::-1].copy()
    results = []
    for sid, rowp, pivp, swaps, rev in DET_SEEDS:
        H_in = H_rev if rev else H.copy()
        ref = trace_greedy_canonicalization(
            H_in, total_n,
            canonicalization_config=GreedyCanonicalizationConfig(
                frozen_qubit_indices=frozenset(ancilla),
                prefer_low_weight_rows=(rowp == "min_weight"),
                prefer_low_depth_pivots=(pivp == "min_depth"),
                allow_row_swaps=swaps),
            logical_qubit_indices=list(range(n_data)),
            ancilla_qubit_indices=list(ancilla),
            record_every_operation=True,
        )
        mine = routing_aware_trace(
            H_in, total_n, n_data, mu, frozen_qubits=frozenset(ancilla),
            row_policy=rowp, pivot_policy=pivp, allow_row_swaps=swaps,
            clear_order="depth", beta=1)
        ok = (ref.success == mine.success
              and [(r.operation_type, r.operation) for r in ref.records]
                  == [(s.op_type, s.op) for s in mine.steps]
              and np.array_equal(np.asarray(ref.final_H), np.asarray(mine.final_H)))
        results.append((sid, ok))
    return results


def multi_seed_search(H, total_n, n_data, mu, ancilla, *,
                      policy: str, weights: CostWeights, factory_period: int,
                      beta: int = 4, n_random: int = 8, rng_seed: int = 0):
    """Row-permutation multi-start, mirroring the pipeline's seed strategy.

    Returns (best_entry, all_entries) where each entry is a scored snapshot.
    """
    rng = np.random.default_rng(rng_seed)
    k = H.shape[0]
    seeds = [("det", H)]
    for i in range(n_random):
        seeds.append((f"rand_{i:02d}", H[rng.permutation(k)].copy()))

    best, everything = None, []
    for sid, H_seed in seeds:
        res = routing_aware_trace(
            H_seed, total_n, n_data, mu, frozen_qubits=frozenset(ancilla),
            beta=beta, **POLICY_SETS[policy])
        scored = score_steps(res, n_data, total_n, mu, weights)
        pick = select_prefix(scored, weights.surgery, factory_period)
        pick = dict(pick, seed=sid, success=res.success)
        everything.append((sid, scored))
        if best is None or (pick["cost"], pick["tier"], pick["depth"]) < \
                           (best["cost"], best["tier"], best["depth"]):
            best = pick
    return best, everything

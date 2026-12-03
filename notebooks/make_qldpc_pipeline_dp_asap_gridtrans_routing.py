"""
Routing-aware canonicalization generator, gridsynth (gridtrans) QASM lineage.

Notebook-generator form of scripts/demo_routing_pipeline_sweep.py, laid out
like the latest pipeline generators (make_qldpc_pipeline_dp_asap_gridtrans_r3.py).
Same front end, sub-batches, 17-seed routing-aware trace, budget filter, lambda
selection and figure as the script, with one difference: the 8 random seeds are
drawn as the pipeline draws them (default_rng(random_seed + clique_id)) instead
of the script's fixed rng_seed=0.  The benchmarked pipeline modules are
imported read-only.

alpha scaling: a PPM batch whose measurement crosses modules (R_meas(H) > 0)
has its tier time scaled, alpha_tau -> beta * alpha_tau; a module-local batch
(R_meas(H) = 0) keeps alpha_tau.  Applied wherever alpha affects results:
  - PPM durations (scheduler timing), using each sub-batch's pre-canon H;
    the scheduler takes one config for all sub-batches, so its timing rule is
    replayed per sub-batch (and checked to reproduce the scheduler unscaled);
  - the tier-dependent Clifford depth budget, per snapshot, using that
    snapshot's H.
This is in addition to beta's routed-depth charge on inter-module CNOTs.
beta = 1 is the unmodified pipeline.

Front end (as in sec:routing of the paper): the schedule is held fixed at a
single ASAP candidate (K=1), so the measured effect is attributable to
representation freedom alone.

    first pass -> Policy A -> ASAP DP -> within-cycle simplification
      -> cliques -> solve_efficient_schedule (F, p)  -> every scheduler sub-batch
      -> routing_aware_trace x 17 seeds, per (p, beta)
      -> budget filter (tier-dependent, routed depth)
      -> argmin  S_tau + lambda * S_0 * (R_meas + 2 R_circ)   per sub-batch, per lambda
         S_0 = S_tau of the sub-batch before canonicalization, so lambda is the
         link price as a fraction of the clique's own initial space
         (each crossing CNOT of the pre-circuit C runs twice: in C and in C^dagger)

The --tier flag selects the QASM subdirectory:

    python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing.py sat_n11        --tier=small
    python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing.py qram_n20       --tier=medium
    python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing.py multiplier_n45 --tier=large

Output: notebooks-<version>/<subdir>/qldpc_pipeline_dp_asap_gridtrans_routing_<circuit>.ipynb
        final-report/<subdir>-<version>/  (HTML + routing_<circuit>.json + routing_<circuit>.pdf/png)
"""
import pathlib, nbformat, sys

_argv_circuit = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else None
BENCHMARK_CIRCUIT_NAME_PARAM = _argv_circuit or "sat_n11"
_version = "v5"
_subdir  = "routing-gridtrans"
_tier    = "small"
for _a in sys.argv[1:]:
    if _a.startswith("--version="):
        _version = _a.split("=", 1)[1]
    elif _a.startswith("--subdir="):
        _subdir = _a.split("=", 1)[1]
    elif _a.startswith("--tier="):
        _tier = _a.split("=", 1)[1]

ROOT    = pathlib.Path(__file__).resolve().parent.parent
_out_name = f"qldpc_pipeline_dp_asap_gridtrans_routing_{BENCHMARK_CIRCUIT_NAME_PARAM}.ipynb"
_nb_dir   = ROOT / f"notebooks-{_version}" / _subdir
_html_dir = ROOT / "final-report" / f"{_subdir}-{_version}"
_nb_dir.mkdir(parents=True, exist_ok=True)
_html_dir.mkdir(parents=True, exist_ok=True)
NB_PATH = _nb_dir / _out_name

cells = []
def md(src):   cells.append(nbformat.v4.new_markdown_cell(src.strip()))
def code(src): cells.append(nbformat.v4.new_code_cell(src.strip().replace("ROOT_PLACEHOLDER", str(ROOT))))


# ─── Title ─────────────────────────────────────────────────────────────────────
md(r"""
# Routing-Aware Canonicalization — DP + ASAP Cliques + Efficient Scheduler

Extends the tier-budget QLDPC canonicalization to a **modular architecture**:
data qubits are partitioned into modules, and a canonicalization prefix is
scored by surgery space **plus** the inter-module routing it causes.

| Section | Stage | Output |
|---------|-------|--------|
| 1 | **User input** | Circuit, F, p, d, modules, β, λ grids |
| 2 | **First pass — PPR expansion** | PPR counts |
| 3 | **Policy A — Efficient Clifford-frame** | T-like / Clifford split |
| 4 | **M0 critical-path DP** | ASAP slot allocation (K = 1) |
| 5 | **Within-cycle simplification** | Simplification stats |
| 6 | **Efficient scheduling** | Scheduler sub-batches per (p, β) |
| 7 | **Module model** | Partition μ, locality defect δ |
| 8 | **Validation gate** | Routing tracer ≡ pipeline tracer at β = 1 |
| 9 | **Routing-aware canonicalization** | Feasible-prefix pools per (p, β) |
| 10 | **λ selection & heatmaps** | Σ R_meas, Σ R_circ, Σ S_τ over (β, λ) |
| 11 | **Results table** | Objective change at β = 1 |
| 12 | **Summary & export** | Key metrics, JSON |

**Pipeline:**
```
expand_circuit_to_raw_pprs
  → run_efficient_policy_a         (streaming symplectic tableau)
  → critical-path DP               (single ASAP candidate, K = 1)
  → simplify_asap_slots            (within-cycle T·T†=I / T·T=S cancellation)
  → simplified_slots_to_cliques
  → solve_efficient_schedule       (sub-batches of ≤ F demands, tier durations)
  → routing_aware_trace × 17 seeds (β-charged routed depth)
  → tier-dependent budget filter   (pipeline's _tier_depth_budget, conditional α)
  → argmin S_τ + λ · S_0 · (R_meas + 2 R_circ)
```

S_0 is the surgery space S_τ of the sub-batch's clique *before* canonicalization,
so λ is the price of one link as a fraction of that clique's own initial space
and means the same in every clique and circuit.

R_circ counts the crossing CNOTs of the pre-circuit C; each one is executed
twice (in C and again in C†), hence the factor 2 in the objective.

**Conditional α scaling:** a PPM batch whose measurement crosses modules
(R_meas(H) > 0) uses tier time β·α_τ; a module-local batch (R_meas(H) = 0)
keeps α_τ.  This applies wherever α affects results — PPM durations (scheduler
timing, on each sub-batch's pre-canon H) and the Clifford depth budget (per
snapshot, on that snapshot's H) — on top of β's routed-depth charge on
inter-module CNOTs.  β = 1 is the unmodified pipeline.

The schedule is held fixed at a single ASAP candidate so that the effect
measured here is attributable to **representation freedom alone**; schedule
freedom is quantified separately by the main pipeline generators.

> **Disclaimer:** tier, space and routing values are *heuristic compiler
> diagnostics*, not theorem-level physical resource bounds.
""")


# ─── Section 0: Imports & helpers ──────────────────────────────────────────────
md("## 0. Setup")

code(r"""
import sys, math, json, pathlib, dataclasses, time as _time_mod
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = pathlib.Path(r"ROOT_PLACEHOLDER")
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from IPython.display import display as _display

import first_pass_ppr as fp
fp.load_qiskit_support()

from qiskit import QuantumCircuit

from first_pass_ppr import expand_circuit_to_raw_pprs
from efficient_policy_a import run_efficient_policy_a
from ec_demand_pass import PPRToECDemandConfig
from schedule_simplification import simplify_asap_slots
from efficient_scheduler import (
    simplified_slots_to_cliques,
    solve_efficient_schedule,
    EfficientSchedulerConfig,
)
from qldpc_slack_optimization import build_ppm_h_matrix, QLDPCSlackOptimizationConfig
from surgery_tiers import SurgeryCostConfig, build_alpha_by_tier, estimate_clique_surgery_cost
from critical_path_dp import compute_asap_slots

# Standalone routing extension (scripts/routing_aware_canon.py)
from routing_aware_canon import (
    CostWeights, locality_defect, pipeline_seed_set, r_meas,
    routing_aware_trace, score_steps, tier_budget, validate_all_deterministic,
)

TIER_NAMES_SHORT = {-1: 'Invalid', 0: 'T0: Disjoint', 1: 'T1: Overlap',
                    2: 'T2: Regular', 3: 'T3: Nonreg'}

print("Setup complete.")
""")


# ─── Section 1: User-editable input ────────────────────────────────────────────
md(r"""
## 1. User Input — Circuit & Config

Edit **only this cell**. Run all cells afterwards.

| Parameter | Meaning |
|-----------|---------|
| `N_FACTORIES` (F) | magic-state factories; each scheduler sub-batch holds ≤ F demands |
| `PERIODS` (p) | factory periods swept; p sets the tier-dependent Clifford budget |
| `N_MODULES` | data-qubit modules (contiguous blocks); ancillas carry no module |
| `BETAS` (β) | routed-depth charge of one inter-module CNOT **and** scale factor on the tier time of module-crossing PPM batches, α_τ → β·α_τ when R_meas > 0 (β = 1 is the pipeline's own accounting) |
| `LAM_FACS` | routing weight λ: the price of one link as a fraction of the sub-batch's initial space S_0 |
| `LAM_TABLE` | the λ compared with λ = 0 in the Section 11 table |
| `N_RANDOM_SEEDS` | random row-permutation seeds, on top of the 9 deterministic ones |
""")

_section1_src = r"""
# ══════════════════════════════════════════════════════════════════════════════
#  EDIT THIS CELL — define your circuit and routing config
# ══════════════════════════════════════════════════════════════════════════════

# ── Circuit ───────────────────────────────────────────────────────────────────
BENCHMARK_CIRCUIT_NAME = "sat_n11"
BENCHMARK_CIRCUIT_PATH = (
    ROOT
    / "benchmarks" / "qasmbench" / "clifford-t-pbc-gridtrans" / "small-size"
    / f"{BENCHMARK_CIRCUIT_NAME}.qasm"
)
qc = QuantumCircuit.from_qasm_file(str(BENCHMARK_CIRCUIT_PATH))
NUM_QUBITS = qc.num_qubits
CIRCUIT_TITLE = f"{BENCHMARK_CIRCUIT_NAME} (QASMBench small-size, Clifford+T via gridsynth, PBC-compatible basis)"
FIGURES_DIR = pathlib.Path(r"FIGURES_DIR_PLACEHOLDER")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Scheduler / surgery ───────────────────────────────────────────────────────
CODE_DISTANCE = 8
N_FACTORIES   = 10
PERIODS       = [50, 100]

EC_DEMAND_CONFIG = PPRToECDemandConfig(
    code_distance=CODE_DISTANCE,
    ppm_d_factor=1,
    ppm_constant_cycles=0,
    injection_cycles=0,
    feedforward_cycles=0,
    correction_cycles=0,
)
SURGERY_CONFIG = SurgeryCostConfig(
    code_distance=CODE_DISTANCE,
    alpha_tier0_time=1.0,
    alpha_tier1_time=1.0,
    alpha_tier2_time=2.0,
    alpha_tier3_time=4.0,
)

# ── Routing ───────────────────────────────────────────────────────────────────
N_MODULES      = 2
BETAS          = [2, 4, 8, 16, 32, 64]   # doubling; beta < 1 would make cross-module operations cheaper than local ones
# lambda = price of one link as a fraction of the sub-batch's initial space S_0 (decades)
LAM_FACS       = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
LAM_TABLE      = 0.01   # lambda compared with lambda = 0 in Section 11
CIRC_WEIGHT    = 2   # R_circ counted twice in the objective: C and C^dagger
assert LAM_FACS[0] == 0.0 and LAM_TABLE in LAM_FACS
N_RANDOM_SEEDS = 8

# ── conditional alpha scaling ─────────────────────────────────────────────────
# A PPM batch whose measurement crosses modules (R_meas(H) > 0) uses tier time
# beta * alpha_tau; a module-local batch (R_meas(H) = 0) keeps alpha_tau.
# Used for PPM durations (scheduler timing) and the tier-dependent depth budget.
SURGERY_BY_BETA = {
    _b: dataclasses.replace(
        SURGERY_CONFIG,
        alpha_tier0_time=_b * SURGERY_CONFIG.alpha_tier0_time,
        alpha_tier1_time=_b * SURGERY_CONFIG.alpha_tier1_time,
        alpha_tier2_time=_b * SURGERY_CONFIG.alpha_tier2_time,
        alpha_tier3_time=_b * SURGERY_CONFIG.alpha_tier3_time,
    )
    for _b in BETAS
}

def surgery_config_for(beta, rmeas):
    # tier times for a PPM batch with R_meas = rmeas, at this beta
    return SURGERY_BY_BETA[beta] if rmeas > 0 else SURGERY_CONFIG

print(f"Circuit: {CIRCUIT_TITLE}")
print(f"  Qubits: {NUM_QUBITS}  |  Gates: {len(qc.data)}")
print(f"  F={N_FACTORIES}  p={PERIODS}  d={CODE_DISTANCE}")
print(f"  modules={N_MODULES}  beta={BETAS}  seeds=9 det + {N_RANDOM_SEEDS} random")
print(f"  alpha_tau -> beta * alpha_tau for batches with R_meas > 0,  base alpha (T0..T3) = "
      f"{[SURGERY_CONFIG.alpha_tier0_time, SURGERY_CONFIG.alpha_tier1_time, SURGERY_CONFIG.alpha_tier2_time, SURGERY_CONFIG.alpha_tier3_time]}")
print(f"  objective S_tau + lambda * S_0 * (R_meas + {CIRC_WEIGHT} R_circ),  S_0 = S_tau before canonicalization")
print(f"  lambda grid (fraction of S_0 per link) = {LAM_FACS}")
"""
_section1_src = _section1_src.replace(
    'BENCHMARK_CIRCUIT_NAME = "sat_n11"',
    f'BENCHMARK_CIRCUIT_NAME = "{BENCHMARK_CIRCUIT_NAME_PARAM}"',
).replace(
    "small-size",
    f"{_tier}-size",
).replace(
    "FIGURES_DIR_PLACEHOLDER",
    str(_html_dir),
)
code(_section1_src)


# ─── Section 2: First pass — PPR expansion ────────────────────────────────────
md(r"""
## 2. First Pass — PPR Expansion

`expand_circuit_to_raw_pprs` decomposes every gate into Pauli Product Rotations
`R_P(θ) = exp(-iθP/2)`.  T-like PPRs have `|θ| ≈ π/4`; Clifford PPRs have `|θ| ≈ π/2`.

Unitary verification is skipped, as in the main pipeline generators: the dense
2ⁿ × 2ⁿ `Operator` comparison grows exponentially with qubit count, and the
PPR-expansion correctness is established elsewhere in this repo.
""")

code(r"""
_, raw_pprs = expand_circuit_to_raw_pprs(qc)

n_raw   = len(raw_pprs)
n_t_raw = sum(1 for p in raw_pprs if abs(abs(p.qiskit_angle) - math.pi / 4) < 0.01)
n_c_raw = sum(1 for p in raw_pprs if abs(abs(p.qiskit_angle) - math.pi / 2) < 0.01)

print(f"Raw PPR count : {n_raw}")
print(f"  T-like      : {n_t_raw}")
print(f"  Clifford    : {n_c_raw}")
""")


# ─── Section 3: Policy A ───────────────────────────────────────────────────────
md(r"""
## 3. Policy A — Efficient Clifford-Frame (Streaming Tableau)

Policy A commutes all Clifford PPRs to the right of all T-like PPRs, producing the
canonical layout `[T-like₁ … T-likeₙ | Clifford₁ … Cliffordₘ]`.  Only the T-like
part is scheduled and canonicalized.
""")

code(r"""
_t0 = _time_mod.perf_counter()
ea_result = run_efficient_policy_a(raw_pprs)
_t_ea = _time_mod.perf_counter() - _t0

final_seq = ea_result.final_sequence
t_pprs = ea_result.t_like_pprs

# t_like_pprs must be exactly the T-like part of final_sequence (what the main
# generators extract by angle) -- same objects, same order.
_t_by_angle = [p for p in final_seq if abs(abs(p.qiskit_angle) - math.pi / 4) < 1e-9]
assert len(_t_by_angle) == len(t_pprs) and all(a is b for a, b in zip(_t_by_angle, t_pprs)), \
    "t_like_pprs differs from the angle-filtered final_sequence"
N_T = len(t_pprs)

print("Efficient Policy A — output summary")
print(f"  {'Metric':<30}  {'Value':>10}")
print("  " + "-" * 44)
print(f"  {'T-like PPRs (output)':<30}  {ea_result.n_t_like:>10}")
print(f"  {'Clifford PPRs (tail)':<30}  {ea_result.n_clifford:>10}")
print(f"  {'Total output PPRs':<30}  {len(ea_result.final_sequence):>10}")
print(f"  {'Qubits':<30}  {ea_result.n_qubits:>10}")
print(f"  {'Wall time (ms)':<30}  {_t_ea*1e3:>10.2f}")
print(f"  t_like_pprs == angle-filtered final_sequence: OK")
""")


# ─── Section 4: M0 critical-path DP ───────────────────────────────────────────
md(r"""
## 4. M0 Critical-Path DP — ASAP Slot Allocation (K = 1)

```
dp[j] = 1 + max(dp[i]  for all i < j  with  {P_i, P_j} ≠ 0)
asap[j] = dp[j] - 1      (0-indexed slot index)
```

T-like PPRs in the same ASAP slot commute pairwise and can be co-scheduled.
A **single** ASAP candidate is used (no Kahn K-candidate search), so the
schedule is identical for every (β, λ) below.
""")

code(r"""
_cp = compute_asap_slots([str(p.pauli) for p in t_pprs])
M0, asap, slots = _cp.M0, _cp.asap, _cp.slots

print(f"T-like PPRs        : {N_T}")
print(f"M0 (ASAP slots)    : {M0}")
print(f"DP wall time       : {_cp.wall_time_s*1e3:.2f} ms")
_sizes = [len(slots.get(s, [])) for s in range(M0)]
print(f"Slot size min/mean/max : {min(_sizes)} / {np.mean(_sizes):.2f} / {max(_sizes)}")
print(f"Slots with > F={N_FACTORIES} demands (split into sub-batches): "
      f"{sum(1 for c in _sizes if c > N_FACTORIES)}")
""")

code(r"""
# Bar chart of ASAP slot sizes -- or a size histogram when M0 is large
WIDE_PLOT_MAX_WIDTH_INCHES = 30
slot_counts = [len(slots.get(s, [])) for s in range(M0)]
_slot_width = max(6, M0 * 0.8 + 2)

fig, ax = plt.subplots(figsize=(8, 4) if _slot_width > WIDE_PLOT_MAX_WIDTH_INCHES
                       else (_slot_width, 4))
ax.set_facecolor('#FAFAFA')
if _slot_width > WIDE_PLOT_MAX_WIDTH_INCHES:
    ax.hist(slot_counts, bins=range(0, max(slot_counts, default=0) + 2),
            color='#4C78A8', edgecolor='#333', lw=0.6)
    ax.axvline(N_FACTORIES, color='#54A24B', lw=2.0, ls='--', label=f'F = {N_FACTORIES}')
    ax.set_xlabel("T-like PPRs in slot", fontsize=11)
    ax.set_ylabel("Number of slots", fontsize=11)
    ax.set_title(f"ASAP slot-size distribution (M0 = {M0},  N_T = {N_T})",
                 fontsize=12, fontweight='bold')
else:
    colors = ['#4C78A8' if c <= N_FACTORIES else '#E45756' for c in slot_counts]
    ax.bar(range(M0), slot_counts, color=colors, edgecolor='#333', lw=0.8, alpha=0.9)
    ax.axhline(N_FACTORIES, color='#54A24B', lw=2.0, ls='--', label=f'F = {N_FACTORIES}')
    ax.set_xlabel("ASAP Slot Index", fontsize=12)
    ax.set_ylabel("T-like PPRs in Slot", fontsize=12)
    ax.set_title(f"ASAP Slot Allocation (M0 = {M0},  N_T = {N_T})",
                 fontsize=13, fontweight='bold')
    ax.set_xticks(range(M0))
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
""")


# ─── Section 5: Within-cycle simplification ───────────────────────────────────
md(r"""
## 5. Within-Cycle Simplification

`simplify_asap_slots` cancels or merges T-like PPRs within each ASAP slot:

| Composition | Rule | Outcome |
|-------------|------|---------|
| `R_P(+π/4) · R_P(-π/4)` | T · T† = I | both removed |
| `R_P(+π/4) · R_P(+π/4)` | T · T = S | both removed (S is Clifford) |
| `R_P(-π/4) · R_P(-π/4)` | Tdg · Tdg = Sdg | both removed (Sdg is Clifford) |
""")

code(r"""
simplified_slots, simp_stats = simplify_asap_slots(slots, t_pprs)
N_T_after = simp_stats.N_T_simplified
print(f"Simplification stats:")
print(f"  PPRs removed by T·T† cancellation : {simp_stats.n_removed_cancel}")
print(f"  PPRs removed by T·T=S merging     : {simp_stats.n_removed_clifford}")
print(f"  T-PPRs before simplification      : {N_T}")
print(f"  T-PPRs after simplification       : {N_T_after}")
print(f"  Empty cycles eliminated           : {simp_stats.n_empty_cycles}")
""")


# ─── Section 6: Efficient scheduling ──────────────────────────────────────────
md(r"""
## 6. Efficient Scheduling — Scheduler Sub-Batches

`solve_efficient_schedule` splits each slot into ⌈t_j / F⌉ contiguous
sub-batches of at most F demands, one per supply cycle.  **These sub-batches,
grouped by start cycle, are exactly the cliques the QLDPC optimizer
canonicalizes**, so routing-aware canonicalization runs on every one of them and
the sums below are true circuit-level totals.

Each sub-batch becomes a PPM matrix `H` over the data qubits plus one dedicated
ancilla per row (`build_ppm_h_matrix`).

The scheduler is run once per p with the base tier times; it fixes the
sub-batches and each one's pre-canon tier.  Sub-batch *contents* and their
order depend on F only (checked below).  The conditional β·α_τ timing needs
each sub-batch's R_meas, so it is evaluated in Section 7 once the module
partition is defined.
""")

code(r"""
cliques = simplified_slots_to_cliques(simplified_slots, EC_DEMAND_CONFIG)

SUBBATCHES = {}   # p -> [(start_cycle, H, total_n, logical_idx, ancilla_idx)]
SCHED_TIERS = {}  # p -> scheduler tier of each sub-batch (pre-canon H), in schedule order
SCHED_BASE = {}   # p -> scheduler metadata with the base (unscaled) tier times
for _p in PERIODS:
    _sched = solve_efficient_schedule(
        cliques, EfficientSchedulerConfig(num_factories=N_FACTORIES, factory_period=_p),
        surgery_cost_config=SURGERY_CONFIG, num_qubits=NUM_QUBITS,
    )
    _groups = {}
    for _dm in _sched.scheduled_demands:
        _groups.setdefault(_dm.start_cycle, []).append(_dm)
    _built = []
    for _cy in sorted(_groups):
        _labels = [_dm.pauli_label for _dm in _groups[_cy]]
        _H, _tn, _lg, _an = build_ppm_h_matrix(_labels, NUM_QUBITS)
        _built.append((_cy, _H, _tn, _lg, _an))
    SUBBATCHES[_p] = _built
    SCHED_TIERS[_p] = [int(_groups[_cy][0].tier_id) for _cy in sorted(_groups)]
    _ks = [_H.shape[0] for _c, _H, _t, _l, _a in _built]
    _tiers = {}
    for _t in SCHED_TIERS[_p]:
        _tiers[_t] = _tiers.get(_t, 0) + 1
    SCHED_BASE[_p] = dict(
        n_cliques=len(_built), n_dem=sum(_ks), kmax=max(_ks) if _ks else 0,
        makespan=_sched.makespan_cycles, sched_tiers=dict(sorted(_tiers.items())),
    )

# sub-batch contents, and their order, must not depend on p
_ref = [_H for _c, _H, _t, _l, _a in SUBBATCHES[PERIODS[0]]]
for _p in PERIODS[1:]:
    _cur = [_H for _c, _H, _t, _l, _a in SUBBATCHES[_p]]
    assert len(_cur) == len(_ref) and all(np.array_equal(a, b) for a, b in zip(_ref, _cur)), \
        f"sub-batch contents differ between p={PERIODS[0]} and p={_p}"

print(f"Simplified ASAP slots {len(cliques)}  ->  scheduler sub-batches (F={N_FACTORIES})")
print(f"  {'p':>4}  {'sub-batches':>11}  {'max k':>5}  {'covered':>13}  "
      f"{'makespan (base alpha)':>21}  scheduler tiers")
print("  " + "-" * 83)
for _p in PERIODS:
    _m = SCHED_BASE[_p]
    _cov = f"{_m['n_dem']}/{N_T_after}"
    print(f"  {_p:>4}  {_m['n_cliques']:>11}  {_m['kmax']:>5}  {_cov:>13}  "
          f"{_m['makespan']:>21}  "
          + ", ".join(f"{TIER_NAMES_SHORT[t]}: {c}" for t, c in _m['sched_tiers'].items()))
print(f"\nSub-batch contents identical across p = {PERIODS}: OK")
""")


# ─── Section 7: Module model ──────────────────────────────────────────────────
md(r"""
## 7. Module Model — Partition μ and Locality Defect δ

`μ` assigns each **data** qubit to one of `N_MODULES` contiguous blocks.
Ancilla qubits carry no module: each PPM's magic state can be delivered
wherever the measurement is performed.

| Quantity | Definition | Nature |
|----------|------------|--------|
| R_meas(H) | Σ_r (#modules touched by row r − 1) | state function of the clique matrix |
| R_circ(C) | # CNOTs in the pre-circuit with μ(control) ≠ μ(target) | path function of the canonicalization |
| δ(H) | rank(D) − Σ_m dim V_m | minimum R_meas reachable by **row operations alone** (free) |

`D` is the data-qubit block of `H`; `V_m` is the subspace of the row space
supported entirely inside module m.  δ is the recombination floor: R_meas
below δ needs Clifford gates, which cost depth.

### Scheduler timing under conditional α

A sub-batch whose pre-canon H crosses modules (R_meas > 0) gets PPM duration
round(β·α_τ·d); a module-local one keeps round(α_τ·d).  `solve_efficient_schedule`
takes a single tier-time config for all sub-batches, so its timing rule is
replayed per sub-batch (same order, same arithmetic):

```
duration = max(1, round(α·d))     start = c·p     c += max(1, ⌈duration / p⌉)
makespan = max(start + duration)
```

With base tier times the replay must reproduce the scheduler's makespan exactly
(asserted).
""")

code(r"""
def make_partition(n_data, n_modules=2):
    per = -(-n_data // n_modules)
    return [min(q // per, n_modules - 1) for q in range(n_data)]

MU = make_partition(NUM_QUBITS, N_MODULES)
MODULE_SIZES = tuple(sum(1 for x in MU if x == m) for m in range(N_MODULES))

_built0 = SUBBATCHES[PERIODS[0]]   # contents identical for every p
DELTAS = [locality_defect(_H, NUM_QUBITS, _tn, MU, N_MODULES)
          for _c, _H, _tn, _l, _a in _built0]
RMEAS0 = [r_meas(_H, NUM_QUBITS, _tn, MU) for _c, _H, _tn, _l, _a in _built0]
DELTA_TOT = sum(DELTAS)
N_CROSSING0 = sum(1 for r in RMEAS0 if r > 0)
# S_0: surgery space of each sub-batch before canonicalization (same call as the
# snapshot scorer, so it equals the space of that sub-batch's initial snapshot);
# sets the per-sub-batch link price lambda * S_0 in Section 10
S0 = [estimate_clique_surgery_cost(_H, _tn, SURGERY_CONFIG).estimated_space
      for _c, _H, _tn, _l, _a in _built0]
assert all(0 < s < float("inf") for s in S0), "S_0 must be positive and finite"

print(f"Data qubits {NUM_QUBITS}  ->  modules {MODULE_SIZES}")
print(f"  mu = {MU}")
print()
print(f"Over all {len(_built0)} sub-batches:")
print(f"  sum R_meas before canonicalization  : {sum(RMEAS0)}")
print(f"  sum delta (row-operation floor)     : {DELTA_TOT}")
print(f"  sub-batches already module-local    : {len(RMEAS0) - N_CROSSING0}")
print(f"  sub-batches crossing modules        : {N_CROSSING0}   (scaled to beta*alpha_tau)")
print(f"  sub-batches with delta > 0          : {sum(1 for d in DELTAS if d > 0)}")
print(f"  S_0 per sub-batch (initial S_tau)   : min {min(S0):.1f}, "
      f"mean {sum(S0) / len(S0):.1f}, max {max(S0):.1f};  sum {sum(S0):.1f}")


def scheduled_makespan(tiers, configs, p):
    # solve_efficient_schedule's timing rule, with a tier-time config per sub-batch
    c = mk = 0
    for t, cfg in zip(tiers, configs):
        dur = max(1, round(build_alpha_by_tier(cfg).get(int(t), 1.0) * CODE_DISTANCE))
        mk = max(mk, c * p + dur)
        c += max(1, math.ceil(dur / p))
    return mk

SCHED_META = {}   # (p, beta) -> scheduler metadata, makespan under conditional alpha
for _p in PERIODS:
    _base = scheduled_makespan(SCHED_TIERS[_p], [SURGERY_CONFIG] * len(RMEAS0), _p)
    assert _base == SCHED_BASE[_p]['makespan'], \
        f"timing replay {_base} != scheduler makespan {SCHED_BASE[_p]['makespan']} at p={_p}"
    for _beta in BETAS:
        _cfgs = [surgery_config_for(_beta, _rm) for _rm in RMEAS0]
        SCHED_META[(_p, _beta)] = dict(SCHED_BASE[_p],
                                       makespan=scheduled_makespan(SCHED_TIERS[_p], _cfgs, _p))

print()
print(f"Timing replay reproduces the scheduler with base alpha at p = {PERIODS}: OK")
print(f"  {'p':>4}  {'beta':>4}  {'makespan (pre-canon, conditional alpha)':>40}")
print("  " + "-" * 52)
for _p in PERIODS:
    for _beta in BETAS:
        print(f"  {_p:>4}  {_beta:>4}  {SCHED_META[(_p, _beta)]['makespan']:>40}")
""")


# ─── Section 8: Validation gate ───────────────────────────────────────────────
md(r"""
## 8. Validation Gate — Routing Tracer ≡ Pipeline Tracer

`routing_aware_trace` re-implements only the *control flow* of the pipeline's
greedy pivot loop (algebra primitives are imported from `canonicalization.py`).
With baseline policies and β = 1 it must reproduce
`canonicalization_trajectory.trace_greedy_canonicalization` **exactly** —
same operation sequence, same final H.

This is checked for each of the 9 deterministic pipeline seeds on **every**
sub-batch.  The 8 random seeds are row permutations of H drawn exactly as the
pipeline draws them -- `default_rng(random_seed + clique_id)`, with clique_id
the sub-batch's start-cycle order -- and fed through the same tracer.
""")

code(r"""
_t0 = _time_mod.perf_counter()
_n_ok = _n_all = 0
_bad = []
for _i, (_c, _H, _tn, _l, _an) in enumerate(_built0):
    for _sid, _ok in validate_all_deterministic(_H, _tn, NUM_QUBITS, MU, _an):
        _n_all += 1
        _n_ok += int(_ok)
        if not _ok:
            _bad.append((_i, _sid))
print(f"Deterministic seeds matched: {_n_ok}/{_n_all}  "
      f"({len(_built0)} sub-batches x 9 seeds)   [{_time_mod.perf_counter() - _t0:.1f}s]")
assert not _bad, f"routing tracer diverges from pipeline tracer: {_bad[:10]}"
print("Validation gate: PASS")
""")


# ─── Section 9: Routing-aware canonicalization ────────────────────────────────
md(r"""
## 9. Routing-Aware Canonicalization — Feasible-Prefix Pools

For each sub-batch and each β, all 17 seeds are traced.  Every snapshot of
every trajectory is scored with its tier, its **routed depth**, S_τ, R_meas and
R_circ.  An inter-module CNOT is charged β depth layers instead of 1:

```
depth[c], depth[t]  <-  max(depth[c], depth[t]) + (1 if μ(c) = μ(t) else β)
```

A snapshot is **feasible** if its routed depth fits the pipeline's
tier-dependent budget for that snapshot's tier at period p.  The tier time
depends on whether **that snapshot's** PPM batch crosses modules:

```
α_eff = β · α_τ   if R_meas(H_snapshot) > 0      (crossing)
α_eff =     α_τ   if R_meas(H_snapshot) = 0      (module-local)

r = round(α_eff · d) mod p        D = ⌊(p − r) / 2d⌋   (0 if r = 0)
```

So β enters twice: inter-module CNOTs cost β layers, and a crossing snapshot's
budget depends on β through r.  A module-local snapshot keeps the unscaled
budget for every β.  Because r is taken mod p, the crossing budget is not
monotone in β: once β·α_τ·d exceeds p the PPM spans more than one period and
the leftover slack in its last period sets the budget.  Pools depend on (p, β)
but not on λ.
""")

code(r"""
POOLS = {}            # (p, beta) -> [pool per sub-batch]
BUDGETS = {}          # (p, beta) -> {"local": {tier: D}, "cross": {tier: D}}
TIERS_SEEN = {}       # p -> sorted tiers over all scored snapshots
PIPELINE_RANDOM_SEED = QLDPCSlackOptimizationConfig().random_seed   # pipeline default
# S_tau does not depend on alpha, so scoring uses the base config
_w0 = CostWeights(surgery=SURGERY_CONFIG, lam_meas=0.0, lam_circ=0.0)

for _p in PERIODS:
    print(f"=== p={_p}  F={N_FACTORIES} ===   module-local budgets (R_meas = 0) "
          f"{ {t: tier_budget(t, SURGERY_CONFIG, _p) for t in range(4)} }")
    _seen = set()
    _t0 = _time_mod.perf_counter()
    for _beta in BETAS:
        BUDGETS[(_p, _beta)] = {
            "local": {t: tier_budget(t, SURGERY_CONFIG, _p) for t in range(4)},
            "cross": {t: tier_budget(t, SURGERY_BY_BETA[_beta], _p) for t in range(4)},
        }
        _pools = []
        for _i, (_cy, _H, _tn, _lg, _an) in enumerate(SUBBATCHES[_p]):
            _pool = []
            # random permutations drawn exactly as the pipeline draws them:
            # default_rng(random_seed + clique_id), clique_id = start-cycle order
            for _sid, _Hs, _kw in pipeline_seed_set(_H, n_random=N_RANDOM_SEEDS,
                                                    rng_seed=PIPELINE_RANDOM_SEED + _i):
                _res = routing_aware_trace(_Hs, _tn, NUM_QUBITS, MU,
                                           frozen_qubits=frozenset(_an),
                                           beta=_beta, **_kw)
                for _e in score_steps(_res, NUM_QUBITS, _tn, MU, _w0):
                    _seen.add(_e["tier"])
                    # beta*alpha_tau only if this snapshot's PPMs cross modules
                    _surg = surgery_config_for(_beta, _e["r_meas"])
                    if _e["depth"] <= tier_budget(_e["tier"], _surg, _p):
                        _pool.append(_e)
            _pools.append(_pool)
        POOLS[(_p, _beta)] = _pools
        print(f"  beta={_beta}: crossing budgets (R_meas > 0) {BUDGETS[(_p, _beta)]['cross']}  "
              f"{sum(len(x) for x in _pools):>7} feasible snapshots   "
              f"[{_time_mod.perf_counter() - _t0:.0f}s]")
    TIERS_SEEN[_p] = sorted(_seen)
    print(f"  tiers occurring: {TIERS_SEEN[_p]}")
    print()
""")


# ─── Section 10: lambda selection & heatmaps ─────────────────────────────────
md(r"""
## 10. λ Selection and (β, λ) Heatmaps

Per sub-batch, one prefix is selected from its pool by

```
argmin   S_τ + λ · S_0 · (R_meas + 2 R_circ)      tie-break: tier, routed depth
```

taken over all 17 seeds and all feasible prefixes at once.  S_0 is that
sub-batch's surgery space before canonicalization (Section 7), so λ is the
price of one link as a fraction of the clique's own initial space: dividing by
S_0 shows the selection trades *relative* space S_τ / S_0 against links, the
same way in every clique.  R_circ is weighted 2 because each crossing CNOT of C
is executed again in C†.  Only this single total is minimised; the first three
heatmap rows report how that one selection decomposes, so an individual row
need not be monotone in λ.  The fourth row is the post-canon makespan of that
same selection (below).

The dashed line uses the budgets printed in Section 9: the largest budget among
the occurring tiers for a module-local snapshot (base α_τ, the same for every
β) and for a module-crossing snapshot (β·α_τ).  A cross-module CNOT needs β
routed layers, so a snapshot containing one can be feasible only where
β ≤ max(local, crossing).  The line marks each boundary from a row where that
holds to the next row where it does not; in rows past it R_circ is identically
zero.

**Post-canon makespan.**  The makespan of Section 7 uses each sub-batch's
pre-canon tier and R_meas.  The PPMs actually measured are those of the selected
prefix, so for every (p, β, λ) the same timing rule is replayed with the
selected prefix's tier τ and its R_meas (β·α_τ if it still crosses modules,
α_τ otherwise):

```
duration = max(1, round(α·d))     start = c·p     c += max(1, ⌈duration / p⌉)     makespan = max(start + duration)
```

Replaying with each sub-batch's initial (pre-canon) snapshot must reproduce the
Section 7 makespan exactly; this is asserted.
""")

code(r"""
GRID = {}            # (p, beta) -> {lam_fac: (sum S_tau, sum R_meas, sum R_circ)}
MAKESPAN_POST = {}   # (p, beta) -> {lam_fac: post-canon makespan}
for (_p, _beta), _pools in POOLS.items():
    # each pool starts with det_default's initial snapshot, whose space is S_0
    for _i, _pl in enumerate(_pools):
        assert _pl and _pl[0]["step"] == 0 and abs(_pl[0]["surgery"] - S0[_i]) <= 1e-9 * S0[_i], \
            f"S_0 mismatch at sub-batch {_i}"
    # replaying with the initial snapshots must give the pre-canon makespan
    _mk_init = scheduled_makespan([_pl[0]["tier"] for _pl in _pools],
                                  [surgery_config_for(_beta, _pl[0]["r_meas"]) for _pl in _pools], _p)
    assert _mk_init == SCHED_META[(_p, _beta)]['makespan'], \
        f"initial-snapshot replay {_mk_init} != pre-canon makespan {SCHED_META[(_p, _beta)]['makespan']}"
    _row, _mk = {}, {}
    for _f in LAM_FACS:
        _s = _m = _c = 0.0
        _tiers_sel, _cfgs_sel = [], []
        for _i, _pl in enumerate(_pools):
            if _pl:
                _lam = _f * S0[_i]          # link price for this sub-batch
                _e = min(_pl, key=lambda x: (x["surgery"]
                                             + _lam * (x["r_meas"] + CIRC_WEIGHT * x["r_circ"]),
                                             x["tier"], x["depth"]))
                _s += _e["surgery"]; _m += _e["r_meas"]; _c += _e["r_circ"]
                # selected prefix sets the PPM duration: its tier, and beta*alpha if it crosses
                _tiers_sel.append(_e["tier"])
                _cfgs_sel.append(surgery_config_for(_beta, _e["r_meas"]))
        _row[_f] = (_s, _m, _c)
        _mk[_f] = scheduled_makespan(_tiers_sel, _cfgs_sel, _p)
    GRID[(_p, _beta)] = _row
    MAKESPAN_POST[(_p, _beta)] = _mk

for _p in PERIODS:
    print(f"=== p={_p} ===   entries: sum R_meas / sum R_circ")
    print(f"  {'beta':>4}  " + "  ".join(f"{'l=' + format(f, 'g'):>9}" for f in LAM_FACS))
    for _beta in BETAS:
        _row = GRID[(_p, _beta)]
        print(f"  {_beta:>4}  " + "  ".join(
            f"{format(_row[f][1], '.0f') + '/' + format(_row[f][2], '.0f'):>9}" for f in LAM_FACS))
    print()

print("Initial-snapshot replay reproduces the pre-canon makespan for every (p, beta): OK")
for _p in PERIODS:
    print(f"=== p={_p} ===   makespan: pre-canon | post-canon at each lambda")
    print(f"  {'beta':>4}  {'pre':>7} | " + "  ".join(f"{'l=' + format(f, 'g'):>8}" for f in LAM_FACS))
    for _beta in BETAS:
        print(f"  {_beta:>4}  {SCHED_META[(_p, _beta)]['makespan']:>7} | " + "  ".join(
            f"{MAKESPAN_POST[(_p, _beta)][f]:>8}" for f in LAM_FACS))
    print()
""")

code(r"""
# Same figure as scripts/demo_routing_pipeline_sweep.py.  Drawn under
# matplotlib's default rcParams (not the notebook's inline overrides) so the
# saved file is rendered exactly as the standalone script renders it.
_rc = {k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}
with plt.rc_context(_rc):
    # per cell: (sum S_tau, sum R_meas, sum R_circ, post-canon makespan)
    _cells = {k: {f: GRID[k][f] + (MAKESPAN_POST[k][f],) for f in LAM_FACS} for k in GRID}
    ROWS = [
        (1, r"$\sum R_{meas}$", "inter-module PPM links",           "viridis_r", "{:.0f}", 1.0),
        (2, r"$\sum R_{circ}$", "inter-module CNOTs",               "magma_r",   "{:.0f}", 1.0),
        (0, r"$\sum S_\tau$",   "surgery space (thousands)",        "cividis",   "{:.1f}", 1e-3),
        (3, r"$T_{post}$",      "post-canon makespan (EC cycles)",  "Blues",     "{:.0f}", 1.0),
    ]
    nP = len(PERIODS)
    fig, axes = plt.subplots(len(ROWS), nP, figsize=(6.6 * nP, 4.3 * len(ROWS)),
                             squeeze=False)
    for ri, (idx, sym, desc, cmap, fmt, scale) in enumerate(ROWS):
        allv = [_cells[(p, b)][f][idx] * scale
                for p in PERIODS for b in BETAS for f in LAM_FACS]
        vmin, vmax = min(allv), max(allv)
        for ci, p in enumerate(PERIODS):
            ax = axes[ri][ci]
            Z = np.array([[_cells[(p, b)][f][idx] * scale for f in LAM_FACS]
                          for b in BETAS])
            im = ax.imshow(Z, aspect="auto", origin="lower", cmap=cmap,
                           vmin=vmin, vmax=vmax)
            # per beta row: largest budget among occurring tiers, module-local
            # (base alpha) and module-crossing (beta * alpha)
            tt = TIERS_SEEN[p]
            d_loc = max(tier_budget(t, SURGERY_CONFIG, p) for t in tt) if tt else 0
            d_x = [max(tier_budget(t, SURGERY_BY_BETA[b], p) for t in tt) if tt else 0
                   for b in BETAS]
            fits = [b <= max(d_loc, D) for b, D in zip(BETAS, d_x)]
            ax.set_xticks(range(len(LAM_FACS)))
            ax.set_xticklabels([f"{f:g}" for f in LAM_FACS], fontsize=8, rotation=45)
            ax.set_yticks(range(len(BETAS)))
            ax.set_yticklabels(BETAS, fontsize=9)
            if ri == len(ROWS) - 1:
                ax.set_xlabel("$\\lambda$  (link price as a fraction of $S_0$)", fontsize=11)
            if ci == 0:
                ax.set_ylabel(r"$\beta$" + f"\n{sym}", fontsize=11)
            for i in range(len(BETAS) - 1):
                if fits[i] and not fits[i + 1]:
                    ax.axhline(i + 0.5, color="#E45756", ls="--", lw=1.8)
            ax.set_title(f"{desc}, p={p}, F={N_FACTORIES}", fontsize=9.5, fontweight="bold")
            for yy in range(Z.shape[0]):
                for xx in range(Z.shape[1]):
                    v = Z[yy, xx]
                    # text colour from the cell's actual background brightness
                    rgba = im.cmap(im.norm(v))
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    ax.text(xx, yy, fmt.format(v), ha="center", va="center", fontsize=7,
                            color="black" if lum > 0.5 else "white")
            fig.colorbar(im, ax=ax)

    fig.suptitle(
        f"Routing-aware canonicalization on the full pipeline: {BENCHMARK_CIRCUIT_NAME}, "
        f"F={N_FACTORIES}, d={CODE_DISTANCE}, modules {MODULE_SIZES}",
        fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _fig_path = FIGURES_DIR / f"routing_{BENCHMARK_CIRCUIT_NAME}.png"
    fig.savefig(_fig_path, dpi=130, bbox_inches="tight")
    fig.savefig(_fig_path.with_suffix(".pdf"), bbox_inches="tight")
    _display(fig)
    plt.close(fig)
print(f"Saved: {_fig_path}")
print(f"Saved: {_fig_path.with_suffix('.pdf')}")
""")


# ─── Section 11: Results table ────────────────────────────────────────────────
md(r"""
## 11. Results Table — Objective Change at β = 1

At β = 1 the depth accounting and the tier times (1·α_τ) are identical to the
unmodified pipeline, so the difference between λ = 0 and λ = `LAM_TABLE` is due
entirely to the routing terms of the objective.  Entries are Σ R_meas / Σ R_circ over all sub-batches.
""")

code(r"""
_lt = f"lambda={LAM_TABLE:g}"
print(f"  {'p':>4}  {'sub-batches':>11}  {'sum delta':>9}  {'lambda=0':>10}  "
      f"{_lt:>12}  {'R_meas change':>13}  {'S_tau (k) 0 -> ' + format(LAM_TABLE, 'g'):>22}")
print("  " + "-" * 96)
TABLE_ROWS = []
for _p in PERIODS:
    if (_p, 1) not in GRID:
        continue
    _z, _r = GRID[(_p, 1)][0.0], GRID[(_p, 1)][LAM_TABLE]
    _chg = (f"{100 * (_r[1] - _z[1]) / _z[1]:+.0f}%" if _z[1] else "n/a (already 0)")
    TABLE_ROWS.append(dict(p=_p, n_cliques=SCHED_META[(_p, 1)]['n_cliques'], delta=DELTA_TOT,
                           lam0=(_z[1], _z[2]), lamref=(_r[1], _r[2]),
                           s0=_z[0], sref=_r[0]))
    print(f"  {_p:>4}  {SCHED_META[(_p, 1)]['n_cliques']:>11}  {DELTA_TOT:>9}  "
          f"{format(_z[1], '.0f') + ' / ' + format(_z[2], '.0f'):>10}  "
          f"{format(_r[1], '.0f') + ' / ' + format(_r[2], '.0f'):>12}  {_chg:>13}  "
          f"{format(_z[0] / 1e3, '.1f') + ' -> ' + format(_r[0] / 1e3, '.1f'):>22}")
""")


# ─── Section 12: Summary & export ─────────────────────────────────────────────
md(r"""
## 12. Summary & Export

Writes `routing_<circuit>.json` next to the HTML report: per-(p, β) scheduler
metadata and budgets, module metadata, and the full (p, β, λ) grid of
(Σ S_τ, Σ R_meas, Σ R_circ).
""")

code(r"""
print(f"Circuit              : {BENCHMARK_CIRCUIT_NAME}  ({NUM_QUBITS} data qubits)")
print(f"T-like PPRs          : {N_T} -> {N_T_after} after simplification")
print(f"ASAP slots (K=1)     : {M0}")
print(f"Modules              : {MODULE_SIZES}")
print(f"Sum delta            : {DELTA_TOT}")
print(f"Sub-batches          : {SCHED_BASE[PERIODS[0]]['n_cliques']}, "
      f"covered {SCHED_BASE[PERIODS[0]]['n_dem']}/{N_T_after}; "
      f"{N_CROSSING0} cross modules before canonicalization")
for _p in PERIODS:
    _loc = {t: BUDGETS[(_p, BETAS[0])]['local'].get(t) for t in TIERS_SEEN[_p]}
    print(f"p={_p:<4} tiers {TIERS_SEEN[_p]}, module-local budgets {_loc}")
    for _beta in BETAS:
        _x = {t: BUDGETS[(_p, _beta)]['cross'].get(t) for t in TIERS_SEEN[_p]}
        print(f"    beta={_beta:<2}: crossing budgets {_x}, "
              f"makespan (pre-canon) {SCHED_META[(_p, _beta)]['makespan']}")

_out = {
    "circuit": BENCHMARK_CIRCUIT_NAME,
    "num_qubits": NUM_QUBITS,
    "config": dict(F=N_FACTORIES, periods=PERIODS, d=CODE_DISTANCE, n_modules=N_MODULES,
                   betas=BETAS, lam_facs=LAM_FACS, lam_table=LAM_TABLE, circ_weight=CIRC_WEIGHT,
                   objective="S_tau + lambda * S_0 * (R_meas + circ_weight * R_circ)",
                   lambda_unit="fraction of the sub-batch's initial S_tau (S_0) per link",
                   n_seeds=9 + N_RANDOM_SEEDS, schedule="ASAP (K=1)",
                   alpha_base=[SURGERY_CONFIG.alpha_tier0_time, SURGERY_CONFIG.alpha_tier1_time,
                               SURGERY_CONFIG.alpha_tier2_time, SURGERY_CONFIG.alpha_tier3_time],
                   alpha_scaling="alpha_tau -> beta * alpha_tau if R_meas(H) > 0 else alpha_tau"),
    "N_T": N_T, "N_T_simplified": N_T_after, "M0": M0,
    "module_sizes": list(MODULE_SIZES), "sum_delta": DELTA_TOT,
    "sum_r_meas_initial": sum(RMEAS0),
    "S0_per_subbatch": S0,
    "n_crossing_subbatches_initial": N_CROSSING0,
    "tiers": {str(p): TIERS_SEEN[p] for p in PERIODS},
    "per_point": {f"{p},{b}": dict(SCHED_META[(p, b)],
                                   sched_tiers={str(k): v for k, v in SCHED_META[(p, b)]['sched_tiers'].items()},
                                   budgets_local={str(t): v for t, v in BUDGETS[(p, b)]['local'].items()},
                                   budgets_cross={str(t): v for t, v in BUDGETS[(p, b)]['cross'].items()})
                  for p in PERIODS for b in BETAS},
    "grid": {f"{p},{b}": {format(f, 'g'): list(GRID[(p, b)][f]) for f in LAM_FACS}
             for p in PERIODS for b in BETAS},
    "makespan_post": {f"{p},{b}": {format(f, 'g'): MAKESPAN_POST[(p, b)][f] for f in LAM_FACS}
                      for p in PERIODS for b in BETAS},
}
_json_path = FIGURES_DIR / f"routing_{BENCHMARK_CIRCUIT_NAME}.json"
_json_path.write_text(json.dumps(_out, indent=1))
print(f"\nSaved: {_json_path}")
""")


# ─── Write notebook ──────────────────────────────────────────────────────────
import subprocess
nb = nbformat.v4.new_notebook(cells=cells)
NB_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
print(f"Wrote {NB_PATH}")

# ─── Execute notebook (saves outputs back into .ipynb) ───────────────────────
print(f"Executing notebook ...")
result = subprocess.run(
    [
        "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
        "--ExecutePreprocessor.timeout=86400",
        str(NB_PATH),
    ],
    capture_output=True, text=True,
)
if result.returncode != 0:
    print("nbconvert execute FAILED:")
    print(result.stderr[-3000:])
    raise SystemExit(1)

# ─── Export HTML (no-input, no re-execution) ─────────────────────────────────
print(f"Exporting HTML to {_html_dir} ...")
result = subprocess.run(
    [
        "jupyter", "nbconvert", "--to", "html", "--no-input",
        f"--output-dir={_html_dir}",
        str(NB_PATH),
    ],
    capture_output=True, text=True,
)
if result.returncode != 0:
    print("nbconvert HTML export FAILED:")
    print(result.stderr[-3000:])
else:
    _html_name = NB_PATH.stem + ".html"
    print(f"HTML report: {_html_dir / _html_name}")

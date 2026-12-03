"""
Routing-aware canonicalization generator v2, gridsynth (gridtrans) QASM lineage.

PARALLEL VARIANT of make_qldpc_pipeline_dp_asap_gridtrans_routing_v2.py.
Identical computation and outputs; the only change is that Section 8 (validation
gate) and Section 9 (per-sub-batch routing-aware trace) run the sub-batches on
N_WORKERS processes instead of one loop.  The per-sub-batch work lives in
scripts/routing_v2_parallel_worker.py (Windows workers cannot receive functions
defined in a notebook cell).  Sub-batches are independent -- each one's random
seeds come from its own index -- and results are reassembled in sub-batch order,
so every downstream number equals the serial v2 result.  It writes to the same
v2 folders and file names, so its results sit alongside serial v2 results.

v2 starts as a copy of make_qldpc_pipeline_dp_asap_gridtrans_routing.py (v1);
it writes to its own output folders so v1's results are never overwritten.

What v2 changes relative to v1:
  - operating point beta = 16, F = 10, p = 100, d = 8; beta = 1 is also run as
    the dS baseline (no p sweep);
  - lambda in {0, 10}: the price of one link as a fraction of the sub-batch's
    initial surgery space S_0 (its S_tau before canonicalization);
  - reported: dS = S(beta=16, lambda=10) / S(beta=1, lambda=0) - 1, the selected
    surgery space sum S_tau relative to the unmodified pipeline, and
    dT = T(beta=16, lambda=10) / T(beta=16, lambda=0) - 1, the post-canon
    makespan relative to routing-blind selection at the same beta;
  - objective  S_tau + lambda * S_0 * (R_meas + 2 R_circ): each crossing CNOT of the
    pre-circuit C is executed twice, once in C and once in C^dagger;
  - results tables and JSON; no heatmaps.

Notebook-generator form of scripts/demo_routing_pipeline_sweep.py, laid out
like the latest pipeline generators (make_qldpc_pipeline_dp_asap_gridtrans_r3.py).
Same front end, sub-batches, 17-seed routing-aware trace and budget filter as
the script, with one difference: the 8 random seeds are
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
      -> routing_aware_trace x 17 seeds, at beta = 1 and beta = 16
      -> budget filter (tier-dependent, routed depth)
      -> argmin  S_tau + lambda * S_0 * (R_meas + 2 R_circ)   per sub-batch, per (beta, lambda)
      -> dS = S(16, 10) / S(1, 0) - 1     dT = T(16, 10) / T(16, 0) - 1

The --tier flag selects the QASM subdirectory:

    python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing_v2_parallel.py sat_n11        --tier=small
    python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing_v2_parallel.py qram_n20       --tier=medium
    python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing_v2_parallel.py multiplier_n45 --tier=large
    python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing_v2_parallel.py ising_1d_9q    --tier=ftcircuitbench

--tier=small|medium|large reads qasmbench/clifford-t-pbc-gridtrans/<tier>-size/;
--tier=ftcircuitbench reads ftcircuitbench/clifford-t-pbc-gridtrans/hamiltonians_5trotter/
(the folder the main FTCircuitBench generator reads).  Both are the gridsynth,
PBC-compatible lineage.

Output: notebooks-<version>/<subdir>/<tier>/qldpc_pipeline_dp_asap_gridtrans_routing_v2_<circuit>.ipynb
        final-report/<subdir>-<version>/<tier>/  (HTML + routing_<circuit>.json)
"""
import pathlib, nbformat, sys

_argv_circuit = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else None
BENCHMARK_CIRCUIT_NAME_PARAM = _argv_circuit or "sat_n11"
_version = "v6-beta16-new"
_subdir  = "routing-v2-gridtrans"
_tier    = "small"
for _a in sys.argv[1:]:
    if _a.startswith("--version="):
        _version = _a.split("=", 1)[1]
    elif _a.startswith("--subdir="):
        _subdir = _a.split("=", 1)[1]
    elif _a.startswith("--tier="):
        _tier = _a.split("=", 1)[1]

# QASM source folder under benchmark_circuits/benchmarks/<suite>/clifford-t-pbc-gridtrans/
if _tier == "ftcircuitbench":
    _suite, _size_dir = "ftcircuitbench", "hamiltonians_5trotter"
    _suite_label = "FTCircuitBench hamiltonians_5trotter"
else:
    _suite, _size_dir = "qasmbench", f"{_tier}-size"
    _suite_label = f"QASMBench {_tier}-size"

ROOT    = pathlib.Path(__file__).resolve().parent.parent
_out_name = f"qldpc_pipeline_dp_asap_gridtrans_routing_v2_{BENCHMARK_CIRCUIT_NAME_PARAM}.ipynb"
_nb_dir   = ROOT / f"notebooks-{_version}" / _subdir / _tier        # one folder per size tier
_html_dir = ROOT / "final-report" / f"{_subdir}-{_version}" / _tier
_nb_dir.mkdir(parents=True, exist_ok=True)
_html_dir.mkdir(parents=True, exist_ok=True)
NB_PATH = _nb_dir / _out_name

cells = []
def md(src):   cells.append(nbformat.v4.new_markdown_cell(src.strip()))
def code(src): cells.append(nbformat.v4.new_code_cell(src.strip().replace("ROOT_PLACEHOLDER", str(ROOT))))


# ─── Title ─────────────────────────────────────────────────────────────────────
md(r"""
# Routing-Aware Canonicalization v2 — Inter-Module Link Reduction

Extends the tier-budget QLDPC canonicalization to a **modular architecture**:
data qubits are partitioned into modules, and a canonicalization prefix is
scored by surgery space **plus** the inter-module routing it causes.

v2 evaluates the operating point β = 16, F = 10, p = 100, d = 8 with
routing-aware selection (λ = 10), and reports

- ΔS = S(β = 16, λ = 10) / S(β = 1, λ = 0) − 1: the surgery space Σ S_τ of the
  selected prefixes relative to the unmodified pipeline (β = 1, λ = 0), and
- ΔT = T(β = 16, λ = 10) / T(β = 16, λ = 0) − 1: the post-canon makespan
  relative to routing-blind selection (λ = 0) at the same β = 16.

λ is the price of one inter-module link as a fraction of the clique's initial
surgery space S_0 (its S_τ before canonicalization), so it means the same in
every clique.

This is the **parallel** version: the per-sub-batch work of Sections 8 and 9
runs on several processes; every result is identical to the serial v2
generator.

| Section | Stage | Output |
|---------|-------|--------|
| 1 | **User input** | Circuit, F, p, d, modules, β, λ values |
| 2 | **First pass — PPR expansion** | PPR counts |
| 3 | **Policy A — Efficient Clifford-frame** | T-like / Clifford split |
| 4 | **M0 critical-path DP** | ASAP slot allocation (K = 1) |
| 5 | **Within-cycle simplification** | Simplification stats |
| 6 | **Efficient scheduling** | Scheduler sub-batches |
| 7 | **Module model** | Partition μ, locality defect δ |
| 8 | **Validation gate** | Routing tracer ≡ pipeline tracer at β = 1 |
| 9 | **Routing-aware canonicalization** | Feasible-prefix pools at β = 1 and β = 16 |
| 10 | **λ selection** | Selected prefix per sub-batch, per (β, λ) |
| 11 | **Results** | ΔS vs (β = 1, λ = 0); ΔT vs (β = 16, λ = 0) |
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

R_circ counts the crossing CNOTs of the pre-circuit C; each one is executed
twice (in C and again in C†), hence the factor 2 in both the objective and L.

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
import os, sys, math, json, pathlib, dataclasses, time as _time_mod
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

# Per-sub-batch work units for the parallel Sections 8 and 9 (scripts/routing_v2_parallel_worker.py)
from concurrent.futures import ProcessPoolExecutor
from routing_v2_parallel_worker import validate_subbatch, pool_for_subbatch

def run_parallel(fn, args_list):
    # Order-preserving parallel map over sub-batches; each args tuple starts with
    # the sub-batch index and each result echoes it, which is checked below.
    if not args_list:
        return []
    if N_WORKERS <= 1:
        out = [fn(a) for a in args_list]
    else:
        chunk = max(1, len(args_list) // (N_WORKERS * 8))
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(args_list))) as ex:
            out = list(ex.map(fn, args_list, chunksize=chunk))
    assert [o[0] for o in out] == [a[0] for a in args_list], "results out of sub-batch order"
    return out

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
| `FACTORY_PERIOD` (p) | factory period; sets the tier-dependent Clifford budget |
| `N_MODULES` | data-qubit modules (contiguous blocks); ancillas carry no module |
| `BETA` (β) | routed-depth charge of one inter-module CNOT **and** scale factor on the tier time of module-crossing PPM batches, α_τ → β·α_τ when R_meas > 0 |
| `BETA_BASE` | β of the ΔS baseline (1: the unmodified pipeline); pools are built at `BETA_BASE` and `BETA` |
| `LAM_FACS` | routing weight λ: the price of one link as a fraction of the sub-batch's initial space S_0; the first entry is the λ = 0 baseline |
| `CIRC_WEIGHT` | weight of R_circ in the objective and in L (2: C and C† each run every crossing CNOT) |
| `N_RANDOM_SEEDS` | random row-permutation seeds, on top of the 9 deterministic ones |
| `N_WORKERS` | processes for the per-sub-batch work of Sections 8 and 9 (1 = serial); results do not depend on it |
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
CODE_DISTANCE  = 8
N_FACTORIES    = 10
FACTORY_PERIOD = 100
PERIODS        = [FACTORY_PERIOD]   # single p; a list so the per-p code is shared with v1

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
BETA           = 16                 # operating point
BETA_BASE      = 1                  # dS baseline: the unmodified pipeline (beta = 1, lambda = 0)
BETAS          = [BETA_BASE, BETA]  # one feasible-prefix pool per beta
LAM_FACS       = [0.0, 10.0]        # link price as a fraction of S_0: 0 = routing-blind, 10 = routing-aware
CIRC_WEIGHT    = 2                  # R_circ counted twice: C and C^dagger
N_RANDOM_SEEDS = 8
assert LAM_FACS[0] == 0.0, "the first lambda must be the lambda = 0 baseline"
assert BETA_BASE == 1 and BETA != BETA_BASE, "dS is measured against the unmodified pipeline, beta = 1"

# ── Parallelism ───────────────────────────────────────────────────────────────
N_WORKERS = min(16, os.cpu_count() or 1)   # processes for Sections 8 and 9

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
print(f"  F={N_FACTORIES}  p={FACTORY_PERIOD}  d={CODE_DISTANCE}")
print(f"  modules={N_MODULES}  beta={BETA} (dS baseline beta={BETA_BASE})  lambda={LAM_FACS} (fraction of S_0)  "
      f"seeds=9 det + {N_RANDOM_SEEDS} random")
print(f"  objective S_tau + lambda * S_0 * (R_meas + {CIRC_WEIGHT} R_circ),  L = R_meas + {CIRC_WEIGHT} R_circ")
print(f"  parallel: {N_WORKERS} worker processes for Sections 8 and 9")
print(f"  alpha_tau -> beta * alpha_tau for batches with R_meas > 0,  base alpha (T0..T3) = "
      f"{[SURGERY_CONFIG.alpha_tier0_time, SURGERY_CONFIG.alpha_tier1_time, SURGERY_CONFIG.alpha_tier2_time, SURGERY_CONFIG.alpha_tier3_time]}")
print(f"  link price per sub-batch = lambda * S_0,  S_0 = S_tau before canonicalization")
"""
_section1_src = _section1_src.replace(
    'BENCHMARK_CIRCUIT_NAME = "sat_n11"',
    f'BENCHMARK_CIRCUIT_NAME = "{BENCHMARK_CIRCUIT_NAME_PARAM}"',
).replace(
    "QASMBench small-size",            # circuit title (before the bare path replacement)
    _suite_label,
).replace(
    '/ "qasmbench" /',
    f'/ "{_suite}" /',
).replace(
    "small-size",
    _size_dir,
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
if _sizes:
    print(f"Slot size min/mean/max : {min(_sizes)} / {np.mean(_sizes):.2f} / {max(_sizes)}")
else:
    print("No T-like PPRs: the circuit is Clifford-only")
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
        # the scheduler reports None for an empty schedule (no T-PPRs left)
        makespan=_sched.makespan_cycles or 0, sched_tiers=dict(sorted(_tiers.items())),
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
if N_T_after == 0:
    print("\nNo T-like PPRs remain after simplification: there is nothing to canonicalize, "
          "so every routing count below is 0 and the % changes are n/a.")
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
if S0:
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

Sub-batches are checked in parallel on `N_WORKERS` processes; each check is
independent and the results are collected in sub-batch order.
""")

code(r"""
_t0 = _time_mod.perf_counter()
_n_ok = _n_all = 0
_bad = []
_args = [(_i, _H, _tn, NUM_QUBITS, MU, _an)
         for _i, (_c, _H, _tn, _l, _an) in enumerate(_built0)]
for _i, _checks in run_parallel(validate_subbatch, _args):
    for _sid, _ok in _checks:
        _n_all += 1
        _n_ok += int(_ok)
        if not _ok:
            _bad.append((_i, _sid))
print(f"Deterministic seeds matched: {_n_ok}/{_n_all}  "
      f"({len(_built0)} sub-batches x 9 seeds, {N_WORKERS} workers)   "
      f"[{_time_mod.perf_counter() - _t0:.1f}s]")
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

Each sub-batch's pool is built in parallel on `N_WORKERS` processes
(`pool_for_subbatch` in `scripts/routing_v2_parallel_worker.py`, the same loop
body as the serial generator).  Pools come back tagged with their sub-batch
index and are stored in sub-batch order, so Section 10 sees exactly the serial
pools.
""")

code(r"""
POOLS = {}            # (p, beta) -> [pool per sub-batch], in sub-batch order
BUDGETS = {}          # (p, beta) -> {"local": {tier: D}, "cross": {tier: D}}
TIERS_SEEN = {}       # p -> sorted tiers over all scored snapshots
PIPELINE_RANDOM_SEED = QLDPCSlackOptimizationConfig().random_seed   # pipeline default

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
        # random permutations drawn exactly as the pipeline draws them:
        # default_rng(random_seed + clique_id), clique_id = start-cycle order
        _args = [(_i, _H, _tn, NUM_QUBITS, MU, _an, _beta, _p, N_RANDOM_SEEDS,
                  PIPELINE_RANDOM_SEED + _i, SURGERY_CONFIG, SURGERY_BY_BETA[_beta])
                 for _i, (_cy, _H, _tn, _lg, _an) in enumerate(SUBBATCHES[_p])]
        _pools = []
        for _i, _pool, _tiers in run_parallel(pool_for_subbatch, _args):
            _pools.append(_pool)
            _seen |= _tiers
        POOLS[(_p, _beta)] = _pools
        print(f"  beta={_beta}: crossing budgets (R_meas > 0) {BUDGETS[(_p, _beta)]['cross']}  "
              f"{sum(len(x) for x in _pools):>7} feasible snapshots   "
              f"[{_time_mod.perf_counter() - _t0:.0f}s]")
    TIERS_SEEN[_p] = sorted(_seen)
    print(f"  tiers occurring: {TIERS_SEEN[_p]}")
    print()
""")


# ─── Section 10: lambda selection ─────────────────────────────────────────────
md(r"""
## 10. λ Selection

Per sub-batch and β, one prefix is selected from that β's pool for each λ in
`LAM_FACS` by

```
argmin   S_τ + λ · S_0 · (R_meas + 2 R_circ)      tie-break: tier, routed depth
```

taken over all 17 seeds and all feasible prefixes at once.  The selected
prefix's link count is ℓ = R_meas + 2 R_circ: its inter-module PPM links, plus
each crossing CNOT of the pre-circuit C, executed once in C and once in C†.
S_0 is the sub-batch's surgery space before canonicalization (Section 7), so λ
is the price of one link as a fraction of the clique's own initial space.

A sub-batch's pool does not depend on λ and the objective is S_τ + λ S_0 ℓ with
S_0 fixed per sub-batch, so the
selected ℓ can only stay the same or fall as λ grows: for λ₁ < λ₂, optimality
of each choice at its own λ gives (λ₂ − λ₁) S_0 (ℓ₂ − ℓ₁) ≤ 0.  This is asserted
for every sub-batch below.  R_meas or R_circ on its own need not be monotone.

**Post-canon makespan.**  The makespan of Section 7 uses each sub-batch's
pre-canon tier and R_meas.  The PPMs actually measured are those of the
selected prefix, so for each λ the same timing rule is replayed with the
selected prefix's tier τ and its R_meas (β·α_τ if it still crosses modules,
α_τ otherwise):

```
duration = max(1, round(α·d))     start = c·p     c += max(1, ⌈duration / p⌉)     makespan = max(start + duration)
```

Replaying with each sub-batch's initial (pre-canon) snapshot must reproduce the
Section 7 makespan exactly; this is asserted.
""")

code(r"""
def link_count(e):
    # inter-module links of one prefix: PPM links + crossing CNOTs of C and C^dagger
    return e["r_meas"] + CIRC_WEIGHT * e["r_circ"]

SELECTED = {}   # (p, beta) -> {lam_fac: [selected prefix per sub-batch]}
GRID = {}       # (p, beta) -> {lam_fac: {S, R_meas, R_circ, L} summed over sub-batches}
for (_p, _beta), _pools in POOLS.items():
    assert all(_pools), "a sub-batch has an empty feasible pool"
    # each pool starts with det_default's initial snapshot, whose space is S_0
    for _i, _pl in enumerate(_pools):
        assert _pl[0]["step"] == 0 and abs(_pl[0]["surgery"] - S0[_i]) <= 1e-9 * S0[_i], \
            f"S_0 mismatch at sub-batch {_i}"
    # replaying with the initial snapshots must give the pre-canon makespan
    _mk_init = scheduled_makespan([_pl[0]["tier"] for _pl in _pools],
                                  [surgery_config_for(_beta, _pl[0]["r_meas"]) for _pl in _pools], _p)
    assert _mk_init == SCHED_META[(_p, _beta)]['makespan'], \
        f"initial-snapshot replay {_mk_init} != pre-canon makespan {SCHED_META[(_p, _beta)]['makespan']}"
    _sel = {}
    for _f in LAM_FACS:
        # link price for sub-batch i is lambda * S_0[i]
        _sel[_f] = [min(_pl, key=lambda x, _lam=_f * S0[_i]: (x["surgery"] + _lam * link_count(x),
                                                             x["tier"], x["depth"]))
                    for _i, _pl in enumerate(_pools)]
    # per sub-batch, the selected link count is non-increasing in lambda
    _lams = sorted(LAM_FACS)
    for _i in range(len(_pools)):
        for _a, _b in zip(_lams, _lams[1:]):
            assert link_count(_sel[_b][_i]) <= link_count(_sel[_a][_i]), \
                f"link count rose from lambda={_a} to lambda={_b} at sub-batch {_i}"
    SELECTED[(_p, _beta)] = _sel
    GRID[(_p, _beta)] = {
        _f: dict(S=sum(e["surgery"] for e in _sel[_f]),
                 R_meas=sum(e["r_meas"] for e in _sel[_f]),
                 R_circ=sum(e["r_circ"] for e in _sel[_f]),
                 L=sum(link_count(e) for e in _sel[_f]),
                 # selected prefix sets the PPM duration: its tier, and beta*alpha if it crosses
                 makespan_post=scheduled_makespan(
                     [e["tier"] for e in _sel[_f]],
                     [surgery_config_for(_beta, e["r_meas"]) for e in _sel[_f]], _p))
        for _f in LAM_FACS
    }

print(f"Selected one prefix per sub-batch for beta = {BETAS} x lambda = {LAM_FACS} (fraction of S_0)")
print("Link count L non-increasing in lambda for every sub-batch: OK")
print("Initial-snapshot replay reproduces the pre-canon makespan: OK")
""")


# ─── Section 11: Results ──────────────────────────────────────────────────────
md(r"""
## 11. Results — ΔS vs the Unmodified Pipeline, ΔT vs Routing-Blind at β = 16

Sums over all sub-batches of the selected prefixes:

```
ΔS = S(β = 16, λ = 10) / S(β = 1,  λ = 0) − 1      surgery space Σ S_τ
ΔT = T(β = 16, λ = 10) / T(β = 16, λ = 0) − 1      post-canon makespan
```

(β = 1, λ = 0) is the unmodified pipeline's timing and selection; (β = 16,
λ = 0) is routing-blind selection on the β = 16 machine.  Every (β, λ) pair is
listed for context.  A % change is n/a when its baseline is 0.
""")

code(r"""
def pct(new, old):
    return None if old == 0 else 100.0 * (new - old) / old

def fmt_pct(v):
    return "n/a" if v is None else f"{v:+.1f}%"

_p = FACTORY_PERIOD
_blind, _aware = LAM_FACS[0], LAM_FACS[-1]          # lambda = 0 and lambda = 10
S_BASE  = GRID[(_p, BETA_BASE)][_blind]["S"]
S_AWARE = GRID[(_p, BETA)][_aware]["S"]
T_BLIND = GRID[(_p, BETA)][_blind]["makespan_post"]
T_AWARE = GRID[(_p, BETA)][_aware]["makespan_post"]
DS_PCT  = pct(S_AWARE, S_BASE)
DT_PCT  = pct(T_AWARE, T_BLIND)

print(f"F={N_FACTORIES}, p={_p}, d={CODE_DISTANCE}:  {len(POOLS[(_p, BETA)])} sub-batches, modules {MODULE_SIZES}")
print(f"  {'beta':>5}  {'lambda':>7}  {'sum S_tau':>12}  {'makespan':>9}  {'pre-canon':>9}  "
      f"{'sum R_meas':>10}  {'sum R_circ':>10}  {'L':>8}")
print("  " + "-" * 86)
for _b in BETAS:
    for _f in LAM_FACS:
        _r = GRID[(_p, _b)][_f]
        print(f"  {_b:>5}  {_f:>7g}  {_r['S']:>12.1f}  {_r['makespan_post']:>9}  "
              f"{SCHED_META[(_p, _b)]['makespan']:>9}  {_r['R_meas']:>10.0f}  {_r['R_circ']:>10.0f}  {_r['L']:>8.0f}")
print()
print(f"Headline ({BENCHMARK_CIRCUIT_NAME}):")
print(f"  dS = S(beta={BETA}, lambda={_aware:g}) / S(beta={BETA_BASE}, lambda={_blind:g}) - 1 = "
      f"{S_AWARE:.1f} / {S_BASE:.1f} - 1 = {fmt_pct(DS_PCT)}")
print(f"  dT = T(beta={BETA}, lambda={_aware:g}) / T(beta={BETA}, lambda={_blind:g}) - 1 = "
      f"{T_AWARE} / {T_BLIND} - 1 = {fmt_pct(DT_PCT)}")
""")


# ─── Section 12: Summary & export ─────────────────────────────────────────────
md(r"""
## 12. Summary & Export

Writes `routing_<circuit>.json` next to the HTML report: configuration,
scheduler and module metadata, budgets and pre-canon makespan per β, ΔS and ΔT
with the sums they are built from, and the sums at every (β, λ), for
aggregation across circuits.
""")

code(r"""
_p = FACTORY_PERIOD
print(f"Circuit              : {BENCHMARK_CIRCUIT_NAME}  ({NUM_QUBITS} data qubits)")
print(f"T-like PPRs          : {N_T} -> {N_T_after} after simplification")
print(f"ASAP slots (K=1)     : {M0}")
print(f"Modules              : {MODULE_SIZES}")
print(f"Sum delta            : {DELTA_TOT}")
print(f"Sub-batches          : {SCHED_BASE[_p]['n_cliques']}, "
      f"covered {SCHED_BASE[_p]['n_dem']}/{N_T_after}; "
      f"{N_CROSSING0} cross modules before canonicalization")
print(f"Tiers occurring      : {TIERS_SEEN[_p]}")
print(f"Budgets local        : {BUDGETS[(_p, BETA)]['local']}")
for _b in BETAS:
    print(f"Budgets cross beta={_b:<3}: {BUDGETS[(_p, _b)]['cross']}   "
          f"makespan (pre-canon) {SCHED_META[(_p, _b)]['makespan']}")

_out = {
    "circuit": BENCHMARK_CIRCUIT_NAME,
    "num_qubits": NUM_QUBITS,
    "config": dict(F=N_FACTORIES, p=FACTORY_PERIOD, d=CODE_DISTANCE, n_modules=N_MODULES,
                   beta=BETA, beta_base=BETA_BASE, betas=BETAS, lam_facs=LAM_FACS,
                   circ_weight=CIRC_WEIGHT,
                   objective="S_tau + lambda * S_0 * (R_meas + circ_weight * R_circ)",
                   lambda_unit="fraction of the sub-batch's initial S_tau (S_0) per link",
                   link_count="R_meas + circ_weight * R_circ",
                   n_seeds=9 + N_RANDOM_SEEDS, schedule="ASAP (K=1)", n_workers=N_WORKERS,
                   alpha_base=[SURGERY_CONFIG.alpha_tier0_time, SURGERY_CONFIG.alpha_tier1_time,
                               SURGERY_CONFIG.alpha_tier2_time, SURGERY_CONFIG.alpha_tier3_time],
                   alpha_scaling="alpha_tau -> beta * alpha_tau if R_meas(H) > 0 else alpha_tau"),
    "N_T": N_T, "N_T_simplified": N_T_after, "M0": M0,
    "module_sizes": list(MODULE_SIZES), "sum_delta": DELTA_TOT,
    "sum_r_meas_initial": sum(RMEAS0),
    "sum_S0": sum(S0),
    "S0_per_subbatch": S0,
    "n_subbatches": SCHED_BASE[_p]['n_cliques'],
    "n_crossing_subbatches_initial": N_CROSSING0,
    "tiers": TIERS_SEEN[_p],
    "budgets_local": {str(t): v for t, v in BUDGETS[(_p, BETA)]['local'].items()},
    "budgets_cross": {str(b): {str(t): v for t, v in BUDGETS[(_p, b)]['cross'].items()}
                      for b in BETAS},
    "makespan_pre_canon": {str(b): SCHED_META[(_p, b)]['makespan'] for b in BETAS},
    "dS": dict(definition="S(beta, lambda=10) / S(beta_base, lambda=0) - 1",
               S_base=S_BASE, S_aware=S_AWARE, pct=DS_PCT),
    "dT": dict(definition="T(beta, lambda=10) / T(beta, lambda=0) - 1",
               T_blind=T_BLIND, T_aware=T_AWARE, pct=DT_PCT),
    # sums over sub-batches of the selected prefixes, at every (beta, lambda)
    "grid": {str(b): {format(f, 'g'): GRID[(_p, b)][f] for f in LAM_FACS} for b in BETAS},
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

"""
Generate notebooks-{version}/reductions/medium-gridtrans/qldpc_pipeline_dp_asap_gridtrans_demo_medium_<circuit>.ipynb.

FULL-PIPELINE REGIME-GRID VARIANT of make_qldpc_pipeline_dp_asap_gridtrans_demo_medium.py
(the generator behind final-report/medium-gridtrans-v5, left unchanged).  It produces
the per-circuit depth and space reductions behind the medium-tier bar plots.  It is
make_qldpc_pipeline_dp_asap_gridtrans_demo_fullsel.py (small tier) with only the
tier-specific parts changed: input folder, output names/folders, title, default
circuit, and no input-circuit drawing (skipped in the v5 medium runs too).

In the v5 generator the K=10 Kahn candidate schedules were compared once, at a
base config (F=2, p=10, d=8), and the winner's cliques were reused for every
regime.  Here there is no base config: the full regime-dependent pipeline runs at
every regime point

    (F, p) in {(4, 50), (4, 100), (10, 50), (10, 100)}  x  d in {8, 16}

For each point, every unique Kahn candidate is batched against that point's factory
model (sub-batches, tier classification, tier durations), canonicalized with all 17
seeds (9 deterministic + 8 random) under that point's tier-dependent depth budget,
and the candidate with the lowest total selected surgery space is reported.
Stages that do not depend on (F, p, d) (transpiled input, PPR expansion, Policy A,
ASAP DP, Kahn candidates, within-slot simplification) are computed once and shared.

Depth reduction uses N_Kahn = min over the candidates of the simplified-clique
count, which does not depend on (F, p, d).  The 1-D/2-D factory sweeps and the
base-config illustrations of the v5 generator are not part of this generator.

The per-cell execution timeout is disabled, and versions v3-v5 are refused so the
published reports cannot be overwritten.

    input   benchmark_circuits/.../qasmbench/clifford-t-pbc-gridtrans/medium-size/
    nb      notebooks-{version}/reductions/medium-gridtrans/
    html    final-report/{version}/reductions/medium-gridtrans/      (default version v6)

Run with:
    python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_medium_fullsel.py <circuit_name> [--version=v6]
"""
import pathlib, nbformat, sys

_argv_circuit = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else None
BENCHMARK_CIRCUIT_NAME_PARAM = _argv_circuit or "sat_n11"

# --version=vN  (default: v6; v3-v5 hold reports from the reuse-the-base-winner generator)
_version = "v6"
for _a in sys.argv[1:]:
    if _a.startswith("--version="):
        _version = _a.split("=", 1)[1]
if _version in ("v3", "v4", "v5"):
    raise SystemExit(f"--version={_version} would overwrite reports from the v5 generator; use v6 or later")

ROOT    = pathlib.Path(__file__).resolve().parent.parent
_out_name = f"qldpc_pipeline_dp_asap_gridtrans_demo_medium_{BENCHMARK_CIRCUIT_NAME_PARAM}.ipynb"
_nb_dir   = ROOT / f"notebooks-{_version}" / "reductions" / "medium-gridtrans"
_html_dir = ROOT / "final-report" / _version / "reductions" / "medium-gridtrans"
_nb_dir.mkdir(parents=True, exist_ok=True)
_html_dir.mkdir(parents=True, exist_ok=True)
NB_PATH = _nb_dir / _out_name

cells = []
def md(src):   cells.append(nbformat.v4.new_markdown_cell(src.strip()))
def code(src): cells.append(nbformat.v4.new_code_cell(src.strip().replace("ROOT_PLACEHOLDER", str(ROOT))))


# ─── Title ─────────────────────────────────────────────────────────────────────
md(r"""
# QLDPC Slack Space Optimization — DP + ASAP Cliques + Efficient Scheduler

Full pipeline from a Clifford+T quantum circuit to a QLDPC-surgery-space-optimized
schedule, using the **topological critical-path DP + ASAP cliques + efficient
deterministic scheduler** in place of CP-SAT.

| Section | Stage | Output |
|---------|-------|--------|
| 2 | **Input circuit** | Qiskit circuit diagram |
| 3 | **First pass — PPR expansion** | Raw PPR counts |
| 4 | **Policy A — Efficient Clifford-frame** | T-like / Clifford-tail counts |
| 5 | **M0 critical-path DP + greedy baseline** | ASAP slots, M0, greedy simplified-clique count |
| 5b | **Kahn candidates** | Unique minimum-depth schedules, simplified once each |
| 15 | **Regime grid, full pipeline per point** | Depth & space reduction, per-candidate selection |

**Pipeline (regime-independent part runs once; the rest runs per regime point and candidate):**
```
expand_circuit_to_raw_pprs
  → run_efficient_policy_a         (streaming symplectic tableau, O(N_C n² + N_T n))
  → critical-path DP               (O(N_T²) ASAP topological sort)
  → compute_candidate_slots        (K=10 Kahn candidates, deduplicated)
  → simplify_asap_slots            (within-cycle T·T†=I / T·T=S cancellation, per candidate)
  → simplified_slots_to_cliques    (EfficientDemand cliques, per candidate)
  ── for every (F, p, d) and every candidate ──
  → solve_efficient_schedule       (tier-dependent durations + sub-batch pointer)
  → run_qldpc_slack_space_optimization_on_schedule
                                   (tier-dependent Clifford depth budget, 17 seeds)
  → keep the candidate with the lowest total selected space
```

> **Disclaimer:** tier and space values are *heuristic compiler diagnostics*, not
> theorem-level physical resource bounds.
""")


# ─── Section 0: Imports & helpers ──────────────────────────────────────────────
md("## 0. Setup")

code(r"""
import sys, math, pathlib, time as _time_mod
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors

ROOT = pathlib.Path(r"ROOT_PLACEHOLDER")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from IPython.display import display as _display

import first_pass_ppr as fp
fp.load_qiskit_support()

from qiskit import QuantumCircuit

from first_pass_ppr import expand_circuit_to_raw_pprs
from efficient_policy_a import run_efficient_policy_a
import second_pass_commutation as sp
from ec_demand_pass import PPRToECDemandConfig
from schedule_simplification import simplify_asap_slots
from visualization.layer_mpl_drawer import draw_layers_mpl
from third_pass_parallel_layers import build_parallel_layers
from efficient_scheduler import (
    simplified_slots_to_cliques,
    solve_efficient_schedule,
    EfficientSchedulerConfig,
)
from qldpc_slack_optimization import (
    QLDPCSlackOptimizationConfig,
    run_qldpc_slack_space_optimization_on_schedule,
)
from surgery_tiers import SurgeryCostConfig, TIER_NAMES
from critical_path_dp import compute_asap_slots, compute_candidate_slots, greedy_parallel_slots

matplotlib.rcParams.update({'font.size': 11})

TIER_COLORS = {-1: '#888888', 0: '#54A24B', 1: '#4C78A8', 2: '#F58518', 3: '#E45756'}
TIER_NAMES_SHORT = {-1: 'Invalid', 0: 'T0: Disjoint', 1: 'T1: QW-Comm',
                    2: 'T2: Regular', 3: 'T3: Nonreg'}
_PAULI_CLR = {'X': '#4C78A8', 'Z': '#54A24B', 'Y': '#E45756', 'I': '#DDDDDD'}
_PPM_BG    = '#F4D35E'

def row_to_pauli(row, _n):
    labels = ['I', 'X', 'Z', 'Y']
    return ''.join(labels[int(row[_n + q]) * 2 + int(row[q])] for q in range(_n))

def draw_ppm_circuit_mpl(rows, _n, qubit_labels, title=None, bg='#FAFAFA'):
    '''Single colored block per PPM with Pauli circles at active qubits.'''
    Y = 1.0; XS = 2.2; BW = 1.5; CR = 0.22
    nr = len(rows)
    fig, ax = plt.subplots(figsize=(max(4, nr * XS + 1.8), max(3, _n * Y + 0.8)))
    ax.set_facecolor(bg); fig.patch.set_facecolor(bg)
    x_ctrs = [0.9 + i * XS for i in range(nr)]
    wx0, wx1 = 0.05, (x_ctrs[-1] + BW / 2 + 0.25) if nr else 4.0
    for q in range(_n):
        y = (_n - 1 - q) * Y
        ax.plot([wx0, wx1], [y, y], color='#444', lw=1.1, zorder=1)
        ax.text(wx0 - 0.05, y, qubit_labels[q], ha='right', va='center', fontsize=11)
    for i, (name, paulis) in enumerate(rows):
        active = [q for q in range(_n) if paulis.get(q, 'I') != 'I']
        if not active:
            continue
        xc   = x_ctrs[i]
        ytop = (_n - 1 - min(active)) * Y + 0.40
        ybot = (_n - 1 - max(active)) * Y - 0.40
        ax.add_patch(mpatches.FancyBboxPatch(
            (xc - BW / 2, ybot), BW, ytop - ybot,
            boxstyle='round,pad=0.04', facecolor=_PPM_BG,
            edgecolor='#555', lw=1.8, zorder=2))
        ax.text(xc, ytop - 0.06, name, ha='center', va='top',
                fontsize=10, fontweight='bold', zorder=4)
        for q in active:
            y = (_n - 1 - q) * Y; p = paulis.get(q, 'I')
            ax.add_patch(mpatches.Circle((xc, y), CR,
                         color=_PAULI_CLR.get(p, '#333'), zorder=3))
            ax.text(xc, y, p, ha='center', va='center',
                    fontsize=9, fontweight='bold', color='white', zorder=5)
        for q in range(min(active), max(active) + 1):
            if q not in active:
                y = (_n - 1 - q) * Y
                ax.add_patch(mpatches.Circle((xc, y), 0.12,
                             color='white', ec='#888', lw=1.0, zorder=3))
    ax.set_xlim(wx0 - 0.7, wx1 + 0.05)
    ax.set_ylim(-0.65, (_n - 0.3) * Y)
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=13, fontweight='bold', pad=8)
    plt.tight_layout()
    return fig

def H_to_ppm_rows(H_snapshot, gen_names=None):
    '''Convert H_snapshot (shape k × 2*total_n) to PPM row dicts for draw_ppm_circuit_mpl.'''
    k = H_snapshot.shape[0]
    total_n = H_snapshot.shape[1] // 2
    rows = []
    for r in range(k):
        name = gen_names[r] if gen_names else f"M{r}"
        paulis = {}
        for q in range(total_n):
            x = int(H_snapshot[r, q])
            z = int(H_snapshot[r, total_n + q])
            p = ('I', 'X', 'Z', 'Y')[z * 2 + x]
            paulis[q] = p
        rows.append((name, paulis))
    return rows

def _parse_clifford_ops(trajectory, up_to_step):
    ops = []
    for pc in trajectory:
        if pc.step_index > up_to_step:
            break
        if pc.operation_type not in ('clifford_1q', 'clifford_2q'):
            continue
        s = pc.operation
        if s.startswith('CNOT('):
            parts = s[5:-1].split(',')
            ops.append(('CNOT', int(parts[0]), int(parts[1])))
        elif '(' in s:
            gate = s[:s.index('(')]
            qubit = int(s[s.index('(') + 1:-1])
            ops.append((gate, qubit))
    return ops

_GATE_CLR = {
    'H':   '#4C78A8',
    'S':   '#F58518',
    'Sdg': '#E45756',
    'CX':  '#54A24B',
    'CNOT':'#54A24B',
}

def _draw_full_canon_circuit(ax, clifford_ops, ppm_rows, total_n, qubit_labels, title=None, bg='#FAFAFA'):
    import matplotlib.patches as _mp
    Y = 1.0; XS_G = 1.05; BW_G = 0.70; XS_P = 2.2; BW_P = 1.5; CR = 0.22; SEP = 0.55
    _CONJ = {'H': 'H', 'S': 'Sdg', 'Sdg': 'S', 'CNOT': 'CNOT'}
    dagger_ops = []
    for op in reversed(clifford_ops):
        if op[0] == 'CNOT':
            dagger_ops.append(('CNOT', op[1], op[2]))
        else:
            dagger_ops.append((_CONJ.get(op[0], op[0]), op[1]))
    ax.set_facecolor(bg)
    x = 0.9
    gate_x = []
    for _ in clifford_ops:
        gate_x.append(x); x += XS_G
    if clifford_ops:
        x += SEP
    ppm_x = []
    for _ in ppm_rows:
        ppm_x.append(x); x += XS_P
    if ppm_rows:
        x += SEP
    dagger_x = []
    for _ in dagger_ops:
        dagger_x.append(x); x += XS_G
    if dagger_ops:
        x += 0.3
    wire_x0, wire_x1 = 0.05, x + 0.05
    for q in range(total_n):
        y = (total_n - 1 - q) * Y
        ax.plot([wire_x0, wire_x1], [y, y], color='#444', lw=1.1, zorder=1)
        ax.text(wire_x0 - 0.05, y, qubit_labels[q], ha='right', va='center', fontsize=10)
    def _draw_gates(ops, xs):
        for op, xc in zip(ops, xs):
            if op[0] == 'CNOT':
                _, ctrl, tgt = op
                if ctrl >= total_n or tgt >= total_n: continue
                yc, yt = (total_n - 1 - ctrl) * Y, (total_n - 1 - tgt) * Y
                ax.plot([xc, xc], [min(yc, yt), max(yc, yt)], color='#333', lw=1.6, zorder=2)
                ax.add_patch(_mp.Circle((xc, yc), 0.13, color='#333', zorder=4))
                ax.add_patch(_mp.Circle((xc, yt), CR, color='white', ec='#333', lw=1.6, zorder=3))
                ax.plot([xc - CR, xc + CR], [yt, yt], color='#333', lw=1.6, zorder=4)
                ax.plot([xc, xc], [yt - CR, yt + CR], color='#333', lw=1.6, zorder=4)
            else:
                gate_name, qubit = op[0], op[1]
                if qubit >= total_n: continue
                y = (total_n - 1 - qubit) * Y
                clr = _GATE_CLR.get(gate_name, '#AAAAAA')
                ax.add_patch(_mp.FancyBboxPatch(
                    (xc - BW_G / 2, y - 0.29), BW_G, 0.58,
                    boxstyle='round,pad=0.03', facecolor=clr, edgecolor='#333', lw=1.2, zorder=3))
                ax.text(xc, y, gate_name, ha='center', va='center',
                        fontsize=8.5, fontweight='bold', color='white', zorder=5)
    _draw_gates(clifford_ops, gate_x)
    if ppm_x:
        sx1 = (gate_x[-1] + BW_G/2 + ppm_x[0] - BW_P/2)/2 if gate_x else ppm_x[0] - BW_P/2 - 0.15
        ax.axvline(sx1, color='#BBBBBB', lw=1.0, ls='--', ymin=0.05, ymax=0.95, zorder=0)
    for i, (name, paulis) in enumerate(ppm_rows):
        xc = ppm_x[i]
        active = [q for q in range(total_n) if paulis.get(q, 'I') != 'I']
        if not active: continue
        ytop = (total_n - 1 - min(active)) * Y + 0.40
        ybot = (total_n - 1 - max(active)) * Y - 0.40
        ax.add_patch(_mp.FancyBboxPatch(
            (xc - BW_P/2, ybot), BW_P, ytop - ybot,
            boxstyle='round,pad=0.04', facecolor=_PPM_BG, edgecolor='#555', lw=1.8, zorder=2))
        ax.text(xc, ytop - 0.06, name, ha='center', va='top',
                fontsize=10, fontweight='bold', zorder=4)
        for q in active:
            y = (total_n - 1 - q) * Y; p = paulis.get(q, 'I')
            ax.add_patch(_mp.Circle((xc, y), CR, color=_PAULI_CLR.get(p, '#333'), zorder=3))
            ax.text(xc, y, p, ha='center', va='center',
                    fontsize=9, fontweight='bold', color='white', zorder=5)
        for q in range(min(active), max(active) + 1):
            if q not in active:
                y = (total_n - 1 - q) * Y
                ax.add_patch(_mp.Circle((xc, y), 0.12, color='white', ec='#888', lw=1.0, zorder=3))
    if dagger_x:
        sx2 = (ppm_x[-1]+BW_P/2+dagger_x[0]-BW_G/2)/2 if ppm_x else dagger_x[0]-BW_G/2-0.15
        ax.axvline(sx2, color='#BBBBBB', lw=1.0, ls='--', ymin=0.05, ymax=0.95, zorder=0)
    elif ppm_x:
        ax.axvline(ppm_x[-1]+BW_P/2+SEP/2, color='#BBBBBB', lw=1.0, ls='--',
                   ymin=0.05, ymax=0.95, zorder=0)
    _draw_gates(dagger_ops, dagger_x)
    ax.set_xlim(wire_x0 - 0.8, wire_x1 + 0.1)
    ax.set_ylim(-0.7, (total_n - 0.3) * Y)
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=11, fontweight='bold', pad=6)

print("Setup complete.")
""")


# ─── Section 1: User-editable input ────────────────────────────────────────────
md(r"""
## 1. User Input — Circuit & Config

Edit **only this cell**. Run all cells afterwards.
""")

_section1_src = r"""
# ══════════════════════════════════════════════════════════════════════════════
#  EDIT THIS CELL — define your circuit and scheduler config
# ══════════════════════════════════════════════════════════════════════════════

# ── Circuit ───────────────────────────────────────────────────────────────────
BENCHMARK_CIRCUIT_NAME = "toffoli_n3"
# REDUCED_SWEEP=True skips the per-PPR listings and layer diagrams in Sections 3-4
# (display only; as in the v5 routine-2 runs).
REDUCED_SWEEP = True
BENCHMARK_CIRCUIT_PATH = (
    ROOT
    / "benchmarks" / "qasmbench" / "clifford-t-pbc-gridtrans" / "medium-size"
    / f"{BENCHMARK_CIRCUIT_NAME}.qasm"
)
qc = QuantumCircuit.from_qasm_file(str(BENCHMARK_CIRCUIT_PATH))
NUM_QUBITS = qc.num_qubits
CIRCUIT_TITLE = f"{BENCHMARK_CIRCUIT_NAME} (QASMBench medium-size, Clifford+T via gridsynth, PBC-compatible basis)"

# ── EC demand config (PPM duration model) ──────────────────────────────────────
# Flat duration per demand = ppm_d_factor * code_distance + ppm_constant_cycles + ...
#   = 1 * 8 = 8 EC cycles here.
# This is the fallback duration stored on each EfficientDemand.  When
# surgery_cost_config is passed to solve_efficient_schedule, the tier-based
# duration (alpha_tier * code_distance) overrides this value per sub-batch.
EC_DEMAND_CONFIG = PPRToECDemandConfig(
    code_distance=8,
    ppm_d_factor=1,
    ppm_constant_cycles=0,
    injection_cycles=0,
    feedforward_cycles=0,
    correction_cycles=0,
)

# There is no base (F, p, d) config: the scheduler, surgery-cost and QLDPC
# configs are built per regime point in Section 15.

QUBIT_LABELS = [f"q{i}" for i in range(NUM_QUBITS)]
print(f"Circuit: {CIRCUIT_TITLE}")
print(f"  Qubits: {NUM_QUBITS}  |  Gates: {len(qc.data)}")
"""
_section1_src = _section1_src.replace(
    'BENCHMARK_CIRCUIT_NAME = "toffoli_n3"',
    f'BENCHMARK_CIRCUIT_NAME = "{BENCHMARK_CIRCUIT_NAME_PARAM}"',
)
code(_section1_src)


# ─── Section 2: Input circuit ──────────────────────────────────────────────────
md(r"""
## 2. Input Circuit

The starting Clifford+T quantum circuit drawn with Qiskit.
""")

code(r"""
# Circuit diagram skipped for medium-size circuits (as in the v5 medium runs).
print(f"Input circuit: {CIRCUIT_TITLE}  ({NUM_QUBITS} qubits, {len(qc.data)} gates); diagram skipped")
""")


# ─── Section 3: First pass — PPR expansion ────────────────────────────────────
md(r"""
## 3. First Pass — PPR Expansion

`expand_circuit_to_raw_pprs` decomposes every gate into Pauli Product Rotations
`R_P(θ) = exp(-iθP/2)`.  T-like PPRs have `|θ| ≈ π/4`; Clifford PPRs have `|θ| ≈ π/2`.
""")

code(r"""
_, raw_pprs = expand_circuit_to_raw_pprs(qc)

n_raw   = len(raw_pprs)
n_t_raw = sum(1 for p in raw_pprs if abs(abs(p.qiskit_angle) - math.pi / 4) < 0.01)
n_c_raw = sum(1 for p in raw_pprs if abs(abs(p.qiskit_angle) - math.pi / 2) < 0.01)

print(f"Raw PPR count : {n_raw}")
print(f"  T-like      : {n_t_raw}")
print(f"  Clifford    : {n_c_raw}")
if not REDUCED_SWEEP:
    print()
    print(f"{'#':>3}  {'Pauli':<{NUM_QUBITS+2}}  {'angle/π':>8}  {'type':<10}  {'gate'}")
    print("-" * 52)
    for i, p in enumerate(raw_pprs):
        angle_pi = p.qiskit_angle / math.pi
        ptype = "T-like"   if abs(abs(p.qiskit_angle) - math.pi/4) < 0.01 else \
                "Clifford" if abs(abs(p.qiskit_angle) - math.pi/2) < 0.01 else "other"
        print(f"{i:>3}  {str(p.pauli):<{NUM_QUBITS+2}}  {angle_pi:>8.4f}  {ptype:<10}  {p.source_gate}")
""")

code(r"""
if not REDUCED_SWEEP:
    raw_layers = build_parallel_layers(raw_pprs)
    fig_raw = draw_layers_mpl(raw_layers, num_qubits=NUM_QUBITS,
                               title="First Pass — Raw PPR Layers")
    _display(fig_raw)
    plt.close(fig_raw)
    print(f"Raw PPR layers: {len(raw_layers)}  (sequential depth before Policy A)")
else:
    print("Raw PPR layer visualization skipped (reduced-sweep mode -- large circuit)")
""")

md(r"""
### Unitary Verification — First Pass vs Input Circuit

`equivalent_up_to_global_phase` builds a dense `Operator` (2^n × 2^n) for
each circuit -- cost grows exponentially with qubit count (a 10-qubit/
305-gate circuit did not finish this in 110s). Skipped unconditionally for
every circuit; the underlying PPR-expansion correctness is already
established elsewhere in this repo and does not depend on qubit count.
""")

code(r"""
SKIP_UNITARY_VERIFICATION = True

ppr_circuit_fp = fp.circuit_from_pprs(NUM_QUBITS, raw_pprs)
if SKIP_UNITARY_VERIFICATION:
    print(f"SKIPPED -- dense {2**NUM_QUBITS}x{2**NUM_QUBITS} Operator comparison "
          "disabled for this notebook (see markdown above).")
    ok_fp, phase_fp = None, 0.0
else:
    ok_fp, phase_fp = fp.equivalent_up_to_global_phase(qc, ppr_circuit_fp)
    tag = "✓  PASS" if ok_fp else "✗  FAIL"
    print(f"{tag}  Input circuit ≡ First-pass PPR circuit")
    print(f"       Global phase difference: {math.degrees(phase_fp):.4f}°")
    assert ok_fp, "First-pass unitary verification failed"
""")


# ─── Section 4: Policy A ───────────────────────────────────────────────────────
md(r"""
## 4. Policy A — Efficient Clifford-Frame (Streaming Tableau)

Policy A commutes all Clifford PPRs to the right of all T-like PPRs, producing the
canonical layout `[T-like₁ … T-likeₙ | Clifford₁ … Cliffordₘ]`.

The **efficient backend** uses a binary-symplectic Clifford frame to conjugate
each T-like Pauli in O(n).  Complexity: O(N_C n²) + O(N_T n).
""")

code(r"""
_t0 = _time_mod.perf_counter()
ea_result = run_efficient_policy_a(raw_pprs)
_t_ea = _time_mod.perf_counter() - _t0

final_seq = ea_result.final_sequence

print("Efficient Policy A — output summary")
print(f"  {'Metric':<30}  {'Value':>10}")
print("  " + "-" * 44)
print(f"  {'T-like PPRs (output)':<30}  {ea_result.n_t_like:>10}")
print(f"  {'Clifford PPRs (tail)':<30}  {ea_result.n_clifford:>10}")
print(f"  {'Total output PPRs':<30}  {len(ea_result.final_sequence):>10}")
print(f"  {'Qubits':<30}  {ea_result.n_qubits:>10}")
print(f"  {'Wall time (ms)':<30}  {_t_ea*1e3:>10.2f}")
""")

md(r"""
### Unitary Verification — Efficient Policy A vs Input Circuit

Same unconditional skip as the first-pass check above.
""")

code(r"""
pa_circuit = fp.circuit_from_pprs(NUM_QUBITS, list(final_seq))
if SKIP_UNITARY_VERIFICATION:
    print(f"SKIPPED -- dense {2**NUM_QUBITS}x{2**NUM_QUBITS} Operator comparison "
          "disabled for this notebook (see markdown above).")
    ok_pa, phase_pa = None, 0.0
else:
    ok_pa, phase_pa = fp.equivalent_up_to_global_phase(qc, pa_circuit)
    tag = "✓  PASS" if ok_pa else "✗  FAIL"
    print(f"{tag}  Input circuit ≡ Efficient Policy A output")
    print(f"       Global phase difference: {math.degrees(phase_pa):.4f}°")
    assert ok_pa, "Policy A unitary verification failed"
""")

code(r"""
if not REDUCED_SWEEP:
    pa_layers = build_parallel_layers(final_seq)
    fig_pa = draw_layers_mpl(pa_layers, num_qubits=NUM_QUBITS,
                              title="Policy A Output — PPR Layers")
    _display(fig_pa)
    plt.close(fig_pa)
    print(f"Policy A output layers: {len(pa_layers)}")
else:
    print("Policy A layer visualization skipped (reduced-sweep mode -- large circuit)")
""")


# ─── Section 5: M0 critical-path DP ───────────────────────────────────────────
md(r"""
## 5. M0 Critical-Path DP — ASAP Slot Allocation

The **critical-path DP** assigns each T-like PPR to the earliest possible ASAP
cycle by tracking anticommutation dependencies:

```
dp[j] = 1 + max(dp[i]  for all i < j  with  {P_i, P_j} ≠ 0)
asap[j] = dp[j] - 1      (0-indexed slot index)
```

- `M0 = max(dp)` is the **unconstrained makespan** — the minimum number of EC
  cycles needed if factories are unlimited and Clifford overhead is zero.
- T-like PPRs in the same ASAP slot commute pairwise and can be co-scheduled.

Complexity: O(N_T²) anticommutation checks.
""")

code(r"""
# Extract T-like PPRs from Policy A output
t_pprs = [p for p in final_seq if abs(abs(p.qiskit_angle) - math.pi / 4) < 1e-9]
N_T = len(t_pprs)

print(f"T-like PPRs in Policy A output: {N_T}")

# Critical-path DP
_cp = compute_asap_slots([str(p.pauli) for p in t_pprs])
M0, asap, slots = _cp.M0, _cp.asap, _cp.slots

print(f"M0 (unconstrained makespan): {M0} ASAP slots")
print(f"DP wall time: {_cp.wall_time_s*1e3:.2f} ms")
print()
print(f"  {'Slot':>5}  {'T-PPRs':>7}  {'Pauli axes'}")
print("  " + "-" * 50)
for s in sorted(slots):
    paulis = [str(t_pprs[j].pauli) for j in slots[s]]
    print(f"  {s:>5}  {len(slots[s]):>7}  {paulis}")
""")

code(r"""
# ── Greedy parallelizer baseline (no DAG, sequential left-to-right) ───────────
_greedy_slots = greedy_parallel_slots([str(p.pauli) for p in t_pprs])
_greedy_simp, _ = simplify_asap_slots(_greedy_slots, t_pprs)
N_GREEDY_SIMPLIFIED = len(_greedy_simp)
print(f"Greedy parallelizer : {len(_greedy_slots)} slots → {N_GREEDY_SIMPLIFIED} simplified (baseline)")
print(f"ASAP DP (M0)        : {M0} slots (unconstrained minimum)")
""")


# ─── Section 5b: Kahn candidate schedules (no selection here) ─────────────────
md(r"""
## 5b. Kahn Candidate Schedules

Generates K=10 diverse minimum-depth schedules via alpha-interpolated greedy
Kahn topological sort (alpha = 0, 1/9, ..., 1; 0 = ALAP-like, 1 = ASAP-like),
controlling how optional T-gates (those with slack between their ASAP and ALAP
windows) are distributed across slots.  Duplicate assignments are removed, so
only distinct schedules are kept.

Each unique candidate is simplified within its slots and converted to cliques
here, once; none of this depends on (F, p, d).  No candidate is selected here:
the selection is made separately at every regime point in Section 15, by
`run_full_pipeline_at`.
""")

code(r"""
# ── K=10 Kahn candidates, simplified once each ────────────────────────────────
_K_SCHED = 10
_kahn_pauli_strs = [str(p.pauli) for p in t_pprs]
_kahn_slots_list = compute_candidate_slots(_kahn_pauli_strs, num_candidates=_K_SCHED)

_kahn_candidates = []   # (index, simplified_slots, stats, cliques) for every unique candidate
for _ci, _cand_slots in enumerate(_kahn_slots_list):
    _c_simp, _c_stats = simplify_asap_slots(_cand_slots, t_pprs)
    _c_cliques = simplified_slots_to_cliques(_c_simp, EC_DEMAND_CONFIG)
    _kahn_candidates.append((_ci, _c_simp, _c_stats, _c_cliques))

print(f"K={_K_SCHED} candidates requested  (unique after dedup: {len(_kahn_slots_list)})")
print(f"{'#':>3}  {'T-PPRs simplified':>17}  {'simplified cliques':>18}  "
      f"{'cancelled':>9}  {'merged T·T=S':>12}")
print("-" * 68)
for _ci, _simp, _stats, _cl in _kahn_candidates:
    print(f"{_ci:>3}  {_stats.N_T_simplified:>17}  {len(_simp):>18}  "
          f"{_stats.n_removed_cancel:>9}  {_stats.n_removed_clifford:>12}")
""")

code(r"""
# ── Full pipeline at one regime point ─────────────────────────────────────────
# Everything that depends on (F, p, d) is run for EVERY unique Kahn candidate:
# supply-limited batching with tier durations (solve_efficient_schedule) and
# Stage 6 canonicalization with all seeds (run_qldpc_slack_space_optimization_on_schedule).
# The candidate with the lowest total selected space is returned; ties keep the
# earlier candidate.  per_candidate lists (index, simplified cliques, initial
# space, selected space) for every candidate.
def run_full_pipeline_at(sch_cfg, qldpc_cfg, surg_cfg):
    best = None
    per_candidate = []
    for _ci, _simp, _stats, _cl in _kahn_candidates:
        _s = solve_efficient_schedule(
            _cl, sch_cfg,
            surgery_cost_config=surg_cfg,
            num_qubits=NUM_QUBITS,
        )
        _q = run_qldpc_slack_space_optimization_on_schedule(
            _s, qldpc_cfg, surg_cfg,
            num_data_qubits=NUM_QUBITS,
        )
        per_candidate.append((_ci, len(_simp), _q.total_initial_space, _q.total_selected_space))
        if best is None or _q.total_selected_space < best['qldpc'].total_selected_space:
            best = {'sched': _s, 'qldpc': _q, 'candidate': _ci, 'n_cliques': len(_simp)}
    best['per_candidate'] = per_candidate
    return best

# Depth reduction: best (minimum) simplified-clique count over the candidates.
# Independent of (F, p, d): simplification depends only on the schedule.
# Ties keep the earlier candidate.
_depth_best = min(_kahn_candidates, key=lambda c: (len(c[1]), c[0]))
N_KAHN_BEST = len(_depth_best[1])
print(f"Depth-best candidate #{_depth_best[0]}")
print(f"  Simplified T-PPRs : {_depth_best[2].N_T_simplified}  |  Cliques : {N_KAHN_BEST}")
""")


# ─── Section 15: F × p Regime Grid ────────────────────────────────────────────
md(r"""
## 15  F × p Regime Grid — Depth & Space Reduction

Regime points (F, p) ∈ {(4, 50), (4, 100), (10, 50), (10, 100)}, each at code
distance d ∈ {8, 16}: 8 points, drawn as a 2 × 2 grid (columns F, rows p).
Each cell shows the bars for the single circuit:

- **Blue — Depth reduction** (N_greedy − N_Kahn) / N_greedy × 100, where N_greedy is
  the greedy parallelizer's simplified-clique count and N_Kahn the best (minimum)
  simplified-clique count over the Kahn candidates.  Independent of F, p and d.
- **Green — Space reduction** (total_initial − total_selected) / total_initial × 100:
  benefit of QLDPC canonicalization with tier-dependent Clifford depth budget.
  Depends on F and p through sub-batch tier assignments and budget formula
  (p − α·d mod p) // (2·d).

Every (F, p, d) point runs the full pipeline (`run_full_pipeline_at`): every Kahn
candidate is batched, tier-classified and canonicalized with all 17 seeds at that
point, and the candidate with the lowest total selected space is reported.  The
selection table below the grid lists every candidate's space at every point.
""")

code(r"""
FP_REGIMES = [(4, 50), (4, 100), (10, 50), (10, 100)]
D_REGIME   = [8, 16]
F_REGIME   = sorted({_F for _F, _p in FP_REGIMES})   # plot columns
P_REGIME   = sorted({_p for _F, _p in FP_REGIMES})   # plot rows

_n_simplified_cliques = N_KAHN_BEST
_depth_reduc_pct = (N_GREEDY_SIMPLIFIED - _n_simplified_cliques) / N_GREEDY_SIMPLIFIED * 100 if N_GREEDY_SIMPLIFIED > 0 else 0.0

regime_results = {}
print(f"{'F':>4}  {'p':>4}  {'d':>4}  {'space_reduc%':>13}  {'makespan':>10}")
print("-" * 44)
for _F, _p in FP_REGIMES:
    for _d in D_REGIME:
        _sch_cfg  = EfficientSchedulerConfig(num_factories=_F, factory_period=_p)
        _surg_cfg = SurgeryCostConfig(code_distance=_d)
        _qldpc_cfg = QLDPCSlackOptimizationConfig(
            enabled=True,
            use_per_clique_slack=True,
            slack_fraction_for_canon=1.0,
            num_random_seeds=8,
            include_deterministic_seeds=True,
            record_full_trajectories=False,
            save_csv=False,
            save_json=False,
            use_tier_dependent_budget=True,
            factory_period=_p,
            num_workers=16,
        )
        _best = run_full_pipeline_at(_sch_cfg, _qldpc_cfg, _surg_cfg)
        _qldpc = _best['qldpc']
        regime_results[(_F, _p, _d)] = {
            'space_reduc_pct': _qldpc.relative_total_space_improvement * 100,
            'makespan':        _qldpc.adjusted_makespan,
            'kahn_candidate':  _best['candidate'],
            'n_cliques':       _best['n_cliques'],
            'per_candidate':   _best['per_candidate'],
        }
        print(f"{_F:>4}  {_p:>4}  {_d:>4}  {_qldpc.relative_total_space_improvement*100:>12.1f}%  {_qldpc.adjusted_makespan:>10}")

print()
print(f"Depth reduction (F,p-independent): {_depth_reduc_pct:.1f}%  "
      f"(greedy={N_GREEDY_SIMPLIFIED} -> best-Kahn={_n_simplified_cliques} simplified cliques)")

print()
print(f"Schedule selection per regime ({len(_kahn_candidates)} unique Kahn candidates, "
      f"17 seeds each; selected = lowest total selected space)")
for (_F, _p, _d), _r in regime_results.items():
    print(f"  F={_F} p={_p} d={_d}: selected cand=#{_r['kahn_candidate']} "
          f"({_r['n_cliques']} simplified cliques)")
    for _ci, _ncl, _sp0, _sp1 in _r['per_candidate']:
        _mark = '  <- selected' if _ci == _r['kahn_candidate'] else ''
        print(f"      cand=#{_ci:<3} cliques={_ncl:<6} space_init={_sp0:.3f}  space_sel={_sp1:.3f}{_mark}")
""")

code(r"""
fig, axes = plt.subplots(len(P_REGIME), len(F_REGIME),
                         figsize=(5.5 * len(F_REGIME), 4.5 * len(P_REGIME)),
                         squeeze=False)

_space_vals = [
    regime_results[(_F, _p, _d)]['space_reduc_pct']
    for _F in F_REGIME for _p in P_REGIME for _d in D_REGIME
]
_ylim_max = max(_depth_reduc_pct, max(_space_vals)) * 1.25 + 5

_d_colors  = ['#54A24B', '#B0D89C']   # dark green / light green for d=8,16
_d_labels  = [f"Space (d={_d})" for _d in D_REGIME]
_bar_w     = 0.4
_x_depth   = 0.0
_x_space   = [1.2 + i * (_bar_w + 0.08) for i in range(len(D_REGIME))]
_xtick_pos = [_x_depth] + _x_space
_xtick_lbl = ['Depth'] + _d_labels

for pi, _p in enumerate(P_REGIME):
    for fi, _F in enumerate(F_REGIME):
        ax = axes[pi][fi]

        # Depth bar (F,p,d-independent)
        b = ax.bar(_x_depth, _depth_reduc_pct, width=_bar_w,
                   color='#4C78A8', edgecolor='#333', lw=0.8, alpha=0.90)
        ax.text(_x_depth, _depth_reduc_pct + _ylim_max * 0.015,
                f"{_depth_reduc_pct:.1f}%", ha='center', va='bottom',
                fontsize=9, fontweight='bold')

        # Space bars, one per d value
        for di, _d in enumerate(D_REGIME):
            r   = regime_results[(_F, _p, _d)]
            v   = r['space_reduc_pct']
            xp  = _x_space[di]
            ax.bar(xp, v, width=_bar_w,
                   color=_d_colors[di], edgecolor='#333', lw=0.8, alpha=0.90)
            ax.text(xp, v + _ylim_max * 0.015, f"{v:.1f}%",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

        ms_str = "  /  ".join(
            f"d={_d}: {regime_results[(_F,_p,_d)]['makespan']}"
            for _d in D_REGIME
        )
        ax.set_xticks(_xtick_pos)
        ax.set_xticklabels(_xtick_lbl, fontsize=9)
        ax.set_ylabel('Reduction (%)', fontsize=9)
        ax.set_ylim(0, _ylim_max)
        ax.set_title(f"F={_F},  p={_p}\nmakespan: {ms_str}",
                     fontsize=10, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.set_facecolor('#FAFAFA')

fig.suptitle(
    f"F × p × d Regime Grid — {BENCHMARK_CIRCUIT_NAME}\n"
    f"Depth: greedy={N_GREEDY_SIMPLIFIED} → best-Kahn={_n_simplified_cliques} cliques  ({_depth_reduc_pct:.1f}%);  "
    f"Space: tier-dep. QLDPC canon,  D_REGIME={D_REGIME}",
    fontsize=13, fontweight='bold',
)
plt.tight_layout()
plt.show()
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
        "--ExecutePreprocessor.timeout=-1",   # no per-cell limit: every circuit runs to completion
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

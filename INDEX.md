# ionq-qldpc-compiler: file index and how to run it

This repository holds the code, inputs and results behind the paper *Logical Compiler for
Pauli-based Computation with QLDPC Codes*. It takes a quantum circuit, rewrites it as a schedule of
Pauli product measurements (PPMs) for QLDPC code surgery under a magic-state supply, and reduces the depth and
the surgery space of that schedule.

Everything here is the exact code that produced the paper's results (the "v6" runs of October 2026), copied
byte for byte from the development repositories. Where a file had to change (only hard-coded folder paths,
plus one documented exception), the change is recorded in `PROVENANCE.txt`. Section 6 explains how to check
this.

Contents

1. The pipeline in one picture
2. Folder layout
3. Every file, by folder
4. Installing
5. Running things
6. Checking that the repository is faithful
7. Notes and known issues
8. Glossary of names

Many file and folder names carry development history or shorthand (`v6`, `gridtrans`, `fullsel`, `dp_asap`,
`beta16-new`, ...). Section 8 explains each one. The names themselves cannot be changed without editing the
copied code, which refers to them by path.

---

## 1. The pipeline in one picture

```
 QASMBench / FTCircuitBench circuit (OpenQASM 2)
   |  Stage 0: benchmark preparation          scripts/ + src/qasmbench_tools/
   |    fetch -> (repair) -> Clifford+T with gridsynth (error budget 0.1)
   |    -> lower to the generator basis {h, s, sdg, t, tdg, cx, x, y, z, id}
   v
 benchmarks/.../clifford-t-pbc-gridtrans/<set>/<circuit>.qasm
   |  Stage 1: Pauli-based compilation       first_pass_ppr, gate_lowering, efficient_policy_a
   |    gates -> Pauli product rotations (PPRs) -> move every Clifford to the end
   |    -> list of T-like PPRs + Clifford tail
   |  Stage 2: scheduling under magic-state supply
   |    dependency DAG + critical-path depth M0          critical_path_dp
   |    K minimum-depth (Kahn) schedules + greedy baseline critical_path_dp
   |    within-slot simplification (T.T = S, T.T^dag = I) schedule_simplification
   |    slots -> cliques -> sub-batches of <= F PPMs     efficient_scheduler
   |    tier of each clique, surgery space and duration  surgery_tiers
   |  Stage 3: slack-aware canonicalization
   |    in the idle part of each supply period, rewrite every sub-batch
   |    (generator row operations + Clifford column operations, 17 seeds)
   |    and keep the cheapest form within the Clifford depth budget
   |                                                     qldpc_slack_optimization, canonicalization,
   |                                                     canonicalization_trajectory, clique_shuffler
   |    keep the Kahn schedule with the lowest total surgery space
   |  (optional) routing-aware variant for a two-module machine   scripts/routing_aware_canon
   v
 report per circuit: depth reduction, space reduction at every (F, p, d), makespan
```

The pipeline is driven by **generator scripts** in `notebooks/`. Each generator writes a Jupyter notebook for
one circuit, executes it with `jupyter nbconvert`, and exports it as an HTML report. The paper's numbers are
read from those reports.

---

## 2. Folder layout

```
ionq-qldpc-compiler/
  *.py                    compiler modules (Stages 1-3), flat at the root
  visualization/          drawing helpers for PPR layers
  scripts/                routing modules + benchmark fetch/transpile scripts
  src/qasmbench_tools/    library used by the benchmark scripts
  examples/               four executed notebooks of the paper's runs, one circuit per set (examples/README.md)
  notebooks/              Python scripts, not notebooks: generators (run the pipeline), batch runners,
                          figure scripts
  notebooks-<tag>/        not shipped; created when you run a generator (one executed notebook per run)
  paper/                  helper that rebuilds the paper's appendix table (Table E)
  benchmarks/             input circuits at every preparation stage (+ DATA_PROVENANCE.txt)
  final-report/           the paper's results: one report per circuit (+ RESULTS_PROVENANCE.txt)
  figures/                where the figure scripts save the paper figures (empty until you run them)
  tests/                  unit tests (pytest)
  LICENSE                 Apache License 2.0 (the benchmark circuits keep their own licenses)
  PROVENANCE.txt          SHA-256 of every code file and where it came from
  requirements.txt        exact package versions (requirements-lock.txt: full dependency tree)
  pytest.ini              test settings
  INDEX.md                this file
```

---

## 3. Every file, by folder

### 3.1 Compiler modules (repository root)

These are imported by the generators. None of them was changed.

| File | Stage | What it does |
|---|---|---|
| `first_pass_ppr.py` | 1 | The `PPR` data type and the expansion of the supported Clifford+T gates (`h, cx, t, tdg, s, sdg, x, y, z`) into a raw PPR sequence (`expand_circuit_to_raw_pprs`). Also Qiskit circuit construction, angle helpers and equivalence checks. |
| `gate_lowering.py` | 1 | Lowers `cz, swap, ccx, ccz` to the supported basis. |
| `efficient_policy_a.py` | 1 | Moves every Clifford PPR to the end of the circuit in one left-to-right pass (`run_efficient_policy_a`), using a binary symplectic Clifford frame: O(n^2) per Clifford, O(n) per T-like PPR. Output: T-like PPRs followed by a Clifford tail. |
| `second_pass_commutation.py` | 1 | Pauli algebra (commutation, multiplication) and the Clifford-past-PPR rewrite rules. Its Pauli helpers are used throughout (e.g. by `critical_path_dp`). |
| `third_pass_parallel_layers.py` | 1 | Packs a PPR sequence into parallel layers with disjoint qubit support (`build_parallel_layers`); used by the generators for display, by `ec_demand_pass` and by the tests. |
| `critical_path_dp.py` | 2 | Builds the anticommutation dependency DAG (edge i -> j if PPR i comes first and they anticommute), computes the critical-path depth M0 and the ASAP slots (`compute_asap_slots`), generates K minimum-depth schedules with a parameterized Kahn sort (`compute_candidate_slots`), and the greedy baseline used for the depth comparison (`greedy_parallel_slots`). |
| `schedule_simplification.py` | 2 | Within-slot simplification (`simplify_asap_slots`): T-like PPRs with the same axis in one slot cancel (T.T^dag = I) or merge into a Clifford (T.T = S). |
| `efficient_scheduler.py` | 2 | Turns simplified slots into cliques (`simplified_slots_to_cliques`) and schedules them against the magic-state supply (`solve_efficient_schedule`): a slot with more than F PPRs is split into sub-batches, and each sub-batch lasts its tier's duration. |
| `ec_demand_pass.py` | 2 | Converts T-like PPRs into code-distance-aware EC-cycle demands. The generators use its `PPRToECDemandConfig` (duration model). |
| `surgery_tiers.py` | 2-3 | Classifies a commuting clique into surgery tiers 0-3 and estimates its surgery space cost and duration (`SurgeryCostConfig`, `classify_clique_tier`, `estimate_clique_surgery_cost`). A heuristic cost model, as stated in the paper. |
| `qldpc_slack_optimization.py` | 3 | Stage 3 driver (`run_qldpc_slack_space_optimization_on_schedule`): for every scheduled sub-batch, runs canonicalization from 17 seeds (9 deterministic, 8 random) and keeps the lowest-space form that fits the Clifford depth budget, without changing the schedule. Also `build_ppm_h_matrix` (clique check matrix). |
| `canonicalization.py` | 3 | Greedy canonicalization of one commuting clique: row operations (free generator changes) and Clifford column operations (H, S, CNOT) towards single-Z generators. |
| `canonicalization_trajectory.py` | 3 | Records every step of a canonicalization (matrix, tier, cost), so Stage 3 can pick the best step within the budget. |
| `clique_shuffler.py` | 3 | Generator-basis (row-operation) helpers used by `canonicalization.py`. |
| `post_canon_makespan.py` | 3 | Recomputes the makespan from the finally selected canonicalized sub-batches (their tier, hence duration, can change). Used by the factory-sweep generator. |
| `cp_sat_scheduler.py` | - | An earlier CP-SAT scheduler. **Not used by the paper's runs**; it is present only because `clique_shuffler.py` imports two of its data classes (`ScheduledTPPR`, `CPSATScheduleResult`). Importing it requires OR-Tools (`ortools`), so OR-Tools must be installed even though the CP-SAT solver is never run: without it, `surgery_tiers`, `efficient_scheduler` and `qldpc_slack_optimization` fail to import. |
| `ppr_constraint_graphs.py`, `magic_state_supply.py` | - | Constraint graphs and factory supply tokens for the CP-SAT scheduler; present because `cp_sat_scheduler.py` imports them. |
| `policy_a_left_sweep.py` | - | The older reference implementation of Stage 1's Clifford move. **Not used by the pipeline**; kept only because `tests/test_efficient_policy_a.py` checks `efficient_policy_a.py` against it. |

### 3.2 `visualization/`

`layer_text_drawer.py` (text drawing of PPR layers) and `layer_mpl_drawer.py` (Matplotlib drawing), re-exported
by `__init__.py`. Used for the circuit pictures inside the reports and by the tests.

### 3.3 `scripts/`

**Routing (used by the routing generators):**

| File | What it does |
|---|---|
| `routing_aware_canon.py` | Routing-aware canonicalization for a two-module machine: the same greedy pivot loop as `canonicalization.py`, but pivots are chosen with the objective S_tau + lambda S_0 (R_meas + 2 R_circ) and inter-module operations are beta times slower. Adds the repository root to the import path itself, so it must stay in `scripts/`. |
| `routing_v2_parallel_worker.py` | Per-sub-batch work units for the parallel routing generator (worker processes import it). |

**Benchmark preparation (Stage 0; they use `src/qasmbench_tools`):**

| File | What it does | Output |
|---|---|---|
| `fetch_qasmbench_small_size.py`, `fetch_qasmbench_medium_size.py`, `fetch_qasmbench_large_size.py` | Clone QASMBench and copy the selected circuits of one size tier; record the QASMBench commit. | `benchmarks/qasmbench/<tier>-size/`, `benchmarks/qasmbench/manifests/` |
| `fetch_ftcircuitbench.py` | Download the FTCircuitBench circuits and record their SHA-256. | `benchmarks/ftcircuitbench/raw/`, `.../manifests/` |
| `repair_square_root_n18.py` | Removes 65 `reset` operations from `square_root_n18` (all act on qubits already in 0, checked by full statevector simulation), so it can be transpiled. | `benchmarks/qasmbench/medium-size-repaired/` |
| `transpile_to_grid_trans.py --tier small\|medium\|large` | Clifford+T transpilation with gridsynth (Ross-Selinger), total error budget 0.1, worst-case mode, transpiler seed 42. | `benchmarks/qasmbench/clifford-t-gridtrans/<tier>-size/`, summaries in `.../transpilation/` |
| `make_pbc_compatible_grid_trans.py --tier ...` | Lowers the Clifford+T circuits to the generator basis and removes barriers. | `benchmarks/qasmbench/clifford-t-pbc-gridtrans/<tier>-size/` **(the files the generators read)** |
| `transpile_ftcircuitbench_to_grid_trans.py` | Both steps above for FTCircuitBench. | `benchmarks/ftcircuitbench/clifford-t(-pbc)-gridtrans/<family>/` |
| `verify_grid_trans_pipeline.py` | Read-only check of the transpiled benchmarks: error budget, fidelity, basis, summaries. | prints a report |

### 3.4 `src/qasmbench_tools/`

Library behind the Stage 0 scripts: `fetch.py` / `discover.py` (clone QASMBench, find circuits),
`manifest.py` (the selected circuit lists per tier), `characterize.py`, `gate_categories.py`, `qasm_utils.py`
(gate counting and checks), `grid_trans.py` (gridsynth transpilation, `transpile_qasm_file_to_grid_trans`),
`pbc_compatibility.py` (lowering to the generator basis, `make_circuit_pbc_compatible`), and
`transpile_clifford_t.py` (an older Solovay-Kitaev recipe; only two of its helpers are used, by
`pbc_compatibility.py`).

### 3.5 `notebooks/`

Despite its name, this folder holds Python scripts, not notebooks. The name comes from the development code,
and it cannot be changed without editing the scripts, which refer to `notebooks/` by path.

Where the notebooks are: each generator run writes one notebook to a folder **next to** `notebooks/`, named
after the version tag (for example `notebooks-mycheck/reductions/small-gridtrans/`), executes it, and exports
it as the HTML report in `final-report/`. The executed notebooks of the paper's runs (158 runs, about 75 MB)
are **not included**: each report in `final-report/` is the export of its notebook, with the same results and
the code cells hidden. To see a run's notebook with its code, run its generator with a new tag (Section 5.2).

**Generators: run the pipeline for one circuit.** Each writes `notebooks-<version>/.../<name>.ipynb`, executes
it, and exports `final-report/<version>/.../<name>.html`.

| Generator | Runs | Settings | Report folder |
|---|---|---|---|
| `make_qldpc_pipeline_dp_asap_gridtrans_demo_fullsel.py <circuit> --version=<tag>` | QASMBench small tier | K = 10 Kahn schedules; (F,p) in {(4,50),(4,100),(10,50),(10,100)} x d in {8,16} | `final-report/<tag>/reductions/small-gridtrans/` |
| `..._gridtrans_demo_medium_fullsel.py <circuit> --version=<tag>` | medium tier | same as small | `.../reductions/medium-gridtrans/` |
| `..._gridtrans_demo_large_fullsel.py <circuit> --version=<tag>` | large tier | K = 5; F = 10, p in {50,100} x d in {8,16} | `.../reductions/large-gridtrans/` |
| `make_qldpc_pipeline_dp_asap_ftcircuitbench_demo_fullsel.py <circuit> --version=<tag>` | FTCircuitBench Hamiltonians | K = 5; F = 10, p in {50,100} x d in {8,16} | `.../reductions/ftcircuitbench/` |
| `..._gridtrans_fp_heatmap_fullsel.py <circuit> --tier=<tier> --version=<tag>` | factory sweep | F in {1,4,6,8,10} x p in {20,...,120}, d = 8; K by tier | `final-report/<tag>/F-p-heatmap/` (report + `<circuit>_sweep1d.json`, `_sweep2d.json`) |
| `..._gridtrans_routing_v2_parallel.py <circuit> --tier=<tier> --version=<tag> --subdir=routing-v2-gridtrans` | routing numbers (text, Table E) | beta in {1,16}, lambda in {0,10}, F = 10, p = 100, d = 8, one ASAP schedule | `final-report/routing-v2-gridtrans-<tag>/<tier>/` (report + `routing_<circuit>.json`) |
| `..._gridtrans_routing_v2.py` (same arguments) | same, without parallel workers | identical results | same |
| `..._gridtrans_routing.py <circuit> --tier=<tier> --subdir=routing-new-obj` | routing maps (paper's routing figures) | beta in {2,...,64}, lambda in {0,...,10}, p in {50,100}; default `--version` is `v5`, which only names the output folder | `final-report/routing-new-obj-v5/` |

In every generator, the four lines that pointed to fixed folders on the development machine now point to the
repository itself; nothing else changed (Section 6).

**Batch runners: the exact commands behind the paper's runs.** They hold the paper's circuit lists.

| Runner | Runs |
|---|---|
| `run_v6_reductions_small_gridtrans.sh`, `run_v6_reductions_medium_gridtrans.sh`, `run_v6_reductions_large_gridtrans.sh`, `run_v6_reductions_ftcircuitbench.sh` | the reduction generator over 23 / 14 / 28 / 11 circuits with `--version=v6` |
| `run_v6_fp_heatmap_gridtrans.sh` | the factory sweep for `sat_n11` (small), `qram_n20` (medium), `multiplier_n45` (large) |
| `run_routing_v2_qasmbench_{small,medium,large}_gridtrans.py`, `run_routing_v2_parallel_ftcircuitbench_gridtrans.py` | the routing generator over each set (`--list` prints the circuits, `--summary` rebuilds the summary table, `--skip-done` resumes) |

**Figure scripts: draw the paper's figures from `final-report/`, without re-running the pipeline.** They save
into `figures/` (and some also into `final-report/`).

| Script | Reads | Writes (paper figure files) |
|---|---|---|
| `build_master_report_{small,medium,large}_gridtrans_v6.py`, `build_master_report_ftcircuitbench_v6.py` | the per-circuit reports | `<set>_v6_depth_reduction.pdf`, `<set>_v6_space_reduction.pdf`, plus a summary page in the report folder |
| `build_master_report_small_gridtrans_v6_nosimon.py` | small-tier reports | `small_gridtrans_v6_space_reduction.pdf` without `simon_n6` (the paper's version; run it after the plain small builder, which writes the same file name with 23 circuits) |
| `plot_small_depth_space_v6.py --write` | small-tier reports | `small_gridtrans_v6_depth_space.pdf` (the small-tier depth and space figure). One-off "v5 to v6" printout removed, see Section 6. |
| `plot_sweep1d_figures_v6.py` | `F-p-heatmap/*.json` | for `sat_n11`, `qram_n20`, `multiplier_n45`: `<circuit>_sweep1d_v6.pdf`, `<circuit>_sweep_pareto_v6.pdf`, `<circuit>_sweep_pareto_col_v6.pdf`. The paper uses `qram_n20_sweep_pareto_col_v6.pdf` and the `_sweep_pareto_v6` files of the other two. |
| `plot_heatmap_print_v6.py [out_dir]` | `F-p-heatmap/*_sweep2d.json` | `<circuit>_heatmap_v6.pdf` for all three circuits and the compact `qram_n20_heatmap_col_v6.pdf`. The paper uses the compact `qram_n20` one and the full ones of the other two. |
| `plot_pareto_figures_v6.py` | `F-p-heatmap/*_sweep2d.json` | `<circuit>_pareto_v6.pdf` (not used in the paper) |
| `replot_routing_print.py <out_dir>` | `final-report/routing-new-obj-v5/*.json` | `routing_{qram_n20,sat_n11,multiplier_n45}.pdf`. Without `<out_dir>` it writes to `final-report/routing-new-obj-v5/print/`; pass `figures` for the paper set. |

### 3.6 `paper/make_table_e.py`

Builds every row of the paper's appendix circuit table from `final-report/` (qubits, T-count, total ops,
Delta_depth, Delta_space at (F,p,d) = (10,100,8), Delta S, Delta T). `--check <E_circuit_table.tex>` compares it
with a table file row by row; against the paper's table, all 75 rows are identical. This is the only code file
written new for this repository; everything else that runs was copied from the development code. (Also new:
`pytest.ini`, the requirements files, the provenance files and this index.)

### 3.7 `benchmarks/` (inputs)

| Folder | Contents |
|---|---|
| `qasmbench/{small,medium,large}-size/` | QASMBench circuits as fetched (commit `357b942`), 24 / 15 / 31 files. `shor_n5` and `seca_n11` were fetched but not transpiled. |
| `qasmbench/medium-size-repaired/` | `square_root_n18` without its no-op resets |
| `qasmbench/clifford-t-gridtrans/`, `clifford-t-pbc-gridtrans/` | the 68 transpiled circuits, before and after lowering to the generator basis |
| `qasmbench/manifests/`, `transpilation/` | selection records and transpilation summaries |
| `ftcircuitbench/raw/hamiltonians_5trotter/` | 36 Hamiltonian-simulation circuits as downloaded |
| `ftcircuitbench/clifford-t(-pbc)-gridtrans/hamiltonians_5trotter/` | the 11 circuits used in the paper, transpiled |
| `qasmbench/LICENSE-QASMBench`, `NOTICE-QASMBench` | QASMBench's license notice |
| `DATA_PROVENANCE.txt` | SHA-256 and source of every file above |
| `ftcircuitbench/LICENSE-FTCircuitBench` | FTCircuitBench's license (BSD-2-Clause), copied from `pnnl/FTCircuitBench` (branch `main`, commit `116df00`); the 36 raw circuits are byte-identical to the files there |

The paper uses 22 small circuits (`simon_n6` has no T-like PPR left after simplification), 14 medium, 28 large
(`QV_n32`, `qft_n63` and `qugan_n395` are left out) and 11 FTCircuitBench circuits.

### 3.8 `final-report/` (results)

| Folder | Produced by | Used for |
|---|---|---|
| `v6/reductions/{small,medium,large}-gridtrans/`, `v6/reductions/ftcircuitbench/` | reduction generators | depth and space results, Table E |
| `v6/F-p-heatmap/` | factory-sweep generator | factory-sweep figures |
| `routing-v2-gridtrans-v6-beta16-new/<set>/` | routing v2 generator | routing numbers in the text and Table E |
| `routing-new-obj-v5/` | routing-map generator | routing map figures |

The executed notebooks behind these reports are not included (Section 3.5).

**Reading a report.** Each `.html` report shows every pipeline section. The lines the paper uses are:

```
Qubits: 20  |  Gates: 296                         circuit size after transpilation
T-like PPRs in Policy A output: 128               T-count (before simplification)
Simplified T-PPRs : 96  |  Cliques : 5            after within-slot simplification
   F     p     d   space_reduc%    makespan       one row per (F, p, d):
   4    50     8          21.2%        1158         Delta_space = 1 - selected cost / initial cost
Depth reduction (F,p-independent): 50.0%  (greedy=10 -> best-Kahn=5 simplified cliques)
                                                  Delta_depth = 1 - N_Kahn / N_greedy
```

### 3.9 `tests/`

25 compiler test files and 6 benchmark-preparation test files. `pytest.ini` puts the repository root and `src/`
on the import path.

### 3.10 Records

`PROVENANCE.txt` (code), `benchmarks/DATA_PROVENANCE.txt` (inputs), `final-report/RESULTS_PROVENANCE.txt`
(results), `requirements.txt` and `requirements-lock.txt` (environment).

---

## 4. Installing

Python 3.13 (the runs used 3.13.13).

```
pip install -r requirements.txt          # the packages used directly, at the exact versions
pip install -r requirements-lock.txt     # or: the whole dependency tree, pinned
```

The generators need Jupyter (`nbformat`, `nbconvert`, `ipykernel`), which `requirements.txt` includes. Run every
command below from the repository root.

---

## 5. Running things

### 5.1 Tests

```
python -B -m pytest -p no:cacheprovider -q
```

Expected: 884 passed, 1 skipped.

### 5.2 One existing circuit through the pipeline

```
python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_medium_fullsel.py qram_n20 --version=mycheck
```

Use the generator of the circuit's set (`qram_n20` is a medium-tier circuit) and always give a circuit name and
a **new version tag**. The defaults write into the paper's result folders:

- The five reduction and sweep generators default to `--version=v6`, and to a default circuit (for example
  `toffoli_n3`) when no circuit name is given. They refuse `v3`, `v4` and `v5`.
- The three routing generators have no such check. `..._routing_v2.py` and `..._routing_v2_parallel.py`
  default to `--version=v6-beta16-new` with `--subdir=routing-v2-gridtrans`; `..._routing.py` defaults to
  `--version=v5` (with `--subdir=routing-new-obj`, that is the paper's routing-map folder).
- Misspelled options (for example `--verison=x`) are ignored without a warning, so the run falls back to these
  defaults.

The report appears in
`final-report/mycheck/reductions/medium-gridtrans/` and can be compared line by line with the shipped one in
`final-report/v6/reductions/medium-gridtrans/`. Apart from the two run-time lines ("Wall time",
"DP wall time") the text is identical; this was checked for `toffoli_n3`, `qaoa_n3`, `adder_n10`, `qram_n20`,
`ising_1d_9q` and the routing runs of `sat_n11` and `qram_n20`.

Run time ranges from seconds to minutes per small or medium circuit and grows with the T-count; the sweeps take
about 13 minutes per circuit at the paper's grid.

Routing for one circuit:

```
python -X utf8 -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing_v2_parallel.py qram_n20 --tier=medium --version=mycheck --subdir=routing-v2-gridtrans
```

### 5.3 Whole sets, as in the paper

```
bash notebooks/run_v6_reductions_small_gridtrans.sh
python -X utf8 -B notebooks/run_routing_v2_qasmbench_small_gridtrans.py
```

The runners use `--version=v6`, so they **overwrite the shipped results** in `final-report/v6/` and
`final-report/routing-v2-gridtrans-v6-beta16-new/`. Run them in a separate copy of the repository if you want
to compare against the shipped results, or restore those afterwards (`git restore final-report`). On Windows the
`.sh` runners need a bash shell (for example Git Bash).

### 5.4 The paper's figures and Table E

```
python -X utf8 -B notebooks/build_master_report_small_gridtrans_v6.py
python -X utf8 -B notebooks/build_master_report_small_gridtrans_v6_nosimon.py
python -X utf8 -B notebooks/build_master_report_medium_gridtrans_v6.py
python -X utf8 -B notebooks/build_master_report_large_gridtrans_v6.py
python -X utf8 -B notebooks/build_master_report_ftcircuitbench_v6.py
python -X utf8 -B notebooks/plot_small_depth_space_v6.py --write
python -X utf8 -B notebooks/plot_sweep1d_figures_v6.py
python -X utf8 -B notebooks/plot_heatmap_print_v6.py
python -X utf8 -B notebooks/replot_routing_print.py figures
python -X utf8 -B paper/make_table_e.py
```

Figures go to `figures/`. The `build_master_report_*` scripts also rewrite the summary page and charts inside
`final-report/`.

### 5.5 A new circuit

The generators read circuits from `benchmarks/qasmbench/clifford-t-pbc-gridtrans/<tier>-size/<name>.qasm`
(FTCircuitBench generator: `benchmarks/ftcircuitbench/clifford-t-pbc-gridtrans/hamiltonians_5trotter/`). To add
your own circuit:

**1. Write it as OpenQASM 2.** It must be unitary apart from final measurements: no mid-circuit measurement, no
`reset`, no classical control.

**2. Transpile it exactly as the benchmarks were** (gridsynth, error budget 0.1, worst case, seed 42), then lower
it to the generator basis:

```python
import sys, pathlib
sys.path.insert(0, "src")
from qasmbench_tools.grid_trans import transpile_qasm_file_to_grid_trans
from qasmbench_tools.pbc_compatibility import make_circuit_pbc_compatible

src = pathlib.Path("my_circuits/my_circuit.qasm")
clifford_t = pathlib.Path("my_circuits/my_circuit.clifford_t.qasm")
target = pathlib.Path("benchmarks/qasmbench/clifford-t-pbc-gridtrans/small-size/my_circuit.qasm")

transpile_qasm_file_to_grid_trans(src, clifford_t, seed_transpiler=42)   # budget 0.1, worst_case by default
make_circuit_pbc_compatible(clifford_t, target)
```

Choose the target folder by the settings you want: `small-size` or `medium-size` run K = 10 schedules at 8
(F, p, d) points; `large-size` runs K = 5 at 4 points.

**3. Run the matching generator with a new version tag:**

```
python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_fullsel.py my_circuit --version=mytest
```

**4. Read the report** in `final-report/mytest/reductions/small-gridtrans/` (Section 3.8). Routing works the
same way with `--tier=small`.

These steps were tested with a new 3-qubit circuit (an arbitrary-angle rotation and a Toffoli): 53 gates after
transpilation, 18 T-like PPRs, and a full report at all 8 (F, p, d) points.

---

## 6. Checking that the repository is faithful

- **Code.** `PROVENANCE.txt` lists the SHA-256 of every code file and the project it came from: the
  `Cliff_to_PBC` working tree as of 3 Dec 2026 (several of these files were never committed there), or
  `benchmark_circuits` (not a git repository). 74 files are byte-identical copies. 31 files carry recorded
  changes, each listed with its own hash and the hash of the original:
  - the 8 generators: the four hard-coded folder lines (the generator's own root, the root written into the
    notebook, and the input-circuit root) now point to the repository;
  - the 9 batch runners: one folder line each;
  - the 10 figure scripts: the lines that read results or save figures now use `final-report/` and `figures/`
    in this repository. In addition, `plot_small_depth_space_v6.py` no longer prints a one-off "values changed
    from v5 to v6" list (4 lines and a comment); that printout read older reports that are not shipped and did
    not affect the figure;
  - the 4 example notebooks (`examples/`, executed notebooks of the paper runs): two lines each, the repository
    root and the input-circuit root; all outputs unchanged.
- **Inputs.** `benchmarks/DATA_PROVENANCE.txt`. Re-running the transpilation scripts reproduces every
  shipped input file byte for byte (checked for all four sets).
- **Results.** `final-report/RESULTS_PROVENANCE.txt`. Re-running circuits reproduces the shipped report text
  (Section 5.2).
- **Tests.** Section 5.1.
- **Table E.** `python -X utf8 -B paper/make_table_e.py --check <path to E_circuit_table.tex>`.

---

## 7. Notes and known issues

- **Windows.** Use `python -X utf8` for scripts that print non-ASCII characters (the figure scripts and the
  routing runners do).
- **"Kernel didn't respond in 60 seconds"** from `jupyter nbconvert`. On some machines, a connection to a local
  port that is not open yet hangs instead of being refused; Jupyter connects to the notebook kernel immediately
  after starting it and then never recovers. This is an operating-system or security-software setting, not a
  problem in this code. Waiting a few seconds between starting the kernel and connecting to it avoids it.
- **Folder names.** `v6` names the result set used in the paper. `routing-new-obj-v5` is named after the
  routing-map generator's default version tag; it was produced with the same pipeline modules.
- **Cost model.** Surgery tiers, space costs and durations are the heuristic model described in the paper, not
  a physical resource estimate.

---

## 8. Glossary of names

### 8.1 Run and version tags

| Name | Where | Meaning |
|---|---|---|
| `v6` | `final-report/v6/`, `run_v6_*.sh`, figure scripts `*_v6.py`, figure files `*_v6.pdf` | The sixth and final set of runs (October 2026), used in the paper. Earlier sets (v1 to v5) are not in this repository. In script names, `_v6` means "draws the v6 results", not a code version. |
| `v5` | `final-report/routing-new-obj-v5/` | Only the default version tag of the routing-map generator. It is not an older pipeline; the run used the same code. |
| `v2` | `routing_v2_*`, `run_routing_v2_*`, `routing-v2-gridtrans-...` | The second routing generator, which produces the benchmark-wide routing numbers (beta in {1,16}, lambda in {0,10}). The first one (`..._routing.py`, no suffix) produces the routing maps. |
| `beta16` | `routing-v2-gridtrans-v6-beta16-new` | Inter-module slowdown beta = 16. |
| `-new` in `beta16-new` | same | A re-run that also computes the beta = 1 baseline (the unmodified pipeline) that Delta S is measured against. It replaced an earlier `v6-beta16` run (not included) that had beta = 16 only. |
| `new-obj` | `routing-new-obj-v5` | "New objective": each inter-module link is priced as a fraction lambda of the sub-batch's own initial surgery space S_0, as in the paper. It replaced a fixed link price (an older run, not included). |
| `mycheck`, `<tag>` | this documentation | A version tag you choose for your own runs. |

### 8.2 Method names in file names

| Name | Meaning |
|---|---|
| `gridtrans`, `grid_trans` | Clifford+T transpilation with gridsynth (Ross-Selinger). The older Solovay-Kitaev route is `clifford-t` / `transpile_clifford_t.py`. |
| `pbc`, "PBC-compatible" | Pauli-based computation. "PBC-compatible" means the circuit uses only the gates the first pass accepts (`h, s, sdg, t, tdg, cx, x, y, z, id`). |
| `clifford-t-gridtrans`, `clifford-t-pbc-gridtrans` | The transpiled circuits before and after that gate lowering. |
| `dp_asap` | The pipeline family: critical-path dynamic programming (DP) with as-soon-as-possible (ASAP) slots and a deterministic scheduler. It replaced an earlier pipeline built on the CP-SAT solver. |
| `demo` | Historical: the generators began as demonstration notebooks. These are the production runs. |
| `fullsel` | "Full selection": every Kahn schedule is batched and canonicalized at every (F, p, d) point, and the best is kept. Earlier generators chose the schedule once. |
| `fp_heatmap`, `F-p-heatmap` | Factory sweep over F (number of factories) and p (factory period). The folder also holds the 1-D sweeps. |
| `sweep1d`, `sweep2d` | Sweep data: one curve per F as p varies, and the full F x p grid. |
| `policy_a` (`efficient_policy_a`, `policy_a_left_sweep`) | "Policy A" is the rule that moves every Clifford to the end of the circuit (Stage 1). `efficient` is the version the pipeline uses; `left_sweep` is the original reference version, kept for tests only. |
| `first_pass`, `second_pass`, `third_pass` | The original three-pass prototype: gate-to-PPR expansion, rewriting Cliffords past rotations, and packing into parallel layers. Only the first is still a pipeline stage; the other two provide Pauli algebra and layer utilities. |
| `ec_demand` | EC: error-correction cycle. "Demand": the time a T-like rotation needs, in EC cycles. |
| `cp_sat` | Google OR-Tools' CP-SAT constraint solver, used by an earlier scheduler that the paper does not use. (OR-Tools itself is still a required package; see `requirements.txt`.) |
| `slack` | Idle time in a magic-state supply period, which canonicalization uses ("slack-aware"). |
| `canon`, `post_canon` | Canonicalization; "after canonicalization". |
| `clique` | A set of mutually commuting Pauli product measurements measured together (one sub-batch). |
| `shuffler` | Changes of generator basis (row operations on a clique). |
| `trajectory` | A step-by-step record of one canonicalization. |
| `tiers` | The surgery tiers 0 to 3 of a clique. |
| `routing_aware_canon` | Canonicalization that also counts operations crossing between modules. |
| `qasmbench_tools` | Package name inherited from the benchmark-preparation project; it also handles FTCircuitBench. |

### 8.3 Figure and table helpers

| Name | Meaning |
|---|---|
| `master_report` | The summary page and charts of one benchmark set. |
| `nosimon`, `small-gridtrans-paper` | The small tier without `simon_n6` (the paper's 22 circuits), and the output folder of that variant. |
| `col` | Compact single-column version of a figure. |
| `print` | Redrawn at print size. |
| `pareto` | A plot of surgery space against makespan. |
| `make_table_e`, "Table E" | The paper's appendix circuit table: appendix E, numbered Table VI in the current draft, LaTeX label `tab:qasmbench_circuits`. |

### 8.4 Benchmark names

| Name | Meaning |
|---|---|
| `<name>_n<k>` | QASMBench convention: a circuit on k qubits (`adder_n10` has 10). The circuit names (`knn`, `qugan`, `qram`, `gcm`, `qf21`, `pea`, `seca`, ...) are QASMBench's own; see the QASMBench documentation. |
| `<model>_<1d or 2d>[_triangular]_<k>q` | FTCircuitBench convention: physical model, lattice, k qubits (`ising_2d_triangular_36q`). |
| `hamiltonians_5trotter` | FTCircuitBench's Hamiltonian-simulation family, with 5 Trotter steps. |
| `small-size`, `small-gridtrans`, `small` | The same QASMBench size tier, spelled differently for inputs (`benchmarks/`), results (`final-report/v6/reductions/`) and routing results. Likewise for `medium` and `large`. |
| `medium-size-repaired` | `square_root_n18` with its no-op `reset` operations removed (Section 3.3). |

### 8.5 Folder names that differ from their contents

| Name | Contents |
|---|---|
| `notebooks/` | Python scripts (generators, runners, figure scripts), not notebooks (Section 3.5). |
| `notebooks-<tag>/` | Created when you run a generator: the executed notebook of each run. |
| `final-report/` | The results store: one report per circuit per run set, not a single report. |

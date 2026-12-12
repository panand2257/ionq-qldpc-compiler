# ionq-qldpc-compiler

A fault-tolerant quantum compiler for QLDPC code surgery under a magic-state supply. It takes a Clifford+T
circuit, rewrites it as a schedule of Pauli product measurements, and uses two degrees of freedom to make that
schedule cheaper:

- **schedule freedom:** the choice among minimum-depth schedules, which reduces depth relative to a greedy
  parallelizer;
- **representation freedom:** rewriting each batch of measurements into an equivalent, cheaper form, using the
  time the circuit would otherwise spend waiting for magic states, which reduces the code-surgery space.

This repository contains the code, the benchmark circuits and the results behind the paper

> P. Anand, D. Devulapalli, B. Pankovich, D. R. Englund, J. Borregaard,
> *Logical Compiler for Pauli-based Computation with QLDPC Codes* (2026),
> [arXiv:2612.14103](https://arxiv.org/abs/2612.14103).

Every code file is the exact version that produced the paper's results. `PROVENANCE.txt` records the hash and
origin of each one, and the few small changes made for this repository (folder paths, and one diagnostic
printout removed; `INDEX.md`, Section 6).

## Start here

Unfamiliar names in file and folder names (`v6`, `gridtrans`, `fullsel`, `dp_asap`, `beta16-new`, ...) are
explained in the glossary, `INDEX.md` Section 8.

**[INDEX.md](INDEX.md)** explains every file and folder, and how to:

- run the tests;
- run an existing benchmark circuit through the pipeline;
- reproduce the paper's results, figures and appendix table;
- run your own circuit.

## Quick start

```
pip install -r requirements.txt                 # Python 3.13; exact package versions
python -B -m pytest -p no:cacheprovider -q      # 884 passed, 1 skipped
python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_fullsel.py adder_n10 --version=mycheck
```

The last command runs the full pipeline on one small benchmark circuit and writes a report to
`final-report/mycheck/reductions/small-gridtrans/`. Compare it with the shipped report in
`final-report/v6/reductions/small-gridtrans/`.

## Which code produces which part of the paper

Every result in the paper is produced in two steps: a **pipeline run** writes per-circuit data into
`final-report/`, and a **figure or table script** reads that data. The shipped `final-report/` already holds
the paper's data, so the figures and tables can be redrawn without re-running the pipeline. Figure and table
numbers below are those of the current draft; the LaTeX label is given in brackets because numbers can shift.

### Pipeline runs: the data

| Paper section | Command (the batch runner) | What each run calls | Data written |
|---|---|---|---|
| III.B Depth, III.C Space, App. C, Table VI (Delta_depth, Delta_space) | `bash notebooks/run_v6_reductions_small_gridtrans.sh` (also `_medium_gridtrans`, `_large_gridtrans`, `run_v6_reductions_ftcircuitbench.sh`) | `python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_fullsel.py <circuit> --version=v6` (medium: `..._demo_medium_fullsel.py`, large: `..._demo_large_fullsel.py`, FTCircuitBench: `make_qldpc_pipeline_dp_asap_ftcircuitbench_demo_fullsel.py`) | `final-report/v6/reductions/<set>/*.html` |
| III.D Factory regime and space-makespan trade-off, App. C sweeps | `bash notebooks/run_v6_fp_heatmap_gridtrans.sh` | `python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_fp_heatmap_fullsel.py <circuit> --tier=<tier> --version=v6` for `sat_n11` (small), `qram_n20` (medium), `multiplier_n45` (large) | `final-report/v6/F-p-heatmap/<circuit>_sweep1d.json`, `_sweep2d.json`, report |
| III.E Routing (numbers in the text), Table VI (Delta S, Delta T) | `python -X utf8 -B notebooks/run_routing_v2_qasmbench_small_gridtrans.py` (also `_medium_`, `_large_`, `run_routing_v2_parallel_ftcircuitbench_gridtrans.py`) | `python -X utf8 -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing_v2_parallel.py <circuit> --tier=<tier> --version=v6-beta16-new --subdir=routing-v2-gridtrans` | `final-report/routing-v2-gridtrans-v6-beta16-new/<tier>/routing_<circuit>.json`, `summary_*.csv` |
| III.E Routing maps, App. D | no runner; one run per circuit | `python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing.py <circuit> --tier=<tier> --subdir=routing-new-obj` for `sat_n11` (small), `qram_n20` (medium), `multiplier_n45` (large); the output folder name records `--subdir=routing-new-obj` and the default `--version=v5` | `final-report/routing-new-obj-v5/routing_<circuit>.json` |
| III.A Benchmarks, Table VI (qubits, T-count, total ops) | Stage 0 scripts (see the command reference below) | gridsynth transpilation and lowering | `benchmarks/.../clifford-t-pbc-gridtrans/` |

The batch runners write with `--version=v6`, over the shipped data. To reproduce a result without replacing it,
run the generator for that circuit with a new tag (`--version=mycheck`) and compare the two reports.

### Figures

| Figure (label) | Drawn by | File (in `figures/`) |
|---|---|---|
| 1 Compiler pipeline (`fig:pipeline`), 2 PPR notation (`fig:ppr_identity`), 7 Generator recombination (`fig:clique_reduce`), 8 DAG example (`fig:dag`) | drawn by hand, not by code | |
| 3 Small-tier depth and space (`fig:small_tier`) | `python -X utf8 -B notebooks/plot_small_depth_space_v6.py --write` | `small_gridtrans_v6_depth_space.pdf` |
| 4 Factory sweep, `qram_n20` (`fig:sweep1d`) | `python -X utf8 -B notebooks/plot_sweep1d_figures_v6.py` | `qram_n20_sweep_pareto_col_v6.pdf` |
| 5 Factory heatmap, `qram_n20` (`fig:heatmap2d`) | `python -X utf8 -B notebooks/plot_heatmap_print_v6.py` | `qram_n20_heatmap_col_v6.pdf` |
| 6 Routing map, `qram_n20` (`fig:routing_medium`) | `python -X utf8 -B notebooks/replot_routing_print.py figures` | `routing_qram_n20.pdf` |
| 9, 10, 11 Depth reduction: medium, large, FTCircuitBench (`fig:depth_reduction_medium`, `_large`, `_ftcb`) | `python -X utf8 -B notebooks/build_master_report_medium_gridtrans_v6.py` (also `_large_gridtrans_v6.py`, `build_master_report_ftcircuitbench_v6.py`) | `<set>_v6_depth_reduction.pdf` |
| 12 Space reduction, small (`fig:space_reduction_small`) | `python -X utf8 -B notebooks/build_master_report_small_gridtrans_v6_nosimon.py` (run after `build_master_report_small_gridtrans_v6.py`, which writes a 23-circuit file of the same name) | `small_gridtrans_v6_space_reduction.pdf` |
| 13, 14, 15 Space reduction: medium, large, FTCircuitBench (`fig:space_reduction_medium`, `_large`, `_ftcb`) | the same three `build_master_report_*` scripts as Figs. 9-11 | `<set>_v6_space_reduction.pdf` |
| 16, 17 Factory sweep, `sat_n11` and `multiplier_n45` (`fig:sweep_app_sat`, `fig:sweep_app_mult`) | `python -X utf8 -B notebooks/plot_sweep1d_figures_v6.py` | `sat_n11_sweep_pareto_v6.pdf`, `multiplier_n45_sweep_pareto_v6.pdf` |
| 18 Factory heatmaps, `sat_n11` and `multiplier_n45` (`fig:heatmap2d_app`) | `python -X utf8 -B notebooks/plot_heatmap_print_v6.py` | `sat_n11_heatmap_v6.pdf`, `multiplier_n45_heatmap_v6.pdf` |
| 19, 20 Routing maps, `sat_n11` and `multiplier_n45` (`fig:routing_small`, `fig:routing_large`) | `python -X utf8 -B notebooks/replot_routing_print.py figures` | `routing_sat_n11.pdf`, `routing_multiplier_n45.pdf` |

### Tables

| Table (label) | Source |
|---|---|
| I Compiler stages (`tab:pipeline`), III Evaluated methods (`tab:methods`) | descriptive; the steps are the modules listed in `INDEX.md`, Section 3.1 |
| II Clique-tier examples, columns t and T (`tab:clique_tier_examples`) | `surgery_tiers.classify_clique_tier` and `estimate_clique_surgery_cost` on the four two-member cliques, data qubits only |
| IV First-pass PPR decompositions (`tab:ppr_expand`) | the gate expansions in `first_pass_ppr.py` |
| V Deterministic canonicalization seeds (`tab:seeds`) | `_make_deterministic_seed_configs` in `qldpc_slack_optimization.py` (the 8 random seeds: `_make_random_seed_configs`) |
| VI Benchmark circuits and results (`tab:qasmbench_circuits`) | `python -X utf8 -B paper/make_table_e.py` prints every row; `--check <E_circuit_table.tex>` compares with the paper (all 75 rows identical) |

### Numbers quoted in the text

The per-set averages and ranges in Section III are computed from the shipped data, field by field:

| Claim | Data | Field |
|---|---|---|
| Mean depth reduction 30, 48, 70 and 60%; per-circuit values (e.g. 86.1% `ising_n10`, 99.7% `swap_test_n361`) | `final-report/v6/reductions/<set>/*.html` | line `Depth reduction (F,p-independent): X%` (small tier without `simon_n6`) |
| Space reduction 19 to 25% at (F,p,d) = (10,100,8); 1 to 3% at (p,d) = (50,16); four vs ten factories, 1 to 4 points | same reports | rows of the `F  p  d  space_reduc%  makespan` table |
| Choice among Kahn schedules: up to 31% (QASMBench), at most 6% (FTCircuitBench) | same reports | table `Schedule selection per regime` |
| Typical clique size (III.A): about 2 and 7; 4.2, 5.1, 19 for the sweep circuits | same reports | `Simplified T-PPRs` divided by the best-Kahn clique count of the depth line |
| Sweeps: about 3% at p = 20; 36 to 49% at F = 1; makespans | `final-report/v6/F-p-heatmap/<circuit>_sweep2d.json` | `sp_reduc_pct`, `makespan`, per (F, p) point |
| Routing: +6 to 24% space; 10 to 17% shorter makespan (small, medium) | `final-report/routing-v2-gridtrans-v6-beta16-new/<tier>/summary_*.csv` | mean of `dS_pct` and `dT_pct` per set |

## Command-line reference

Run from the repository root. Always give the circuit name and a new `<tag>`: without them, the generators
fall back to defaults that write into the paper's result folders (`v6`, `v6-beta16-new`, `v5`), and misspelled
options are ignored without a warning. Only the five reduction and sweep generators refuse `v3`, `v4` and `v5`;
the routing generators accept any tag. Details: `INDEX.md`, Section 5.2.

```
# Stage 0: benchmark preparation (scripts/)
python -B scripts/fetch_qasmbench_small_size.py               # also _medium_size, _large_size; clones the latest QASMBench
python -B scripts/fetch_ftcircuitbench.py [--family NAME|all] [--list]
python -B scripts/repair_square_root_n18.py
python -B scripts/transpile_to_grid_trans.py --tier small|medium|large|all [--delta 0.1] [--mode worst_case] [--seed-transpiler 42] [--no-verify]
python -B scripts/make_pbc_compatible_grid_trans.py --tier small|medium|large|all
python -B scripts/transpile_ftcircuitbench_to_grid_trans.py [--family hamiltonians_5trotter|all] [--no-stage4] [--no-verify]
python -B scripts/verify_grid_trans_pipeline.py [--tier small|medium|large|all]

# Pipeline, one circuit (notebooks/)
python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_fullsel.py <circuit> --version=<tag>          # small tier
python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_medium_fullsel.py <circuit> --version=<tag>   # medium tier
python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_large_fullsel.py <circuit> --version=<tag>    # large tier
python -B notebooks/make_qldpc_pipeline_dp_asap_ftcircuitbench_demo_fullsel.py <circuit> --version=<tag>    # FTCircuitBench
python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_fp_heatmap_fullsel.py <circuit> --tier=small|medium|large --version=<tag>
python -X utf8 -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing_v2_parallel.py <circuit> --tier=small|medium|large|ftcircuitbench --version=<tag> --subdir=routing-v2-gridtrans
python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing.py <circuit> --tier=small|medium|large [--version=<tag>] [--subdir=<name>]

# Pipeline, whole sets as in the paper (write with --version=v6)
bash notebooks/run_v6_reductions_small_gridtrans.sh            # also _medium_gridtrans, _large_gridtrans, run_v6_reductions_ftcircuitbench.sh
bash notebooks/run_v6_fp_heatmap_gridtrans.sh
python -X utf8 -B notebooks/run_routing_v2_qasmbench_small_gridtrans.py [--list | --summary | --skip-done]   # also _medium_, _large_, run_routing_v2_parallel_ftcircuitbench_gridtrans.py

# Figures and tables from final-report/ (no pipeline re-run)
python -X utf8 -B notebooks/build_master_report_small_gridtrans_v6.py          # also _small_gridtrans_v6_nosimon, _medium_gridtrans_v6, _large_gridtrans_v6, build_master_report_ftcircuitbench_v6.py
python -X utf8 -B notebooks/plot_small_depth_space_v6.py --write                # or: <preview.png>
python -X utf8 -B notebooks/plot_sweep1d_figures_v6.py
python -X utf8 -B notebooks/plot_heatmap_print_v6.py [out_dir]
python -X utf8 -B notebooks/plot_pareto_figures_v6.py                           # not used in the paper
python -X utf8 -B notebooks/replot_routing_print.py [out_dir] [--full-grid] [--circuits=a,b] [--single-p=P]
python -X utf8 -B paper/make_table_e.py [--check <E_circuit_table.tex>]

# Tests
python -B -m pytest -p no:cacheprovider -q
```

`INDEX.md` describes every file in detail, including how to run a new circuit.

## What is inside

| Folder | Contents |
|---|---|
| repository root, `visualization/`, `scripts/` | the compiler and its routing-aware variant |
| `examples/` | four executed notebooks that walk through the whole compiler cell by cell (one circuit per benchmark set), as produced by the paper's runs; see `examples/README.md` |
| `notebooks/` | Python scripts, not notebooks: generators that run the pipeline, the batch runners used for the paper, figure scripts. Each run writes its executed notebook to `notebooks-<tag>/`; the paper runs' notebooks are not included (their HTML exports are in `final-report/`). |
| `scripts/`, `src/qasmbench_tools/` | fetching and transpiling the benchmark circuits (gridsynth) |
| `benchmarks/` | QASMBench and FTCircuitBench circuits at every preparation stage |
| `final-report/` | the paper's results, one report per circuit |
| `paper/` | rebuilds the paper's appendix circuit table |
| `tests/` | unit tests |

## Benchmark circuits

The circuits come from [QASMBench](https://github.com/pnnl/QASMBench) (Battelle Memorial Institute; its license
and notice are in `benchmarks/qasmbench/`) and [FTCircuitBench](https://github.com/pnnl/FTCircuitBench)
(Battelle Memorial Institute, BSD-2-Clause; its license is in `benchmarks/ftcircuitbench/`). The 36 raw
FTCircuitBench circuits were downloaded from its development mirror, AdrianHarkness/FTCircuitBench, and are
byte-identical to the files in pnnl/FTCircuitBench (branch `main`, commit `116df00`). Both sets were transpiled with this repository's own scripts; see `INDEX.md`, Section 3.7.

## License

Copyright © 2026 IonQ, Inc. Licensed under the Apache License, Version 2.0; see `LICENSE`. The benchmark
circuits in `benchmarks/` keep their own licenses (QASMBench and FTCircuitBench; see above).

## Citation

Work based on this code should cite the paper above,
[arXiv:2612.14103](https://arxiv.org/abs/2612.14103):

```bibtex
@misc{anand2026logicalcompilerpaulibasedcomputation,
      title={Logical Compiler for Pauli-based Computation with QLDPC Codes},
      author={Pratyush Anand and Dhruv Devulapalli and Brendan Pankovich and Dirk R. Englund and Johannes Borregaard},
      year={2026},
      eprint={2612.14103},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2612.14103},
}
```

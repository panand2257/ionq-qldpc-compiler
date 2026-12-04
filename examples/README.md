# Example notebooks

Four executed notebooks that walk through the whole compiler, cell by cell, for one circuit of each benchmark set.
They are the notebooks the paper's runs produced (one per circuit, written and executed by the generator scripts in
`notebooks/`), with their outputs; GitHub shows them with all outputs and figures. Two lines were changed in each
so that they run from this repository: `ROOT` now finds the repository folder by itself, and the benchmark circuits
are read from `ROOT` (`PROVENANCE.txt`, last section). Re-running them reproduces every output exactly, apart from
run times.

| Notebook | Set | Circuit | Qubits / gates | T-like PPRs | Depth reduction | Space reduction at (F, p, d) = (10, 100, 8) |
|---|---|---|---|---|---|---|
| `qldpc_pipeline_dp_asap_gridtrans_demo_toffoli_n3.ipynb` | QASMBench small | `toffoli_n3` | 3 / 18 | 7 | 0% (1 clique) | 5.5% |
| `qldpc_pipeline_dp_asap_gridtrans_demo_medium_qram_n20.ipynb` | QASMBench medium | `qram_n20` | 20 / 296 | 128 | 50.0% (10 → 5 cliques) | 22.3% |
| `qldpc_pipeline_dp_asap_gridtrans_demo_large_multiplier_n45.ipynb` | QASMBench large | `multiplier_n45` | 45 / 4796 | 2124 | 3.8% (130 → 125) | 28.0% |
| `qldpc_pipeline_dp_asap_ftcircuitbench_ising_1d_9q.ipynb` | FTCircuitBench | `ising_1d_9q` | 9 / 7605 | 2880 | 41.8% (2795 → 1627) | 31.1% |

`toffoli_n3` is the smallest example: every stage is easy to follow, but its seven T-like rotations fit in one
clique, so there is no schedule to choose. `qram_n20` (the circuit used for the paper's factory and routing figures)
shows the choice among minimum-depth (Kahn) schedules. `multiplier_n45` and `ising_1d_9q` show the same steps on
large circuits.

## What each notebook does

Every notebook has the same sections:

| Section | Step |
|---|---|
| 0. Setup | imports the compiler modules from the repository root |
| 1. User Input | the circuit (`BENCHMARK_CIRCUIT_NAME`) and every setting of the run |
| 2. Input Circuit | the Clifford+T circuit (drawn for the small tier) |
| 3. First Pass | gates → Pauli product rotations (PPRs) |
| 4. Policy A | every Clifford moved to the end with a streaming Clifford frame; T-like PPRs + Clifford tail |
| 5. M0 Critical-Path DP | the anticommutation DAG, the critical-path depth `M0` and ASAP slots; the greedy baseline |
| 5b. Kahn Candidate Schedules | `K` minimum-depth schedules, each simplified (`T·T = S`, `T·T† = I`) and grouped into cliques |
| 15. F × p Regime Grid | for every (F, p, d): batching under the magic-state supply, surgery tiers, slack-aware canonicalization (17 seeds), and the lowest-space schedule; depth and space reduction, makespan, plots |

`INDEX.md` Section 1 maps each step to its module. The settings are the paper's (`K = 10` schedules for small and
medium, `K = 5` for large and FTCircuitBench).

## Running them

Install the requirements (`pip install -r requirements.txt`, repository root), then open a notebook with JupyterLab
(`pip install jupyterlab`, which `requirements.txt` does not include) or VS Code and run all cells. The notebook finds
the repository by looking for `PROVENANCE.txt` in its own folder and the folders above it, so open it from inside the
repository. The notebooks write no files.

Without a browser, executing into another folder so that the shipped outputs stay as they are:

```
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir my_runs examples/qldpc_pipeline_dp_asap_gridtrans_demo_toffoli_n3.ipynb
```

Each notebook takes a few minutes on a laptop (`multiplier_n45`: about 2.5 minutes). Section 15 spreads its work
over several processes, so run one notebook at a time: four at once exhausted a laptop's memory and stopped one of
them.

`REDUCED_SWEEP = True` (Section 1) skips the per-PPR listings and layer diagrams of Sections 3 and 4, as in the paper
runs; set it to `False` to see them (display only, the results do not change). To run another circuit of the same
set, change `BENCHMARK_CIRCUIT_NAME`; to produce such a notebook for any circuit, use the generator of its set
(`INDEX.md` Section 5.2), which writes the executed notebook to `notebooks-<tag>/`.

If execution stops with "Kernel didn't respond in 60 seconds", see `INDEX.md` Section 7.

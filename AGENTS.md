# AGENTS.md

Instructions for AI coding agents working in this repository. People should start with `README.md`. The
file-by-file map is `INDEX.md`; read the section you need there instead of guessing.

## What this is

A fault-tolerant compiler for QLDPC code surgery under a magic-state supply, together with the exact code,
benchmark inputs and results behind the paper *Magic-State-Aware and QLDPC Code Surgery-Aware Fault-Tolerant
Quantum Compiler* (2026). Proprietary and confidential, © 2026 IonQ, Inc.

Pipeline: Clifford+T circuit → Pauli product rotations (PPRs) → every Clifford moved to the end → minimum-depth
schedules → cliques batched under the magic-state supply → slack-aware canonicalization → one report per circuit.
Which module does which stage: `INDEX.md` Sections 1 and 3.1. Names such as `v6`, `gridtrans`, `fullsel`,
`beta16-new`: `INDEX.md` Section 8. A worked, cell-by-cell run of the whole pipeline: `examples/` (executed notebooks).

## Hard rules

1. **Do not edit the copied code.** `PROVENANCE.txt` records the SHA-256 of every code file: 74 are byte-identical
   to the versions that produced the paper, 31 carry only the changes recorded there (`INDEX.md` Section 6). Put
   new behaviour in new files. If a change to a listed file seems necessary, ask the user first.
2. **Do not overwrite the paper's results.** `final-report/v6/`, `final-report/routing-v2-gridtrans-v6-beta16-new/`
   and `final-report/routing-new-obj-v5/` are the paper's data. Always run a generator with a circuit name and a
   new tag (`--version=<tag>`): without them the generators write into those folders, and misspelled options are
   ignored without a warning. The batch runners (`notebooks/run_*`) write with `--version=v6` and overwrite the
   shipped results; run them only when asked (undo with `git restore final-report`).
3. **Do not change `benchmarks/`.** The Stage 0 scripts reproduce every input file byte for byte.
4. **Never publish anything from this repository** (no public repositories, gists, pastes or uploads).

## Setup and checks

Python 3.13 (the runs used 3.13.13). Run every command from the repository root.

```
pip install -r requirements.txt
python -B -m pytest -p no:cacheprovider -q        # expected: 884 passed, 1 skipped
```

Provenance of code, inputs and results (expected: `all match` three times; works in bash and PowerShell):

```
python -c "import hashlib;[print(f, 'mismatch: '+str(b) if (b:=[p for h,p,*_ in (l.split() for l in open(f,encoding='utf-8') if l.strip() and not l.startswith('#')) if hashlib.sha256(open(p,'rb').read()).hexdigest()!=h]) else 'all match') for f in ('PROVENANCE.txt','benchmarks/DATA_PROVENANCE.txt','final-report/RESULTS_PROVENANCE.txt')]"
```

One circuit end to end (small tier, seconds to minutes):

```
python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_fullsel.py adder_n10 --version=agentcheck
```

The report in `final-report/agentcheck/reductions/small-gridtrans/` must match the shipped one in
`final-report/v6/reductions/small-gridtrans/` except for the "Wall time" and "DP wall time" lines. Each set has its
own generator (`INDEX.md` Section 5.2); adding a new circuit: `INDEX.md` Section 5.5. All commands, figures and
tables: `README.md`, "Command-line reference".

## Conventions that are easy to get wrong

- **Pauli labels:** character `j` acts on qubit `j`. Qiskit labels are reversed; the reversal happens only in
  `first_pass_ppr.logical_to_qiskit_label`, when gates are built. Do not reverse labels anywhere else.
- **Angles:** `PPR.qiskit_angle` is Qiskit's angle, twice the paper's `θ` in `P_θ = exp(-iθP)`: T is `π/4`, S is
  `π/2`, a Pauli rotation is `π`. A negated axis is stored as a negated angle; global phase is dropped.
- **Dependencies** come only from anticommutation: edge `i → j` iff `i < j` and the two PPRs anticommute.
  Commuting PPRs may share a scheduling slot.
- **Surgery tiers** and the `t`, `T` counts in the code use every qubit of a clique, data and ancilla
  (`surgery_tiers.classify_clique_tier`). The paper's Table II counts data qubits only.
- **Makespan** in the HTML reports is before canonicalization; in the factory-sweep JSON (`*_sweep2d.json`) it
  is after canonicalization (`post_canon_makespan`).
- **Depth:** the reported depth reduction is relative to the greedy baseline (`greedy_parallel_slots`); `M0` is
  the critical-path depth. Say which quantity you report.

## Known pitfalls

- OR-Tools must be installed: `clique_shuffler` imports `cp_sat_scheduler`, which imports `ortools`, although the
  CP-SAT solver is never run.
- A generator exits with status 0 even when its HTML export fails; check that the report file exists.
- `notebooks/` holds Python scripts, not notebooks. Executed notebooks go to `notebooks-<tag>/`, and new runs to
  `final-report/<tag>/`; git ignores both.
- `jupyter nbconvert` failing with "Kernel didn't respond in 60 seconds" is a machine setting, not the code
  (`INDEX.md` Section 7).
- A Matplotlib test can fail intermittently on the Tk backend; run the tests with `MPLBACKEND=Agg` if it does.
- Windows: use `python -X utf8` for the figure scripts and routing runners; the `.sh` runners need bash (for
  example Git Bash); clone with `git -c core.longpaths=true clone ...`. Line endings are pinned by
  `.gitattributes` (`* -text`); do not renormalize them, it would change the recorded hashes.

## Lean proofs (`lean/`)

`lean/` proves the mathematics the compiler relies on: Pauli algebra and the Clifford frame, the rewrite rules
and Policy A, scheduling (`M0`, Kahn, greedy, simplification), generator recombination, canonicalization, surgery
tiers and the Clifford depth budget. `lean/README.md` explains every result. Each `lean/QLDPC/**/*.lean` header
names the Python functions it models: if you change what such a function does
(`grep -rn <function_name> lean/QLDPC`), the proof no longer describes the code, so update the Lean model or tell
the user.

```
cd lean
lake exe cache get          # prebuilt Mathlib, several GB, into lean/.lake/ (ignored by git)
lake build                  # must finish without errors
lake env lean Audit.lean    # every theorem may use only propext, Classical.choice, Quot.sound
```

Never add `sorry`, `axiom` or `native_decide`.

## Before you finish

- The tests pass (884 passed, 1 skipped) and the provenance check prints `all match` three times.
- Nothing new or changed in the paper's result folders; your runs use your own tag.
- If you changed `lean/`: `lake build` succeeds and `Audit.lean` shows only the three standard axioms.
- Tell the user which files you changed and which checks you ran.

# Lean 4 verification of the compiler's mathematics

This folder is a Lean 4 project (`QLDPC`, using Mathlib) that states and proves the mathematical facts the
compiler relies on. Lean cannot check the Python code directly; each file models the mathematics of named
Python functions and paper claims, so that the correctness of those rules no longer rests on tests alone.

It is new code, written for this repository; it does not change any copied file.

## Status

A theorem is "proven" only when Lean accepts it with no `sorry` (Lean's marker for a missing proof).

| Item | File | Covers | Status |
|---|---|---|---|
| 7 | `QLDPC/Timing/Budget.lean` | Clifford depth budget, sub-batch count, equal-budget regimes | not started |
| 6 | `QLDPC/Surgery/Tiers.lean` | Definition 1 (tiers 0-3), classifier = lowest satisfied tier, tier table | not started |
| 1 | `QLDPC/Pauli/Basic.lean` | binary symplectic Paulis with phases, product, commutation | not started |
| 1 | `QLDPC/Pauli/Clifford.lean` | conjugation by H, S, CNOT, quarter-turns; column-update rules; Clifford frame | not started |
| 3 | `QLDPC/Schedule/Reorder.lean` | reordering that respects anticommutation preserves the product | not started |
| 3 | `QLDPC/Schedule/CriticalPath.lean` | M0 = longest anticommuting chain = minimum depth; Kahn schedules reach M0; greedy >= M0 | not started |
| 3 | `QLDPC/Schedule/Simplify.lean` | within-slot `T.T = S`, `T.T^dagger = I` | not started |
| 4 | `QLDPC/Surgery/Recombination.lean` | row operations preserve the joint measurement | not started |
| 5 | `QLDPC/Surgery/Canonicalization.lean` | canonicalization keeps the clique commuting; final single-Z form | not started |
| 2 | `QLDPC/Rotation/Rewrite.lean` | Clifford quarter-turn past a rotation (Rules 1.1-2.2) | not started |
| 2 | `QLDPC/Rotation/PolicyA.lean` | moving every Clifford to the end preserves the circuit | not started |

Each file's header names the Python functions it models and the paper claim it supports.

## Building

Requires `elan` (the Lean version manager); the Lean version is pinned in `lean-toolchain` (v4.36.0) and
Mathlib in `lakefile.toml` (release `v4.36.0`, exact commit in `lake-manifest.json`).

```
cd lean
lake exe cache get     # download Mathlib's prebuilt files (several GB, into lean/.lake/, not tracked by git)
lake build
```

On Windows, if a path-length error appears, enable long paths for git (`git config --global core.longpaths true`).

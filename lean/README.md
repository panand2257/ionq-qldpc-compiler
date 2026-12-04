# Lean 4 verification of the compiler's mathematics

This folder is a Lean 4 project (`QLDPC`, using Mathlib) that states and proves the mathematical facts the
compiler relies on. Lean cannot check the Python code directly; each file models the mathematics of named
Python functions and paper claims, so that the correctness of those rules no longer rests on tests alone.

It is new code, written for this repository; it does not change any copied file.

## Status

A theorem is "proven" only when Lean accepts it with no `sorry` (Lean's marker for a missing proof).

| Item | File | Covers | Status |
|---|---|---|---|
| 7 | `QLDPC/Timing/Budget.lean` | Clifford depth budget, sub-batch count, equal-budget regimes | **proven** (12 theorems) |
| 6 | `QLDPC/Surgery/Tiers.lean` | Definition 1 (tiers 0-3), classifier = lowest satisfied tier, tier table | **proven** (15 theorems) |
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

### What is proven so far

**Item 7, timing** (`budget` = `_tier_depth_budget`; `subBatches` = the slot splitting of `solve_efficient_schedule`):
- the budget is the largest number of Clifford layers whose `C` and `C^dagger` fit in the idle `p - r` cycles of
  the last supply period (`two_d_mul_budget_le`, `lt_two_d_mul_succ_budget`), and at most `p / 2d` (`budget_le`);
- scaling `p` and `d` by any common factor leaves every budget unchanged (`budget_scale`), which is why
  `(p, d) = (50, 8)` and `(100, 16)` give the same budget in every tier (`budget_100_16_eq_50_8`);
- the budgets of tiers 0-3 at `(p, d)` = (50, 8), (100, 8), (100, 16), (50, 16), (20, 8) are
  [2,2,2,1], [5,5,5,4], [2,2,2,1], [1,1,0,1], [0,0,0,0] (`budget_table`);
- the sub-batches split a slot into consecutive pieces of at most `F` rotations, losing or repeating nothing
  (`flatten_subBatches`, `length_le_of_mem_subBatches`), with the fewest possible pieces (`numSubBatches_le`).

Modelling assumption: the tier coefficients `α = 1, 1, 2, 4` are integers, so the Python `round(α d)` is exact.

**Item 6, tiers** (`classify` = `classify_clique_tier`, over data and ancilla qubits alike):
- the Python counting checks `max_load <= 1` and `max_diversity <= 1` are exactly the tier-0 and tier-1 criteria
  (`disjoint_iff_load_le_one`, `sameOnOverlap_iff_diversity_le_one`);
- every tier criterion implies pairwise commutation, tier 0 implies regularity and tier 1
  (`Disjoint.regular`, `Regular.commuting`, `SameOnOverlap.commuting`, `Disjoint.sameOnOverlap`);
- the classifier returns the lowest tier whose criterion holds (`classify_eq_invalid_iff` ... `classify_eq_t3_iff`);
- the paper's two-member examples land in tiers 0-3 with `(t, T)` = (2,2), (2,3), (2,4), (2,4), counting data
  qubits only (`tier_table`, `tier_table_t_T`), and a tier-1 clique need not be regular (`exTier1_not_regular`).

### Checking the proofs

`lake build` checks every proof. `lake env lean Audit.lean` prints the axioms each theorem relies on: a proven
theorem uses only Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`); `sorryAx` would mark a
missing proof.

## Building

Requires `elan` (the Lean version manager); the Lean version is pinned in `lean-toolchain` (v4.36.0) and
Mathlib in `lakefile.toml` (release `v4.36.0`, exact commit in `lake-manifest.json`).

```
cd lean
lake exe cache get     # download Mathlib's prebuilt files (several GB, into lean/.lake/, not tracked by git)
lake build
```

On Windows, if a path-length error appears, enable long paths for git (`git config --global core.longpaths true`).

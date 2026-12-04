# Lean 4 verification of the compiler's mathematics

This folder is a Lean 4 project (`QLDPC`, using Mathlib) that states and proves the mathematical facts the
compiler relies on. Lean cannot check the Python code directly; each file models the mathematics of named
Python functions and paper claims, so that the correctness of those rules no longer rests on tests alone.

It is new code, written for this repository; it does not change any copied file.

## Status

A theorem is "proven" only when Lean accepts it with no `sorry` (Lean's marker for a missing proof).
All eleven files are proven: 237 public theorems, none using `sorry`, and every audited theorem relies only on
Lean's standard axioms (`Audit.lean`, 134 checks).

| Item | File | Covers | Status |
|---|---|---|---|
| 7 | `QLDPC/Timing/Budget.lean` | Clifford depth budget, sub-batch count, equal-budget regimes | **proven** (12 theorems) |
| 6 | `QLDPC/Surgery/Tiers.lean` | Definition 1 (tiers 0-3), classifier = lowest satisfied tier, tier table | **proven** (15 theorems) |
| 1 | `QLDPC/Pauli/Basic.lean` | Pauli words with phases: product, commutation, symplectic form | **proven** (9 theorems) |
| 1 | `QLDPC/Pauli/Clifford.lean` | rotations and quarter-turns; Clifford frame (`conjugate_pauli`, `absorb`); S, H, CNOT column rules | **proven** (63 theorems) |
| 3 | `QLDPC/Schedule/Reorder.lean` | reordering that respects anticommutation preserves the product | **proven** (11 theorems) |
| 3 | `QLDPC/Schedule/CriticalPath.lean` | M0 = longest anticommuting chain = minimum depth; Kahn schedules reach M0; greedy >= M0 | **proven** (34 theorems) |
| 3 | `QLDPC/Schedule/Simplify.lean` | within-slot `T.T = S`, `T.T^dagger = I` | **proven** (9 theorems) |
| 4 | `QLDPC/Surgery/Recombination.lean` | `thm:recomb`, `cor:rowops`: row operations preserve the joint measurement | **proven** (36 theorems) |
| 5 | `QLDPC/Surgery/Canonicalization.lean` | canonicalization keeps the clique commuting; final single-Z form (`eq:canon_goal`) | **proven** (29 theorems) |
| 2 | `QLDPC/Rotation/Rewrite.lean` | Clifford quarter-turn past a rotation (Rules 1.1-2.2) | **proven** (10 theorems) |
| 2 | `QLDPC/Rotation/PolicyA.lean` | moving every Clifford to the end preserves the circuit | **proven** (9 theorems) |

Each file's header names the Python functions it models and the paper claim it supports.

### What is proven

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

**Item 1, Pauli algebra** (checked against the actual Pauli matrices and their tensor products, for any number of
qubits):
- the single-qubit table `_LOCAL_MULTIPLICATION` is exactly matrix multiplication, phase included (`σ_mul`), so
  `multiply_paulis` is correct for whole words (`toMatrix_mul`), and the bit formula of `_multiply_phase` gives the
  same phase (`multiplyPhase_eq`);
- `pauli_commutation_parity` decides commutation: `P Q = (-1)^parity Q P` (`toMatrix_comm`), and the parity equals
  the binary symplectic form used by canonicalization and the tier code (`parity_eq_symplectic`).

**Item 1, Clifford frame** (`rot P θ` = `exp(-iθP)`, so `qiskit_angle = 2θ`):
- rotations about one axis add their angles (`rot_mul_rot`); conjugating a Pauli `Q` by a rotation about `P` leaves
  it unchanged if they commute, and gives `cos 2θ Q + i sin 2θ P Q` if they anticommute
  (`rot_conj_of_commute`, `rot_conj_of_anticommute`): `+i P Q` / `-i P Q` for a `±π/2` quarter-turn, which is the
  `base_phase = 1 / 3` of `absorb` (`qt_conj_of_anticommute`), and `-Q` for a Pauli rotation
  (`pauli_conj_of_anticommute`);
- `conjugate_pauli` returns exactly the frame image of `P`, phase included (`conjugatePauli_spec`), and both
  branches of `absorb` update the tableau correctly (`absorb_spec`, `absorbPauli_spec`). Together: after absorbing
  Clifford rotations `R_1, ..., R_k` (circuit order), `conjugate_pauli(P)` returns `C⁻¹ P C` with `C = R_k ⋯ R_1`
  (`frame_after`), which is the axis a later rotation takes when the Cliffords are moved to the end;
- on the bits, conjugating by a quarter-turn about `A` adds `A` exactly when the two anticommute
  (`absorbRow_bits`); the column updates `apply_S_column`, `apply_H_column`, `apply_CNOT_column` are the bit actions
  of the quarter-turn products `Z_q`, `Z_q X_q Z_q` and `C(Z_c, X_t)` (`sColumn_eq`, `hColumn_eq`, `cnotColumn_eq`),
  and the S and H matrices act on the letters in the same way (`S_conj`, `H_conj`, `sLetter_bits`, `hLetter_bits`).

**Item 3, scheduling** (rotations `0, ..., N-1` in sequence order; a DAG edge `i → j` when `i < j` and they
anticommute):
- any rearrangement that keeps every anticommuting pair in its original order has the same product
  (`prod_eq_of_respects`); so a valid slot assignment (the check in `validate_min_depth_schedule`), executed slot by
  slot, is the same circuit (`schedule_prod`, `pauli_schedule_prod`), the rotations inside one slot commute, and
  their order inside the slot does not matter (`slot_pairwise_commute`, `slot_perm_prod`);
- `dp` of `compute_asap_slots` is the length of the longest anticommuting chain ending at each rotation, so `M0` is
  the longest chain (`chain_dp`, `Chain.le_dp`, `M0_eq_longest_chain`); every valid schedule places each rotation
  no earlier than its ASAP slot and uses at least `M0` slots (`dp_le_of_valid`, `M0_le_of_valid`); the ASAP
  schedule is valid and fills exactly slots `0, ..., M0-1` (`asap_valid`, `asap_lt_M0`, `asap_slot_nonempty`);
- the ALAP windows of `compute_asap_alap_windows` are non-empty and ordered along every edge (`asap_le_alap`,
  `alap_lt_M0`, `alap_lt_of_anti`); every schedule of `_deterministic_greedy_kahn_schedule` places every rotation,
  is valid, stays in its window and uses exactly `M0` slots (`kahn_placed`, `kahnA_valid`, `kahnA_window`,
  `kahnA_makespan`). This is proven for every choice of optional rotations, hence for every `alpha` and
  tie-breaking ("every Kahn candidate attains M0");
- `greedy_parallel_slots` is valid, so it never uses fewer than `M0` slots (`greedy_valid`, `M0_le_greedy`);
- in `simplify_asap_slots`, per axis at most one T-like rotation survives and every rotation is cancelled, merged
  or surviving (`simplifyAxis_survivor`, `simplifyAxis_count`); the slot's product equals, axis by axis, the
  surviving T-like rotation times the merged `S` / `S^dagger` quarter-turns (`axis_prod`, `slot_simplify`).

**Item 4, generator recombination** (paper appendix):
- `thm:recomb` (`recomb`): for pairwise commuting `M_i` with `M_i² = 1` in any ring, in particular commuting Pauli
  matrices, and any invertible `A` over `F₂`, recombining the generators by `A` and the outcome bits by `A` leaves
  the joint projector unchanged. The proof follows the paper (expansion over subsets, regrouping, reindexing by
  `x ↦ Aᵀx`), first in a commutative ring (`recomb_comm`, `joint_expand`) and then transferred through the
  commutative subring generated by the `M_i`;
- `cor:rowops` (`rowops`, `recombWord_bits`, `recombWord_sign`): for commuting Pauli words, each recombined
  generator is `(-1)^{b_i} Q_i`, where `Q_i` is the word whose bits are row `i` of `A H`, so measuring the `Q_i`
  with outcome bits `A m + b` is the same joint measurement;
- `row_add` and `row_swap` act on `H` and on the row map `R` as left multiplication by self-inverse matrices
  (`rowAdd_eq`, `rowSwap_eq`, `addMat_mul_self`, `swapMat_mul_self`), so `H = R H₀` is maintained with `R`
  invertible and `outcome_map = R⁻¹` exists (`rowAdd_track`, `rowSwap_track`, `rowAdd_inv`, `rowSwap_inv`).

**Item 5, canonicalization** (`greedy_canonicalize_ppm_clique` without a depth budget, for every choice of pivot
row, pivot qubit and order of the extra qubits):
- column operations `H`, `S`, `CNOT` preserve the symplectic form, and row additions keep the rows commuting
  (`symp_transvect`, `symp_hColumn`, `symp_sColumn`, `symp_cnotColumn`, `rowClear_commuting`);
- after Steps 3-4 the pivot row is a single `Z` on the pivot qubit plus ancilla `Z`s, so the Step 5 check
  `pivot_row_not_canonical` never fails (`step5`); every other row has `I` or `Z` at the pivot, so the Step 6 branch
  `commutation_invariant_broken` is unreachable for commuting input (`step6`, `x_zero_of_commute`);
- one iteration with its row swap keeps the invariant and adds one canonical row (`pivotStep_spec`,
  `rowSwap_inv'`); after `k` iterations every row is `Z` on its own data qubit plus `Z` entries on ancillas, with
  distinct pivot qubits (`run_canonical`, `eq:canon_goal`). Input condition: commuting rows with no `x` bits on the
  ancillas (true for `P_i ⊗ Z_{a_i}`).

**Item 2, rewrite rules and Policy A** (sequences in circuit order: `[g_1, ..., g_m]` is `g_m ⋯ g_1`):
- the rule behind every rewrite, `R_Q(φ) C = C R_{C⁻¹QC}(φ)` (`rot_mul_conj`); Rules 1.1 and 1.2 for operators
  (`rule11`, `rule12`);
- `commute_clifford_ppr_right` as implemented (axis `P P'`, phase `_phase_for_i_times_sign(sign) +
  multiplication_phase`, angle negated when the phase is `2`) keeps the circuit for every angle `φ`, and the phase is
  always `0` or `2`, so its `AssertionError` cannot fire (`rule1_spec`, `rule1_phase`); chaining Rule 1 innermost
  first, as `commute_clifford_pair_right` and `commute_cliffords_right_step_by_step` do, keeps the circuit
  (`ruleChain_spec`);
- `eq:double_commute` for `C(P₁, P₂)`: Rule 2.1 turns `R_{P'}` into `R_{P'P₂}` and Rule 2.2 turns it into
  `R_{P₁P'}`, with the angle unchanged (`rule21`, `rule22`);
- `run_efficient_policy_a`: the conjugated T-like axes are always Hermitian (phase `0` or `2`, so
  `verify_hermitian` cannot fail; `conjugatePauli_phase`), and `t_output + clifford_tail` is the same circuit as the
  input for every sequence of T-like and Clifford rotations (`policyA_correct`, `policyA_split`).

Modelling notes: the Pauli-rotation branch is modelled at `qiskit_angle = +π` (`-π` gives the same conjugation).
Item 4's signs (`b`) verify the paper; the Python canonicalization works on bits only. Item 5 assumes each
iteration finds a pivot row (the code stops with `no_valid_pivot_row` otherwise, which happens when the data parts
of the rows are linearly dependent) and has no depth budget (the budget is item 7). In Step 6 the code adds the
pivot row to the rows with entry `Z`, one at a time; since the pivot row does not change, this is the simultaneous
update `rowClear`.
In the Kahn model the `in_degree` bookkeeping is represented by its meaning (a rotation is ready when all its
predecessors are placed), and the `alpha` rule by an arbitrary choice among the optional rotations. The DP
recurrences are taken from the code's loops (`dp[j] = max(dp[i] + 1)` over predecessors, starting from 1).
In `simplify_asap_slots` the merged quarter-turns are not in the returned T-like list; they are applied in place
in their slot, which is what `slot_simplify` states.
The docstrings of `conjugate_pauli` ("F · P · F†") and `absorb` ("F → F · R_Q") hold when `F` is read as `C⁻¹`;
the code itself computes `C⁻¹ P C`, as proven above.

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

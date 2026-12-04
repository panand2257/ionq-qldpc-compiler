import Mathlib.Tactic

/-!
# Clifford depth budget and supply timing (item 7)

Definitions follow the Python code line by line:

* `budget` is `qldpc_slack_optimization._tier_depth_budget`: with `r = (α d) mod p`,
  the budget is `(p - r) / (2 d)` (natural-number division) if `r ≠ 0`, and `0` if `r = 0`.
  (`scripts/routing_aware_canon.tier_budget` calls the same function.)
* `alpha` holds the tier time coefficients `α_τ = 1, 1, 2, 4` (`SurgeryCostConfig` defaults);
  the Python code rounds `α d`, which is exact for these integer `α`.
* `subBatches` is the slot splitting in `efficient_scheduler.solve_efficient_schedule`:
  `ceil(t / F)` sub-batches, sub-batch `k` being `xs[k F : min(k F + F, t)]`.

Results:

* `two_d_mul_budget_le`, `lt_two_d_mul_succ_budget`: the budget is the largest number of Clifford layers
  whose `C` and `C^dagger` (one layer = `d` EC cycles each) fit in the idle `p - r` cycles of the last
  supply period;
* `budget_scale`: scaling `p` and `d` by the same factor leaves every budget unchanged; hence
  `budget_100_16_eq_50_8`, the equal-budget regimes of the paper (Section III.C);
* `budget_table`: the budgets of every tier at the paper's regimes;
* `flatten_subBatches`, `length_le_of_mem_subBatches`, `numSubBatches_le`: the sub-batches are a
  partition of the slot into consecutive pieces of at most `F` rotations, and no split uses fewer pieces.

Paper: `eq:budget`; Section II (supply-limited batching); Section III.C and III.D.

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Timing

/-! ## Budget -/

/-- Tier time coefficients `α_τ` for tiers 0 to 3 (defaults of `SurgeryCostConfig`). -/
def alpha : Fin 4 → ℕ := ![1, 1, 2, 4]

/-- `r = (α d) mod p`: the cycles a sub-batch uses in its last supply period. -/
def remainder (a p d : ℕ) : ℕ := (a * d) % p

/-- The Clifford depth budget, as `_tier_depth_budget` computes it. -/
def budget (a p d : ℕ) : ℕ :=
  if remainder a p d = 0 then 0 else (p - remainder a p d) / (2 * d)

/-- `C` and `C^dagger` of `budget` layers (`2 d` cycles per layer pair) fit in the idle `p - r` cycles. -/
theorem two_d_mul_budget_le (a p d : ℕ) :
    2 * d * budget a p d ≤ p - remainder a p d := by
  unfold budget
  split_ifs with h
  · simp
  · exact Nat.mul_div_le (p - remainder a p d) (2 * d)

/-- One more layer would not fit (for `d > 0` and `r ≠ 0`). -/
theorem lt_two_d_mul_succ_budget (a p d : ℕ) (hd : 0 < d) (hr : remainder a p d ≠ 0) :
    p - remainder a p d < 2 * d * (budget a p d + 1) := by
  unfold budget
  simp only [hr, ↓reduceIte]
  have h := Nat.lt_div_mul_add (a := p - remainder a p d) (b := 2 * d) (by omega)
  rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm]
  exact h

/-- The budget never exceeds `p / (2 d)`. -/
theorem budget_le (a p d : ℕ) : budget a p d ≤ p / (2 * d) := by
  unfold budget
  split_ifs
  · exact Nat.zero_le _
  · exact Nat.div_le_div_right (Nat.sub_le p _)

/-- Scaling the period and the code distance by `k` scales the remainder by `k`. -/
theorem remainder_scale (a p d k : ℕ) : remainder a (k * p) (k * d) = k * remainder a p d := by
  unfold remainder
  rw [show a * (k * d) = k * (a * d) by ring]
  exact Nat.mul_mod_mul_left k (a * d) p

/-- Scaling the period and the code distance by the same factor leaves every budget unchanged. -/
theorem budget_scale (a p d k : ℕ) (hk : 0 < k) : budget a (k * p) (k * d) = budget a p d := by
  unfold budget
  rw [remainder_scale]
  by_cases h : remainder a p d = 0
  · simp [h]
  · have hk' : k * remainder a p d ≠ 0 := Nat.mul_ne_zero (Nat.pos_iff_ne_zero.mp hk) h
    simp only [hk', h, ↓reduceIte]
    rw [← Nat.mul_sub, show 2 * (k * d) = k * (2 * d) by ring, Nat.mul_div_mul_left _ _ hk]

/-- The paper's equal-budget regimes: `(p, d) = (100, 16)` and `(50, 8)` give the same budget in every tier. -/
theorem budget_100_16_eq_50_8 (τ : Fin 4) : budget (alpha τ) 100 16 = budget (alpha τ) 50 8 := by
  simpa using budget_scale (alpha τ) 50 8 2 (by norm_num)

/-- Budgets of tiers 0 to 3 at the regimes discussed in the paper. -/
theorem budget_table :
    (List.finRange 4).map (fun τ => budget (alpha τ) 50 8) = [2, 2, 2, 1] ∧
    (List.finRange 4).map (fun τ => budget (alpha τ) 100 8) = [5, 5, 5, 4] ∧
    (List.finRange 4).map (fun τ => budget (alpha τ) 100 16) = [2, 2, 2, 1] ∧
    (List.finRange 4).map (fun τ => budget (alpha τ) 50 16) = [1, 1, 0, 1] ∧
    (List.finRange 4).map (fun τ => budget (alpha τ) 20 8) = [0, 0, 0, 0] := by
  decide

/-! ## Sub-batches -/

/-- Number of sub-batches of a slot of `t` rotations with `F` factories: `ceil(t / F)`. -/
def numSubBatches (t F : ℕ) : ℕ := (t + F - 1) / F

/-- The sub-batches of a slot, cut as in `solve_efficient_schedule`. -/
def subBatches {α : Type*} (F : ℕ) (xs : List α) : List (List α) :=
  (List.range (numSubBatches xs.length F)).map fun k => (xs.drop (k * F)).take F

theorem length_subBatches {α : Type*} (F : ℕ) (xs : List α) :
    (subBatches F xs).length = numSubBatches xs.length F := by
  simp [subBatches]

/-- Every sub-batch holds at most `F` rotations (one magic state per factory). -/
theorem length_le_of_mem_subBatches {α : Type*} {F : ℕ} {xs : List α} {b : List α}
    (hb : b ∈ subBatches F xs) : b.length ≤ F := by
  simp only [subBatches, List.mem_map, List.mem_range] at hb
  obtain ⟨k, -, rfl⟩ := hb
  exact List.length_take_le F _

/-- Cutting `m` consecutive pieces of size `F` recovers the list when `m F` covers it. -/
theorem flatten_chunks {α : Type*} (F : ℕ) :
    ∀ (m : ℕ) (xs : List α), xs.length ≤ m * F →
      ((List.range m).map fun k => (xs.drop (k * F)).take F).flatten = xs := by
  intro m
  induction m with
  | zero =>
    intro xs h
    simp at h
    simp [h]
  | succ n ih =>
    intro xs h
    rw [List.range_succ_eq_map, List.map_cons, List.map_map, List.flatten_cons]
    have hfun : ((fun k => (xs.drop (k * F)).take F) ∘ Nat.succ)
        = fun k => ((xs.drop F).drop (k * F)).take F := by
      funext k
      simp [List.drop_drop, Nat.succ_mul, Nat.add_comm]
    rw [hfun, ih (xs.drop F) (by simp; rw [Nat.succ_mul] at h; omega)]
    simp

/-- The sub-batches, concatenated in order, are exactly the slot: nothing is lost, repeated or reordered. -/
theorem flatten_subBatches {α : Type*} (F : ℕ) (hF : 0 < F) (xs : List α) :
    (subBatches F xs).flatten = xs := by
  apply flatten_chunks
  have h := Nat.lt_div_mul_add (a := xs.length + F - 1) (b := F) hF
  unfold numSubBatches
  omega

/-- No split into pieces of at most `F` uses fewer than `ceil(t / F)` pieces: if `m` pieces of size `F`
cover `t` rotations, then `ceil(t / F) ≤ m`. -/
theorem numSubBatches_le (t F m : ℕ) (hF : 0 < F) (h : t ≤ m * F) : numSubBatches t F ≤ m := by
  unfold numSubBatches
  have : (t + F - 1) / F < m + 1 := by
    rw [Nat.div_lt_iff_lt_mul hF]
    rw [Nat.succ_mul]
    omega
  omega

end QLDPC.Timing

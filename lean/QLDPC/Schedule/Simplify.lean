import QLDPC.Schedule.Reorder

/-!
# Within-slot simplification (item 3)

Models: `schedule_simplification.simplify_asap_slots`. Within one slot, the T-like rotations (`qiskit_angle`
`±π/4`, so `θ = ±π/8`, `tAngle`) are grouped by Pauli axis; on each axis opposite signs cancel in pairs
(`T T^† = I`), equal signs merge in pairs into a quarter-turn (`T T = S`, `T^† T^† = S^†`), and at most one
T-like rotation survives (`simplifyAxis`). The merged quarter-turns stay in their slot.
Paper: Section II, Step 5 (within-slot simplification).

Results:

* `rot_pow`, `prod_same_axis`: rotations about one axis combine into the rotation by the net angle;
* `simplifyAxis_survivor`, `simplifyAxis_count`: per axis at most one T-like rotation survives, and every
  rotation is cancelled, merged or surviving;
* `axis_prod`: per axis, the product of the slot's rotations equals the surviving T-like rotation times the
  merged quarter-turns (`simplifiedAxisOp`);
* `slot_simplify`: for a slot whose axes pairwise commute (true in every valid schedule,
  `slot_pairwise_commute`), the slot's product equals the product over its axes of `simplifiedAxisOp`, so the
  simplified slot is the same operator.

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Schedule

open QLDPC.Pauli Real

/-- `θ` of a T-like rotation: `qiskit_angle = +π/4` (`true`) or `-π/4` (`false`). -/
noncomputable def tAngle : Bool → ℝ
  | true => π / 8
  | false => -(π / 8)

/-- `simplify_asap_slots` on one axis with `np` rotations at `+π/4` and `nm` at `-π/4`: cancel
`min(np, nm)` opposite pairs, then merge equal pairs. Returns `(n_plus, n_minus, n_plus_merged,
n_minus_merged)`: the surviving counts and the numbers of `S` and `S^†` produced. -/
def simplifyAxis (np nm : ℕ) : ℕ × ℕ × ℕ × ℕ :=
  let c := min np nm
  let p := np - c
  let m := nm - c
  (p - 2 * (p / 2), m - 2 * (m / 2), p / 2, m / 2)

/-- At most one T-like rotation survives per axis. -/
theorem simplifyAxis_survivor (np nm : ℕ) :
    (simplifyAxis np nm).1 ≤ 1 ∧ (simplifyAxis np nm).2.1 ≤ 1 ∧
      ((simplifyAxis np nm).1 = 0 ∨ (simplifyAxis np nm).2.1 = 0) := by
  simp only [simplifyAxis]; omega

/-- Every rotation is cancelled (`n_removed_cancel = 2 min`), merged (`n_removed_clifford`) or surviving. -/
theorem simplifyAxis_count (np nm : ℕ) :
    2 * min np nm + 2 * (simplifyAxis np nm).2.2.1 + 2 * (simplifyAxis np nm).2.2.2 +
      (simplifyAxis np nm).1 + (simplifyAxis np nm).2.1 = np + nm := by
  simp only [simplifyAxis]; omega

/-- The net angle is unchanged: `np - nm = (n_plus - n_minus) + 2 n_plus_merged - 2 n_minus_merged`. -/
theorem simplifyAxis_net (np nm : ℕ) :
    ((np : ℤ) - nm) = ((simplifyAxis np nm).1 : ℤ) - (simplifyAxis np nm).2.1 +
      2 * (simplifyAxis np nm).2.2.1 - 2 * (simplifyAxis np nm).2.2.2 := by
  simp only [simplifyAxis]; omega

section Algebra

variable {A : Type*} [Ring A] [Algebra ℂ A]

theorem rot_pow {P : A} (hP : P * P = 1) (θ : ℝ) (k : ℕ) : rot P θ ^ k = rot P (k * θ) := by
  induction k with
  | zero => simp [rot_zero]
  | succ k ih =>
    rw [pow_succ, ih, rot_mul_rot hP]
    congr 1
    push_cast
    ring

/-- Same-axis T-like rotations combine into the rotation by the net angle. -/
theorem prod_same_axis {P : A} (hP : P * P = 1) (l : List Bool) :
    (l.map fun b => rot P (tAngle b)).prod =
      rot P (((l.count true : ℝ) - (l.count false : ℝ)) * (π / 8)) := by
  induction l with
  | nil => simp [rot_zero]
  | cons b l ih =>
    rw [List.map_cons, List.prod_cons, ih, rot_mul_rot hP]
    congr 1
    cases b <;> simp [tAngle] <;> ring

/-- The simplified operator of one axis: the surviving T-like rotation (if any), then the merged `S` and
`S^†` quarter-turns. -/
noncomputable def simplifiedAxisOp (P : A) (signs : List Bool) : A :=
  let c := simplifyAxis (signs.count true) (signs.count false)
  rot P (((c.1 : ℝ) - c.2.1) * (π / 8)) * rot P (π / 4) ^ c.2.2.1 * rot P (-(π / 4)) ^ c.2.2.2

/-- On one axis, the simplified operator equals the product of the original rotations. -/
theorem axis_prod {P : A} (hP : P * P = 1) (signs : List Bool) :
    (signs.map fun b => rot P (tAngle b)).prod = simplifiedAxisOp P signs := by
  rw [prod_same_axis hP, simplifiedAxisOp]
  simp only [rot_pow hP, rot_mul_rot hP]
  congr 1
  have h := congrArg (Int.cast : ℤ → ℝ) (simplifyAxis_net (signs.count true) (signs.count false))
  push_cast at h
  linear_combination (π / 8) * h

end Algebra

/-- Grouping a list by a key is a rearrangement of it. -/
theorem perm_groupBy {β κ : Type*} [DecidableEq β] [DecidableEq κ] (k : β → κ) (l : List β) :
    l.Perm ((l.map k).dedup.flatMap fun p => l.filter fun x => k x = p) := by
  rw [List.perm_iff_count]
  intro x
  rw [List.count_flatMap]
  have hc : ∀ p, List.count x (l.filter fun y => k y = p) = if k x = p then List.count x l else 0 := by
    intro p
    split_ifs with h
    · exact List.count_filter (by simpa using h)
    · exact List.count_eq_zero.mpr fun hx => h (by simpa using (List.mem_filter.mp hx).2)
  simp only [Function.comp_def, hc]
  rw [← List.sum_toFinset _ (List.nodup_dedup _), Finset.sum_ite_eq]
  split_ifs with h
  · rfl
  · exact List.count_eq_zero.mpr fun hx =>
      h (List.mem_toFinset.mpr (List.mem_dedup.mpr (List.mem_map.mpr ⟨x, hx, rfl⟩)))

theorem prod_map_flatMap {M β κ : Type*} [Monoid M] (f : β → M) (g : κ → List β) (keys : List κ) :
    ((keys.flatMap g).map f).prod = (keys.map fun p => ((g p).map f).prod).prod := by
  induction keys with
  | nil => simp
  | cons p keys ih => simp [List.flatMap_cons, ih]

/-- A slot of T-like rotations with pairwise commuting axes equals, axis by axis, its simplified form. -/
theorem slot_simplify {n : ℕ} (l : List (Word n × Bool)) (hcomm : ∀ x ∈ l, ∀ y ∈ l, parity x.1 y.1 = 0) :
    (l.map fun x => rot (toMatrix x.1) (tAngle x.2)).prod =
      ((l.map Prod.fst).dedup.map fun p =>
        simplifiedAxisOp (toMatrix p) ((l.filter fun x => x.1 = p).map Prod.snd)).prod := by
  have hpw : (l.map fun x => rot (toMatrix x.1) (tAngle x.2)).Pairwise Commute := by
    rw [List.pairwise_map]
    exact (List.pairwise_of_forall (R := fun _ _ => True) (fun _ _ => trivial)).imp_of_mem
      fun hx hy _ => rot_word_commute (hcomm _ hx _ hy) _ _
  rw [((perm_groupBy Prod.fst l).map _).prod_eq' hpw, prod_map_flatMap]
  congr 1
  apply List.map_congr_left
  intro p _
  rw [← axis_prod (toMatrix_mul_self p), List.map_map]
  congr 1
  apply List.map_congr_left
  intro x hx
  have : x.1 = p := by simpa using (List.mem_filter.mp hx).2
  simp [this]

end QLDPC.Schedule

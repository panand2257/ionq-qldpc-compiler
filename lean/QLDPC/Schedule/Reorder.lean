import QLDPC.Pauli.Clifford

/-!
# Reordering that respects anticommutation preserves the product (item 3)

Models: the slot schedules of `critical_path_dp` (`compute_asap_slots`, the Kahn schedules of
`generate_k_deterministic_min_depth_schedules`, the greedy baseline `greedy_parallel_slots`) and their
validity check `validate_min_depth_schedule` (an anticommuting pair `i < j` needs `slot i < slot j`).
Paper: Section II, Step 4 ("two PPRs can share a slot only if they commute").

Results:

* `prod_eq_of_respects`: rearranging a sequence keeps its product whenever every anticommuting pair keeps its
  order (in any monoid, for any relation outside which elements commute);
* `schedule_prod`: a valid slot assignment, executed slot by slot (each slot's rotations in sequence order,
  `schedOrder`), has the same product as the original sequence; `schedOrder_prod` writes it as the product of
  the slot products, and `slot_pairwise_commute` shows the rotations within a slot commute, so their order
  inside the slot is irrelevant (`slot_perm_prod`);
* `rot_commute_rot`, `pauli_schedule_prod`: rotations about commuting Pauli words commute, so the above applies
  to Pauli rotations with "anticommute" read as `parity = 1` (`pauli_commutes` false).

Products are taken in sequence order (`[R_0, R_1, ...].prod = R_0 R_1 ⋯`); the circuit unitary is the reverse
product, to which the same statements apply in the opposite monoid.

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Schedule

open QLDPC.Pauli
open scoped List

section General

variable {M : Type*} [Monoid M] {ι : Type*}

/-- Rearranging `S` into `L` keeps the product if every anticommuting pair keeps its order: `[i, j] <+ S`
means `i` comes before `j` in `S`. -/
theorem prod_eq_of_respects (f : ι → M) (anti : ι → ι → Prop)
    (hc : ∀ i j, ¬ anti i j → Commute (f i) (f j)) (L : List ι) :
    ∀ S : List ι, S.Nodup → L.Perm S → (∀ i j, anti i j → [i, j] <+ S → [i, j] <+ L) →
      (L.map f).prod = (S.map f).prod := by
  induction L with
  | nil =>
    intro S _ hp _
    rw [List.nil_perm.mp hp]
  | cons a L ih =>
    intro S hS hp hb
    obtain ⟨S₁, S₂, rfl⟩ := List.append_of_mem (hp.subset (by simp : a ∈ a :: L))
    have hmid : (a :: (S₁ ++ S₂)).Nodup := List.nodup_middle.mp hS
    have haS : a ∉ S₁ ++ S₂ := (List.nodup_cons.mp hmid).1
    have hS' : (S₁ ++ S₂).Nodup := (List.nodup_cons.mp hmid).2
    have hL' : L.Perm (S₁ ++ S₂) := (hp.trans List.perm_middle).cons_inv
    have haL : a ∉ L := fun h => haS (hL'.subset h)
    -- everything before `a` in `S` commutes with `a`
    have hcomm : ∀ b ∈ S₁, Commute (f b) (f a) := by
      intro b hb₁
      refine hc b a fun hab => ?_
      have h1 : [b, a] <+ S₁ ++ a :: S₂ :=
        (List.singleton_sublist.mpr hb₁).append (List.singleton_sublist.mpr (by simp))
      rcases List.sublist_cons_iff.mp (hb b a hab h1) with h | ⟨r, hr, _⟩
      · exact haL (h.subset (by simp))
      · obtain rfl : b = a := (List.cons.inj hr).1
        exact haS (List.mem_append.mpr (Or.inl hb₁))
    have hrest : ∀ i j, anti i j → [i, j] <+ S₁ ++ S₂ → [i, j] <+ L := by
      intro i j hij h
      have h1 : [i, j] <+ S₁ ++ a :: S₂ := h.trans ((by simp : S₂ <+ a :: S₂).append_left S₁)
      rcases List.sublist_cons_iff.mp (hb i j hij h1) with h2 | ⟨r, hr, _⟩
      · exact h2
      · obtain rfl : i = a := (List.cons.inj hr).1
        exact absurd (h.subset (by simp)) haS
    have hP : Commute (S₁.map f).prod (f a) := by
      refine Commute.list_prod_left _ _ fun x hx => ?_
      obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hx
      exact hcomm b hb
    simp only [List.map_cons, List.prod_cons, List.map_append, List.prod_append]
    rw [ih _ hS' hL' hrest, List.map_append, List.prod_append, ← mul_assoc, ← hP.eq, mul_assoc]

/-- The rotations in slot `s`, in sequence order (`slots.setdefault(s, []).append(j)`). -/
def slotList (S : List ι) (a : ι → ℕ) (s : ℕ) : List ι := S.filter (fun i => a i = s)

/-- Execution order of a schedule with `m` slots: slot `0`, then slot `1`, ..., then slot `m - 1`. -/
def schedOrder (S : List ι) (a : ι → ℕ) (m : ℕ) : List ι := (List.range m).flatMap (slotList S a)

theorem schedOrder_perm {S : List ι} (hS : S.Nodup) {a : ι → ℕ} {m : ℕ} (ha : ∀ i ∈ S, a i < m) :
    (schedOrder S a m).Perm S := by
  have hN : (schedOrder S a m).Nodup := by
    rw [schedOrder, List.nodup_flatMap]
    refine ⟨fun s _ => hS.filter _, List.Pairwise.imp (fun {s t} hst => ?_) List.pairwise_lt_range⟩
    intro x h1 h2
    simp only [slotList, List.mem_filter, decide_eq_true_eq] at h1 h2
    omega
  rw [List.perm_ext_iff_of_nodup hN hS]
  intro x
  simp only [schedOrder, slotList, List.mem_flatMap, List.mem_range, List.mem_filter, decide_eq_true_eq]
  constructor
  · rintro ⟨s, _, hx, _⟩
    exact hx
  · intro hx
    exact ⟨a x, ha x hx, hx, rfl⟩

/-- The schedule's product is the product of the slot products. -/
theorem schedOrder_prod (f : ι → M) (S : List ι) (a : ι → ℕ) (m : ℕ) :
    ((schedOrder S a m).map f).prod =
      ((List.range m).map fun s => ((slotList S a s).map f).prod).prod := by
  induction m with
  | zero => simp [schedOrder]
  | succ m ih =>
    simp only [schedOrder] at ih ⊢
    rw [List.range_succ, List.flatMap_append, List.map_append, List.prod_append, ih]
    simp

end General

/-- If `s` comes before `t` in `l`, everything in block `B s` comes before everything in block `B t`. -/
theorem sublist_flatMap {ι : Type*} {l : List ℕ} {B : ℕ → List ι} {s t : ℕ} {i j : ι}
    (hst : [s, t] <+ l) (hi : i ∈ B s) (hj : j ∈ B t) : [i, j] <+ l.flatMap B := by
  induction l with
  | nil => simp at hst
  | cons x l ih =>
    rw [List.flatMap_cons]
    rcases List.sublist_cons_iff.mp hst with h | ⟨r, hr, hr'⟩
    · exact (ih h).trans (List.sublist_append_right _ _)
    · obtain ⟨rfl, rfl⟩ := List.cons.inj hr
      exact (List.singleton_sublist.mpr hi).append
        (List.singleton_sublist.mpr (List.mem_flatMap.mpr ⟨t, List.singleton_sublist.mp hr', hj⟩))

/-- In an increasing list, a smaller element comes first. -/
theorem pair_sublist_of_sorted {l : List ℕ} (hl : l.Pairwise (· < ·)) {s t : ℕ} (hs : s ∈ l) (ht : t ∈ l)
    (hst : s < t) : [s, t] <+ l := by
  induction l with
  | nil => simp at hs
  | cons x l ih =>
    rw [List.pairwise_cons] at hl
    rcases List.mem_cons.mp hs with rfl | hs'
    · have ht' : t ∈ l := by
        rcases List.mem_cons.mp ht with rfl | h
        · omega
        · exact h
      exact (List.singleton_sublist.mpr ht').cons_cons _
    · have hxs : x < s := hl.1 s hs'
      have ht' : t ∈ l := by
        rcases List.mem_cons.mp ht with rfl | h
        · omega
        · exact h
      exact (ih hl.2 hs' ht').cons x

/-- A slot assignment is valid (`validate_min_depth_schedule`, DAG check) if each anticommuting pair `i < j`
lands in strictly increasing slots. -/
def Valid (N : ℕ) (anti : ℕ → ℕ → Prop) (a : ℕ → ℕ) : Prop :=
  ∀ i j, i < j → j < N → anti i j → a i < a j

section Slots

variable {M : Type*} [Monoid M]

/-- A valid schedule of the rotations `0, ..., N-1` into `m` slots has the same product as the sequence. -/
theorem schedule_prod {f : ℕ → M} {anti : ℕ → ℕ → Prop} (hc : ∀ i j, ¬ anti i j → Commute (f i) (f j))
    {N m : ℕ} {a : ℕ → ℕ} (hv : Valid N anti a) (hm : ∀ j < N, a j < m) :
    ((schedOrder (List.range N) a m).map f).prod = ((List.range N).map f).prod := by
  refine prod_eq_of_respects f anti hc _ _ List.nodup_range
    (schedOrder_perm List.nodup_range (by simpa using hm)) ?_
  intro i j hij hS
  have hlt : i < j := by
    have := List.pairwise_lt_range.sublist hS
    simpa using this
  have hj : j < N := List.mem_range.mp (hS.subset (by simp))
  have hi : i < N := by omega
  exact sublist_flatMap
    (pair_sublist_of_sorted List.pairwise_lt_range (List.mem_range.mpr (hm i hi))
      (List.mem_range.mpr (hm j hj)) (hv i j hlt hj hij))
    (by simp [slotList, hi]) (by simp [slotList, hj])

/-- Within one slot of a valid schedule, the rotations pairwise commute. -/
theorem slot_pairwise_commute {f : ℕ → M} {anti : ℕ → ℕ → Prop}
    (hc : ∀ i j, ¬ anti i j → Commute (f i) (f j)) {N : ℕ} {a : ℕ → ℕ} (hv : Valid N anti a) (s : ℕ) :
    ((slotList (List.range N) a s).map f).Pairwise Commute := by
  rw [List.pairwise_map, slotList, List.pairwise_filter]
  refine List.pairwise_lt_range.imp_of_mem fun {i j} _ hj hij hsi hsj => hc i j fun h => ?_
  have := hv i j hij (List.mem_range.mp hj) h
  simp only [decide_eq_true_eq] at hsi hsj
  omega

/-- Hence any order inside a slot gives the same slot product. -/
theorem slot_perm_prod {f : ℕ → M} {anti : ℕ → ℕ → Prop}
    (hc : ∀ i j, ¬ anti i j → Commute (f i) (f j)) {N : ℕ} {a : ℕ → ℕ} (hv : Valid N anti a) (s : ℕ)
    {l : List ℕ} (hl : l.Perm (slotList (List.range N) a s)) :
    (l.map f).prod = ((slotList (List.range N) a s).map f).prod :=
  ((hl.map f).symm.prod_eq' (slot_pairwise_commute hc hv s)).symm

end Slots

/-! ## Pauli rotations -/

/-- Rotations about commuting operators commute. -/
theorem rot_commute_rot {A : Type*} [Ring A] [Algebra ℂ A] {P Q : A} (h : Commute P Q) (a b : ℝ) :
    Commute (rot P a) (rot Q b) := by
  have key : ∀ {X Y : A} (r t : ℂ), Commute X Y → Commute (r • X) (t • Y) :=
    fun r t h => (h.smul_left r).smul_right t
  simp only [rot]
  exact ((key _ _ (Commute.one_left 1)).sub_right (key _ _ (Commute.one_left Q))).sub_left
    ((key _ _ (Commute.one_right P)).sub_right (key _ _ h))

/-- Rotations about Pauli words with `parity = 0` (`pauli_commutes`) commute. -/
theorem rot_word_commute {n : ℕ} {p q : Word n} (h : parity p q = 0) (a b : ℝ) :
    Commute (rot (toMatrix p) a) (rot (toMatrix q) b) :=
  rot_commute_rot (toMatrix_commute_of_parity h) a b

/-- A valid schedule of Pauli rotations `rot (P j) (θ j)` (anticommute = `parity = 1`) has the same product
as the original sequence. -/
theorem pauli_schedule_prod {n N m : ℕ} (P : ℕ → Word n) (θ : ℕ → ℝ) {a : ℕ → ℕ}
    (hv : Valid N (fun i j => parity (P i) (P j) = 1) a) (hm : ∀ j < N, a j < m) :
    ((schedOrder (List.range N) a m).map fun j => rot (toMatrix (P j)) (θ j)).prod =
      ((List.range N).map fun j => rot (toMatrix (P j)) (θ j)).prod := by
  refine schedule_prod (fun i j h => rot_word_commute ?_ _ _) hv hm
  have := parity_lt_two (P i) (P j)
  omega

end QLDPC.Schedule

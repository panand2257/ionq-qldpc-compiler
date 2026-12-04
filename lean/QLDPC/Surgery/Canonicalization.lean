import QLDPC.Surgery.Recombination

/-!
# Invariants of greedy canonicalization (item 5)

Models: `canonicalization.greedy_canonicalize_ppm_clique` without a depth budget. A clique is `k` rows
`H i : Bits n` (`[x | z]`, data and ancilla qubits); `Anc` are the ancillas (`frozen_qubit_indices`), which never
receive column operations. One pivot iteration (`pivotStep`) is: convert the pivot entry to `Z` (Step 3, `toZ`),
clear every other non-frozen qubit of the pivot row with `H`/`S` conversions and `CNOT(p → q)` (Step 4,
`clearAll`), then add the pivot row to every other row with a `Z` at the pivot (Step 6, `rowClear`). The row
choice (Step 1, with `row_swap`), the pivot choice (Step 2) and the order of the extra qubits are arbitrary here,
so the results hold for every setting of the heuristics.
Paper: Section II, Step 6; `eq:canon_goal`.

Results:

* `symp_transvect`, `symp_sColumn`, `symp_hColumn`, `symp_cnotColumn`: column operations preserve the
  symplectic form, so they keep the clique commuting; row additions keep it commuting too (`rowClear_commuting`).
  (Column operations are conjugation by the Clifford gates, `Pauli.Clifford`; row operations keep the measured
  group, `Recombination`.)
* `step5`: after Steps 3-4 the pivot row is `Z` on the pivot qubit, with no other `x` or `z` bit outside the
  ancillas (the Step 5 check `pivot_row_not_canonical` never fails);
* `step6`: every other row has `I` or `Z` at the pivot, never `X` or `Y` (the branch
  `commutation_invariant_broken` is unreachable for commuting input);
* `pivotStep_spec`, `rowSwap_inv'`: one iteration (with its row swap) extends the canonical part by one row
  and keeps the clique commuting with no `x` bits on the ancillas;
* `run_canonical`: after `k` iterations every row `r` is a single `Z` on its own data qubit `q_r` plus `Z`
  entries on ancillas (`eq:canon_goal`), with distinct pivot qubits.

The only remaining ways to stop early are those that do not come from the algebra: no row with a non-frozen
qubit left (`no_valid_pivot_row`, when the data parts are linearly dependent) and the depth budget.

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Surgery

open QLDPC.Pauli

variable {n k : ℕ}

private theorem two_z2 : (2 : ZMod 2) = 0 := by decide

private theorem one_add_one_z2' : (1 + 1 : ZMod 2) = 0 := by decide

/-! ## The symplectic form and column operations -/

theorem symp_add_left (a b v : Bits n) : symp (a + b) v = symp a v + symp b v := by
  simp only [symp, Prod.fst_add, Prod.snd_add, Pi.add_apply, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem symp_add_right (a v w : Bits n) : symp a (v + w) = symp a v + symp a w := by
  simp only [symp, Prod.fst_add, Prod.snd_add, Pi.add_apply, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem symp_smul_left (c : ZMod 2) (a v : Bits n) : symp (c • a) v = c * symp a v := by
  simp only [symp, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem symp_smul_right (c : ZMod 2) (a v : Bits n) : symp a (c • v) = c * symp a v := by
  simp only [symp, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem symp_comm (a v : Bits n) : symp a v = symp v a := by
  simp only [symp]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem symp_self (a : Bits n) : symp a a = 0 := by
  simp only [symp]
  refine Finset.sum_eq_zero fun j _ => ?_
  linear_combination (a.1 j * a.2 j) * two_z2

theorem transvect_eq (a v : Bits n) : transvect a v = v + symp a v • a := rfl

/-- A transvection preserves the symplectic form. -/
theorem symp_transvect (a v w : Bits n) : symp (transvect a v) (transvect a w) = symp v w := by
  rw [transvect_eq, transvect_eq, symp_add_left, symp_add_right, symp_add_right, symp_smul_left,
    symp_smul_right, symp_smul_left, symp_smul_right, symp_self, symp_comm v a]
  linear_combination (symp a v * symp a w) * two_z2

theorem symp_sColumn (q : Fin n) (v w : Bits n) : symp (sColumn q v) (sColumn q w) = symp v w := by
  rw [sColumn_eq, sColumn_eq, symp_transvect]

theorem symp_hColumn (q : Fin n) (v w : Bits n) : symp (hColumn q v) (hColumn q w) = symp v w := by
  rw [hColumn_eq, hColumn_eq, symp_transvect, symp_transvect, symp_transvect]

theorem symp_cnotColumn {c t : Fin n} (h : c ≠ t) (v w : Bits n) :
    symp (cnotColumn c t v) (cnotColumn c t w) = symp v w := by
  rw [cnotColumn_eq h, cnotColumn_eq h, symp_transvect, symp_transvect, symp_transvect]

/-- The rows pairwise commute (`validate_commuting`). -/
def Commuting (H : Fin k → Bits n) : Prop := ∀ i j, symp (H i) (H j) = 0

/-! ## Entries and the elementary steps -/

/-- `pauli_entry`: the letter at qubit `q`. -/
def entry (v : Bits n) (q : Fin n) : Letter :=
  if v.1 q = 0 then (if v.2 q = 0 then .I else .Z) else (if v.2 q = 0 then .X else .Y)

theorem entry_eq_I {v : Bits n} {q : Fin n} : entry v q = .I ↔ v.1 q = 0 ∧ v.2 q = 0 := by
  rcases zmod2_cases (v.1 q) with h1 | h1 <;> rcases zmod2_cases (v.2 q) with h2 | h2 <;>
    simp [entry, h1, h2]

theorem entry_eq_Z {v : Bits n} {q : Fin n} : entry v q = .Z ↔ v.1 q = 0 ∧ v.2 q = 1 := by
  rcases zmod2_cases (v.1 q) with h1 | h1 <;> rcases zmod2_cases (v.2 q) with h2 | h2 <;>
    simp [entry, h1, h2]

/-- Qubit `q` is in the support of `v` (`support`). -/
def Supp (v : Bits n) (q : Fin n) : Prop := ¬ (v.1 q = 0 ∧ v.2 q = 0)

/-- Steps 3 and 4a: make the entry at `q` a `Z` (`X`: `H`; `Y`: `S` then `H`; `Z`: nothing). -/
def toZ (e : Letter) (q : Fin n) (v : Bits n) : Bits n :=
  match e with
  | .X => hColumn q v
  | .Y => hColumn q (sColumn q v)
  | _ => v

theorem toZ_ne {e : Letter} {q c : Fin n} (h : c ≠ q) (v : Bits n) :
    (toZ e q v).1 c = v.1 c ∧ (toZ e q v).2 c = v.2 c := by
  cases e <;> simp [toZ, hColumn, sColumn, h]

theorem toZ_of_zero (e : Letter) {q : Fin n} {v : Bits n} (h1 : v.1 q = 0) (h2 : v.2 q = 0) :
    toZ e q v = v := by
  cases e <;>
    refine Prod.ext (funext fun c => ?_) (funext fun c => ?_) <;>
    simp only [toZ, hColumn, sColumn, Function.update_apply] <;>
    split_ifs with hc <;> simp_all

theorem toZ_entry {q : Fin n} {v : Bits n} (h : Supp v q) :
    (toZ (entry v q) q v).1 q = 0 ∧ (toZ (entry v q) q v).2 q = 1 := by
  unfold Supp at h
  rcases zmod2_cases (v.1 q) with h1 | h1 <;> rcases zmod2_cases (v.2 q) with h2 | h2 <;>
    simp_all [entry, toZ, hColumn, sColumn, one_add_one_z2']

theorem symp_toZ (e : Letter) (q : Fin n) (v w : Bits n) : symp (toZ e q v) (toZ e q w) = symp v w := by
  cases e <;> simp only [toZ, symp_hColumn, symp_sColumn]

theorem cnot_fst (p q : Fin n) (v : Bits n) (c : Fin n) :
    (cnotColumn p q v).1 c = if c = q then v.1 q + v.1 p else v.1 c := by
  simp [cnotColumn, Function.update_apply]

theorem cnot_snd (p q : Fin n) (v : Bits n) (c : Fin n) :
    (cnotColumn p q v).2 c = if c = p then v.2 p + v.2 q else v.2 c := by
  simp [cnotColumn, Function.update_apply]

/-- Step 4 for one extra qubit `p`: convert it to `Z` in every row, then `CNOT(p → q)`. -/
def clearStep (r : Fin k) (q : Fin n) (H : Fin k → Bits n) (p : Fin n) : Fin k → Bits n :=
  if entry (H r) p = .I then H else fun i => cnotColumn p q (toZ (entry (H r) p) p (H i))

theorem clearStep_spec {r : Fin k} {q p : Fin n} (hpq : p ≠ q) {H : Fin k → Bits n}
    (hrq : (H r).1 q = 0 ∧ (H r).2 q = 1) (hrp : Supp (H r) p) :
    let H' := clearStep r q H p
    ((H' r).1 q = 0 ∧ (H' r).2 q = 1) ∧ ((H' r).1 p = 0 ∧ (H' r).2 p = 0) ∧
    (∀ i c, c ≠ p → c ≠ q → (H' i).1 c = (H i).1 c ∧ (H' i).2 c = (H i).2 c) ∧
    (∀ i, (H i).1 p = 0 → (H i).2 p = 0 → (H i).1 q = 0 → (H i).2 q = 0 → H' i = H i) ∧
    (∀ i j, symp (H' i) (H' j) = symp (H i) (H j)) := by
  intro H'
  have hI : entry (H r) p ≠ .I := fun h => hrp (entry_eq_I.mp h)
  have hH' : H' = fun i => cnotColumn p q (toZ (entry (H r) p) p (H i)) := by
    simp only [H', clearStep, hI, ↓reduceIte]
  rw [hH']
  obtain ⟨hp1, hp2⟩ := toZ_entry hrp
  obtain ⟨hq1, hq2⟩ := toZ_ne (e := entry (H r) p) (Ne.symm hpq) (H r)
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_, ?_⟩
  · simp [cnot_fst, hq1, hp1, hrq.1]
  · simp [cnot_snd, Ne.symm hpq, hq2, hrq.2]
  · simp [cnot_fst, hpq, hp1]
  · simp [cnot_snd, hp2, hq2, hrq.2, one_add_one_z2']
  · intro i c hcp hcq
    simp only [cnot_fst, cnot_snd, hcp, hcq, ↓reduceIte]
    exact toZ_ne hcp (H i)
  · intro i h1 h2 h3 h4
    dsimp only
    rw [toZ_of_zero _ h1 h2]
    refine Prod.ext (funext fun c => ?_) (funext fun c => ?_)
    · simp only [cnot_fst]; split_ifs with hc <;> simp_all
    · simp only [cnot_snd]; split_ifs with hc <;> simp_all
  · intro i j
    rw [symp_cnotColumn hpq, symp_toZ]

/-- Step 4: clear the extra qubits `ps` in order. -/
def clearAll (r : Fin k) (q : Fin n) (ps : List (Fin n)) (H : Fin k → Bits n) : Fin k → Bits n :=
  ps.foldl (clearStep r q) H

theorem clearAll_spec (r : Fin k) (q : Fin n) : ∀ (ps : List (Fin n)) (H : Fin k → Bits n),
    ps.Nodup → q ∉ ps → (H r).1 q = 0 → (H r).2 q = 1 → (∀ p ∈ ps, Supp (H r) p) →
    ((clearAll r q ps H r).1 q = 0 ∧ (clearAll r q ps H r).2 q = 1) ∧
    (∀ p ∈ ps, (clearAll r q ps H r).1 p = 0 ∧ (clearAll r q ps H r).2 p = 0) ∧
    (∀ i c, c ∉ ps → c ≠ q →
      (clearAll r q ps H i).1 c = (H i).1 c ∧ (clearAll r q ps H i).2 c = (H i).2 c) ∧
    (∀ i, (H i).1 q = 0 → (H i).2 q = 0 → (∀ p ∈ ps, (H i).1 p = 0 ∧ (H i).2 p = 0) →
      clearAll r q ps H i = H i) ∧
    (∀ i j, symp (clearAll r q ps H i) (clearAll r q ps H j) = symp (H i) (H j)) := by
  intro ps
  induction ps with
  | nil =>
    intro H _ _ h1 h2 _
    exact ⟨⟨h1, h2⟩, by simp, fun _ _ _ _ => ⟨rfl, rfl⟩, fun _ _ _ _ => rfl, fun _ _ => rfl⟩
  | cons p ps ih =>
    intro H hnd hq h1 h2 hsupp
    have hpq : p ≠ q := fun h => hq (h ▸ List.mem_cons_self)
    have hp_ps : p ∉ ps := (List.nodup_cons.mp hnd).1
    obtain ⟨hs1, hs2, hs3, hs4, hs5⟩ := clearStep_spec hpq ⟨h1, h2⟩ (hsupp p List.mem_cons_self)
    set H₁ := clearStep r q H p
    have hsupp' : ∀ p' ∈ ps, Supp (H₁ r) p' := by
      intro p' hp'
      have hp'p : p' ≠ p := fun h => hp_ps (h ▸ hp')
      have hp'q : p' ≠ q := fun h => hq (h ▸ List.mem_cons_of_mem _ hp')
      obtain ⟨e1, e2⟩ := hs3 r p' hp'p hp'q
      unfold Supp
      rw [e1, e2]
      exact hsupp p' (List.mem_cons_of_mem _ hp')
    obtain ⟨c1, c2, c3, c4, c5⟩ := ih H₁ (List.nodup_cons.mp hnd).2
      (fun h => hq (List.mem_cons_of_mem _ h)) hs1.1 hs1.2 hsupp'
    have hfold : clearAll r q (p :: ps) H = clearAll r q ps H₁ := rfl
    rw [hfold]
    refine ⟨c1, ?_, ?_, ?_, ?_⟩
    · intro p' hp'
      rcases List.mem_cons.mp hp' with rfl | hp'
      · obtain ⟨e1, e2⟩ := c3 r p' hp_ps hpq
        rw [e1, e2]
        exact hs2
      · exact c2 p' hp'
    · intro i c hc hcq
      have hcp : c ≠ p := fun h => hc (h ▸ List.mem_cons_self)
      obtain ⟨e1, e2⟩ := c3 i c (fun h => hc (List.mem_cons_of_mem _ h)) hcq
      obtain ⟨f1, f2⟩ := hs3 i c hcp hcq
      exact ⟨e1.trans f1, e2.trans f2⟩
    · intro i hi1 hi2 hiz
      have hH₁ : H₁ i = H i := hs4 i (hiz p List.mem_cons_self).1 (hiz p List.mem_cons_self).2 hi1 hi2
      rw [c4 i (by rw [hH₁]; exact hi1) (by rw [hH₁]; exact hi2)
        (fun p' hp' => by rw [hH₁]; exact hiz p' (List.mem_cons_of_mem _ hp')), hH₁]
    · intro i j
      rw [c5, hs5]

/-- Step 6: add the pivot row to every other row with a `Z` at the pivot. -/
def rowClear (r : Fin k) (q : Fin n) (H : Fin k → Bits n) : Fin k → Bits n :=
  fun j => if j ≠ r ∧ entry (H j) q = .Z then H j + H r else H j

theorem rowClear_commuting {r : Fin k} {q : Fin n} {H : Fin k → Bits n} (hc : Commuting H) :
    Commuting (rowClear r q H) := by
  intro i j
  unfold rowClear
  split_ifs <;> simp [symp_add_left, symp_add_right, hc _ _]

/-- The key fact behind Step 6: a row that commutes with the pivot row and has no `x` bits on the ancillas
has no `x` bit at the pivot. -/
theorem x_zero_of_commute {Anc : Finset (Fin n)} {u v : Bits n} {q : Fin n} (hc : symp u v = 0)
    (hvx : ∀ c, v.1 c = 0) (hvq : v.2 q = 1) (hvz : ∀ c, c ∉ Anc → c ≠ q → v.2 c = 0)
    (hux : ∀ a ∈ Anc, u.1 a = 0) : u.1 q = 0 := by
  unfold symp at hc
  rw [Finset.sum_eq_single q] at hc
  · simpa [hvx, hvq] using hc
  · intro c _ hcq
    by_cases ha : c ∈ Anc
    · simp [hux c ha, hvx]
    · simp [hvz c ha hcq, hvx]
  · simp

/-! ## One pivot iteration -/

/-- Qubits frozen at iteration `r`: the ancillas and the pivots of rows `0, ..., r-1`. -/
def Frozen (Anc : Finset (Fin n)) (qs : Fin k → Fin n) (r : ℕ) (c : Fin n) : Prop :=
  c ∈ Anc ∨ ∃ t : Fin k, t.val < r ∧ qs t = c

/-- The invariant after `r` pivots: commuting rows, no `x` bits on ancillas, rows `t < r` canonical
(`Z` on `qs t` plus ancilla `Z`s), and the pivot columns empty in every other row. -/
structure Inv (Anc : Finset (Fin n)) (qs : Fin k → Fin n) (r : ℕ) (H : Fin k → Bits n) : Prop where
  comm : Commuting H
  anc : ∀ i, ∀ a ∈ Anc, (H i).1 a = 0
  pivX : ∀ t : Fin k, t.val < r → ∀ c, (H t).1 c = 0
  pivZ : ∀ t : Fin k, t.val < r → (H t).2 (qs t) = 1
  pivZ0 : ∀ t : Fin k, t.val < r → ∀ c, c ∉ Anc → c ≠ qs t → (H t).2 c = 0
  col : ∀ t : Fin k, t.val < r → ∀ i, i ≠ t → (H i).1 (qs t) = 0 ∧ (H i).2 (qs t) = 0
  notAnc : ∀ t : Fin k, t.val < r → qs t ∉ Anc

/-- One iteration (Steps 3, 4 and 6) with pivot row `r` and pivot qubit `q`; `ps` are the extra qubits. -/
def pivotStep (r : Fin k) (q : Fin n) (ps : List (Fin n)) (H : Fin k → Bits n) : Fin k → Bits n :=
  rowClear r q (clearAll r q ps fun i => toZ (entry (H r) q) q (H i))

section Iteration

variable {Anc : Finset (Fin n)} {qs : Fin k → Fin n} {r : Fin k} {H : Fin k → Bits n} {q : Fin n}
  {ps : List (Fin n)}

private theorem not_frozen {c : Fin n} (h : ¬ Frozen Anc qs r.val c) :
    c ∉ Anc ∧ ∀ t : Fin k, t.val < r.val → qs t ≠ c :=
  ⟨fun ha => h (Or.inl ha), fun t ht hqt => h (Or.inr ⟨t, ht, hqt⟩)⟩

/-- Facts about the matrix after Steps 3-4 (`H₂`). -/
private theorem after_clear (hI : Inv Anc qs r.val H) (hq : ¬ Frozen Anc qs r.val q) (hqs : Supp (H r) q)
    (hps : ps.Nodup) (hmem : ∀ p, p ∈ ps ↔ ¬ Frozen Anc qs r.val p ∧ Supp (H r) p ∧ p ≠ q) :
    let H₂ := clearAll r q ps fun i => toZ (entry (H r) q) q (H i)
    ((H₂ r).1 q = 0 ∧ (H₂ r).2 q = 1) ∧
    (∀ p ∈ ps, (H₂ r).1 p = 0 ∧ (H₂ r).2 p = 0) ∧
    (∀ i c, c ∉ ps → c ≠ q → (H₂ i).1 c = (H i).1 c ∧ (H₂ i).2 c = (H i).2 c) ∧
    (∀ t : Fin k, t.val < r.val → H₂ t = H t) ∧
    (∀ i j, symp (H₂ i) (H₂ j) = symp (H i) (H j)) := by
  intro H₂
  set H₁ : Fin k → Bits n := fun i => toZ (entry (H r) q) q (H i)
  obtain ⟨hqA, hqT⟩ := not_frozen hq
  have hqps : q ∉ ps := fun h => ((hmem q).mp h).2.2 rfl
  have hr1 := toZ_entry hqs
  have hsupp : ∀ p ∈ ps, Supp (H₁ r) p := by
    intro p hp
    obtain ⟨e1, e2⟩ := toZ_ne (e := entry (H r) q) ((hmem p).mp hp).2.2 (H r)
    unfold Supp
    simp only [H₁]
    rw [e1, e2]
    exact ((hmem p).mp hp).2.1
  obtain ⟨c1, c2, c3, c4, c5⟩ := clearAll_spec r q ps H₁ hps hqps hr1.1 hr1.2 hsupp
  refine ⟨c1, c2, ?_, ?_, ?_⟩
  · intro i c hc hcq
    obtain ⟨e1, e2⟩ := c3 i c hc hcq
    obtain ⟨f1, f2⟩ := toZ_ne (e := entry (H r) q) hcq (H i)
    exact ⟨e1.trans f1, e2.trans f2⟩
  · intro t ht
    -- a finished row is zero on the pivot and on every extra qubit
    have hz : ∀ c, ¬ Frozen Anc qs r.val c → (H t).1 c = 0 ∧ (H t).2 c = 0 := by
      intro c hc
      obtain ⟨hcA, hcT⟩ := not_frozen hc
      exact ⟨hI.pivX t ht c, hI.pivZ0 t ht c hcA (Ne.symm (hcT t ht))⟩
    have hH₁ : H₁ t = H t := toZ_of_zero _ (hz q hq).1 (hz q hq).2
    show clearAll r q ps H₁ t = H t
    rw [c4 t (by rw [hH₁]; exact (hz q hq).1) (by rw [hH₁]; exact (hz q hq).2)
      (fun p hp => by rw [hH₁]; exact hz p ((hmem p).mp hp).1), hH₁]
  · intro i j
    rw [c5]
    exact symp_toZ _ _ _ _

/-- Step 5 never fails: after Steps 3-4 the pivot row is `Z` on `q`, has no `x` bit, and no `z` bit
outside `q` and the ancillas. -/
theorem step5 (hI : Inv Anc qs r.val H) (hq : ¬ Frozen Anc qs r.val q) (hqs : Supp (H r) q)
    (hps : ps.Nodup) (hmem : ∀ p, p ∈ ps ↔ ¬ Frozen Anc qs r.val p ∧ Supp (H r) p ∧ p ≠ q) :
    let H₂ := clearAll r q ps fun i => toZ (entry (H r) q) q (H i)
    (∀ c, (H₂ r).1 c = 0) ∧ (H₂ r).2 q = 1 ∧ ∀ c, c ∉ Anc → c ≠ q → (H₂ r).2 c = 0 := by
  intro H₂
  obtain ⟨c1, c2, c3, _, _⟩ := after_clear hI hq hqs hps hmem
  -- every column other than `q` and the extra qubits is unchanged in the pivot row
  have hout : ∀ c, c ∉ ps → c ≠ q → c ∉ Anc → (H₂ r).1 c = 0 ∧ (H₂ r).2 c = 0 := by
    intro c hc hcq hcA
    rw [(c3 r c hc hcq).1, (c3 r c hc hcq).2]
    by_cases hF : Frozen Anc qs r.val c
    · rcases hF with hA | ⟨t, ht, rfl⟩
      · exact absurd hA hcA
      · exact hI.col t ht r (fun h => by rw [h] at ht; exact lt_irrefl _ ht)
    · by_contra hs
      exact hc ((hmem c).mpr ⟨hF, hs, hcq⟩)
  refine ⟨fun c => ?_, c1.2, fun c hcA hcq => ?_⟩
  · by_cases hcq : c = q
    · rw [hcq]; exact c1.1
    by_cases hc : c ∈ ps
    · exact (c2 c hc).1
    by_cases hcA : c ∈ Anc
    · rw [(c3 r c hc hcq).1]; exact hI.anc r c hcA
    · exact (hout c hc hcq hcA).1
  · by_cases hc : c ∈ ps
    · exact (c2 c hc).2
    · exact (hout c hc hcq hcA).2

/-- Step 6 never fails: every other row has `I` or `Z` at the pivot. -/
theorem step6 (hI : Inv Anc qs r.val H) (hq : ¬ Frozen Anc qs r.val q) (hqs : Supp (H r) q)
    (hps : ps.Nodup) (hmem : ∀ p, p ∈ ps ↔ ¬ Frozen Anc qs r.val p ∧ Supp (H r) p ∧ p ≠ q) :
    let H₂ := clearAll r q ps fun i => toZ (entry (H r) q) q (H i)
    ∀ j, (H₂ j).1 q = 0 := by
  intro H₂ j
  obtain ⟨_, _, c3, _, c5⟩ := after_clear hI hq hqs hps hmem
  obtain ⟨s1, s2, s3⟩ := step5 hI hq hqs hps hmem
  have hqA : q ∉ Anc := (not_frozen hq).1
  refine x_zero_of_commute (Anc := Anc) (v := H₂ r) ?_ s1 s2 s3 ?_
  · rw [c5]; exact hI.comm j r
  · intro a ha
    have hap : a ∉ ps := fun h => ((hmem a).mp h).1 (Or.inl ha)
    have haq : a ≠ q := fun h => hqA (h ▸ ha)
    rw [(c3 j a hap haq).1]
    exact hI.anc j a ha

/-- One iteration extends the canonical part by row `r` with pivot `q`. -/
theorem pivotStep_spec (hI : Inv Anc qs r.val H) (hq : ¬ Frozen Anc qs r.val q) (hqs : Supp (H r) q)
    (hps : ps.Nodup) (hmem : ∀ p, p ∈ ps ↔ ¬ Frozen Anc qs r.val p ∧ Supp (H r) p ∧ p ≠ q) :
    Inv Anc (Function.update qs r q) (r.val + 1) (pivotStep r q ps H) := by
  obtain ⟨c1, c2, c3, c4, c5⟩ := after_clear hI hq hqs hps hmem
  obtain ⟨s1, s2, s3⟩ := step5 hI hq hqs hps hmem
  have x0 := step6 hI hq hqs hps hmem
  obtain ⟨hqA, hqT⟩ := not_frozen hq
  set H₂ := clearAll r q ps fun i => toZ (entry (H r) q) q (H i)
  have hP : pivotStep r q ps H = rowClear r q H₂ := rfl
  rw [hP]
  -- rows of the result
  have hrow_r : rowClear r q H₂ r = H₂ r := by simp [rowClear]
  have hrow : ∀ j, j ≠ r → rowClear r q H₂ j =
      if (H₂ j).2 q = 1 then H₂ j + H₂ r else H₂ j := by
    intro j hj
    simp only [rowClear, ne_eq, hj, not_false_eq_true, true_and, entry_eq_Z, x0 j]
  have hcomm : Commuting H₂ := fun i j => by rw [c5]; exact hI.comm i j
  have hlt : ∀ t : Fin k, t.val < r.val + 1 → t.val < r.val ∨ t = r := by
    intro t ht
    rcases Nat.lt_succ_iff_lt_or_eq.mp ht with h | h
    · exact Or.inl h
    · exact Or.inr (Fin.ext h)
  have hdone : ∀ t : Fin k, t.val < r.val → rowClear r q H₂ t = H t := by
    intro t ht
    have htr : t ≠ r := fun h => by rw [h] at ht; exact lt_irrefl _ ht
    rw [hrow t htr, c4 t ht]
    have : (H t).2 q = 0 := hI.pivZ0 t ht q hqA (Ne.symm (hqT t ht))
    simp [this]
  have hqs_ne : ∀ t : Fin k, t.val < r.val → Function.update qs r q t = qs t := by
    intro t ht
    exact Function.update_of_ne (fun h => by rw [h] at ht; exact lt_irrefl _ ht) _ _
  refine ⟨rowClear_commuting hcomm, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- ancillas keep no `x` bits
    intro i a ha
    have hap : a ∉ ps := fun h => ((hmem a).mp h).1 (Or.inl ha)
    have haq : a ≠ q := fun h => hqA (h ▸ ha)
    have hi : (H₂ i).1 a = 0 := by rw [(c3 i a hap haq).1]; exact hI.anc i a ha
    by_cases hir : i = r
    · rw [hir, hrow_r, ← hir]; exact hi
    · rw [hrow i hir]; split_ifs <;> simp [hi, s1 a]
  · intro t ht c
    rcases hlt t ht with ht | rfl
    · rw [hdone t ht]; exact hI.pivX t ht c
    · rw [hrow_r]; exact s1 c
  · intro t ht
    rcases hlt t ht with ht | rfl
    · rw [hdone t ht, hqs_ne t ht]; exact hI.pivZ t ht
    · rw [hrow_r, Function.update_self]; exact s2
  · intro t ht c hcA hct
    rcases hlt t ht with ht | rfl
    · rw [hdone t ht]; rw [hqs_ne t ht] at hct; exact hI.pivZ0 t ht c hcA hct
    · rw [hrow_r]; rw [Function.update_self] at hct; exact s3 c hcA hct
  · intro t ht i hit
    rcases hlt t ht with ht | rfl
    · rw [hqs_ne t ht]
      set c := qs t
      have hcA : c ∉ Anc := hI.notAnc t ht
      have hcq : c ≠ q := hqT t ht
      have hcps : c ∉ ps := fun h => ((hmem c).mp h).1 (Or.inr ⟨t, ht, rfl⟩)
      have hi : (H₂ i).1 c = 0 ∧ (H₂ i).2 c = 0 := by
        rw [(c3 i c hcps hcq).1, (c3 i c hcps hcq).2]; exact hI.col t ht i hit
      have hrc : (H₂ r).1 c = 0 ∧ (H₂ r).2 c = 0 := ⟨s1 c, s3 c hcA hcq⟩
      by_cases hir : i = r
      · rw [hir, hrow_r]; exact hrc
      · rw [hrow i hir]; split_ifs <;> simp [hi.1, hi.2, hrc.1, hrc.2]
    · rw [Function.update_self, hrow i hit]
      rcases zmod2_cases ((H₂ i).2 q) with h | h
      · simp [h, x0 i]
      · simp only [h, ↓reduceIte, Prod.fst_add, Prod.snd_add, Pi.add_apply, x0 i, s1 q, s2]
        exact ⟨rfl, by decide⟩
  · intro t ht
    rcases hlt t ht with ht | rfl
    · rw [hqs_ne t ht]; exact hI.notAnc t ht
    · rw [Function.update_self]; exact hqA

end Iteration

/-- The row swap of Step 1 keeps the invariant (both rows are not yet canonical). -/
theorem rowSwap_inv' {Anc : Finset (Fin n)} {qs : Fin k → Fin n} {r : ℕ} {H : Fin k → Bits n}
    (hI : Inv Anc qs r H) {a b : Fin k} (ha : r ≤ a.val) (hb : r ≤ b.val) :
    Inv Anc qs r (rowSwap a b H) := by
  have hfix : ∀ t : Fin k, t.val < r → Equiv.swap a b t = t := by
    intro t ht
    exact Equiv.swap_apply_of_ne_of_ne (fun h => by rw [h] at ht; omega)
      (fun h => by rw [h] at ht; omega)
  refine ⟨fun i j => hI.comm _ _, fun i a h => hI.anc _ a h, ?_, ?_, ?_, ?_, hI.notAnc⟩
  · intro t ht c; simp only [rowSwap, hfix t ht]; exact hI.pivX t ht c
  · intro t ht; simp only [rowSwap, hfix t ht]; exact hI.pivZ t ht
  · intro t ht c hcA hct; simp only [rowSwap, hfix t ht]; exact hI.pivZ0 t ht c hcA hct
  · intro t ht i hit
    simp only [rowSwap]
    refine hI.col t ht _ fun h => hit ?_
    rw [← hfix t ht, ← h, Equiv.swap_apply_self]

/-! ## The whole pivot loop -/

/-- A run of the pivot loop after `r` iterations, with any choices the heuristics can make: a pivot row
`b ≥ r` (swapped into place), a non-frozen pivot qubit `q` in its support, and the extra qubits `ps` in any
order. -/
inductive Run (Anc : Finset (Fin n)) (H₀ : Fin k → Bits n) :
    ℕ → (Fin k → Bits n) → (Fin k → Fin n) → Prop
  | start (qs : Fin k → Fin n) : Run Anc H₀ 0 H₀ qs
  | step {r : ℕ} {H : Fin k → Bits n} {qs : Fin k → Fin n} (hr : Run Anc H₀ r H qs)
      (ri b : Fin k) (hri : ri.val = r) (hb : r ≤ b.val) (q : Fin n) (ps : List (Fin n))
      (hq : ¬ Frozen Anc qs r q) (hqs : Supp (rowSwap ri b H ri) q) (hps : ps.Nodup)
      (hmem : ∀ p, p ∈ ps ↔ ¬ Frozen Anc qs r p ∧ Supp (rowSwap ri b H ri) p ∧ p ≠ q) :
      Run Anc H₀ (r + 1) (pivotStep ri q ps (rowSwap ri b H)) (Function.update qs ri q)

theorem run_inv {Anc : Finset (Fin n)} {H₀ : Fin k → Bits n} (hc : Commuting H₀)
    (hanc : ∀ i, ∀ a ∈ Anc, (H₀ i).1 a = 0) {r : ℕ} {H : Fin k → Bits n} {qs : Fin k → Fin n}
    (hrun : Run Anc H₀ r H qs) : Inv Anc qs r H := by
  induction hrun with
  | start qs =>
    exact ⟨hc, hanc, fun t ht => absurd ht (Nat.not_lt_zero _), fun t ht => absurd ht (Nat.not_lt_zero _),
      fun t ht => absurd ht (Nat.not_lt_zero _), fun t ht => absurd ht (Nat.not_lt_zero _),
      fun t ht => absurd ht (Nat.not_lt_zero _)⟩
  | step _ ri b hri hb q ps hq hqs hps hmem ih =>
    subst hri
    exact pivotStep_spec (rowSwap_inv' ih le_rfl hb) hq hqs hps hmem

/-- `eq:canon_goal`: after `k` iterations, every row `t` is `Z` on its own data qubit `qs t` plus `Z` entries
on ancillas, and the pivot qubits are distinct. -/
theorem run_canonical {Anc : Finset (Fin n)} {H₀ : Fin k → Bits n} (hc : Commuting H₀)
    (hanc : ∀ i, ∀ a ∈ Anc, (H₀ i).1 a = 0) {H : Fin k → Bits n} {qs : Fin k → Fin n}
    (hrun : Run Anc H₀ k H qs) :
    (∀ t : Fin k, (∀ c, (H t).1 c = 0) ∧ (H t).2 (qs t) = 1 ∧
      (∀ c, c ∉ Anc → c ≠ qs t → (H t).2 c = 0) ∧ qs t ∉ Anc) ∧ Function.Injective qs := by
  have hI := run_inv hc hanc hrun
  refine ⟨fun t => ⟨hI.pivX t t.2, hI.pivZ t t.2, hI.pivZ0 t t.2, hI.notAnc t t.2⟩, ?_⟩
  intro t t' h
  by_contra hne
  have h1 := (hI.col t t.2 t' (Ne.symm hne)).2
  rw [h, hI.pivZ t' t'.2] at h1
  exact one_ne_zero h1

end QLDPC.Surgery

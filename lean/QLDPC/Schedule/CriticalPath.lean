import QLDPC.Schedule.Reorder

/-!
# Critical-path depth, Kahn schedules and the greedy baseline (item 3)

The rotations are `0, ..., N-1` in sequence order; `anti i j` says rotations `i` and `j` anticommute
(`not sp.pauli_commutes`). The dependency DAG has an edge `i → j` iff `i < j` and `anti i j`.

Models (Python names, `critical_path_dp`):

* `dp`: the forward DP of `compute_asap_slots` / `compute_asap_alap_windows`,
  `dp[j] = 1 + max(dp[i] : i < j, anti i j)` (or `1`); `M0 = max(dp)`; ASAP slot `asap[j] = dp[j] - 1`;
* `dpRev`, `alap`: the reverse DP `dp_rev[j] = 1 + max(dp_rev[k] : j < k < N, anti j k)` and
  `alap[j] = M0 - dp_rev[j]`;
* `kahn`: `_deterministic_greedy_kahn_schedule`. At slot `s = 0, ..., M0-1` a ready node (all predecessors
  placed: `in_degree == 0`) is placed if it is forced (`alap == s`) or if it is optional (`alap > s`) and chosen.
  The `alpha` rule chooses the first `floor(alpha * len(optional))` optional nodes; here the choice is an
  arbitrary oracle `opt s j`, so the results hold for every `alpha` and every tie-breaking;
* `greedy`: `greedy_parallel_slots` (place `j` in the current slot if it commutes with every rotation already
  there, otherwise open a new slot).

Results:

* `chain_dp`, `Chain.le_dp`, `M0_eq_longest_chain`: `dp j` is the length of the longest anticommuting chain
  ending at `j`, so `M0` is the longest anticommuting chain;
* `dp_le_of_valid`, `M0_le_of_valid`: every valid schedule puts `j` no earlier than `asap j` and uses at least
  `M0` slots (`eq:depth_reduction`: `M0` is the minimum depth);
* `asap_valid`, `asap_lt_M0`, `asap_slot_nonempty`: the ASAP schedule is valid and fills exactly slots
  `0, ..., M0-1`;
* `asap_le_alap`, `alap_lt_M0`, `alap_lt_of_anti`: the windows `[asap, alap]` are non-empty, end before `M0`,
  and are ordered along every DAG edge;
* `kahnA_valid`, `kahnA_window`, `kahnA_lt_M0`, `kahnA_makespan`: every Kahn schedule places every node, is
  valid, stays inside the windows and uses exactly `M0` slots ("every Kahn candidate attains `M0`", `sec:kahn`);
  with `schedule_prod` (`Reorder`) it represents the original circuit;
* `greedy_valid`, `M0_le_greedy`: the greedy baseline is valid, so it never uses fewer than `M0` slots.

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Schedule

variable (anti : ℕ → ℕ → Prop) [DecidableRel anti]

/-! ## A sup over predecessors -/

private theorem attach_sup_ge {s : Finset ℕ} {p : ℕ → Prop} [DecidablePred p] {g : ℕ → ℕ} {x : ℕ}
    (hx : x ∈ s) (hp : p x) : g x ≤ s.attach.sup (fun y => if p y.1 then g y.1 else 0) := by
  have := Finset.le_sup (f := fun y : s => if p y.1 then g y.1 else 0) (Finset.mem_attach s ⟨x, hx⟩)
  simpa [hp] using this

private theorem attach_sup_cases (s : Finset ℕ) (p : ℕ → Prop) [DecidablePred p] (g : ℕ → ℕ) :
    s.attach.sup (fun y => if p y.1 then g y.1 else 0) = 0 ∨
      ∃ x ∈ s, p x ∧ s.attach.sup (fun y => if p y.1 then g y.1 else 0) = g x := by
  rcases s.attach.eq_empty_or_nonempty with h | h
  · left
    rw [h, Finset.sup_empty]
    rfl
  · obtain ⟨⟨x, hx⟩, _, hmax⟩ := Finset.exists_mem_eq_sup _ h (fun y : s => if p y.1 then g y.1 else 0)
    by_cases hp : p x
    · right
      exact ⟨x, hx, hp, by simpa [hp] using hmax⟩
    · left
      simpa [hp] using hmax

/-! ## Forward DP, `M0`, chains -/

/-- `dp j = 1 + max(dp i : i < j, anti i j)`, or `1` if `j` has no predecessor. -/
def dp : ℕ → ℕ
  | j => 1 + (Finset.range j).attach.sup fun i => if anti i.1 j then dp i.1 else 0
termination_by j => j
decreasing_by exact Finset.mem_range.mp i.2

theorem dp_eq (j : ℕ) :
    dp anti j = 1 + (Finset.range j).attach.sup fun i => if anti i.1 j then dp anti i.1 else 0 := by
  rw [dp]

theorem one_le_dp (j : ℕ) : 1 ≤ dp anti j := by
  rw [dp_eq]; omega

/-- Along a DAG edge `dp` strictly increases. -/
theorem dp_lt_of_anti {i j : ℕ} (hij : i < j) (h : anti i j) : dp anti i < dp anti j := by
  have := attach_sup_ge (g := dp anti) (p := fun i => anti i j) (Finset.mem_range.mpr hij) h
  rw [dp_eq anti j]
  omega

theorem dp_cases (j : ℕ) : dp anti j = 1 ∨ ∃ i < j, anti i j ∧ dp anti j = dp anti i + 1 := by
  rcases attach_sup_cases (Finset.range j) (fun i => anti i j) (dp anti) with h | ⟨i, hi, ha, h⟩
  · left; rw [dp_eq, h]
  · right; exact ⟨i, Finset.mem_range.mp hi, ha, by rw [dp_eq, h]; omega⟩

/-- `M0 = max(dp)` over the `N` rotations (`0` if there are none). -/
def M0 (N : ℕ) : ℕ := (Finset.range N).sup (dp anti)

theorem dp_le_M0 {N j : ℕ} (hj : j < N) : dp anti j ≤ M0 anti N :=
  Finset.le_sup (f := dp anti) (Finset.mem_range.mpr hj)

theorem exists_dp_eq_M0 {N : ℕ} (hN : 0 < N) : ∃ j < N, dp anti j = M0 anti N := by
  obtain ⟨j, hj, h⟩ := Finset.exists_mem_eq_sup (Finset.range N) ⟨0, Finset.mem_range.mpr hN⟩ (dp anti)
  exact ⟨j, Finset.mem_range.mp hj, h.symm⟩

/-- `Chain j k`: a chain `i₁ < i₂ < ... < i_k = j` of `k` rotations, consecutive ones anticommuting. -/
inductive Chain : ℕ → ℕ → Prop
  | single (j : ℕ) : Chain j 1
  | step {i j k : ℕ} : i < j → anti i j → Chain i k → Chain j (k + 1)

theorem Chain.le_dp {j k : ℕ} (h : Chain anti j k) : k ≤ dp anti j := by
  induction h with
  | single j => exact one_le_dp anti j
  | step hij ha _ ih => have := dp_lt_of_anti anti hij ha; omega

theorem chain_dp (j : ℕ) : Chain anti j (dp anti j) := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    rcases dp_cases anti j with h | ⟨i, hij, ha, h⟩
    · rw [h]; exact Chain.single j
    · rw [h]; exact Chain.step hij ha (ih i hij)

/-- `M0` is the length of the longest anticommuting chain. -/
theorem M0_eq_longest_chain {N : ℕ} (hN : 0 < N) :
    (∃ j < N, Chain anti j (M0 anti N)) ∧ ∀ j < N, ∀ k, Chain anti j k → k ≤ M0 anti N := by
  obtain ⟨j, hj, h⟩ := exists_dp_eq_M0 anti hN
  exact ⟨⟨j, hj, h ▸ chain_dp anti j⟩, fun j hj k hc => (hc.le_dp anti).trans (dp_le_M0 anti hj)⟩

/-! ## Lower bound for every valid schedule -/

/-- A valid schedule puts `j` no earlier than its ASAP slot `dp j - 1`. -/
theorem dp_le_of_valid {N : ℕ} {a : ℕ → ℕ} (hv : Valid N anti a) : ∀ j < N, dp anti j ≤ a j + 1 := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj
    rcases dp_cases anti j with h | ⟨i, hij, ha, h⟩
    · omega
    · have h1 := ih i hij (by omega)
      have h2 := hv i j hij hj ha
      omega

/-- A valid schedule needs at least `M0` slots. -/
theorem M0_le_of_valid {N m : ℕ} {a : ℕ → ℕ} (hv : Valid N anti a) (hm : ∀ j < N, a j < m) :
    M0 anti N ≤ m := by
  refine Finset.sup_le fun j hj => ?_
  have h1 := dp_le_of_valid anti hv j (Finset.mem_range.mp hj)
  have h2 := hm j (Finset.mem_range.mp hj)
  omega

/-! ## The ASAP schedule -/

/-- `asap[j] = dp[j] - 1`. -/
def asap (j : ℕ) : ℕ := dp anti j - 1

theorem asap_valid (N : ℕ) : Valid N anti (asap anti) := by
  intro i j hij _ ha
  have := dp_lt_of_anti anti hij ha
  have := one_le_dp anti i
  simp only [asap]
  omega

theorem asap_lt_M0 {N j : ℕ} (hj : j < N) : asap anti j < M0 anti N := by
  have := dp_le_M0 anti hj
  have := one_le_dp anti j
  simp only [asap]
  omega

/-- `dp j` takes every value `1, ..., dp j` at some `i ≤ j`. -/
theorem dp_attains (j : ℕ) : ∀ v, 1 ≤ v → v ≤ dp anti j → ∃ i ≤ j, dp anti i = v := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro v hv1 hv
    by_cases hvj : v = dp anti j
    · exact ⟨j, le_rfl, hvj.symm⟩
    · rcases dp_cases anti j with h | ⟨i, hij, _, h⟩
      · omega
      · obtain ⟨k, hk, hkv⟩ := ih i hij v hv1 (by omega)
        exact ⟨k, by omega, hkv⟩

/-- Every ASAP slot `0, ..., M0-1` is occupied. -/
theorem asap_slot_nonempty {N s : ℕ} (hs : s < M0 anti N) : ∃ j < N, asap anti j = s := by
  have hN : 0 < N := by
    rcases Nat.eq_zero_or_pos N with h | h
    · simp [M0, h] at hs
    · exact h
  obtain ⟨j, hj, hjM⟩ := exists_dp_eq_M0 anti hN
  obtain ⟨i, hi, hiv⟩ := dp_attains anti j (s + 1) (by omega) (by omega)
  exact ⟨i, by omega, by simp only [asap]; omega⟩

/-! ## Reverse DP and the ALAP windows -/

/-- `dpRev j = 1 + max(dpRev k : j < k < N, anti j k)`, or `1`. -/
def dpRev (N : ℕ) : ℕ → ℕ
  | j => 1 + (Finset.Ioo j N).attach.sup fun k => if anti j k.1 then dpRev N k.1 else 0
termination_by j => N - j
decreasing_by have := Finset.mem_Ioo.mp k.2; omega

theorem dpRev_eq (N j : ℕ) :
    dpRev anti N j = 1 + (Finset.Ioo j N).attach.sup fun k => if anti j k.1 then dpRev anti N k.1 else 0 := by
  rw [dpRev]

theorem one_le_dpRev (N j : ℕ) : 1 ≤ dpRev anti N j := by
  rw [dpRev_eq]; omega

theorem dpRev_lt_of_anti {N j k : ℕ} (hjk : j < k) (hkN : k < N) (h : anti j k) :
    dpRev anti N k < dpRev anti N j := by
  have := attach_sup_ge (g := dpRev anti N) (p := fun k => anti j k) (Finset.mem_Ioo.mpr ⟨hjk, hkN⟩) h
  rw [dpRev_eq anti N j]
  omega

theorem dpRev_cases (N j : ℕ) :
    dpRev anti N j = 1 ∨ ∃ k, j < k ∧ k < N ∧ anti j k ∧ dpRev anti N j = dpRev anti N k + 1 := by
  rcases attach_sup_cases (Finset.Ioo j N) (fun k => anti j k) (dpRev anti N) with h | ⟨k, hk, ha, h⟩
  · left; rw [dpRev_eq, h]
  · right
    obtain ⟨h1, h2⟩ := Finset.mem_Ioo.mp hk
    exact ⟨k, h1, h2, ha, by rw [dpRev_eq, h]; omega⟩

/-- The longest chain through `j` is at most `M0`. -/
theorem dp_add_dpRev_le {N : ℕ} (j : ℕ) (hj : j < N) : dp anti j + dpRev anti N j ≤ M0 anti N + 1 := by
  rcases dpRev_cases anti N j with h | ⟨k, hjk, hkN, ha, h⟩
  · have := dp_le_M0 anti hj; omega
  · have ih := dp_add_dpRev_le k hkN
    have := dp_lt_of_anti anti hjk ha
    omega
termination_by N - j

/-- `alap[j] = M0 - dp_rev[j]`. -/
def alap (N j : ℕ) : ℕ := M0 anti N - dpRev anti N j

theorem asap_le_alap {N j : ℕ} (hj : j < N) : asap anti j ≤ alap anti N j := by
  have := dp_add_dpRev_le anti j hj
  simp only [asap, alap]
  omega

theorem alap_lt_M0 {N j : ℕ} (hj : j < N) : alap anti N j < M0 anti N := by
  have := dp_le_M0 anti hj
  have := one_le_dp anti j
  have := one_le_dpRev anti N j
  simp only [alap]
  omega

theorem alap_lt_of_anti {N i j : ℕ} (hij : i < j) (hjN : j < N) (h : anti i j) :
    alap anti N i < alap anti N j := by
  have := dpRev_lt_of_anti anti hij hjN h
  have := dp_add_dpRev_le anti (N := N) i (by omega)
  have := one_le_dp anti i
  simp only [alap]
  omega

/-! ## Kahn schedules -/

/-- All predecessors of `j` are placed (`in_degree[j] == 0`). -/
def Ready (st : ℕ → Option ℕ) (j : ℕ) : Prop := ∀ i < j, anti i j → (st i).isSome

instance (st : ℕ → Option ℕ) (j : ℕ) : Decidable (Ready anti st j) := by
  unfold Ready; infer_instance

/-- The placements of `_deterministic_greedy_kahn_schedule` before slot `s` (`some t`: placed in slot `t`).
At slot `s` a ready node is placed if it is forced (`alap = s`), or optional (`alap > s`) and chosen by
`opt s j`. -/
def kahn (N : ℕ) (opt : ℕ → ℕ → Bool) : ℕ → ℕ → Option ℕ
  | 0 => fun _ => none
  | s + 1 => fun j =>
    match kahn N opt s j with
    | some t => some t
    | none =>
      if j < N ∧ Ready anti (kahn N opt s) j ∧
          (alap anti N j = s ∨ (s < alap anti N j ∧ opt s j = true))
      then some s else none

variable {anti}

theorem kahn_succ_of_some {N : ℕ} {opt : ℕ → ℕ → Bool} {s j t : ℕ} (h : kahn anti N opt s j = some t) :
    kahn anti N opt (s + 1) j = some t := by
  simp [kahn, h]

theorem kahn_mono {N : ℕ} {opt : ℕ → ℕ → Bool} {s s' j t : ℕ} (hss : s ≤ s')
    (h : kahn anti N opt s j = some t) : kahn anti N opt s' j = some t := by
  induction s', hss using Nat.le_induction with
  | base => exact h
  | succ s' _ ih => exact kahn_succ_of_some ih

/-- A node placed in slot `t` was ready at slot `t`. -/
theorem kahn_spec {N : ℕ} {opt : ℕ → ℕ → Bool} {s j t : ℕ} (h : kahn anti N opt s j = some t) :
    t < s ∧ j < N ∧ Ready anti (kahn anti N opt t) j := by
  induction s generalizing t with
  | zero => simp [kahn] at h
  | succ s ih =>
    cases hs : kahn anti N opt s j with
    | some t' =>
      have := kahn_succ_of_some hs
      rw [h] at this
      obtain rfl : t = t' := Option.some.inj this
      obtain ⟨h1, h2, h3⟩ := ih hs
      exact ⟨by omega, h2, h3⟩
    | none =>
      simp only [kahn, hs] at h
      split_ifs at h with hc
      obtain rfl := Option.some.inj h
      exact ⟨by omega, hc.1, hc.2.1⟩

/-- Every node is placed by its ALAP slot. -/
theorem kahn_placed {N : ℕ} (opt : ℕ → ℕ → Bool) :
    ∀ j < N, ∃ t ≤ alap anti N j, kahn anti N opt (alap anti N j + 1) j = some t := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj
    cases hs : kahn anti N opt (alap anti N j) j with
    | some t =>
      exact ⟨t, (kahn_spec hs).1.le, kahn_succ_of_some hs⟩
    | none =>
      refine ⟨alap anti N j, le_rfl, ?_⟩
      have hready : Ready anti (kahn anti N opt (alap anti N j)) j := by
        intro i hij ha
        obtain ⟨t, _, ht⟩ := ih i hij (by omega)
        have hlt := alap_lt_of_anti anti hij hj ha
        rw [kahn_mono (by omega) ht]
        rfl
      simp [kahn, hs, hj, hready]

variable (anti) in
/-- The final Kahn assignment (`assignment[j]`). -/
def kahnA (N : ℕ) (opt : ℕ → ℕ → Bool) (j : ℕ) : ℕ := (kahn anti N opt (M0 anti N) j).getD 0

theorem kahn_final {N : ℕ} (opt : ℕ → ℕ → Bool) {j : ℕ} (hj : j < N) :
    kahn anti N opt (M0 anti N) j = some (kahnA anti N opt j) ∧ kahnA anti N opt j ≤ alap anti N j := by
  obtain ⟨t, ht, h⟩ := kahn_placed (anti := anti) opt j hj
  have hM := alap_lt_M0 anti hj
  have h' := kahn_mono (show alap anti N j + 1 ≤ M0 anti N by omega) h
  simp [kahnA, h', ht]

/-- Every Kahn schedule is valid. -/
theorem kahnA_valid (N : ℕ) (opt : ℕ → ℕ → Bool) : Valid N anti (kahnA anti N opt) := by
  intro i j hij hjN ha
  have hj := (kahn_final (anti := anti) opt hjN).1
  obtain ⟨_, _, hready⟩ := kahn_spec hj
  obtain ⟨t', ht'⟩ := Option.isSome_iff_exists.mp (hready i hij ha)
  obtain ⟨hlt, _, _⟩ := kahn_spec ht'
  have hi := kahn_mono (kahn_spec hj).1.le ht'
  rw [(kahn_final (anti := anti) opt (by omega : i < N)).1] at hi
  rw [Option.some.inj hi]
  exact hlt

/-- Every Kahn schedule places each node inside its window `[asap, alap]`. -/
theorem kahnA_window {N : ℕ} (opt : ℕ → ℕ → Bool) {j : ℕ} (hj : j < N) :
    asap anti j ≤ kahnA anti N opt j ∧ kahnA anti N opt j ≤ alap anti N j := by
  have := dp_le_of_valid anti (kahnA_valid N opt) j hj
  exact ⟨by simp only [asap]; omega, (kahn_final (anti := anti) opt hj).2⟩

theorem kahnA_lt_M0 {N : ℕ} (opt : ℕ → ℕ → Bool) {j : ℕ} (hj : j < N) : kahnA anti N opt j < M0 anti N :=
  lt_of_le_of_lt (kahn_final (anti := anti) opt hj).2 (alap_lt_M0 anti hj)

/-- Every Kahn schedule uses exactly `M0` slots. -/
theorem kahnA_makespan {N : ℕ} (hN : 0 < N) (opt : ℕ → ℕ → Bool) :
    (∀ j < N, kahnA anti N opt j < M0 anti N) ∧ ∃ j < N, kahnA anti N opt j + 1 = M0 anti N := by
  refine ⟨fun j hj => kahnA_lt_M0 opt hj, ?_⟩
  obtain ⟨j, hj, h⟩ := exists_dp_eq_M0 anti hN
  have h1 := dp_le_of_valid anti (kahnA_valid N opt) j hj
  have h2 := kahnA_lt_M0 (anti := anti) opt hj
  exact ⟨j, hj, by omega⟩

/-! ## The greedy baseline -/

/-- State of `greedy_parallel_slots`: current slot, its members, and the slot of each placed rotation. -/
structure GState where
  cur : ℕ
  members : List ℕ
  slot : ℕ → ℕ

variable (anti) in
/-- Place `j`: in the current slot if it commutes with every member, otherwise in a new slot. -/
def greedyStep (st : GState) (j : ℕ) : GState :=
  if ∀ i ∈ st.members, ¬ anti i j then ⟨st.cur, st.members ++ [j], Function.update st.slot j st.cur⟩
  else ⟨st.cur + 1, [j], Function.update st.slot j (st.cur + 1)⟩

variable (anti) in
/-- `greedy_parallel_slots` on the rotations `0, ..., N-1`. -/
def greedy (N : ℕ) : GState := (List.range N).foldl (greedyStep anti) ⟨0, [], fun _ => 0⟩

private def GInv (m : ℕ) (st : GState) : Prop :=
  (∀ i < m, st.slot i ≤ st.cur) ∧ (∀ i < m, st.slot i = st.cur → i ∈ st.members) ∧
    ∀ i j, i < j → j < m → anti i j → st.slot i < st.slot j

private theorem greedy_inv (m : ℕ) : GInv (anti := anti) m (greedy anti m) := by
  induction m with
  | zero => exact ⟨by simp, by simp, by simp⟩
  | succ m ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    have hfold : greedy anti (m + 1) = greedyStep anti (greedy anti m) m := by
      simp [greedy, List.range_succ, List.foldl_append]
    rw [hfold]
    set st := greedy anti m
    unfold greedyStep
    split_ifs with hfit
    · simp only [GInv]
      refine ⟨fun i hi => ?_, fun i hi hc => ?_, fun i j hij hj ha => ?_⟩
      · by_cases him : i = m
        · subst him; simp
        · rw [Function.update_of_ne him]; exact h1 i (by omega)
      · by_cases him : i = m
        · subst him; simp
        · rw [Function.update_of_ne him] at hc
          exact List.mem_append_left _ (h2 i (by omega) hc)
      · have hi : i ≠ m := by omega
        rw [Function.update_of_ne hi]
        by_cases hjm : j = m
        · subst hjm
          rw [Function.update_self]
          rcases Nat.lt_or_ge (st.slot i) st.cur with hlt | hge
          · exact hlt
          · exact absurd ha (hfit i (h2 i hij (le_antisymm (h1 i hij) hge)))
        · rw [Function.update_of_ne hjm]; exact h3 i j hij (by omega) ha
    · simp only [GInv]
      refine ⟨fun i hi => ?_, fun i hi hc => ?_, fun i j hij hj ha => ?_⟩
      · by_cases him : i = m
        · subst him; simp
        · rw [Function.update_of_ne him]; have := h1 i (by omega); omega
      · by_cases him : i = m
        · subst him; simp
        · rw [Function.update_of_ne him] at hc; have := h1 i (by omega); omega
      · have hi : i ≠ m := by omega
        rw [Function.update_of_ne hi]
        by_cases hjm : j = m
        · subst hjm
          rw [Function.update_self]
          have := h1 i hij; omega
        · rw [Function.update_of_ne hjm]; exact h3 i j hij (by omega) ha

/-- The greedy baseline is a valid schedule. -/
theorem greedy_valid (N : ℕ) : Valid N anti (greedy anti N).slot :=
  fun i j hij hj ha => (greedy_inv N).2.2 i j hij hj ha

/-- The greedy baseline uses `cur + 1` slots, never fewer than `M0`. -/
theorem M0_le_greedy (N : ℕ) : M0 anti N ≤ (greedy anti N).cur + 1 :=
  M0_le_of_valid anti (greedy_valid N) fun j hj => Nat.lt_succ_of_le ((greedy_inv N).1 j hj)

end QLDPC.Schedule

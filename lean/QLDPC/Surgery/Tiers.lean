import Mathlib.Tactic

/-!
# Surgery tiers of a commuting clique (item 6)

A clique of `k` Pauli rows on `n` qubits (data and ancilla alike) is a pair of binary matrices: row `i` is
`(u_i | v_i)`, and the letter on qubit `q` is `I, X, Z, Y` for `(u, v) = (0,0), (1,0), (0,1), (1,1)`
(`canonicalization.pauli_entry`).

Definitions follow the Python code:

* `Commuting`      `canonicalization.validate_commuting`: `u_i . v_j + u_j . v_i = 0` for every pair `i < j`;
* `Disjoint`       tier 0, `max_load <= 1` in `surgery_tiers.classify_clique_tier`;
* `SameOnOverlap`  tier 1, `max_diversity <= 1`;
* `Regular`        tier 2, `canonicalization.is_regular`: `u_i . v_j = 0` for every ordered pair `i != j`;
* `classify`       the order of checks in `classify_clique_tier`: invalid if not commuting, then tier 0, 1,
  2, and tier 3 otherwise.

Results:

* `disjoint_iff_load_le_one`, `sameOnOverlap_iff_diversity_le_one`: the counting checks of the Python code
  are exactly the criteria of Definition 1;
* `Disjoint.regular`, `Regular.commuting`, `SameOnOverlap.commuting`, `Disjoint.sameOnOverlap`: every tier
  criterion implies that the clique commutes, and tier 0 implies tier 1;
* `classify_eq_*_iff`: the classifier returns the lowest tier whose criterion holds;
* `tier_table`, `tier_table_t_T`, `exTier1_not_regular`: the two-member examples of the paper's tier table
  (data qubits only), with their `t` (active qubits) and `T` (total Pauli weight), and the fact that a
  tier-1 clique need not be regular.

Paper: `def:clique_tier`, `tab:clique_tier_examples`.

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Surgery

/-- A clique of `k` Pauli rows on `n` qubits, in binary symplectic form. -/
structure Clique (k n : ℕ) where
  u : Fin k → Fin n → ZMod 2
  v : Fin k → Fin n → ZMod 2

/-- The surgery tier returned by the classifier. -/
inductive Tier
  | invalid
  | t0
  | t1
  | t2
  | t3
  deriving DecidableEq, Repr

namespace Clique

variable {k n : ℕ} (c : Clique k n)

/-- The binary pair `(x, z)` of row `i` on qubit `q`. -/
def entry (i : Fin k) (q : Fin n) : ZMod 2 × ZMod 2 := (c.u i q, c.v i q)

/-- Row `i` acts non-trivially on qubit `q`. -/
def Active (i : Fin k) (q : Fin n) : Prop := c.entry i q ≠ (0, 0)

instance (i : Fin k) (q : Fin n) : Decidable (c.Active i q) := by unfold Active; infer_instance

/-- `u_i . v_j` (mod 2). -/
def cross (i j : Fin k) : ZMod 2 := ∑ q, c.u i q * c.v j q

/-- Pairwise commutation (`validate_commuting`). -/
def Commuting : Prop := ∀ i j : Fin k, i < j → c.cross i j + c.cross j i = 0

/-- Tier 0 criterion: no qubit is acted on by two different rows. -/
def Disjoint : Prop := ∀ (q : Fin n) (i j : Fin k), c.Active i q → c.Active j q → i = j

/-- Tier 1 criterion: on every qubit, all rows acting there apply the same Pauli. -/
def SameOnOverlap : Prop :=
  ∀ (q : Fin n) (i j : Fin k), c.Active i q → c.Active j q → c.entry i q = c.entry j q

/-- Tier 2 criterion (`is_regular`): `u_i . v_j = 0` for every ordered pair `i != j`. -/
def Regular : Prop := ∀ i j : Fin k, i ≠ j → c.cross i j = 0

instance : Decidable c.Commuting := by unfold Commuting; infer_instance
instance : Decidable c.Disjoint := by unfold Disjoint; infer_instance
instance : Decidable c.SameOnOverlap := by unfold SameOnOverlap; infer_instance
instance : Decidable c.Regular := by unfold Regular; infer_instance

/-- The classifier, with the checks in the order of `classify_clique_tier`. -/
def classify : Tier :=
  if ¬ c.Commuting then .invalid
  else if c.Disjoint then .t0
  else if c.SameOnOverlap then .t1
  else if c.Regular then .t2
  else .t3

/-! ## The counting checks of the Python code -/

/-- `per_qubit_loads`: the number of rows acting on qubit `q`. -/
def load (q : Fin n) : ℕ := (Finset.univ.filter (fun i => c.Active i q)).card

/-- `per_qubit_pauli_type_sets`: the number of distinct non-identity letters on qubit `q`. -/
def diversity (q : Fin n) : ℕ :=
  ((Finset.univ.filter (fun i => c.Active i q)).image (fun i => c.entry i q)).card

/-- `max_load <= 1` is exactly the tier-0 criterion. -/
theorem disjoint_iff_load_le_one : c.Disjoint ↔ ∀ q, c.load q ≤ 1 := by
  simp only [Disjoint, load, Finset.card_le_one, Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · intro h q i hi j hj
    exact h q i j hi hj
  · intro h q i j hi hj
    exact h q i hi j hj

/-- `max_diversity <= 1` is exactly the tier-1 criterion. -/
theorem sameOnOverlap_iff_diversity_le_one : c.SameOnOverlap ↔ ∀ q, c.diversity q ≤ 1 := by
  simp only [SameOnOverlap, diversity, Finset.card_le_one, Finset.forall_mem_image,
    Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · intro h q i hi j hj
    exact h q i j hi hj
  · intro h q i j hi hj
    exact h q hi hj

/-! ## Every tier criterion implies commutation -/

private theorem pointwise_disjoint : ∀ a b a' b' : ZMod 2,
    ((a, b) ≠ (0, 0) → (a', b') ≠ (0, 0) → False) → a * b' = 0 := by
  decide

private theorem pointwise_same : ∀ a b a' b' : ZMod 2,
    ((a, b) ≠ (0, 0) → (a', b') ≠ (0, 0) → (a, b) = (a', b')) → a * b' + a' * b = 0 := by
  decide

theorem Regular.commuting {c : Clique k n} (h : c.Regular) : c.Commuting := by
  intro i j hij
  rw [h i j hij.ne, h j i hij.ne', add_zero]

theorem Disjoint.regular {c : Clique k n} (h : c.Disjoint) : c.Regular := by
  intro i j hij
  apply Finset.sum_eq_zero
  intro q _
  exact pointwise_disjoint (c.u i q) (c.v i q) (c.u j q) (c.v j q)
    (fun ai aj => hij (h q i j ai aj))

theorem Disjoint.commuting {c : Clique k n} (h : c.Disjoint) : c.Commuting :=
  h.regular.commuting

theorem Disjoint.sameOnOverlap {c : Clique k n} (h : c.Disjoint) : c.SameOnOverlap := by
  intro q i j ai aj
  rw [h q i j ai aj]

theorem SameOnOverlap.commuting {c : Clique k n} (h : c.SameOnOverlap) : c.Commuting := by
  intro i j _
  unfold cross
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_eq_zero
  intro q _
  exact pointwise_same (c.u i q) (c.v i q) (c.u j q) (c.v j q) (fun ai aj => h q i j ai aj)

/-! ## The classifier returns the lowest tier whose criterion holds -/

theorem classify_eq_invalid_iff : c.classify = .invalid ↔ ¬ c.Commuting := by
  unfold classify
  split_ifs <;> simp_all

theorem classify_eq_t0_iff : c.classify = .t0 ↔ c.Disjoint := by
  have h0 := @Disjoint.commuting k n c
  unfold classify
  split_ifs <;> simp_all

theorem classify_eq_t1_iff : c.classify = .t1 ↔ c.SameOnOverlap ∧ ¬ c.Disjoint := by
  have h1 := @SameOnOverlap.commuting k n c
  unfold classify
  split_ifs <;> simp_all

theorem classify_eq_t2_iff : c.classify = .t2 ↔ c.Regular ∧ ¬ c.SameOnOverlap := by
  have h2 := @Regular.commuting k n c
  have h01 := @Disjoint.sameOnOverlap k n c
  unfold classify
  split_ifs <;> simp_all

theorem classify_eq_t3_iff :
    c.classify = .t3 ↔ c.Commuting ∧ ¬ c.Regular ∧ ¬ c.SameOnOverlap := by
  have h01 := @Disjoint.sameOnOverlap k n c
  unfold classify
  split_ifs <;> simp_all

/-! ## The paper's tier table -/

/-- `t`: the number of qubits some row acts on. -/
def activeQubits : ℕ := (Finset.univ.filter (fun q => ∃ i, c.Active i q)).card

/-- `T`: the total Pauli weight (number of non-identity entries). -/
def totalWeight : ℕ := ∑ i, (Finset.univ.filter (fun q => c.Active i q)).card

end Clique

/-- `{X1 I2, I1 X2}` -/
def exTier0 : Clique 2 2 := ⟨![![1, 0], ![0, 1]], ![![0, 0], ![0, 0]]⟩
/-- `{Y1 I2, Y1 X2}` -/
def exTier1 : Clique 2 2 := ⟨![![1, 0], ![1, 1]], ![![1, 0], ![1, 0]]⟩
/-- `{X1 X2, Z1 Z2}` -/
def exTier2 : Clique 2 2 := ⟨![![1, 1], ![0, 0]], ![![0, 0], ![1, 1]]⟩
/-- `{X1 Z2, Z1 X2}` -/
def exTier3 : Clique 2 2 := ⟨![![1, 0], ![0, 1]], ![![0, 1], ![1, 0]]⟩

/-- The paper's tier table: each example lands in its tier. -/
theorem tier_table :
    exTier0.classify = .t0 ∧ exTier1.classify = .t1 ∧
    exTier2.classify = .t2 ∧ exTier3.classify = .t3 := by
  decide

/-- The `t` and `T` columns of the paper's tier table (data qubits only). -/
theorem tier_table_t_T :
    (exTier0.activeQubits, exTier0.totalWeight) = (2, 2) ∧
    (exTier1.activeQubits, exTier1.totalWeight) = (2, 3) ∧
    (exTier2.activeQubits, exTier2.totalWeight) = (2, 4) ∧
    (exTier3.activeQubits, exTier3.totalWeight) = (2, 4) := by
  decide

/-- A tier-1 clique need not be regular: the `Y` overlap gives `u_1 . v_2 = 1`. -/
theorem exTier1_not_regular : ¬ exTier1.Regular := by
  decide

end QLDPC.Surgery

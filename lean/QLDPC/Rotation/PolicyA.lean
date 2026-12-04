import QLDPC.Rotation.Rewrite

/-!
# Policy A: moving every Clifford to the end preserves the circuit (item 2)

Models: `efficient_policy_a.run_efficient_policy_a`. One left-to-right pass over the first-pass sequence: a Clifford
rotation (quarter-turn or Pauli rotation) is absorbed into the frame (`CliffordFrame.absorb`) and appended to the
Clifford tail; a T-like rotation `R_P(φ)` has its axis conjugated through the frame (`conjugate_pauli`) and is emitted
as `R_W(±φ)` (angle negated when the phase is `2`). The output is `t_output + clifford_tail`.
Paper: Section II, Step 3.

Sequences are in circuit order: `[g_1, ..., g_m]` is the operator `g_m ⋯ g_1` (`seqOp`).

Results:

* `conjugatePauli_phase`: the conjugated T-like axis always has phase `0` or `2` (the `verify_hermitian`
  assertion cannot fire);
* `policyA_correct`: `t_output + clifford_tail` is the same operator as the input sequence, for every sequence
  of T-like and Clifford rotations (`policyA_split`: input = Clifford tail after the conjugated T-likes).

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Rotation

open QLDPC.Pauli Real

variable {n : ℕ}

/-- A rotation of the first-pass sequence, as Policy A sees it. -/
inductive PGate (n : ℕ)
  /-- A T-like rotation `R_q(φ)` (`angle_classification == T_LIKE`): conjugated and emitted. -/
  | tlike (q : Word n) (φ : ℝ)
  /-- A Clifford rotation (quarter-turn or Pauli rotation): absorbed into the frame. -/
  | cliff (c : CliffordRot n)

/-- The operator of one rotation. -/
noncomputable def PGate.op : PGate n → Op n
  | .tlike q φ => rot (toMatrix q) φ
  | .cliff c => c.op

/-- The operator of a sequence in circuit order. -/
noncomputable def seqOp (l : List (PGate n)) : Op n := l.foldl (fun U g => g.op * U) 1

theorem foldl_op (l : List (PGate n)) (U : Op n) :
    l.foldl (fun U g => g.op * U) U = seqOp l * U := by
  induction l generalizing U with
  | nil => simp [seqOp]
  | cons g l ih =>
    simp only [List.foldl_cons, seqOp] at ih ⊢
    rw [ih, ih (g.op * 1), mul_one, mul_assoc]

theorem seqOp_append (l₁ l₂ : List (PGate n)) : seqOp (l₁ ++ l₂) = seqOp l₂ * seqOp l₁ := by
  rw [seqOp, List.foldl_append, foldl_op]
  rfl

/-- The state of `run_efficient_policy_a`: the frame, the emitted T-likes `(axis, angle)`, the Clifford tail. -/
structure PAState (n : ℕ) where
  frame : Tableau n
  tOut : List (Word n × ℝ)
  tail : List (CliffordRot n)

/-- One step of the loop of `run_efficient_policy_a`. -/
def paStep (s : PAState n) : PGate n → PAState n
  | .tlike q φ =>
    ⟨s.frame, s.tOut ++ [((conjugatePauli s.frame q).2,
      if (conjugatePauli s.frame q).1 = 0 then φ else -φ)], s.tail⟩
  | .cliff c => ⟨s.frame.absorbRot c, s.tOut, s.tail ++ [c]⟩

/-- `run_efficient_policy_a`. -/
def policyA (l : List (PGate n)) : PAState n := l.foldl paStep ⟨Tableau.identity, [], []⟩

/-- `final_sequence = t_output + clifford_tail`. -/
def finalSeq (s : PAState n) : List (PGate n) :=
  s.tOut.map (fun x => PGate.tlike x.1 x.2) ++ s.tail.map PGate.cliff

/-! ## The phase of a conjugated axis -/

private theorem cpStep_fst_lt (T : Tableau n) {acc : SWord n} (h : acc.1 < 4) (j : Fin n) (l : Letter) :
    (cpStep T acc j l).1 < 4 := by
  simp only [cpStep]
  split_ifs <;> (try simp only [swMul]) <;> first | exact Nat.mod_lt _ (by norm_num) | omega

private theorem foldl_cpStep_lt (T : Tableau n) (q : Word n) :
    ∀ (L : List (Fin n)) (acc : SWord n), acc.1 < 4 →
      (L.foldl (fun acc j => cpStep T acc j (q j)) acc).1 < 4 := by
  intro L
  induction L with
  | nil => intro acc h; exact h
  | cons j L ih => intro acc h; exact ih _ (cpStep_fst_lt T h j (q j))

private theorem scalar_of_smul_one {c : ℂ} (h : c • (1 : Op n) = 1) : c = 1 := by
  have := congrFun (congrFun h (fun _ => 0)) (fun _ => 0)
  simpa using this

/-- The conjugated axis is Hermitian: its phase is `0` or `2` (`verify_hermitian`). -/
theorem conjugatePauli_phase {T : Tableau n} {U V : Op n} (hT : Represents T U V) (q : Word n) :
    (conjugatePauli T q).1 = 0 ∨ (conjugatePauli T q).1 = 2 := by
  have hlt : (conjugatePauli T q).1 < 4 :=
    foldl_cpStep_lt T q (List.finRange n) (0, fun _ => Letter.I) (by norm_num)
  have hVU : V * U = 1 := mul_eq_one_comm.mp hT.1
  have hsq : smat (conjugatePauli T q) * smat (conjugatePauli T q) = 1 := by
    rw [conjugatePauli_spec hT]
    calc V * toMatrix q * U * (V * toMatrix q * U) = V * toMatrix q * (U * V) * toMatrix q * U := by
          simp only [mul_assoc]
      _ = 1 := by rw [hT.1, mul_one, mul_assoc V, toMatrix_mul_self, mul_one, hVU]
  simp only [smat] at hsq
  rw [smul_mul_smul_comm, toMatrix_mul_self, ← pow_add] at hsq
  have h2p := scalar_of_smul_one hsq
  rw [← two_mul, pow_mul, Complex.I_sq] at h2p
  obtain ⟨r, hr⟩ := (neg_one_pow_eq_one_iff_even (by norm_num)).mp h2p
  omega

/-- The emitted rotation is the conjugated rotation: `R_{C⁻¹PC}(φ) = R_W(±φ)`. -/
theorem rot_conjugated {T : Tableau n} {U V : Op n} (hT : Represents T U V) (q : Word n) (φ : ℝ) :
    rot (V * toMatrix q * U) φ =
      rot (toMatrix (conjugatePauli T q).2) (if (conjugatePauli T q).1 = 0 then φ else -φ) := by
  rw [← conjugatePauli_spec hT, smat]
  rcases conjugatePauli_phase hT q with h | h
  · rw [h]; simp
  · rw [h]; simp [Complex.I_sq, rot_neg_axis]

/-! ## Correctness -/

/-- The invariant: the frame holds the Clifford tail `C`, and the sequence so far is `C · (emitted T-likes)`. -/
def PAInv (s : PAState n) (U : Op n) : Prop :=
  Represents s.frame (circuitOp s.tail) (circuitInv s.tail) ∧
    U = circuitOp s.tail * seqOp (s.tOut.map fun x => PGate.tlike x.1 x.2)

theorem circuitInv_append (cs : List (CliffordRot n)) (c : CliffordRot n) :
    circuitInv (cs ++ [c]) = circuitInv cs * c.opInv := by
  simp [circuitInv, List.foldl_append]

theorem paStep_inv {s : PAState n} {U : Op n} (h : PAInv s U) (g : PGate n) :
    PAInv (paStep s g) (g.op * U) := by
  obtain ⟨hR, hU⟩ := h
  cases g with
  | tlike q φ =>
    refine ⟨hR, ?_⟩
    simp only [paStep, PGate.op, List.map_append, List.map_cons, List.map_nil, seqOp_append]
    rw [hU, ← mul_assoc, rot_mul_conj _ _ _ hR.1, rot_conjugated hR, mul_assoc]
    simp [seqOp, PGate.op]
  | cliff c =>
    refine ⟨?_, ?_⟩
    · simp only [paStep, circuitOp_append, circuitInv_append]
      exact absorbRot_spec hR c
    · simp only [paStep, PGate.op, circuitOp_append]
      rw [hU, mul_assoc]

theorem foldl_paStep_inv (l : List (PGate n)) :
    ∀ (s : PAState n) (U : Op n), PAInv s U →
      PAInv (l.foldl paStep s) (l.foldl (fun U g => g.op * U) U) := by
  induction l with
  | nil => intro s U h; exact h
  | cons g l ih => intro s U h; exact ih _ _ (paStep_inv h g)

/-- The input sequence equals the Clifford tail applied after the conjugated T-likes. -/
theorem policyA_split (l : List (PGate n)) :
    seqOp l = circuitOp (policyA l).tail *
      seqOp ((policyA l).tOut.map fun x => PGate.tlike x.1 x.2) := by
  have h0 : PAInv (⟨Tableau.identity, [], []⟩ : PAState n) 1 :=
    ⟨represents_identity, by simp [circuitOp, seqOp]⟩
  exact (foldl_paStep_inv l _ _ h0).2

/-- Policy A is correct: `final_sequence = t_output + clifford_tail` is the same circuit as the input. -/
theorem policyA_correct (l : List (PGate n)) : seqOp (finalSeq (policyA l)) = seqOp l := by
  rw [finalSeq, seqOp_append, policyA_split l]
  congr 1
  simp [seqOp, circuitOp, List.foldl_map, PGate.op]

end QLDPC.Rotation

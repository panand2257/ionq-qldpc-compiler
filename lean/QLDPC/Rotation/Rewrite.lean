import QLDPC.Pauli.Clifford

/-!
# Moving a Clifford quarter-turn past a rotation (item 2)

Rotations are `rot P θ = P_θ = exp(-iθP)` (`Pauli.Clifford`; the code's `qiskit_angle` is `2θ`, and a negated
axis is stored as a negated angle). A sequence is in circuit order: `[g_1, g_2]` is the operator `g_2 g_1`. So the
rewrite `[C, R] → [R', C]` of `commute_clifford_ppr_right` is the identity `R C = C R'`.

Models: `second_pass_commutation.commute_clifford_ppr_right` (Rules 1.1, 1.2) and
`second_pass_commutation.commute_clifford_pair_right` (Rules 2.1, 2.2, implemented as three Rule 1 steps,
innermost first). Paper: `eq:single_commute`, `eq:double_commute`.

Results:

* `rot_mul_conj`: `R_Q(φ) C = C R_{C⁻¹QC}(φ)` for any invertible `C` (the identity behind every rewrite);
* `rule11`, `rule12`: Rules 1.1 and 1.2 for operators: a commuting rotation passes unchanged; an anticommuting
  one becomes `R_{i^{b} P Q}(φ)` with `b = 1` for a `+π/2` quarter-turn and `b = 3` for `-π/2`;
* `rule1_phase`, `rule1_spec`: the code's Rule 1 (`rule1`: axis `P P'` with phase
  `_phase_for_i_times_sign(sign) + multiplication_phase`, angle negated when the phase is `2`) is exactly right,
  and the phase is always `0` or `2` (the code's `AssertionError` cannot fire), for every angle `φ`;
* `ruleChain_spec`: moving a rotation past several quarter-turns one at a time (innermost first, as
  `commute_clifford_pair_right` and `commute_cliffords_right_step_by_step` do) gives the same circuit;
* `rule21`, `rule22`: `eq:double_commute` for `C(P₁, P₂) = R_{P₁P₂}(+π/2) R_{P₂}(-π/2) R_{P₁}(-π/2)` (qiskit
  angles): `R_{P'}` with `{P₁, P'} = 0`, `[P₂, P'] = 0` becomes `R_{P'P₂}` (Rule 2.1), and with `[P₁, P'] = 0`,
  `{P₂, P'} = 0` becomes `R_{P₁P'}` (Rule 2.2), with the angle unchanged.

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Rotation

open QLDPC.Pauli Real

section Algebra

variable {A : Type*} [Ring A] [Algebra ℂ A]

/-- `R_Q(φ) C = C R_{C⁻¹QC}(φ)` for `C` with right inverse `Cinv`. -/
theorem rot_mul_conj (Q C Cinv : A) (h : C * Cinv = 1) (φ : ℝ) :
    rot Q φ * C = C * rot (Cinv * Q * C) φ := by
  simp only [rot, sub_mul, mul_sub, smul_mul_assoc, mul_smul_comm, one_mul, mul_one, ← mul_assoc, h]

/-- A negated axis is a negated angle. -/
theorem rot_neg_axis (Q : A) (φ : ℝ) : rot (-Q) φ = rot Q (-φ) := by
  simp only [rot, Complex.ofReal_neg, Complex.cos_neg, Complex.sin_neg, smul_neg]
  module

/-- Rule 1.1: a rotation commuting with `P` passes a rotation about `P` unchanged. -/
theorem rule11 {P Q : A} (hP : P * P = 1) (h : P * Q = Q * P) (θ φ : ℝ) :
    rot Q φ * rot P θ = rot P θ * rot Q φ := by
  rw [rot_mul_conj Q _ _ (rot_mul_rot_neg hP θ), rot_conj_of_commute hP h]

/-- Rule 1.2: a rotation anticommuting with `P` passes a quarter-turn about `P` as `R_{i^b P Q}`. -/
theorem rule12 {P Q : A} (hP : P * P = 1) (h : Q * P = -(P * Q)) (pos : Bool) (φ : ℝ) :
    rot Q φ * rot P (qtAngle pos) = rot P (qtAngle pos) * rot (Complex.I ^ basePhase pos • (P * Q)) φ := by
  rw [rot_mul_conj Q _ _ (rot_mul_rot_neg hP _), qt_conj_of_anticommute hP h]

end Algebra

/-! ## Rule 1 as computed by `commute_clifford_ppr_right` -/

variable {n : ℕ}

/-- `commute_clifford_ppr_right` for the quarter-turn `R_P(±π/2)` (`pos`) and the rotation `R_{P'}` with angle
`φ`: the moved rotation's axis and angle. -/
def rule1 (pos : Bool) (P P' : Word n) (φ : ℝ) : Word n × ℝ :=
  if parity P P' = 0 then (P', φ)
  else ((mulWord P P').2, if (basePhase pos + (mulWord P P').1) % 4 = 0 then φ else -φ)

private theorem mul_fst_mod_two (a b : Letter) : (Letter.mul a b).1 % 2 = if Letter.Anti a b then 1 else 0 := by
  cases a <;> cases b <;> decide

/-- The multiplication phase is odd exactly for anticommuting words. -/
theorem mulWord_fst_mod_two (p q : Word n) : (mulWord p q).1 % 2 = parity p q := by
  simp only [mulWord, parity, Nat.mod_mod_of_dvd _ (by norm_num : 2 ∣ 4)]
  rw [Finset.sum_nat_mod, Finset.card_filter]
  simp only [mul_fst_mod_two]

/-- The code's phase `(_phase_for_i_times_sign(sign) + multiplication_phase) % 4` is always `0` or `2`. -/
theorem rule1_phase (pos : Bool) {P P' : Word n} (h : parity P P' = 1) :
    (basePhase pos + (mulWord P P').1) % 4 = 0 ∨ (basePhase pos + (mulWord P P').1) % 4 = 2 := by
  have hm := mulWord_fst_mod_two P P'
  rw [h] at hm
  cases pos <;> simp only [basePhase] <;> omega

/-- Rule 1 as implemented is correct: `[R_P(±π/2), R_{P'}(φ)] → [R_{P''}(φ''), R_P(±π/2)]` keeps the circuit. -/
theorem rule1_spec (pos : Bool) (P P' : Word n) (φ : ℝ) :
    rot (toMatrix P') φ * rot (toMatrix P) (qtAngle pos) =
      rot (toMatrix P) (qtAngle pos) * rot (toMatrix (rule1 pos P P' φ).1) (rule1 pos P P' φ).2 := by
  have hP := toMatrix_mul_self P
  rcases (by have := parity_lt_two P P'; omega : parity P P' = 0 ∨ parity P P' = 1) with h | h
  · simp only [rule1, h, ↓reduceIte]
    exact rule11 hP (toMatrix_commute_of_parity h) _ _
  · simp only [rule1, h, one_ne_zero, ↓reduceIte]
    rw [rule12 hP (toMatrix_anticommute_of_parity h), toMatrix_mul, smul_smul, ← pow_add,
      ← I_pow_mod_four]
    rcases rule1_phase pos h with h0 | h2
    · rw [h0]; simp
    · rw [h2]; simp [Complex.I_sq, rot_neg_axis]

/-- Quarter-turns `c_1, ..., c_m` in circuit order (`c_1` first). -/
noncomputable def qtCirc : List (Bool × Word n) → Op n
  | [] => 1
  | (pos, P) :: cs => qtCirc cs * rot (toMatrix P) (qtAngle pos)

/-- Moving a rotation past `c_1, ..., c_m` one Rule-1 step at a time, `c_m` first. -/
def ruleChain (cs : List (Bool × Word n)) (r : Word n × ℝ) : Word n × ℝ :=
  cs.foldr (fun c r => rule1 c.1 c.2 r.1 r.2) r

/-- `[c_1, ..., c_m, R] → [R', c_1, ..., c_m]` keeps the circuit. -/
theorem ruleChain_spec (cs : List (Bool × Word n)) (r : Word n × ℝ) :
    rot (toMatrix r.1) r.2 * qtCirc cs = qtCirc cs * rot (toMatrix (ruleChain cs r).1) (ruleChain cs r).2 := by
  induction cs with
  | nil => simp [qtCirc, ruleChain]
  | cons c cs ih =>
    obtain ⟨pos, P⟩ := c
    simp only [qtCirc, ruleChain, List.foldr_cons] at ih ⊢
    rw [← mul_assoc, ih, mul_assoc, rule1_spec, ← mul_assoc]

/-! ## Rules 2.1 and 2.2: the `C(P₁, P₂)` block -/

section Pair

variable {A : Type*} [Ring A] [Algebra ℂ A]

/-- The operator of `C(P₁, P₂)` in circuit order `[R_{P₁P₂}(+π/2), R_{P₂}(-π/2), R_{P₁}(-π/2)]`. -/
noncomputable def cPair (P₁ P₂ : A) : A :=
  rot P₁ (qtAngle false) * rot P₂ (qtAngle false) * rot (P₁ * P₂) (qtAngle true)

private theorem I_mul_I3 : Complex.I * Complex.I ^ 3 = 1 := by
  rw [← pow_succ']; exact Complex.I_pow_four

/-- Rule 2.1: `[C(P₁,P₂), R_{P'}(φ)] → [R_{P'P₂}(φ), C(P₁,P₂)]` when `{P₁, P'} = 0` and `[P₂, P'] = 0`. -/
theorem rule21 {P₁ P₂ Q : A} (h1 : P₁ * P₁ = 1) (h2 : P₂ * P₂ = 1) (h12 : P₁ * P₂ = P₂ * P₁)
    (h1q : Q * P₁ = -(P₁ * Q)) (h2q : P₂ * Q = Q * P₂) (φ : ℝ) :
    rot Q φ * cPair P₁ P₂ = cPair P₁ P₂ * rot (Q * P₂) φ := by
  set W := Complex.I ^ basePhase false • (P₁ * Q)
  have h12sq : P₁ * P₂ * (P₁ * P₂) = 1 := by
    rw [mul_assoc, ← mul_assoc P₂, ← h12, mul_assoc, h2, mul_one, h1]
  have hW2 : P₂ * W = W * P₂ := by
    simp only [W, mul_smul_comm, smul_mul_assoc, ← mul_assoc, ← h12]
    rw [mul_assoc P₁ P₂ Q, h2q, ← mul_assoc]
  have hWa : W * (P₁ * P₂) = -((P₁ * P₂) * W) := by
    simp only [W, mul_smul_comm, smul_mul_assoc, ← smul_neg]
    congr 1
    calc P₁ * Q * (P₁ * P₂) = P₁ * (Q * P₁) * P₂ := by simp only [mul_assoc]
      _ = -(Q * P₂) := by rw [h1q]; simp [← mul_assoc, h1]
      _ = -(P₁ * P₂ * (P₁ * Q)) := by
        rw [show P₁ * P₂ * (P₁ * Q) = P₂ * Q by
          rw [h12, mul_assoc, ← mul_assoc P₁, h1, one_mul], h2q]
  have hfin : Complex.I ^ basePhase true • (P₁ * P₂ * W) = Q * P₂ := by
    simp only [W, mul_smul_comm, smul_smul, basePhase, pow_one, I_mul_I3, one_smul]
    rw [show P₁ * P₂ * (P₁ * Q) = P₂ * Q by
      rw [h12, mul_assoc, ← mul_assoc P₁, h1, one_mul], h2q]
  unfold cPair
  rw [← mul_assoc, ← mul_assoc, rule12 h1 h1q false, mul_assoc _ (rot W φ), rule11 h2 hW2,
    ← mul_assoc, mul_assoc _ (rot W φ), rule12 h12sq hWa true, hfin, ← mul_assoc]

/-- Rule 2.2: `[C(P₁,P₂), R_{P'}(φ)] → [R_{P₁P'}(φ), C(P₁,P₂)]` when `[P₁, P'] = 0` and `{P₂, P'} = 0`. -/
theorem rule22 {P₁ P₂ Q : A} (h1 : P₁ * P₁ = 1) (h2 : P₂ * P₂ = 1) (h12 : P₁ * P₂ = P₂ * P₁)
    (h1q : P₁ * Q = Q * P₁) (h2q : Q * P₂ = -(P₂ * Q)) (φ : ℝ) :
    rot Q φ * cPair P₁ P₂ = cPair P₁ P₂ * rot (P₁ * Q) φ := by
  set W := Complex.I ^ basePhase false • (P₂ * Q)
  have h12sq : P₁ * P₂ * (P₁ * P₂) = 1 := by
    rw [mul_assoc, ← mul_assoc P₂, ← h12, mul_assoc, h2, mul_one, h1]
  have hWa : W * (P₁ * P₂) = -((P₁ * P₂) * W) := by
    simp only [W, mul_smul_comm, smul_mul_assoc, ← smul_neg]
    congr 1
    calc P₂ * Q * (P₁ * P₂) = P₁ * (P₂ * (Q * P₂)) := by
          rw [← mul_assoc, mul_assoc P₂, ← h1q, ← mul_assoc, ← h12]; simp only [mul_assoc]
      _ = -(P₁ * Q) := by rw [h2q]; simp [← mul_assoc, h2]
      _ = -(P₁ * P₂ * (P₂ * Q)) := by simp [mul_assoc, ← mul_assoc P₂, h2]
  have hfin : Complex.I ^ basePhase true • (P₁ * P₂ * W) = P₁ * Q := by
    simp only [W, mul_smul_comm, smul_smul, basePhase, pow_one, I_mul_I3, one_smul]
    rw [mul_assoc, ← mul_assoc P₂, h2, one_mul]
  unfold cPair
  rw [← mul_assoc, ← mul_assoc, rule11 h1 h1q, mul_assoc _ (rot Q φ), rule12 h2 h2q false,
    ← mul_assoc, mul_assoc _ (rot W φ), rule12 h12sq hWa true, hfin, ← mul_assoc]

end Pair

end QLDPC.Rotation

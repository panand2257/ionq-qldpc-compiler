import QLDPC.Pauli.Basic

/-!
# Clifford conjugation and the Clifford frame (item 1, part b)

Models (Python names):

* `rot P θ` is `P_θ = exp(-iθP) = cos θ - i sin θ P` (paper convention; the code's `qiskit_angle` is `2θ`).
  A quarter-turn `qiskit_angle = ±π/2` is `θ = ±π/4` (`qtAngle`); a Pauli rotation `qiskit_angle = π` is
  `θ = π/2`.
* `Tableau`, `conjugatePauli`, `absorb`, `absorbPauli`: `efficient_policy_a.CliffordFrame` (`tab_x`, `tab_z`,
  `phases`), `CliffordFrame.conjugate_pauli`, and the quarter-turn and Pauli-rotation branches of
  `CliffordFrame.absorb`.
* `sColumn`, `hColumn`, `cnotColumn`: `canonicalization.apply_S_column`, `apply_H_column`, `apply_CNOT_column`.

Results:

* rotations about any `P` with `P² = 1`: angles add (`rot_mul_rot`), `P_{-θ}` is the inverse
  (`rot_neg_mul_rot`), and `P_θ^† Q P_θ` is `Q` when `P, Q` commute (`rot_conj_of_commute`) and
  `cos 2θ Q + i sin 2θ P Q` when they anticommute (`rot_conj_of_anticommute`); for a quarter-turn this is
  `(±i) P Q` (`qt_conj_of_anticommute`), for a Pauli rotation `-Q` (`pauli_conj_of_anticommute`);
* `conjugatePauli_spec`: if the tableau holds the images of `X_j`, `Z_j` under the frame `F(M) = V M U`, then
  `conjugate_pauli(P)` returns exactly `F(P)`, phase included;
* `absorb_spec`, `absorbPauli_spec`: absorbing a Clifford rotation `R` turns the frame into `M ↦ F(R^† M R)`;
* `frame_after`: after absorbing Clifford rotations `R_1, ..., R_k` (circuit order) into the identity frame,
  `conjugate_pauli(P)` returns `C⁻¹ P C` for the circuit `C = R_k ⋯ R_1` (`circuitOp`), sign included;
* `absorbRow_bits`: on the bits, conjugation by a quarter-turn about `A` adds `A` exactly when the two
  anticommute (a symplectic transvection);
* `sColumn_eq`, `hColumn_eq`, `cnotColumn_eq`: the column updates for S, H and CNOT are the bit actions of the
  quarter-turn products `Z_q`, `Z_q X_q Z_q` and `C(Z_c, X_t) = (Z_c X_t)(X_t)(Z_c)`;
* `S_conj`, `H_conj`: the S and H letter maps, checked directly on the S and H matrices.

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Pauli

open Letter Real

/-! ## Rotations -/

section Rotation

variable {A : Type*} [Ring A] [Algebra ℂ A]

/-- `P_θ = exp(-iθP) = cos θ - i sin θ P` (this closed form is the exponential when `P² = 1`). -/
noncomputable def rot (P : A) (θ : ℝ) : A :=
  Complex.cos θ • (1 : A) - (Complex.I * Complex.sin θ) • P

theorem rot_zero (P : A) : rot P 0 = 1 := by
  simp [rot]

/-- Rotations about the same axis compose by adding angles. -/
theorem rot_mul_rot {P : A} (hP : P * P = 1) (a b : ℝ) : rot P a * rot P b = rot P (a + b) := by
  simp only [rot, sub_mul, mul_sub, smul_mul_smul_comm, one_mul, mul_one, hP, Complex.ofReal_add,
    Complex.cos_add, Complex.sin_add]
  match_scalars <;>
    first | ring1 | linear_combination (Complex.sin a * Complex.sin b) * Complex.I_sq

theorem rot_neg_mul_rot {P : A} (hP : P * P = 1) (θ : ℝ) : rot P (-θ) * rot P θ = 1 := by
  rw [rot_mul_rot hP, neg_add_cancel, rot_zero]

theorem rot_mul_rot_neg {P : A} (hP : P * P = 1) (θ : ℝ) : rot P θ * rot P (-θ) = 1 := by
  rw [rot_mul_rot hP, add_neg_cancel, rot_zero]

/-- A commuting `Q` passes through a rotation unchanged. -/
theorem rot_commute {P Q : A} (h : P * Q = Q * P) (θ : ℝ) : Q * rot P θ = rot P θ * Q := by
  simp only [rot, mul_sub, sub_mul, mul_smul_comm, smul_mul_assoc, mul_one, one_mul, h]

/-- An anticommuting `Q` passes through a rotation by reversing its angle. -/
theorem rot_anticommute {P Q : A} (h : Q * P = -(P * Q)) (θ : ℝ) : Q * rot P θ = rot P (-θ) * Q := by
  simp only [rot, mul_sub, sub_mul, mul_smul_comm, smul_mul_assoc, mul_one, one_mul, h,
    Complex.ofReal_neg, Complex.cos_neg, Complex.sin_neg]
  module

/-- `P_θ^† Q P_θ = Q` when `P` and `Q` commute. -/
theorem rot_conj_of_commute {P Q : A} (hP : P * P = 1) (h : P * Q = Q * P) (θ : ℝ) :
    rot P (-θ) * Q * rot P θ = Q := by
  rw [mul_assoc, rot_commute h, ← mul_assoc, rot_neg_mul_rot hP, one_mul]

/-- `P_θ^† Q P_θ = cos 2θ Q + i sin 2θ P Q` when `P` and `Q` anticommute. -/
theorem rot_conj_of_anticommute {P Q : A} (hP : P * P = 1) (h : Q * P = -(P * Q)) (θ : ℝ) :
    rot P (-θ) * Q * rot P θ =
      Complex.cos (2 * θ) • Q + (Complex.I * Complex.sin (2 * θ)) • (P * Q) := by
  rw [mul_assoc, rot_anticommute h, ← mul_assoc, rot_mul_rot hP]
  have e : ((-θ + -θ : ℝ) : ℂ) = -(2 * (θ : ℂ)) := by push_cast; ring
  rw [rot, e, Complex.cos_neg, Complex.sin_neg, sub_mul, smul_mul_assoc, smul_mul_assoc, one_mul]
  module

/-- The angle `θ` of a quarter-turn with `qiskit_angle = +π/2` (`true`) or `-π/2` (`false`). -/
noncomputable def qtAngle : Bool → ℝ
  | true => π / 4
  | false => -(π / 4)

/-- `base_phase` in `CliffordFrame.absorb`: `1` for `+π/2`, `3` for `-π/2`. -/
def basePhase : Bool → ℕ
  | true => 1
  | false => 3

/-- Quarter-turn: `P_θ^† Q P_θ = i^{base_phase} P Q` for anticommuting `P, Q`. -/
theorem qt_conj_of_anticommute {P Q : A} (hP : P * P = 1) (h : Q * P = -(P * Q)) (pos : Bool) :
    rot P (-qtAngle pos) * Q * rot P (qtAngle pos) = Complex.I ^ basePhase pos • (P * Q) := by
  rw [rot_conj_of_anticommute hP h]
  cases pos
  · have e : (2 : ℂ) * ((qtAngle false : ℝ) : ℂ) = -((π : ℂ) / 2) := by
      simp only [qtAngle]; push_cast; ring
    have h3 : Complex.I ^ basePhase false = Complex.I * -1 := by
      simp [basePhase, pow_succ]
    rw [e, Complex.cos_neg, Complex.sin_neg, Complex.cos_pi_div_two, Complex.sin_pi_div_two, h3]
    simp
  · have e : (2 : ℂ) * ((qtAngle true : ℝ) : ℂ) = (π : ℂ) / 2 := by
      simp only [qtAngle]; push_cast; ring
    rw [e, Complex.cos_pi_div_two, Complex.sin_pi_div_two]
    simp [basePhase]

/-- Pauli rotation: `P_θ^† Q P_θ = -Q` at `θ = π/2` for anticommuting `P, Q`. -/
theorem pauli_conj_of_anticommute {P Q : A} (hP : P * P = 1) (h : Q * P = -(P * Q)) :
    rot P (-(π / 2)) * Q * rot P (π / 2) = -Q := by
  rw [rot_conj_of_anticommute hP h]
  have e : (2 : ℂ) * ((π / 2 : ℝ) : ℂ) = π := by push_cast; ring
  rw [e, Complex.cos_pi, Complex.sin_pi]
  simp

end Rotation

/-! ## Pauli words as operators -/

variable {n : ℕ}

/-- `n`-qubit operators. -/
abbrev Op (n : ℕ) := Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ

theorem σ_I : σ .I = 1 := by
  rw [Matrix.one_fin_two]; rfl

theorem tensor_one : tensor (fun _ : Fin n => (1 : Matrix (Fin 2) (Fin 2) ℂ)) = 1 := by
  ext r s
  simp only [tensor]
  by_cases h : r = s
  · subst h; simp
  · obtain ⟨j, hj⟩ := Function.ne_iff.mp h
    rw [Matrix.one_apply_ne h]
    exact Finset.prod_eq_zero (Finset.mem_univ j) (Matrix.one_apply_ne hj)

/-- The all-identity word is the identity operator. -/
theorem toMatrix_one : toMatrix (fun _ => I : Word n) = 1 := by
  simp only [toMatrix, σ_I]; exact tensor_one

namespace Letter

theorem mul_diag (a : Letter) : mul a a = (0, I) := by cases a <;> rfl

theorem mul_idR (a : Letter) : mul a I = (0, a) := by cases a <;> rfl

theorem fst_mul_lt (a b : Letter) : (mul a b).1 < 4 := by cases a <;> cases b <;> decide

/-- Multiplying letters adds their bits (`row ^= F(Q)`). -/
theorem x_mul (a b : Letter) : (mul a b).2.x = a.x + b.x := by cases a <;> cases b <;> decide

theorem z_mul (a b : Letter) : (mul a b).2.z = a.z + b.z := by cases a <;> cases b <;> decide

theorem anti_comm (a b : Letter) : Anti a b ↔ Anti b a := by cases a <;> cases b <;> decide

/-- `X_j` anticommutes with a letter iff its `z` bit is set. -/
theorem anti_X (a : Letter) : Anti a X ↔ a.z = 1 := by cases a <;> decide

/-- `Z_j` anticommutes with a letter iff its `x` bit is set. -/
theorem anti_Z (a : Letter) : Anti a Z ↔ a.x = 1 := by cases a <;> decide

end Letter

/-- Every Pauli word squares to the identity. -/
theorem toMatrix_mul_self (p : Word n) : toMatrix p * toMatrix p = 1 := by
  rw [toMatrix_mul]
  have h : mulWord p p = (0, fun _ => I) := by
    simp [mulWord, Letter.mul_diag]
  rw [h, toMatrix_one, pow_zero, one_smul]

theorem parity_comm (p q : Word n) : parity p q = parity q p := by
  unfold parity
  rw [Finset.filter_congr (fun j _ => Letter.anti_comm (p j) (q j))]

theorem parity_lt_two (p q : Word n) : parity p q < 2 := Nat.mod_lt _ (by norm_num)

theorem toMatrix_commute_of_parity {p q : Word n} (h : parity p q = 0) :
    toMatrix p * toMatrix q = toMatrix q * toMatrix p := by
  rw [toMatrix_comm, h, pow_zero, one_smul]

theorem toMatrix_anticommute_of_parity {p q : Word n} (h : parity p q = 1) :
    toMatrix q * toMatrix p = -(toMatrix p * toMatrix q) := by
  rw [toMatrix_comm q p, parity_comm, h, pow_one, neg_one_smul]

/-! ## Signed words (tableau rows) -/

/-- A word with phase `i^k`: one tableau row (`phases[r]`, `tab_x[r]`, `tab_z[r]`). -/
abbrev SWord (n : ℕ) := ℕ × Word n

/-- The operator `i^k P` of a signed word. -/
noncomputable def smat (w : SWord n) : Op n := Complex.I ^ w.1 • toMatrix w.2

/-- Product of signed words: phases add, plus `_multiply_phase` (the accumulator step of
`conjugate_pauli`). -/
def swMul (a b : SWord n) : SWord n := ((a.1 + b.1 + (mulWord a.2 b.2).1) % 4, (mulWord a.2 b.2).2)

theorem smat_swMul (a b : SWord n) : smat (swMul a b) = smat a * smat b := by
  simp only [smat, swMul, smul_mul_smul_comm, toMatrix_mul, smul_smul, ← pow_add, I_pow_mod_four]

/-- One row of the quarter-turn branch of `CliffordFrame.absorb` (flag: the row's generator anticommutes
with the axis): `phase += base_phase + fq_phase + _multiply_phase(F(Q), row)`, `row ^= F(Q)`. -/
def absorbRow (pos : Bool) (fq row : SWord n) : Bool → SWord n
  | true => ((row.1 + basePhase pos + fq.1 + (mulWord fq.2 row.2).1) % 4, (mulWord fq.2 row.2).2)
  | false => row

/-- One row of the Pauli-rotation branch of `CliffordFrame.absorb`: `phase += 2`. -/
def absorbPauliRow (row : SWord n) : Bool → SWord n
  | true => ((row.1 + 2) % 4, row.2)
  | false => row

theorem smat_absorbRow_true (pos : Bool) (fq row : SWord n) :
    smat (absorbRow pos fq row true) = Complex.I ^ basePhase pos • (smat fq * smat row) := by
  rw [← smat_swMul]
  have e : row.1 + basePhase pos + fq.1 + (mulWord fq.2 row.2).1
      = basePhase pos + (fq.1 + row.1 + (mulWord fq.2 row.2).1) := by omega
  simp only [absorbRow, smat, swMul, smul_smul, ← pow_add, I_pow_mod_four, e]

theorem smat_absorbPauliRow_true (row : SWord n) : smat (absorbPauliRow row true) = -smat row := by
  simp only [absorbPauliRow, smat, I_pow_mod_four, pow_add, Complex.I_sq, mul_neg_one, neg_smul]

/-! ## The frame -/

private theorem frame_mul {U V M N : Op n} (hUV : U * V = 1) :
    (V * M * U) * (V * N * U) = V * (M * N) * U := by
  calc (V * M * U) * (V * N * U) = V * M * (U * V) * N * U := by simp only [mul_assoc]
    _ = V * (M * N) * U := by rw [hUV, mul_one]; simp only [mul_assoc]

private theorem frame_conj (U V R R' G : Op n) :
    (V * R') * G * (R * U) = V * (R' * G * R) * U := by
  simp only [mul_assoc]

theorem absorbRow_spec_anti {U V Q G : Op n} (hUV : U * V = 1) (hQ : Q * Q = 1)
    (hG : G * Q = -(Q * G)) (pos : Bool) {fq row : SWord n} (hfq : smat fq = V * Q * U)
    (hrow : smat row = V * G * U) :
    smat (absorbRow pos fq row true) = (V * rot Q (-qtAngle pos)) * G * (rot Q (qtAngle pos) * U) := by
  rw [smat_absorbRow_true, hfq, hrow, frame_mul hUV, frame_conj, qt_conj_of_anticommute hQ hG,
    mul_smul_comm, smul_mul_assoc]

theorem absorbRow_spec_comm {U V Q G : Op n} (hQ : Q * Q = 1) (hG : Q * G = G * Q) (pos : Bool)
    {fq row : SWord n} (hrow : smat row = V * G * U) :
    smat (absorbRow pos fq row false) = (V * rot Q (-qtAngle pos)) * G * (rot Q (qtAngle pos) * U) := by
  rw [frame_conj, rot_conj_of_commute hQ hG]
  exact hrow

theorem absorbPauliRow_spec_anti {U V Q G : Op n} (hQ : Q * Q = 1) (hG : G * Q = -(Q * G))
    {row : SWord n} (hrow : smat row = V * G * U) :
    smat (absorbPauliRow row true) = (V * rot Q (-(π / 2))) * G * (rot Q (π / 2) * U) := by
  rw [frame_conj, pauli_conj_of_anticommute hQ hG, smat_absorbPauliRow_true, hrow, mul_neg, neg_mul]

theorem absorbPauliRow_spec_comm {U V Q G : Op n} (hQ : Q * Q = 1) (hG : Q * G = G * Q)
    {row : SWord n} (hrow : smat row = V * G * U) :
    smat (absorbPauliRow row false) = (V * rot Q (-(π / 2))) * G * (rot Q (π / 2) * U) := by
  rw [frame_conj, rot_conj_of_commute hQ hG]
  exact hrow

/-- `single j a`: the letter `a` on qubit `j`, identity elsewhere (the generators `X_j`, `Z_j`). -/
def single (j : Fin n) (a : Letter) : Word n := fun i => if i = j then a else I

/-- The tableau of `CliffordFrame`: `tabX j`, `tabZ j` are the signed images of `X_j`, `Z_j`. -/
structure Tableau (n : ℕ) where
  tabX : Fin n → SWord n
  tabZ : Fin n → SWord n

/-- The initial tableau (`X_j → X_j`, `Z_j → Z_j`, phases 0). -/
def Tableau.identity : Tableau n := ⟨fun j => (0, single j X), fun j => (0, single j Z)⟩

/-- The tableau holds the generator images `V g U` of the frame `F(M) = V M U` (with `U V = 1`). -/
def Represents (T : Tableau n) (U V : Op n) : Prop :=
  U * V = 1 ∧ (∀ j, smat (T.tabX j) = V * toMatrix (single j X) * U) ∧
    ∀ j, smat (T.tabZ j) = V * toMatrix (single j Z) * U

theorem represents_identity : Represents (Tableau.identity : Tableau n) 1 1 := by
  refine ⟨mul_one 1, fun j => ?_, fun j => ?_⟩ <;> simp [Tableau.identity, smat]

/-! ## `conjugate_pauli` -/

/-- One qubit of `conjugate_pauli`: a `Y` adds `+1` (`Y = i X Z`), then the rows of `X_j` and `Z_j`
multiply into the accumulator. -/
def cpStep (T : Tableau n) (acc : SWord n) (j : Fin n) (l : Letter) : SWord n :=
  let a₁ : SWord n := if l.x = 1 ∧ l.z = 1 then ((acc.1 + 1) % 4, acc.2) else acc
  let a₂ : SWord n := if l.x = 1 then swMul a₁ (T.tabX j) else a₁
  if l.z = 1 then swMul a₂ (T.tabZ j) else a₂

/-- `CliffordFrame.conjugate_pauli`: process the qubits in order, starting from `+I`. -/
def conjugatePauli (T : Tableau n) (q : Word n) : SWord n :=
  (List.finRange n).foldl (fun acc j => cpStep T acc j (q j)) (0, fun _ => I)

theorem cpStep_I (T : Tableau n) (acc : SWord n) (j : Fin n) : cpStep T acc j I = acc := by
  simp [cpStep, Letter.x, Letter.z]

theorem cpStep_X (T : Tableau n) (acc : SWord n) (j : Fin n) :
    cpStep T acc j X = swMul acc (T.tabX j) := by
  simp [cpStep, Letter.x, Letter.z]

theorem cpStep_Z (T : Tableau n) (acc : SWord n) (j : Fin n) :
    cpStep T acc j Z = swMul acc (T.tabZ j) := by
  simp [cpStep, Letter.x, Letter.z]

theorem cpStep_Y (T : Tableau n) (acc : SWord n) (j : Fin n) :
    cpStep T acc j Y = swMul (swMul ((acc.1 + 1) % 4, acc.2) (T.tabX j)) (T.tabZ j) := by
  simp [cpStep, Letter.x, Letter.z]

/-- Multiplying by a single-qubit word changes one letter. -/
theorem toMatrix_mul_single (w : Word n) (j : Fin n) (b : Letter) :
    toMatrix w * toMatrix (single j b) =
      Complex.I ^ (mul (w j) b).1 • toMatrix (Function.update w j (mul (w j) b).2) := by
  rw [toMatrix_mul]
  have h1 : (mulWord w (single j b)).1 = (mul (w j) b).1 := by
    simp only [mulWord, single]
    rw [Finset.sum_eq_single j]
    · simp only [↓reduceIte]; exact Nat.mod_eq_of_lt (Letter.fst_mul_lt _ _)
    · intro i _ hi
      simp [hi, Letter.mul_idR]
    · simp
  have h2 : (mulWord w (single j b)).2 = Function.update w j (mul (w j) b).2 := by
    funext i
    by_cases hi : i = j
    · subst hi; simp [mulWord, single]
    · simp [mulWord, single, hi, Letter.mul_idR]
  rw [h1, h2]

private theorem step_mul {U V : Op n} (hUV : U * V = 1) {a b : SWord n} {M N : Op n}
    (ha : smat a = V * M * U) (hb : smat b = V * N * U) : smat (swMul a b) = V * (M * N) * U := by
  rw [smat_swMul, ha, hb, frame_mul hUV]

theorem cpStep_spec {T : Tableau n} {U V : Op n} (hT : Represents T U V) {acc : SWord n} {w : Word n}
    {j : Fin n} (hw : w j = I) (hacc : smat acc = V * toMatrix w * U) (l : Letter) :
    smat (cpStep T acc j l) = V * toMatrix (Function.update w j l) * U := by
  obtain ⟨hUV, hX, hZ⟩ := hT
  have mulX : toMatrix w * toMatrix (single j X) = toMatrix (Function.update w j X) := by
    rw [toMatrix_mul_single, hw]; simp [Letter.mul]
  have mulZ : toMatrix w * toMatrix (single j Z) = toMatrix (Function.update w j Z) := by
    rw [toMatrix_mul_single, hw]; simp [Letter.mul]
  cases l with
  | I =>
    have hu : Function.update w j I = w := by rw [← hw]; exact Function.update_eq_self j w
    rw [cpStep_I, hu]; exact hacc
  | X => rw [cpStep_X, step_mul hUV hacc (hX j), mulX]
  | Z => rw [cpStep_Z, step_mul hUV hacc (hZ j), mulZ]
  | Y =>
    have h1 : smat (((acc.1 + 1) % 4, acc.2) : SWord n) = V * (Complex.I • toMatrix w) * U := by
      rw [mul_smul_comm, smul_mul_assoc, ← hacc]
      simp only [smat, I_pow_mod_four, pow_succ, smul_smul, mul_comm]
    have h4 : Complex.I * Complex.I ^ 3 = 1 := by rw [← pow_succ']; exact Complex.I_pow_four
    rw [cpStep_Y, step_mul hUV (step_mul hUV h1 (hX j)) (hZ j), smul_mul_assoc, smul_mul_assoc, mulX,
      toMatrix_mul_single, Function.update_self, Function.update_idem, smul_smul]
    simp only [Letter.mul, h4, one_smul]

theorem foldl_cpStep {T : Tableau n} {U V : Op n} (hT : Represents T U V) (q : Word n)
    (L : List (Fin n)) (hL : L.Nodup) (acc : SWord n) (w : Word n) (hw : ∀ i ∈ L, w i = I)
    (hacc : smat acc = V * toMatrix w * U) :
    smat (L.foldl (fun acc j => cpStep T acc j (q j)) acc) =
      V * toMatrix (fun i => if i ∈ L then q i else w i) * U := by
  induction L generalizing acc w with
  | nil => simpa using hacc
  | cons j L ih =>
    have hjL : j ∉ L := (List.nodup_cons.mp hL).1
    have hstep := cpStep_spec hT (hw j (by simp)) hacc (q j)
    have hw' : ∀ i ∈ L, Function.update w j (q j) i = I := by
      intro i hi
      have hij : i ≠ j := fun h => hjL (h ▸ hi)
      rw [Function.update_of_ne hij]
      exact hw i (List.mem_cons_of_mem _ hi)
    have hf : (fun i => if i ∈ L then q i else Function.update w j (q j) i)
        = (fun i => if i ∈ j :: L then q i else w i) := by
      funext i
      by_cases hi : i = j
      · subst hi; simp [hjL]
      · simp [hi]
    rw [List.foldl_cons, ih (List.nodup_cons.mp hL).2 _ _ hw' hstep, hf]

/-- `conjugate_pauli(P)` returns exactly the frame image `F(P) = V P U`, phase included. -/
theorem conjugatePauli_spec {T : Tableau n} {U V : Op n} (hT : Represents T U V) (q : Word n) :
    smat (conjugatePauli T q) = V * toMatrix q * U := by
  have hVU : V * U = 1 := mul_eq_one_comm.mp hT.1
  have h := foldl_cpStep hT q (List.finRange n) (List.nodup_finRange n) (0, fun _ => I) (fun _ => I)
    (fun _ _ => rfl) (by simp [smat, toMatrix_one, hVU])
  simpa [conjugatePauli, List.mem_finRange] using h

/-! ## `absorb` -/

/-- `X_j` anticommutes with `q` iff `q` has `Z` or `Y` on qubit `j`; `Z_j` iff `X` or `Y`. -/
theorem parity_single (q : Word n) (j : Fin n) (b : Letter) :
    parity q (single j b) = if Anti (q j) b then 1 else 0 := by
  unfold parity
  rw [Finset.card_filter, Finset.sum_eq_single j]
  · by_cases hA : Anti (q j) b <;> simp [single, hA]
  · intro i _ hi
    simp [single, hi, Anti]
  · simp

/-- The quarter-turn branch of `CliffordFrame.absorb`. -/
def absorb (T : Tableau n) (pos : Bool) (q : Word n) : Tableau n :=
  let fq := conjugatePauli T q
  ⟨fun j => absorbRow pos fq (T.tabX j) (decide ((q j).z = 1)),
   fun j => absorbRow pos fq (T.tabZ j) (decide ((q j).x = 1))⟩

/-- The Pauli-rotation branch of `CliffordFrame.absorb`. -/
def absorbPauli (T : Tableau n) (q : Word n) : Tableau n :=
  ⟨fun j => absorbPauliRow (T.tabX j) (decide ((q j).z = 1)),
   fun j => absorbPauliRow (T.tabZ j) (decide ((q j).x = 1))⟩

private theorem gen_rel (q : Word n) (j : Fin n) (b : Letter) {c : ZMod 2}
    (hb : Anti (q j) b ↔ c = 1) :
    (c = 1 → toMatrix (single j b) * toMatrix q = -(toMatrix q * toMatrix (single j b))) ∧
    (¬ c = 1 → toMatrix q * toMatrix (single j b) = toMatrix (single j b) * toMatrix q) := by
  constructor
  · intro h
    exact toMatrix_anticommute_of_parity (by rw [parity_single]; simp [hb.mpr h])
  · intro h
    have hA : ¬ Anti (q j) b := fun h' => h (hb.mp h')
    exact toMatrix_commute_of_parity (by rw [parity_single]; simp [hA])

/-- Absorbing a quarter-turn `R = rot Q θ` turns the frame `F` into `M ↦ F(R^† M R)`. -/
theorem absorb_spec {T : Tableau n} {U V : Op n} (hT : Represents T U V) (pos : Bool) (q : Word n) :
    Represents (absorb T pos q) (rot (toMatrix q) (qtAngle pos) * U)
      (V * rot (toMatrix q) (-qtAngle pos)) := by
  have hfq := conjugatePauli_spec hT q
  obtain ⟨hUV, hX, hZ⟩ := hT
  have hQ := toMatrix_mul_self q
  refine ⟨?_, fun j => ?_, fun j => ?_⟩
  · calc rot (toMatrix q) (qtAngle pos) * U * (V * rot (toMatrix q) (-qtAngle pos))
        = rot (toMatrix q) (qtAngle pos) * (U * V) * rot (toMatrix q) (-qtAngle pos) := by
          simp only [mul_assoc]
      _ = 1 := by rw [hUV, mul_one, rot_mul_rot_neg hQ]
  · have hr := gen_rel q j X (Letter.anti_X (q j))
    dsimp only [absorb]
    by_cases h : (q j).z = 1
    · rw [decide_eq_true h]
      exact absorbRow_spec_anti hUV hQ (hr.1 h) pos hfq (hX j)
    · rw [decide_eq_false h]
      exact absorbRow_spec_comm hQ (hr.2 h) pos (hX j)
  · have hr := gen_rel q j Z (Letter.anti_Z (q j))
    dsimp only [absorb]
    by_cases h : (q j).x = 1
    · rw [decide_eq_true h]
      exact absorbRow_spec_anti hUV hQ (hr.1 h) pos hfq (hZ j)
    · rw [decide_eq_false h]
      exact absorbRow_spec_comm hQ (hr.2 h) pos (hZ j)

/-- Absorbing a Pauli rotation `R = rot Q (π/2)` turns the frame `F` into `M ↦ F(R^† M R)`. -/
theorem absorbPauli_spec {T : Tableau n} {U V : Op n} (hT : Represents T U V) (q : Word n) :
    Represents (absorbPauli T q) (rot (toMatrix q) (π / 2) * U) (V * rot (toMatrix q) (-(π / 2))) := by
  obtain ⟨hUV, hX, hZ⟩ := hT
  have hQ := toMatrix_mul_self q
  refine ⟨?_, fun j => ?_, fun j => ?_⟩
  · calc rot (toMatrix q) (π / 2) * U * (V * rot (toMatrix q) (-(π / 2)))
        = rot (toMatrix q) (π / 2) * (U * V) * rot (toMatrix q) (-(π / 2)) := by
          simp only [mul_assoc]
      _ = 1 := by rw [hUV, mul_one, rot_mul_rot_neg hQ]
  · have hr := gen_rel q j X (Letter.anti_X (q j))
    dsimp only [absorbPauli]
    by_cases h : (q j).z = 1
    · rw [decide_eq_true h]
      exact absorbPauliRow_spec_anti hQ (hr.1 h) (hX j)
    · rw [decide_eq_false h]
      exact absorbPauliRow_spec_comm hQ (hr.2 h) (hX j)
  · have hr := gen_rel q j Z (Letter.anti_Z (q j))
    dsimp only [absorbPauli]
    by_cases h : (q j).x = 1
    · rw [decide_eq_true h]
      exact absorbPauliRow_spec_anti hQ (hr.1 h) (hZ j)
    · rw [decide_eq_false h]
      exact absorbPauliRow_spec_comm hQ (hr.2 h) (hZ j)

/-! ## A sequence of Clifford rotations -/

/-- A Clifford rotation absorbed by `CliffordFrame.absorb`. -/
inductive CliffordRot (n : ℕ)
  /-- `qiskit_angle = +π/2` (`true`) or `-π/2` (`false`) about `q`. -/
  | quarter (pos : Bool) (q : Word n)
  /-- `qiskit_angle = π` about `q`. -/
  | pauli (q : Word n)

namespace CliffordRot

def axis : CliffordRot n → Word n
  | quarter _ q => q
  | pauli q => q

noncomputable def angle : CliffordRot n → ℝ
  | quarter pos _ => qtAngle pos
  | pauli _ => π / 2

/-- The rotation as an operator. -/
noncomputable def op (c : CliffordRot n) : Op n := rot (toMatrix c.axis) c.angle

/-- Its inverse. -/
noncomputable def opInv (c : CliffordRot n) : Op n := rot (toMatrix c.axis) (-c.angle)

end CliffordRot

/-- `CliffordFrame.absorb` for either kind of Clifford rotation. -/
def Tableau.absorbRot (T : Tableau n) : CliffordRot n → Tableau n
  | .quarter pos q => absorb T pos q
  | .pauli q => absorbPauli T q

theorem absorbRot_spec {T : Tableau n} {U V : Op n} (hT : Represents T U V) (c : CliffordRot n) :
    Represents (T.absorbRot c) (c.op * U) (V * c.opInv) := by
  cases c with
  | quarter pos q => exact absorb_spec hT pos q
  | pauli q => exact absorbPauli_spec hT q

/-- The circuit `C = R_k ⋯ R_1` of rotations listed in circuit order (`R_1` acts first). -/
noncomputable def circuitOp (cs : List (CliffordRot n)) : Op n := cs.foldl (fun U c => c.op * U) 1

noncomputable def circuitInv (cs : List (CliffordRot n)) : Op n := cs.foldl (fun V c => V * c.opInv) 1

theorem circuitOp_append (cs : List (CliffordRot n)) (c : CliffordRot n) :
    circuitOp (cs ++ [c]) = c.op * circuitOp cs := by
  simp [circuitOp, List.foldl_append]

theorem represents_foldl (cs : List (CliffordRot n)) {T : Tableau n} {U V : Op n}
    (hT : Represents T U V) :
    Represents (cs.foldl Tableau.absorbRot T) (cs.foldl (fun U c => c.op * U) U)
      (cs.foldl (fun V c => V * c.opInv) V) := by
  induction cs generalizing T U V with
  | nil => exact hT
  | cons c cs ih => exact ih (absorbRot_spec hT c)

theorem circuitInv_mul_circuitOp (cs : List (CliffordRot n)) : circuitInv cs * circuitOp cs = 1 :=
  mul_eq_one_comm.mp (represents_foldl cs represents_identity).1

/-- After absorbing `R_1, ..., R_k` into the identity frame, `conjugate_pauli(P)` returns `C⁻¹ P C`
with `C = R_k ⋯ R_1`, phase included. -/
theorem frame_after (cs : List (CliffordRot n)) (P : Word n) :
    smat (conjugatePauli (cs.foldl Tableau.absorbRot Tableau.identity) P) =
      circuitInv cs * toMatrix P * circuitOp cs :=
  conjugatePauli_spec (represents_foldl cs represents_identity) P

/-! ## Bits: transvections and the column updates -/

/-- `x` and `z` bit vectors. -/
abbrev Bits (n : ℕ) := (Fin n → ZMod 2) × (Fin n → ZMod 2)

/-- The bits of a word (`_pauli_to_bits`). -/
def bits (w : Word n) : Bits n := (fun j => (w j).x, fun j => (w j).z)

/-- The symplectic form `x_a . z_v + z_a . x_v` (`canonicalization.symplectic_product`). -/
def symp (a v : Bits n) : ZMod 2 := ∑ j, (a.1 j * v.2 j + a.2 j * v.1 j)

/-- Conjugation by a rotation about `a`, on bits: add `a` when the symplectic form is `1`. -/
def transvect (a v : Bits n) : Bits n := (v.1 + symp a v • a.1, v.2 + symp a v • a.2)

/-- On bits, conjugation by a quarter-turn (with any row phase `k`) is the transvection. -/
theorem absorbRow_bits (pos : Bool) (k : ℕ) (a b : Word n) :
    bits (absorbRow pos (0, a) (k, b) (decide (parity a b = 1))).2 = transvect (bits a) (bits b) := by
  have hs : symp (bits a) (bits b) = ((parity a b : ℕ) : ZMod 2) := (parity_eq_symplectic a b).symm
  rcases (by have := parity_lt_two a b; omega : parity a b = 0 ∨ parity a b = 1) with h | h
  · rw [decide_eq_false (by omega)]
    simp only [absorbRow, transvect, hs, h, Nat.cast_zero, zero_smul, add_zero]
  · rw [decide_eq_true h]
    simp only [absorbRow, transvect, hs, h, Nat.cast_one, one_smul]
    refine Prod.ext (funext fun j => ?_) (funext fun j => ?_) <;>
      simp [bits, mulWord, Letter.x_mul, Letter.z_mul, add_comm]

/-- `apply_S_column`: `z_q ^= x_q`. -/
def sColumn (q : Fin n) (v : Bits n) : Bits n := (v.1, Function.update v.2 q (v.2 q + v.1 q))

/-- `apply_H_column`: swap `x_q` and `z_q`. -/
def hColumn (q : Fin n) (v : Bits n) : Bits n :=
  (Function.update v.1 q (v.2 q), Function.update v.2 q (v.1 q))

/-- `apply_CNOT_column(c, t)`: `x_t ^= x_c`, `z_c ^= z_t`. -/
def cnotColumn (c t : Fin n) (v : Bits n) : Bits n :=
  (Function.update v.1 t (v.1 t + v.1 c), Function.update v.2 c (v.2 c + v.2 t))

/-- `Z_c X_t`. -/
def zx (c t : Fin n) : Word n := Function.update (single t X) c Z

theorem bits_single (q : Fin n) (a : Letter) : bits (single q a) = (Pi.single q a.x, Pi.single q a.z) := by
  refine Prod.ext (funext fun j => ?_) (funext fun j => ?_) <;>
    by_cases hj : j = q <;> simp [bits, single, hj, Letter.x, Letter.z]

theorem bits_zx {c t : Fin n} (hct : c ≠ t) : bits (zx c t) = (Pi.single t 1, Pi.single c 1) := by
  refine Prod.ext (funext fun j => ?_) (funext fun j => ?_) <;>
    by_cases hc : j = c <;> by_cases ht : j = t <;>
    simp_all [bits, zx, single, Function.update_apply, Letter.x, Letter.z]

theorem symp_pi_single (q : Fin n) (x z : ZMod 2) (v : Bits n) :
    symp (Pi.single q x, Pi.single q z) v = x * v.2 q + z * v.1 q := by
  simp [symp, Pi.single_apply, Finset.sum_add_distrib, ite_mul]

theorem symp_zx_bits (c t : Fin n) (v : Bits n) :
    symp (Pi.single t 1, Pi.single c 1) v = v.2 t + v.1 c := by
  simp [symp, Pi.single_apply, Finset.sum_add_distrib, ite_mul]

private theorem z2_add_self (a : ZMod 2) : a + a = 0 := by revert a; decide

private theorem z2_add_self_left (a b : ZMod 2) : a + (a + b) = b := by revert a b; decide

theorem sColumn_eq (q : Fin n) (v : Bits n) : sColumn q v = transvect (bits (single q Z)) v := by
  simp only [bits_single, transvect, symp_pi_single, Letter.x, Letter.z]
  refine Prod.ext (funext fun j => ?_) (funext fun j => ?_) <;>
    by_cases hj : j = q <;> simp [sColumn, hj]

theorem hColumn_eq (q : Fin n) (v : Bits n) :
    hColumn q v =
      transvect (bits (single q Z)) (transvect (bits (single q X)) (transvect (bits (single q Z)) v)) := by
  simp only [bits_single, transvect, symp_pi_single, Letter.x, Letter.z]
  refine Prod.ext (funext fun j => ?_) (funext fun j => ?_) <;>
    by_cases hj : j = q <;>
    simp [hColumn, hj, add_comm, add_left_comm, z2_add_self, z2_add_self_left]

theorem cnotColumn_eq {c t : Fin n} (hct : c ≠ t) (v : Bits n) :
    cnotColumn c t v =
      transvect (bits (zx c t)) (transvect (bits (single t X)) (transvect (bits (single c Z)) v)) := by
  simp only [bits_single, bits_zx hct, transvect, symp_pi_single, symp_zx_bits, Letter.x, Letter.z]
  refine Prod.ext (funext fun j => ?_) (funext fun j => ?_) <;>
    by_cases hc : j = c <;> by_cases ht : j = t <;>
    simp_all [cnotColumn, add_comm, add_left_comm, add_assoc, z2_add_self, z2_add_self_left]

/-! ## Single-qubit checks on the S and H matrices -/

/-- `√2 H`: the Hadamard matrix without its `1/√2`. -/
def hadamard2 : Matrix (Fin 2) (Fin 2) ℂ := !![1, 1; 1, -1]

/-- `S = diag(1, i)` and `S^† = diag(1, -i)`. -/
def sGate : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, Complex.I]

def sGateDag : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -Complex.I]

/-- H on letters: `X ↔ Z`, `Y → -Y`. -/
def hLetter : Letter → Letter
  | I => I | X => Z | Y => Y | Z => X

def hSign : Letter → ℂ
  | Y => -1 | _ => 1

/-- S on letters: `X → Y`, `Y → -X`, `Z → Z`. -/
def sLetter : Letter → Letter
  | I => I | X => Y | Y => X | Z => Z

def sSign : Letter → ℂ
  | Y => -1 | _ => 1

theorem H_conj (a : Letter) : hadamard2 * σ a * hadamard2 = (2 * hSign a) • σ (hLetter a) := by
  cases a <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [hadamard2, σ, hLetter, hSign, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

theorem S_conj (a : Letter) : sGate * σ a * sGateDag = sSign a • σ (sLetter a) := by
  cases a <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [sGate, sGateDag, σ, sLetter, sSign, Matrix.mul_apply, Fin.sum_univ_two]

theorem sGate_mul_dag : sGate * sGateDag = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [sGate, sGateDag, Matrix.mul_apply, Fin.sum_univ_two]

/-- The H letter map swaps the bits (`apply_H_column`). -/
theorem hLetter_bits (a : Letter) : (hLetter a).x = a.z ∧ (hLetter a).z = a.x := by
  cases a <;> decide

/-- The S letter map is `z ^= x` (`apply_S_column`). -/
theorem sLetter_bits (a : Letter) : (sLetter a).x = a.x ∧ (sLetter a).z = a.z + a.x := by
  cases a <;> decide

end QLDPC.Pauli

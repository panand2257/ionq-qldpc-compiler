import Mathlib.Tactic

/-!
# Pauli operators: product, phase and commutation (item 1, part a)

Pauli words are checked against their actual matrices, not just against each other.

* `Letter`, `Letter.mul`: the letters `I, X, Y, Z` and the single-qubit multiplication table
  `second_pass_commutation._LOCAL_MULTIPLICATION`, with phases as exponents of `i` (0, 1, 2, 3 = +1, +i, -1, -i).
* `σ`: the Pauli matrices; `tensor`: the `n`-qubit tensor product, written as a matrix indexed by bit strings
  (entry `(r, s)` is `∏ j, A_j (r j) (s j)`); `toMatrix w` is the matrix of the word `w`
  (character `j` acts on qubit `j`, as in the Python labels).
* `mulWord`: `_multiply_pauli_words_phase` (phases added mod 4, letters multiplied qubit by qubit).
* `parity`: `pauli_commutation_parity` (positions with two different non-identity letters, mod 2).
* `multiplyPhase`: `efficient_policy_a._multiply_phase` (the forward/backward bit formula).

Results:

* `σ_mul`: the multiplication table is exactly matrix multiplication of Pauli matrices;
* `tensor_mul`: tensor products multiply factor by factor;
* `toMatrix_mul`: `multiply_paulis` is correct for every number of qubits, including the phase;
* `toMatrix_comm`: `P Q = (-1)^parity Q P`, so `pauli_commutes` is correct;
* `parity_eq_symplectic`: the letter parity equals the binary symplectic form `x_P . z_Q + z_P . x_Q` (mod 2) used by
  `canonicalization.symplectic_product` and the tier code;
* `multiplyPhase_eq`: the bit formula of `_multiply_phase` gives the same phase as the table.

Status: all results proven (no `sorry`).
-/

namespace QLDPC.Pauli

/-! ## Single-qubit letters -/

/-- A Pauli letter. -/
inductive Letter
  | I
  | X
  | Y
  | Z
  deriving DecidableEq, Repr

namespace Letter

/-- The `x` bit (`1` for `X` and `Y`). -/
def x : Letter → ZMod 2
  | I => 0 | X => 1 | Y => 1 | Z => 0

/-- The `z` bit (`1` for `Z` and `Y`). -/
def z : Letter → ZMod 2
  | I => 0 | X => 0 | Y => 1 | Z => 1

/-- `_LOCAL_MULTIPLICATION`: `(phase, letter)` with `a * b = i^phase * letter`. -/
def mul : Letter → Letter → ℕ × Letter
  | I, I => (0, I) | I, X => (0, X) | I, Y => (0, Y) | I, Z => (0, Z)
  | X, I => (0, X) | Y, I => (0, Y) | Z, I => (0, Z)
  | X, X => (0, I) | Y, Y => (0, I) | Z, Z => (0, I)
  | X, Y => (1, Z) | Y, Z => (1, X) | Z, X => (1, Y)
  | Y, X => (3, Z) | Z, Y => (3, X) | X, Z => (3, Y)

/-- Letters that anticommute: both non-identity and different. -/
def Anti (a b : Letter) : Prop := a ≠ I ∧ b ≠ I ∧ a ≠ b

instance (a b : Letter) : Decidable (Anti a b) := by unfold Anti; infer_instance

end Letter

open Letter

/-! ## Matrices -/

/-- The Pauli matrices. -/
def σ : Letter → Matrix (Fin 2) (Fin 2) ℂ
  | .I => !![1, 0; 0, 1]
  | .X => !![0, 1; 1, 0]
  | .Y => !![0, -Complex.I; Complex.I, 0]
  | .Z => !![1, 0; 0, -1]

/-- The single-qubit table is exactly matrix multiplication. -/
theorem σ_mul (a b : Letter) : σ a * σ b = (Complex.I ^ (mul a b).1) • σ (mul a b).2 := by
  cases a <;> cases b <;>
    ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [σ, mul, Matrix.mul_apply, Fin.sum_univ_two, pow_succ]

/-- Two letters commute, or anticommute exactly when `Anti`. -/
theorem σ_comm (a b : Letter) :
    σ a * σ b = (if Anti a b then (-1 : ℂ) else 1) • (σ b * σ a) := by
  cases a <;> cases b <;>
    ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [σ, Anti, Matrix.mul_apply, Fin.sum_univ_two]

/-! ## Tensor products -/

variable {n : ℕ}

/-- The tensor product of `n` single-qubit matrices, indexed by bit strings. -/
def tensor (A : Fin n → Matrix (Fin 2) (Fin 2) ℂ) :
    Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
  fun r s => ∏ j, A j (r j) (s j)

/-- Tensor products multiply factor by factor. -/
theorem tensor_mul (A B : Fin n → Matrix (Fin 2) (Fin 2) ℂ) :
    tensor A * tensor B = tensor (fun j => A j * B j) := by
  ext r s
  simp only [tensor, Matrix.mul_apply]
  rw [Fintype.prod_sum]
  congr 1
  ext t
  rw [← Finset.prod_mul_distrib]

/-- Scalars on the factors multiply out. -/
theorem tensor_smul (c : Fin n → ℂ) (A : Fin n → Matrix (Fin 2) (Fin 2) ℂ) :
    tensor (fun j => c j • A j) = (∏ j, c j) • tensor A := by
  ext r s
  simp only [tensor, Matrix.smul_apply, smul_eq_mul, Finset.prod_mul_distrib]

/-! ## Words -/

/-- An `n`-qubit Pauli word; letter `j` acts on qubit `j`. -/
abbrev Word (n : ℕ) := Fin n → Letter

/-- The matrix of a word. -/
def toMatrix (w : Word n) : Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ := tensor (fun j => σ (w j))

/-- `_multiply_pauli_words_phase`: the phase (mod 4) and the product word. -/
def mulWord (p q : Word n) : ℕ × Word n :=
  ((∑ j, (mul (p j) (q j)).1) % 4, fun j => (mul (p j) (q j)).2)

/-- Phases are exponents of `i` mod 4. -/
theorem I_pow_mod_four (k : ℕ) : Complex.I ^ (k % 4) = Complex.I ^ k := by
  conv_rhs => rw [← Nat.mod_add_div k 4, pow_add, pow_mul, Complex.I_pow_four, one_pow, mul_one]

/-- `multiply_paulis` is correct for any number of qubits: `P Q = i^phase * (product word)`. -/
theorem toMatrix_mul (p q : Word n) :
    toMatrix p * toMatrix q = (Complex.I ^ (mulWord p q).1) • toMatrix (mulWord p q).2 := by
  simp only [toMatrix, mulWord, tensor_mul, σ_mul, tensor_smul, Finset.prod_pow_eq_pow_sum,
    I_pow_mod_four]

/-- `pauli_commutation_parity`. -/
def parity (p q : Word n) : ℕ := (Finset.univ.filter (fun j => Anti (p j) (q j))).card % 2

private theorem neg_one_pow_mod_two (k : ℕ) : (-1 : ℂ) ^ (k % 2) = (-1) ^ k := by
  conv_rhs => rw [← Nat.mod_add_div k 2, pow_add, pow_mul, neg_one_sq, one_pow, mul_one]

/-- `P Q = (-1)^parity Q P`: `pauli_commutes` (parity `0`) is exactly commutation of the matrices. -/
theorem toMatrix_comm (p q : Word n) :
    toMatrix p * toMatrix q = ((-1 : ℂ) ^ parity p q) • (toMatrix q * toMatrix p) := by
  have h : (fun j => σ (p j) * σ (q j))
      = fun j => (if Anti (p j) (q j) then (-1 : ℂ) else 1) • (σ (q j) * σ (p j)) := by
    funext j
    exact σ_comm (p j) (q j)
  rw [toMatrix, toMatrix, tensor_mul, tensor_mul, h, tensor_smul, parity, neg_one_pow_mod_two,
    Finset.prod_ite, Finset.prod_const_one, mul_one, Finset.prod_const]

/-! ## Agreement with the binary symplectic form and the bit formula -/

private theorem anti_iff_symplectic (a b : Letter) :
    (if Anti a b then (1 : ZMod 2) else 0) = a.x * b.z + a.z * b.x := by
  cases a <;> cases b <;> decide

/-- The letter parity equals the symplectic form `x_P . z_Q + z_P . x_Q` (mod 2). -/
theorem parity_eq_symplectic (p q : Word n) :
    ((parity p q : ℕ) : ZMod 2) = ∑ j, ((p j).x * (q j).z + (p j).z * (q j).x) := by
  rw [parity, ZMod.natCast_mod, ← Finset.sum_congr rfl (fun j _ => anti_iff_symplectic (p j) (q j)),
    Finset.sum_boole]

/-- One qubit's contribution to `_multiply_phase`: `+1` for `X.Y`, `Y.Z`, `Z.X` (forward),
`-1 = +3 (mod 4)` for `Y.X`, `Z.Y`, `X.Z` (backward), written with the `x`, `z` bits as in the code. -/
def bitPhase (a b : Letter) : ℕ :=
  (if (a.x = 1 ∧ a.z = 0 ∧ b.x = 1 ∧ b.z = 1) ∨ (a.x = 1 ∧ a.z = 1 ∧ b.x = 0 ∧ b.z = 1) ∨
      (a.x = 0 ∧ a.z = 1 ∧ b.x = 1 ∧ b.z = 0) then 1 else 0) +
  3 * (if (a.x = 1 ∧ a.z = 1 ∧ b.x = 1 ∧ b.z = 0) ∨ (a.x = 0 ∧ a.z = 1 ∧ b.x = 1 ∧ b.z = 1) ∨
      (a.x = 1 ∧ a.z = 0 ∧ b.x = 0 ∧ b.z = 1) then 1 else 0)

/-- `_multiply_phase`: `(forward - backward) mod 4`. -/
def multiplyPhase (p q : Word n) : ℕ := (∑ j, bitPhase (p j) (q j)) % 4

private theorem bitPhase_eq (a b : Letter) : bitPhase a b = (mul a b).1 := by
  cases a <;> cases b <;> decide

/-- The bit formula of `_multiply_phase` and the table give the same phase. -/
theorem multiplyPhase_eq (p q : Word n) : multiplyPhase p q = (mulWord p q).1 := by
  simp only [multiplyPhase, mulWord, bitPhase_eq]

end QLDPC.Pauli

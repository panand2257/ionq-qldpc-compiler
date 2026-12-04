import Mathlib.Tactic

/-!
# Pauli operators in binary symplectic form, with phases (item 1)

Planned content:
* an `n`-qubit Pauli as `(x, z) : (Fin n -> ZMod 2) x (Fin n -> ZMod 2)` with a phase `i^k`, `k : ZMod 4`
  (`Y = (1, 1)`);
* the product, including its phase, and the symplectic form;
* `P` and `Q` commute iff `x_P . z_Q + z_P . x_Q = 0`.

Conventions to match: logical qubit order of Pauli labels (character `j` is qubit `j`), as in the Python code.

Models: `second_pass_commutation.pauli_commutes`, `second_pass_commutation.multiply_paulis`,
`efficient_policy_a._multiply_phase`.

Status: not started (M0 skeleton).
-/

namespace QLDPC.Pauli

end QLDPC.Pauli

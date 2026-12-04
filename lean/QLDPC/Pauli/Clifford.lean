import QLDPC.Pauli.Basic

/-!
# Conjugation of Paulis by Clifford operations (item 1)

Planned content:
* conjugation by `H`, `S` and `CNOT`, and by a Clifford quarter-turn rotation, as maps on binary
  symplectic Paulis with phases;
* the column-update rules (`H_q` swaps `x_q` and `z_q`; `S_q`: `z_q += x_q`;
  `CNOT(c -> t)`: `x_t += x_c`, `z_c += z_t`) are exactly these conjugations, up to phase;
* the Clifford frame of Policy A: absorbing a Clifford updates the frame, and conjugating a T-like
  axis through the frame gives `F^dagger P F` with the correct sign.

Models: `canonicalization.apply_H_column`, `canonicalization.apply_S_column`,
`canonicalization.apply_CNOT_column`, `efficient_policy_a.CliffordFrame`.

Status: not started (M0 skeleton).
-/

namespace QLDPC.Pauli

end QLDPC.Pauli

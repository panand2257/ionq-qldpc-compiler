import QLDPC.Surgery.Recombination
import QLDPC.Pauli.Clifford

/-!
# Invariants of greedy canonicalization (item 5)

Planned content:
* every step (a row operation, or a column operation `H`, `S`, `CNOT`) keeps the clique commuting;
* row operations keep the measured group (item 4); column operations conjugate it by the applied Clifford;
* without a depth budget, the procedure ends with each generator a single `Z` on its own data qubit, plus
  `Z` entries on ancillas (`eq:canon_goal`).

Models: `canonicalization.greedy_canonicalize_ppm_clique`, `canonicalization_trajectory`.
Paper: Section II, Step 6; `eq:canon_goal`.

Status: not started (M0 skeleton).
-/

namespace QLDPC.Surgery

end QLDPC.Surgery

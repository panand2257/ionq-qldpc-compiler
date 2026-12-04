import QLDPC.Pauli.Basic

/-!
# Generator recombination: row operations preserve the joint measurement (item 4)

Planned content:
* a commuting clique with check matrix `H` (rows over `ZMod 2`) generates a group of commuting Paulis;
* for any invertible `A` over `ZMod 2`, the rows of `A * H` generate the same group, so measuring them is the
  same joint measurement;
* the outcomes of `H` are recovered from those of `A * H` by `A`, with a known sign correction per changed row.

Models: `canonicalization.row_add`, `canonicalization.row_swap` (row operations), `clique_shuffler`.
Paper: `thm:recomb`, `cor:rowops` (appendix on generator recombination).
Note: the Python canonicalization ignores signs (it only needs supports and costs); the sign part of this
theorem verifies the paper's argument rather than the code.

Status: not started (M0 skeleton).
-/

namespace QLDPC.Surgery

end QLDPC.Surgery

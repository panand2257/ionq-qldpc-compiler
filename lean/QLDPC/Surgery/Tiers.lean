import Mathlib.Tactic

/-!
# Surgery tiers of a commuting clique (item 6)

Planned content:
* a clique as rows `(u_i | v_i)` over `ZMod 2`, data and ancilla qubits alike;
* the tier criteria of Definition 1: tier 0 (disjoint support), tier 1 (qubit-wise commuting),
  tier 2 (symplectically regular: `u_i . v_j = 0` for `i != j`), tier 3 (any other commuting clique);
* the classifier returns the lowest tier whose criterion holds; every criterion implies commutation;
* the two-member examples of the paper's tier table, checked by computation.

Models: `surgery_tiers.classify_clique_tier`, `canonicalization.is_regular`, `canonicalization.validate_commuting`.
Paper: `def:clique_tier`, `tab:clique_tier_examples`.

Status: not started (M0 skeleton).
-/

namespace QLDPC.Surgery

end QLDPC.Surgery

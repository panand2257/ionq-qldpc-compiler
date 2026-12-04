import QLDPC.Rotation.Rewrite

/-!
# Policy A: moving every Clifford to the end preserves the circuit (item 2)

Planned content:
* a circuit as a sequence of Clifford and T-like rotations;
* by induction over the sequence, using the rewrite rules: the product of the original sequence equals
  (the product of the transformed T-like rotations, in order) times (the Clifford tail);
* the streaming Clifford frame computes exactly these transformed axes and signs.

Models: `efficient_policy_a.run_efficient_policy_a`, `efficient_policy_a.CliffordFrame`.
Paper: Section II, Step 3.

Status: not started (M0 skeleton).
-/

namespace QLDPC.Rotation

end QLDPC.Rotation

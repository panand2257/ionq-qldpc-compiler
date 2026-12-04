import Mathlib.Tactic

/-!
# Reordering that respects anticommutation preserves the product (item 3)

Planned content:
* a sequence of rotations and its anticommutation relation;
* any rearrangement that keeps every anticommuting pair in its original order (every linear extension of the
  dependency order) has the same product, because only commuting neighbours are ever swapped;
* hence any slotting in which each slot commutes pairwise and anticommuting pairs keep their order represents
  the same operator.

Models: the scheduling in `critical_path_dp` and `efficient_scheduler`, the greedy baseline
`critical_path_dp.greedy_parallel_slots`.
Paper: Section II, Step 4 ("two PPRs can share a slot only if they commute").

Status: not started (M0 skeleton).
-/

namespace QLDPC.Schedule

end QLDPC.Schedule

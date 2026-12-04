import Mathlib.Tactic

/-!
# Clifford depth budget and supply timing (item 7)

Planned content:
* the Clifford depth budget `D_budget = (p - r) / (2 d)` (natural-number division) with
  `r = (alpha_tau * d) mod p`, and `D_budget = 0` when `r = 0`;
* the number of sub-batches of a slot, `ceil(|C| / F)`;
* concrete facts used in the paper, e.g. equal budgets at `(p, d) = (50, 8)` and `(100, 16)` for every tier.

Models: `qldpc_slack_optimization._tier_depth_budget`, `qldpc_slack_optimization.compute_clique_depth_budget`,
`scripts/routing_aware_canon.tier_budget`; sub-batch splitting in `efficient_scheduler.solve_efficient_schedule`.
Paper: `eq:budget`; Section III.C ("two regimes with the same budget").

Status: not started (M0 skeleton).
-/

namespace QLDPC.Timing

end QLDPC.Timing

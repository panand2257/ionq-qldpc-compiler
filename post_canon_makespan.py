"""post_canon_makespan.py -- makespan from the FINAL selected canonicalization candidate.

Added function.  Does not modify any pipeline module.

Why
---
solve_efficient_schedule fixes each sub-batch's start/end cycle from the tier of
the sub-batch AS SCHEDULED, i.e. before canonicalization.
run_qldpc_slack_space_optimization_on_schedule then reports

    raw_makespan      = max(end_cycle) of that schedule
    adjusted_makespan = raw_makespan            (+ 2*D for a single-clique programme)

and never revisits the end cycles.  But the PPM actually measured is the prefix
canonicalization SELECTED, whose tier -- and therefore whose duration alpha_tau*d
-- can differ from the one the scheduler used.  The dynamic Clifford budget
already follows the selected snapshot's tier; only the reported timing lags.

What
----
replay_makespan replays solve_efficient_schedule's supply-cycle pointer, in the
same sub-batch order, using each sub-batch's tier:

    duration = max(1, round(alpha(tier) * d))
    start    = c * p
    end      = start + duration
    c       += max(1, ceil(duration / p))

and returns max(end), applying the pipeline's single-clique 2*D rule.

    tiers="selected"  -> post-canon makespan   (tier of each selected prefix)
    tiers="initial"   -> reproduces the pipeline's raw/adjusted makespan exactly,
                         and is used as a self-check

Ordering: run_qldpc_slack_space_optimization_on_schedule iterates sub-batches in
sorted(start_cycle) order and ProcessPoolExecutor.map preserves input order, so
clique_results[i] is the i-th sub-batch the scheduler placed.

Canonicalization itself is not affected: the dynamic budget reads only the
snapshot's tier, p and d, never start_cycle or end_cycle.
"""
from __future__ import annotations

import math

from surgery_tiers import build_alpha_by_tier


def replay_makespan(qldpc_result, surgery_cost_config, factory_period: int,
                    *, tiers: str = "selected",
                    include_canon_overhead: bool = True) -> int:
    """Recompute makespan by replaying the scheduler pointer with the given tiers.

    Parameters
    ----------
    qldpc_result : QLDPCSlackScheduleOptimizationResult
    surgery_cost_config : the SAME SurgeryCostConfig passed to solve_efficient_schedule
    factory_period : the SAME p passed to solve_efficient_schedule
    tiers : "selected" (post-canon) or "initial" (as scheduled)
    include_canon_overhead : apply the single-clique +2*D rule (as adjusted_makespan does)
    """
    if tiers not in ("selected", "initial"):
        raise ValueError(f"tiers must be 'selected' or 'initial', got {tiers!r}")

    results = qldpc_result.clique_results
    if not results:
        # nothing was canonicalized (optimizer disabled); timing is the schedule's
        return qldpc_result.adjusted_makespan if include_canon_overhead \
            else qldpc_result.raw_makespan

    alpha = build_alpha_by_tier(surgery_cost_config)
    d = surgery_cost_config.code_distance
    p = factory_period

    c = 0
    makespan = 0
    for cr in results:
        t = cr.selected_prefix.tier_id if tiers == "selected" else cr.initial_tier_id
        # alpha_map.get(tier, 1.0): identical fallback to solve_efficient_schedule
        duration = max(1, round(alpha.get(int(t), 1.0) * d))
        makespan = max(makespan, c * p + duration)
        c += max(1, math.ceil(duration / p))

    if include_canon_overhead and len(results) == 1 and results[0].depth_budget is None:
        makespan += 2 * results[0].selected_prefix.depth

    return makespan


def post_canon_makespan(qldpc_result, surgery_cost_config, factory_period: int) -> int:
    """Makespan using the end cycles of the FINAL selected canonicalization candidates.

    Post-canon counterpart of QLDPCSlackScheduleOptimizationResult.adjusted_makespan.
    """
    return replay_makespan(qldpc_result, surgery_cost_config, factory_period,
                           tiers="selected", include_canon_overhead=True)


def check_replay(qldpc_result, surgery_cost_config, factory_period: int) -> None:
    """Assert the initial-tier replay reproduces the pipeline's makespans exactly.

    Guards against any mismatch in sub-batch order, count, or tier between the
    scheduler and the optimizer.  Raises AssertionError on disagreement.
    """
    raw = replay_makespan(qldpc_result, surgery_cost_config, factory_period,
                          tiers="initial", include_canon_overhead=False)
    adj = replay_makespan(qldpc_result, surgery_cost_config, factory_period,
                          tiers="initial", include_canon_overhead=True)
    assert raw == qldpc_result.raw_makespan, (
        f"replay(initial) raw makespan {raw} != pipeline raw_makespan "
        f"{qldpc_result.raw_makespan}")
    assert adj == qldpc_result.adjusted_makespan, (
        f"replay(initial) adjusted makespan {adj} != pipeline adjusted_makespan "
        f"{qldpc_result.adjusted_makespan}")


def tier_change_count(qldpc_result) -> int:
    """Number of sub-batches whose selected tier differs from the scheduled tier."""
    return sum(1 for cr in qldpc_result.clique_results
               if int(cr.selected_prefix.tier_id) != int(cr.initial_tier_id))

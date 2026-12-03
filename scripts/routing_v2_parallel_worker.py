"""routing_v2_parallel_worker.py -- per-sub-batch work units for the parallel v2 routing generator.

Each function is the body of one iteration of a serial loop in
make_qldpc_pipeline_dp_asap_gridtrans_routing_v2.py (Section 8 validation gate,
Section 9 feasible-pool construction), moved to module level so that
ProcessPoolExecutor workers can import it: on Windows each worker is a fresh
interpreter and cannot receive a function defined in a notebook cell.

The functions read no globals and share no random state (each sub-batch's random
seeds come from its own index), so running them in parallel gives exactly the
serial result.  Every result is tagged with its sub-batch index so the caller
can reassemble them in sub-batch order.
"""
from routing_aware_canon import (
    CostWeights, pipeline_seed_set, routing_aware_trace, score_steps, tier_budget,
    validate_all_deterministic,
)


def validate_subbatch(args):
    """Section 8 body for one sub-batch: the 9 deterministic seeds vs the pipeline tracer.

    Returns (index, [(seed_id, matched), ...]).
    """
    i, H, total_n, n_data, mu, ancilla = args
    return i, validate_all_deterministic(H, total_n, n_data, mu, ancilla)


def pool_for_subbatch(args):
    """Section 9 body for one sub-batch at one (p, beta).

    Traces the 17 pipeline seeds, scores every snapshot, and keeps the ones whose
    routed depth fits the tier budget -- computed with beta * alpha_tau when the
    snapshot's PPMs cross modules (R_meas > 0), with the base alpha_tau otherwise.

    Returns (index, feasible pool, set of tiers seen over all scored snapshots).
    """
    (i, H, total_n, n_data, mu, ancilla, beta, p, n_random, rng_seed,
     surgery_base, surgery_cross) = args
    # S_tau does not depend on alpha, so scoring uses the base config
    w0 = CostWeights(surgery=surgery_base, lam_meas=0.0, lam_circ=0.0)
    pool, seen = [], set()
    for _sid, Hs, kw in pipeline_seed_set(H, n_random=n_random, rng_seed=rng_seed):
        res = routing_aware_trace(Hs, total_n, n_data, mu,
                                  frozen_qubits=frozenset(ancilla), beta=beta, **kw)
        for e in score_steps(res, n_data, total_n, mu, w0):
            seen.add(e["tier"])
            surg = surgery_cross if e["r_meas"] > 0 else surgery_base
            if e["depth"] <= tier_budget(e["tier"], surg, p):
                pool.append(e)
    return i, pool, seen

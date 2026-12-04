import QLDPC.Schedule.Reorder

/-!
# Critical-path depth, Kahn schedules and the greedy baseline (item 3)

Planned content:
* the dependency DAG (edge `i -> j` iff `i < j` and rotations `i`, `j` anticommute);
* the ASAP dynamic program gives `M0` = length of the longest anticommuting chain, and no valid schedule
  uses fewer slots;
* every schedule produced by the windowed Kahn procedure (each rotation between its ASAP and ALAP slot) is
  valid and uses exactly `M0` slots;
* the greedy baseline is a valid schedule, hence `N_greedy >= M0`.

Models: `critical_path_dp.compute_asap_slots`, `critical_path_dp.compute_candidate_slots`,
`critical_path_dp._deterministic_greedy_kahn_schedule`, `critical_path_dp.greedy_parallel_slots`.
Paper: `eq:depth_reduction`; "every Kahn candidate attains M0" (`sec:kahn`).

Status: not started (M0 skeleton).
-/

namespace QLDPC.Schedule

end QLDPC.Schedule

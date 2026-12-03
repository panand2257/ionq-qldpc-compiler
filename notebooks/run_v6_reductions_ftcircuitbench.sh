#!/usr/bin/env bash
# v6 FTCircuitBench reductions batch (11 circuits, the same set as the published ftcircuitbench-v1 reports).
# Full pipeline at every regime point: every unique Kahn candidate (K=5) batched and
# canonicalized with 17 seeds at (F,p) in {(10,50),(10,100)} x d in {8,16}.
# Order: quickest first (by v5 run time).  Circuits with an existing report are skipped (resume).
# Output: final-report/v6/reductions/ftcircuitbench/, notebooks-v6/reductions/ftcircuitbench/
cd "$(dirname "$0")/.." || exit 1
LOG=notebooks/run_v6_reductions_ftcircuitbench.log
CIRCUITS="ising_1d_9q ising_2d_9q ising_2d_triangular_9q heisenberg_1d_9q ising_2d_triangular_36q heisenberg_2d_9q fermi_hubbard_2d_18q ising_1d_36q
          fermi_hubbard_1d_18q ising_1d_64q ising_2d_36q"

echo "=== batch start $(date '+%F %T')" >> "$LOG"
n_ok=0; n_fail=0
for name in $CIRCUITS; do
  # resume support: a report is only written after a circuit completes
  if [ -f "final-report/v6/reductions/ftcircuitbench/qldpc_pipeline_dp_asap_ftcircuitbench_${name}.html" ]; then
    echo "--- $name skipped (report already exists)" >> "$LOG"; continue
  fi
  t0=$(date +%s)
  echo "--- $name start $(date '+%F %T')" >> "$LOG"
  if python -B notebooks/make_qldpc_pipeline_dp_asap_ftcircuitbench_demo_fullsel.py "$name" --version=v6 >> "$LOG" 2>&1; then
    n_ok=$((n_ok + 1)); echo "--- $name OK ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  else
    n_fail=$((n_fail + 1)); echo "--- $name FAILED ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  fi
done
echo "=== batch done $(date '+%F %T'): $n_ok ok, $n_fail failed" >> "$LOG"

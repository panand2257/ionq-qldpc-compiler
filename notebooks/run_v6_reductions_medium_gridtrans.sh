#!/usr/bin/env bash
# v6 medium-tier reductions batch (gridtrans QASMBench medium-size, 14 circuits).
# Full pipeline at every regime point: every unique Kahn candidate batched and
# canonicalized with 17 seeds at (F,p) in {(4,50),(4,100),(10,50),(10,100)} x d in {8,16}.
# Output: final-report/v6/reductions/medium-gridtrans/, notebooks-v6/reductions/medium-gridtrans/
cd "$(dirname "$0")/.." || exit 1
LOG=notebooks/run_v6_reductions_medium_gridtrans.log
CIRCUITS="bigadder_n18 dnn_n16 gcm_n13 ising_n26 knn_n25 multiplier_n15 multiply_n13
          qf21_n15 qft_n18 qram_n20 sat_n11 square_root_n18 swap_test_n25 wstate_n27"

echo "=== batch start $(date '+%F %T')" >> "$LOG"
n_ok=0; n_fail=0
for name in $CIRCUITS; do
  # resume support: a report is only written after a circuit completes
  if [ -f "final-report/v6/reductions/medium-gridtrans/qldpc_pipeline_dp_asap_gridtrans_demo_medium_${name}.html" ]; then
    echo "--- $name skipped (report already exists)" >> "$LOG"; continue
  fi
  t0=$(date +%s)
  echo "--- $name start $(date '+%F %T')" >> "$LOG"
  if python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_medium_fullsel.py "$name" --version=v6 >> "$LOG" 2>&1; then
    n_ok=$((n_ok + 1)); echo "--- $name OK ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  else
    n_fail=$((n_fail + 1)); echo "--- $name FAILED ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  fi
done
echo "=== batch done $(date '+%F %T'): $n_ok ok, $n_fail failed" >> "$LOG"

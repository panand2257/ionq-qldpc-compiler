#!/usr/bin/env bash
# v6 large-tier reductions batch (28 circuits, the same set as the published large-gridtrans-v5 reports).
# Full pipeline at every regime point: every unique Kahn candidate (K=5) batched and
# canonicalized with 17 seeds at (F,p) in {(10,50),(10,100)} x d in {8,16}.
# Order: quickest first (by v5 run time).  Circuits with an existing report are skipped (resume).
# Output: final-report/v6/reductions/large-gridtrans/, notebooks-v6/reductions/large-gridtrans/
cd "$(dirname "$0")/.." || exit 1
LOG=notebooks/run_v6_reductions_large_gridtrans.log
CIRCUITS="adder_n28 knn_n31 multiplier_n45 wstate_n36 knn_n41 swap_test_n41 adder_n64 adder_n118
          knn_n67 ising_n34 swap_test_n83 dnn_n33 ising_n42 wstate_n76 qugan_n39 swap_test_n115
          knn_n129 dnn_n51 qugan_n71 wstate_n118 ising_n66 ising_n98 adder_n433 qugan_n111
          multiplier_n75 knn_n341 swap_test_n361 qft_n29"

echo "=== batch start $(date '+%F %T')" >> "$LOG"
n_ok=0; n_fail=0
for name in $CIRCUITS; do
  # resume support: a report is only written after a circuit completes
  if [ -f "final-report/v6/reductions/large-gridtrans/qldpc_pipeline_dp_asap_gridtrans_demo_large_${name}.html" ]; then
    echo "--- $name skipped (report already exists)" >> "$LOG"; continue
  fi
  t0=$(date +%s)
  echo "--- $name start $(date '+%F %T')" >> "$LOG"
  if python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_large_fullsel.py "$name" --version=v6 >> "$LOG" 2>&1; then
    n_ok=$((n_ok + 1)); echo "--- $name OK ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  else
    n_fail=$((n_fail + 1)); echo "--- $name FAILED ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  fi
done
echo "=== batch done $(date '+%F %T'): $n_ok ok, $n_fail failed" >> "$LOG"

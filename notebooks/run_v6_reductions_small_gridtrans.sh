#!/usr/bin/env bash
# v6 small-tier reductions batch (gridtrans QASMBench small-size, 23 circuits).
# Full pipeline at every regime point: every unique Kahn candidate batched and
# canonicalized with 17 seeds at (F,p) in {(4,50),(4,100),(10,50),(10,100)} x d in {8,16}.
# Output: final-report/v6/reductions/small-gridtrans/, notebooks-v6/reductions/small-gridtrans/
cd "$(dirname "$0")/.." || exit 1
LOG=notebooks/run_v6_reductions_small_gridtrans.log
CIRCUITS="bell_n4 fredkin_n3 toffoli_n3 adder_n4 simon_n6 adder_n10 wstate_n3 variational_n4
          linearsolver_n3 sat_n11 quantumwalks_n2 qaoa_n3 qft_n4 vqe_n4 basis_change_n3 qpe_n9
          pea_n5 dnn_n2 qaoa_n6 ising_n10 dnn_n8 basis_trotter_n4 hhl_n7"

echo "=== batch start $(date '+%F %T')" >> "$LOG"
n_ok=0; n_fail=0
for name in $CIRCUITS; do
  t0=$(date +%s)
  echo "--- $name start $(date '+%F %T')" >> "$LOG"
  if python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_demo_fullsel.py "$name" --version=v6 >> "$LOG" 2>&1; then
    n_ok=$((n_ok + 1)); echo "--- $name OK ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  else
    n_fail=$((n_fail + 1)); echo "--- $name FAILED ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  fi
done
echo "=== batch done $(date '+%F %T'): $n_ok ok, $n_fail failed" >> "$LOG"

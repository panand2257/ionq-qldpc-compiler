#!/usr/bin/env bash
# v6 F x p heatmap sweeps (paper Figs. 4-6, 17-19): full pipeline at every sweep point,
# F in {1,4,6,8,10} x p in {20,...,120}, d=8; every unique Kahn candidate canonicalized with 17 seeds.
# K = 10 (small, medium), 5 (large).  Circuits with an existing report are skipped (resume).
# Output: final-report/v6/F-p-heatmap/ (HTML + <circuit>_sweep1d.json + <circuit>_sweep2d.json)
cd "$(dirname "$0")/.." || exit 1
LOG=notebooks/run_v6_fp_heatmap_gridtrans.log
RUNS="small:sat_n11 medium:qram_n20 large:multiplier_n45"

echo "=== batch start $(date '+%F %T')" >> "$LOG"
n_ok=0; n_fail=0
for run in $RUNS; do
  tier=${run%%:*}; name=${run#*:}
  if [ -f "final-report/v6/F-p-heatmap/qldpc_pipeline_dp_asap_gridtrans_fp_heatmap_${tier}_${name}.html" ]; then
    echo "--- $name ($tier) skipped (report already exists)" >> "$LOG"; continue
  fi
  t0=$(date +%s)
  echo "--- $name ($tier) start $(date '+%F %T')" >> "$LOG"
  if python -B notebooks/make_qldpc_pipeline_dp_asap_gridtrans_fp_heatmap_fullsel.py "$name" --tier=$tier --version=v6 >> "$LOG" 2>&1; then
    n_ok=$((n_ok + 1)); echo "--- $name ($tier) OK ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  else
    n_fail=$((n_fail + 1)); echo "--- $name ($tier) FAILED ($(( $(date +%s) - t0 )) s)" >> "$LOG"
  fi
done
echo "=== batch done $(date '+%F %T'): $n_ok ok, $n_fail failed" >> "$LOG"

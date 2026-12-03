# Routing v2: QASMBench medium-size, gridsynth (clifford-t-pbc-gridtrans)

F = 10, p = 100, d = 8; cost S_τ + λ·S_0·(R_meas + 2R_circ), λ = link price as a fraction of the clique's initial space S_0.  ΔS = ΣS_τ(β=16, λ=10) / ΣS_τ(β=1, λ=0) − 1, relative to the unmodified pipeline; ΔT = T_post(β=16, λ=10) / T_post(β=16, λ=0) − 1, relative to routing-blind selection at β = 16; T_post is the post-canon makespan.

| circuit | qubits | T-PPRs | sub-batches | ΣS_τ (β=1, λ=0) | ΔS | T_post (β=16, λ=0) | ΔT | status |
|---|---|---|---|---|---|---|---|---|
| multiply_n13 | 13 | 32 | 4 | 26373.3 | +5.8% | 508 | -39.4% | ok |
| bigadder_n18 | 18 | 64 | 12 | 98142.5 | +25.5% | 7112 | +0.0% | ok |
| qram_n20 | 20 | 96 | 12 | 83223.9 | +8.5% | 1928 | -21.8% | ok |
| multiplier_n15 | 15 | 70 | 12 | 56501.5 | +9.0% | 1908 | -21.0% | ok |
| sat_n11 | 11 | 126 | 31 | 89049.0 | +12.9% | 5508 | -41.8% | ok |
| knn_n25 | 25 | 674 | 85 | 403649.2 | +3.6% | 11212 | +0.0% | ok |
| swap_test_n25 | 25 | 688 | 87 | 414223.0 | +3.2% | 11556 | -0.9% | ok |
| square_root_n18 | 18 | 328 | 106 | 223545.8 | +35.6% | 19808 | -13.1% | ok |
| wstate_n27 | 27 | 1422 | 780 | 820897.3 | +7.0% | 85808 | +0.0% | ok |
| ising_n26 | 26 | 2292 | 309 | 1375016.2 | +3.8% | 39708 | +0.0% | ok |
| qf21_n15 | 15 | 3648 | 2207 | 4421740.4 | +17.9% | 754412 | -0.2% | ok |
| gcm_n13 | 13 | 11414 | 7537 | 10417898.3 | +5.1% | 1163828 | +0.0% | ok |
| qft_n18 | 18 | 13805 | 2559 | 36448642.5 | -1.2% | 1159628 | -0.1% | ok |
| dnn_n16 | 16 | 22672 | 2834 | 23084758.0 | +4.1% | 962012 | -1.3% | ok |

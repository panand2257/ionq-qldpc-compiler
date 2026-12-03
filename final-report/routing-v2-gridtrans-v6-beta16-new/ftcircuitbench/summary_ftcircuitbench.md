# Routing v2: FTCircuitBench hamiltonians_5trotter, gridsynth (clifford-t-pbc-gridtrans)

F = 10, p = 100, d = 8; cost S_τ + λ·S_0·(R_meas + 2R_circ), λ = link price as a fraction of the clique's initial space S_0.  ΔS = ΣS_τ(β=16, λ=10) / ΣS_τ(β=1, λ=0) − 1, relative to the unmodified pipeline; ΔT = T_post(β=16, λ=10) / T_post(β=16, λ=0) − 1, relative to routing-blind selection at β = 16; T_post is the post-canon makespan.

| circuit | qubits | T-PPRs | sub-batches | ΣS_τ (β=1, λ=0) | ΔS | T_post (β=16, λ=0) | ΔT | status |
|---|---|---|---|---|---|---|---|---|
| ising_1d_9q | 9 | 2870 | 1632 | 1587524.2 | +13.7% | 212528 | +0.0% | ok |
| ising_2d_9q | 9 | 4706 | 1807 | 6930934.6 | +18.7% | 881428 | +0.0% | ok |
| ising_2d_triangular_9q | 9 | 6326 | 2652 | 8877605.7 | +22.4% | 1178228 | +0.0% | ok |
| ising_1d_36q | 36 | 13750 | 6860 | 50339548.3 | +3.1% | 1871128 | -0.0% | ok |
| heisenberg_1d_9q | 9 | 16086 | 4429 | 20462507.7 | +13.3% | 1728828 | -0.3% | ok |
| fermi_hubbard_1d_18q | 18 | 16480 | 7116 | 45943637.4 | +1.2% | 3104128 | +0.0% | ok |
| ising_2d_36q | 36 | 20280 | 3678 | 125876452.0 | -0.4% | 2066728 | +0.0% | ok |
| ising_1d_64q | 64 | 24446 | 12043 | 154354433.9 | +1.8% | 3108728 | -0.0% | ok |
| fermi_hubbard_2d_18q | 18 | 27860 | 12679 | 85335526.1 | +1.5% | 5704828 | +0.0% | ok |
| ising_2d_triangular_36q | 36 | 28520 | 6779 | 24398380.7 | +18.1% | 1805912 | +0.2% | ok |
| heisenberg_2d_9q | 9 | 40548 | 16182 | 61189300.2 | +13.9% | 7394928 | -0.0% | ok |

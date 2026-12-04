/-
Axiom audit: prints the axioms each proven theorem depends on.
Run from lean/:  lake env lean Audit.lean
A fully proven theorem depends only on Lean's standard axioms (propext, Classical.choice, Quot.sound);
`sorryAx` would mean a missing proof, `Lean.ofReduceBool` a computation trusted rather than checked.
-/
import QLDPC

open QLDPC.Timing QLDPC.Surgery QLDPC.Surgery.Clique

-- Item 7: timing
#print axioms two_d_mul_budget_le
#print axioms lt_two_d_mul_succ_budget
#print axioms budget_le
#print axioms remainder_scale
#print axioms budget_scale
#print axioms budget_100_16_eq_50_8
#print axioms budget_table
#print axioms length_subBatches
#print axioms length_le_of_mem_subBatches
#print axioms flatten_chunks
#print axioms flatten_subBatches
#print axioms numSubBatches_le

-- Item 6: tiers
#print axioms disjoint_iff_load_le_one
#print axioms sameOnOverlap_iff_diversity_le_one
#print axioms Regular.commuting
#print axioms Disjoint.regular
#print axioms Disjoint.commuting
#print axioms Disjoint.sameOnOverlap
#print axioms SameOnOverlap.commuting
#print axioms classify_eq_invalid_iff
#print axioms classify_eq_t0_iff
#print axioms classify_eq_t1_iff
#print axioms classify_eq_t2_iff
#print axioms classify_eq_t3_iff
#print axioms tier_table
#print axioms tier_table_t_T
#print axioms exTier1_not_regular

-- Item 1a: Pauli algebra (fully qualified names)
#print axioms QLDPC.Pauli.σ_mul
#print axioms QLDPC.Pauli.σ_comm
#print axioms QLDPC.Pauli.tensor_mul
#print axioms QLDPC.Pauli.toMatrix_mul
#print axioms QLDPC.Pauli.toMatrix_comm
#print axioms QLDPC.Pauli.parity_eq_symplectic
#print axioms QLDPC.Pauli.multiplyPhase_eq

-- Item 1b: Clifford conjugation and the Clifford frame
#print axioms QLDPC.Pauli.rot_mul_rot
#print axioms QLDPC.Pauli.rot_neg_mul_rot
#print axioms QLDPC.Pauli.rot_conj_of_commute
#print axioms QLDPC.Pauli.rot_conj_of_anticommute
#print axioms QLDPC.Pauli.qt_conj_of_anticommute
#print axioms QLDPC.Pauli.pauli_conj_of_anticommute
#print axioms QLDPC.Pauli.toMatrix_mul_self
#print axioms QLDPC.Pauli.conjugatePauli_spec
#print axioms QLDPC.Pauli.parity_single
#print axioms QLDPC.Pauli.absorb_spec
#print axioms QLDPC.Pauli.absorbPauli_spec
#print axioms QLDPC.Pauli.represents_foldl
#print axioms QLDPC.Pauli.circuitInv_mul_circuitOp
#print axioms QLDPC.Pauli.frame_after
#print axioms QLDPC.Pauli.absorbRow_bits
#print axioms QLDPC.Pauli.sColumn_eq
#print axioms QLDPC.Pauli.hColumn_eq
#print axioms QLDPC.Pauli.cnotColumn_eq
#print axioms QLDPC.Pauli.H_conj
#print axioms QLDPC.Pauli.S_conj
#print axioms QLDPC.Pauli.hLetter_bits
#print axioms QLDPC.Pauli.sLetter_bits

-- Item 3: scheduling (fully qualified names)
#print axioms QLDPC.Schedule.prod_eq_of_respects
#print axioms QLDPC.Schedule.schedOrder_perm
#print axioms QLDPC.Schedule.schedOrder_prod
#print axioms QLDPC.Schedule.schedule_prod
#print axioms QLDPC.Schedule.slot_pairwise_commute
#print axioms QLDPC.Schedule.slot_perm_prod
#print axioms QLDPC.Schedule.rot_commute_rot
#print axioms QLDPC.Schedule.pauli_schedule_prod
#print axioms QLDPC.Schedule.chain_dp
#print axioms QLDPC.Schedule.Chain.le_dp
#print axioms QLDPC.Schedule.M0_eq_longest_chain
#print axioms QLDPC.Schedule.dp_le_of_valid
#print axioms QLDPC.Schedule.M0_le_of_valid
#print axioms QLDPC.Schedule.asap_valid
#print axioms QLDPC.Schedule.asap_lt_M0
#print axioms QLDPC.Schedule.asap_slot_nonempty
#print axioms QLDPC.Schedule.dp_add_dpRev_le
#print axioms QLDPC.Schedule.asap_le_alap
#print axioms QLDPC.Schedule.alap_lt_M0
#print axioms QLDPC.Schedule.alap_lt_of_anti
#print axioms QLDPC.Schedule.kahn_placed
#print axioms QLDPC.Schedule.kahnA_valid
#print axioms QLDPC.Schedule.kahnA_window
#print axioms QLDPC.Schedule.kahnA_makespan
#print axioms QLDPC.Schedule.greedy_valid
#print axioms QLDPC.Schedule.M0_le_greedy
#print axioms QLDPC.Schedule.simplifyAxis_survivor
#print axioms QLDPC.Schedule.simplifyAxis_count
#print axioms QLDPC.Schedule.prod_same_axis
#print axioms QLDPC.Schedule.axis_prod
#print axioms QLDPC.Schedule.perm_groupBy
#print axioms QLDPC.Schedule.slot_simplify

-- Item 4: generator recombination (fully qualified names)
#print axioms QLDPC.Surgery.joint_expand
#print axioms QLDPC.Surgery.recomb_comm
#print axioms QLDPC.Surgery.recomb
#print axioms QLDPC.Surgery.monoL_mul_self
#print axioms QLDPC.Surgery.recombWord_bits
#print axioms QLDPC.Surgery.smat_recombWord
#print axioms QLDPC.Surgery.recombWord_sign
#print axioms QLDPC.Surgery.rowops
#print axioms QLDPC.Surgery.rowMul_rowMul
#print axioms QLDPC.Surgery.rowAdd_eq
#print axioms QLDPC.Surgery.rowSwap_eq
#print axioms QLDPC.Surgery.rowAdd_track
#print axioms QLDPC.Surgery.rowSwap_track
#print axioms QLDPC.Surgery.rowAdd_inv
#print axioms QLDPC.Surgery.rowSwap_inv

-- Item 5: canonicalization
#print axioms QLDPC.Surgery.symp_transvect
#print axioms QLDPC.Surgery.symp_sColumn
#print axioms QLDPC.Surgery.symp_hColumn
#print axioms QLDPC.Surgery.symp_cnotColumn
#print axioms QLDPC.Surgery.toZ_entry
#print axioms QLDPC.Surgery.clearStep_spec
#print axioms QLDPC.Surgery.clearAll_spec
#print axioms QLDPC.Surgery.rowClear_commuting
#print axioms QLDPC.Surgery.x_zero_of_commute
#print axioms QLDPC.Surgery.step5
#print axioms QLDPC.Surgery.step6
#print axioms QLDPC.Surgery.pivotStep_spec
#print axioms QLDPC.Surgery.rowSwap_inv'
#print axioms QLDPC.Surgery.run_inv
#print axioms QLDPC.Surgery.run_canonical

-- Item 2: rewrite rules and Policy A (fully qualified names)
#print axioms QLDPC.Rotation.rot_mul_conj
#print axioms QLDPC.Rotation.rot_neg_axis
#print axioms QLDPC.Rotation.rule11
#print axioms QLDPC.Rotation.rule12
#print axioms QLDPC.Rotation.mulWord_fst_mod_two
#print axioms QLDPC.Rotation.rule1_phase
#print axioms QLDPC.Rotation.rule1_spec
#print axioms QLDPC.Rotation.ruleChain_spec
#print axioms QLDPC.Rotation.rule21
#print axioms QLDPC.Rotation.rule22
#print axioms QLDPC.Rotation.seqOp_append
#print axioms QLDPC.Rotation.conjugatePauli_phase
#print axioms QLDPC.Rotation.rot_conjugated
#print axioms QLDPC.Rotation.paStep_inv
#print axioms QLDPC.Rotation.policyA_split
#print axioms QLDPC.Rotation.policyA_correct

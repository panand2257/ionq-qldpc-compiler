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

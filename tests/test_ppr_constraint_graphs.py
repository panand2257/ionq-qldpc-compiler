"""Tests for ppr_constraint_graphs — constraint graph builder."""
from __future__ import annotations

import pytest
from math import pi

import first_pass_ppr as fp
import second_pass_commutation as sp
import ppr_constraint_graphs as cg


def setup_module():
    assert fp.load_qiskit_support() is not None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

T_LIKE_ANGLE = pi / 4
CLIFFORD_ANGLE = pi / 2


def ppr(pauli: str, angle: float = T_LIKE_ANGLE, source: str = "t", idx: int = 0) -> fp.PPR:
    return fp.PPR(pauli, angle, source, idx)


def build(pprs: list) -> cg.PPRConstraintGraphs:
    return cg.build_ppr_constraint_graphs(pprs)


# ---------------------------------------------------------------------------
# Test 1: Two commuting same-Pauli PPRs
# ---------------------------------------------------------------------------

def test_same_pauli_commute_no_anticommutation_edge():
    """X commutes X: no anticommutation, no dependency edges."""
    graphs = build([ppr("X", idx=0), ppr("X", idx=1)])
    assert graphs.metrics["num_anticommutation_edges"] == 0
    assert graphs.metrics["num_dependency_edges"] == 0


def test_same_pauli_support_overlap_creates_support_edge():
    """X and X both on qubit 0: support edge exists."""
    graphs = build([ppr("X", idx=0), ppr("X", idx=1)])
    assert graphs.metrics["num_support_constraint_edges"] == 1


# ---------------------------------------------------------------------------
# Test 2: Two anticommuting PPRs on same qubit
# ---------------------------------------------------------------------------

def test_anticommuting_single_qubit_creates_anticommutation_edge():
    """X anticommutes Z on qubit 0."""
    graphs = build([ppr("X", idx=0), ppr("Z", idx=1)])
    assert graphs.metrics["num_anticommutation_edges"] == 1


def test_anticommuting_single_qubit_creates_dependency_edge():
    graphs = build([ppr("X", idx=0), ppr("Z", idx=1)])
    assert graphs.metrics["num_dependency_edges"] == 1


def test_anticommuting_dependency_directed_from_earlier_order():
    """Dependency edge must go from earlier to later order_index."""
    # X (order 0) → Z (order 1) → dependency t0 -> t1
    graphs = build([ppr("X", idx=0), ppr("Z", idx=1)])
    assert len(graphs.dependency_edges) == 1
    ea, eb = next(iter(graphs.dependency_edges))
    na, nb = graphs.node_by_id[ea], graphs.node_by_id[eb]
    assert na.order_index < nb.order_index


def test_anticommuting_single_qubit_creates_support_edge():
    """X and Z both on qubit 0: support edge in addition to anticommutation."""
    graphs = build([ppr("X", idx=0), ppr("Z", idx=1)])
    assert graphs.metrics["num_support_constraint_edges"] == 1


# ---------------------------------------------------------------------------
# Test 3: Disjoint commuting PPRs — no edges at all
# ---------------------------------------------------------------------------

def test_disjoint_commuting_no_anticommutation():
    """XI (q0) and IZ (q1) commute — different qubit positions."""
    graphs = build([ppr("XI", idx=0), ppr("IZ", idx=1)])
    assert graphs.metrics["num_anticommutation_edges"] == 0


def test_disjoint_commuting_no_support_edge():
    """XI and IZ have disjoint supports: no support-constraint edge."""
    graphs = build([ppr("XI", idx=0), ppr("IZ", idx=1)])
    assert graphs.metrics["num_support_constraint_edges"] == 0


def test_disjoint_commuting_no_dependency():
    graphs = build([ppr("XI", idx=0), ppr("IZ", idx=1)])
    assert graphs.metrics["num_dependency_edges"] == 0


# ---------------------------------------------------------------------------
# Test 4: Support overlap with commuting Paulis
# ---------------------------------------------------------------------------

def test_overlapping_commuting_paulis_have_support_edge():
    """XZ and ZX both touch qubits 0 and 1 — support overlap."""
    graphs = build([ppr("XZ", idx=0), ppr("ZX", idx=1)])
    assert graphs.metrics["num_support_constraint_edges"] == 1


def test_overlapping_commuting_paulis_no_anticommutation():
    """XZ and ZX commute (parity = 1+1 mod 2 = 0)."""
    graphs = build([ppr("XZ", idx=0), ppr("ZX", idx=1)])
    assert graphs.metrics["num_anticommutation_edges"] == 0
    assert graphs.metrics["num_dependency_edges"] == 0


# ---------------------------------------------------------------------------
# Test 5: Anticommutation and support conflict can both be present
# ---------------------------------------------------------------------------

def test_anticommuting_and_overlapping_both_edges():
    """XI and ZI: anticommute on q0, support {0} overlaps."""
    graphs = build([ppr("XI", idx=0), ppr("ZI", idx=1)])
    assert graphs.metrics["num_anticommutation_edges"] == 1
    assert graphs.metrics["num_support_constraint_edges"] == 1
    assert graphs.metrics["num_dependency_edges"] == 1


# ---------------------------------------------------------------------------
# Test 6: Dependency direction respects original flat-sequence order
# ---------------------------------------------------------------------------

def test_dependency_direction_matches_sequence_order():
    """If Z appears before X in sequence, dependency is Z → X."""
    z_ppr = fp.PPR("Z", T_LIKE_ANGLE, "t", 0)
    x_ppr = fp.PPR("X", T_LIKE_ANGLE, "t", 1)
    # Sequence: Z first (order 0), X second (order 1)
    graphs = build([z_ppr, x_ppr])
    assert len(graphs.dependency_edges) == 1
    ea, eb = next(iter(graphs.dependency_edges))
    assert graphs.node_by_id[ea].pauli_label == "Z"
    assert graphs.node_by_id[eb].pauli_label == "X"


def test_dependency_direction_reversed_sequence():
    """If X appears before Z, dependency is X → Z."""
    x_ppr = fp.PPR("X", T_LIKE_ANGLE, "t", 0)
    z_ppr = fp.PPR("Z", T_LIKE_ANGLE, "t", 1)
    graphs = build([x_ppr, z_ppr])
    ea, eb = next(iter(graphs.dependency_edges))
    assert graphs.node_by_id[ea].pauli_label == "X"
    assert graphs.node_by_id[eb].pauli_label == "Z"


# ---------------------------------------------------------------------------
# Test 7: Only non-Clifford PPRs are included
# ---------------------------------------------------------------------------

def test_t_like_ppr_is_included():
    """pi/4 angle (T-like) creates a node."""
    graphs = build([fp.PPR("Z", pi / 4, "t", 0)])
    assert len(graphs.nodes) == 1


def test_clifford_ppr_is_excluded():
    """pi/2 angle (Clifford quarter-turn) does NOT create a node."""
    graphs = build([fp.PPR("Z", CLIFFORD_ANGLE, "s", 0)])
    assert len(graphs.nodes) == 0


def test_mixed_sequence_only_t_like_nodes():
    """S, T, T, S → only 2 nodes."""
    seq = [
        fp.PPR("ZI", CLIFFORD_ANGLE, "s", 0),
        fp.PPR("IZ", T_LIKE_ANGLE, "t", 1),
        fp.PPR("ZI", T_LIKE_ANGLE, "t", 2),
        fp.PPR("IZ", CLIFFORD_ANGLE, "s", 3),
    ]
    graphs = build(seq)
    assert len(graphs.nodes) == 2


def test_clifford_between_t_gates_skipped_in_order_index():
    """order_index counts position in the FULL flat sequence, not the T-only subsequence."""
    s_ppr = fp.PPR("ZI", CLIFFORD_ANGLE, "s", 0)   # seq position 0, skipped
    t0 = fp.PPR("ZI", T_LIKE_ANGLE, "t", 1)        # seq position 1
    t1 = fp.PPR("ZI", T_LIKE_ANGLE, "t", 2)        # seq position 2
    graphs = build([s_ppr, t0, t1])
    assert graphs.nodes[0].order_index == 1
    assert graphs.nodes[1].order_index == 2


# ---------------------------------------------------------------------------
# Test 8: Validation catches bad edge endpoint
# ---------------------------------------------------------------------------

def test_validation_rejects_unknown_endpoint():
    graphs = build([fp.PPR("Z", T_LIKE_ANGLE, "t", 0)])
    # Inject a bad edge
    graphs.dependency_edges.add(("t0", "t_NONEXISTENT"))
    with pytest.raises(cg.ConstraintGraphValidationError, match="unknown endpoint"):
        cg.validate_ppr_constraint_graphs(graphs)


def test_validation_rejects_self_edge():
    graphs = build([fp.PPR("Z", T_LIKE_ANGLE, "t", 0)])
    graphs.dependency_edges.add(("t0", "t0"))
    with pytest.raises(cg.ConstraintGraphValidationError, match="self-edge"):
        cg.validate_ppr_constraint_graphs(graphs)


def test_validation_rejects_wrong_dependency_order():
    """Dependency edge pointing backwards in order_index should fail."""
    t0 = fp.PPR("X", T_LIKE_ANGLE, "t", 0)
    t1 = fp.PPR("Z", T_LIKE_ANGLE, "t", 1)
    graphs = build([t0, t1])
    # Clear the correct edge and add the reversed one
    graphs.dependency_edges.clear()
    graphs.dependency_edges.add(("t1", "t0"))  # reversed
    with pytest.raises(cg.ConstraintGraphValidationError, match="violates sequence order"):
        cg.validate_ppr_constraint_graphs(graphs)


# ---------------------------------------------------------------------------
# Test 9: per_qubit_nodes correctness
# ---------------------------------------------------------------------------

def test_per_qubit_nodes_populated_correctly():
    """t0=XI (q0), t1=IZ (q1), t2=ZI (q0)."""
    seq = [
        fp.PPR("XI", T_LIKE_ANGLE, "t", 0),  # t0, support=(0,)
        fp.PPR("IZ", T_LIKE_ANGLE, "t", 1),  # t1, support=(1,)
        fp.PPR("ZI", T_LIKE_ANGLE, "t", 2),  # t2, support=(0,)
    ]
    graphs = build(seq)
    assert set(graphs.per_qubit_nodes[0]) == {"t0", "t2"}
    assert set(graphs.per_qubit_nodes[1]) == {"t1"}


# ---------------------------------------------------------------------------
# Test 10: Node fields are correct
# ---------------------------------------------------------------------------

def test_node_order_index_matches_flat_sequence_position():
    clifford = fp.PPR("ZI", CLIFFORD_ANGLE, "s", 0)   # position 0, skipped
    t_ppr = fp.PPR("IZ", T_LIKE_ANGLE, "t", 1)        # position 1
    graphs = build([clifford, t_ppr])
    assert graphs.nodes[0].order_index == 1


def test_node_pauli_label_matches_ppr():
    graphs = build([fp.PPR("XYZ", T_LIKE_ANGLE, "t", 0)])
    assert graphs.nodes[0].pauli_label == "XYZ"
    assert graphs.nodes[0].pauli_weight == 3


def test_node_support_is_correct():
    graphs = build([fp.PPR("IXI", T_LIKE_ANGLE, "t", 0)])
    assert graphs.nodes[0].support == (1,)


def test_node_angle_units_for_t_gate():
    """T gate: qiskit_angle = π/4; Litinski angle = π/8 = 1 × (π/8). angle_units = 1."""
    graphs = build([fp.PPR("Z", T_LIKE_ANGLE, "t", 0)])
    assert graphs.nodes[0].angle_units == 1


def test_node_angle_units_for_tdg_gate():
    """Tdg gate: qiskit_angle = -π/4; angle_units = -1."""
    graphs = build([fp.PPR("Z", -T_LIKE_ANGLE, "tdg", 0)])
    assert graphs.nodes[0].angle_units == -1


def test_node_layer_index_is_none_for_flat_sequence():
    graphs = build([fp.PPR("Z", T_LIKE_ANGLE, "t", 0)])
    assert graphs.nodes[0].layer_index is None


# ---------------------------------------------------------------------------
# Test 11: Metrics are correct
# ---------------------------------------------------------------------------

def test_metrics_num_nodes_matches():
    seq = [fp.PPR("Z", T_LIKE_ANGLE, "t", i) for i in range(5)]
    graphs = build(seq)
    assert graphs.metrics["num_nodes"] == 5


def test_metrics_empty_sequence():
    graphs = build([])
    m = graphs.metrics
    assert m["num_nodes"] == 0
    assert m["num_dependency_edges"] == 0
    assert m["max_pauli_weight"] == 0
    assert m["anticommutation_density"] == 0.0


def test_anticommutation_density_full_anticommuting():
    """All pairs anticommute: density = 1.0."""
    # X, Z, Y — all pairs anticommute (single qubit)
    seq = [
        fp.PPR("X", T_LIKE_ANGLE, "t", 0),
        fp.PPR("Z", T_LIKE_ANGLE, "t", 1),
        fp.PPR("Y", T_LIKE_ANGLE, "t", 2),
    ]
    graphs = build(seq)
    # 3 pairs, all anticommuting
    assert graphs.metrics["num_anticommutation_edges"] == 3
    assert abs(graphs.metrics["anticommutation_density"] - 1.0) < 1e-9


def test_anticommutation_density_zero_commuting():
    """All pairs commute: density = 0.0."""
    seq = [
        fp.PPR("X", T_LIKE_ANGLE, "t", 0),
        fp.PPR("X", T_LIKE_ANGLE, "t", 1),
        fp.PPR("X", T_LIKE_ANGLE, "t", 2),
    ]
    graphs = build(seq)
    assert graphs.metrics["anticommutation_density"] == 0.0


# ---------------------------------------------------------------------------
# Test 12: Integration — existing pipeline
# ---------------------------------------------------------------------------

def test_integration_small_circuit():
    """first pass → second pass → build_ppr_constraint_graphs on test circuit."""
    circuit = fp.create_test_circuit()
    _, raw_seq = fp.expand_circuit_to_raw_pprs(circuit)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)

    graphs = cg.build_ppr_constraint_graphs(final_seq)

    assert len(graphs.nodes) >= 1
    assert graphs.metrics["num_nodes"] == len(graphs.nodes)
    assert graphs.metrics["num_nodes"] > 0
    # Validate passes
    cg.validate_ppr_constraint_graphs(graphs)


def test_integration_toffoli():
    """Toffoli (7 T-like gates) → constraint graphs."""
    qc = fp.QuantumCircuit(3)
    qc.h(2)
    qc.cx(1, 2); qc.tdg(2)
    qc.cx(0, 2); qc.t(2)
    qc.cx(1, 2); qc.tdg(2)
    qc.cx(0, 2); qc.t(1); qc.t(2); qc.h(2)
    qc.cx(0, 1); qc.t(0); qc.tdg(1); qc.cx(0, 1)

    _, raw_seq = fp.expand_circuit_to_raw_pprs(qc)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)

    graphs = cg.build_ppr_constraint_graphs(final_seq)

    assert graphs.metrics["num_nodes"] == 7
    cg.validate_ppr_constraint_graphs(graphs)
    # Metrics are populated
    assert "anticommutation_density" in graphs.metrics
    assert "support_constraint_density" in graphs.metrics


def test_integration_tht_noncommuting():
    """T H T on one qubit produces anticommuting T-like PPRs after the second pass.

    The second pass commutes the H decomposition [R_Z, R_X, R_Z] rightward
    past the second T = R_Z(pi/4) via Rule 1.2 (anticommuting propagation),
    transforming its axis: Z → Y → X after two anticommuting steps.
    Result: R_Z(pi/4) then R_X(±pi/4).  Z and X anticommute.

    This is the counterexample showing second-pass output does NOT guarantee
    commuting T-like PPRs.  anticommutation_edges and dependency_edges must
    be non-empty for this circuit.
    """
    qc = fp.QuantumCircuit(1)
    qc.t(0)
    qc.h(0)
    qc.t(0)

    _, raw_seq = fp.expand_circuit_to_raw_pprs(qc)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)

    graphs = cg.build_ppr_constraint_graphs(final_seq)
    cg.validate_ppr_constraint_graphs(graphs)

    t_paulis = [n.pauli_label for n in graphs.nodes]
    assert graphs.metrics["num_nodes"] == 2, (
        f"Expected 2 T-like nodes, got {graphs.metrics['num_nodes']}"
    )
    assert graphs.metrics["num_anticommutation_edges"] == 1, (
        f"Expected 1 anticommutation edge for T H T circuit, got "
        f"{graphs.metrics['num_anticommutation_edges']}. "
        f"T-like Pauli axes after second pass: {t_paulis}"
    )
    assert graphs.metrics["num_dependency_edges"] == 1, (
        f"Expected 1 dependency edge for T H T circuit, got "
        f"{graphs.metrics['num_dependency_edges']}"
    )


# ---------------------------------------------------------------------------
# Test 13: nodes_to_table and edges_to_table
# ---------------------------------------------------------------------------

def test_nodes_to_table_has_correct_columns():
    graphs = build([fp.PPR("XZ", T_LIKE_ANGLE, "t", 0)])
    table = cg.nodes_to_table(graphs)
    assert len(table) == 1
    row = table[0]
    for col in ("node_id", "ppr_id", "order_index", "pauli_label", "pauli_weight"):
        assert col in row, f"Missing column: {col}"


def test_edges_to_table_unknown_type_raises():
    graphs = build([])
    with pytest.raises(ValueError, match="Unknown edge_type"):
        cg.edges_to_table(graphs, "invalid_type")


def test_edges_to_table_dependency():
    graphs = build([
        fp.PPR("X", T_LIKE_ANGLE, "t", 0),
        fp.PPR("Z", T_LIKE_ANGLE, "t", 1),
    ])
    table = cg.edges_to_table(graphs, "dependency")
    assert len(table) == 1
    assert table[0]["edge_type"] == "dependency"


# ---------------------------------------------------------------------------
# Test 14: validate passes on clean graphs
# ---------------------------------------------------------------------------

def test_validate_clean_empty_graphs():
    graphs = build([])
    cg.validate_ppr_constraint_graphs(graphs)  # must not raise


def test_validate_clean_single_node():
    graphs = build([fp.PPR("Z", T_LIKE_ANGLE, "t", 0)])
    cg.validate_ppr_constraint_graphs(graphs)


def test_validate_clean_toffoli():
    qc = fp.QuantumCircuit(3)
    qc.h(2)
    qc.cx(1, 2); qc.tdg(2)
    qc.cx(0, 2); qc.t(2)
    qc.cx(1, 2); qc.tdg(2)
    qc.cx(0, 2); qc.t(1); qc.t(2); qc.h(2)
    qc.cx(0, 1); qc.t(0); qc.tdg(1); qc.cx(0, 1)
    _, raw_seq = fp.expand_circuit_to_raw_pprs(qc)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)
    graphs = cg.build_ppr_constraint_graphs(final_seq)
    cg.validate_ppr_constraint_graphs(graphs)

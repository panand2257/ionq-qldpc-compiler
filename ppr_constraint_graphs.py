"""ppr_constraint_graphs.py

Scheduler-independent constraint graphs from the flat second-pass PPR sequence.

Three edge sets over non-Clifford (T-like) PPR nodes:

    dependency_edges         directed  i -> j  if P_i anticommutes P_j and order(i) < order(j)
    anticommutation_edges    undirected {i,j}   if P_i anticommutes P_j
    support_constraint_edges undirected {i,j}   if support(P_i) ∩ support(P_j) ≠ ∅

Key conceptual distinction
--------------------------
Anticommutation  →  semantic ordering constraint.
                    Non-Clifford PPRs that anticommute cannot be freely swapped
                    while remaining in simple PPR form.
Support overlap  →  hardware / resource conflict.
                    Two PPRs share a logical qubit, so a future scheduler may
                    not be able to execute them at the same time.
These are independent properties: a pair can satisfy both, one, or neither.

What this module does NOT do
-----------------------------
* Re-layer the sequence.
* Schedule anything.
* Modify the PPR sequence.
* Implement CP-SAT or any scheduler.

Usage::

    import first_pass_ppr as fp
    import second_pass_commutation as sp
    import ppr_constraint_graphs as cg

    fp.load_qiskit_support()
    _, raw_seq = fp.expand_circuit_to_raw_pprs(circuit)
    final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)

    graphs = cg.build_ppr_constraint_graphs(final_seq)
    cg.print_ppr_constraint_graph_summary(graphs)
    cg.validate_ppr_constraint_graphs(graphs)
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from math import pi
from typing import Sequence

import first_pass_ppr as fp
import second_pass_commutation as sp


# ---------------------------------------------------------------------------
# Constants (reuse repo strings to avoid drift)
# ---------------------------------------------------------------------------

_T_LIKE = sp.T_LIKE
_PI = math.pi


# ---------------------------------------------------------------------------
# TPPRNode
# ---------------------------------------------------------------------------

@dataclass
class TPPRNode:
    """One non-Clifford (T-like) PPR in the constraint graph.

    Fields
    ------
    node_id:
        Short stable identifier, e.g. "t0", "t1", ... based on position in
        the non-Clifford sub-sequence.
    ppr_id:
        Human-readable provenance string: "{source_gate}[{source_index}]_{pauli}".
    order_index:
        Position of this PPR in the flat second-pass sequence (0-based,
        counting ALL PPRs — Clifford and non-Clifford).
    layer_index:
        None when built from a flat sequence (no layer structure).
        Set by the caller if layered input is available.
    pauli_word / pauli_label:
        Pauli string in logical qubit order (character 0 = qubit 0).
    angle:
        qiskit_angle in radians.
    angle_units:
        Litinski angle in integer units of π/8 (round(angle*4/π)), or None.
    support:
        Sorted tuple of qubit indices where the Pauli letter is not 'I'.
    pauli_weight:
        Number of non-identity Pauli letters.
    metadata:
        source_gate, source_index from the original PPR.
    """
    node_id: str
    ppr_id: str
    order_index: int
    layer_index: int | None

    pauli_word: str
    pauli_label: str
    angle: float
    angle_units: int | None

    support: tuple[int, ...]
    pauli_weight: int
    metadata: dict


# ---------------------------------------------------------------------------
# PPRConstraintGraphs
# ---------------------------------------------------------------------------

@dataclass
class PPRConstraintGraphs:
    """Container for the three constraint graph edge sets.

    Fields
    ------
    nodes:
        All non-Clifford T-like PPR nodes in flat-sequence order.
    node_by_id:
        Fast lookup by node_id string.
    dependency_edges:
        Directed edges (src_id, dst_id) where src.order_index < dst.order_index
        and the two Paulis anticommute.
    anticommutation_edges:
        Undirected canonical edges {(min_lex_id, max_lex_id)} for
        anticommuting pairs.
    support_constraint_edges:
        Undirected canonical edges for pairs whose qubit supports overlap.
    per_qubit_nodes:
        per_qubit_nodes[q] = ordered list of node IDs whose support contains q.
        Useful as CP-SAT NoOverlap constraint input per logical qubit.
    metrics:
        Summary statistics (see build_ppr_constraint_graphs).
    logs:
        Debug log lines from graph construction.
    """
    nodes: list[TPPRNode]
    node_by_id: dict[str, TPPRNode]

    dependency_edges: set[tuple[str, str]]
    anticommutation_edges: set[tuple[str, str]]
    support_constraint_edges: set[tuple[str, str]]

    per_qubit_nodes: dict[int, list[str]]

    metrics: dict
    logs: list


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class ConstraintGraphValidationError(Exception):
    """Raised by validate_ppr_constraint_graphs on structural inconsistency."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_t_like(ppr: fp.PPR) -> bool:
    return fp.angle_classification(ppr.qiskit_angle) == _T_LIKE


def _ppr_id(ppr: fp.PPR) -> str:
    return f"{ppr.source_gate}[{ppr.source_index}]_{ppr.pauli}"


def _angle_units(angle: float) -> int | None:
    """Litinski angle in integer units of π/8, or None if not exactly rational."""
    k = angle * 4.0 / _PI
    rounded = round(k)
    if math.isclose(k, rounded, abs_tol=1e-9):
        return rounded
    return None


def _undirected(id_a: str, id_b: str) -> tuple[str, str]:
    """Canonical undirected edge: lexicographically smaller ID first."""
    return (id_a, id_b) if id_a < id_b else (id_b, id_a)


# ---------------------------------------------------------------------------
# Public: build_ppr_constraint_graphs
# ---------------------------------------------------------------------------

def build_ppr_constraint_graphs(
    second_pass_output: Sequence[fp.PPR],
) -> PPRConstraintGraphs:
    """Build scheduler-independent constraint graphs from the flat second-pass output.

    Parameters
    ----------
    second_pass_output:
        Flat list[PPR] — the first element of the tuple returned by
        ``second_pass_commutation.commute_cliffords_right_step_by_step``.
        Clifford and non-Clifford PPRs may be interleaved; only T-like
        non-Clifford PPRs are included in the graphs.

    Returns
    -------
    PPRConstraintGraphs
        Three edge sets, per-qubit node lists, and summary metrics.
        Call ``validate_ppr_constraint_graphs`` to verify structural invariants.
    """
    logs: list[str] = []

    # -----------------------------------------------------------------------
    # Step 1 — extract non-Clifford (T-like) nodes, preserving flat order
    # -----------------------------------------------------------------------
    nodes: list[TPPRNode] = []
    t_counter = 0
    for seq_idx, ppr in enumerate(second_pass_output):
        classification = fp.angle_classification(ppr.qiskit_angle)
        if classification != _T_LIKE:
            logs.append(f"skip seq[{seq_idx}] {ppr.pauli!r} ({classification})")
            continue

        support = tuple(
            i for i, c in enumerate(ppr.pauli) if c != "I"
        )
        node = TPPRNode(
            node_id=f"t{t_counter}",
            ppr_id=_ppr_id(ppr),
            order_index=seq_idx,
            layer_index=None,
            pauli_word=ppr.pauli,
            pauli_label=ppr.pauli,
            angle=ppr.qiskit_angle,
            angle_units=_angle_units(ppr.qiskit_angle),
            support=support,
            pauli_weight=fp.pauli_weight(ppr.pauli),
            metadata={
                "source_gate": ppr.source_gate,
                "source_index": ppr.source_index,
            },
        )
        nodes.append(node)
        logs.append(f"node {node.node_id}: seq[{seq_idx}] {ppr.pauli}")
        t_counter += 1

    node_by_id: dict[str, TPPRNode] = {n.node_id: n for n in nodes}

    # -----------------------------------------------------------------------
    # Step 2 — anticommutation and support-constraint edges (all O(n²) pairs)
    # -----------------------------------------------------------------------
    anticommutation_edges: set[tuple[str, str]] = set()
    support_constraint_edges: set[tuple[str, str]] = set()

    for i, ni in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            nj = nodes[j]
            # Anticommutation: use repo's existing function
            if not sp.pauli_commutes(ni.pauli_word, nj.pauli_word):
                anticommutation_edges.add(_undirected(ni.node_id, nj.node_id))
            # Support conflict: non-empty intersection
            if set(ni.support) & set(nj.support):
                support_constraint_edges.add(_undirected(ni.node_id, nj.node_id))

    # -----------------------------------------------------------------------
    # Step 3 — dependency edges: directed, anticommuting + original order
    # -----------------------------------------------------------------------
    dependency_edges: set[tuple[str, str]] = set()
    for ea, eb in anticommutation_edges:
        na, nb = node_by_id[ea], node_by_id[eb]
        # Direct edge from the node that appears earlier in the sequence
        if na.order_index < nb.order_index:
            dependency_edges.add((ea, eb))
        else:
            dependency_edges.add((eb, ea))

    # -----------------------------------------------------------------------
    # Step 4 — per_qubit_nodes
    # -----------------------------------------------------------------------
    per_qubit_nodes: dict[int, list[str]] = {}
    for node in nodes:
        for q in node.support:
            per_qubit_nodes.setdefault(q, []).append(node.node_id)

    # -----------------------------------------------------------------------
    # Step 5 — metrics
    # -----------------------------------------------------------------------
    n = len(nodes)
    total_pairs = n * (n - 1) // 2
    weights = [node.pauli_weight for node in nodes]
    support_degree: dict[str, int] = {node.node_id: 0 for node in nodes}
    for ea, eb in support_constraint_edges:
        support_degree[ea] += 1
        support_degree[eb] += 1

    metrics: dict = {
        "num_nodes": n,
        "num_dependency_edges": len(dependency_edges),
        "num_anticommutation_edges": len(anticommutation_edges),
        "num_support_constraint_edges": len(support_constraint_edges),
        "max_pauli_weight": max(weights, default=0),
        "avg_pauli_weight": (sum(weights) / n) if n else 0.0,
        "max_support_degree": max(support_degree.values(), default=0),
        "max_per_qubit_load": max(
            (len(v) for v in per_qubit_nodes.values()), default=0
        ),
        "anticommutation_density": (
            len(anticommutation_edges) / total_pairs if total_pairs else 0.0
        ),
        "support_constraint_density": (
            len(support_constraint_edges) / total_pairs if total_pairs else 0.0
        ),
    }

    return PPRConstraintGraphs(
        nodes=nodes,
        node_by_id=node_by_id,
        dependency_edges=dependency_edges,
        anticommutation_edges=anticommutation_edges,
        support_constraint_edges=support_constraint_edges,
        per_qubit_nodes=per_qubit_nodes,
        metrics=metrics,
        logs=logs,
    )


# ---------------------------------------------------------------------------
# Public: validate_ppr_constraint_graphs
# ---------------------------------------------------------------------------

def validate_ppr_constraint_graphs(graphs: PPRConstraintGraphs) -> None:
    """Validate structural invariants.  Raises ConstraintGraphValidationError.

    Checks
    ------
    1. Every edge endpoint names a known node.
    2. No self-edges in any graph.
    3. Dependency edges respect order_index (src < dst).
    4. Anticommutation and support edges are canonically ordered (undirected).
    5. per_qubit_nodes is consistent with node support sets.
    6. Dependency graph is acyclic.
    """
    ids = set(graphs.node_by_id)

    # 1 & 2 — valid endpoints, no self-edges
    for edge_type, edges in [
        ("dependency", graphs.dependency_edges),
        ("anticommutation", graphs.anticommutation_edges),
        ("support_constraint", graphs.support_constraint_edges),
    ]:
        for ea, eb in edges:
            if ea not in ids:
                node = graphs.node_by_id.get(eb)
                raise ConstraintGraphValidationError(
                    f"{edge_type}: unknown endpoint {ea!r} "
                    f"(other end: {eb!r} / {node.pauli_label if node else '?'})"
                )
            if eb not in ids:
                node = graphs.node_by_id.get(ea)
                raise ConstraintGraphValidationError(
                    f"{edge_type}: unknown endpoint {eb!r} "
                    f"(other end: {ea!r} / {node.pauli_label if node else '?'})"
                )
            if ea == eb:
                raise ConstraintGraphValidationError(
                    f"{edge_type}: self-edge on {ea!r} "
                    f"({graphs.node_by_id[ea].pauli_label})"
                )

    # 3 — dependency edges respect sequence order
    for ea, eb in graphs.dependency_edges:
        na, nb = graphs.node_by_id[ea], graphs.node_by_id[eb]
        if na.order_index >= nb.order_index:
            raise ConstraintGraphValidationError(
                f"Dependency edge {ea}→{eb} violates sequence order: "
                f"order({ea})={na.order_index} >= order({eb})={nb.order_index}  "
                f"({na.pauli_label} → {nb.pauli_label})"
            )

    # 4 — undirected edges are in canonical (lexicographic) order
    for edge_type, edges in [
        ("anticommutation", graphs.anticommutation_edges),
        ("support_constraint", graphs.support_constraint_edges),
    ]:
        for ea, eb in edges:
            canonical = _undirected(ea, eb)
            if (ea, eb) != canonical:
                raise ConstraintGraphValidationError(
                    f"{edge_type} edge ({ea!r}, {eb!r}) is not canonical "
                    f"(expected {canonical!r}).  Use _undirected() when inserting."
                )

    # 5 — per_qubit_nodes matches support sets
    expected: dict[int, set[str]] = {}
    for node in graphs.nodes:
        for q in node.support:
            expected.setdefault(q, set()).add(node.node_id)
    actual = {q: set(v) for q, v in graphs.per_qubit_nodes.items()}
    if expected != actual:
        raise ConstraintGraphValidationError(
            "per_qubit_nodes is inconsistent with node support sets.\n"
            f"  expected qubits: {sorted(expected)}\n"
            f"  actual qubits:   {sorted(actual)}"
        )

    # 6 — dependency graph is acyclic (Kahn's topological sort)
    adjacency: dict[str, list[str]] = {nid: [] for nid in ids}
    in_degree: dict[str, int] = {nid: 0 for nid in ids}
    for ea, eb in graphs.dependency_edges:
        adjacency[ea].append(eb)
        in_degree[eb] += 1

    queue: deque[str] = deque(
        nid for nid, deg in in_degree.items() if deg == 0
    )
    visited = 0
    while queue:
        nid = queue.popleft()
        visited += 1
        for succ in adjacency[nid]:
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                queue.append(succ)

    if visited != len(ids):
        cycle_nodes = [nid for nid, deg in in_degree.items() if deg > 0]
        raise ConstraintGraphValidationError(
            f"Dependency graph has a cycle involving nodes: {cycle_nodes}"
        )


# ---------------------------------------------------------------------------
# Public: print summary
# ---------------------------------------------------------------------------

def print_ppr_constraint_graph_summary(graphs: PPRConstraintGraphs) -> None:
    """Print a formatted summary of graph metrics to stdout."""
    m = graphs.metrics
    print("\n=== PPR Constraint Graphs ===")
    col = 40
    for key, val in m.items():
        if isinstance(val, float):
            print(f"  {key:<{col}} {val:.4f}")
        else:
            print(f"  {key:<{col}} {val}")


# ---------------------------------------------------------------------------
# Public: table helpers
# ---------------------------------------------------------------------------

def nodes_to_table(graphs: PPRConstraintGraphs) -> list[dict]:
    """Return a list-of-dicts table of all non-Clifford nodes.

    Columns: node_id, ppr_id, order_index, layer_index, pauli_label,
             angle_units, support, pauli_weight.
    """
    return [
        {
            "node_id":     n.node_id,
            "ppr_id":      n.ppr_id,
            "order_index": n.order_index,
            "layer_index": n.layer_index,
            "pauli_label": n.pauli_label,
            "angle_units": n.angle_units,
            "support":     str(n.support),
            "pauli_weight": n.pauli_weight,
        }
        for n in graphs.nodes
    ]


def edges_to_table(
    graphs: PPRConstraintGraphs,
    edge_type: str,
) -> list[dict]:
    """Return a list-of-dicts table for one edge type.

    Parameters
    ----------
    edge_type:
        One of "dependency", "anticommutation", "support".

    Columns: src, dst, src_pauli, dst_pauli, src_order, dst_order,
             src_layer, dst_layer, edge_type.
    """
    if edge_type == "dependency":
        edges: set[tuple[str, str]] = graphs.dependency_edges
    elif edge_type == "anticommutation":
        edges = graphs.anticommutation_edges
    elif edge_type == "support":
        edges = graphs.support_constraint_edges
    else:
        raise ValueError(
            f"Unknown edge_type {edge_type!r}. "
            "Use 'dependency', 'anticommutation', or 'support'."
        )

    rows = []
    for ea, eb in sorted(edges):
        na = graphs.node_by_id[ea]
        nb = graphs.node_by_id[eb]
        rows.append({
            "src":       ea,
            "dst":       eb,
            "src_pauli": na.pauli_label,
            "dst_pauli": nb.pauli_label,
            "src_order": na.order_index,
            "dst_order": nb.order_index,
            "src_layer": na.layer_index,
            "dst_layer": nb.layer_index,
            "edge_type": edge_type,
        })
    return rows

#!/usr/bin/env python3
"""Repair square_root_n18 so it can be transpiled to Clifford+T.

square_root_n18 was rejected by transpile_medium_size_to_clifford_t.py
because it contains 65 `reset` instructions on ancilla qubits (13-17).
Inspection shows every reset targets an ancilla immediately after the
*previous* iteration's compute/uncompute Toffoli-ladder block has already
returned it to |0> unitarily (or, for the very first block, after fresh
register allocation, which is |0> by definition) -- i.e. every reset in
this circuit is applied to a qubit already deterministically in |0>, making
it a no-op for the standard |0...0> initial state this benchmark circuit is
always run from.

This was verified, not assumed: simulating the full 18-qubit statevector
(from |0...0>) for both the original circuit and a reset-stripped copy
gives fidelity = 1.0000000000 (equivalent up to global phase) -- see the
`_verify_resets_are_noops` check below, which must pass before repair.

The original benchmarks/qasmbench/medium-size/square_root_n18.qasm (as
fetched from QASMBench) is left untouched. This script writes the
reset-stripped copy to a separate, clearly-labeled location, transpiles
*that*, and updates only square_root_n18's row in the medium-size summary
files (everything else is left as the batch script produced it).

Usage:
    python scripts/repair_square_root_n18.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

from qasmbench_tools.characterize import characterize_qasm_file  # noqa: E402
from qasmbench_tools.pbc_compatibility import (  # noqa: E402
    PBCCompatibilityConfig,
    make_circuit_pbc_compatible,
)
from qasmbench_tools.transpile_clifford_t import (  # noqa: E402
    CliffordTTranspileConfig,
    transpile_qasm_file_to_clifford_t,
)

CIRCUIT_NAME = "square_root_n18"
RAW_PATH = REPO_ROOT / "benchmarks" / "qasmbench" / "medium-size" / f"{CIRCUIT_NAME}.qasm"
REPAIRED_DIR = REPO_ROOT / "benchmarks" / "qasmbench" / "medium-size-repaired"
REPAIRED_PATH = REPAIRED_DIR / f"{CIRCUIT_NAME}.qasm"
CT_OUTPUT_PATH = (
    REPO_ROOT / "benchmarks" / "qasmbench" / "clifford-t" / "medium-size" / f"{CIRCUIT_NAME}.qasm"
)
PBC_OUTPUT_PATH = (
    REPO_ROOT
    / "benchmarks"
    / "qasmbench"
    / "clifford-t-pbc"
    / "medium-size"
    / f"{CIRCUIT_NAME}.qasm"
)
SUMMARY_CSV = (
    REPO_ROOT / "benchmarks" / "qasmbench" / "transpilation" / "medium_size_transpile_summary.csv"
)
SUMMARY_JSON = (
    REPO_ROOT / "benchmarks" / "qasmbench" / "transpilation" / "medium_size_transpile_summary.json"
)
PBC_SUMMARY_CSV = (
    REPO_ROOT
    / "benchmarks"
    / "qasmbench"
    / "transpilation"
    / "medium_size_pbc_compatible_summary.csv"
)


def _strip_qubit_indices(qc: QuantumCircuit, item) -> list[int]:
    return [qc.find_bit(q).index for q in item.qubits]


def build_reset_stripped_copy(qc: QuantumCircuit) -> tuple[QuantumCircuit, int]:
    stripped = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    n_removed = 0
    for item in qc.data:
        if item.operation.name == "reset":
            n_removed += 1
            continue
        indices = _strip_qubit_indices(qc, item)
        clbit_indices = [qc.find_bit(c).index for c in item.clbits]
        stripped.append(item.operation, indices, clbit_indices)
    return stripped, n_removed


def verify_resets_are_noops(qc_orig: QuantumCircuit, qc_stripped: QuantumCircuit) -> float:
    """Simulate both circuits (measurements excluded -- Statevector can't
    carry them) from |0...0> and return the state fidelity. Must be
    (numerically) 1.0 before we trust the repair.
    """

    def _no_measure(circuit: QuantumCircuit) -> QuantumCircuit:
        out = QuantumCircuit(circuit.num_qubits)
        for item in circuit.data:
            if item.operation.name == "measure":
                continue
            indices = _strip_qubit_indices(circuit, item)
            out.append(item.operation, indices, [])
        return out

    sv_orig = Statevector.from_instruction(_no_measure(qc_orig))
    sv_stripped = Statevector.from_instruction(_no_measure(qc_stripped))
    return abs(sv_orig.inner(sv_stripped)) ** 2


def main() -> int:
    if not RAW_PATH.exists():
        print(f"ERROR: {RAW_PATH} not found", file=sys.stderr)
        return 1

    qc_orig = QuantumCircuit.from_qasm_file(str(RAW_PATH))
    qc_stripped, n_removed = build_reset_stripped_copy(qc_orig)
    print(f"Stripped {n_removed} reset instruction(s) from {CIRCUIT_NAME}")

    fidelity = verify_resets_are_noops(qc_orig, qc_stripped)
    print(f"Verification: state fidelity (with-reset vs stripped) = {fidelity:.10f}")
    if abs(fidelity - 1.0) > 1e-9:
        print(
            "ERROR: resets are NOT verified no-ops for this circuit -- refusing to repair.",
            file=sys.stderr,
        )
        return 1
    print("Verified: all resets target already-|0> ancilla; safe to remove.")

    REPAIRED_DIR.mkdir(parents=True, exist_ok=True)
    from qiskit import qasm2

    qasm2.dump(qc_stripped, str(REPAIRED_PATH))
    print(f"Repaired input written to: {REPAIRED_PATH}")

    input_chars = characterize_qasm_file(RAW_PATH)
    config = CliffordTTranspileConfig()
    CT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = transpile_qasm_file_to_clifford_t(REPAIRED_PATH, CT_OUTPUT_PATH, config)
    runtime = time.perf_counter() - start
    print(f"Transpile status: {result.status}  ({runtime:.3f}s)")
    if result.status != "success":
        print(f"ERROR: repaired circuit still failed to transpile: {result.error}", file=sys.stderr)
        return 1

    # PBC-compatibility
    PBC_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pbc_result = make_circuit_pbc_compatible(
        CT_OUTPUT_PATH, PBC_OUTPUT_PATH, PBCCompatibilityConfig()
    )
    print(f"PBC-compatibility status: {pbc_result.status}")

    # Update the summary CSV/JSON row for this one circuit
    output_histogram = result.output_gate_histogram or {}
    from qasmbench_tools import gate_categories as gc

    output_clifford = sum(
        c for n, c in output_histogram.items() if gc.classify_gate(n).is_clifford_raw
    )
    output_unknown = sum(
        c for n, c in output_histogram.items() if gc.classify_gate(n).is_unsupported_unknown
    )
    output_measurements = output_histogram.get("measure", 0)
    directly_compatible_after = (
        result.status == "success"
        and (result.output_param_rotations or 0) == 0
        and output_unknown == 0
        and output_measurements == 0
    )

    new_row = {
        "circuit_name": CIRCUIT_NAME,
        "transpile_status": "success",
        "input_total_ops": input_chars.total_operations,
        "output_total_ops": result.output_total_ops,
        "input_qubits": input_chars.num_qubits,
        "output_qubits": result.output_num_qubits,
        "input_clifford_gates_raw": input_chars.num_clifford_gates_raw,
        "output_clifford_gates_raw": output_clifford,
        "input_t_like": input_chars.num_t_like_gates,
        "output_t_like": result.output_t_like,
        "output_t": result.output_t,
        "output_tdg": result.output_tdg,
        "input_param_rotations": input_chars.num_parameterized_rotations,
        "output_param_rotations": result.output_param_rotations,
        "input_measurements": input_chars.num_measurements,
        "stripped_terminal_measurements": result.stripped_terminal_measurements,
        "output_measurements": output_measurements,
        "output_unknown_or_unsupported": output_unknown,
        "directly_clifford_t_compatible_raw_after_transpile": directly_compatible_after,
        "requires_arbitrary_angle_synthesis_before": input_chars.requires_arbitrary_angle_synthesis,
        "num_exact_angle_rotations": result.num_exact_angle_rotations,
        "num_approximate_angle_rotations": result.num_approximate_angle_rotations,
        "all_rotations_exact": result.all_rotations_exact,
        "transpilation_runtime_sec": round(runtime, 6),
        "error": (
            f"REPAIRED: {n_removed} no-op reset(s) removed "
            f"(verified fidelity={fidelity:.10f}); see scripts/repair_square_root_n18.py"
        ),
    }

    with open(SUMMARY_CSV, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    for i, row in enumerate(rows):
        if row["circuit_name"] == CIRCUIT_NAME:
            rows[i] = new_row
            break
    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Updated row in: {SUMMARY_CSV}")

    summary_json_rows = json.loads(SUMMARY_JSON.read_text())
    for i, row in enumerate(summary_json_rows):
        if row["circuit_name"] == CIRCUIT_NAME:
            summary_json_rows[i] = new_row
            break
    SUMMARY_JSON.write_text(json.dumps(summary_json_rows, indent=2, default=str), encoding="utf-8")
    print(f"Updated row in: {SUMMARY_JSON}")

    # Update PBC summary CSV too
    if PBC_SUMMARY_CSV.exists():
        with open(PBC_SUMMARY_CSV, newline="") as f:
            reader = csv.DictReader(f)
            pbc_fieldnames = reader.fieldnames
            pbc_rows = list(reader)
        pbc_row = {
            "circuit_name": pbc_result.circuit_name,
            "status": pbc_result.status,
            "input_total_ops": pbc_result.input_total_ops,
            "output_total_ops": pbc_result.output_total_ops,
            "input_num_qubits": pbc_result.input_num_qubits,
            "output_num_qubits": pbc_result.output_num_qubits,
            "barriers_removed": pbc_result.barriers_removed,
            "error": pbc_result.error,
        }
        found = False
        for i, row in enumerate(pbc_rows):
            if row["circuit_name"] == CIRCUIT_NAME:
                pbc_rows[i] = pbc_row
                found = True
                break
        if not found:
            pbc_rows.append(pbc_row)
        with open(PBC_SUMMARY_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=pbc_fieldnames)
            writer.writeheader()
            writer.writerows(pbc_rows)
        print(f"Updated row in: {PBC_SUMMARY_CSV}")

    print()
    print(f"{CIRCUIT_NAME}: REPAIRED and transpiled successfully.")
    print(f"  output_t_like = {result.output_t_like}")
    print(f"  output_total_ops = {result.output_total_ops}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

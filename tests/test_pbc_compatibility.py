from pathlib import Path

from qasmbench_tools import gate_categories as gc
from qasmbench_tools.pbc_compatibility import (
    PBCCompatibilityConfig,
    make_circuit_pbc_compatible,
)

CY_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
h q[0];
cy q[0],q[1];
t q[0];
"""

BARRIER_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
h q[0];
cx q[0],q[1];
barrier q[0],q[1];
t q[1];
"""


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content)
    return path


def test_cy_gate_is_lowered_away(tmp_path):
    input_path = _write(tmp_path, "cy_circuit.qasm", CY_QASM)
    output_path = tmp_path / "out" / "cy_circuit.qasm"

    result = make_circuit_pbc_compatible(input_path, output_path, PBCCompatibilityConfig())

    assert result.status == "success", result.error
    assert "cy" not in result.output_gate_histogram
    for name in result.output_gate_histogram:
        assert gc.is_pbc_compatible_gate(name), name


def test_barriers_are_removed(tmp_path):
    input_path = _write(tmp_path, "barrier_circuit.qasm", BARRIER_QASM)
    output_path = tmp_path / "out" / "barrier_circuit.qasm"

    result = make_circuit_pbc_compatible(input_path, output_path, PBCCompatibilityConfig())

    assert result.status == "success", result.error
    assert result.barriers_removed == 1
    assert "barrier" not in result.output_gate_histogram


def test_output_gates_are_subset_of_pbc_basis(tmp_path):
    input_path = _write(tmp_path, "cy_circuit2.qasm", CY_QASM)
    output_path = tmp_path / "out" / "cy_circuit2.qasm"

    result = make_circuit_pbc_compatible(input_path, output_path, PBCCompatibilityConfig())

    assert result.status == "success", result.error
    assert set(result.output_gate_histogram) <= gc.PBC_COMPATIBLE_ALLOWED_GATES

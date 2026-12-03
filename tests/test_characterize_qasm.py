from pathlib import Path

from qasmbench_tools.characterize import (
    _characterize_with_fallback,
    characterize_qasm_file,
)

CLIFFORD_T_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0],q[1];
t q[0];
tdg q[1];
measure q[0] -> c[0];
measure q[1] -> c[1];
"""

ROTATION_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[1];
rz(0.39269908169872414) q[0];
measure q[0] -> c[0];
"""

TERMINAL_MEASUREMENT_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0],q[1];
barrier q[0],q[1];
measure q[0] -> c[0];
measure q[1] -> c[1];
"""

MID_CIRCUIT_MEASUREMENT_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[1];
h q[0];
measure q[0] -> c[0];
x q[0];
measure q[0] -> c[0];
"""


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content)
    return path


def test_clifford_t_circuit_via_qiskit(tmp_path):
    path = _write(tmp_path, "clifford_t.qasm", CLIFFORD_T_QASM)
    result = characterize_qasm_file(path)

    assert result.parse_status in ("qiskit", "fallback")
    assert result.num_clifford_gates_raw == 2  # h, cx
    assert result.num_t_gates == 1
    assert result.num_tdg_gates == 1
    assert result.num_t_like_gates == 2
    assert result.directly_clifford_t_compatible_raw is True
    assert result.clifford_t_compatible_after_simple_decomposition is True


def test_rotation_circuit_requires_synthesis(tmp_path):
    path = _write(tmp_path, "rotation.qasm", ROTATION_QASM)
    result = characterize_qasm_file(path)

    assert result.num_parameterized_rotations == 1
    assert result.requires_arbitrary_angle_synthesis is True
    assert result.directly_clifford_t_compatible_raw is False


def test_terminal_measurement_detection(tmp_path):
    path = _write(tmp_path, "terminal.qasm", TERMINAL_MEASUREMENT_QASM)
    result = characterize_qasm_file(path)

    assert result.terminal_measurements_only is True
    assert result.has_mid_circuit_measurements is False


def test_mid_circuit_measurement_detection(tmp_path):
    path = _write(tmp_path, "mid_circuit.qasm", MID_CIRCUIT_MEASUREMENT_QASM)
    result = characterize_qasm_file(path)

    assert result.has_mid_circuit_measurements is True


# --- Fallback text parser (exercised directly, independent of Qiskit) ---


def test_fallback_parser_clifford_t(tmp_path):
    path = _write(tmp_path, "clifford_t_fallback.qasm", CLIFFORD_T_QASM)
    result = _characterize_with_fallback(path)

    assert result.parse_status == "fallback"
    assert result.num_qubits == 2
    assert result.num_clbits == 2
    assert result.num_clifford_gates_raw == 2
    assert result.num_t_like_gates == 2
    assert result.directly_clifford_t_compatible_raw is True


def test_fallback_parser_mid_circuit_measurement(tmp_path):
    path = _write(tmp_path, "mid_circuit_fallback.qasm", MID_CIRCUIT_MEASUREMENT_QASM)
    result = _characterize_with_fallback(path)

    assert result.has_mid_circuit_measurements is True


def test_fallback_parser_classical_control(tmp_path):
    qasm = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[1];
    creg c[1];
    h q[0];
    measure q[0] -> c[0];
    if (c==1) x q[0];
    """
    path = _write(tmp_path, "classical_control.qasm", qasm)
    result = _characterize_with_fallback(path)

    assert result.num_classical_controls == 1
    assert result.has_classical_control is True
    assert result.directly_clifford_t_compatible_raw is False

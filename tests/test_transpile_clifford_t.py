from pathlib import Path

from qasmbench_tools import gate_categories as gc
from qasmbench_tools.transpile_clifford_t import (
    CliffordTTranspileConfig,
    solovay_kitaev_available,
    transpile_qasm_file_to_clifford_t,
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

TOFFOLI_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[3];
ccx q[0],q[1],q[2];
measure q[0] -> c[0];
measure q[1] -> c[1];
measure q[2] -> c[2];
"""

ROTATION_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[1];
rz(0.39269908169872414) q[0];
measure q[0] -> c[0];
"""

# All angles here are exact multiples of pi/4 (like bell_n4's Cirq-generated
# CNOT**0.5 decomposition) -- none of these need Solovay-Kitaev approximation
# at all, even though they use rotation-gate names.
EXACT_ANGLE_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
rz(pi/4) q[0];
rx(pi/2) q[1];
cx q[0],q[1];
ry(pi/2) q[1];
u3(pi/2, 0, pi/4) q[0];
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
h q[0];
"""


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content)
    return path


def test_already_clifford_t_circuit_transpiles_successfully(tmp_path):
    input_path = _write(tmp_path, "clifford_t.qasm", CLIFFORD_T_QASM)
    output_path = tmp_path / "out" / "clifford_t.qasm"

    result = transpile_qasm_file_to_clifford_t(
        input_path, output_path, CliffordTTranspileConfig()
    )

    assert result.status == "success", result.error
    assert result.output_gate_histogram
    for name in result.output_gate_histogram:
        assert gc.is_clifford_t_unitary_gate(name), name
    assert result.output_t_like is not None and result.output_t_like >= 0
    assert result.output_param_rotations == 0
    assert Path(result.output_path).exists()


def test_toffoli_circuit_decomposes_and_drops_ccx(tmp_path):
    input_path = _write(tmp_path, "toffoli.qasm", TOFFOLI_QASM)
    output_path = tmp_path / "out" / "toffoli.qasm"

    result = transpile_qasm_file_to_clifford_t(
        input_path, output_path, CliffordTTranspileConfig()
    )

    assert result.status == "success", result.error
    assert "ccx" not in result.output_gate_histogram
    for name in result.output_gate_histogram:
        assert gc.is_clifford_t_unitary_gate(name), name
    assert (result.output_t or 0) + (result.output_tdg or 0) > 0


def test_arbitrary_rz_circuit(tmp_path):
    input_path = _write(tmp_path, "rotation.qasm", ROTATION_QASM)
    output_path = tmp_path / "out" / "rotation.qasm"

    result = transpile_qasm_file_to_clifford_t(
        input_path, output_path, CliffordTTranspileConfig()
    )

    if not solovay_kitaev_available():
        assert result.status == "failed"
        assert result.error
        return

    assert result.status == "success", result.error
    assert result.used_solovay_kitaev is True
    assert "rz" not in result.output_gate_histogram
    for name in result.output_gate_histogram:
        assert gc.is_clifford_t_unitary_gate(name), name
    assert result.output_param_rotations == 0
    # pi/8 is not a multiple of pi/4, so this angle genuinely needs approximation.
    assert result.all_rotations_exact is False
    assert result.num_approximate_angle_rotations >= 1


def test_exact_angle_rotations_need_no_approximation(tmp_path):
    """Circuits built entirely from exact pi/4-multiple rotations (named
    rx/ry/rz/u3, e.g. from a Cirq-style gate decomposition like bell_n4's
    CNOT**0.5) should resolve with zero Solovay-Kitaev approximation error,
    producing a small, exact output -- not the ~40x gate-count blowup that
    happens if Qiskit's optimization_level>=2 is used for the pre-transpile
    step (see _UNIVERSAL_PRETRANSPILE_OPTIMIZATION_LEVEL's docstring).
    """

    input_path = _write(tmp_path, "exact_angle.qasm", EXACT_ANGLE_QASM)
    output_path = tmp_path / "out" / "exact_angle.qasm"

    result = transpile_qasm_file_to_clifford_t(
        input_path, output_path, CliffordTTranspileConfig()
    )

    if not solovay_kitaev_available():
        assert result.status == "failed"
        assert result.error
        return

    assert result.status == "success", result.error
    assert result.used_solovay_kitaev is True
    assert result.all_rotations_exact is True
    assert result.num_approximate_angle_rotations == 0
    assert result.num_exact_angle_rotations > 0
    assert result.output_param_rotations == 0
    for name in result.output_gate_histogram:
        assert gc.is_clifford_t_unitary_gate(name), name
    # An exact decomposition of this tiny circuit should stay small -- nowhere
    # near the hundreds/thousands of gates an unnecessary approximation gives.
    assert result.output_total_ops < 50


def test_optimize_clifford_t_skipped_for_approximate_rotations(tmp_path):
    """OptimizeCliffordT was empirically found to corrupt (not merely fail to
    simplify) circuits containing genuine Solovay-Kitaev-approximated
    rotation content: process fidelity between the pre- and post-cleanup
    circuit dropped from ~0.999 to ~0.005-0.02 in isolated test cases. Since
    ROTATION_QASM's rz(pi/8) is not an exact pi/4-multiple, it must trigger
    real approximation, and the cleanup pass must therefore be skipped
    entirely -- keeping the individually-verified pre-cleanup circuit -- even
    though config.use_optimize_clifford_t defaults to True.
    """
    input_path = _write(tmp_path, "rotation3.qasm", ROTATION_QASM)
    output_path = tmp_path / "out" / "rotation3.qasm"

    result = transpile_qasm_file_to_clifford_t(
        input_path, output_path, CliffordTTranspileConfig()
    )

    if not solovay_kitaev_available():
        assert result.status == "failed"
        assert result.error
        return

    assert result.status == "success", result.error
    assert result.num_approximate_angle_rotations >= 1
    assert result.used_optimize_clifford_t is False
    assert any("SKIPPED" in note for note in result.notes)

    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator, process_fidelity

    reference = QuantumCircuit(1)
    reference.rz(0.39269908169872414, 0)

    transpiled = QuantumCircuit.from_qasm_file(str(result.output_path))
    fidelity = process_fidelity(Operator(transpiled), Operator(reference))
    assert fidelity > 0.999, fidelity


def test_arbitrary_rz_circuit_fails_when_solovay_kitaev_disabled(tmp_path):
    input_path = _write(tmp_path, "rotation2.qasm", ROTATION_QASM)
    output_path = tmp_path / "out" / "rotation2.qasm"

    config = CliffordTTranspileConfig(use_solovay_kitaev_for_arbitrary_rotations=False)
    result = transpile_qasm_file_to_clifford_t(input_path, output_path, config)

    assert result.status == "failed"
    assert "SolovayKitaev" in result.error or "arbitrary" in result.error.lower()


def test_terminal_measurements_stripped(tmp_path):
    input_path = _write(tmp_path, "clifford_t2.qasm", CLIFFORD_T_QASM)
    output_path = tmp_path / "out" / "clifford_t2.qasm"

    result = transpile_qasm_file_to_clifford_t(
        input_path, output_path, CliffordTTranspileConfig()
    )

    assert result.status == "success", result.error
    assert result.stripped_terminal_measurements == 2
    assert "measure" not in result.output_gate_histogram
    assert result.output_gate_histogram.get("measure", 0) == 0


def test_mid_circuit_measurement_is_rejected(tmp_path):
    input_path = _write(tmp_path, "mid_circuit.qasm", MID_CIRCUIT_MEASUREMENT_QASM)
    output_path = tmp_path / "out" / "mid_circuit.qasm"

    result = transpile_qasm_file_to_clifford_t(
        input_path, output_path, CliffordTTranspileConfig()
    )

    assert result.status == "failed"
    assert "mid-circuit" in result.error.lower()
    assert result.output_path is None

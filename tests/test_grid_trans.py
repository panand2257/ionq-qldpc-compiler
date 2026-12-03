"""Tests for the grid-trans Stage 3 pipeline (gridsynth-based Clifford+T
transpilation).

Mirrors tests/test_transpile_clifford_t.py's coverage where the two pipelines
share behaviour (validation, measurement stripping, basis compliance), and adds
tests for grid-trans-specific invariants: the exact-rotation minimality
guarantee, the size-independence of the error budget, and the rule that
gridsynth is only ever invoked on genuinely arbitrary rotations.

Note a deliberate interface difference from the SK pipeline: grid_trans raises
ValueError on rejected circuits rather than returning a result object with a
status field, so rejection tests use pytest.raises.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, process_fidelity

from qasmbench_tools import gate_categories as gc
from qasmbench_tools.grid_trans import (
    DEFAULT_TOTAL_ERROR_BUDGET,
    _EXACT_RZ_FORMS,
    _RzSynthesizer,
    transpile_qasm_file_to_grid_trans,
    worst_case_fidelity_floor,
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

# pi/8 is NOT a multiple of pi/4, so this genuinely needs gridsynth.
ROTATION_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[1];
rz(0.39269908169872414) q[0];
measure q[0] -> c[0];
"""

# All angles are exact multiples of pi/4 (bell_n4's Cirq-style CNOT**0.5
# decomposition has this shape): rotation gate *names*, but no rotation that
# actually needs approximating.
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

RESET_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[1];
h q[0];
reset q[0];
h q[0];
measure q[0] -> c[0];
"""

# Several distinct non-pi/4 angles, so N > 1 and the budget actually divides.
MULTI_ROTATION_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
rz(0.39269908169872414) q[0];
rz(0.19634954084936207) q[1];
cx q[0],q[1];
rz(1.1780972450961724) q[0];
rz(0.5890486225480862) q[1];
measure q[0] -> c[0];
measure q[1] -> c[1];
"""


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content)
    return path


def _t_count(circuit: QuantumCircuit) -> int:
    h = circuit.count_ops()
    return h.get("t", 0) + h.get("tdg", 0)


# --------------------------------------------------------------------------
# Shared behaviour (mirrors the SK pipeline's tests)
# --------------------------------------------------------------------------


def test_already_clifford_t_circuit_transpiles_successfully(tmp_path):
    result = transpile_qasm_file_to_grid_trans(
        _write(tmp_path, "clifford_t.qasm", CLIFFORD_T_QASM), tmp_path / "out" / "clifford_t.qasm"
    )

    assert result.took_direct_path is True  # no rotation gate names at all
    assert result.used_gridsynth is False
    out = QuantumCircuit.from_qasm_file(str(tmp_path / "out" / "clifford_t.qasm"))
    assert out.count_ops()
    for name in out.count_ops():
        assert gc.is_clifford_t_unitary_gate(name), name


def test_toffoli_circuit_decomposes_and_drops_ccx(tmp_path):
    out_path = tmp_path / "out" / "toffoli.qasm"
    result = transpile_qasm_file_to_grid_trans(
        _write(tmp_path, "toffoli.qasm", TOFFOLI_QASM), out_path
    )

    assert result.took_direct_path is True
    out = QuantumCircuit.from_qasm_file(str(out_path))
    assert "ccx" not in out.count_ops()
    for name in out.count_ops():
        assert gc.is_clifford_t_unitary_gate(name), name
    assert _t_count(out) > 0


def test_terminal_measurements_stripped(tmp_path):
    out_path = tmp_path / "out" / "clifford_t2.qasm"
    result = transpile_qasm_file_to_grid_trans(
        _write(tmp_path, "clifford_t2.qasm", CLIFFORD_T_QASM), out_path
    )

    assert any("Stripped 2 terminal measurement" in n for n in result.notes)
    out = QuantumCircuit.from_qasm_file(str(out_path))
    assert out.count_ops().get("measure", 0) == 0


def test_mid_circuit_measurement_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="mid-circuit"):
        transpile_qasm_file_to_grid_trans(
            _write(tmp_path, "mid_circuit.qasm", MID_CIRCUIT_MEASUREMENT_QASM),
            tmp_path / "out" / "mid_circuit.qasm",
        )


def test_reset_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="reset"):
        transpile_qasm_file_to_grid_trans(
            _write(tmp_path, "reset.qasm", RESET_QASM), tmp_path / "out" / "reset.qasm"
        )


def test_arbitrary_rotation_is_synthesized_by_gridsynth(tmp_path):
    out_path = tmp_path / "out" / "rotation.qasm"
    result = transpile_qasm_file_to_grid_trans(
        _write(tmp_path, "rotation.qasm", ROTATION_QASM), out_path
    )

    assert result.took_direct_path is False
    assert result.used_gridsynth is True
    assert result.num_approximate_angle_rotations >= 1
    out = QuantumCircuit.from_qasm_file(str(out_path))
    assert "rz" not in out.count_ops()
    for name in out.count_ops():
        assert gc.is_clifford_t_unitary_gate(name), name


# --------------------------------------------------------------------------
# grid-trans-specific invariants
# --------------------------------------------------------------------------


def test_exact_rz_forms_are_minimal_and_correct():
    """Regression test for a real bug: the exact-rotation table originally
    emitted T^k (up to 4 T-gates for Rz(pi)) where 0-1 suffice, inflating
    T-count on fully-exact circuits by up to 12x. Even multiples of pi/4 are
    pure Clifford and must cost ZERO T-gates; odd multiples need exactly one.
    """

    def rz(theta: float):
        return Operator(QuantumCircuit(1)).data  # placeholder, replaced below

    for k, names in _EXACT_RZ_FORMS.items():
        t_gates = sum(1 for n in names if n in ("t", "tdg"))
        if k % 2 == 0:
            assert t_gates == 0, f"k={k} is even (pure Clifford) but uses {t_gates} T-gate(s)"
        else:
            assert t_gates == 1, f"k={k} is odd but uses {t_gates} T-gate(s), expected exactly 1"

        # And the form must actually equal Rz(k*pi/4) up to global phase.
        built = QuantumCircuit(1)
        for n in names:
            getattr(built, n)(0)
        reference = QuantumCircuit(1)
        reference.rz(k * math.pi / 4, 0)
        assert process_fidelity(Operator(built), Operator(reference)) > 1 - 1e-9, k


def test_gridsynth_not_called_for_exact_angles():
    """gridsynth must only ever see genuinely arbitrary rotations. Exact
    multiples of pi/4 are resolved from the table -- pygridsynth does not
    reliably shortcut them (it returned a 56-T sequence for pi/4, where one T
    is exact), so letting them through would be a correctness-adjacent bug."""
    synth = _RzSynthesizer(epsilon=1e-4)
    for k in range(8):
        synth.gate_names_for_rz(k * math.pi / 4)

    assert synth.num_exact == 8
    assert synth.num_approx == 0
    assert synth.num_gridsynth_calls == 0


def test_exact_angle_circuit_needs_no_approximation(tmp_path):
    """A circuit whose rotations are all exact pi/4 multiples must resolve with
    zero gridsynth involvement and stay small -- not blow up the way it would
    if the pre-transpile ran at optimization_level>=2 (KAK re-parameterization
    disguises exact angles as arbitrary ones)."""
    out_path = tmp_path / "out" / "exact_angle.qasm"
    result = transpile_qasm_file_to_grid_trans(
        _write(tmp_path, "exact_angle.qasm", EXACT_ANGLE_QASM), out_path
    )

    assert result.num_approximate_angle_rotations == 0
    assert result.num_exact_angle_rotations > 0
    assert result.num_gridsynth_calls == 0
    assert result.used_gridsynth is False

    out = QuantumCircuit.from_qasm_file(str(out_path))
    for name in out.count_ops():
        assert gc.is_clifford_t_unitary_gate(name), name
    assert len(out.data) < 50, f"exact circuit blew up to {len(out.data)} gates"


def test_worst_case_guarantee_equals_delta_and_is_size_independent(tmp_path):
    """The whole reason worst_case mode is the default: N cancels, so
    worst_case_guarantee == delta exactly regardless of how many rotations the
    circuit has. This is what keeps the guarantee from going vacuous on large
    circuits (which is what disqualified 'typical' mode)."""
    for name, qasm in (("one.qasm", ROTATION_QASM), ("many.qasm", MULTI_ROTATION_QASM)):
        result = transpile_qasm_file_to_grid_trans(
            _write(tmp_path, name, qasm), tmp_path / "out" / name
        )
        assert result.num_approximate_angle_rotations > 0
        assert result.worst_case_guarantee == pytest.approx(DEFAULT_TOTAL_ERROR_BUDGET, rel=1e-9)
        assert result.worst_case_guarantee_is_vacuous is False
        # epsilon must actually scale down with N
        assert result.epsilon == pytest.approx(
            DEFAULT_TOTAL_ERROR_BUDGET / result.num_approximate_angle_rotations, rel=1e-9
        )


def test_measured_fidelity_beats_the_guaranteed_floor(tmp_path):
    """The guarantee is a floor, not a prediction -- but a violation would be
    mathematically impossible, so it's worth asserting.

    Note the consequence of a fixed delta on a *small* circuit: epsilon = delta/N,
    so with only a handful of rotations each gate gets a comparatively loose
    budget (N=4, delta=0.1 -> epsilon=0.025). Small circuits therefore land
    further from 1.0 than large ones, which divide the same delta over thousands
    of rotations. So this asserts against the floor and the random-walk estimate
    (infidelity ~ N*epsilon^2 = delta^2/N), not an arbitrary threshold.
    """
    out_path = tmp_path / "out" / "multi.qasm"
    result = transpile_qasm_file_to_grid_trans(
        _write(tmp_path, "multi.qasm", MULTI_ROTATION_QASM), out_path
    )

    reference = QuantumCircuit(2)
    reference.rz(0.39269908169872414, 0)
    reference.rz(0.19634954084936207, 1)
    reference.cx(0, 1)
    reference.rz(1.1780972450961724, 0)
    reference.rz(0.5890486225480862, 1)

    transpiled = QuantumCircuit.from_qasm_file(str(out_path))
    fidelity = process_fidelity(Operator(transpiled), Operator(reference))

    # The hard invariant: never below the proven floor.
    floor = worst_case_fidelity_floor(result.worst_case_guarantee)
    assert fidelity >= floor, f"{fidelity} violated the proven floor {floor}"

    # And it should track the random-walk estimate rather than the pessimistic
    # worst case: infidelity ~ N*epsilon^2. Allow 3x slack on that estimate.
    n = result.num_approximate_angle_rotations
    estimated_infidelity = n * result.epsilon**2
    assert (1 - fidelity) <= 3 * estimated_infidelity, (
        f"infidelity {1-fidelity:.4f} is more than 3x the random-walk estimate "
        f"{estimated_infidelity:.4f} (N={n}, eps={result.epsilon:.4f})"
    )


def test_optimize_clifford_t_skipped_when_approximation_present(tmp_path):
    """OptimizeCliffordT corrupts approximated content (documented in
    transpile_clifford_t.py: process fidelity ~0.999 -> ~0.005-0.02), so it must
    be skipped whenever any rotation was approximated, and may only run when
    everything resolved exactly."""
    approx = transpile_qasm_file_to_grid_trans(
        _write(tmp_path, "approx.qasm", ROTATION_QASM), tmp_path / "out" / "approx.qasm"
    )
    assert approx.num_approximate_angle_rotations >= 1
    assert approx.used_optimize_clifford_t is False
    assert any("SKIPPED" in note for note in approx.notes)

    exact = transpile_qasm_file_to_grid_trans(
        _write(tmp_path, "exact2.qasm", EXACT_ANGLE_QASM), tmp_path / "out" / "exact2.qasm"
    )
    assert exact.num_approximate_angle_rotations == 0
    # Cleanup is allowed here (may still be unavailable in some Qiskit builds).
    assert not any("SKIPPED" in note for note in exact.notes)


def test_typical_mode_gives_looser_epsilon_than_worst_case(tmp_path):
    """typical mode (eps = sqrt(delta/N)) is available but not the default. Its
    epsilon is looser, and its real guarantee (N*eps) grows with N -- which is
    exactly why it can go vacuous on large circuits."""
    src = _write(tmp_path, "modes.qasm", MULTI_ROTATION_QASM)
    wc = transpile_qasm_file_to_grid_trans(src, tmp_path / "out" / "wc.qasm", mode="worst_case")
    ty = transpile_qasm_file_to_grid_trans(src, tmp_path / "out" / "ty.qasm", mode="typical")

    assert wc.num_approximate_angle_rotations == ty.num_approximate_angle_rotations
    assert ty.epsilon > wc.epsilon
    assert ty.worst_case_guarantee > wc.worst_case_guarantee


def test_invalid_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="mode must be"):
        transpile_qasm_file_to_grid_trans(
            _write(tmp_path, "bad_mode.qasm", ROTATION_QASM),
            tmp_path / "out" / "bad_mode.qasm",
            mode="nonsense",
        )


def test_worst_case_fidelity_floor_detects_vacuous_bounds():
    assert worst_case_fidelity_floor(0.0) == pytest.approx(1.0)
    assert worst_case_fidelity_floor(0.1) == pytest.approx((1 - 0.005) ** 2)
    assert worst_case_fidelity_floor(0.8) == pytest.approx((1 - 0.32) ** 2)
    # sqrt(2) is where 1 - d^2/2 hits zero, so it is where the bound stops
    # saying anything -- NOT 2, which is merely the largest possible distance
    # between two unitaries.
    assert worst_case_fidelity_floor(math.sqrt(2)) == 0.0
    assert worst_case_fidelity_floor(2.0) == 0.0
    assert worst_case_fidelity_floor(5.0) == 0.0


def test_floor_is_monotonic_and_never_revives_past_sqrt2():
    """Regression: clamping after squaring turned negative (1 - d^2/2) values
    back into positive floors, so the reported guarantee *improved* as the
    bound got worse -- d=1.999 claimed a 0.996 floor where the truth is 0."""
    for d in (1.42, 1.5, 1.6, 1.7, 1.8, 1.9, 1.99, 1.999):
        assert worst_case_fidelity_floor(d) == 0.0, f"d={d} reported a nonzero floor"

    prev = worst_case_fidelity_floor(0.0)
    for d in [i / 100 for i in range(1, 301)]:
        cur = worst_case_fidelity_floor(d)
        assert cur <= prev + 1e-15, f"floor rose from {prev} to {cur} at d={d}"
        prev = cur

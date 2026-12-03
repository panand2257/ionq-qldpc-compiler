"""Tests for gate_lowering.py — gate lowering to the Clifford+T basis.

Verifies:
  1. CZ lowering    — gate composition, supported-only output, exact unitary
  2. SWAP lowering  — gate composition, supported-only output, exact unitary
  3. CCX lowering   — gate composition, supported-only output, exact unitary,
                      state-action check (|110⟩→|111⟩)
  4. CCZ lowering   — gate composition, supported-only output, exact unitary,
                      diagonal structure check (diag(1,1,1,1,1,1,1,-1))
  5. Non-unitary    — measure / reset / barrier each raise NotImplementedError
  6. Regression     — existing supported gates pass through unchanged and
                      produce exactly the same PPR sequence as before
"""

from math import pi
import numpy as np
import pytest

import first_pass_ppr as fp
import gate_lowering as gl


# ---------------------------------------------------------------------------
# Fixtures / shared setup
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def qiskit_loaded():
    assert fp.load_qiskit_support() is not None, "Qiskit must be available for these tests"


def _operator(circuit) -> np.ndarray:
    from qiskit.quantum_info import Operator
    return np.array(Operator(circuit).data)


def _gate_names(circuit) -> list[str]:
    return [inst.operation.name for inst in circuit.data]


# ---------------------------------------------------------------------------
# 1. CZ lowering
# ---------------------------------------------------------------------------

class TestCZLowering:
    def _circuit(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(2)
        qc.cz(0, 1)
        return qc

    def test_only_supported_gates(self):
        lowered = gl.lower_to_basis(self._circuit())
        for name in _gate_names(lowered):
            assert name in gl.SUPPORTED_GATES, f"Unexpected gate {name!r} in lowered CZ"

    def test_decomposes_to_h_cx_h(self):
        lowered = gl.lower_to_basis(self._circuit())
        assert _gate_names(lowered) == ['h', 'cx', 'h']

    def test_unitary_correct(self):
        circ = self._circuit()
        lowered = gl.lower_to_basis(circ)
        ok, _ = fp.equivalent_up_to_global_phase(circ, lowered)
        assert ok, "Lowered CZ unitary does not match reference CZ"

    def test_unitary_is_diag_1_1_1_minus1(self):
        U = _operator(self._circuit())
        expected_diag = np.array([1, 1, 1, -1], dtype=complex)
        assert np.allclose(np.diag(U), expected_diag, atol=1e-8), (
            f"CZ diagonal: {np.diag(U)}"
        )

    def test_first_pass_no_raise(self):
        circ = self._circuit()
        _, pprs = fp.expand_circuit_to_raw_pprs(circ)
        assert len(pprs) > 0

    def test_first_pass_unitary_correct(self):
        circ = self._circuit()
        expanded, _ = fp.expand_circuit_to_raw_pprs(circ)
        ok, _ = fp.equivalent_up_to_global_phase(circ, expanded)
        assert ok, "First-pass PPR expansion of CZ circuit not equivalent to original"


# ---------------------------------------------------------------------------
# 2. SWAP lowering
# ---------------------------------------------------------------------------

class TestSWAPLowering:
    def _circuit(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(2)
        qc.swap(0, 1)
        return qc

    def test_only_supported_gates(self):
        lowered = gl.lower_to_basis(self._circuit())
        for name in _gate_names(lowered):
            assert name in gl.SUPPORTED_GATES, f"Unexpected gate {name!r} in lowered SWAP"

    def test_decomposes_to_three_cx(self):
        lowered = gl.lower_to_basis(self._circuit())
        assert _gate_names(lowered) == ['cx', 'cx', 'cx']

    def test_unitary_correct(self):
        circ = self._circuit()
        lowered = gl.lower_to_basis(circ)
        ok, _ = fp.equivalent_up_to_global_phase(circ, lowered)
        assert ok, "Lowered SWAP unitary does not match reference SWAP"

    def test_unitary_swaps_qubits(self):
        U = _operator(self._circuit())
        # SWAP: index 1 (|01⟩) ↔ index 2 (|10⟩); indices 0,3 unchanged
        expected = np.array([
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
        ], dtype=complex)
        assert np.allclose(U, expected, atol=1e-8), f"SWAP unitary:\n{U.real}"

    def test_first_pass_no_raise(self):
        _, pprs = fp.expand_circuit_to_raw_pprs(self._circuit())
        assert len(pprs) > 0

    def test_first_pass_unitary_correct(self):
        circ = self._circuit()
        expanded, _ = fp.expand_circuit_to_raw_pprs(circ)
        ok, _ = fp.equivalent_up_to_global_phase(circ, expanded)
        assert ok, "First-pass PPR expansion of SWAP circuit not equivalent to original"


# ---------------------------------------------------------------------------
# 3. CCX / Toffoli lowering
# ---------------------------------------------------------------------------

class TestCCXLowering:
    def _circuit(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(3)
        qc.ccx(0, 1, 2)      # controls: q0,q1  target: q2
        return qc

    def test_only_supported_gates(self):
        lowered = gl.lower_to_basis(self._circuit())
        for name in _gate_names(lowered):
            assert name in gl.SUPPORTED_GATES, f"Unexpected gate {name!r} in lowered CCX"

    def test_decomposes_to_15_gates(self):
        lowered = gl.lower_to_basis(self._circuit())
        assert len(lowered.data) == 15, (
            f"CCX decomposition should have 15 gates, got {len(lowered.data)}"
        )

    def test_contains_seven_t_tdg(self):
        lowered = gl.lower_to_basis(self._circuit())
        t_count = sum(1 for n in _gate_names(lowered) if n in ('t', 'tdg'))
        assert t_count == 7, f"CCX decomposition should have 7 T/Tdg gates, got {t_count}"

    def test_unitary_correct(self):
        circ = self._circuit()
        lowered = gl.lower_to_basis(circ)
        ok, _ = fp.equivalent_up_to_global_phase(circ, lowered)
        assert ok, "Lowered CCX unitary does not match reference CCX"

    def test_state_action_110_to_111(self):
        U = _operator(self._circuit())
        # |q0=1, q1=1, q2=0⟩ = index 3 → |q0=1, q1=1, q2=1⟩ = index 7
        assert abs(abs(U[7, 3]) - 1) < 1e-8, (
            f"|110⟩→|111⟩ amplitude magnitude should be 1, got {abs(U[7,3])}"
        )

    def test_state_action_111_to_110(self):
        U = _operator(self._circuit())
        # |q0=1, q1=1, q2=1⟩ = index 7 → |q0=1, q1=1, q2=0⟩ = index 3
        assert abs(abs(U[3, 7]) - 1) < 1e-8, (
            f"|111⟩→|110⟩ amplitude magnitude should be 1, got {abs(U[3,7])}"
        )

    def test_other_basis_states_unchanged(self):
        U = _operator(self._circuit())
        # All basis states except 3 and 7 are mapped to themselves
        for i in range(8):
            if i in (3, 7):
                continue
            assert abs(abs(U[i, i]) - 1) < 1e-8, (
                f"Basis state {i} should be unchanged, diagonal element = {U[i,i]}"
            )
            # Off-diagonal elements in this column should be zero
            for row in range(8):
                if row != i:
                    assert abs(U[row, i]) < 1e-8, (
                        f"Unexpected off-diagonal element U[{row},{i}] = {U[row,i]}"
                    )

    def test_first_pass_no_raise(self):
        _, pprs = fp.expand_circuit_to_raw_pprs(self._circuit())
        assert len(pprs) > 0

    def test_first_pass_unitary_correct(self):
        circ = self._circuit()
        expanded, _ = fp.expand_circuit_to_raw_pprs(circ)
        ok, _ = fp.equivalent_up_to_global_phase(circ, expanded)
        assert ok, "First-pass PPR expansion of CCX circuit not equivalent to original"

    def test_first_pass_pprs_have_correct_t_count(self):
        _, pprs = fp.expand_circuit_to_raw_pprs(self._circuit())
        t_like = [p for p in pprs if fp.angle_classification(p.qiskit_angle) == "T-like non-Clifford PPR"]
        assert len(t_like) == 7, (
            f"CCX should produce 7 T-like PPRs, got {len(t_like)}"
        )


# ---------------------------------------------------------------------------
# 4. CCZ lowering
# ---------------------------------------------------------------------------

class TestCCZLowering:
    def _circuit(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(3)
        qc.ccz(0, 1, 2)
        return qc

    def test_only_supported_gates(self):
        lowered = gl.lower_to_basis(self._circuit())
        for name in _gate_names(lowered):
            assert name in gl.SUPPORTED_GATES, f"Unexpected gate {name!r} in lowered CCZ"

    def test_decomposes_to_17_gates(self):
        # CCZ = H(c) + 15-gate CCX + H(c) = 17 gates
        lowered = gl.lower_to_basis(self._circuit())
        assert len(lowered.data) == 17, (
            f"CCZ decomposition should have 17 gates, got {len(lowered.data)}"
        )

    def test_unitary_correct(self):
        circ = self._circuit()
        lowered = gl.lower_to_basis(circ)
        ok, _ = fp.equivalent_up_to_global_phase(circ, lowered)
        assert ok, "Lowered CCZ unitary does not match reference CCZ"

    def test_unitary_is_diagonal(self):
        U = _operator(self._circuit())
        off_diag_max = np.max(np.abs(U - np.diag(np.diag(U))))
        assert off_diag_max < 1e-8, (
            f"CCZ unitary should be diagonal, max off-diagonal = {off_diag_max}"
        )

    def test_diagonal_structure_1_1_1_1_1_1_1_minus1(self):
        U = _operator(self._circuit())
        diag = np.diag(U)
        # Normalize to global phase via first element
        phase = diag[0] / abs(diag[0])
        normalized = diag / phase
        expected = np.array([1, 1, 1, 1, 1, 1, 1, -1], dtype=complex)
        assert np.allclose(normalized, expected, atol=1e-8), (
            f"CCZ normalized diagonal: {normalized.real.round(4)}"
        )

    def test_111_state_gets_minus1_phase(self):
        U = _operator(self._circuit())
        # |111⟩ = index 7 should pick up a -1 relative to |000⟩ = index 0
        ratio = U[7, 7] / U[0, 0]
        assert abs(ratio + 1) < 1e-8, (
            f"CCZ: U[7,7]/U[0,0] should be -1, got {ratio}"
        )

    def test_first_pass_no_raise(self):
        _, pprs = fp.expand_circuit_to_raw_pprs(self._circuit())
        assert len(pprs) > 0

    def test_first_pass_unitary_correct(self):
        circ = self._circuit()
        expanded, _ = fp.expand_circuit_to_raw_pprs(circ)
        ok, _ = fp.equivalent_up_to_global_phase(circ, expanded)
        assert ok, "First-pass PPR expansion of CCZ circuit not equivalent to original"


# ---------------------------------------------------------------------------
# 5. Non-unitary gates raise NotImplementedError
# ---------------------------------------------------------------------------

class TestNonUnitaryRaises:
    def test_measure_raises(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(1, 1)
        qc.measure(0, 0)
        with pytest.raises(NotImplementedError, match="Non-unitary operation"):
            gl.lower_to_basis(qc)

    def test_reset_raises(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(1)
        qc.reset(0)
        with pytest.raises(NotImplementedError, match="Non-unitary operation"):
            gl.lower_to_basis(qc)

    def test_barrier_raises(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.barrier()
        qc.cx(0, 1)
        with pytest.raises(NotImplementedError, match="Non-unitary operation"):
            gl.lower_to_basis(qc)

    def test_measure_raises_via_first_pass(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(1, 1)
        qc.measure(0, 0)
        with pytest.raises(NotImplementedError, match="Non-unitary operation"):
            fp.expand_circuit_to_raw_pprs(qc)

    def test_unknown_gate_raises(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import RZGate
        import numpy as np
        qc = QuantumCircuit(1)
        qc.append(RZGate(pi / 3), [0])
        with pytest.raises(NotImplementedError, match="not in the lowerable set"):
            gl.lower_to_basis(qc)


# ---------------------------------------------------------------------------
# 6. Regression — existing supported gates pass through unchanged
# ---------------------------------------------------------------------------

class TestRegressionExistingGates:
    def test_supported_gates_pass_through_unchanged(self):
        """lower_to_basis is a no-op for circuits already in the supported basis."""
        circuit = fp.create_test_circuit()   # h, t, s, cx, tdg, z
        lowered = gl.lower_to_basis(circuit)
        orig_names = _gate_names(circuit)
        low_names  = _gate_names(lowered)
        assert orig_names == low_names, (
            f"Gate names changed after lowering: {orig_names} → {low_names}"
        )

    def test_first_pass_regression_unchanged(self):
        """expand_circuit_to_raw_pprs still produces the exact same PPR sequence."""
        circuit = fp.create_test_circuit()
        _, pprs = fp.expand_circuit_to_raw_pprs(circuit)

        assert len(pprs) == 11
        assert [p.pauli for p in pprs] == [
            "ZI", "XI", "ZI", "ZI", "IZ", "ZX", "IX", "ZI", "IZ", "ZI", "ZI",
        ]
        assert [p.qiskit_angle for p in pprs] == [
            pi/2, pi/2, pi/2, pi/4, pi/2, pi/2, -pi/2, -pi/2, -pi/4, pi/2, pi/2,
        ]
        assert [p.source_gate for p in pprs] == [
            "h", "h", "h", "t", "s", "cx", "cx", "cx", "tdg", "z", "z",
        ]
        assert [p.source_index for p in pprs] == [0, 0, 0, 1, 2, 3, 3, 3, 4, 5, 5]

    def test_mixed_circuit_with_new_gates(self):
        """Circuit mixing supported and new gates lowers and converts correctly."""
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cz(0, 1)           # new gate — gets lowered
        qc.swap(1, 2)         # new gate — gets lowered
        qc.t(0)
        lowered = gl.lower_to_basis(qc)
        for name in _gate_names(lowered):
            assert name in gl.SUPPORTED_GATES
        # End-to-end PPR conversion must not raise and must be unitary-equivalent
        expanded, pprs = fp.expand_circuit_to_raw_pprs(qc)
        ok, _ = fp.equivalent_up_to_global_phase(qc, expanded)
        assert ok
        assert len(pprs) > 0

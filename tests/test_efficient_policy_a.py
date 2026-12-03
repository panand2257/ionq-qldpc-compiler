"""Tests for efficient_policy_a.py — Streaming Clifford-Frame Policy A."""
from math import isclose, pi

import numpy as np
import pytest
from qiskit import QuantumCircuit

import first_pass_ppr as fp
import second_pass_commutation as sp
import policy_a_left_sweep as pa
import efficient_policy_a as ea


def setup_module():
    assert fp.load_qiskit_support() is not None


def ppr(pauli: str, angle: float, source: str = "test", idx: int = 0) -> fp.PPR:
    return fp.PPR(pauli, angle, source, idx)


def make_seq(*pairs):
    return [ppr(p, a, f"g{i}") for i, (p, a) in enumerate(pairs)]


def assert_circuit_equiv(seq_a, seq_b, n=None):
    if n is None:
        n = max(len(p.pauli) for p in seq_a + seq_b)
    ok, _ = sp._sequence_equivalent(seq_a, seq_b, n)
    assert ok, "Sequences are not circuit-equivalent up to global phase"


# ---------------------------------------------------------------------------
# 1. CliffordFrame — identity frame
# ---------------------------------------------------------------------------

def test_identity_conjugate_x():
    f = ea.CliffordFrame(2)
    p, ph = f.conjugate_pauli("XI")
    assert p == "XI" and ph == 0


def test_identity_conjugate_y():
    f = ea.CliffordFrame(2)
    p, ph = f.conjugate_pauli("IY")
    assert p == "IY" and ph == 0


def test_identity_conjugate_z():
    f = ea.CliffordFrame(2)
    p, ph = f.conjugate_pauli("ZI")
    assert p == "ZI" and ph == 0


def test_identity_conjugate_identity():
    f = ea.CliffordFrame(1)
    p, ph = f.conjugate_pauli("I")
    assert p == "I" and ph == 0


def test_identity_conjugate_multi():
    f = ea.CliffordFrame(3)
    p, ph = f.conjugate_pauli("XYZ")
    assert p == "XYZ" and ph == 0


# ---------------------------------------------------------------------------
# 2. CliffordFrame — single absorb (known results)
# ---------------------------------------------------------------------------

def test_absorb_rx_positive_transforms_z_to_neg_y():
    # R_X(+π/2): conjugate_pauli("Z") → (Y, 0)
    # Frame tracks F†·P·F; for F=R_X(+π/2): R_X(-π/2)·Z·R_X(+π/2) = +Y
    f = ea.CliffordFrame(1)
    f.absorb(ppr("X", pi / 2, "rx"))
    p, ph = f.conjugate_pauli("Z")
    assert p == "Y" and ph == 0, f"Expected (Y, 0), got ({p}, {ph})"


def test_absorb_rx_positive_x_unchanged():
    # R_X: X commutes with X → unchanged
    f = ea.CliffordFrame(1)
    f.absorb(ppr("X", pi / 2, "rx"))
    p, ph = f.conjugate_pauli("X")
    assert p == "X" and ph == 0


def test_absorb_rx_positive_transforms_y_to_z():
    # R_X(+π/2): conjugate_pauli("Y") → (Z, 2)
    # Frame tracks F†·P·F; for F=R_X(+π/2): R_X(-π/2)·Y·R_X(+π/2) = -Z
    f = ea.CliffordFrame(1)
    f.absorb(ppr("X", pi / 2, "rx"))
    p, ph = f.conjugate_pauli("Y")
    assert p == "Z" and ph == 2, f"Expected (Z, 2), got ({p}, {ph})"


def test_absorb_rz_positive_transforms_x_to_y():
    # R_Z(+π/2): conjugate_pauli("X") → (Y, 2)
    # Frame tracks F†·P·F; for F=R_Z(+π/2): R_Z(-π/2)·X·R_Z(+π/2) = -Y
    f = ea.CliffordFrame(1)
    f.absorb(ppr("Z", pi / 2, "rz"))
    p, ph = f.conjugate_pauli("X")
    assert p == "Y" and ph == 2, f"Expected (Y, 2), got ({p}, {ph})"


def test_absorb_rz_positive_z_unchanged():
    f = ea.CliffordFrame(1)
    f.absorb(ppr("Z", pi / 2, "rz"))
    p, ph = f.conjugate_pauli("Z")
    assert p == "Z" and ph == 0


def test_absorb_rz_negative_transforms_x_to_neg_y():
    # R_Z(-π/2): conjugate_pauli("X") → (Y, 0)
    # Frame tracks F†·P·F; for F=R_Z(-π/2): R_Z(+π/2)·X·R_Z(-π/2) = +Y
    f = ea.CliffordFrame(1)
    f.absorb(ppr("Z", -pi / 2, "rz"))
    p, ph = f.conjugate_pauli("X")
    assert p == "Y" and ph == 0, f"Expected (Y, 0), got ({p}, {ph})"


def test_absorb_pauli_rotation_z_flips_x():
    # R_Z(π): X → -X (phase 2)
    f = ea.CliffordFrame(1)
    f.absorb(ppr("Z", pi, "z"))
    p, ph = f.conjugate_pauli("X")
    assert p == "X" and ph == 2


def test_absorb_pauli_rotation_z_flips_y():
    # R_Z(π): Y → -Y (phase 2)
    f = ea.CliffordFrame(1)
    f.absorb(ppr("Z", pi, "z"))
    p, ph = f.conjugate_pauli("Y")
    assert p == "Y" and ph == 2


def test_absorb_pauli_rotation_z_preserves_z():
    # R_Z(π): Z → Z (phase 0)
    f = ea.CliffordFrame(1)
    f.absorb(ppr("Z", pi, "z"))
    p, ph = f.conjugate_pauli("Z")
    assert p == "Z" and ph == 0


def test_absorb_two_quarter_turns_inverse():
    # R_X(+π/2) · R_X(+π/2) = R_X(π) (Pauli rotation)
    # Alternatively, R_X(+π/2) · R_X(-π/2) = I
    f = ea.CliffordFrame(1)
    f.absorb(ppr("X", pi / 2, "rx"))
    f.absorb(ppr("X", -pi / 2, "rx"))
    for letter in ("X", "Y", "Z"):
        p, ph = f.conjugate_pauli(letter)
        assert p == letter and ph == 0, (
            f"After R_X(π/2)·R_X(-π/2), {letter} should be unchanged but got ({p}, {ph})"
        )


def test_absorb_four_quarter_turns_identity():
    # R_X(+π/2)^4 = I
    f = ea.CliffordFrame(1)
    for _ in range(4):
        f.absorb(ppr("X", pi / 2, "rx"))
    for letter in ("X", "Y", "Z"):
        p, ph = f.conjugate_pauli(letter)
        assert p == letter and ph == 0, (
            f"After R_X(π/2)^4, {letter} should be unchanged but got ({p}, {ph})"
        )


# ---------------------------------------------------------------------------
# 3. Hermitian phase invariant
# ---------------------------------------------------------------------------

def test_t_like_conjugation_always_hermitian():
    # Absorb a sequence of Cliffords, then conjugate several T-like Paulis.
    # All results must have phase 0 or 2 (Hermitian).
    f = ea.CliffordFrame(3)
    cliffords = make_seq(
        ("ZII", pi / 2), ("IXI", pi / 2), ("IIZ", -pi / 2),
        ("ZXI", pi / 2), ("IZX", -pi / 2), ("XII", pi),
    )
    for c in cliffords:
        f.absorb(c)

    t_paulis = ["XII", "IZI", "IIX", "YII", "IYI", "IIY", "ZZI", "IXX", "XYZ"]
    for pauli in t_paulis:
        _, ph = f.conjugate_pauli(pauli)
        assert ph in (0, 2), f"Non-Hermitian phase {ph} for pauli={pauli!r}"


# ---------------------------------------------------------------------------
# 4. Empty and degenerate inputs
# ---------------------------------------------------------------------------

def test_empty_sequence():
    result = ea.run_efficient_policy_a([])
    assert result.final_sequence == []
    assert result.n_t_like == 0 and result.n_clifford == 0


def test_all_clifford_no_t_likes():
    seq = make_seq(("ZI", pi / 2), ("IX", pi / 2), ("ZI", -pi / 2))
    result = ea.run_efficient_policy_a(seq)
    # All PPRs go to clifford_tail; final_sequence equals original
    assert result.t_like_pprs == []
    assert result.clifford_tail == seq
    assert result.final_sequence == seq


def test_all_t_like_no_cliffords():
    seq = make_seq(("XI", pi / 4), ("IZ", pi / 4), ("ZX", -pi / 4))
    result = ea.run_efficient_policy_a(seq)
    # No Cliffords → frame stays identity → T-likes pass through unchanged
    assert result.clifford_tail == []
    for orig, out in zip(seq, result.t_like_pprs):
        assert out.pauli == orig.pauli
        assert isclose(out.qiskit_angle, orig.qiskit_angle)


def test_t_like_already_at_front():
    # T-likes before Cliffords: frame is identity when T-likes are processed
    seq = make_seq(("XI", pi / 4), ("IZ", pi / 4), ("ZI", pi / 2), ("IX", pi / 2))
    result = ea.run_efficient_policy_a(seq)
    assert len(result.t_like_pprs) == 2
    assert len(result.clifford_tail) == 2
    # T-likes unchanged (frame was identity)
    assert result.t_like_pprs[0].pauli == "XI"
    assert result.t_like_pprs[1].pauli == "IZ"


# ---------------------------------------------------------------------------
# 5. source_gate / source_index preservation
# ---------------------------------------------------------------------------

def test_source_fields_preserved():
    seq = [
        fp.PPR("ZI", pi / 2, "s", 0),
        fp.PPR("XI", pi / 4, "t", 1),
        fp.PPR("IX", pi / 2, "h", 2),
        fp.PPR("IZ", pi / 4, "t", 3),
    ]
    result = ea.run_efficient_policy_a(seq)
    t_pprs = result.t_like_pprs
    assert t_pprs[0].source_gate == "t" and t_pprs[0].source_index == 1
    assert t_pprs[1].source_gate == "t" and t_pprs[1].source_index == 3


# ---------------------------------------------------------------------------
# 6. Cross-validation against policy_a_left_sweep
# ---------------------------------------------------------------------------

def _cross_validate(seq):
    """Check efficient PA output is circuit-equivalent to left-sweep output."""
    n = len(seq[0].pauli)
    eff_result = ea.run_efficient_policy_a(seq)
    pa_result  = pa.apply_policy_a_left_sweep(seq, collect_logs=False)

    # Both outputs must be circuit-equivalent to the original
    assert_circuit_equiv(seq, eff_result.final_sequence, n)
    assert_circuit_equiv(seq, pa_result.final_sequence, n)

    # T-like count must match
    assert eff_result.n_t_like == pa_result.metrics_before["nonclifford_count"]

    # T-likes must appear before Cliffords in efficient output
    for i, p in enumerate(eff_result.final_sequence):
        if fp.angle_classification(p.qiskit_angle) == sp.T_LIKE:
            assert i < eff_result.n_t_like, "T-like found after Clifford in output"


def test_cross_validate_single_t_single_clifford():
    seq = make_seq(("Z", pi / 2), ("X", pi / 4))
    _cross_validate(seq)


def test_cross_validate_clifford_then_t():
    seq = make_seq(("Z", pi / 2), ("X", pi / 4), ("Z", -pi / 2))
    _cross_validate(seq)


def test_cross_validate_alternating():
    seq = make_seq(
        ("ZI", pi / 2), ("XI", pi / 4),
        ("IX", pi / 2), ("IZ", pi / 4),
        ("ZI", -pi / 2),
    )
    _cross_validate(seq)


def test_cross_validate_two_qubit_cx_t():
    # Approximate a CX-T pattern from the first pass
    seq = make_seq(
        ("ZX", pi / 2), ("IZ", -pi / 2), ("ZI", -pi / 2),  # CX macro
        ("IZ", pi / 4),                                       # T on qubit 1
    )
    _cross_validate(seq)


def test_cross_validate_pauli_rotation_no_error():
    # Pauli rotation should be absorbed cleanly (efficient PA never raises)
    seq = make_seq(
        ("Z",  pi / 2),
        ("X",  pi / 4),
        ("Z",  pi),      # Pauli rotation: left-sweep would block on this
        ("X",  pi / 4),
    )
    n = len(seq[0].pauli)
    result = ea.run_efficient_policy_a(seq)
    assert result.n_t_like == 2
    # Output must be circuit-equivalent to input
    assert_circuit_equiv(seq, result.final_sequence, n)


def test_cross_validate_qiskit_circuit():
    qc = QuantumCircuit(3)
    qc.h(0); qc.t(0); qc.cx(0, 1); qc.t(1); qc.h(1); qc.t(2); qc.cx(1, 2); qc.t(2)
    _, seq = fp.expand_circuit_to_raw_pprs(qc)
    _cross_validate(seq)


def test_cross_validate_larger_circuit():
    qc = QuantumCircuit(4)
    for q in range(4):
        qc.h(q)
    for q in range(4):
        qc.t(q)
    qc.cx(0, 1); qc.cx(2, 3)
    for q in range(4):
        qc.t(q)
    for q in range(4):
        qc.s(q)
    _, seq = fp.expand_circuit_to_raw_pprs(qc)
    _cross_validate(seq)


# ---------------------------------------------------------------------------
# 7. T-like ordering preserved
# ---------------------------------------------------------------------------

def test_t_like_order_preserved():
    seq = make_seq(
        ("ZI", pi / 2),
        ("XI", pi / 4),   # T0
        ("IX", pi / 2),
        ("ZX", pi / 4),   # T1
        ("IZ", pi / 2),
        ("II", pi / 4),   # T2 — wait, II is not valid... use ZI
    )
    # Build a valid 3-T sequence
    seq2 = [
        ppr("ZI", pi / 2, "s", 0),
        ppr("XI", pi / 4, "t", 1),    # T0: source_index=1
        ppr("IX", pi / 2, "h", 2),
        ppr("ZI", pi / 4, "t", 3),    # T1: source_index=3
        ppr("IZ", pi / 2, "s", 4),
        ppr("ZI", pi / 4, "t", 5),    # T2: source_index=5
    ]
    result = ea.run_efficient_policy_a(seq2)
    t_indices = [p.source_index for p in result.t_like_pprs]
    assert t_indices == [1, 3, 5], f"T-like order not preserved: {t_indices}"


# ---------------------------------------------------------------------------
# 8. _multiply_phase standalone correctness
# ---------------------------------------------------------------------------

def _phase_from_table(a: str, b: str) -> int:
    """Reference phase from _LOCAL_MULTIPLICATION."""
    phase_int, _ = sp._multiply_pauli_words_phase(a, b)
    return phase_int


def test_multiply_phase_xy():
    ax, az = ea._pauli_to_bits("X")
    bx, bz = ea._pauli_to_bits("Y")
    assert ea._multiply_phase(ax, az, bx, bz) == _phase_from_table("X", "Y")


def test_multiply_phase_yx():
    ax, az = ea._pauli_to_bits("Y")
    bx, bz = ea._pauli_to_bits("X")
    assert ea._multiply_phase(ax, az, bx, bz) == _phase_from_table("Y", "X")


def test_multiply_phase_yz():
    ax, az = ea._pauli_to_bits("Y")
    bx, bz = ea._pauli_to_bits("Z")
    assert ea._multiply_phase(ax, az, bx, bz) == _phase_from_table("Y", "Z")


def test_multiply_phase_zx():
    ax, az = ea._pauli_to_bits("Z")
    bx, bz = ea._pauli_to_bits("X")
    assert ea._multiply_phase(ax, az, bx, bz) == _phase_from_table("Z", "X")


def test_multiply_phase_xz():
    ax, az = ea._pauli_to_bits("X")
    bx, bz = ea._pauli_to_bits("Z")
    assert ea._multiply_phase(ax, az, bx, bz) == _phase_from_table("X", "Z")


def test_multiply_phase_zz():
    ax, az = ea._pauli_to_bits("Z")
    bx, bz = ea._pauli_to_bits("Z")
    assert ea._multiply_phase(ax, az, bx, bz) == 0  # Z² = I, phase 0


def test_multiply_phase_multi_qubit():
    # XY vs YX for 2-qubit strings
    ax, az = ea._pauli_to_bits("XY")
    bx, bz = ea._pauli_to_bits("YX")
    expected = _phase_from_table("XY", "YX")
    assert ea._multiply_phase(ax, az, bx, bz) == expected



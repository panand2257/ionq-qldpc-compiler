"""Efficient Policy A — Streaming Clifford-Frame backend.

Single left-to-right pass over the first-pass PPR sequence:
  - Clifford PPR (quarter-turn or Pauli rotation): absorbed into the accumulated
    Clifford frame F via binary symplectic tableau update — O(n²) per gate.
  - T-like PPR: Pauli conjugated through F in O(n), emitted as transformed output.

Final layout: [T-like PPRs with conjugated axes] + [Clifford PPRs unchanged].

Mathematical basis: F · R_P(θ) = R_{F·P·F†}(θ) · F
Total complexity: O(N_C × n²) + O(N_T × n) vs O(N_T × N_total²) for left-sweep.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

import first_pass_ppr as fp
import second_pass_commutation as sp


# ---------------------------------------------------------------------------
# Pauli-letter ↔ (x-bit, z-bit) encoding
# ---------------------------------------------------------------------------

_LETTER_TO_XZ: dict[str, tuple[bool, bool]] = {
    "I": (False, False),
    "X": (True,  False),
    "Y": (True,  True),
    "Z": (False, True),
}
_XZ_TO_LETTER: dict[tuple[bool, bool], str] = {v: k for k, v in _LETTER_TO_XZ.items()}


def _pauli_to_bits(pauli: str) -> tuple[np.ndarray, np.ndarray]:
    xb = np.array([_LETTER_TO_XZ[c][0] for c in pauli], dtype=bool)
    zb = np.array([_LETTER_TO_XZ[c][1] for c in pauli], dtype=bool)
    return xb, zb


def _bits_to_pauli(x_bits: np.ndarray, z_bits: np.ndarray) -> str:
    return "".join(_XZ_TO_LETTER[(bool(x), bool(z))] for x, z in zip(x_bits, z_bits))


def _multiply_phase(
    ax: np.ndarray, az: np.ndarray,
    bx: np.ndarray, bz: np.ndarray,
) -> int:
    """Phase exponent p (mod 4) such that (A·B) = i^p · P' when multiplying Pauli A × B.

    Uses the cyclic ordering X→Y→Z→X: forward pair contributes +i (p+=1),
    backward pair contributes -i (p+=3 ≡ -1 mod 4).
    """
    forward = int(np.sum(
        (ax & ~az & bx & bz)    # X × Y → +i
        | (ax & az & ~bx & bz)  # Y × Z → +i
        | (~ax & az & bx & ~bz) # Z × X → +i
    ))
    backward = int(np.sum(
        (ax & az & bx & ~bz)    # Y × X → -i
        | (~ax & az & bx & bz)  # Z × Y → -i
        | (ax & ~az & ~bx & bz) # X × Z → -i
    ))
    return (forward - backward) % 4


# ---------------------------------------------------------------------------
# Binary symplectic Clifford frame
# ---------------------------------------------------------------------------

class CliffordFrame:
    """Accumulated Clifford operator represented as a binary symplectic tableau.

    Row layout (2n rows total for n qubits):
      row j        (j in [0, n)):   image of generator X_j under F
      row n + j    (j in [0, n)):   image of generator Z_j under F

    Each row is stored as two bool arrays (x-bits, z-bits) of length n
    plus an integer phase (mod 4, exponent of i) in `self.phases`.

    Initialised to identity: X_j → X_j, Z_j → Z_j, all phases 0.
    """

    def __init__(self, n_qubits: int) -> None:
        if n_qubits <= 0:
            raise ValueError(f"n_qubits must be positive, got {n_qubits}")
        n = n_qubits
        self.n = n
        eye   = np.eye(n, dtype=bool)
        zeros = np.zeros((n, n), dtype=bool)
        # shape (2n, n): row i = x-component of image of generator i
        self.tab_x: np.ndarray = np.vstack([eye,   zeros])
        # shape (2n, n): row i = z-component of image of generator i
        self.tab_z: np.ndarray = np.vstack([zeros, eye])
        self.phases: np.ndarray = np.zeros(2 * n, dtype=np.int8)

    # ------------------------------------------------------------------
    # conjugate_pauli
    # ------------------------------------------------------------------

    def conjugate_pauli(self, pauli: str) -> tuple[str, int]:
        """Compute F · P · F†.

        Returns (new_pauli_string, phase_int) where phase_int ∈ {0,1,2,3}
        encodes a prefactor of i^phase_int.  For a Hermitian output (which is
        always the case when F is Clifford and P is a Pauli word without phase)
        phase_int will be 0 (+1) or 2 (-1).

        Y_j is decomposed as i · X_j · Z_j, adding phase +1 per Y qubit.
        """
        n = self.n
        qx, qz = _pauli_to_bits(pauli)

        res_x = np.zeros(n, dtype=bool)
        res_z = np.zeros(n, dtype=bool)
        acc_phase = 0

        for j in range(n):
            has_x = bool(qx[j])
            has_z = bool(qz[j])
            if not has_x and not has_z:
                continue
            # Y_j = i · X_j · Z_j: extra +i before processing this qubit
            if has_x and has_z:
                acc_phase = (acc_phase + 1) % 4
            if has_x:
                ix = self.tab_x[j]
                iz = self.tab_z[j]
                acc_phase = (acc_phase + int(self.phases[j])
                             + _multiply_phase(res_x, res_z, ix, iz)) % 4
                res_x = res_x ^ ix
                res_z = res_z ^ iz
            if has_z:
                ix = self.tab_x[n + j]
                iz = self.tab_z[n + j]
                acc_phase = (acc_phase + int(self.phases[n + j])
                             + _multiply_phase(res_x, res_z, ix, iz)) % 4
                res_x = res_x ^ ix
                res_z = res_z ^ iz

        return _bits_to_pauli(res_x, res_z), acc_phase

    # ------------------------------------------------------------------
    # absorb — tableau update for F → F · R_Q(angle)
    # ------------------------------------------------------------------

    def absorb(self, clifford_ppr: fp.PPR) -> None:
        """Update the frame in-place: F → F · R_Q(angle).

        For a Clifford quarter-turn R_Q(±π/2), each generator g_i of the current
        frame that anticommutes with Q gets its image updated:

            new_image(g_i) = (±i) · F(Q) · old_image(g_i)

        (±i) comes from the quarter-turn sign; F(Q) is computed first via
        conjugate_pauli.  Rows commuting with Q are unchanged.

        For a Pauli rotation R_Q(π), anticommuting generator images only gain a
        phase flip (×(-1)), so only self.phases is modified.

        Generator anticommutation rule:
          X_j anticommutes with Q  iff  Q has Z or Y on qubit j  (qz[j] = 1)
          Z_j anticommutes with Q  iff  Q has X or Y on qubit j  (qx[j] = 1)
        """
        n = self.n
        Q, angle = clifford_ppr.pauli, clifford_ppr.qiskit_angle
        qx, qz = _pauli_to_bits(Q)
        cls = fp.angle_classification(angle)

        # Row indices that need updating
        x_rows = np.where(qz)[0]            # X_j rows (j where qz[j]=True)
        z_rows = np.where(qx)[0] + n        # Z_j rows (n+j where qx[j]=True)
        rows   = np.concatenate([x_rows, z_rows]).astype(int)

        if rows.size == 0:
            return  # Q commutes with every basis generator — frame unchanged

        if cls == sp.CLIFFORD_QUARTER:
            clifford_sign = sp._quarter_turn_sign(angle)
            base_phase = 1 if clifford_sign == 1 else 3

            # Compute F(Q) = conjugate of Q through the current frame
            fq_str, fq_phase = self.conjugate_pauli(Q)
            fq_x, fq_z = _pauli_to_bits(fq_str)

            # Vectorised multiply-phase for all anticommuting rows at once
            rx_mat  = self.tab_x[rows]   # (k, n)
            rz_mat  = self.tab_z[rows]   # (k, n)
            fq_x2   = fq_x[np.newaxis, :]  # broadcast to (1, n)
            fq_z2   = fq_z[np.newaxis, :]

            forward = np.sum(
                (fq_x2 & ~fq_z2 & rx_mat & rz_mat)
                | (fq_x2 & fq_z2 & ~rx_mat & rz_mat)
                | (~fq_x2 & fq_z2 & rx_mat & ~rz_mat),
                axis=1,
            ).astype(int)
            backward = np.sum(
                (fq_x2 & fq_z2 & rx_mat & ~rz_mat)
                | (~fq_x2 & fq_z2 & rx_mat & rz_mat)
                | (fq_x2 & ~fq_z2 & ~rx_mat & rz_mat),
                axis=1,
            ).astype(int)
            mp_vec = (forward - backward) % 4

            self.phases[rows] = (
                self.phases[rows].astype(int) + base_phase + fq_phase + mp_vec
            ) % 4
            self.tab_x[rows] = self.tab_x[rows] ^ fq_x
            self.tab_z[rows] = self.tab_z[rows] ^ fq_z

        elif cls == "Pauli rotation":
            # R_Q(π): anticommuting generators pick up phase × (-1) = +2 (mod 4)
            # No change to x/z bit rows.
            self.phases[rows] = (self.phases[rows].astype(int) + 2) % 4

        else:
            raise ValueError(
                f"CliffordFrame.absorb: cannot absorb PPR with classification "
                f"{cls!r} (pauli={Q!r}, qiskit_angle={angle!r})"
            )


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class EfficientPolicyAResult:
    """Return value of run_efficient_policy_a.

    Attributes
    ----------
    final_sequence  : T-like PPRs (conjugated) followed by Clifford PPRs (original).
    t_like_pprs     : The T-like portion of final_sequence.
    clifford_tail   : The Clifford portion of final_sequence (original objects).
    n_qubits        : Qubit count inferred from the sequence.
    n_t_like        : Number of T-like PPRs in the input.
    n_clifford      : Number of Clifford PPRs in the input.
    """
    final_sequence: list[fp.PPR]
    t_like_pprs: list[fp.PPR]
    clifford_tail: list[fp.PPR]
    n_qubits: int
    n_t_like: int
    n_clifford: int


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_efficient_policy_a(
    sequence: Sequence[fp.PPR],
    *,
    verify_hermitian: bool = True,
) -> EfficientPolicyAResult:
    """Apply Policy A via a streaming binary-symplectic Clifford frame.

    Single left-to-right pass:
    - Clifford PPRs are absorbed into the accumulated frame F (tableau update).
    - T-like PPRs have their Pauli conjugated through F, then emitted in order.

    Output order: [conjugated T-likes in original order] + [original Cliffords in order].

    Parameters
    ----------
    sequence          : First-pass PPR sequence (list of PPR objects).
    verify_hermitian  : Assert conjugated T-like Paulis have real phase (0 or 2).
                        Disable only for benchmarking.
    """
    seq = list(sequence)
    if not seq:
        return EfficientPolicyAResult([], [], [], 0, 0, 0)

    n = len(seq[0].pauli)
    frame = CliffordFrame(n)

    t_output: list[fp.PPR] = []
    clifford_tail: list[fp.PPR] = []
    n_t_like = 0
    n_clifford = 0

    for ppr in seq:
        cls = fp.angle_classification(ppr.qiskit_angle)
        if cls == sp.T_LIKE:
            n_t_like += 1
            new_pauli, phase = frame.conjugate_pauli(ppr.pauli)
            if verify_hermitian and phase not in (0, 2):
                raise AssertionError(
                    f"T-like conjugation produced non-Hermitian phase {phase} "
                    f"(pauli={ppr.pauli!r}, angle={ppr.qiskit_angle!r}). "
                    "Internal tableau error."
                )
            new_angle = ppr.qiskit_angle if phase == 0 else -ppr.qiskit_angle
            t_output.append(fp.PPR(new_pauli, new_angle, ppr.source_gate, ppr.source_index))
        else:
            n_clifford += 1
            frame.absorb(ppr)
            clifford_tail.append(ppr)

    final_sequence = t_output + clifford_tail
    return EfficientPolicyAResult(
        final_sequence=final_sequence,
        t_like_pprs=t_output,
        clifford_tail=clifford_tail,
        n_qubits=n,
        n_t_like=n_t_like,
        n_clifford=n_clifford,
    )


# ---------------------------------------------------------------------------
# Demo / smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import math
    from qiskit import QuantumCircuit

    fp.load_qiskit_support()

    qc = QuantumCircuit(3)
    qc.h(0); qc.t(0); qc.cx(0, 1); qc.t(1); qc.h(1); qc.t(2); qc.cx(1, 2); qc.t(2)

    _, seq = fp.expand_circuit_to_raw_pprs(qc)

    print("=== First-pass PPR sequence ===")
    for i, p in enumerate(seq):
        print(f"  [{i:2d}] {p.pauli:>12s}  angle={p.qiskit_angle/math.pi:.4f}π")

    print("\n=== Efficient Policy A ===")
    result = run_efficient_policy_a(seq)
    print(f"T-like: {result.n_t_like}, Clifford: {result.n_clifford}, Qubits: {result.n_qubits}")
    print("Final sequence:")
    for i, p in enumerate(result.final_sequence):
        tag = "T" if fp.angle_classification(p.qiskit_angle) == sp.T_LIKE else " "
        print(f"  [{i:2d}] {tag} {p.pauli:>12s}  angle={p.qiskit_angle/math.pi:.4f}π")

    # Circuit equivalence check
    ok, _ = sp._sequence_equivalent(seq, result.final_sequence, result.n_qubits)
    print(f"\nCircuit equivalent to input: {ok}")

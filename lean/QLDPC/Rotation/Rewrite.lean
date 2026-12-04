import QLDPC.Pauli.Clifford

/-!
# Moving a Clifford quarter-turn past a rotation (item 2)

Planned content:
* rotations `R_P(theta) = exp(-i theta P) = cos theta * I - i sin theta * P` for any `P` with `P^2 = I`, in an
  abstract setting (no explicit matrices);
* single rule (`eq:single_commute`, Rules 1.1 and 1.2): `P_{pi/4} P'_phi = P''_phi P_{pi/4}` with `P'' = P'` if
  `P` and `P'` commute and `P'' = i P P'` if they anticommute, including the sign of the angle;
* two-block rule for `C(P1, P2)` (`eq:double_commute`, Rules 2.1 and 2.2).

Angle convention to match: the paper writes `P_theta = exp(-i theta P)`; the Python code stores the Qiskit
angle `2 theta` (`PPR.qiskit_angle`).

Models: `second_pass_commutation.commute_clifford_ppr_right`, `second_pass_commutation.commute_clifford_pair_right`.
Paper: `eq:single_commute`, `eq:double_commute`.

Status: not started (M0 skeleton).
-/

namespace QLDPC.Rotation

end QLDPC.Rotation

"""grid-trans: Clifford+T transpilation using Ross-Selinger gridsynth, with
mathematically guaranteed circuit-level error budgeting.

This is a NEW, independent Stage 3 for the QASMBench pipeline. It does NOT
modify, import from, or replace transpile_clifford_t.py (the SK-based
Stage 3, which keeps running exactly as before) -- outputs go to separate
directories and separate summary files so both sit side by side.

Why: transpile_clifford_t.py's per-gate Solovay-Kitaev synthesis uses one
fixed recursion_degree for every circuit regardless of how many arbitrary
rotations it has. Two measured consequences: (1) SK needs ~5-6x more
T-gates than gridsynth for identical precision; (2) circuits with many
approximated rotations accumulate uncontrolled error until the result barely
resembles the source algorithm (measured 0.14 on shor_n10, 0.36 on hhl_n7).

gridsynth is applied ONLY to genuinely arbitrary rotations. Anything that is
exactly Clifford+T-representable is emitted directly in minimal form and
never reaches gridsynth.

Stage 3 flow implemented here (steps 1-7; steps 8-10 live in the batch
scripts under scripts/transpile_*_to_grid_trans.py):

  1. Validate + load + strip terminal measurements (reject mid-circuit
     measurement / reset / classical control, reusing characterize_qasm_file
     -- same contract as transpile_clifford_t.py).
  2. If the circuit contains no arbitrary-rotation gate type at all: plain
     qiskit.transpile() to CLIFFORD_T_BASIS and stop. gridsynth is never
     involved. (Same direct path the SK pipeline takes.)
  3. Otherwise pre-transpile to CLIFFORD_T_BASIS + ["u"] at
     optimization_level=1 -- FIXED, not configurable: level >= 2 runs
     KAK-based block consolidation that re-parameterizes exact pi/4-multiple
     rotations into arbitrary-looking angles, destroying exactness detection
     (verified on bell_n4: 14/14 exact at level 1 vs 4/12 at level 3).
  4. Counting pass (no synthesis calls): decompose each "u" gate into its
     elementary Z-rotation angles and count how many are NOT exact multiples
     of pi/4. That count is N.
  5. epsilon = total_error_budget / N. Because worst_case_guarantee =
     N * epsilon = total_error_budget exactly for any N, the guarantee is
     SIZE-INDEPENDENT: the same delta gives the same worst-case fidelity
     floor, (1 - delta^2/2)^2, on a 3-qubit circuit or a 433-qubit one.
     Default delta=0.1 -> a proven 99.0% floor everywhere, including the
     circuits too large to verify by simulation.
  6. Synthesis pass. Per "u" gate:
       u(theta,phi,lambda) = Rz(phi) . Ry(theta) . Rz(lambda)  [U3 identity]
       Ry(theta)           = S . H . Rz(theta) . H . Sdg       [Clifford conj.]
     so only Z-rotations ever need synthesis. Each elementary angle that is
     an exact multiple of pi/4 is emitted in verified minimal form (0 T-gates
     for even k via I/S/Z/Sdg, 1 T-gate for odd k); only the rest reach
     pg.gridsynth_gates(). Results are cached by angle.
  7. Optional OptimizeCliffordT cleanup, ONLY when N == 0. That pass is
     documented (transpile_clifford_t.py lines 445-472) to *corrupt* -- not
     merely fail to simplify -- circuits containing approximated content
     (process fidelity dropping to ~0.005-0.02), so it is never run when any
     approximation is present.

Note on "typical" mode: eps = sqrt(delta/N) treats delta as a target
infidelity under a random-walk error model. It is NOT the default and not
recommended here: on the Shor sweep its real guarantee (N*eps) exceeded 2 --
the maximum possible operator-norm distance between two unitaries, i.e.
vacuous -- for every instance past ~14 qubits. QASMBench has circuits in
that same regime (QV_n32: 3,104 arbitrary rotations; qft_n63: 2,568), so its
safety net would be vacuous exactly where it matters most.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pygridsynth as pg
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile
from qiskit.qasm2 import dump as qasm2_dump

from qasmbench_tools.characterize import characterize_qasm_file
from qasmbench_tools.gate_categories import CLIFFORD_T_BASIS

try:  # pragma: no cover - availability depends on the installed Qiskit
    from qiskit.transpiler.passes import OptimizeCliffordT
except Exception as exc:  # noqa: BLE001
    OptimizeCliffordT = None
    OPTIMIZE_CLIFFORD_T_IMPORT_ERROR = repr(exc)
else:
    OPTIMIZE_CLIFFORD_T_IMPORT_ERROR = ""

TWO_PI = 2 * math.pi

# Settled default. The worst-case guarantee equals delta exactly for any N, so
# it never degrades with circuit size; the only question is where to set it.
#
# delta=0.1 gives a proven floor of (1 - 0.1^2/2)^2 = 99.00% on EVERY circuit,
# which is a bound strong enough to stand on its own -- it does not need
# simulation to back it up. That matters because only ~43% of the corpus is
# small enough to verify by statevector at all (the large tier is 0%).
#
# It is nearly free, because gridsynth's T-count is logarithmic in 1/epsilon:
# measured T/rotation = 3*log2(1/eps) + 2.3, so tightening delta 8x from the
# previous 0.8 costs 3*log2(8) = 9 extra T per rotation on a base of ~22
# -- about +26% T-count, against a floor that rises from 46.2% to 99.0%.
#
# Raising it back to 0.8 is a supported choice (--delta 0.8) if T-count matters
# more than the strength of the bound; the guarantee stays sound either way.
DEFAULT_TOTAL_ERROR_BUDGET = 0.1

# FIXED at 1 -- see step 3 in the module docstring. Deliberately not exposed
# as a parameter: it guards exactness detection in the per-gate synthesis path.
PRETRANSPILE_OPTIMIZATION_LEVEL = 1

# Used only on the step-2 direct path (circuits with no arbitrary-rotation gate
# types). That path runs no synthesis loop and does no exactness detection, so
# the KAK-reparameterization concern behind PRETRANSPILE_OPTIMIZATION_LEVEL does
# not apply and full optimization is both safe and better. Matches the SK
# pipeline's own default (TranspileToCliffordTConfig.optimization_level = 3).
DIRECT_PATH_OPTIMIZATION_LEVEL = 3

UNIVERSAL_BASIS: list[str] = [*CLIFFORD_T_BASIS, "u"]

_EXACT_TOL = 1e-9
_DIAGONAL_THETA_TOL = 1e-9
_GRIDSYNTH_CHAR_TO_QISKIT_METHOD = {"H": "h", "S": "s", "T": "t", "X": "x"}

# Minimal exact Clifford+T sequences for Rz(k*pi/4), k mod 8. All entries
# verified numerically against Rz(k*pi/4) up to global phase before use.
# Even k are pure Clifford (ZERO T-gates); odd k need exactly one T/Tdg.
# All gates here are diagonal, so they commute -- ordering is not a risk.
_EXACT_RZ_FORMS: dict[int, list[str]] = {
    0: [],
    1: ["t"],
    2: ["s"],
    3: ["s", "t"],
    4: ["z"],
    5: ["z", "t"],
    6: ["sdg"],
    7: ["tdg"],
}


@dataclass
class GridTransResult:
    circuit: QuantumCircuit
    total_error_budget: float
    mode: str  # "worst_case" or "typical"
    epsilon: float  # per-gate precision handed to gridsynth (0.0 if unused)
    num_exact_angle_rotations: int
    num_approximate_angle_rotations: int  # == N
    num_gridsynth_calls: int  # unique angles actually synthesized (cache misses)
    used_gridsynth: bool
    used_optimize_clifford_t: bool
    took_direct_path: bool  # step 2 early exit: no arbitrary rotation gate types
    worst_case_guarantee: float  # N * epsilon
    worst_case_guarantee_is_vacuous: bool
    notes: list[str] = field(default_factory=list)


# Above this the operator-norm bound implies no fidelity guarantee at all:
# the chain below yields Re<phi|chi> >= 1 - d^2/2, which is only a usable lower
# bound on |<phi|chi>| while its right-hand side is non-negative, i.e. d <= sqrt(2).
VACUOUS_OPERATOR_NORM_BOUND = math.sqrt(2.0)


def worst_case_fidelity_floor(operator_norm_bound: float) -> float:
    """Worst-case state-fidelity floor implied by an operator-norm error bound.

    For unitaries U, V with ||U - V|| <= d, and any unit |psi>, writing
    |phi> = U|psi> and |chi> = V|psi>:

        || |phi> - |chi> ||^2 = 2 - 2 Re<phi|chi>  <=  d^2
            =>  Re<phi|chi>  >= 1 - d^2/2
            =>  |<phi|chi>|  >= 1 - d^2/2          [only while RHS >= 0]
            =>  F = |<phi|chi>|^2 >= (1 - d^2/2)^2

    The bracketed condition is the subtle part: once d > sqrt(2) the right-hand
    side goes negative and bounds nothing, so the floor is 0. Clamping must
    therefore happen BEFORE squaring -- clamping after would square the negative
    back to a positive and report a floor that *rises* as the bound worsens
    (d=1.999 would claim 0.996). sqrt(2), not 2, is the cutoff; 2 is merely the
    largest possible distance between two unitaries.
    """
    if operator_norm_bound >= VACUOUS_OPERATOR_NORM_BOUND:
        return 0.0
    return (1 - operator_norm_bound**2 / 2) ** 2


def _nearest_multiple_of_pi_over_4(theta_mod: float) -> tuple[int, float]:
    k = theta_mod / (math.pi / 4)
    k_round = round(k)
    return k_round, abs(k - k_round)


def _elementary_angles_of_u(theta: float, phi: float, lam: float) -> list[float]:
    """The elementary Z-rotation angles a u(theta,phi,lambda) gate reduces to.

    theta == 0 makes Ry(theta) the identity, so the two Z-rotations merge into
    one: u(0,phi,lambda) = Rz(phi+lambda). Otherwise all three pieces appear.
    Kept as the single source of truth so the counting pass (step 4) and the
    synthesis pass (step 6) can never disagree about N.
    """
    if abs(theta) < _DIAGONAL_THETA_TOL:
        return [(phi + lam) % TWO_PI]
    return [lam % TWO_PI, theta % TWO_PI, phi % TWO_PI]


def _count_approximate_elementary_angles(universal: QuantumCircuit) -> int:
    """Step 4: how many elementary Z-rotation instances genuinely need
    approximation. No gridsynth calls, no gate construction."""
    count = 0
    for item in universal.data:
        op = item.operation
        if op.name != "u":
            continue
        theta, phi, lam = (float(p) for p in op.params)
        for angle in _elementary_angles_of_u(theta, phi, lam):
            _, dist = _nearest_multiple_of_pi_over_4(angle)
            if dist >= _EXACT_TOL:
                count += 1
    return count


class _RzSynthesizer:
    """Emits a Clifford+T gate list for a single Z-rotation.

    Exact multiples of pi/4 take the verified minimal-form table and never
    reach gridsynth (pygridsynth does not reliably shortcut these -- it
    returned a 56-T sequence for pi/4, where one T is exact). Everything else
    goes to gridsynth at the budgeted epsilon, cached by angle since circuits
    reuse a small set of distinct angles heavily (shor_n10: 1,765 rotation
    gates, only 8 distinct angles needing synthesis).
    """

    def __init__(self, epsilon: float):
        self.epsilon = epsilon
        self._cache: dict[float, list[str]] = {}
        self.num_exact = 0
        self.num_approx = 0
        self.num_gridsynth_calls = 0

    def gate_names_for_rz(self, theta: float) -> list[str]:
        theta_mod = theta % TWO_PI
        k, dist = _nearest_multiple_of_pi_over_4(theta_mod)
        if dist < _EXACT_TOL:
            self.num_exact += 1
            return list(_EXACT_RZ_FORMS[k % 8])

        self.num_approx += 1
        key = round(theta_mod, 9)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gate_str = pg.gridsynth_gates(theta_mod, self.epsilon)
        self.num_gridsynth_calls += 1

        names: list[str] = []
        for ch in gate_str:
            if ch == "W":  # global-phase marker, not a physical gate
                continue
            method = _GRIDSYNTH_CHAR_TO_QISKIT_METHOD.get(ch)
            if method is None:
                raise ValueError(f"Unexpected gridsynth gate character: {ch!r}")
            names.append(method)
        self._cache[key] = names
        return names


def _append_u_as_clifford_t(
    qc: QuantumCircuit, qubit: int, theta: float, phi: float, lam: float, synth: _RzSynthesizer
) -> None:
    """Step 6, per gate. Gate ordering was verified empirically against Qiskit's
    UGate, not just derived symbolically: u = Rz(phi).Ry(theta).Rz(lambda) as a
    matrix product means, in circuit time-order, Rz(lambda) first, then
    [Sdg, H, Rz(theta), H, S] for Ry(theta), then Rz(phi) last."""
    if abs(theta) < _DIAGONAL_THETA_TOL:
        for name in synth.gate_names_for_rz((phi + lam) % TWO_PI):
            getattr(qc, name)(qubit)
        return

    for name in synth.gate_names_for_rz(lam):
        getattr(qc, name)(qubit)
    qc.sdg(qubit)
    qc.h(qubit)
    for name in synth.gate_names_for_rz(theta):
        getattr(qc, name)(qubit)
    qc.h(qubit)
    qc.s(qubit)
    for name in synth.gate_names_for_rz(phi):
        getattr(qc, name)(qubit)


def _derive_epsilon(total_error_budget: float, n_approx: int, mode: str) -> float:
    if n_approx == 0:
        return 0.0
    if mode == "worst_case":
        return total_error_budget / n_approx
    if mode == "typical":
        return math.sqrt(total_error_budget / n_approx)
    raise ValueError(f"mode must be 'worst_case' or 'typical', got {mode!r}")


def transpile_circuit_to_grid_trans(
    qc_unitary: QuantumCircuit,
    has_arbitrary_rotation_gate_types: bool,
    total_error_budget: float = DEFAULT_TOTAL_ERROR_BUDGET,
    seed_transpiler: int | None = None,
    mode: str = "worst_case",
    use_optimize_clifford_t: bool = True,
    direct_path_optimization_level: int = DIRECT_PATH_OPTIMIZATION_LEVEL,
) -> GridTransResult:
    """Steps 2-7 of Stage 3. `qc_unitary` must already be validated and have
    its terminal measurements stripped (step 1) -- see
    transpile_qasm_file_to_grid_trans.

    `has_arbitrary_rotation_gate_types` is the name-based flag from
    characterize_qasm_file (has_arbitrary_rotations); it drives the step-2
    early exit, matching what the SK pipeline does.
    """
    notes: list[str] = []

    # --- Step 2: no arbitrary-rotation gate types at all -> direct path. ---
    if not has_arbitrary_rotation_gate_types:
        transpiled = qiskit_transpile(
            qc_unitary,
            basis_gates=CLIFFORD_T_BASIS,
            optimization_level=direct_path_optimization_level,
            seed_transpiler=seed_transpiler,
        )
        notes.append(
            "No arbitrary-rotation gate types present: transpiled directly to "
            f"CLIFFORD_T_BASIS at optimization_level="
            f"{direct_path_optimization_level}. gridsynth not involved."
        )
        transpiled, used_cleanup, cleanup_note = _maybe_cleanup(
            transpiled, n_approx=0, use_optimize_clifford_t=use_optimize_clifford_t
        )
        if cleanup_note:
            notes.append(cleanup_note)
        return GridTransResult(
            circuit=transpiled,
            total_error_budget=total_error_budget,
            mode=mode,
            epsilon=0.0,
            num_exact_angle_rotations=0,
            num_approximate_angle_rotations=0,
            num_gridsynth_calls=0,
            used_gridsynth=False,
            used_optimize_clifford_t=used_cleanup,
            took_direct_path=True,
            worst_case_guarantee=0.0,
            worst_case_guarantee_is_vacuous=False,
            notes=notes,
        )

    # --- Step 3: pre-transpile to the universal basis. ---
    universal = qiskit_transpile(
        qc_unitary,
        basis_gates=UNIVERSAL_BASIS,
        optimization_level=PRETRANSPILE_OPTIMIZATION_LEVEL,
        seed_transpiler=seed_transpiler,
    )

    # --- Step 4: counting pass. ---
    n_approx = _count_approximate_elementary_angles(universal)

    # --- Step 5: derive epsilon. ---
    epsilon = _derive_epsilon(total_error_budget, n_approx, mode)

    # --- Step 6: synthesis pass. ---
    synth = _RzSynthesizer(epsilon)
    out = QuantumCircuit(universal.num_qubits, universal.num_clbits)
    for item in universal.data:
        op = item.operation
        qubit_indices = [universal.find_bit(q).index for q in item.qubits]
        if op.name != "u":
            out.append(op, qubit_indices)
            continue
        theta, phi, lam = (float(p) for p in op.params)
        _append_u_as_clifford_t(out, qubit_indices[0], theta, phi, lam, synth)

    if synth.num_approx != n_approx:
        raise AssertionError(
            f"counting pass ({n_approx}) and synthesis pass ({synth.num_approx}) "
            "disagreed on the number of approximate elementary angles -- the two "
            "must share _elementary_angles_of_u; this indicates a real bug."
        )

    notes.append(
        f"Arbitrary rotations present: pre-transpiled to {UNIVERSAL_BASIS} at "
        f"optimization_level={PRETRANSPILE_OPTIMIZATION_LEVEL}, then synthesized "
        f"per elementary Z-rotation: {synth.num_exact} exact (minimal Clifford/T "
        f"form, gridsynth not called), {synth.num_approx} approximated via "
        f"gridsynth at epsilon={epsilon:.6e} ({synth.num_gridsynth_calls} distinct "
        f"angles actually synthesized), mode={mode}, delta={total_error_budget}."
    )

    # --- Step 7: conditional cleanup. ---
    out, used_cleanup, cleanup_note = _maybe_cleanup(
        out, n_approx=n_approx, use_optimize_clifford_t=use_optimize_clifford_t
    )
    if cleanup_note:
        notes.append(cleanup_note)

    guarantee = n_approx * epsilon
    return GridTransResult(
        circuit=out,
        total_error_budget=total_error_budget,
        mode=mode,
        epsilon=epsilon,
        num_exact_angle_rotations=synth.num_exact,
        num_approximate_angle_rotations=synth.num_approx,
        num_gridsynth_calls=synth.num_gridsynth_calls,
        used_gridsynth=synth.num_gridsynth_calls > 0,
        used_optimize_clifford_t=used_cleanup,
        took_direct_path=False,
        worst_case_guarantee=guarantee,
        worst_case_guarantee_is_vacuous=guarantee >= VACUOUS_OPERATOR_NORM_BOUND,
        notes=notes,
    )


def _maybe_cleanup(
    circuit: QuantumCircuit, n_approx: int, use_optimize_clifford_t: bool
) -> tuple[QuantumCircuit, bool, str]:
    """Step 7. OptimizeCliffordT is only safe when the circuit contains no
    approximated content -- it was empirically found to corrupt approximated
    circuits (process fidelity ~0.999 -> ~0.005-0.02); see
    transpile_clifford_t.py lines 445-472."""
    if not use_optimize_clifford_t:
        return circuit, False, ""
    if n_approx > 0:
        return (
            circuit,
            False,
            f"OptimizeCliffordT cleanup SKIPPED: {n_approx} elementary rotation(s) "
            "required approximation, and that pass corrupts approximated content.",
        )
    if OptimizeCliffordT is None:
        return (
            circuit,
            False,
            f"OptimizeCliffordT unavailable ({OPTIMIZE_CLIFFORD_T_IMPORT_ERROR}); "
            "skipped cleanup.",
        )
    from qiskit.transpiler import PassManager

    try:
        cleaned = PassManager([OptimizeCliffordT(basis_gates=CLIFFORD_T_BASIS)]).run(circuit)
    except Exception as exc:  # noqa: BLE001
        return (
            circuit,
            False,
            f"OptimizeCliffordT cleanup failed, keeping pre-cleanup circuit: "
            f"{type(exc).__name__}: {exc}",
        )
    return cleaned, True, "OptimizeCliffordT cleanup applied (no approximated content)."


def load_and_validate_unitary_qasm(input_path: Path) -> tuple[QuantumCircuit, bool, int]:
    """Step 1. Reuses characterize_qasm_file for the same rejection rules
    transpile_clifford_t.py applies (fail_on_mid_circuit_measurement /
    fail_on_reset / fail_on_classical_control, all effectively True here).

    Returns (unitary circuit, has_arbitrary_rotations, stripped_measurements).
    """
    chars = characterize_qasm_file(input_path)
    if chars.has_mid_circuit_measurements:
        raise ValueError(f"{input_path.name}: has mid-circuit measurement(s); rejected.")
    if chars.has_reset:
        raise ValueError(f"{input_path.name}: has reset operation(s); rejected.")
    if chars.has_classical_control:
        raise ValueError(f"{input_path.name}: has classical-control operation(s); rejected.")

    qc = QuantumCircuit.from_qasm_file(str(input_path))
    before = sum(1 for i in qc.data if i.operation.name == "measure")
    qc_unitary = qc.remove_final_measurements(inplace=False)
    after = sum(1 for i in qc_unitary.data if i.operation.name == "measure")
    if after > 0:
        raise ValueError(
            f"{input_path.name}: {after} measurement(s) remain after stripping "
            "terminal measurements (likely non-terminal); rejected."
        )
    return qc_unitary, chars.has_arbitrary_rotations, before - after


def transpile_qasm_file_to_grid_trans(
    input_path: Path,
    output_path: Path,
    total_error_budget: float = DEFAULT_TOTAL_ERROR_BUDGET,
    seed_transpiler: int | None = None,
    mode: str = "worst_case",
    use_optimize_clifford_t: bool = True,
    direct_path_optimization_level: int = DIRECT_PATH_OPTIMIZATION_LEVEL,
) -> GridTransResult:
    """Steps 1-8: validate, transpile, and save. Steps 9-10 (characterize the
    output, write the summary) are the batch scripts' job."""
    qc_unitary, has_arb, stripped = load_and_validate_unitary_qasm(input_path)
    result = transpile_circuit_to_grid_trans(
        qc_unitary,
        has_arbitrary_rotation_gate_types=has_arb,
        total_error_budget=total_error_budget,
        seed_transpiler=seed_transpiler,
        mode=mode,
        use_optimize_clifford_t=use_optimize_clifford_t,
        direct_path_optimization_level=direct_path_optimization_level,
    )
    if stripped:
        result.notes.insert(0, f"Stripped {stripped} terminal measurement(s).")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        qasm2_dump(result.circuit, f)
    return result

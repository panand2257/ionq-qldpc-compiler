"""Gate category definitions used to characterize QASM circuits.

Categories are intentionally coarse and do not perform any synthesis or
decomposition -- they only label and count gates so downstream tooling
(Clifford+T / PPR / PPM pipelines) can decide what further work is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

# Raw Clifford gates (single- and two-qubit Clifford generators).
CLIFFORD_RAW_GATES: frozenset[str] = frozenset(
    {"h", "x", "y", "z", "s", "sdg", "id", "cx", "cz", "cy", "swap"}
)

# T and T-dagger gates.
T_GATES: frozenset[str] = frozenset({"t", "tdg"})

# Common gates that are not raw Clifford+T but are exactly decomposable into
# a small fixed Clifford+T sequence.
DECOMPOSABLE_TO_CLIFFORD_T_GATES: frozenset[str] = frozenset(
    {"ccx", "cswap", "fredkin"}
)

# Parameterized / arbitrary-rotation gates. These are counted and labeled
# only; no synthesis is attempted here.
PARAMETERIZED_ROTATION_GATES: frozenset[str] = frozenset(
    {
        "rx",
        "ry",
        "rz",
        "r",
        "u1",
        "u2",
        "u3",
        "u",
        "p",
        "cp",
        "crz",
        "cu1",
        "cu3",
        "rxx",
        "ryy",
        "rzz",
    }
)

# Meta / non-unitary operation names.
MEASUREMENT_GATE = "measure"
RESET_GATE = "reset"
BARRIER_GATE = "barrier"

# Category name constants.
CATEGORY_CLIFFORD_RAW = "clifford_raw"
CATEGORY_T_GATE = "t_gate"
CATEGORY_DECOMPOSABLE_TO_CLIFFORD_T = "decomposable_to_clifford_t"
CATEGORY_PARAMETERIZED_ROTATION = "parameterized_rotation"
CATEGORY_MEASUREMENT = "measurement"
CATEGORY_RESET = "reset"
CATEGORY_BARRIER = "barrier"
CATEGORY_UNKNOWN = "unknown"

# The set of gate names that are allowed for a circuit to be considered
# directly Clifford+T compatible without any decomposition.
_RAW_CLIFFORD_T_ALLOWED = CLIFFORD_RAW_GATES | T_GATES

# Categories that count as "meta" (not unitary gates) and are ignored when
# deciding Clifford+T compatibility of the *gate content* itself. Reset is
# deliberately excluded from this set: per spec, a reset disqualifies both
# compatibility flags.
_META_CATEGORIES_IGNORED_FOR_COMPATIBILITY = frozenset(
    {CATEGORY_MEASUREMENT, CATEGORY_BARRIER}
)


@dataclass(frozen=True)
class GateInfo:
    """Classification of a single raw gate name."""

    raw_name: str
    category: str
    is_clifford_raw: bool
    is_t_gate: bool
    is_parameterized_rotation: bool
    is_measurement: bool
    is_reset: bool
    is_barrier: bool
    is_classical_control: bool
    is_decomposable_to_clifford_t: bool
    is_unsupported_unknown: bool


def classify_gate(name: str, is_classical_control: bool = False) -> GateInfo:
    """Classify a raw gate name into a :class:`GateInfo`.

    ``is_classical_control`` indicates this gate call was wrapped in an
    ``if (...)`` conditional; the underlying gate is still classified
    normally in addition to being flagged as classical control.
    """

    normalized = name.strip().lower()

    if normalized in CLIFFORD_RAW_GATES:
        category = CATEGORY_CLIFFORD_RAW
    elif normalized in T_GATES:
        category = CATEGORY_T_GATE
    elif normalized in DECOMPOSABLE_TO_CLIFFORD_T_GATES:
        category = CATEGORY_DECOMPOSABLE_TO_CLIFFORD_T
    elif normalized in PARAMETERIZED_ROTATION_GATES:
        category = CATEGORY_PARAMETERIZED_ROTATION
    elif normalized == MEASUREMENT_GATE:
        category = CATEGORY_MEASUREMENT
    elif normalized == RESET_GATE:
        category = CATEGORY_RESET
    elif normalized == BARRIER_GATE:
        category = CATEGORY_BARRIER
    else:
        category = CATEGORY_UNKNOWN

    return GateInfo(
        raw_name=normalized,
        category=category,
        is_clifford_raw=category == CATEGORY_CLIFFORD_RAW,
        is_t_gate=category == CATEGORY_T_GATE,
        is_parameterized_rotation=category == CATEGORY_PARAMETERIZED_ROTATION,
        is_measurement=category == CATEGORY_MEASUREMENT,
        is_reset=category == CATEGORY_RESET,
        is_barrier=category == CATEGORY_BARRIER,
        is_classical_control=is_classical_control,
        is_decomposable_to_clifford_t=category == CATEGORY_DECOMPOSABLE_TO_CLIFFORD_T,
        is_unsupported_unknown=category == CATEGORY_UNKNOWN,
    )


def compute_directly_clifford_t_compatible_raw(
    category_histogram: dict[str, int],
    *,
    num_classical_controls: int,
    num_resets: int,
    has_mid_circuit_measurements: bool,
) -> bool:
    """True iff every non-meta operation is raw Clifford+T and nothing
    else (arbitrary rotations, reset, mid-circuit measurement, classical
    control, or unknown gates) is present.
    """

    if num_classical_controls > 0:
        return False
    if num_resets > 0:
        return False
    if has_mid_circuit_measurements:
        return False

    disqualifying_categories = {
        CATEGORY_PARAMETERIZED_ROTATION,
        CATEGORY_DECOMPOSABLE_TO_CLIFFORD_T,
        CATEGORY_UNKNOWN,
    }
    for category, count in category_histogram.items():
        if count <= 0:
            continue
        if category in disqualifying_categories:
            return False
        if category not in _RAW_CLIFFORD_T_ALLOWED_CATEGORIES and category not in (
            _META_CATEGORIES_IGNORED_FOR_COMPATIBILITY
        ):
            return False
    return True


def compute_clifford_t_compatible_after_simple_decomposition(
    category_histogram: dict[str, int],
    *,
    num_classical_controls: int,
    num_resets: int,
    has_mid_circuit_measurements: bool,
) -> bool:
    """True iff the only extra gates beyond raw Clifford+T are exactly the
    "simple decomposition" gates (ccx/cswap/fredkin), and no arbitrary
    rotations, reset, mid-circuit measurement, classical control, or
    unknown gates are present.
    """

    if num_classical_controls > 0:
        return False
    if num_resets > 0:
        return False
    if has_mid_circuit_measurements:
        return False

    disqualifying_categories = {CATEGORY_PARAMETERIZED_ROTATION, CATEGORY_UNKNOWN}
    for category, count in category_histogram.items():
        if count <= 0:
            continue
        if category in disqualifying_categories:
            return False
    return True


# Categories (by name) that correspond to CLIFFORD_RAW_GATES / T_GATES.
_RAW_CLIFFORD_T_ALLOWED_CATEGORIES = frozenset(
    {CATEGORY_CLIFFORD_RAW, CATEGORY_T_GATE}
)


# Fixed target basis for the Clifford+T transpilation stage. This is a
# concrete gate list (not just CLIFFORD_RAW_GATES | T_GATES) so it can be
# passed straight to Qiskit's ``transpile(basis_gates=...)``.
CLIFFORD_T_BASIS: list[str] = [
    "id",
    "x", "y", "z",
    "h", "s", "sdg",
    "t", "tdg",
    "cx", "cz", "cy",
    "swap",
]

CLIFFORD_T_UNITARY_ALLOWED_GATES: frozenset[str] = frozenset(CLIFFORD_T_BASIS)

assert CLIFFORD_T_UNITARY_ALLOWED_GATES == _RAW_CLIFFORD_T_ALLOWED, (
    "CLIFFORD_T_BASIS has drifted from CLIFFORD_RAW_GATES | T_GATES"
)


def is_clifford_t_unitary_gate(name: str) -> bool:
    """True iff ``name`` is one of the fixed Clifford+T unitary basis gates.

    Measurement/reset/barrier are deliberately excluded: they are not part
    of the unitary transpilation basis (terminal measurements are stripped
    before transpilation; see :mod:`qasmbench_tools.transpile_clifford_t`).
    """

    return name.strip().lower() in CLIFFORD_T_UNITARY_ALLOWED_GATES


# Narrower basis matching a specific downstream consumer: the Cliff_to_PBC
# QLDPC pipeline's first-pass PPR expander (first_pass_ppr.py / gate_lowering.py
# at C:\Users\pratyush.anand\Documents\Cliff_to_PBC). Its gate_lowering.py only
# knows how to lower {h, s, sdg, t, tdg, x, y, z, cx, id, cz, swap, ccx, ccz} --
# notably NOT cy -- and its first_pass_ppr.py rejects any non-unitary op
# (including barrier) with a hard NotImplementedError. CLIFFORD_T_BASIS
# includes cy, so circuits transpiled to CLIFFORD_T_BASIS are not guaranteed
# compatible. PBC_COMPATIBLE_BASIS drops cy/cz/swap entirely (transpiling
# straight to the 10 gates first_pass_ppr.expand_gate_to_pprs natively
# supports, with no dependency on gate_lowering's cz/swap decomposition).
PBC_COMPATIBLE_BASIS: list[str] = [
    "id",
    "x", "y", "z",
    "h", "s", "sdg",
    "t", "tdg",
    "cx",
]

PBC_COMPATIBLE_ALLOWED_GATES: frozenset[str] = frozenset(PBC_COMPATIBLE_BASIS)


def is_pbc_compatible_gate(name: str) -> bool:
    """True iff ``name`` is in the narrower basis the Cliff_to_PBC pipeline's
    first-pass PPR expander natively supports (no cy/cz/swap/barrier)."""

    return name.strip().lower() in PBC_COMPATIBLE_ALLOWED_GATES

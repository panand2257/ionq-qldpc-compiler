"""Lightweight, non-semantic OpenQASM 2 text parser.

This is a fallback used only when Qiskit fails to parse a file. It does not
attempt full semantic compilation (no gate-definition inlining, no exact
broadcast simulation guarantees) -- it only needs to robustly count gates,
measurements, resets, barriers, and classical-control statements, and give a
best-effort, conservative read on mid-circuit measurement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_IF_RE = re.compile(r"^if\s*\(([^)]*)\)\s*(.*)$", re.IGNORECASE | re.DOTALL)
_QREG_RE = re.compile(r"^qreg\s+(\w+)\s*\[\s*(\d+)\s*\]$", re.IGNORECASE)
_CREG_RE = re.compile(r"^creg\s+(\w+)\s*\[\s*(\d+)\s*\]$", re.IGNORECASE)
_MEASURE_RE = re.compile(r"^measure\s+(.+?)\s*->\s*(.+)$", re.IGNORECASE | re.DOTALL)
_INDEXED_ARG_RE = re.compile(r"^(\w+)\s*\[\s*(\d+)\s*\]$")
_BARE_ARG_RE = re.compile(r"^(\w+)$")


@dataclass
class ParsedStatement:
    """A single top-level, semicolon-terminated QASM statement."""

    kind: str  # "gate" | "measure" | "reset" | "barrier"
    name: str
    params: str
    qubit_args: list[str]
    clbit_args: list[str] = field(default_factory=list)
    is_classical_control: bool = False


@dataclass
class ParsedProgram:
    qreg_sizes: dict[str, int]
    creg_sizes: dict[str, int]
    statements: list[ParsedStatement]


def strip_comments(text: str) -> str:
    """Remove ``//`` line comments and ``/* */`` block comments."""

    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", " ", text)
    return text


def split_top_level_statements(text: str) -> list[str]:
    """Split QASM source into top-level, semicolon-terminated statements.

    Gate/opaque definition blocks (``gate name(...) qubits { ... }``) are
    skipped entirely -- their bodies are definitions, not usages, so they
    must not be counted as circuit operations.
    """

    statements: list[str] = []
    buffer: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if depth == 0:
            if ch == "{":
                # Buffer so far was a "gate ... (...) qubits" header; discard it
                # and skip the whole block body.
                buffer = []
                depth = 1
            elif ch == ";":
                stmt = "".join(buffer).strip()
                if stmt:
                    statements.append(stmt)
                buffer = []
            else:
                buffer.append(ch)
        else:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
        i += 1
    trailing = "".join(buffer).strip()
    if trailing:
        statements.append(trailing)
    return statements


def _split_args(arg_text: str) -> list[str]:
    return [a.strip() for a in arg_text.split(",") if a.strip()]


def _extract_name_params_args(stmt: str) -> tuple[str, str, str]:
    """Split ``name(params) arg1, arg2`` into (name, params, arg_text)."""

    stmt = stmt.strip()
    if "(" in stmt:
        name_part, rest = stmt.split("(", 1)
        if ")" not in rest:
            # Malformed; treat whole thing as name with no params/args.
            return name_part.strip(), "", ""
        params, arg_text = rest.split(")", 1)
        return name_part.strip(), params.strip(), arg_text.strip()
    parts = stmt.split(None, 1)
    name = parts[0] if parts else stmt
    arg_text = parts[1] if len(parts) > 1 else ""
    return name.strip(), "", arg_text.strip()


def parse_program(text: str) -> ParsedProgram:
    """Parse QASM source into register sizes and a flat statement list."""

    cleaned = strip_comments(text)
    raw_statements = split_top_level_statements(cleaned)

    qreg_sizes: dict[str, int] = {}
    creg_sizes: dict[str, int] = {}
    statements: list[ParsedStatement] = []

    for raw in raw_statements:
        stmt = " ".join(raw.split())  # collapse whitespace/newlines
        lowered = stmt.lower()

        if lowered.startswith("openqasm"):
            continue
        if lowered.startswith("include"):
            continue

        m = _QREG_RE.match(stmt)
        if m:
            qreg_sizes[m.group(1)] = int(m.group(2))
            continue

        m = _CREG_RE.match(stmt)
        if m:
            creg_sizes[m.group(1)] = int(m.group(2))
            continue

        if lowered.startswith("opaque"):
            continue

        is_classical_control = False
        m = _IF_RE.match(stmt)
        if m:
            is_classical_control = True
            stmt = m.group(2).strip()
            lowered = stmt.lower()
            if not stmt:
                continue

        if lowered.startswith("barrier"):
            _, _, arg_text = _extract_name_params_args(stmt)
            statements.append(
                ParsedStatement(
                    kind="barrier",
                    name="barrier",
                    params="",
                    qubit_args=_split_args(arg_text),
                    is_classical_control=is_classical_control,
                )
            )
            continue

        if lowered.startswith("reset"):
            _, _, arg_text = _extract_name_params_args(stmt)
            statements.append(
                ParsedStatement(
                    kind="reset",
                    name="reset",
                    params="",
                    qubit_args=_split_args(arg_text),
                    is_classical_control=is_classical_control,
                )
            )
            continue

        if lowered.startswith("measure"):
            mm = _MEASURE_RE.match(stmt)
            if mm:
                q_args = _split_args(mm.group(1))
                c_args = _split_args(mm.group(2))
            else:
                q_args, c_args = [], []
            statements.append(
                ParsedStatement(
                    kind="measure",
                    name="measure",
                    params="",
                    qubit_args=q_args,
                    clbit_args=c_args,
                    is_classical_control=is_classical_control,
                )
            )
            continue

        # Otherwise: a gate call, e.g. "cx q[0], q[1]" or "u3(0.1,0.2,0.3) q[0]".
        name, params, arg_text = _extract_name_params_args(stmt)
        if not name:
            continue
        statements.append(
            ParsedStatement(
                kind="gate",
                name=name,
                params=params,
                qubit_args=_split_args(arg_text),
                is_classical_control=is_classical_control,
            )
        )

    return ParsedProgram(
        qreg_sizes=qreg_sizes, creg_sizes=creg_sizes, statements=statements
    )


def resolve_register_arg(
    arg: str, reg_sizes: dict[str, int]
) -> tuple[str, list[int]]:
    """Resolve a single argument token to (register_name, indices).

    A bare register name resolves to *all* indices in that register
    (broadcast); an indexed reference resolves to a single index.
    Unknown/undeclared registers resolve to an empty index list.
    """

    m = _INDEXED_ARG_RE.match(arg)
    if m:
        reg = m.group(1)
        return reg, [int(m.group(2))]
    m = _BARE_ARG_RE.match(arg)
    if m:
        reg = m.group(1)
        size = reg_sizes.get(reg, 0)
        return reg, list(range(size))
    return arg, []


def expand_qubit_refs(
    args: list[str], qreg_sizes: dict[str, int]
) -> list[tuple[str, int]]:
    """Expand a statement's argument list into concrete (reg, index) refs,
    approximating OpenQASM broadcast semantics: if any argument is a bare
    (whole) register, the statement is treated as N element-wise calls
    where N is the largest broadcast register size seen.
    """

    resolved = [resolve_register_arg(a, qreg_sizes) for a in args]
    broadcast_lengths = [
        len(indices)
        for arg, (reg, indices) in zip(args, resolved)
        if _BARE_ARG_RE.match(arg) and reg in qreg_sizes
    ]
    n = max(broadcast_lengths) if broadcast_lengths else 1

    refs: list[tuple[str, int]] = []
    for i in range(n):
        for arg, (reg, indices) in zip(args, resolved):
            if not indices:
                continue
            if _BARE_ARG_RE.match(arg) and reg in qreg_sizes:
                idx = indices[i] if i < len(indices) else indices[-1]
            else:
                idx = indices[0]
            ref = (reg, idx)
            if ref not in refs:
                refs.append(ref)
    return refs

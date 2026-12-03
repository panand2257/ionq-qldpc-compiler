"""Discover and select circuits from a cloned QASMBench tree."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from qasmbench_tools.fetch import FetchError, get_commit_hash


def find_qasm_files(root: Path) -> list[Path]:
    """Recursively find all ``.qasm`` files under ``root``."""

    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"QASMBench root does not exist: {root}")
    return sorted(root.rglob("*.qasm"))


def build_stem_index(qasm_files: list[Path]) -> dict[str, list[Path]]:
    """Map filename stem (no extension) -> list of candidate paths."""

    index: dict[str, list[Path]] = {}
    for path in qasm_files:
        index.setdefault(path.stem, []).append(path)
    return index


@dataclass
class SelectionResult:
    selected: dict[str, Path] = field(default_factory=dict)
    copied_to: dict[str, Path] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    ambiguous: dict[str, list[Path]] = field(default_factory=dict)
    qasmbench_commit: str | None = None


def select_circuits(
    qasmbench_root: Path,
    circuit_names: list[str],
    output_dir: Path,
    overwrite: bool = False,
) -> SelectionResult:
    """Locate each requested circuit by filename stem, copy it into
    ``output_dir``, and record the outcome.

    - Exactly one match: copied, recorded as selected.
    - Multiple matches: the shortest path is chosen and copied, but the
      circuit is also recorded under ``ambiguous`` with all candidates.
    - No match: recorded under ``missing``.
    """

    qasmbench_root = Path(qasmbench_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    qasm_files = find_qasm_files(qasmbench_root)
    stem_index = build_stem_index(qasm_files)

    result = SelectionResult()

    try:
        result.qasmbench_commit = get_commit_hash(qasmbench_root)
    except FetchError:
        result.qasmbench_commit = None

    for name in circuit_names:
        candidates = stem_index.get(name, [])
        if not candidates:
            result.missing.append(name)
            continue

        if len(candidates) > 1:
            chosen = min(candidates, key=lambda p: len(str(p)))
            result.ambiguous[name] = candidates
        else:
            chosen = candidates[0]

        result.selected[name] = chosen

        dest = output_dir / chosen.name
        if dest.exists() and not overwrite:
            result.copied_to[name] = dest
            continue
        shutil.copy2(chosen, dest)
        result.copied_to[name] = dest

    return result

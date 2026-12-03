#!/usr/bin/env python3
"""Clone QASMBench, then select and copy the medium-size benchmark circuits.

Mirrors fetch_qasmbench_small_size.py. Selection is scoped to QASMBench's
``medium/`` subfolder specifically (not the whole repo tree) because one
circuit name -- ``sat_n11`` -- genuinely exists as two different circuits
in both the ``small/`` and ``medium/`` tiers; searching the whole tree
would let stem-based ambiguity resolution silently pick the small one
(shorter path wins ties). See manifest.py's module docstring.

Usage:

    python scripts/fetch_qasmbench_medium_size.py \\
        --output-dir benchmarks/qasmbench/medium-size \\
        --raw-dir benchmarks/qasmbench/raw \\
        --manifest-dir benchmarks/qasmbench/manifests \\
        --overwrite
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qasmbench_tools.discover import select_circuits  # noqa: E402
from qasmbench_tools.fetch import (  # noqa: E402
    DEFAULT_QASMBENCH_URL,
    FetchError,
    fetch_qasmbench,
    get_commit_hash,
)
from qasmbench_tools.manifest import (  # noqa: E402
    MEDIUM_SIZE_CIRCUITS,
    build_manifest_rows,
    write_manifest_csv,
    write_manifest_json,
    write_missing_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "qasmbench" / "medium-size",
        help="Where to copy the selected circuits.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "qasmbench" / "raw",
        help="Where QASMBench is (or will be) cloned.",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "qasmbench" / "manifests",
        help="Where to write manifest and missing-circuit reports.",
    )
    parser.add_argument(
        "--qasmbench-url",
        default=DEFAULT_QASMBENCH_URL,
        help="Git URL to clone QASMBench from.",
    )
    parser.add_argument(
        "--force-reclone",
        action="store_true",
        help="Delete and re-clone QASMBench even if already present.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite already-copied circuit files in the output dir.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        qasmbench_root = fetch_qasmbench(
            args.raw_dir, force=args.force_reclone, qasmbench_url=args.qasmbench_url
        )
        commit_hash = get_commit_hash(qasmbench_root)
    except FetchError as exc:
        print(f"ERROR: failed to fetch QASMBench: {exc}", file=sys.stderr)
        return 1

    print(f"QASMBench root: {qasmbench_root}")
    print(f"QASMBench commit: {commit_hash}")

    medium_root = qasmbench_root / "medium"
    if not medium_root.exists():
        print(f"ERROR: expected medium-tier folder not found: {medium_root}", file=sys.stderr)
        return 1

    result = select_circuits(
        qasmbench_root=medium_root,
        circuit_names=MEDIUM_SIZE_CIRCUITS,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    # select_circuits() reads the commit hash from the passed root; medium_root
    # is a subdirectory without its own .git, so restore it from the top-level
    # clone (already fetched above) for the manifest.
    result.qasmbench_commit = commit_hash

    rows = build_manifest_rows(MEDIUM_SIZE_CIRCUITS, result)
    write_manifest_csv(rows, args.manifest_dir / "medium_size_manifest.csv")
    write_manifest_json(rows, args.manifest_dir / "medium_size_manifest.json")
    write_missing_json(result.missing, args.manifest_dir / "missing_medium_size.json")

    print()
    print(f"Selected: {len(result.selected)}/{len(MEDIUM_SIZE_CIRCUITS)}")
    print(f"Missing:  {len(result.missing)}")
    if result.missing:
        for name in result.missing:
            print(f"  MISSING: {name}")
    print(f"Ambiguous: {len(result.ambiguous)}")
    for name, candidates in result.ambiguous.items():
        print(f"  AMBIGUOUS: {name} -> chose shortest of {len(candidates)} candidates:")
        for c in candidates:
            print(f"    - {c}")

    print()
    print(f"Copied circuits into: {args.output_dir}")
    print(f"Manifest written to:  {args.manifest_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

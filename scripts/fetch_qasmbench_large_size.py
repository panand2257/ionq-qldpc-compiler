#!/usr/bin/env python3
"""Clone QASMBench, then select and copy the large-size benchmark circuits.

Mirrors fetch_qasmbench_medium_size.py. Selection is scoped to QASMBench's
``large/`` subfolder specifically (not the whole repo tree), same rationale
as the medium-size fetcher (avoids stem-based cross-tier ambiguity).

3 of the 31 requested names don't match their QASMBench file stem exactly
(``QV_n32`` -> ``32.qasm``, ``knn_n129`` -> ``knn_129.qasm``, ``knn_n341``
-> ``knn_341.qasm``) -- verified by qreg size matching the requested "n"
suffix, not assumed (see manifest.LARGE_SIZE_STEM_OVERRIDES). These 3 are
fetched by their real stem and copied in under the requested name;
select_circuits() alone can't find them since it matches by exact stem.

Usage:

    python scripts/fetch_qasmbench_large_size.py \\
        --output-dir benchmarks/qasmbench/large-size \\
        --raw-dir benchmarks/qasmbench/raw \\
        --manifest-dir benchmarks/qasmbench/manifests \\
        --overwrite
"""

from __future__ import annotations

import argparse
import shutil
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
    LARGE_SIZE_CIRCUITS,
    LARGE_SIZE_STEM_OVERRIDES,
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
        default=REPO_ROOT / "benchmarks" / "qasmbench" / "large-size",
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

    large_root = qasmbench_root / "large"
    if not large_root.exists():
        print(f"ERROR: expected large-tier folder not found: {large_root}", file=sys.stderr)
        return 1

    stem_matched_names = [n for n in LARGE_SIZE_CIRCUITS if n not in LARGE_SIZE_STEM_OVERRIDES]

    result = select_circuits(
        qasmbench_root=large_root,
        circuit_names=stem_matched_names,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    result.qasmbench_commit = commit_hash

    # Handle the 3 stem-mismatched circuits explicitly: find each real file
    # under large_root (folder name == circuit_name, file stem == override),
    # copy it in under the requested circuit_name.
    for circuit_name, real_stem in LARGE_SIZE_STEM_OVERRIDES.items():
        candidates = sorted(large_root.glob(f"{circuit_name}/{real_stem}.qasm"))
        if not candidates:
            result.missing.append(circuit_name)
            continue
        source_path = candidates[0]
        dest = args.output_dir / f"{circuit_name}.qasm"
        if not dest.exists() or args.overwrite:
            shutil.copy2(source_path, dest)
        result.selected[circuit_name] = source_path
        result.copied_to[circuit_name] = dest

    rows = build_manifest_rows(LARGE_SIZE_CIRCUITS, result)
    write_manifest_csv(rows, args.manifest_dir / "large_size_manifest.csv")
    write_manifest_json(rows, args.manifest_dir / "large_size_manifest.json")
    write_missing_json(result.missing, args.manifest_dir / "missing_large_size.json")

    print()
    print(f"Selected: {len(result.selected)}/{len(LARGE_SIZE_CIRCUITS)}")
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

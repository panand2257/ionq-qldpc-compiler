"""
Stage 4 (grid-trans): re-lower the grid-trans Clifford+T circuits onto the
narrower PBC-compatible basis required by the external Cliff_to_PBC QLDPC
pipeline (`id, x, y, z, h, s, sdg, t, tdg, cx` -- no cy/cz/swap) and strip
barriers.

Reuses the existing, already-validated pbc_compatibility module unchanged --
that module is generic (it just takes a folder of already-Clifford+T circuits),
so nothing new had to be written for this stage. Cheap and fully deterministic:
no Solovay-Kitaev and no gridsynth involved, since the input is already
Clifford+T.

Purely additive: reads from benchmarks/qasmbench/clifford-t-gridtrans/ and
writes to benchmarks/qasmbench/clifford-t-pbc-gridtrans/. The SK-based
Stage 4 (scripts/make_pbc_compatible*.py) and its outputs
(benchmarks/qasmbench/clifford-t-pbc/) are untouched.

Usage:
    python -B scripts/make_pbc_compatible_grid_trans.py --tier small
    python -B scripts/make_pbc_compatible_grid_trans.py --tier all
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from qasmbench_tools.pbc_compatibility import make_circuit_pbc_compatible

TIERS = ["small", "medium", "large"]

# The mqt.bench Shor sweep isn't tier-structured like QASMBench, so it gets its
# own (input dir, output dir, summary prefix) triple rather than the
# {tier}-size convention.
SHOR_TARGET = (
    REPO_ROOT / "benchmarks" / "mqtbench" / "clifford-t-gridtrans",
    REPO_ROOT / "benchmarks" / "mqtbench" / "clifford-t-pbc-gridtrans",
    REPO_ROOT / "benchmarks" / "mqtbench" / "transpilation",
    "shor_gridtrans_pbc",
)

SUMMARY_COLUMNS = [
    "circuit_name",
    "status",
    "input_total_ops",
    "output_total_ops",
    "input_num_qubits",
    "output_num_qubits",
    "barriers_removed",
    "error",
]


def run_tier(tier: str) -> int:
    if tier == "shor":
        in_dir, out_dir, summary_dir, prefix = SHOR_TARGET
        hint = "python -B scripts/transpile_shor_to_grid_trans.py"
    else:
        in_dir = REPO_ROOT / "benchmarks" / "qasmbench" / "clifford-t-gridtrans" / f"{tier}-size"
        out_dir = REPO_ROOT / "benchmarks" / "qasmbench" / "clifford-t-pbc-gridtrans" / f"{tier}-size"
        summary_dir = REPO_ROOT / "benchmarks" / "qasmbench" / "transpilation"
        prefix = f"{tier}_size_gridtrans_pbc"
        hint = f"python -B scripts/transpile_to_grid_trans.py --tier {tier}"

    if not in_dir.exists():
        print(f"SKIP {tier}: input dir does not exist yet: {in_dir}")
        print(f"     (run: {hint})")
        return 0

    qasm_files = sorted(in_dir.glob("*.qasm"))
    if not qasm_files:
        print(f"SKIP {tier}: no .qasm files in {in_dir}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {tier} tier: {len(qasm_files)} circuits ===")
    print(f"{'circuit':<20s} {'status':>9s} {'in_ops':>9s} {'out_ops':>9s} {'barriers':>9s}", flush=True)

    records = []
    failures = {}
    for path in qasm_files:
        result = make_circuit_pbc_compatible(path, out_dir / path.name)
        rec = result.to_dict()
        records.append(rec)
        if result.status != "success":
            failures[rec.get("circuit_name", path.stem)] = rec.get("error", "")
        print(
            f"{rec.get('circuit_name', path.stem):<20s} {rec.get('status',''):>9s} "
            f"{rec.get('input_total_ops', ''):>9} {rec.get('output_total_ops', ''):>9} "
            f"{rec.get('barriers_removed', ''):>9}",
            flush=True,
        )

    csv_path = summary_dir / f"{prefix}_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)

    json_path = summary_dir / f"{prefix}_summary.json"
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    succeeded = sum(1 for r in records if r.get("status") == "success")
    print(f"\n{tier}: {succeeded}/{len(records)} succeeded")
    print(f"  circuits -> {out_dir}")
    print(f"  summary  -> {csv_path}")
    if failures:
        print(f"  !! {len(failures)} failure(s):")
        for name, err in failures.items():
            print(f"     - {name}: {err}")
    return len(failures)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", choices=[*TIERS, "shor", "all"], default="small")
    args = ap.parse_args()

    tiers = [*TIERS, "shor"] if args.tier == "all" else [args.tier]
    failures = sum(run_tier(t) for t in tiers)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

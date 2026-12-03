"""Stages 3+4 (FTCircuitBench): transpile the fetched raw circuits to Clifford+T
with grid_trans, then lower to the PBC-compatible basis.

Reuses grid_trans and pbc_compatibility unchanged -- both are generic over a
folder of circuits, so nothing new was needed for this corpus. Same delta as
the QASMBench tiers, so the whole benchmark set carries one error model.

Deliberately NOT tiered by qubit count. For these circuits width is not the
cost predictor: qsvt_bandedcirculant_6q is 6 qubits and ~68k T-gates, while
adder_n433 is 433 qubits and ~2.3k. Since the downstream M0 critical-path DP is
O(N_T^2), the summary buckets by T-count instead, using hhl_n7 (~15.9k T, known
to run end-to-end) as the reference unit.

Fidelity verification is capped the same way as the QASMBench driver; most of
this corpus is far past the statevector limit, so correctness there rests on
grid_trans's size-independent N*epsilon = delta bound.

Usage:
    python -B scripts/transpile_ftcircuitbench_to_grid_trans.py
    python -B scripts/transpile_ftcircuitbench_to_grid_trans.py --family qsvt
    python -B scripts/transpile_ftcircuitbench_to_grid_trans.py --no-stage4
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, state_fidelity

from qasmbench_tools.grid_trans import (
    DEFAULT_TOTAL_ERROR_BUDGET,
    transpile_qasm_file_to_grid_trans,
    worst_case_fidelity_floor,
)
from qasmbench_tools.pbc_compatibility import make_circuit_pbc_compatible

FTCB = REPO_ROOT / "benchmarks" / "ftcircuitbench"
RAW_DIR = FTCB / "raw"
S3_DIR = FTCB / "clifford-t-gridtrans"
S4_DIR = FTCB / "clifford-t-pbc-gridtrans"
SUMMARY_DIR = FTCB / "transpilation"

# Same caps as the QASMBench driver; verification is a cross-check on top of the
# mathematical guarantee, not a requirement.
STATEVECTOR_MAX_QUBITS = 14
STATEVECTOR_MAX_GATES = 200_000

# hhl_n7 in the QASMBench small tier: ran the full QLDPC pipeline end to end.
REFERENCE_NAME = "hhl_n7 (QASMBench)"
REFERENCE_T = 15_900

COLUMNS = [
    "family", "circuit_name", "status", "error", "qubits",
    "raw_gates", "took_direct_path",
    "num_approximate_angle_rotations", "num_exact_angle_rotations",
    "num_gridsynth_calls", "total_error_budget", "mode", "epsilon",
    "worst_case_guarantee", "worst_case_guarantee_is_vacuous",
    "guaranteed_fidelity_floor",
    "s3_total_gates", "s3_t_count", "s4_total_gates", "s4_status",
    "statevector_fidelity", "verification_note",
    "dp_work_n_t_squared", "dp_work_vs_reference",
    "transpile_time_s", "stage4_time_s",
]


def t_count(qc: QuantumCircuit) -> int:
    return sum(1 for i in qc.data if i.operation.name in ("t", "tdg"))


def strip(qc: QuantumCircuit) -> QuantumCircuit:
    out = QuantumCircuit(*qc.qregs)
    for i in qc.data:
        if i.operation.name not in ("measure", "barrier"):
            out.append(i.operation, i.qubits, i.clbits)
    return out


def run_family(family: str, delta: float, verify: bool, do_stage4: bool) -> list[dict]:
    in_dir = RAW_DIR / family
    if not in_dir.exists():
        print(f"SKIP {family}: not fetched yet ({in_dir})")
        print("     run: python -B scripts/fetch_ftcircuitbench.py")
        return []
    files = sorted(in_dir.glob("*.qasm"))
    if not files:
        print(f"SKIP {family}: no .qasm files")
        return []

    (S3_DIR / family).mkdir(parents=True, exist_ok=True)
    if do_stage4:
        (S4_DIR / family).mkdir(parents=True, exist_ok=True)

    print(f"\n=== {family}: {len(files)} circuits, delta={delta} ===")
    print(f"{'circuit':<38s}{'q':>5s}{'N_appr':>8s}{'T':>10s}{'gates':>10s}"
          f"{'sv_fid':>11s}{'s4':>5s}{'s':>7s}", flush=True)

    rows: list[dict] = []
    for path in files:
        row = {c: "" for c in COLUMNS}
        row.update(family=family, circuit_name=path.stem, status="failed")
        try:
            raw = QuantumCircuit.from_qasm_file(str(path))
            row["raw_gates"] = len(raw.data)
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"raw parse: {type(exc).__name__}: {exc}"
            rows.append(row)
            print(f"{path.stem:<38s}  PARSE FAILED: {row['error'][:50]}", flush=True)
            continue

        out_path = S3_DIR / family / path.name
        t0 = time.time()
        try:
            res = transpile_qasm_file_to_grid_trans(path, out_path,
                                                    total_error_budget=delta)
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["status"] = "rejected"
            rows.append(row)
            print(f"{path.stem:<38s}  REJECTED: {str(exc)[:60]}", flush=True)
            continue
        t_transpile = time.time() - t0

        qc3 = QuantumCircuit.from_qasm_file(str(out_path))
        n_t = t_count(qc3)
        floor = worst_case_fidelity_floor(res.worst_case_guarantee)

        sv = None
        note = ""
        if verify and qc3.num_qubits <= STATEVECTOR_MAX_QUBITS \
                and len(qc3.data) <= STATEVECTOR_MAX_GATES:
            try:
                a, b = strip(raw), strip(qc3)
                if a.num_qubits == b.num_qubits:
                    dim = 2 ** a.num_qubits
                    z = Statevector.from_int(0, dims=dim)
                    sv = state_fidelity(z.evolve(a), z.evolve(b))
                else:
                    note = f"qubit mismatch {a.num_qubits} vs {b.num_qubits}"
            except Exception as exc:  # noqa: BLE001
                note = f"verify error: {type(exc).__name__}"
        else:
            note = (f"statevector skipped (q={qc3.num_qubits}, "
                    f"gates={len(qc3.data):,})")

        s4_status, t_s4 = "", 0.0
        if do_stage4:
            t0 = time.time()
            r4 = make_circuit_pbc_compatible(out_path, S4_DIR / family / path.name)
            t_s4 = time.time() - t0
            s4_status = r4.status
            if r4.status == "success":
                row["s4_total_gates"] = r4.to_dict().get("output_total_ops", "")

        row.update(
            status="success",
            qubits=qc3.num_qubits,
            took_direct_path=res.took_direct_path,
            num_approximate_angle_rotations=res.num_approximate_angle_rotations,
            num_exact_angle_rotations=res.num_exact_angle_rotations,
            num_gridsynth_calls=res.num_gridsynth_calls,
            total_error_budget=res.total_error_budget,
            mode=res.mode,
            epsilon=f"{res.epsilon:.10g}" if res.epsilon else "",
            worst_case_guarantee=res.worst_case_guarantee,
            worst_case_guarantee_is_vacuous=res.worst_case_guarantee_is_vacuous,
            guaranteed_fidelity_floor=f"{floor:.6f}",
            s3_total_gates=len(qc3.data),
            s3_t_count=n_t,
            s4_status=s4_status,
            statevector_fidelity=f"{sv:.10f}" if sv is not None else "",
            verification_note=note,
            dp_work_n_t_squared=f"{n_t**2:.4e}",
            dp_work_vs_reference=f"{(n_t / REFERENCE_T) ** 2:.2f}",
            transpile_time_s=f"{t_transpile:.2f}",
            stage4_time_s=f"{t_s4:.2f}",
        )
        rows.append(row)
        print(f"{path.stem:<38s}{qc3.num_qubits:>5d}"
              f"{res.num_approximate_angle_rotations:>8,d}{n_t:>10,d}"
              f"{len(qc3.data):>10,d}"
              f"{(f'{sv:.7f}' if sv is not None else '-'):>11s}"
              f"{(s4_status[:4] if s4_status else '-'):>5s}"
              f"{t_transpile:>7.1f}", flush=True)

        if res.worst_case_guarantee_is_vacuous:
            print(f"   !! {path.stem}: VACUOUS guarantee", flush=True)
        if sv is not None and sv < floor - 1e-6:
            print(f"   !! {path.stem}: fidelity {sv:.8f} below floor {floor:.6f}"
                  f" -- mathematically impossible, indicates a bug", flush=True)
    return rows


def report_buckets(rows: list[dict]) -> None:
    ok = [r for r in rows if r["status"] == "success"]
    if not ok:
        return
    ok.sort(key=lambda r: int(r["s3_t_count"]))
    print("\n" + "=" * 78)
    print(f"T-COUNT BUCKETS  (M0 DP is O(N_T^2); reference {REFERENCE_NAME} "
          f"= {REFERENCE_T:,} T)")
    print("=" * 78)
    buckets = [("trivial        (< 0.1x reference work)", 0.0, 0.1),
               ("comfortable    (0.1 - 1x)", 0.1, 1.0),
               ("heavy          (1 - 10x)", 1.0, 10.0),
               ("very heavy     (10 - 100x)", 10.0, 100.0),
               ("likely infeasible (> 100x)", 100.0, float("inf"))]
    for label, lo, hi in buckets:
        sel = [r for r in ok if lo <= float(r["dp_work_vs_reference"]) < hi]
        if not sel:
            continue
        ts = [int(r["s3_t_count"]) for r in sel]
        print(f"\n  {label}   {len(sel)} circuits, T {min(ts):,}-{max(ts):,}")
        for r in sel:
            print(f"      {r['circuit_name']:<38s} q={int(r['qubits']):>4d}  "
                  f"T={int(r['s3_t_count']):>9,d}  "
                  f"work={float(r['dp_work_vs_reference']):>8.2f}x")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    families = sorted(p.name for p in RAW_DIR.iterdir() if p.is_dir()) \
        if RAW_DIR.exists() else []
    ap.add_argument("--family", choices=[*families, "all"], default="all")
    ap.add_argument("--delta", type=float, default=DEFAULT_TOTAL_ERROR_BUDGET)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--no-stage4", action="store_true")
    args = ap.parse_args()

    if not families:
        print("No raw circuits found. Run: python -B scripts/fetch_ftcircuitbench.py")
        return 1
    todo = families if args.family == "all" else [args.family]

    rows: list[dict] = []
    for fam in todo:
        rows += run_family(fam, args.delta, not args.no_verify, not args.no_stage4)

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_DIR / "ftcircuitbench_gridtrans_summary.csv", "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (SUMMARY_DIR / "ftcircuitbench_gridtrans_summary.json").write_text(
        json.dumps(rows, indent=2, default=str), encoding="utf-8")

    ok = [r for r in rows if r["status"] == "success"]
    rej = [r for r in rows if r["status"] == "rejected"]
    bad = [r for r in rows if r["status"] == "failed"]
    print("\n" + "=" * 78)
    print(f"{len(ok)}/{len(rows)} transpiled   {len(rej)} rejected   {len(bad)} failed")
    for r in rej:
        print(f"  rejected  {r['circuit_name']:<38s} {r['error'][:60]}")
    for r in bad:
        print(f"  FAILED    {r['circuit_name']:<38s} {r['error'][:60]}")
    if ok:
        print(f"\ntotal T-gates: {sum(int(r['s3_t_count']) for r in ok):,}")
        vac = sum(1 for r in ok if str(r['worst_case_guarantee_is_vacuous']).lower()
                  in ('true', '1'))
        print(f"vacuous guarantees: {vac}    "
              f"guaranteed floor: {ok[0]['guaranteed_fidelity_floor']}")
    report_buckets(rows)
    print(f"\nsummary -> {(SUMMARY_DIR / 'ftcircuitbench_gridtrans_summary.csv').relative_to(REPO_ROOT)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

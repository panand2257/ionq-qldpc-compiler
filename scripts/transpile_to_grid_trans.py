"""
Stage 3 (grid-trans): batch-transpile a QASMBench tier to Clifford+T using
gridsynth instead of Solovay-Kitaev, then characterize the outputs and write
summaries. Steps 8-10 of the grid-trans Stage 3 spec.

Purely additive. Does NOT modify, import from, or overwrite anything belonging
to the SK-based pipeline (transpile_clifford_t.py, benchmarks/qasmbench/
clifford-t/, {tier}_size_transpile_summary.*). Outputs live in parallel
directories/files so both pipelines can be compared directly.

Usage:
    python -B scripts/transpile_to_grid_trans.py --tier small
    python -B scripts/transpile_to_grid_trans.py --tier medium
    python -B scripts/transpile_to_grid_trans.py --tier large
    python -B scripts/transpile_to_grid_trans.py --tier all --delta 0.8

Outputs, per tier:
    benchmarks/qasmbench/clifford-t-gridtrans/{tier}-size/*.qasm
    benchmarks/qasmbench/transpilation/{tier}_size_gridtrans_summary.csv
    benchmarks/qasmbench/transpilation/{tier}_size_gridtrans_summary.json
    benchmarks/qasmbench/transpilation/{tier}_size_gridtrans_failures.json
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
from qiskit.quantum_info import Operator, Statevector, process_fidelity, state_fidelity

from qasmbench_tools.characterize import characterize_qasm_file
from qasmbench_tools.grid_trans import (
    DEFAULT_TOTAL_ERROR_BUDGET,
    transpile_qasm_file_to_grid_trans,
    worst_case_fidelity_floor,
)
from qasmbench_tools.manifest import (
    LARGE_SIZE_CIRCUITS,
    MEDIUM_SIZE_CIRCUITS,
    SMALL_SIZE_CIRCUITS,
)

TIERS = {
    "small": SMALL_SIZE_CIRCUITS,
    "medium": MEDIUM_SIZE_CIRCUITS,
    "large": LARGE_SIZE_CIRCUITS,
}

# Verification budgets. The mathematical guarantee is size-independent, so
# empirical verification is a cross-check, not a requirement -- these caps keep
# it from becoming intractable on the large tier (up to 433 qubits).
PROCESS_FIDELITY_MAX_QUBITS = 10  # full 2^n x 2^n unitary comparison
PROCESS_FIDELITY_MAX_GATES = 100_000
STATEVECTOR_MAX_QUBITS = 16
STATEVECTOR_MAX_GATES = 400_000

CSV_COLUMNS = [
    "circuit_name", "status", "error", "input_source",
    "qubits", "took_direct_path",
    "num_approximate_angle_rotations", "num_exact_angle_rotations",
    "num_gridsynth_calls", "used_gridsynth", "used_optimize_clifford_t",
    "total_error_budget", "mode", "epsilon",
    "worst_case_guarantee", "worst_case_guarantee_is_vacuous", "guaranteed_fidelity_floor",
    "output_total_gates", "output_t_count",
    "sk_total_gates", "sk_t_count", "t_count_reduction_pct",
    "output_directly_clifford_t_compatible",
    "process_fidelity", "process_infidelity",
    "statevector_fidelity", "statevector_infidelity",
    "verification_note",
    "transpile_time_s", "verify_time_s",
]


def t_count(circuit: QuantumCircuit) -> int:
    h = circuit.count_ops()
    return h.get("t", 0) + h.get("tdg", 0)


def resolve_input(tier: str, name: str) -> tuple[pathlib.Path, bool]:
    """Prefer a repaired circuit when one exists, matching what the SK pipeline
    transpiled. Currently only square_root_n18 (medium tier) has one: its 65
    resets were verified by statevector simulation to be no-ops on the |0...0>
    initial state and stripped by scripts/repair_square_root_n18.py, which is
    why the SK summary lists it as a success while the raw file is rejected.
    Using the same input keeps the two pipelines comparable."""
    repaired = REPO_ROOT / "benchmarks" / "qasmbench" / f"{tier}-size-repaired" / f"{name}.qasm"
    if repaired.exists():
        return repaired, True
    return REPO_ROOT / "benchmarks" / "qasmbench" / f"{tier}-size" / f"{name}.qasm", False


def run_tier(tier: str, delta: float, mode: str, verify: bool, seed: int) -> int:
    circuits = TIERS[tier]
    raw_dir = REPO_ROOT / "benchmarks" / "qasmbench" / f"{tier}-size"
    sk_dir = REPO_ROOT / "benchmarks" / "qasmbench" / "clifford-t" / f"{tier}-size"
    out_dir = REPO_ROOT / "benchmarks" / "qasmbench" / "clifford-t-gridtrans" / f"{tier}-size"
    summary_dir = REPO_ROOT / "benchmarks" / "qasmbench" / "transpilation"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {tier} tier ({len(circuits)} circuits), delta={delta}, mode={mode} ===")
    print(
        f"{'circuit':<20s} {'q':>4s} {'dir':>4s} {'N_appr':>7s} {'T_gt':>9s} {'T_sk':>9s} "
        f"{'T_reduc':>8s} {'proc_fid':>11s} {'sv_fid':>11s} {'t_s':>6s}",
        flush=True,
    )

    rows: list[dict] = []
    failures: dict[str, str] = {}
    problems: list[str] = []

    for name in circuits:
        in_path, used_repaired = resolve_input(tier, name)
        out_path = out_dir / f"{name}.qasm"
        row = {c: "" for c in CSV_COLUMNS}
        row["circuit_name"] = name
        row["input_source"] = "repaired" if used_repaired else "raw"

        if not in_path.exists():
            row["status"] = "missing_input"
            row["error"] = f"{in_path} not found"
            failures[name] = row["error"]
            rows.append(row)
            print(f"{name:<20s} MISSING INPUT", flush=True)
            continue

        try:
            t0 = time.time()
            result = transpile_qasm_file_to_grid_trans(
                in_path, out_path, total_error_budget=delta, seed_transpiler=seed, mode=mode
            )
            transpile_time = time.time() - t0
        except Exception as exc:  # noqa: BLE001
            row["status"] = "failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
            failures[name] = row["error"]
            rows.append(row)
            print(f"{name:<20s} SKIPPED: {row['error']}", flush=True)
            continue

        qc_gt = QuantumCircuit.from_qasm_file(str(out_path))
        gt_total, gt_t = len(qc_gt.data), t_count(qc_gt)

        sk_path = sk_dir / f"{name}.qasm"
        if sk_path.exists():
            qc_sk = QuantumCircuit.from_qasm_file(str(sk_path)).remove_final_measurements(inplace=False)
            sk_total, sk_t = len(qc_sk.data), t_count(qc_sk)
            reduction = (1 - gt_t / sk_t) if sk_t else None
        else:
            sk_total = sk_t = reduction = None

        # Step 9: characterize the output circuit (reuses the existing characterizer).
        out_chars = characterize_qasm_file(out_path)

        floor = worst_case_fidelity_floor(result.worst_case_guarantee)

        proc_fid = sv_fid = None
        verify_note = ""
        verify_time = 0.0
        if verify:
            t0 = time.time()
            qc_raw = QuantumCircuit.from_qasm_file(str(in_path)).remove_final_measurements(inplace=False)
            n_q = qc_gt.num_qubits
            try:
                if n_q <= STATEVECTOR_MAX_QUBITS and gt_total <= STATEVECTOR_MAX_GATES:
                    sv_fid = state_fidelity(
                        Statevector.from_instruction(qc_raw), Statevector.from_instruction(qc_gt)
                    )
                else:
                    verify_note = f"statevector skipped (q={n_q}, gates={gt_total:,})"
                if n_q <= PROCESS_FIDELITY_MAX_QUBITS and gt_total <= PROCESS_FIDELITY_MAX_GATES:
                    proc_fid = process_fidelity(Operator(qc_raw), Operator(qc_gt))
                else:
                    note = f"process_fidelity skipped (q={n_q}, gates={gt_total:,})"
                    verify_note = f"{verify_note}; {note}" if verify_note else note
            except Exception as exc:  # noqa: BLE001
                verify_note = f"verification error: {type(exc).__name__}: {exc}"
            verify_time = time.time() - t0
        else:
            verify_note = "verification disabled"

        row.update({
            "status": "success",
            "error": "",
            "qubits": qc_gt.num_qubits,
            "took_direct_path": result.took_direct_path,
            "num_approximate_angle_rotations": result.num_approximate_angle_rotations,
            "num_exact_angle_rotations": result.num_exact_angle_rotations,
            "num_gridsynth_calls": result.num_gridsynth_calls,
            "used_gridsynth": result.used_gridsynth,
            "used_optimize_clifford_t": result.used_optimize_clifford_t,
            "total_error_budget": result.total_error_budget,
            "mode": result.mode,
            "epsilon": f"{result.epsilon:.6e}",
            "worst_case_guarantee": f"{result.worst_case_guarantee:.6e}",
            "worst_case_guarantee_is_vacuous": result.worst_case_guarantee_is_vacuous,
            "guaranteed_fidelity_floor": f"{floor:.6f}",
            "output_total_gates": gt_total,
            "output_t_count": gt_t,
            "sk_total_gates": sk_total if sk_total is not None else "",
            "sk_t_count": sk_t if sk_t is not None else "",
            "t_count_reduction_pct": f"{reduction*100:.1f}" if reduction is not None else "",
            "output_directly_clifford_t_compatible": out_chars.directly_clifford_t_compatible_raw,
            "process_fidelity": f"{proc_fid:.10f}" if proc_fid is not None else "",
            "process_infidelity": f"{1-proc_fid:.3e}" if proc_fid is not None else "",
            "statevector_fidelity": f"{sv_fid:.10f}" if sv_fid is not None else "",
            "statevector_infidelity": f"{1-sv_fid:.3e}" if sv_fid is not None else "",
            "verification_note": verify_note,
            "transpile_time_s": f"{transpile_time:.3f}",
            "verify_time_s": f"{verify_time:.3f}",
        })
        rows.append(row)

        # --- Built-in safety checks (flag loudly, don't just log). ---
        if result.worst_case_guarantee_is_vacuous:
            problems.append(
                f"{name}: worst_case_guarantee is VACUOUS "
                f"({result.worst_case_guarantee:.3e} >= 2) -- guarantee proves nothing."
            )
        for label, fid in (("process", proc_fid), ("statevector", sv_fid)):
            if fid is not None and fid < floor - 1e-6:
                problems.append(
                    f"{name}: measured {label} fidelity {fid:.6f} is BELOW the guaranteed "
                    f"floor {floor:.6f} -- mathematically impossible, indicates a bug."
                )
        if not out_chars.directly_clifford_t_compatible_raw:
            problems.append(
                f"{name}: output is NOT directly Clifford+T compatible "
                f"(histogram: {dict(qc_gt.count_ops())})."
            )

        print(
            f"{name:<20s} {qc_gt.num_qubits:>4d} "
            f"{('yes' if result.took_direct_path else 'no'):>4s} "
            f"{result.num_approximate_angle_rotations:>7,d} {gt_t:>9,d} "
            f"{(f'{sk_t:,}' if sk_t is not None else 'n/a'):>9s} "
            f"{(f'{reduction*100:.1f}%' if reduction is not None else 'n/a'):>8s} "
            f"{(f'{proc_fid:.8f}' if proc_fid is not None else '-'):>11s} "
            f"{(f'{sv_fid:.8f}' if sv_fid is not None else '-'):>11s} "
            f"{transpile_time:>6.2f}",
            flush=True,
        )

    csv_path = summary_dir / f"{tier}_size_gridtrans_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    json_path = summary_dir / f"{tier}_size_gridtrans_summary.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    fail_path = summary_dir / f"{tier}_size_gridtrans_failures.json"
    fail_path.write_text(json.dumps(failures, indent=2), encoding="utf-8")

    ok = [r for r in rows if r["status"] == "success"]
    print(f"\n{tier}: {len(ok)}/{len(circuits)} succeeded")
    print(f"  {csv_path}")
    print(f"  {json_path}")
    print(f"  {fail_path}")
    if problems:
        print(f"\n  !! {len(problems)} PROBLEM(S) DETECTED:")
        for p in problems:
            print(f"     - {p}")
    else:
        print("  all safety checks passed (no vacuous guarantees, no floor violations, "
              "all outputs Clifford+T compatible)")
    return len(problems)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", choices=[*TIERS, "all"], default="small")
    ap.add_argument("--delta", type=float, default=DEFAULT_TOTAL_ERROR_BUDGET,
                    help="total error budget (worst-case operator-norm bound)")
    ap.add_argument("--mode", choices=["worst_case", "typical"], default="worst_case")
    ap.add_argument("--seed-transpiler", type=int, default=42)
    ap.add_argument("--no-verify", dest="verify", action="store_false", default=True,
                    help="skip empirical fidelity verification (guarantee is still reported)")
    args = ap.parse_args()

    tiers = list(TIERS) if args.tier == "all" else [args.tier]
    total_problems = 0
    for tier in tiers:
        total_problems += run_tier(tier, args.delta, args.mode, args.verify, args.seed_transpiler)
    return 1 if total_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

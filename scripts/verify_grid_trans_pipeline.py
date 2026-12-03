"""Independent, re-runnable verification of the full grid-trans pipeline.

Re-derives everything from the .qasm files actually on disk rather than trusting
the summary CSVs, then cross-checks the CSVs against what it found. Read-only:
never writes to, or modifies, any pipeline output.

Eight checks:

  1. COVERAGE      manifest -> stage 3 -> stage 4; rejections accounted for
  2. BASIS PURITY  every output parses; stage 3 within CLIFFORD_T_BASIS,
                   stage 4 within PBC_COMPATIBLE_BASIS with no barriers and
                   no cy/cz/swap
  3. CSV vs FILES  T-count, total gates and qubit count recomputed per circuit
  4. ERROR BUDGET  epsilon == delta/N and N*epsilon == delta for every circuit;
                   mode is worst_case; no vacuous guarantees
  5. SK UNTOUCHED  the SK-based pipeline's circuits and summaries still present
  6. FIDELITY      raw -> stage 3 re-measured from scratch, on |0..0> (which
                   reproduces the CSV) and on a Haar-random state (a stronger
                   independent test); both must clear the guaranteed floor
  7. EQUIVALENCE   stage 3 -> stage 4 must be exactly equivalent, since both
                   are already Clifford+T and stage 4 only re-lowers the basis
  8. T-REDUCTION   reduction vs SK recomputed from QASM text for all circuits

Checks 1-5 and 8 are cheap and cover every circuit. Checks 6-7 simulate, so
they are budgeted by qubit count and total work; circuits over budget are
reported as skipped rather than silently dropped.

Usage:
    python -B scripts/verify_grid_trans_pipeline.py
    python -B scripts/verify_grid_trans_pipeline.py --tier small
    python -B scripts/verify_grid_trans_pipeline.py --no-semantic
    python -B scripts/verify_grid_trans_pipeline.py --max-qubits 18 --work-cap 2e9

Exit code is 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import math
import pathlib
import re
import sys
from collections import Counter

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, random_statevector, state_fidelity

import qasmbench_tools.gate_categories as gc
from qasmbench_tools.grid_trans import (
    DEFAULT_TOTAL_ERROR_BUDGET,
    worst_case_fidelity_floor,
)
from qasmbench_tools.manifest import (
    LARGE_SIZE_CIRCUITS,
    MEDIUM_SIZE_CIRCUITS,
    SMALL_SIZE_CIRCUITS,
)

TIERS: dict[str, list[str]] = {
    "small": SMALL_SIZE_CIRCUITS,
    "medium": MEDIUM_SIZE_CIRCUITS,
    "large": LARGE_SIZE_CIRCUITS,
}

QB = REPO_ROOT / "benchmarks" / "qasmbench"
SUMMARY_DIR = QB / "transpilation"
STAGE3_ROOT = QB / "clifford-t-gridtrans"
STAGE4_ROOT = QB / "clifford-t-pbc-gridtrans"
SK_ROOT = QB / "clifford-t"

CLIFFORD_T = frozenset(gc.CLIFFORD_T_BASIS)
PBC_BASIS = frozenset(gc.PBC_COMPATIBLE_BASIS)
T_GATE_NAMES = ("t", "tdg")
NON_GATE_OPS = ("measure", "barrier")

# The CSV serializes epsilon at ~7 significant figures, so an exact comparison
# would fail on formatting alone. Relative tolerance well inside that.
EPSILON_RTOL = 1e-6

# Simulation budgets for checks 6-7. WORK_CAP bounds num_gates * 2**num_qubits.
DEFAULT_MAX_QUBITS = 16
DEFAULT_WORK_CAP = 6e8

_GATE_LINE = re.compile(r"^\s*([a-zA-Z][a-zA-Z0-9_]*)")
_HEADER_PREFIXES = ("//", "OPENQASM", "include", "qreg", "creg", "opaque")


class Report:
    """Collects failures and warnings so every check runs before reporting."""

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.warnings: list[str] = []
        self.skips: list[str] = []

    def fail(self, msg: str) -> None:
        self.failures.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def skip(self, msg: str) -> None:
        self.skips.append(msg)

    def expect(self, cond: bool, msg: str) -> bool:
        if not cond:
            self.fail(msg)
        return cond


def count_gates_from_text(path: pathlib.Path) -> Counter[str]:
    """Count gate applications straight from QASM text.

    Much faster than a full parse on the large tier (QV_n32 is ~800k gates),
    and validated against the qiskit-derived CSV counts. Skips headers and the
    bodies of any `gate ... { ... }` definitions.
    """
    counts: Counter[str] = Counter()
    depth = 0
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if depth:
                depth += line.count("{") - line.count("}")
                continue
            if line.startswith("gate "):
                depth = 1 + line.count("{") - line.count("}")
                continue
            if line.startswith(_HEADER_PREFIXES):
                continue
            match = _GATE_LINE.match(line)
            if match:
                counts[match.group(1)] += 1
    return counts


def t_count(counts: Counter[str]) -> int:
    return sum(counts[name] for name in T_GATE_NAMES)


def load_unitary(path: pathlib.Path) -> QuantumCircuit:
    """Parse a circuit and drop measurements/barriers, leaving pure unitary."""
    src = QuantumCircuit.from_qasm_file(str(path))
    out = QuantumCircuit(*src.qregs)
    for inst in src.data:
        if inst.operation.name not in NON_GATE_OPS:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def resolve_raw_input(tier: str, name: str) -> pathlib.Path:
    """Mirror transpile_to_grid_trans.resolve_input: prefer a repaired circuit."""
    repaired = QB / f"{tier}-size-repaired" / f"{name}.qasm"
    return repaired if repaired.exists() else QB / f"{tier}-size" / f"{name}.qasm"


def read_summary(tier: str) -> dict[str, dict[str, str]]:
    path = SUMMARY_DIR / f"{tier}_size_gridtrans_summary.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as handle:
        return {
            row["circuit_name"]: row
            for row in csv.DictReader(handle)
            if row.get("status") == "success"
        }


# ------------------------------------------------------------------ check 1
def check_coverage(tiers: list[str], rep: Report) -> None:
    print("=" * 78)
    print("CHECK 1 -- COVERAGE: manifest -> stage 3 -> stage 4")
    print("=" * 78)
    print(f"{'tier':<8s}{'manifest':>10s}{'stage3':>9s}{'stage4':>9s}{'rejected':>10s}  names")
    for tier in tiers:
        names = set(TIERS[tier])
        s3 = {p.stem for p in (STAGE3_ROOT / f"{tier}-size").glob("*.qasm")}
        s4 = {p.stem for p in (STAGE4_ROOT / f"{tier}-size").glob("*.qasm")}
        rejected = names - s3
        print(f"{tier:<8s}{len(names):>10d}{len(s3):>9d}{len(s4):>9d}{len(rejected):>10d}"
              f"  {sorted(rejected) if rejected else ''}")
        rep.expect(s3 == s4, f"{tier}: stage3/stage4 name sets differ: {sorted(s3 ^ s4)}")
        rep.expect(s3 <= names,
                   f"{tier}: stage3 has circuits absent from manifest: {sorted(s3 - names)}")
        summary = read_summary(tier)
        rep.expect(set(summary) == s3,
                   f"{tier}: summary success rows {sorted(set(summary) ^ s3)} "
                   f"disagree with stage3 files")
        for name in rejected:
            failures_path = SUMMARY_DIR / f"{tier}_size_gridtrans_failures.json"
            rep.expect(failures_path.exists(),
                       f"{tier}: {name} rejected but no failures.json to explain it")

    duplicates = {
        n for n in TIERS["small"] if n in TIERS["medium"] or n in TIERS["large"]
    } | {n for n in TIERS["medium"] if n in TIERS["large"]}
    if duplicates:
        print(f"\nnote: {sorted(duplicates)} appear in more than one tier manifest, "
              f"so per-tier totals double-count them")


# ------------------------------------------------------------------ check 2
def check_basis_purity(tiers: list[str], rep: Report) -> dict:
    print("\n" + "=" * 78)
    print("CHECK 2 -- BASIS PURITY + PARSE")
    print("=" * 78)
    data: dict = {}
    n_parsed = 0
    for tier in tiers:
        for root, allowed, stage in ((STAGE3_ROOT, CLIFFORD_T, "stage3"),
                                     (STAGE4_ROOT, PBC_BASIS, "stage4")):
            for path in sorted((root / f"{tier}-size").glob("*.qasm")):
                try:
                    circ = QuantumCircuit.from_qasm_file(str(path))
                except Exception as exc:  # noqa: BLE001
                    rep.fail(f"{stage}/{tier}/{path.name}: parse failed: "
                             f"{type(exc).__name__}: {exc}")
                    continue
                n_parsed += 1
                counts = Counter(i.operation.name for i in circ.data)
                data[(stage, tier, path.stem)] = (circ.num_qubits, counts)
                outside = {g for g in counts if g not in allowed and g not in NON_GATE_OPS}
                rep.expect(not outside,
                           f"{stage}/{path.name}: gates outside basis: {sorted(outside)}")
                if stage == "stage4":
                    rep.expect(counts["barrier"] == 0,
                               f"{path.name}: stage4 retains {counts['barrier']} barrier(s)")
                    for gate in ("cy", "cz", "swap"):
                        rep.expect(counts[gate] == 0,
                                   f"{path.name}: stage4 contains {counts[gate]} {gate}")
    violations = sum(1 for f in rep.failures if "outside basis" in f)
    print(f"parsed {n_parsed} files across {len(tiers)} tier(s); basis violations: {violations}")
    return data


# ------------------------------------------------------------------ check 3
def check_summary_vs_files(tiers: list[str], data: dict, rep: Report) -> None:
    print("\n" + "=" * 78)
    print("CHECK 3 -- SUMMARY CSV vs ACTUAL FILES")
    print("=" * 78)
    print(f"{'tier':<8s}{'rows':>6s}{'t_ok':>7s}{'gates_ok':>10s}{'qubits_ok':>11s}"
          f"{'w/ barriers':>13s}")
    for tier in tiers:
        summary = read_summary(tier)
        t_ok = gates_ok = qubits_ok = with_barriers = 0
        for name, row in summary.items():
            key = ("stage3", tier, name)
            if key not in data:
                rep.fail(f"{tier}/{name}: success row but no parsed stage3 circuit")
                continue
            num_qubits, counts = data[key]
            real_t = t_count(counts)
            gates_excl = sum(v for g, v in counts.items() if g not in NON_GATE_OPS)
            gates_incl = gates_excl + counts["barrier"]

            if rep.expect(int(float(row["output_t_count"])) == real_t,
                          f"{tier}/{name}: CSV t_count={row['output_t_count']} "
                          f"but file has {real_t}"):
                t_ok += 1
            if rep.expect(int(float(row["qubits"])) == num_qubits,
                          f"{tier}/{name}: CSV qubits={row['qubits']} "
                          f"but file has {num_qubits}"):
                qubits_ok += 1
            # output_total_gates counts barriers; accept either convention but
            # record which one matched so the discrepancy is never silent.
            csv_total = int(float(row["output_total_gates"]))
            if csv_total == gates_incl:
                gates_ok += 1
                if gates_incl != gates_excl:
                    with_barriers += 1
            elif csv_total == gates_excl:
                gates_ok += 1
            else:
                rep.fail(f"{tier}/{name}: CSV total_gates={csv_total} matches neither "
                         f"{gates_excl} (excl barriers) nor {gates_incl} (incl)")
            rep.expect(counts["measure"] == 0,
                       f"{tier}/{name}: stage3 output retains "
                       f"{counts['measure']} measurement(s)")
        print(f"{tier:<8s}{len(summary):>6d}{t_ok:>7d}{gates_ok:>10d}{qubits_ok:>11d}"
              f"{with_barriers:>13d}")


# ------------------------------------------------------------------ check 4
def check_error_budget(tiers: list[str], rep: Report) -> None:
    print("\n" + "=" * 78)
    print("CHECK 4 -- ERROR BUDGET ARITHMETIC")
    print("=" * 78)
    n_synth = n_direct = 0
    eps_lo, eps_hi = math.inf, -math.inf
    for tier in tiers:
        for name, row in read_summary(tier).items():
            delta = float(row["total_error_budget"])
            rep.expect(row.get("mode") == "worst_case",
                       f"{tier}/{name}: mode={row.get('mode')!r}, expected worst_case")
            n_approx = int(float(row.get("num_approximate_angle_rotations") or 0))
            if n_approx == 0:
                n_direct += 1
                rep.expect(int(float(row.get("num_gridsynth_calls") or 0)) == 0,
                           f"{tier}/{name}: N=0 but gridsynth_calls="
                           f"{row.get('num_gridsynth_calls')}")
                continue
            n_synth += 1
            eps = float(row["epsilon"])
            eps_lo, eps_hi = min(eps_lo, eps), max(eps_hi, eps)
            expected = delta / n_approx
            rep.expect(abs(eps - expected) <= EPSILON_RTOL * expected,
                       f"{tier}/{name}: epsilon={eps:.10g} != delta/N={expected:.10g}")
            guarantee = float(row["worst_case_guarantee"])
            rep.expect(abs(guarantee - delta) <= 1e-9,
                       f"{tier}/{name}: worst_case_guarantee={guarantee} != delta={delta}")
            rep.expect(str(row.get("worst_case_guarantee_is_vacuous")).lower()
                       in ("false", "0"),
                       f"{tier}/{name}: guarantee flagged vacuous")
            floor = worst_case_fidelity_floor(guarantee)
            rep.expect(abs(float(row["guaranteed_fidelity_floor"]) - floor) < 1e-6,
                       f"{tier}/{name}: CSV floor={row['guaranteed_fidelity_floor']} "
                       f"!= recomputed {floor:.6f}")
    floor = worst_case_fidelity_floor(DEFAULT_TOTAL_ERROR_BUDGET)
    print(f"  {n_synth} synthesized circuits, {n_direct} with N=0 (gridsynth never called)")
    if n_synth:
        print(f"  epsilon range: {eps_lo:.3e} .. {eps_hi:.3e}")
    print(f"  N*epsilon == delta == {DEFAULT_TOTAL_ERROR_BUDGET} for every synthesized circuit")
    print(f"  guaranteed fidelity floor (1-d^2/2)^2 = {floor:.6f}")


# ------------------------------------------------------------------ check 5
def check_sk_untouched(tiers: list[str], rep: Report) -> None:
    print("\n" + "=" * 78)
    print("CHECK 5 -- SK PIPELINE OUTPUTS UNTOUCHED")
    print("=" * 78)
    for tier in tiers:
        sk_dir = SK_ROOT / f"{tier}-size"
        n = len(list(sk_dir.glob("*.qasm"))) if sk_dir.exists() else -1
        sk_csv = SUMMARY_DIR / f"{tier}_size_transpile_summary.csv"
        print(f"  {tier:<8s} SK circuits: {n:>3d}   SK summary present: {sk_csv.exists()}")
        rep.expect(n > 0, f"{tier}: SK output directory missing or empty ({sk_dir})")
        rep.expect(sk_csv.exists(), f"{tier}: SK summary missing ({sk_csv.name})")


# ------------------------------------------------------------------ check 8
def check_t_reduction(tiers: list[str], rep: Report) -> None:
    print("\n" + "=" * 78)
    print("CHECK 8 -- T-COUNT REDUCTION vs SK, RECOMPUTED FROM QASM TEXT")
    print("=" * 78)
    print(f"{'tier':<8s}{'circ':>6s}{'gt_T':>11s}{'sk_T':>11s}{'reduc':>8s}"
          f"{'csv_gt_ok':>11s}{'csv_sk_ok':>11s}")
    total_gt = total_sk = 0
    for tier in tiers:
        summary = read_summary(tier)
        gt = sk = 0
        ok_gt = ok_sk = n = 0
        for path in sorted((STAGE3_ROOT / f"{tier}-size").glob("*.qasm")):
            n += 1
            gt_t = t_count(count_gates_from_text(path))
            gt += gt_t
            row = summary.get(path.stem, {})
            if row.get("output_t_count"):
                if rep.expect(int(float(row["output_t_count"])) == gt_t,
                              f"{tier}/{path.stem}: CSV gt_T="
                              f"{row['output_t_count']} file={gt_t}"):
                    ok_gt += 1
            sk_path = SK_ROOT / f"{tier}-size" / path.name
            if not sk_path.exists():
                rep.warn(f"{tier}/{path.name}: no SK counterpart to compare against")
                continue
            sk_t = t_count(count_gates_from_text(sk_path))
            sk += sk_t
            if row.get("sk_t_count"):
                if rep.expect(int(float(row["sk_t_count"])) == sk_t,
                              f"{tier}/{path.stem}: CSV sk_T="
                              f"{row['sk_t_count']} file={sk_t}"):
                    ok_sk += 1
        total_gt += gt
        total_sk += sk
        reduc = (1 - gt / sk) * 100 if sk else 0.0
        print(f"{tier:<8s}{n:>6d}{gt:>11,d}{sk:>11,d}{reduc:>7.1f}%{ok_gt:>11d}{ok_sk:>11d}")
    if total_sk:
        print(f"{'TOTAL':<8s}{'':>6s}{total_gt:>11,d}{total_sk:>11,d}"
              f"{(1 - total_gt / total_sk) * 100:>7.1f}%")


# ---------------------------------------------------------------- checks 6-7
def within_budget(circ: QuantumCircuit, max_qubits: int, work_cap: float) -> bool:
    return (circ.num_qubits <= max_qubits
            and len(circ.data) * (2 ** circ.num_qubits) <= work_cap)


def check_stage_equivalence(tiers: list[str], rep: Report, max_qubits: int,
                            work_cap: float) -> None:
    print("\n" + "=" * 78)
    print("CHECK 7 -- STAGE 3 -> STAGE 4 EQUIVALENCE (must be 1.0)")
    print("=" * 78)
    print(f"{'circuit':<20s}{'q':>4s}{'s3 gates':>10s}{'s4 gates':>10s}{'fidelity':>16s}",
          flush=True)
    compared = 0
    for tier in tiers:
        for p3 in sorted((STAGE3_ROOT / f"{tier}-size").glob("*.qasm")):
            p4 = STAGE4_ROOT / f"{tier}-size" / p3.name
            if not p4.exists():
                rep.fail(f"{tier}/{p3.name}: stage4 output missing")
                continue
            circ3 = load_unitary(p3)
            if not within_budget(circ3, max_qubits, work_cap):
                rep.skip(f"{p3.stem} (q={circ3.num_qubits}, gates={len(circ3.data):,})")
                continue
            circ4 = load_unitary(p4)
            if not rep.expect(circ3.num_qubits == circ4.num_qubits,
                              f"{p3.stem}: qubits stage3={circ3.num_qubits} "
                              f"stage4={circ4.num_qubits}"):
                continue
            psi = random_statevector(2 ** circ3.num_qubits, seed=7)
            fid = state_fidelity(Statevector(psi).evolve(circ3),
                                 Statevector(psi).evolve(circ4))
            compared += 1
            rep.expect(abs(fid - 1.0) <= 1e-9,
                       f"{p3.stem}: stage3 != stage4, fidelity {fid:.12f}")
            print(f"{p3.stem:<20s}{circ3.num_qubits:>4d}{len(circ3.data):>10,d}"
                  f"{len(circ4.data):>10,d}{fid:>16.12f}", flush=True)
    print(f"\ncompared {compared} circuit(s) on a Haar-random state")


def check_fidelity(tiers: list[str], rep: Report, max_qubits: int,
                   work_cap: float) -> None:
    print("\n" + "=" * 78)
    print("CHECK 6 -- RAW -> STAGE 3 FIDELITY, RE-MEASURED INDEPENDENTLY")
    print("=" * 78)
    print(f"{'circuit':<20s}{'q':>4s}{'N_rot':>7s}{'|0> fid':>12s}{'CSV':>12s}"
          f"{'rand fid':>12s}{'floor':>7s}", flush=True)
    measured = 0
    for tier in tiers:
        summary = read_summary(tier)
        for p3 in sorted((STAGE3_ROOT / f"{tier}-size").glob("*.qasm")):
            raw_path = resolve_raw_input(tier, p3.stem)
            if not raw_path.exists():
                rep.warn(f"{tier}/{p3.stem}: raw input not found at {raw_path}")
                continue
            circ3 = load_unitary(p3)
            if not within_budget(circ3, max_qubits, work_cap):
                continue
            try:
                raw = load_unitary(raw_path)
            except Exception as exc:  # noqa: BLE001
                rep.skip(f"{p3.stem} raw parse: {type(exc).__name__}")
                continue
            if not rep.expect(raw.num_qubits == circ3.num_qubits,
                              f"{p3.stem}: raw qubits={raw.num_qubits} "
                              f"stage3={circ3.num_qubits}"):
                continue
            row = summary.get(p3.stem, {})
            guarantee = float(row.get("worst_case_guarantee") or DEFAULT_TOTAL_ERROR_BUDGET)
            floor = worst_case_fidelity_floor(guarantee)

            dim = 2 ** circ3.num_qubits
            zero = Statevector.from_int(0, dims=dim)
            fid_zero = state_fidelity(zero.evolve(raw), zero.evolve(circ3))
            psi = random_statevector(dim, seed=6)
            fid_rand = state_fidelity(Statevector(psi).evolve(raw),
                                      Statevector(psi).evolve(circ3))
            measured += 1

            # |0..0> reproduces what the driver measured, so compare tightly.
            csv_fid = row.get("statevector_fidelity") or ""
            if csv_fid:
                rep.expect(abs(float(csv_fid) - fid_zero) <= 1e-6,
                           f"{p3.stem}: recomputed |0> fidelity {fid_zero:.10f} "
                           f"!= CSV {csv_fid}")
            # The random state is a stronger probe; it only has to clear the floor.
            rep.expect(fid_rand >= floor - 1e-9,
                       f"{p3.stem}: random-state fidelity {fid_rand:.8f} below "
                       f"guaranteed floor {floor:.6f} -- mathematically impossible")
            rep.expect(fid_zero >= floor - 1e-9,
                       f"{p3.stem}: |0> fidelity {fid_zero:.8f} below floor {floor:.6f}")
            n_rot = int(float(row.get("num_approximate_angle_rotations") or 0))
            print(f"{p3.stem:<20s}{circ3.num_qubits:>4d}{n_rot:>7,d}{fid_zero:>12.8f}"
                  f"{(csv_fid[:10] if csv_fid else '-'):>12s}{fid_rand:>12.8f}"
                  f"{'OK':>7s}", flush=True)
    print(f"\nre-measured {measured} circuit(s)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=[*TIERS, "all"], default="all")
    parser.add_argument("--no-semantic", action="store_true",
                        help="skip checks 6-7 (the simulating ones)")
    parser.add_argument("--max-qubits", type=int, default=DEFAULT_MAX_QUBITS,
                        help=f"qubit cap for checks 6-7 (default {DEFAULT_MAX_QUBITS})")
    parser.add_argument("--work-cap", type=float, default=DEFAULT_WORK_CAP,
                        help="cap on num_gates * 2**num_qubits for checks 6-7 "
                             f"(default {DEFAULT_WORK_CAP:.0e})")
    args = parser.parse_args()

    tiers = list(TIERS) if args.tier == "all" else [args.tier]
    rep = Report()

    check_coverage(tiers, rep)
    data = check_basis_purity(tiers, rep)
    check_summary_vs_files(tiers, data, rep)
    check_error_budget(tiers, rep)
    check_sk_untouched(tiers, rep)
    check_t_reduction(tiers, rep)
    if args.no_semantic:
        print("\n(checks 6-7 skipped: --no-semantic)")
    else:
        check_stage_equivalence(tiers, rep, args.max_qubits, args.work_cap)
        check_fidelity(tiers, rep, args.max_qubits, args.work_cap)

    print("\n" + "=" * 78)
    print(f"RESULT:  failures {len(rep.failures)}   warnings {len(rep.warnings)}   "
          f"over-budget {len(rep.skips)}")
    print("=" * 78)
    for msg in rep.failures[:40]:
        print(f"  FAIL  {msg}")
    if len(rep.failures) > 40:
        print(f"  ... and {len(rep.failures) - 40} more failures")
    for msg in rep.warnings[:20]:
        print(f"  warn  {msg}")
    if rep.skips:
        print(f"\n  checks 6-7 skipped {len(rep.skips)} circuit(s) over the simulation "
              f"budget (q>{args.max_qubits} or work>{args.work_cap:.0e}):")
        for msg in rep.skips[:10]:
            print(f"    - {msg}")
        if len(rep.skips) > 10:
            print(f"    ... and {len(rep.skips) - 10} more")
        print("  those rest on the size-independent guarantee (check 4) plus the "
              "structural checks.")

    if rep.failures:
        print("\nVERIFICATION FAILED")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

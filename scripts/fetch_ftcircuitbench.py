#!/usr/bin/env python3
"""Stage 1 (FTCircuitBench): fetch raw benchmark circuits from FTCircuitBench.

FTCircuitBench (Harkness et al., arXiv:2601.03185) is the fault-tolerant
successor to QASMBench from the same group. We use it purely as a *circuit
source*: its raw OpenQASM files are downloaded here and then transpiled by our
own Stage 3 (grid_trans, delta=0.1) and Stage 4 (pbc_compatibility), so the
whole corpus -- QASMBench and FTCircuitBench alike -- carries one error model
and one verification story. Their own pre-compiled Clifford+T circuits are
deliberately NOT used: they fix epsilon per rotation (gs-5 = 1e-5, gs-8 = 1e-8)
rather than budgeting a circuit-level delta, and they do not special-case exact
multiples of pi/4.

Selection rationale (see --list for the full manifest):

  hamiltonians_5trotter  all 36   Ising / Heisenberg / Fermi-Hubbard in 1D, 2D
                                  and 2D-triangular, 9-200 qubits, 27 KB-1.8 MB.
                                  Families our QASMBench corpus lacks entirely.
  qsvt                   6q-9q    real algorithmic workload at tractable size;
                                  10q-13q are 4.8-26 MB and skipped.
  hhl                    4q,7q,12q  small; 21q is 2.7 MB and skipped.
  qpe                    skipped  1.3-23 MB of QASM -> millions of T-gates.
  hamiltonians (full)    skipped  0.5-41 MB; the 5-Trotter variants capture the
                                  same structure at 20-100x less size.
  adder, qft             skipped  these ARE QASMBench circuits; already present
                                  under benchmarks/qasmbench/.

Note that qubit count is NOT the cost predictor for these circuits -- T-count
is, and the two are decoupled. qsvt_bandedcirculant_6q is 6 qubits but ~68k
T-gates after synthesis, while our adder_n433 is 433 qubits and ~2.3k. Bucket
by N_T after Stage 3, not by width.

Some circuits carry mid-circuit reset/measure (hhl_4q does) and will be
correctly rejected by Stage 3's validator; that is the contract working, not a
fetch failure.

Usage:
    python -B scripts/fetch_ftcircuitbench.py --list
    python -B scripts/fetch_ftcircuitbench.py
    python -B scripts/fetch_ftcircuitbench.py --family qsvt --overwrite
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

GITHUB_OWNER_REPO = "AdrianHarkness/FTCircuitBench"
RAW_BASE = f"https://raw.githubusercontent.com/{GITHUB_OWNER_REPO}"
API_BASE = f"https://api.github.com/repos/{GITHUB_OWNER_REPO}"
REF = "main"

CITATION = (
    "Harkness et al., 'FTCircuitBench: A Benchmark Suite for Fault-Tolerant "
    "Quantum Compilation and Architecture', arXiv:2601.03185 (2026). "
    "https://github.com/pnnl/FTCircuitBench"
)

# family -> circuit stems to fetch (empty list == take nothing)
MANIFEST: dict[str, list[str]] = {
    "hamiltonians_5trotter": [
        "fermi_hubbard_1d_18q", "fermi_hubbard_1d_72q",
        "fermi_hubbard_1d_128q", "fermi_hubbard_1d_200q",
        "fermi_hubbard_2d_18q", "fermi_hubbard_2d_72q",
        "fermi_hubbard_2d_128q", "fermi_hubbard_2d_200q",
        "fermi_hubbard_2d_triangular_18q", "fermi_hubbard_2d_triangular_72q",
        "fermi_hubbard_2d_triangular_128q", "fermi_hubbard_2d_triangular_200q",
        "heisenberg_1d_9q", "heisenberg_1d_36q",
        "heisenberg_1d_64q", "heisenberg_1d_100q",
        "heisenberg_2d_9q", "heisenberg_2d_36q",
        "heisenberg_2d_64q", "heisenberg_2d_100q",
        "heisenberg_2d_triangular_9q", "heisenberg_2d_triangular_36q",
        "heisenberg_2d_triangular_64q", "heisenberg_2d_triangular_100q",
        "ising_1d_9q", "ising_1d_36q", "ising_1d_64q", "ising_1d_100q",
        "ising_2d_9q", "ising_2d_36q", "ising_2d_64q", "ising_2d_100q",
        "ising_2d_triangular_9q", "ising_2d_triangular_36q",
        "ising_2d_triangular_64q", "ising_2d_triangular_100q",
    ],
    "qsvt": [
        "qsvt_bandedcirculant_6q", "qsvt_bandedcirculant_7q",
        "qsvt_bandedcirculant_8q", "qsvt_bandedcirculant_9q",
    ],
    "hhl": ["hhl_4q", "hhl_7q", "hhl_12q"],
}

RAW_DIR = REPO_ROOT / "benchmarks" / "ftcircuitbench" / "raw"
MANIFEST_DIR = REPO_ROOT / "benchmarks" / "ftcircuitbench" / "manifests"


def resolve_commit() -> str | None:
    """Pin provenance to the commit actually downloaded, not just a branch."""
    try:
        with urllib.request.urlopen(f"{API_BASE}/commits/{REF}", timeout=30) as r:
            return json.load(r)["sha"]
    except Exception as exc:  # noqa: BLE001
        print(f"  (could not resolve commit sha: {type(exc).__name__}: {exc})")
        return None


def fetch_one(family: str, stem: str, ref: str, out_dir: pathlib.Path,
              overwrite: bool) -> dict:
    url = f"{RAW_BASE}/{ref}/qasm/{family}/{stem}.qasm"
    dest = out_dir / f"{stem}.qasm"
    row: dict = {"family": family, "circuit_name": stem, "url": url,
                 "path": str(dest.relative_to(REPO_ROOT))}
    if dest.exists() and not overwrite:
        data = dest.read_bytes()
        row.update(status="skipped (exists)", bytes=len(data),
                   sha256=hashlib.sha256(data).hexdigest())
        return row
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
    except urllib.error.HTTPError as exc:
        row.update(status=f"HTTP {exc.code}", bytes=0, sha256="")
        return row
    except Exception as exc:  # noqa: BLE001
        row.update(status=f"{type(exc).__name__}", bytes=0, sha256="")
        return row
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    row.update(status="downloaded", bytes=len(data),
               sha256=hashlib.sha256(data).hexdigest())
    return row


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=[*MANIFEST, "all"], default="all")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-download files that already exist")
    ap.add_argument("--list", action="store_true",
                    help="print the manifest and exit without downloading")
    ap.add_argument("--ref", default=REF, help="git ref to download from")
    args = ap.parse_args()

    families = list(MANIFEST) if args.family == "all" else [args.family]

    if args.list:
        total = 0
        for fam in families:
            print(f"\n{fam}  ({len(MANIFEST[fam])} circuits)")
            for stem in MANIFEST[fam]:
                print(f"    {stem}")
            total += len(MANIFEST[fam])
        print(f"\n{total} circuits across {len(families)} family/families")
        print(f"\nsource: {CITATION}")
        return 0

    sha = resolve_commit()
    ref = args.ref
    print(f"source : {GITHUB_OWNER_REPO} @ {ref}"
          + (f" ({sha[:12]})" if sha else ""))
    print(f"dest   : {RAW_DIR.relative_to(REPO_ROOT)}\n")

    rows: list[dict] = []
    for fam in families:
        out_dir = RAW_DIR / fam
        print(f"=== {fam} ({len(MANIFEST[fam])} circuits) ===")
        for stem in MANIFEST[fam]:
            row = fetch_one(fam, stem, ref, out_dir, args.overwrite)
            rows.append(row)
            flag = "" if row["status"] in ("downloaded", "skipped (exists)") else "  !!"
            print(f"  {stem:<38s} {row['bytes']:>10,d} B  {row['status']}{flag}")

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["family", "circuit_name", "status", "bytes", "sha256", "url", "path"]
    with open(MANIFEST_DIR / "ftcircuitbench_manifest.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (MANIFEST_DIR / "ftcircuitbench_manifest.json").write_text(
        json.dumps({
            "source_repo": GITHUB_OWNER_REPO,
            "ref": ref,
            "commit_sha": sha,
            "fetched_utc": datetime.now(timezone.utc).isoformat(),
            "citation": CITATION,
            "circuits": rows,
        }, indent=2), encoding="utf-8")

    ok = sum(1 for r in rows if r["status"] in ("downloaded", "skipped (exists)"))
    failed = [r for r in rows if r["status"] not in ("downloaded", "skipped (exists)")]
    total_bytes = sum(r["bytes"] for r in rows)
    print(f"\n{ok}/{len(rows)} circuits available  ({total_bytes/1e6:.1f} MB)")
    print(f"manifest -> {(MANIFEST_DIR / 'ftcircuitbench_manifest.csv').relative_to(REPO_ROOT)}")
    if failed:
        print(f"!! {len(failed)} failed:")
        for r in failed:
            print(f"   - {r['family']}/{r['circuit_name']}: {r['status']}")
        return 1
    print("\nnext: transpile with Stage 3 (grid_trans, delta=0.1), then Stage 4.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

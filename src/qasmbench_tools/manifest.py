"""Central list of the selected QASMBench small-size, medium-size, and
large-size circuits, plus helpers to write the selection manifest
(CSV/JSON) and the missing-circuits report.

All scripts and modules should import ``SMALL_SIZE_CIRCUITS`` /
``MEDIUM_SIZE_CIRCUITS`` / ``LARGE_SIZE_CIRCUITS`` from here rather than
duplicating the circuit list.

Note: ``sat_n11`` appears in both the small and medium lists -- QASMBench
genuinely has two distinct circuits with that same filename stem, one
under its ``small/`` tier and a different one under ``medium/``. Selection
must be scoped to the right tier subfolder (not the whole QASMBench tree)
or the stem-based matching in ``discover.select_circuits`` will pick the
wrong one (it resolves same-stem ambiguity by shortest path, and
``small/...`` is one character shorter than ``medium/...``, so it would
silently win).

Note on the large tier: 3 of the 31 names below don't match their
QASMBench file stem exactly (``QV_n32`` -> ``32.qasm``, ``knn_n129`` ->
``knn_129.qasm``, ``knn_n341`` -> ``knn_341.qasm``) -- verified by qubit
count (qreg size matches the "n" suffix) rather than assumed. These 3
can't be found by stem-based ``select_circuits`` and are fetched via an
explicit stem-override map instead. See fetch_qasmbench_large_size.py.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from qasmbench_tools.discover import SelectionResult

SMALL_SIZE_CIRCUITS: list[str] = [
    "adder_n10",
    "adder_n4",
    "basis_change_n3",
    "basis_trotter_n4",
    "bell_n4",
    "dnn_n2",
    "dnn_n8",
    "fredkin_n3",
    "hhl_n7",
    "ising_n10",
    "linearsolver_n3",
    "pea_n5",
    "qaoa_n3",
    "qaoa_n6",
    "qft_n4",
    "qpe_n9",
    "quantumwalks_n2",
    "sat_n11",
    "simon_n6",
    "toffoli_n3",
    "variational_n4",
    "vqe_n4",
    "wstate_n3",
]

MEDIUM_SIZE_CIRCUITS: list[str] = [
    "bigadder_n18",
    "dnn_n16",
    "gcm_n13",
    "ising_n26",
    "knn_n25",
    "multiplier_n15",
    "multiply_n13",
    "qf21_n15",
    "qft_n18",
    "qram_n20",
    "sat_n11",
    "seca_n11",
    "square_root_n18",
    "swap_test_n25",
    "wstate_n27",
]

LARGE_SIZE_CIRCUITS: list[str] = [
    "QV_n32",
    "adder_n118",
    "adder_n28",
    "adder_n433",
    "adder_n64",
    "dnn_n33",
    "dnn_n51",
    "ising_n34",
    "ising_n42",
    "ising_n66",
    "ising_n98",
    "knn_n129",
    "knn_n31",
    "knn_n341",
    "knn_n41",
    "knn_n67",
    "multiplier_n45",
    "multiplier_n75",
    "qft_n29",
    "qft_n63",
    "qugan_n111",
    "qugan_n39",
    "qugan_n395",
    "qugan_n71",
    "swap_test_n115",
    "swap_test_n361",
    "swap_test_n41",
    "swap_test_n83",
    "wstate_n118",
    "wstate_n36",
    "wstate_n76",
]

# circuit_name -> actual QASMBench filename stem, for the 3 large-tier
# circuits whose folder name doesn't match their .qasm filename. Verified
# by qreg size matching the "n" suffix (32, 129, 341), not assumed.
LARGE_SIZE_STEM_OVERRIDES: dict[str, str] = {
    "QV_n32": "32",
    "knn_n129": "knn_129",
    "knn_n341": "knn_341",
}

MANIFEST_FIELDNAMES = [
    "circuit_name",
    "selected_source_path",
    "copied_path",
    "status",
    "all_candidate_paths",
    "qasmbench_commit",
]


def build_manifest_rows(
    circuit_names: list[str], result: SelectionResult
) -> list[dict[str, str]]:
    """Build one manifest row per requested circuit name."""

    rows: list[dict[str, str]] = []
    for name in circuit_names:
        if name in result.missing:
            status = "missing"
        elif name in result.ambiguous:
            status = "ambiguous"
        else:
            status = "selected"

        source_path = result.selected.get(name)
        copied_path = result.copied_to.get(name)
        candidates = result.ambiguous.get(name, [])

        rows.append(
            {
                "circuit_name": name,
                "selected_source_path": str(source_path) if source_path else "",
                "copied_path": str(copied_path) if copied_path else "",
                "status": status,
                "all_candidate_paths": "; ".join(str(c) for c in candidates),
                "qasmbench_commit": result.qasmbench_commit or "",
            }
        )
    return rows


def write_manifest_csv(rows: list[dict[str, str]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def write_manifest_json(rows: list[dict[str, str]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def write_missing_json(missing: list[str], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"missing": missing}, indent=2), encoding="utf-8")

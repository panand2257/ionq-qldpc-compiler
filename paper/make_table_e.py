"""Build the rows of the paper's appendix circuit table (Table E) from the shipped results.

New helper written for this repository (it is not part of the v6 code that produced the results).
Every value is read from the files in final-report/:

    Qubits, Total ops   "Qubits: N  |  Gates: G" line of the v6 report (final-report/v6/reductions/<set>/)
    T-count             "T-like PPRs in Policy A output: N" (T-like PPRs before within-cycle simplification)
    Delta_depth         "Depth reduction (F,p-independent): X%" line of the v6 report
    Delta_space         regime-table row (F, p, d) = (10, 100, 8) of the v6 report
    Delta S, Delta T    dS_pct, dT_pct of the routing summary (final-report/routing-v2-gridtrans-v6-beta16-new/)

Circuits with no T-like PPR left after within-cycle simplification (simon_n6) are left out, as in the
paper.  Rows follow the paper's layout: name order within each set (FTCircuitBench in natural number
order, 9q before 36q), and the paper's column widths for each set.

Usage:
    python -X utf8 -B paper/make_table_e.py                              # print the rows, by tier
    python -X utf8 -B paper/make_table_e.py --check path/to/E_circuit_table.tex
                                                                         # compare with a table, row by row
"""
import csv
import html
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "final-report"
TIERS = [
    ("Small tier", "small-gridtrans", "qldpc_pipeline_dp_asap_gridtrans_demo_", "small", "summary_qasmbench_small.csv"),
    ("Medium tier", "medium-gridtrans", "qldpc_pipeline_dp_asap_gridtrans_demo_medium_", "medium",
     "summary_qasmbench_medium.csv"),
    ("Large tier", "large-gridtrans", "qldpc_pipeline_dp_asap_gridtrans_demo_large_", "large",
     "summary_qasmbench_large.csv"),
    ("FTCircuitBench", "ftcircuitbench", "qldpc_pipeline_dp_asap_ftcircuitbench_", "ftcircuitbench",
     "summary_ftcircuitbench.csv"),
]
# per set: (width of the name column, width of the total-ops column, natural-number row order?)
LAYOUT = {"Small tier": (17, 7, False), "Medium tier": (17, 7, False),
          "Large tier": (17, 6, False), "FTCircuitBench": (26, 6, True)}


def natural_key(name):
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]
PRE = re.compile(r"<pre>(.*?)</pre>", re.S)
REGIME = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+(\d+)\s*$")


def report_values(path):
    t = "\n".join(html.unescape(m) for m in PRE.findall(path.read_text(encoding="utf-8")))
    if int(re.search(r"Simplified T-PPRs\s*:\s*(\d+)", t).group(1)) == 0:
        return None
    depth = re.search(r"Depth reduction \(F,p-independent\):\s*([\d.]+)%", t)
    qubits, gates = map(int, re.search(r"Qubits:\s*(\d+)\s*\|\s*Gates:\s*(\d+)", t).groups())
    t_count = int(re.search(r"T-like PPRs in Policy A output:\s*(\d+)", t).group(1))
    space = next(float(m.group(4)) for m in map(REGIME.match, t.splitlines())
                 if m and m.group(1, 2, 3) == ("10", "100", "8"))
    return qubits, t_count, gates, float(depth.group(1)), space


def pct(v):
    if v is None:
        return "n/a"
    if abs(v) < 0.05:
        return "0.0"
    return f"$-${abs(v):.1f}" if v < 0 else f"{v:.1f}"


def build():
    """-> {tier: [row string, ...]} in the paper's row format, circuits in name order."""
    table = {}
    for tier, sub, prefix, folder, summary in TIERS:
        routing = {r["circuit"]: r for r in csv.DictReader(
            open(RESULTS / "routing-v2-gridtrans-v6-beta16-new" / folder / summary, encoding="utf-8"))}
        name_w, ops_w, natural = LAYOUT[tier]
        rows = []
        reports = {f.stem[len(prefix):]: f for f in (RESULTS / "v6" / "reductions" / sub).glob(f"{prefix}*.html")}
        for name in sorted(reports, key=natural_key if natural else None):
            vals = report_values(reports[name])
            if vals is None:
                print(f"% {tier}: {name} left out (no T-like PPR after simplification)", file=sys.stderr)
                continue
            q, t_count, gates, depth, space = vals
            r = routing[name]
            ds = float(r["dS_pct"]) if r["dS_pct"] else None
            dt = float(r["dT_pct"]) if r["dT_pct"] else None
            tex_name = name.replace("_", "\\_")
            rows.append(f"{tex_name:<{name_w}} & {q:>3} & {t_count:>6} & {gates:>{ops_w}} & {depth:>4.1f} & "
                        f"{space:>4.1f} & {pct(ds):>7} & {pct(dt):>7} \\\\")
        table[tier] = rows
    return table


def rows_in_tex(path):
    """-> {tier: [row string, ...]} as they appear in an existing table file."""
    out, tier = {t[0]: [] for t in TIERS}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.search(r"textbf\{(Small tier|Medium tier|Large tier|FTCircuitBench)\}", line)
        if m:
            tier = m.group(1)
            continue
        if tier and line.count("&") == 7 and line.rstrip().endswith("\\\\") and "multicolumn" not in line:
            out[tier].append(line.rstrip())
    return out


def main():
    table = build()
    if "--check" in sys.argv:
        existing = rows_in_tex(pathlib.Path(sys.argv[sys.argv.index("--check") + 1]))
        n_same = n_diff = 0
        for tier, rows in table.items():
            ex = existing[tier]
            if len(ex) != len(rows):
                print(f"{tier}: {len(rows)} rows built, {len(ex)} rows in the table")
            for a, b in zip(rows, ex):
                if a == b:
                    n_same += 1
                else:
                    n_diff += 1
                    print(f"{tier}:\n  built: {a}\n  table: {b}")
        print(f"identical rows: {n_same}; differing rows: {n_diff}")
        return 0 if n_diff == 0 and all(len(table[t]) == len(existing[t]) for t in table) else 1
    for tier, rows in table.items():
        print(f"% {tier}")
        print("\n".join(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

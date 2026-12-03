"""Build the v6 master report and paper figures for ftcircuitbench (copy of build_master_report_ftcircuitbench_v1.py).

Reads the v6 full-pipeline reports from final-report/v6/reductions/, parses the regime
table and depth line, and writes charts + index.html there.  The figure PDFs go to
qldpc_compiler_paper/v2/figures/ with a _v6_ tag.  Parsing and plotting code are
unchanged from build_master_report_ftcircuitbench_v1.py.

Usage:
    python -B notebooks/build_master_report_ftcircuitbench_v6.py
"""
import re
import html as _html_mod
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT     = pathlib.Path(__file__).parent.parent
HTML_DIR = ROOT / "final-report" / "v6" / "reductions" / "ftcircuitbench"
OUT_DIR  = HTML_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR  = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# FTCircuitBench hamiltonians_5trotter, ordered by N_T (ascending) as in
# run_all_ftcircuitbench_v1.py.
CIRCUITS = [
    "ising_1d_9q",                       # N_T=2880
    "ising_2d_9q",                       # N_T=4770
    "ising_2d_triangular_9q",            # N_T=6390
    "ising_1d_36q",                      # N_T=14040
    "heisenberg_1d_9q",                  # N_T=16486
    "fermi_hubbard_1d_18q",              # N_T=16540
    "ising_2d_36q",                      # N_T=20880
    "ising_1d_64q",                      # N_T=24960
    "fermi_hubbard_2d_18q",              # N_T=28080
    "ising_2d_triangular_36q",           # N_T=28800
    "heisenberg_2d_9q",                  # N_T=40930
    "ising_2d_64q",                      # N_T=40960
    "ising_1d_100q",                     # N_T=43000
    "fermi_hubbard_2d_triangular_18q",   # N_T=44680
]

# ftcircuitbench generator uses F=10 only (same grid shape as the large generator)
F_REGIME = [10]
P_REGIME = [50, 100]
D_REGIME = [8, 16]

ROW_RE   = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+(\d+)\s*$")
DEPTH_RE = re.compile(
    r"Depth reduction \(F,p-independent\):\s*([\d.]+)%\s*"
    r"\(greedy=(\d+)\s*->\s*best-Kahn=(\d+) simplified cliques\)"
)
M0_RE  = re.compile(r"M0 \(unconstrained makespan\):\s*(\d+) ASAP slots")
NT_RE  = re.compile(r"Simplified T-PPRs\s*:\s*(\d+)")
PRE_RE = re.compile(r"<pre>(.*?)</pre>", re.DOTALL)


def parse_circuit(name: str):
    html_path = HTML_DIR / f"qldpc_pipeline_dp_asap_ftcircuitbench_{name}.html"
    if not html_path.exists():
        return None

    raw    = html_path.read_text(encoding="utf-8")
    blocks = [_html_mod.unescape(m.group(1)) for m in PRE_RE.finditer(raw)]
    joined = "\n".join(blocks)

    depth_match = DEPTH_RE.search(joined)
    if not depth_match:
        print(f"  WARNING: {name} -- Section 15 output not found in HTML")
        return None

    depth_pct   = float(depth_match.group(1))
    n_greedy    = int(depth_match.group(2))
    n_best_kahn = int(depth_match.group(3))

    m0_match       = M0_RE.search(joined)
    nt_match       = NT_RE.search(joined)
    m0             = int(m0_match.group(1)) if m0_match else None
    n_t_simplified = int(nt_match.group(1)) if nt_match else None

    space_by_fpd = {}
    for line in joined.splitlines():
        m = ROW_RE.match(line)
        if m:
            f_val, p_val, d_val, space_pct, _ = m.groups()
            space_by_fpd[(int(f_val), int(p_val), int(d_val))] = float(space_pct)

    expected = len(F_REGIME) * len(P_REGIME) * len(D_REGIME)
    if len(space_by_fpd) != expected:
        print(f"  WARNING: {name} -- expected {expected} (F,p,d) points, "
              f"found {len(space_by_fpd)}")

    return {
        "depth_pct":      depth_pct,
        "n_greedy":       n_greedy,
        "n_best_kahn":    n_best_kahn,
        "m0":             m0,
        "n_t_simplified": n_t_simplified,
        "space_by_fpd":   space_by_fpd,
    }


def main():
    results = {}
    missing = []
    for name in CIRCUITS:
        parsed = parse_circuit(name)
        if parsed is None:
            missing.append(name)
        else:
            results[name] = parsed

    print(f"Parsed {len(results)} / {len(CIRCUITS)} circuits.")
    if missing:
        print(f"Missing/pending: {missing}")

    circuit_names = [n for n in CIRCUITS if n in results]

    def rho_clique(name):
        r = results[name]
        nt = r["n_t_simplified"] or 0
        nk = r["n_best_kahn"]    or 1
        return nt / nk

    # ── Space reduction chart (2×1 layout: one panel per p, F=10 only) ────────
    _d_colors = ["#6BAED6", "#C9848E"]   # d=8: soft blue; d=16: soft rose
    n_groups  = len(D_REGIME)
    _bar_w    = 0.3

    panels   = [(f, p) for f in F_REGIME for p in P_REGIME]
    n_panels = len(panels)
    fig, axes_1d = plt.subplots(
        n_panels, 1,
        figsize=(18, 5 * n_panels),
        squeeze=False,
    )
    axes_1d = axes_1d[:, 0]

    for idx, (f, p) in enumerate(panels):
        ax = axes_1d[idx]
        panel_names = [
            n for n in circuit_names
            if any((f, p, d) in results[n]["space_by_fpd"] for d in D_REGIME)
        ]
        x    = np.arange(len(panel_names))
        ymax = 0

        for di, d in enumerate(D_REGIME):
            offset = (di - (n_groups - 1) / 2) * _bar_w
            vals   = [results[n]["space_by_fpd"].get((f, p, d), 0.0) for n in panel_names]
            bars   = ax.bar(x + offset, vals, _bar_w,
                            color=_d_colors[di], edgecolor="#555", lw=0.5,
                            label=f"$d={d}$")
            ymax   = max(ymax, max(vals, default=0))
            for bar, val in zip(bars, vals):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, val + ymax * 0.01,
                            f"{val:.0f}", ha="center", va="bottom",
                            fontsize=10, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(panel_names, fontsize=16, rotation=45, ha="right")
        ax.set_ylabel("Space reduction (%)", fontsize=18)
        ax.set_ylim(0, ymax * 1.35 + 5)
        ax.tick_params(axis="y", labelsize=16)
        ax.set_title(f"$F={f},\\ p={p}$", fontsize=19, fontweight="bold")
        ax.legend(fontsize=15, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "FTCircuitBench",
        fontsize=21, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.subplots_adjust(hspace=1.05)
    chart_path = OUT_DIR / "master_report_chart.png"
    fig.savefig(chart_path, dpi=130, bbox_inches="tight")
    pdf_space = FIG_DIR / "ftcircuitbench_v6_space_reduction.pdf"
    fig.savefig(pdf_space, bbox_inches="tight")
    plt.close(fig)
    print(f"Space chart: {chart_path}")
    print(f"Space PDF:   {pdf_space}")

    # ── Depth reduction chart ─────────────────────────────────────────────────
    depth_fig, depth_ax = plt.subplots(figsize=(18, 5))
    depth_vals = [results[n]["depth_pct"] for n in circuit_names]
    x    = np.arange(len(circuit_names))
    bars = depth_ax.bar(x, depth_vals, 0.6, color="#74C476", edgecolor="#41AB5D", lw=0.6)
    ymax = max(depth_vals, default=0)
    for bar, val in zip(bars, depth_vals):
        depth_ax.text(bar.get_x() + bar.get_width() / 2, val + ymax * 0.015,
                      f"{val:.0f}", ha="center", va="bottom",
                      fontsize=11, fontweight="bold")
    depth_ax.set_xticks(x)
    depth_ax.set_xticklabels(circuit_names, fontsize=16, rotation=45, ha="right")
    depth_ax.set_ylabel("Depth reduction (%)\n(greedy $\\to$ best-Kahn)", fontsize=18)
    depth_ax.tick_params(axis="y", labelsize=16)
    depth_ax.set_ylim(0, ymax * 1.2 + 5)
    depth_ax.set_title(
        "FTCircuitBench",
        fontsize=19, fontweight="bold",
    )
    depth_ax.grid(axis="y", alpha=0.3)
    depth_fig.tight_layout()
    depth_chart_path = OUT_DIR / "master_report_depth_chart.png"
    depth_fig.savefig(depth_chart_path, dpi=130, bbox_inches="tight")
    pdf_depth = FIG_DIR / "ftcircuitbench_v6_depth_reduction.pdf"
    depth_fig.savefig(pdf_depth, bbox_inches="tight")
    plt.close(depth_fig)
    print(f"Depth chart: {depth_chart_path}")
    print(f"Depth PDF:   {pdf_depth}")

    # ── HTML index ────────────────────────────────────────────────────────────
    sorted_names = sorted(circuit_names, key=lambda n: results[n]["n_t_simplified"] or 0)
    rows_html = []
    for name in sorted_names:
        r = results[name]
        rows_html.append(
            f"<tr>"
            f"<td><a href='qldpc_pipeline_dp_asap_ftcircuitbench_{name}.html'>{name}</a></td>"
            f"<td>{r['n_t_simplified']}</td>"
            f"<td>{r['n_greedy']}</td>"
            f"<td>{r['n_best_kahn']}</td>"
            f"<td>{rho_clique(name):.2f}</td>"
            f"<td>{r['depth_pct']:.1f}%</td>"
            f"</tr>"
        )
    for name in missing:
        rows_html.append(
            f"<tr><td>{name}</td><td colspan='5'><em>pending</em></td></tr>"
        )

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>QLDPC Pipeline — FTCircuitBench v6 Master Report ({len(circuit_names)}/{len(CIRCUITS)} circuits)</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, sans-serif; margin: 2rem; color: #222; }}
  h1 {{ font-size: 1.4rem; }}
  table {{ border-collapse: collapse; margin-top: 1rem; }}
  th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.8rem; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f2f2f2; }}
  img {{ max-width: 100%; height: auto; margin-top: 1.5rem; border: 1px solid #ddd; }}
  a {{ color: #1a5fb4; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<h1>QLDPC Pipeline Benchmark — FTCircuitBench hamiltonians_5trotter (gridsynth transpiler), v6 ({len(circuit_names)}/{len(CIRCUITS)} complete)</h1>
<p>K=5 Kahn schedule selection; greedy parallelizer depth baseline; F=10 regime only.</p>

<h2>Depth reduction (F,p-independent)</h2>
<p>Reduction from greedy parallelizer slots to best-Kahn simplified cliques.</p>
<img src="master_report_depth_chart.png" alt="Depth reduction, completed circuits">

<h2>Space reduction — F=10, p∈{{50,100}}</h2>
<p>QLDPC canonicalization space reduction per (F=10, p) factory regime, with d={D_REGIME} bars.</p>
<img src="master_report_chart.png" alt="Space reduction, completed circuits">

<h2>Per-circuit reports</h2>
<table>
<tr><th>Circuit</th><th>N_T simplified</th><th>N_greedy</th><th>Cliques (best-Kahn)</th><th>ρ_clique</th><th>Depth reduction</th></tr>
{''.join(rows_html)}
</table>
</body>
</html>
"""
    index_path = OUT_DIR / "index.html"
    index_path.write_text(html, encoding="utf-8")
    print(f"Master report: {index_path}")


if __name__ == "__main__":
    main()

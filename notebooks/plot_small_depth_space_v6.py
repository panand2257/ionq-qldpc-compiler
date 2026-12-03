"""Fig. 3 of the v2 paper: small-tier (a) depth reduction and (b) space reduction at F=10, p=100.

Values are parsed from the v6 full-pipeline reports in final-report/v6/reductions/small-gridtrans/ with
the parsing rules of notebooks/build_master_report_small_gridtrans_v6.py.  simon_n6 is excluded: no
T-like PPR survives simplification, so it has no depth or space value.  The v5 reports are parsed only
to print which values changed.  Drawn at print size (7 in wide).

Usage:
    python -X utf8 -B notebooks/plot_small_depth_space_v6.py --write      (writes the paper PDF)
    python -X utf8 -B notebooks/plot_small_depth_space_v6.py preview.png  (preview only)
"""
import html as _html
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
HTML_DIR = ROOT / "final-report" / "v6" / "reductions" / "small-gridtrans"
V5_DIR = ROOT / "final-report" / "small-gridtrans-v5"
PAPER = ROOT
OUT = PAPER / "figures" / "small_gridtrans_v6_depth_space.pdf"
PREVIEW = next((pathlib.Path(a) for a in sys.argv[1:] if not a.startswith("--")), None)

CIRCUITS = ["bell_n4", "fredkin_n3", "toffoli_n3", "adder_n4", "adder_n10",
            "wstate_n3", "variational_n4", "linearsolver_n3", "sat_n11", "quantumwalks_n2",
            "qaoa_n3", "qft_n4", "vqe_n4", "basis_change_n3", "qpe_n9", "pea_n5", "dnn_n2",
            "qaoa_n6", "ising_n10", "dnn_n8", "basis_trotter_n4", "hhl_n7"]
F, P, DS = 10, 100, (8, 16)
ROW_RE = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+(\d+)\s*$")
DEPTH_RE = re.compile(r"Depth reduction \(F,p-independent\):\s*([\d.]+)%\s*"
                      r"\(greedy=(\d+)\s*->\s*best-Kahn=(\d+) simplified cliques\)")
PRE_RE = re.compile(r"<pre>(.*?)</pre>", re.DOTALL)

def parse(html_dir):
    depth, space = {}, {}
    for name in CIRCUITS:
        raw = (html_dir / f"qldpc_pipeline_dp_asap_gridtrans_demo_{name}.html").read_text(encoding="utf-8")
        joined = "\n".join(_html.unescape(m.group(1)) for m in PRE_RE.finditer(raw))
        depth[name] = float(DEPTH_RE.search(joined).group(1))
        for line in joined.splitlines():
            m = ROW_RE.match(line)
            if m and int(m.group(1)) == F and int(m.group(2)) == P:
                space[(name, int(m.group(3)))] = float(m.group(4))
        assert all((name, d) in space for d in DS), f"{name}: missing F={F}, p={P} space values"
    return depth, space

depth, space = parse(HTML_DIR)
print(f"v6: all {len(CIRCUITS)} circuits have a depth value and F={F}, p={P} space values for d={DS}")

FS_TITLE, FS_LABEL, FS_TICK, FS_VAL = 7.5, 7, 6, 4.8


def draw_two_panel():
    """Paper Fig. 3: (a) depth reduction, (b) space reduction at F=10, p=100 for d=8 and d=16."""
    fig, (ax_d, ax_s) = plt.subplots(2, 1, figsize=(7.0, 3.9), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1, 1]))
    x = np.arange(len(CIRCUITS))

    vals = [depth[n] for n in CIRCUITS]
    bars = ax_d.bar(x, vals, 0.6, color="#74C476", edgecolor="#41AB5D", lw=0.4)
    for b, v in zip(bars, vals):
        ax_d.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom",
                  fontsize=FS_VAL, fontweight="bold")
    ax_d.set_ylim(0, 105)
    ax_d.set_ylabel("Depth reduction (%)", fontsize=FS_LABEL)
    ax_d.set_title("(a) depth reduction, greedy $\\to$ best Kahn schedule", fontsize=FS_TITLE,
                   fontweight="bold", loc="left", pad=3)

    colors, w = ["#6BAED6", "#C9848E"], 0.36
    ymax = max(space[(n, d)] for n in CIRCUITS for d in DS)
    for i, d in enumerate(DS):
        vals = [space[(n, d)] for n in CIRCUITS]
        bars = ax_s.bar(x + (i - 0.5) * w, vals, w, color=colors[i], edgecolor="#555", lw=0.3,
                        label=f"$d={d}$")
        for b, v in zip(bars, vals):
            ax_s.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center",
                      va="bottom", fontsize=FS_VAL - 0.6, fontweight="bold")
    ax_s.set_ylim(0, ymax * 1.18)
    ax_s.set_ylabel("Space reduction (%)", fontsize=FS_LABEL)
    ax_s.set_title(f"(b) space reduction at $F={F}$, $p={P}$ EC cycles", fontsize=FS_TITLE,
                   fontweight="bold", loc="left", pad=3)
    ax_s.legend(fontsize=FS_TICK, loc="upper left", frameon=False, ncol=2, handlelength=1.2)

    for ax in (ax_d, ax_s):
        ax.tick_params(axis="both", labelsize=FS_TICK, length=2, pad=1.5)
        ax.grid(axis="y", alpha=0.3, lw=0.5)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_linewidth(0.6)
    ax_s.set_xticks(x)
    ax_s.set_xticklabels(CIRCUITS, rotation=45, ha="right", fontsize=FS_TICK)
    ax_s.set_xlim(-0.6, len(CIRCUITS) - 0.4)
    fig.tight_layout(h_pad=0.6)
    return fig


with plt.rc_context({k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}):
    fig = draw_two_panel()
    if "--write" in sys.argv:
        fig.savefig(OUT, bbox_inches="tight")
        print("written", OUT)
    if PREVIEW:
        fig.savefig(PREVIEW, dpi=200, bbox_inches="tight")
    plt.close(fig)

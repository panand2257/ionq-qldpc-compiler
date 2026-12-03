"""
Regenerate Pareto figures from the v6 F-p heatmap sweep data (full pipeline at every point).
Copy of plot_pareto_figures.py; only the data/output folders and file names (_v6) differ.
One line per F connecting points in order of increasing p.

Usage:
    python -B notebooks/plot_pareto_figures_v6.py
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.cm as cm_mod

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR  = Path(__file__).parent.parent / "final-report" / "v6" / "F-p-heatmap"
OUT_DIR   = Path(__file__).parent.parent / "final-report" / "v6" / "F-p-heatmap"
PAPER_DIR = Path(__file__).parent.parent / "figures"

CIRCUITS = [
    ("sat_n11",        11),
    ("qram_n20",       20),
    ("multiplier_n45", 45),
]

# ── Font sizes ────────────────────────────────────────────────────────────────
FONTSIZE_LABEL    = 16
FONTSIZE_TITLE    = 17
FONTSIZE_TICK     = 14
FONTSIZE_LEGEND   = 13
FONTSIZE_ANNOT    = 11

# ── Plot each circuit ─────────────────────────────────────────────────────────
for name, n_qubits in CIRCUITS:
    json_path = DATA_DIR / f"{name}_sweep2d.json"
    if not json_path.exists():
        print(f"SKIP {name}: {json_path} not found")
        continue

    with open(json_path) as f:
        raw = json.load(f)

    pts = list(raw.values())
    F_uniq = sorted({d['F'] for d in pts})
    cmap = cm_mod.get_cmap('tab10', len(F_uniq))

    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    for fi, F in enumerate(F_uniq):
        pts_F = sorted([d for d in pts if d['F'] == F], key=lambda d: d['p'])
        xs = [d['makespan']     for d in pts_F]
        ys = [d['total_sel_sp'] for d in pts_F]
        ps = [d['p']            for d in pts_F]
        color = cmap(fi)

        ax.plot(xs, ys, '-o', color=color, lw=1.8, ms=6,
                markeredgecolor='#333', markeredgewidth=0.5,
                label=f'F={F}', zorder=3)

        if F == 1:
            for x, y, p in zip(xs, ys, ps):
                ax.annotate(f'p={p}', (x, y),
                            textcoords='offset points', xytext=(0, 8),
                            fontsize=FONTSIZE_ANNOT, color=color,
                            ha='center')

    ax.set_xlabel('Adjusted Makespan (EC cycles)', fontsize=FONTSIZE_LABEL)
    ax.set_ylabel('Optimized total space cost',    fontsize=FONTSIZE_LABEL)
    ax.set_title('Pareto Tradeoff',                fontsize=FONTSIZE_TITLE, fontweight='bold')
    ax.tick_params(axis='both', labelsize=FONTSIZE_TICK)
    ax.legend(fontsize=FONTSIZE_LEGEND, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    for dest in [OUT_DIR, PAPER_DIR]:
        pdf = dest / f"{name}_pareto_v6.pdf"
        png = dest / f"{name}_pareto_v6.png"
        fig.savefig(pdf, bbox_inches='tight')
        fig.savefig(png, dpi=150, bbox_inches='tight')
        print(f"Saved: {pdf}")

    plt.close(fig)

print("Done.")

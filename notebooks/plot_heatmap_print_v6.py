"""Redraw the (F, p) sweep heatmaps at print size from the v6 F-p heatmap sweep JSONs (no re-run).

Copy of the print-style heatmap script used for the paper (replot_sweep2d_print.py); only the data
folder, the default output folder (qldpc_compiler_paper/v2/figures) and file names (_v6) differ.
Usage:  python -X utf8 -B notebooks/plot_heatmap_print_v6.py [output_dir]

Same four quantities as notebooks/plot_heatmap_figures.py (space, makespan,
space reduction, space x makespan), drawn in the style of the routing heatmaps
(replot_routing_print.py): 7 in wide, print font sizes, bold lower-case panel
titles, cell text coloured from the cell's brightness, one colour bar per panel.
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = pathlib.Path(__file__).resolve().parent.parent / "final-report" / "v6" / "F-p-heatmap"
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CODE_DISTANCE = 8   # D_SWEEP in make_qldpc_pipeline_dp_asap_gridtrans_fp_heatmap_fullsel.py

# (title, JSON value -> plotted value, colour map, number format)
PANELS = [
    ("surgery space (thousands)",       lambda d: d["total_sel_sp"] / 1e3,                     "cividis",  "{:.1f}"),
    ("post-canon makespan (EC cycles)", lambda d: d["makespan"],                               "Blues",    "{:.0f}"),
    ("space reduction (%)",             lambda d: d["sp_reduc_pct"],                           "viridis",  "{:.1f}"),
    ("space × makespan (millions)",     lambda d: d["total_sel_sp"] * d["makespan"] / 1e6,     "magma_r",  "{:.1f}"),
]
# print sizes (pt), as in replot_routing_print.py; the figure is drawn at its final size
FIG_W, ROW_H = 7.0, 1.1
FS_SUPTITLE, FS_TITLE, FS_LABEL, FS_TICK, FS_CELL = 8.5, 7, 7, 6, 5.5


def plot(circuit):
    pts = list(json.loads((SRC / f"{circuit}_sweep2d.json").read_text()).values())
    F_rows = sorted({d["F"] for d in pts})
    p_cols = sorted({d["p"] for d in pts})
    at = {(d["F"], d["p"]): d for d in pts}
    assert len(at) == len(F_rows) * len(p_cols), f"{circuit}: grid has gaps"

    with plt.rc_context({k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}):
        fig, axes = plt.subplots(2, 2, figsize=(FIG_W, ROW_H * 2 + 0.4), squeeze=False)
        for k, (desc, value, cmap, fmt) in enumerate(PANELS):
            ri, ci = divmod(k, 2)
            ax = axes[ri][ci]
            Z = np.array([[value(at[(F, p)]) for p in p_cols] for F in F_rows])
            im = ax.imshow(Z, aspect="auto", origin="lower", cmap=cmap)
            ax.set_xticks(range(len(p_cols)))
            ax.set_xticklabels(p_cols, fontsize=FS_TICK)
            ax.set_yticks(range(len(F_rows)))
            ax.set_yticklabels(F_rows, fontsize=FS_TICK)
            ax.tick_params(length=2, pad=1.5)
            if ri == 1:
                ax.set_xlabel("$p$  (factory period, EC cycles)", fontsize=FS_LABEL)
            if ci == 0:
                ax.set_ylabel("$F$  (factories)", fontsize=FS_LABEL)
            ax.set_title(desc, fontsize=FS_TITLE, fontweight="bold", pad=3)
            for yy in range(Z.shape[0]):
                for xx in range(Z.shape[1]):
                    v = Z[yy, xx]
                    # text colour from the cell's actual background brightness
                    rgba = im.cmap(im.norm(v))
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    ax.text(xx, yy, fmt.format(v), ha="center", va="center", fontsize=FS_CELL,
                            color="black" if lum > 0.5 else "white")
            cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
            cb.ax.tick_params(labelsize=FS_TICK, length=2, pad=1.5)
            cb.outline.set_linewidth(0.5)

        fig.tight_layout(h_pad=0.6, w_pad=0.8)
        # placed just above the axes after layout; bbox_inches="tight" keeps it in the saved file
        fig.suptitle(f"Factory sweep on the full pipeline: {circuit}, d={CODE_DISTANCE}",
                     fontsize=FS_SUPTITLE, fontweight="bold", y=1.0, va="bottom")
        pdf = OUT / f"{circuit}_heatmap_v6.pdf"
        fig.savefig(SRC / f"{circuit}_heatmap_v6.png", dpi=200, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {pdf}")


def plot_compact(circuit, F_show=(1, 4, 8), p_show=(20, 40, 80)):
    """Main-text Fig. 5: a reduced (F, p) grid as a 2x2 figure for one page column (3.4 in), panel
    letters instead of a suptitle, and logarithmic colour scales for the two panels whose range is
    set by F=1 (makespan, space x makespan).  Same JSON values and number formats as plot()."""
    from matplotlib.colors import LogNorm
    pts = list(json.loads((SRC / f"{circuit}_sweep2d.json").read_text()).values())
    at = {(d["F"], d["p"]): d for d in pts}
    assert all((F, p) in at for F in F_show for p in p_show), f"{circuit}: missing grid points"
    titles = [r"(a) Surgery space ($10^3$)", r"(b) $T_{\rm post}$ (EC cycles)",
              r"(c) $\Delta_{\rm space}$ (%)", r"(d) Space $\times$ makespan ($10^6$)"]
    log_panel = (False, True, False, True)
    fs_title, fs_label, fs_tick, fs_cell = 6.5, 6.5, 5.5, 6
    with plt.rc_context({k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}):
        fig, axes = plt.subplots(2, 2, figsize=(3.4, 2.6))
        for k, (desc, value, cmap, fmt) in enumerate(PANELS):
            ax = axes.flat[k]
            Z = np.array([[value(at[(F, p)]) for p in p_show] for F in F_show])
            norm = LogNorm(vmin=Z.min(), vmax=Z.max()) if log_panel[k] else None
            im = ax.imshow(Z, aspect="auto", origin="lower", cmap=cmap, norm=norm)
            ax.set_xticks(range(len(p_show)))
            ax.set_xticklabels(p_show, fontsize=fs_tick)
            ax.set_yticks(range(len(F_show)))
            ax.set_yticklabels(F_show, fontsize=fs_tick)
            ax.tick_params(length=2, pad=1.5, width=0.5)
            if k >= 2:
                ax.set_xlabel("$p$ (EC cycles)", fontsize=fs_label, labelpad=1)
            if k % 2 == 0:
                ax.set_ylabel("$F$", fontsize=fs_label, labelpad=1)
            ax.set_title(titles[k], fontsize=fs_title, fontweight="bold", pad=2.5)
            for yy in range(Z.shape[0]):
                for xx in range(Z.shape[1]):
                    v = Z[yy, xx]
                    rgba = im.cmap(im.norm(v))
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    ax.text(xx, yy, fmt.format(v), ha="center", va="center", fontsize=fs_cell,
                            color="black" if lum > 0.5 else "white")
            for s in ax.spines.values():
                s.set_linewidth(0.5)
            cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.07)
            if log_panel[k]:  # label 1-2-5 steps inside the range instead of a lone power of ten
                lo, hi = Z.min(), Z.max()
                ticks = [m * 10 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                         for m in (1, 2, 5) if lo <= m * 10 ** e <= hi]
                cb.set_ticks(ticks)
                cb.set_ticklabels([f"{t:g}" for t in ticks])
                cb.ax.minorticks_off()
            cb.ax.tick_params(labelsize=fs_tick - 0.5, length=1.5, pad=1, width=0.4, which="both")
            cb.outline.set_linewidth(0.4)
        fig.tight_layout(h_pad=0.6, w_pad=0.4, pad=0.2)
        pdf = OUT / f"{circuit}_heatmap_col_v6.pdf"
        fig.savefig(SRC / f"{circuit}_heatmap_col_v6.png", dpi=300, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {pdf}")


# Appendix Fig. 18 uses the full grids of sat_n11 and multiplier_n45; main-text Fig. 5 uses the compact
# qram_n20 figure.  (The full qram_n20 grid is still written but no longer used by the paper.)
for c in ("sat_n11", "qram_n20", "multiplier_n45"):
    plot(c)
plot_compact("qram_n20")

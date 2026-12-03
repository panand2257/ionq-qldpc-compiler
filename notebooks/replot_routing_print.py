"""Redraw the routing heatmaps (paper Figs. 7, 20, 21) at print size from the saved JSONs (no pipeline re-run).

Same content as Section 10 of make_qldpc_pipeline_dp_asap_gridtrans_routing.py
(same rows, colour maps, number formats, dashed line, titles); only the figure
size and font sizes change, so the figure fits a two-column page at text width.
By default only the paper's grid is shown, beta in {2,4,16,32} and lambda in
{0, 0.01, 1}; --full-grid shows every beta and lambda in the JSON.  The colour
scale of each row spans the cells shown.

Usage: python replot_routing_print.py <out_dir> [--full-grid] [--circuits=a,b] [--single-p=P]
  default (no --circuits, no --single-p): exactly the paper's three figures,
      Fig. 7  qram_n20 at p=100 as a compact 2x2 grid in one column,
      Figs. 20, 21  sat_n11 and multiplier_n45 at both periods, full width
  --circuits=...      : those circuits at both periods, full width
  --single-p=P        : those circuits (default all three) at period P, 2x2
"""
import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = pathlib.Path(__file__).resolve().parent.parent / "final-report" / "routing-new-obj-v5"
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = pathlib.Path(ARGS[0]) if ARGS else SRC / "print"
OUT.mkdir(parents=True, exist_ok=True)
FULL_GRID = "--full-grid" in sys.argv
BETAS_SHOW = [2, 4, 16, 32]
LAMS_SHOW = [0, 0.01, 1]

ROWS = [
    (1, r"$\sum R_{meas}$", "inter-module PPM links",           "viridis_r", "{:.0f}", 1.0),
    (2, r"$\sum R_{circ}$", "inter-module CNOTs",               "magma_r",   "{:.0f}", 1.0),
    (0, r"$\sum S_\tau$",   "surgery space (thousands)",        "cividis",   "{:.1f}", 1e-3),
    (3, r"$T_{post}$",      "post-canon makespan (EC cycles)",  "Blues",     "{:.0f}", 1.0),
]
# print sizes (pt); the figure is drawn at its final size, 7 in wide
FIG_W, ROW_H = 7.0, (1.1 if FULL_GRID else 0.9)
FS_SUPTITLE, FS_TITLE, FS_LABEL, FS_TICK, FS_CELL = 8.5, 7, 7, 6, 5.5


def plot(circuit):
    d = json.loads((SRC / f"routing_{circuit}.json").read_text())
    cfg = d["config"]
    PERIODS, BETAS_ALL, LAMS_ALL = cfg["periods"], cfg["betas"], cfg["lam_facs"]
    if FULL_GRID:
        BETAS, LAM_FACS = BETAS_ALL, LAMS_ALL
    else:
        assert all(b in BETAS_ALL for b in BETAS_SHOW), BETAS_ALL
        BETAS = BETAS_SHOW
        LAM_FACS = [next(f for f in LAMS_ALL if math.isclose(f, x, abs_tol=1e-12)) for x in LAMS_SHOW]
    # per cell: (sum S_tau, sum R_meas, sum R_circ, post-canon makespan)
    cells = {(p, b): {f: tuple(d["grid"][f"{p},{b}"][format(f, "g")][:3])
                      + (d["makespan_post"][f"{p},{b}"][format(f, "g")],)
                      for f in LAM_FACS}
             for p in PERIODS for b in BETAS}

    nP = len(PERIODS)
    with plt.rc_context({k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}):
        fig, axes = plt.subplots(len(ROWS), nP, figsize=(FIG_W, ROW_H * len(ROWS) + 0.4), squeeze=False)
        for ri, (idx, sym, desc, cmap, fmt, scale) in enumerate(ROWS):
            allv = [cells[(p, b)][f][idx] * scale for p in PERIODS for b in BETAS for f in LAM_FACS]
            vmin, vmax = min(allv), max(allv)
            for ci, p in enumerate(PERIODS):
                ax = axes[ri][ci]
                Z = np.array([[cells[(p, b)][f][idx] * scale for f in LAM_FACS] for b in BETAS])
                im = ax.imshow(Z, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
                # per beta row: largest budget among occurring tiers, module-local
                # (base alpha) and module-crossing (beta * alpha)
                tt = d["tiers"][str(p)]
                d_loc = max(d["per_point"][f"{p},{BETAS_ALL[0]}"]["budgets_local"][str(t)] for t in tt) if tt else 0
                d_x = [max(d["per_point"][f"{p},{b}"]["budgets_cross"][str(t)] for t in tt) if tt else 0
                       for b in BETAS]
                fits = [b <= max(d_loc, D) for b, D in zip(BETAS, d_x)]
                ax.set_xticks(range(len(LAM_FACS)))
                ax.set_xticklabels([f"{f:g}" for f in LAM_FACS], fontsize=FS_TICK)
                ax.set_yticks(range(len(BETAS)))
                ax.set_yticklabels(BETAS, fontsize=FS_TICK)
                ax.tick_params(length=2, pad=1.5)
                if ri == len(ROWS) - 1:
                    ax.set_xlabel("$\\lambda$  (link price in units of $S_0$)", fontsize=FS_LABEL)
                if ci == 0:
                    ax.set_ylabel(r"$\beta$" + f"\n{sym}", fontsize=FS_LABEL)
                for i in range(len(BETAS) - 1):
                    if fits[i] and not fits[i + 1]:
                        ax.axhline(i + 0.5, color="#E45756", ls="--", lw=1.1)
                ax.set_title(f"{desc}, p={p}, F={cfg['F']}", fontsize=FS_TITLE, fontweight="bold", pad=3)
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
        fig.suptitle(f"Routing-aware canonicalization on the full pipeline: {circuit}, "
                     f"F={cfg['F']}, d={cfg['d']}, modules {d['module_sizes']}",
                     fontsize=FS_SUPTITLE, fontweight="bold", y=1.0, va="bottom")
        pdf = OUT / f"routing_{circuit}.pdf"
        fig.savefig(OUT / f"routing_{circuit}.png", dpi=200, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {pdf}")


def plot_single_period(circuit, p):
    """One factory period as a compact 2x2 grid (one panel per metric), sized for a single
    page column (3.4 in).  Same cells, colour maps, number formats and dashed-line rule as plot()."""
    d = json.loads((SRC / f"routing_{circuit}.json").read_text())
    cfg = d["config"]
    BETAS_ALL, LAMS_ALL = cfg["betas"], cfg["lam_facs"]
    assert p in cfg["periods"], cfg["periods"]
    if FULL_GRID:
        BETAS, LAM_FACS = BETAS_ALL, LAMS_ALL
    else:
        BETAS = BETAS_SHOW
        LAM_FACS = [next(f for f in LAMS_ALL if math.isclose(f, x, abs_tol=1e-12)) for x in LAMS_SHOW]
    cells = {b: {f: tuple(d["grid"][f"{p},{b}"][format(f, "g")][:3])
                 + (d["makespan_post"][f"{p},{b}"][format(f, "g")],)
                 for f in LAM_FACS}
             for b in BETAS}
    tt = d["tiers"][str(p)]
    d_loc = max(d["per_point"][f"{p},{BETAS_ALL[0]}"]["budgets_local"][str(t)] for t in tt) if tt else 0
    d_x = [max(d["per_point"][f"{p},{b}"]["budgets_cross"][str(t)] for t in tt) if tt else 0 for b in BETAS]
    fits = [b <= max(d_loc, D) for b, D in zip(BETAS, d_x)]
    titles = [r"(a) $\sum R_{\rm meas}$", r"(b) $\sum R_{\rm circ}$",
              r"(c) $\sum S_\tau$ (thousands)", r"(d) $T_{\rm post}$ (EC cycles)"]
    fs_title, fs_label, fs_tick, fs_cell = 7, 7, 6, 6
    with plt.rc_context({k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}):
        fig, axes = plt.subplots(2, 2, figsize=(3.4, 2.7))
        for k, (idx, sym, desc, cmap, fmt, scale) in enumerate(ROWS):
            ax = axes.flat[k]
            Z = np.array([[cells[b][f][idx] * scale for f in LAM_FACS] for b in BETAS])
            im = ax.imshow(Z, aspect="auto", origin="lower", cmap=cmap)
            ax.set_xticks(range(len(LAM_FACS)))
            ax.set_xticklabels([f"{f:g}" for f in LAM_FACS], fontsize=fs_tick)
            ax.set_yticks(range(len(BETAS)))
            ax.set_yticklabels(BETAS, fontsize=fs_tick)
            ax.tick_params(length=2, pad=1.5)
            if k >= 2:
                ax.set_xlabel(r"$\lambda$ (units of $S_0$)", fontsize=fs_label, labelpad=1)
            if k % 2 == 0:
                ax.set_ylabel(r"$\beta$", fontsize=fs_label, labelpad=1)
            for i in range(len(BETAS) - 1):
                if fits[i] and not fits[i + 1]:
                    ax.axhline(i + 0.5, color="#E45756", ls="--", lw=1.0)
            ax.set_title(titles[k], fontsize=fs_title, pad=2.5)
            for yy in range(Z.shape[0]):
                for xx in range(Z.shape[1]):
                    v = Z[yy, xx]
                    rgba = im.cmap(im.norm(v))
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    ax.text(xx, yy, fmt.format(v), ha="center", va="center", fontsize=fs_cell,
                            color="black" if lum > 0.5 else "white")
            cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.07)
            cb.ax.tick_params(labelsize=fs_tick - 0.5, length=1.5, pad=1)
            cb.outline.set_linewidth(0.4)
            for s in ax.spines.values():
                s.set_linewidth(0.5)
        fig.tight_layout(h_pad=0.5, w_pad=0.4, pad=0.2)
        pdf = OUT / f"routing_{circuit}.pdf"
        fig.savefig(OUT / f"routing_{circuit}.png", dpi=300, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {pdf}")


SINGLE_P = next((int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--single-p=")), None)
CIRCUITS = next((a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("--circuits=")), None)
if CIRCUITS is None and SINGLE_P is None:
    # the paper's three figures: Figs. 20, 21 with both periods at full width, Fig. 7 at p=100 in 2x2
    plot("sat_n11")
    plot("multiplier_n45")
    plot_single_period("qram_n20", 100)
else:
    for c in CIRCUITS or ["sat_n11", "qram_n20", "multiplier_n45"]:
        if SINGLE_P is None:
            plot(c)
        else:
            plot_single_period(c, SINGLE_P)

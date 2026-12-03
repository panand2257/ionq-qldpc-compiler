"""
Regenerate sweep1d figures from the v6 F-p heatmap sweep data (full pipeline at every point).
Copy of plot_sweep1d_figures.py; only the data/output folders and file names (_v6) differ.
Loads {circuit}_sweep1d.json, plots, saves PDF+PNG to the manuscript figures dir.

Usage:
    python -B notebooks/plot_sweep1d_figures_v6.py
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = Path(__file__).parent.parent / "final-report" / "v6" / "F-p-heatmap"
OUT_DIR    = Path(__file__).parent.parent / "final-report" / "v6" / "F-p-heatmap"
PAPER_DIR  = Path(__file__).parent.parent / "figures"

CIRCUITS = [
    ("sat_n11",        "sat\\_n11",        "small",  11),
    ("qram_n20",       "qram\\_n20",       "medium", 20),
    ("multiplier_n45", "multiplier\\_n45", "large",  45),
]

F_LOW, F_HIGH = 4, 10
F_STYLE = {
    F_LOW:  ('#54A24B', '#E45756', '#F58518'),
    F_HIGH: ('#4C78A8', '#9467BD', '#17BECF'),
}

# ── Global font sizes ─────────────────────────────────────────────────────────
FONTSIZE_LABEL  = 16
FONTSIZE_TITLE  = 17
FONTSIZE_TICK   = 14
FONTSIZE_LEGEND = 13
FONTSIZE_SUPTITLE = 17

# ── Plot each circuit ─────────────────────────────────────────────────────────
for name, tex_name, tier, n_qubits in CIRCUITS:
    json_path = DATA_DIR / f"{name}_sweep1d.json"
    if not json_path.exists():
        print(f"SKIP {name}: {json_path} not found")
        continue

    with open(json_path) as f:
        all_sweep = {int(k): v for k, v in json.load(f).items()}

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax1, ax2, ax3 = axes

    for F in [F_LOW, F_HIGH]:
        rows = all_sweep.get(F, [])
        if len(rows) < 2:
            continue
        ps       = [d['p']             for d in rows]
        makespan = [d['makespan']      for d in rows]
        tot_init = [d['total_init_sp'] for d in rows]
        tot_sel  = [d['total_sel_sp']  for d in rows]
        sp_reduc = [d['sp_reduc_pct']  for d in rows]
        c_sel, c_init, _ = F_STYLE[F]

        ax1.plot(ps, tot_init, 'o--', color=c_init, lw=1.4, ms=4,
                 label=f'F={F} initial', alpha=0.7)
        ax1.plot(ps, tot_sel,  'o-',  color=c_sel,  lw=1.8, ms=5,
                 label=f'F={F} optimized')
        ax1.fill_between(ps, tot_sel, tot_init, alpha=0.08, color=c_sel)

        ax2.plot(ps, sp_reduc, 'o-', color=c_sel, lw=1.8, ms=5, label=f'F={F}')

        ax3.plot(ps, makespan, 's-', color=c_sel, lw=1.8, ms=5, label=f'F={F}')

    all_ps = sorted({d['p'] for rows in all_sweep.values() for d in rows})

    ax1.set_xlabel("Factory period  p  (EC cycles)", fontsize=FONTSIZE_LABEL)
    ax1.set_ylabel("Total heuristic space cost",      fontsize=FONTSIZE_LABEL)
    ax1.set_title("Total Space Cost vs p",            fontsize=FONTSIZE_TITLE, fontweight='bold')
    ax1.legend(fontsize=FONTSIZE_LEGEND, ncol=2)
    ax1.set_xticks(all_ps)
    ax1.tick_params(axis='both', labelsize=FONTSIZE_TICK)
    ax1.tick_params(axis='x', labelrotation=45)
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Factory period  p  (EC cycles)", fontsize=FONTSIZE_LABEL)
    ax2.set_ylabel("Space reduction  (%)",            fontsize=FONTSIZE_LABEL)
    ax2.set_title("Space Reduction vs p",             fontsize=FONTSIZE_TITLE, fontweight='bold')
    ax2.set_xticks(all_ps)
    ax2.tick_params(axis='both', labelsize=FONTSIZE_TICK)
    ax2.tick_params(axis='x', labelrotation=45)
    ax2.grid(axis='y', alpha=0.3)
    ax2.legend(fontsize=FONTSIZE_LEGEND, loc='upper left')

    ax3.set_xlabel("Factory period  p  (EC cycles)", fontsize=FONTSIZE_LABEL)
    ax3.set_ylabel("Adjusted makespan  (EC cycles)",  fontsize=FONTSIZE_LABEL)
    ax3.set_title("Adjusted Makespan vs p",           fontsize=FONTSIZE_TITLE, fontweight='bold')
    ax3.legend(fontsize=FONTSIZE_LEGEND)
    ax3.set_xticks(all_ps)
    ax3.tick_params(axis='both', labelsize=FONTSIZE_TICK)
    ax3.tick_params(axis='x', labelrotation=45)
    ax3.grid(alpha=0.3)

    fig.suptitle(
        f"{n_qubits}-qubit circuit  (F={F_LOW} vs F={F_HIGH} factories)",
        fontsize=FONTSIZE_SUPTITLE, fontweight='bold', y=1.02,
    )
    plt.tight_layout()

    for dest in [OUT_DIR, PAPER_DIR]:
        pdf = dest / f"{name}_sweep1d_v6.pdf"
        png = dest / f"{name}_sweep1d_v6.png"
        fig.savefig(pdf, bbox_inches='tight')
        fig.savefig(png, dpi=150, bbox_inches='tight')
        print(f"Saved: {pdf}")

    plt.close(fig)


# ── Combined 2x2 figure per circuit (paper): sweep panels (a)-(c) + Pareto (d) ──
# (a) total surgery space before/after canonicalization vs p, (b) space reduction vs p,
# (c) post-canon makespan vs p, all for F in {F_LOW, F_HIGH} from {circuit}_sweep1d.json;
# (d) optimized space vs post-canon makespan for every F in {circuit}_sweep2d.json, one curve
# per F with p increasing along it, logarithmic makespan axis.  Drawn at print size (7 in wide),
# one colour per F in all four panels.  Writes {circuit}_sweep_pareto_v6.pdf/.png.
F_COLOR = {1: '#B279A2', 4: '#54A24B', 6: '#F58518', 8: '#72B7B2', 10: '#4C78A8'}
FS_TITLE_C, FS_LABEL_C, FS_TICK_C, FS_LEG_C, FS_ANNOT_C = 8, 7.5, 6.5, 6.5, 6


def plot_combined(name):
    with open(DATA_DIR / f"{name}_sweep1d.json") as f:
        sweep = {int(k): v for k, v in json.load(f).items()}
    with open(DATA_DIR / f"{name}_sweep2d.json") as f:
        grid = list(json.load(f).values())
    with plt.rc_context({'font.size': FS_TICK_C}):
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6))
        (ax_s, ax_r), (ax_m, ax_p) = axes
        all_ps = sorted({d['p'] for rows in sweep.values() for d in rows})
        for F in (F_LOW, F_HIGH):
            rows = sorted(sweep.get(F, []), key=lambda d: d['p'])
            ps = [d['p'] for d in rows]
            col = F_COLOR[F]
            ax_s.plot(ps, [d['total_init_sp'] / 1e3 for d in rows], '--', color=col, lw=1.1, alpha=0.75,
                      label=f'$F={F}$, before')
            ax_s.plot(ps, [d['total_sel_sp'] / 1e3 for d in rows], 'o-', color=col, lw=1.4, ms=3,
                      label=f'$F={F}$, after')
            ax_r.plot(ps, [d['sp_reduc_pct'] for d in rows], 'o-', color=col, lw=1.4, ms=3, label=f'$F={F}$')
            ax_m.plot(ps, [d['makespan'] for d in rows], 's-', color=col, lw=1.4, ms=3, label=f'$F={F}$')
        for F in sorted({d['F'] for d in grid}):
            pts = sorted((d for d in grid if d['F'] == F), key=lambda d: d['p'])
            xs, ys = [d['makespan'] for d in pts], [d['total_sel_sp'] / 1e3 for d in pts]
            ax_p.plot(xs, ys, 'o-', color=F_COLOR.get(F, '#333333'), lw=1.3, ms=3,
                      markeredgecolor='#333', markeredgewidth=0.3, label=f'$F={F}$', zorder=3)
            if F == 1:  # label a few periods; 80 and 100 would collide on the log axis
                for x, y, d in zip(xs, ys, pts):
                    if d['p'] in (20, 40, 60, 120):
                        ax_p.annotate(f"$p$={d['p']}", (x, y), textcoords='offset points', xytext=(0, 4),
                                      fontsize=FS_ANNOT_C, color=F_COLOR[1], ha='center')
        for ax in (ax_s, ax_r, ax_m):
            ax.set_xticks(all_ps)
            ax.set_xlabel('Factory period $p$ (EC cycles)', fontsize=FS_LABEL_C, labelpad=1.5)
        ax_s.set_ylabel('Surgery space (thousands)', fontsize=FS_LABEL_C)
        ax_r.set_ylabel(r'Space reduction $\Delta_{\rm space}$ (%)', fontsize=FS_LABEL_C)
        ax_m.set_ylabel(r'$T_{\rm post}$ (EC cycles)', fontsize=FS_LABEL_C)
        ax_p.set_xscale('log')
        ax_p.set_xlabel(r'Post-canon makespan $T_{\rm post}$ (EC cycles)', fontsize=FS_LABEL_C, labelpad=1.5)
        ax_p.set_ylabel('Surgery space (thousands)', fontsize=FS_LABEL_C)
        titles = ['(a) Surgery space', '(b) Space reduction', '(c) Post-canon makespan',
                  '(d) Space-makespan trade-off']
        for ax, t in zip((ax_s, ax_r, ax_m, ax_p), titles):
            ax.set_title(t, fontsize=FS_TITLE_C, fontweight='bold', pad=3)
            ax.tick_params(labelsize=FS_TICK_C, length=2.5, pad=1.5)
            ax.grid(alpha=0.3, lw=0.5)
            for s in ax.spines.values():
                s.set_linewidth(0.6)
        ax_s.legend(fontsize=FS_LEG_C, ncol=2, loc='upper right', bbox_to_anchor=(1.0, 0.88),
                    frameon=False, handlelength=2.2, columnspacing=0.8)
        ax_r.legend(fontsize=FS_LEG_C, loc='lower right', frameon=False)
        ax_m.legend(fontsize=FS_LEG_C, loc='upper left', frameon=False)
        ax_p.legend(fontsize=FS_LEG_C, ncol=3, loc='lower left', frameon=False, columnspacing=0.8)
        fig.tight_layout(h_pad=0.8, w_pad=1.2, pad=0.3)
        for dest in [OUT_DIR, PAPER_DIR]:
            fig.savefig(dest / f"{name}_sweep_pareto_v6.pdf", bbox_inches='tight')
            fig.savefig(dest / f"{name}_sweep_pareto_v6.png", dpi=200, bbox_inches='tight')
        print(f"Saved: {PAPER_DIR / f'{name}_sweep_pareto_v6.pdf'}")
        plt.close(fig)


def plot_combined_column(name):
    """Same four panels as plot_combined, sized for one page column (3.4 in): one shared legend above
    the panels (colour = F, dashed = before / solid = after canonicalization), short axis labels.
    Writes {circuit}_sweep_pareto_col_v6.pdf/.png (main-text Fig. 4 uses the qram_n20 one)."""
    import matplotlib.lines as mlines
    with open(DATA_DIR / f"{name}_sweep1d.json") as f:
        sweep = {int(k): v for k, v in json.load(f).items()}
    with open(DATA_DIR / f"{name}_sweep2d.json") as f:
        grid = list(json.load(f).values())
    fs_t, fs_l, fs_k, fs_g, fs_a = 6.5, 6.5, 5.5, 6, 5
    lw, ms = 1.0, 2.2
    with plt.rc_context({'font.size': fs_k}):
        fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.15))
        (ax_s, ax_r), (ax_m, ax_p) = axes
        all_ps = sorted({d['p'] for rows in sweep.values() for d in rows})
        for F in (F_LOW, F_HIGH):
            rows = sorted(sweep.get(F, []), key=lambda d: d['p'])
            ps, col = [d['p'] for d in rows], F_COLOR[F]
            ax_s.plot(ps, [d['total_init_sp'] / 1e3 for d in rows], '--', color=col, lw=0.9, alpha=0.8)
            ax_s.plot(ps, [d['total_sel_sp'] / 1e3 for d in rows], 'o-', color=col, lw=lw, ms=ms)
            ax_r.plot(ps, [d['sp_reduc_pct'] for d in rows], 'o-', color=col, lw=lw, ms=ms)
            ax_m.plot(ps, [d['makespan'] for d in rows], 's-', color=col, lw=lw, ms=ms)
        F_all = sorted({d['F'] for d in grid})
        for F in F_all:
            pts = sorted((d for d in grid if d['F'] == F), key=lambda d: d['p'])
            xs, ys = [d['makespan'] for d in pts], [d['total_sel_sp'] / 1e3 for d in pts]
            ax_p.plot(xs, ys, 'o-', color=F_COLOR.get(F, '#333333'), lw=lw, ms=ms,
                      markeredgecolor='#333', markeredgewidth=0.25, zorder=3)
            if F == 1:
                for x, y, d in zip(xs, ys, pts):
                    if d['p'] in (20, 120):
                        ax_p.annotate(f"$p$={d['p']}", (x, y), textcoords='offset points', xytext=(0, 3),
                                      fontsize=fs_a, color=F_COLOR[1], ha='center')
        for ax in (ax_s, ax_r, ax_m):
            ax.set_xticks(all_ps)
            ax.set_xlabel('$p$ (EC cycles)', fontsize=fs_l, labelpad=1)
        ax_s.set_ylabel('Space ($10^3$)', fontsize=fs_l, labelpad=1.5)
        ax_r.set_ylabel(r'$\Delta_{\rm space}$ (%)', fontsize=fs_l, labelpad=1.5)
        ax_m.set_ylabel(r'$T_{\rm post}$ (EC cycles)', fontsize=fs_l, labelpad=1.5)
        ax_p.set_xscale('log')
        ax_p.set_xlabel(r'$T_{\rm post}$ (EC cycles)', fontsize=fs_l, labelpad=1)
        ax_p.set_ylabel('Space ($10^3$)', fontsize=fs_l, labelpad=1.5)
        titles = ['(a) Surgery space', '(b) Space reduction', '(c) Makespan', '(d) Space vs makespan']
        for ax, t in zip((ax_s, ax_r, ax_m, ax_p), titles):
            ax.set_title(t, fontsize=fs_t, fontweight='bold', pad=2)
            ax.tick_params(labelsize=fs_k, length=2, pad=1, width=0.5)
            ax.tick_params(which='minor', length=1.2, width=0.4)
            ax.grid(alpha=0.3, lw=0.4)
            for s in ax.spines.values():
                s.set_linewidth(0.5)
        f_handles = [mlines.Line2D([], [], color=F_COLOR.get(F, '#333333'), marker='o', ms=ms, lw=lw,
                                   label=f'$F={F}$') for F in F_all]
        style_handles = [mlines.Line2D([], [], color='#555555', ls='--', lw=0.9, label='before canonicalization'),
                         mlines.Line2D([], [], color='#555555', ls='-', lw=lw, label='after canonicalization')]
        fig.tight_layout(h_pad=0.4, w_pad=0.5, pad=0.2, rect=(0, 0, 1, 0.88))
        leg_kw = dict(loc='upper center', fontsize=fs_g, frameon=False, handlelength=1.8,
                      columnspacing=1.0, handletextpad=0.4)
        fig.legend(handles=f_handles, ncol=len(f_handles), bbox_to_anchor=(0.5, 1.0), **leg_kw)
        fig.legend(handles=style_handles, ncol=2, bbox_to_anchor=(0.5, 0.955), **leg_kw)
        for dest in [OUT_DIR, PAPER_DIR]:
            fig.savefig(dest / f"{name}_sweep_pareto_col_v6.pdf", bbox_inches='tight')
            fig.savefig(dest / f"{name}_sweep_pareto_col_v6.png", dpi=300, bbox_inches='tight')
        print(f"Saved: {PAPER_DIR / f'{name}_sweep_pareto_col_v6.pdf'}")
        plt.close(fig)


for name, _, _, _ in CIRCUITS:
    plot_combined(name)
    plot_combined_column(name)

print("Done.")

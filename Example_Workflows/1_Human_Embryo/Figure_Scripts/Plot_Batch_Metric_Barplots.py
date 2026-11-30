"""One barplot per dataset mixing metric, with one bar per embedding condition.

    Barplot_batch_ASW_within_tp.png      batch ASW within timepoint
    Barplot_batch_ASW.png                batch ASW over all cells
    Barplot_batch_ASW_within_state.png   batch ASW within cell state
    Barplot_iLISI_within_tp.png          iLISI within timepoint
    Barplot_kBET_within_tp.png           kBET acceptance within timepoint
    Barplot_custom.png                   the bounded score of Mixing_Scores_3way.csv, within timepoint

Baselines differ by metric and are set to the statistic's own floor rather than to zero:
iLISI's floor is 1 (a neighbourhood containing only the cell's own dataset), so the axis starts
at 1; ASW and kBET are proportions and start at 0. The bounded score is centred on 0, which is
chance.

Reads   Standard_Metrics.csv, Mixing_Scores_3way.csv
Writes  Figure_Panels/Barplot_<metric>.png (six metrics)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

S = pd.read_csv(result("Standard_Metrics.csv")).set_index("condition")
M = pd.read_csv(result("Mixing_Scores_3way.csv"))
M = M[M.dataset == "__ALL__"].set_index("condition")
S["custom"] = M["segregation_timepoint"]

LEFT, NAME_FS, CFG_FS = 0.455, 11.0, 7.6
EXCLUDE = {"2_scanpy750_raw_corr"}
SHORT = {
 "1_scanpy750_ESS_corr":     "ESFS\n(750 HVG + ESS Gene Filter + Correlation)",
 "3_scanpy750_raw_pca":      "Scanpy\n(750 HVG + PCA + Euclidean)",
 "4_scanpy750_ESS_pca":      "Scanpy\n(750 HVG + ESS Gene Filter + PCA + Euclidean)",
 "5_seurat750_raw_pca":      "Seurat\n(750 HVG + PCA + Euclidean)",
 "6_seurat750_ESS_pca":      "Seurat\n(750 HVG + ESS Gene Filter + PCA + Euclidean)",
 "7_scanpy3000_default":     "Scanpy\n(3000 HVG + PCA + Euclidean)",
 "8_seurat3000_default":     "Seurat\n(3000 HVG + PCA + Euclidean)",
 "9_scanpy3000_harmony":     "Scanpy\n(3000 HVG + PCA + Euclidean + Harmony)",
 "10_seurat3000_integrated": "Seurat\n(3000 HVG + PCA + Euclidean + IntegrateData)",
}
def block(t):
    if "harmony" in t or "integrated" in t: return 2
    if "ESS" in t: return 1
    return 0
BCOL = {0: "#1F77B4", 1: "#D62728", 2: "#2CA02C"}
# Vertical order of the three colour blocks, per metric. block() returns 0 blue, 1 red,
# 2 green; the value here is that block's position from the top. The ASW barplots are ordered
# red, green, blue; the others blue, red, green.
ASW_COLS = ("batch_ASW", "batch_ASW_within_tp", "batch_ASW_within_state")
BLOCK_ORDER = {c: {1: 0, 2: 1, 0: 2} for c in ASW_COLS}

#        column,                 title,                      baseline, better, caption
SPECS = [("custom",              "Dataset mixing (timepoint-conditioned)", 0.0, "lower",
          "1 = fully segregated    ·    0 = mixed as well as the data allows\n"
          "below 0 = over-corrected, cells pushed further apart than chance"),
         ("iLISI_within_tp",     "iLISI (timepoint-conditioned)",          1.0, "higher",
          "effective number of datasets in each cell's neighbourhood\n"
          "1 = only its own study nearby    ·    8 = all studies equally represented"),
         ("batch_ASW_within_tp", "Batch Average Silhouette Width\n(timepoint-conditioned)", 0.0, "higher",
          "1 - |silhouette(dataset)|, averaged over cells\n"
          "1 = datasets form no separate clusters    ·    0 = datasets fully separated"),
         ("batch_ASW",            "Batch Average Silhouette Width\n(unconditioned)", 0.0, "higher",
          "1 - |silhouette(dataset)|, averaged over cells\n"
          "1 = datasets form no separate clusters    \u00b7    0 = datasets fully separated"),
         ("batch_ASW_within_state", "Batch Average Silhouette Width\n(cell-state-conditioned)", 0.0, "higher",
          "1 - |silhouette(dataset)|, averaged over cells\n"
          "1 = datasets form no separate clusters    \u00b7    0 = datasets fully separated"),
         ("kBET_within_tp",      "kBET acceptance (timepoint-conditioned)", 0.0, "higher",
          "fraction of cells whose local batch composition is NOT rejected (alpha = 0.05)\n"
          "simplified implementation - see note in Comparisons/08_Standard_Metrics.py")]

for col, title, base, better, caption in SPECS:
    rank = BLOCK_ORDER.get(col, {0: 0, 1: 1, 2: 2})
    tags = sorted([t for t in S.index if t not in EXCLUDE],
                  key=lambda t: (rank[block(t)], -S.loc[t, col]))
    vals = [S.loc[t, col] for t in tags]
    fig, ax = plt.subplots(figsize=(6.0, 6.6))
    ax.barh(range(len(tags)), [v - base for v in vals], left=base,
            color=[BCOL[block(t)] for t in tags], edgecolor="black", linewidth=0.7)
    for i in range(1, len(tags)):
        if block(tags[i]) != block(tags[i - 1]):
            ax.axhline(i - 0.5, color="black", lw=1.0, ls="--", alpha=0.5)
    ax.axvline(base, color="black", lw=1.0)
    ax.set_yticks(range(len(tags))); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlabel("")
    ax.grid(alpha=0.25, axis="x"); ax.tick_params(axis="x", labelsize=8.5)
    lo = min(min(vals), base); hi = max(max(vals), base)
    pad = 0.06 * (hi - lo if hi > lo else 1)
    ax.set_xlim(lo - pad, hi + pad)
    # The legend is placed BELOW the axes rather than in a corner. At ~1.7 in wide it needs
    # roughly half the plotting width in data units, and on several of these metrics no corner
    # has that much clear space, so any in-axes placement overlaps a bar on at least one figure.
    fig.text(0.5, 0.172, f"{title.split(chr(10))[0].split(' (')[0]}   ({better} is better)",
             ha="center", va="top", fontsize=10.5)
    fig.legend(handles=[Patch(facecolor=BCOL[0], edgecolor="black", label="no batch correction"),
                        Patch(facecolor=BCOL[1], edgecolor="black", label="ESS gene filtering"),
                        Patch(facecolor=BCOL[2], edgecolor="black", label="batch integration")],
               fontsize=8.5, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.108), ncol=3, columnspacing=1.6, handletextpad=0.6)
    fig.subplots_adjust(left=LEFT, right=0.985, top=0.905, bottom=0.255)
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    for i, t in enumerate(tags):
        head, _, tail = SHORT[t].partition("\n")
        fig.text(LEFT / 2, i - 0.17, head, transform=tr, ha="center", va="center",
                 fontsize=NAME_FS, fontweight="bold")
        fig.text(LEFT / 2, i + 0.21, tail, transform=tr, ha="center", va="center", fontsize=CFG_FS)
    fig.canvas.draw()
    ax_w_in = ax.get_window_extent().width / fig.dpi
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    VFS = 8.5
    for i, v in enumerate(vals):
        txt = f"{v:.3f}"
        need = len(txt) * 0.78 * VFS / 72.0 + 0.08
        off = 0.012 * span
        if (abs(v - base) / span) * ax_w_in > need:
            ax.text(v - off if v >= base else v + off, i, txt, va="center",
                    ha="right" if v >= base else "left", fontsize=VFS, color="white")
        else:
            ax.text(v + off if v >= base else v - off, i, txt, va="center",
                    ha="left" if v >= base else "right", fontsize=VFS, color="black")
    for j, tl in enumerate(title.split("\n")):
        fig.text(0.5, 0.973 - j * 0.040, tl, ha="center", va="top", fontsize=14.5)
    for j, line in enumerate(caption.split("\n")):
        fig.text(0.5, 0.068 - j * 0.034, line, ha="center", va="top", fontsize=9)
    fig.savefig(out("Figure_Panels", f"Barplot_{col}.png"), dpi=300, facecolor="white"); plt.close(fig)
    print(f"wrote Outputs/Figure_Panels/Barplot_{col}.png")

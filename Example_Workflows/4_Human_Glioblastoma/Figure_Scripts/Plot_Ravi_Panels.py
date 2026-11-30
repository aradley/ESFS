"""The batch average silhouette width panel and the program Moran's I panels of the glioblastoma
supplement, drawn from the CSVs the metric scripts write.

Drawing only: every number comes from a CSV, nothing is recomputed, so this runs in seconds.

Published panels:
    batch_asw.csv                             -> Batch_ASW.png
    program_autocorrelation.csv               -> Paper_Program_CrossTumour_Moran.png
    program_autocorrelation_geneclusters.csv  -> Paper_GeneClusters_Moran_Within_Across.png

Three further panels are drawn from the same CSVs and are not in the published figures:
Paper_Program_CrossTumour_Moran_Density.png (the cross-tumour panel with UMAP-density weights),
Paper_GeneClusters_CrossTumour_Moran.png (the cross-tumour rows of the gene cluster panel alone)
and Paper_ES_GSS_CrossTumour_Moran.png (all 6000 HVGs against the ES-GSS genes).

Batch_ASW: three colour blocks, red (ES batch gene filtering) above green (batch integration) above
blue (no batch correction), bars sorted within a block. A condition that has not been scored is
left out and named on the console.

The Moran's I panels share one canvas, one fixed axes rectangle and a two-line title. Rows are the
five Ravi et al. 2022 programs in the order of the program panels.

Reads:  batch_asw.csv (Batch_ASW.py --merge), program_autocorrelation.csv
        (Program_Autocorrelation.py --merge), program_autocorrelation_geneclusters.csv
        (GeneCluster_Autocorrelation.py --merge), Scanpy_HVG_Ranking.csv, ES_GSS_Genes.npy,
        ESFS_Top_ESS_Genes.npy
Writes: Outputs/Figure_Panels/

    python Figure_Scripts/Plot_Ravi_Panels.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

N_GSS = len(np.load(result("ES_GSS_Genes.npy"), allow_pickle=True))
N_TOP = len(np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True))
PROGRAMS = ["Radial glia", "Reactive immune", "Regional NPC", "Regional OPC", "Reactive hypoxia"]


# ======================================================================== batch ASW
def batch_asw():
    S = pd.read_csv(result("batch_asw.csv")).set_index("condition")
    R = pd.read_csv(result("Scanpy_HVG_Ranking.csv"))
    n_scanpy = int(R["highly_variable"].astype(bool).sum())
    SHORT = {
        "ESFS":                 f"ESFS\n({N_TOP} HVG + ESS Gene Filter + ES-GSS + Correlation)",
        "Scanpy_6000HVG_ESS":   f"Scanpy\n({N_TOP} HVG + ESS Gene Filter + PCA + Euclidean)",
        "Seurat_6000HVG_ESS":   f"Seurat\n({N_TOP} HVG + ESS Gene Filter + PCA + Euclidean)",
        "Scanpy_Harmony":       f"Scanpy\n({n_scanpy} HVG + PCA + Euclidean + Harmony)",
        "Seurat_IntegrateData": "Seurat\n(3000 HVG + PCA + Euclidean + IntegrateData)",
        "Seurat_IntegrateData_RPCA": "Seurat\n(3000 HVG + PCA + Euclidean + IntegrateData, RPCA)",
        "Scanpy_6000HVG":       f"Scanpy\n({N_TOP} HVG + PCA + Euclidean)",
        "Seurat_6000HVG":       f"Seurat\n({N_TOP} HVG + PCA + Euclidean)",
        "Scanpy_default":       f"Scanpy\n({n_scanpy} HVG + PCA + Euclidean)",
        "Seurat_default":       "Seurat\n(2000 HVG + PCA + Euclidean)",
    }
    missing = [t for t in SHORT if t not in S.index]
    if missing:
        print("batch ASW: not yet scored, left out:", ", ".join(missing))
    BLOCK = {"ESS gene filtering": 0, "batch integration": 1, "no batch correction": 2}
    BCOL = {0: "#D62728", 1: "#2CA02C", 2: "#1F77B4"}
    tags = sorted([t for t in SHORT if t in S.index],
                  key=lambda t: (BLOCK[S.loc[t, "block"]], -S.loc[t, "batch_ASW"]))
    vals = [S.loc[t, "batch_ASW"] for t in tags]
    blocks = [BLOCK[S.loc[t, "block"]] for t in tags]

    LEFT, NAME_FS, CFG_FS, VFS, base = 0.455, 11.0, 7.6, 8.5, 0.0
    fig, ax = plt.subplots(figsize=(6.0, 6.6))
    ax.barh(range(len(tags)), vals, left=base, color=[BCOL[b] for b in blocks],
            edgecolor="black", linewidth=0.7)
    for i in range(1, len(tags)):
        if blocks[i] != blocks[i - 1]:
            ax.axhline(i - 0.5, color="black", lw=1.0, ls="--", alpha=0.5)
    ax.axvline(base, color="black", lw=1.0)
    ax.set_yticks(range(len(tags))); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.grid(alpha=0.25, axis="x"); ax.tick_params(axis="x", labelsize=8.5)
    hi = max(max(vals), base)
    ax.set_xlim(base - 0.06 * hi, hi * 1.06)
    fig.text(0.5, 0.172, "Batch Average Silhouette Width   (higher is better)",
             ha="center", va="top", fontsize=10.5)
    fig.legend(handles=[Patch(facecolor=BCOL[2], edgecolor="black", label="no batch correction"),
                        Patch(facecolor=BCOL[0], edgecolor="black", label="ESS gene filtering"),
                        Patch(facecolor=BCOL[1], edgecolor="black", label="batch integration")],
               fontsize=8.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.108),
               ncol=3, columnspacing=1.6, handletextpad=0.6)
    ### top 0.885 rather than the embryo figure's 0.905: its second title line sat on the frame
    fig.subplots_adjust(left=LEFT, right=0.985, top=0.885, bottom=0.255)
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    names = []
    for i, t in enumerate(tags):
        head, _, tail = SHORT[t].partition("\n")
        names.append(fig.text(LEFT / 2, i - 0.17, head, transform=tr, ha="center", va="center",
                              fontsize=NAME_FS, fontweight="bold"))
        names.append(fig.text(LEFT / 2, i + 0.21, tail, transform=tr, ha="center", va="center",
                              fontsize=CFG_FS))
    ### the configuration lines here are longer than the embryo figure's ("+ ES-GSS"), so the
    ### label column is sized from the MEASURED widest line. The axes keep the embryo figure's
    ### physical width, so the bars stay comparable between the two figures; only the label
    ### column grows, and the figure with it.
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    need = max(t.get_window_extent(rend).width for t in names) / fig.dpi + 0.2
    w0 = fig.get_size_inches()[0]
    ax_w, right_in = (0.985 - LEFT) * w0, 0.015 * w0
    if need > LEFT * w0:
        w1 = need + ax_w + right_in
        fig.set_size_inches(w1, fig.get_size_inches()[1])
        LEFT = need / w1
        fig.subplots_adjust(left=LEFT, right=1 - right_in / w1)
        for t in names:
            t.set_x(LEFT / 2)
    fig.canvas.draw()
    ax_w_in = ax.get_window_extent().width / fig.dpi
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for i, v in enumerate(vals):
        txt = f"{v:.3f}"
        inside = (abs(v - base) / span) * ax_w_in > len(txt) * 0.78 * VFS / 72.0 + 0.08
        ax.text(v - 0.012 * span if inside else v + 0.012 * span, i, txt, va="center",
                ha="right" if inside else "left", fontsize=VFS,
                color="white" if inside else "black")
    for j, tl in enumerate(["Batch Average Silhouette Width", "(tumour sample as batch)"]):
        fig.text(0.5, 0.973 - j * 0.040, tl, ha="center", va="top", fontsize=14.5)
    for j, line in enumerate(["1 - |silhouette(tumour sample)|, averaged over spots",
                              "1 = tumours form no separate clusters    ·    "
                              "0 = tumours fully separated"]):
        fig.text(0.5, 0.068 - j * 0.034, line, ha="center", va="top", fontsize=9)
    fig.savefig(out("Figure_Panels", "Batch_ASW.png"), dpi=300, facecolor="white")
    plt.close(fig)
    print("written: Batch_ASW.png")


# ======================================================================== Moran's I panels
FIGSIZE, DPI = (6.6, 5.6), 400
RECT = dict(left=0.205, right=0.975, top=0.880, bottom=0.215)
TITLE_WRAP = 52
TICK, TITLE, LEG, PCT = 9, 11, 9, 8.5
METHODS = ["Seurat", "Scanpy", "ESFS"]
COL_M = {"Seurat": "#C44E52", "Scanpy": "#DD8452", "ESFS": "#4C72B0"}
COL_S = {"full": "#C44E52", "reduced": "#4C72B0"}


def two_line(title):
    """Exactly two lines, so every panel's title block is the same height."""
    t = textwrap.fill(title, TITLE_WRAP)
    assert t.count("\n") <= 1, f"title wraps past two lines: {title}"
    return t if "\n" in t else t + "\n"


def finish(ax, labels, title, handles, name, xlabel="mean neighbour purity (read-depth-weighted)",
           xmin=0.0, ncol=None):
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=TICK)
    ax.set_xlabel(xlabel, fontsize=TICK + 1)
    ax.tick_params(axis="x", labelsize=TICK)
    ax.set_title(two_line(title), fontsize=TITLE, loc="left")
    ### more than four entries do not fit one row at this width: wrap onto two rows
    ax.legend(handles=handles, fontsize=LEG, frameon=False,
              ncol=ncol or (len(handles) if len(handles) <= 4 else (len(handles) + 1) // 2),
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(xmin, None)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.figure.subplots_adjust(**RECT)
    ### the program names are longer than the neural tube domain names the RECT was fitted to, so
    ### the left edge is moved to clear the MEASURED widest tick label. Both glioblastoma panels
    ### carry the same labels, so they still get the same axes rectangle as each other.
    ax.figure.canvas.draw()
    r = ax.figure.canvas.get_renderer()
    fig_w = ax.figure.get_window_extent(r).width
    widest = max(t.get_window_extent(r).width for t in ax.get_yticklabels()) / fig_w
    ax.figure.subplots_adjust(left=max(RECT["left"], widest + 0.035))
    ### widen the x limit to the measured right edge of the widest percentage label
    ax.figure.canvas.draw()
    right = max([ax.transData.inverted().transform((t.get_window_extent(r).x1, 0))[0]
                 for t in ax.texts] + [ax.get_xlim()[1]])
    ax.set_xlim(xmin, right * 1.01)
    plt.savefig(out("Figure_Panels", name + ".png"), dpi=DPI, facecolor="white")
    plt.close()
    print("written:", name + ".png")


def moran_panel(spaces, labels, colours, name, title, k=50, weighting="count",
                csv="program_autocorrelation.csv"):
    """Cross-tumour Moran's I at one graph scale, dumbbell format. The null tick is the permutation
    mean (about 0); the label is the last space minus the best of the others."""
    R = pd.read_csv(result(csv))
    R = R[(R.weighting == weighting) & (R.k == k)]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    lo = 0.0
    for i, prog in enumerate(PROGRAMS):
        D = R[R.program == prog].set_index("space")
        vals = [D.loc[s, "I_cross"] for s in spaces]
        null = float(D["null_cross_mean"].mean())
        lo = min(lo, min(vals))
        ax.plot([min(vals), max(vals)], [i, i], color="#999999", lw=1.6, zorder=1)
        ax.scatter(null, i, marker="|", s=90, color="#444444", zorder=3, linewidth=1.3)
        for s, c in zip(spaces, colours):
            ax.scatter(D.loc[s, "I_cross"], i, s=52, color=c, zorder=2, edgecolor="black", linewidth=0.4)
        gap = vals[-1] - max(vals[:-1])
        ax.text(max(vals + [null]) + 0.012, i, f"{gap:+.2f}", va="center", fontsize=PCT,
                fontweight="bold" if gap > 0.05 else "normal")
    ax.axvline(0, color="black", lw=0.6)
    handles = [plt.Line2D([], [], marker="o", lw=0, color=c, label=l) for c, l in zip(colours, labels)]
    handles.append(plt.Line2D([], [], marker="|", lw=0, color="#444444", label="permutation null"))
    finish(ax, PROGRAMS, title, handles, name,
           xlabel=f"cross-tumour Moran's I (n_neighbors = {k}, "
                  + ("read-depth-weighted)" if weighting == "count" else "UMAP-density-weighted)"),
           xmin=min(0.0, lo - 0.02))


def moran_panel_within_across(spaces, labels, colours, name, title, k=50, weighting="count",
                               csv="program_autocorrelation_geneclusters.csv"):
    """The gene-cluster comparison with both parts of the sharing, two rows per program:
      squares  tumour-centred Moran's I (I_tc): each score minus its tumour's mean, so tumour identity
               earns nothing -- how far neighbours share a program beyond which tumour they come from
      circles  cross-tumour Moran's I (I_cross): the part carried by neighbour pairs from two tumours
    The label on each row is the last space minus the best of the others; the null tick (cross rows only)
    is the permutation mean. Same size and fonts as moran_panel, so it can take that panel's place."""
    R = pd.read_csv(result(csv))
    R = R[(R.weighting == weighting) & (R.k == k)]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    lo = 0.0
    for i, prog in enumerate(PROGRAMS):
        D = R[R.program == prog].set_index("space")
        for col, dy, mk in [("I_tc", -0.2, "s"), ("I_cross", 0.2, "o")]:
            vals = [D.loc[s, col] for s in spaces]
            lo = min(lo, min(vals))
            y = i + dy
            ax.plot([min(vals), max(vals)], [y, y], color="#999999", lw=1.4, zorder=1)
            if col == "I_cross":
                ax.scatter(float(D["null_cross_mean"].mean()), y, marker="|", s=70, color="#444444", zorder=3, linewidth=1.2)
            for s_, c in zip(spaces, colours):
                ax.scatter(D.loc[s_, col], y, s=40, marker=mk, color=c, zorder=2, edgecolor="black", linewidth=0.4)
            gap = vals[-1] - max(vals[:-1])
            ax.text(max(vals) + 0.012, y, f"{gap:+.2f}", va="center", fontsize=PCT - 1,
                    fontweight="bold" if gap > 0.05 else "normal")
    ax.axvline(0, color="black", lw=0.6)
    handles = [plt.Line2D([], [], marker="o", lw=0, color=c, label=l) for c, l in zip(colours, labels)]
    handles += [plt.Line2D([], [], marker="s", lw=0, color="#777777", markeredgecolor="black", label="tumour-centred"),
                plt.Line2D([], [], marker="o", lw=0, color="#777777", markeredgecolor="black", label="cross-tumour"),
                plt.Line2D([], [], marker="|", lw=0, color="#444444", label="permutation null")]
    finish(ax, PROGRAMS, title, handles, name,
           xlabel=f"Moran's I (n_neighbors = {k}, " + ("read-depth-weighted)" if weighting == "count" else "UMAP-density-weighted)"),
           xmin=min(0.0, lo - 0.02), ncol=3)



if __name__ == "__main__":
    batch_asw()
    if os.path.exists(result("program_autocorrelation.csv")):
        ### cross-tumour Moran's I of the three workflows, then the same panel with UMAP-density weights
        moran_panel(["Seurat", "Scanpy", "ESFS_ES_GSS"], METHODS, [COL_M[m] for m in METHODS],
                    "Paper_Program_CrossTumour_Moran",
                    "Scanpy/Seurat/ESFS comparison - Ravi 2022 program scores shared across tumours")
        moran_panel(["Seurat", "Scanpy", "ESFS_ES_GSS"], METHODS, [COL_M[m] for m in METHODS],
                    "Paper_Program_CrossTumour_Moran_Density",
                    "Scanpy/Seurat/ESFS comparison - Ravi 2022 program scores shared across "
                    "tumours, density-weighted", weighting="density")
    if os.path.exists(result("program_autocorrelation_geneclusters.csv")):
        ### ordered so the kept cluster is last: the row label is it minus the best dropped cluster
        GCN = pd.read_csv(result("program_autocorrelation_geneclusters.csv")).drop_duplicates("space")
        GCN = dict(zip(GCN["space"], GCN["n_genes"]))
        order = ["Cluster 0", "Cluster 1", "Cluster 3", "Cluster 2"]
        tab = plt.get_cmap("tab10")
        moran_panel(order,
                    [f"{s} ({GCN[s]}{', kept' if s == 'Cluster 2' else ''})" for s in order],
                    [tab(int(s.split()[1])) for s in order], "Paper_GeneClusters_CrossTumour_Moran",
                    "ES-GSS gene clusters - Ravi 2022 program scores shared across tumours",
                    csv="program_autocorrelation_geneclusters.csv")
        ### the gene clusters, tumour-centred and cross-tumour rows
        moran_panel_within_across(order,
                                  [f"{s} ({GCN[s]}{', kept' if s == 'Cluster 2' else ''})" for s in order],
                                  [tab(int(s.split()[1])) for s in order], "Paper_GeneClusters_Moran_Within_Across",
                                  "ES-GSS gene clusters - Ravi 2022 program scores shared beyond tumour "
                                  "identity and across tumours")
        moran_panel(["ESFS_Top6000", "ESFS_ES_GSS"], [f"All {N_TOP} HVGs", f"ES-GSS {N_GSS} genes"],
                    [COL_S["full"], COL_S["reduced"]], "Paper_ES_GSS_CrossTumour_Moran",
                    "ES-GSS gene subsetting - Ravi 2022 program scores shared across tumours")

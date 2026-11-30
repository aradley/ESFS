"""The human embryo panels of the workflow overview figure.

  Overview_Seurat_IntegrateData_Timepoints.png   Seurat with IntegrateData, by timepoint (the UMAP written by
                                                 Comparisons/01_Embryo_Seurat_Workflow.R)
  Overview_ESFS_Timepoints.png                   the ESFS cell embedding, by timepoint
  Overview_Timepoint_Legend.png                  the timepoint colours, one row
  Overview_Overclustering.png                    the over-clustering
  Overview_ES_CCF_<gene>.png                     a gene and its max ESS cluster combination from ES-CCF (FOXA2, EMP2)
  Overview_Marker_Gene_<gene>.png                four ES-FMG marker genes (kNN smoothed expression)
  Overview_Differentiation_Progression.png       the differentiation progression panel (twelve ES-FMG genes), drawn
                                                 with the plot_gene_embedding function of Human_Embryo_Plotting.ipynb.
                                                 It is the same panel as Differentiation_Progression.png of that
                                                 notebook.
  Overview_Differentiation_Labels.json           where each population label belongs on that image (fractions of
                                                 its width and height)
  Overview_Differentiation_Suggested_Labels.png  a guide picture: each population label at its gene's peak
  Overview_Differentiation_Suggested_Labels.csv  the same positions as a table

The panels are saved at fixed pixel sizes. Colours, marker sizes and clipping follow
Human_Embryo_Plotting.ipynb and the "Plot one gene beside its cluster combination" cell of
Human_Embryo_Workflow.ipynb.

ES_adata.h5ad is read through h5py, one gene at a time, so the object is never loaded whole.

Reads   ES_UMAP_Embedding.npy, Overclustering_Labels.npy, ES_FMG_Marker_Genes.npy, ES_adata.h5ad,
        Seurat_integrated_umap_coordinates.csv, and the plot_gene_embedding cell of ../Human_Embryo_Plotting.ipynb
Writes  the files listed above: images in Figure_Panels/, the JSON and the CSV in Outputs/
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DPI = 600

### colours as in Human_Embryo_Plotting.ipynb
Colours = list(px.colors.qualitative.Dark24)
Colours.remove("#222A2A")
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=Colours)
Timepoint_Order = np.array(["E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E12", "E14"])
Timepoint_Colours = np.array(["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4",
                              "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080"])

CCF_GENES = ["FOXA2", "EMP2"]                       # genes drawn beside their cluster combination
MARKER_GENES = ["PRSS3", "PDGFRA", "CCKBR", "AKR1B1"]   # ES-FMG marker genes drawn alone
### the genes of the differentiation progression panel and the population each one marks
POPULATIONS = {"BMP15": "8-cell", "CCL15": "Pre-lineage", "PRSS3": "ICM", "CDHR1": "Naive Epi",
               "FGF2": "Primed Epi", "PDGFRA": "Hyp 1", "ENC1": "Hyp 2", "ATP6V0D2": "Early TE",
               "EMP2": "Mid TE 1", "CCKBR": "Mid TE 2", "JAM3": "CTB", "AKR1B1": "Late TE"}

E = np.load(result("ES_UMAP_Embedding.npy"), allow_pickle=True)
Leiden = np.load(result("Overclustering_Labels.npy"), allow_pickle=True)
Chosen = set(np.load(result("ES_FMG_Marker_Genes.npy"), allow_pickle=True).astype(str))
_xp, _yp = 0.03 * np.ptp(E[:, 0]), 0.03 * np.ptp(E[:, 1])
XLIM = [E[:, 0].min() - _xp, E[:, 0].max() + _xp]
YLIM = [E[:, 1].min() - _yp, E[:, 1].max() + _yp]


def _strings(group, key):
    v = group[key]
    if isinstance(v, h5py.Group):
        return v["categories"][:].astype(str)[v["codes"][:]]
    return v[:].astype(str)


H = h5py.File(result("ES_adata.h5ad"), "r")
Genes = H["var"][H["var"].attrs.get("_index", "_index")][:].astype(str)
Cells = H["obs"][H["obs"].attrs.get("_index", "_index")][:].astype(str)
Timepoints = _strings(H["obs"], "Timepoint")
Gene_Pos = {g: i for i, g in enumerate(Genes)}
assert E.shape[0] == Cells.shape[0] == Leiden.shape[0]


def _csc_column(group, j):
    assert "csc" in str(group.attrs["encoding-type"])
    a, b = group["indptr"][j], group["indptr"][j + 1]
    out = np.zeros(int(group.attrs["shape"][0]), dtype=np.float64)
    out[group["indices"][a:b]] = group["data"][a:b]
    return out


def raw_expression(gene):
    return _csc_column(H["X"], Gene_Pos[gene])


def smoothed_expression(gene):
    return np.asarray(H["layers"]["Smoothed_Expression"][:, Gene_Pos[gene]], dtype=np.float64)


def max_ess_cluster(gene):
    return _csc_column(H["obsm"]["Leiden_Clusts_Secondary_Features_Max_ESS_Features"], Gene_Pos[gene]) == 1


def new_figure(width_px, height_px):
    return plt.figure(figsize=(width_px / DPI, height_px / DPI))


def finish(name, limits=True):
    plt.xticks([]); plt.yticks([])
    if limits:
        plt.xlim(XLIM); plt.ylim(YLIM)
    plt.subplots_adjust(0.02, 0.02, 0.98, 0.9)
    plt.savefig(out("Figure_Panels", name + ".png"), dpi=DPI)
    plt.close()
    print("wrote", name + ".png")


def by_timepoint(embedding, name, limits):
    new_figure(1398, 1398)
    for i, t in enumerate(Timepoint_Order):
        idx = np.where(Timepoints == t)[0]
        if idx.shape[0]:
            plt.scatter(embedding[idx, 0], embedding[idx, 1], s=1, linewidths=0, c=Timepoint_Colours[i])
    plt.xticks([]); plt.yticks([])
    if limits:
        plt.xlim(XLIM); plt.ylim(YLIM)
    plt.subplots_adjust(0.02, 0.02, 0.98, 0.98)
    plt.savefig(out("Figure_Panels", name + ".png"), dpi=DPI)
    plt.close()
    print("wrote", name + ".png")


# ---- the two embeddings by timepoint, and the legend ------------------------------------------------------------------------
Seurat = pd.read_csv(result("Seurat_integrated_umap_coordinates.csv"))
assert np.array_equal(np.asarray(Seurat["cell"]).astype(str), Cells), "Seurat coordinates are not in adata's cell order"
cols = ["umap_1", "umap_2"] if "umap_1" in Seurat.columns else ["UMAP_1", "UMAP_2"]
by_timepoint(np.asarray(Seurat[cols]), "Overview_Seurat_IntegrateData_Timepoints", limits=False)
by_timepoint(E, "Overview_ESFS_Timepoints", limits=True)

present = [i for i, t in enumerate(Timepoint_Order) if (Timepoints == t).any()]
plt.figure(figsize=(4.6, 0.3))
for i in present:
    plt.scatter([], [], s=14, c=Timepoint_Colours[i], label=Timepoint_Order[i])
plt.legend(ncol=len(present), loc="center", frameon=False, fontsize=7, handletextpad=0.1,
           columnspacing=0.7, borderpad=0, markerscale=1.2)
plt.axis("off")
plt.savefig(out("Figure_Panels", "Overview_Timepoint_Legend.png"), dpi=DPI, bbox_inches="tight", pad_inches=0.02)
plt.close()
print("wrote Overview_Timepoint_Legend.png")

# ---- the over-clustering ------------------------------------------------------------
Unique = np.unique(Leiden)
Shuffled = Unique.copy()
np.random.default_rng(42).shuffle(Shuffled)
new_figure(1462, 1476)
for c in Shuffled:
    idx = np.where(Leiden == c)[0]
    plt.scatter(E[idx, 0], E[idx, 1], s=1, linewidths=0)
finish("Overview_Overclustering")
print("  ", Unique.shape[0], "Leiden clusters")

# ---- a gene and its max ESS cluster combination (as in the workflow notebook) ----------------
for gene in CCF_GENES:
    members = np.where(max_ess_cluster(gene))[0]
    new_figure(2796, 1398)
    plt.subplot(1, 2, 1)
    plt.title(gene, fontsize=12)
    exp = raw_expression(gene)
    exp = np.clip(exp, 0, np.percentile(exp, 97.5)) if np.percentile(exp, 97.5) > 0 else exp
    order = np.argsort(exp)
    plt.scatter(E[order, 0], E[order, 1], c=exp[order], s=0.5, cmap="bwr", linewidths=0)
    plt.xticks([]); plt.yticks([]); plt.xlim(XLIM); plt.ylim(YLIM)
    plt.subplot(1, 2, 2)
    plt.title("Max ESS cluster", fontsize=12)
    plt.scatter(E[:, 0], E[:, 1], s=0.5, c="gainsboro", linewidths=0)
    plt.scatter(E[members, 0], E[members, 1], s=2, linewidths=0)
    finish("Overview_ES_CCF_" + gene)
    print("   %s: max ESS cluster holds %d of %d cells" % (gene, members.shape[0], E.shape[0]))

# ---- ES-FMG marker genes (kNN smoothed, as the marker gene panels of the plotting notebook) -----------------------------
for gene in MARKER_GENES:
    assert gene in Chosen, gene + " is not in the saved ES-FMG marker set"
    new_figure(1398, 1398)
    plt.title(gene, fontsize=12)
    exp = smoothed_expression(gene)
    upper = np.percentile(exp, 97.5)
    exp = np.clip(exp, 0, upper) if upper > 0 else exp
    order = np.argsort(exp)
    plt.scatter(E[order, 0], E[order, 1], c=exp[order], s=1, linewidths=0, cmap="bwr")
    finish("Overview_Marker_Gene_" + gene)

# ---- the differentiation progression panel, redrawn here so that the position of each population label is known ---
# plot_gene_embedding() is read from Human_Embryo_Plotting.ipynb as it stands, so the panel is the one that notebook draws.
import json
import matplotlib.colors as mcolors
from matplotlib.colors import to_rgba
from matplotlib.gridspec import GridSpec

_nb = json.load(open(os.path.join(ROOT, "Human_Embryo_Plotting.ipynb"), encoding="utf-8"))
_src = next("".join(c["source"]) for c in _nb["cells"] if "".join(c["source"]).startswith("def plot_gene_embedding("))
_ns = {"np": np, "plt": plt, "mcolors": mcolors, "to_rgba": to_rgba, "GridSpec": GridSpec,
       "UMAP_XLIM": XLIM, "UMAP_YLIM": YLIM,
       "expression_vector": lambda _adata, gene, layer=None: smoothed_expression(gene)}
exec(_src, _ns)
Progression_Genes = np.array(list(POPULATIONS))
Progression_Colours = np.delete(np.asarray(Colours), np.array([6, 12]))[: Progression_Genes.shape[0]]
_ns["plot_gene_embedding"](E, Progression_Genes, None, Progression_Colours, percentile_clip=99, marker_size=4, bars_per_col=4,
                           colorbar_scale=0.6, scatter_width=3 * 2, scatter_height=2.66 * 2,
                           colorbar_column_spacing=0.07)
fig = plt.gcf(); ax = fig.axes[0]
fig.canvas.draw()
PAD = 0.1                                        # savefig's default pad_inches with bbox_inches="tight"
tight = fig.get_tightbbox(fig.canvas.get_renderer())
### Each label goes beside its population, not on it: the embedding runs along one diagonal, so the label
### is stepped off that diagonal to whichever side has fewer cells and no label already there.
PLACED_WIDTH_PT = 151.0                         # the width of this panel in the figure, in points
saved_w = (tight.width + 2 * PAD) * fig.dpi     # the saved image, in figure pixels
saved_h = (tight.height + 2 * PAD) * fig.dpi
pt = saved_w / PLACED_WIDTH_PT                  # figure pixels per printed point
cells_px = ax.transData.transform(E)
axis_dir = np.linalg.svd(cells_px - cells_px.mean(axis=0), full_matrices=False)[2][0]
perp = np.array([-axis_dir[1], axis_dir[0]])
frame = ax.get_window_extent()
labels, placed = [], []
for colour, (gene, label) in zip(Progression_Colours, POPULATIONS.items()):
    exp = smoothed_expression(gene)
    top = np.where(exp >= np.percentile(exp, 99))[0]
    peak = ax.transData.transform(np.array([np.median(E[top, 0]), np.median(E[top, 1])]))
    lines = ["Pre-", "lineage"] if label == "Pre-lineage" else [label]      # as the label is set in the figure
    half_w, half_h = 0.5 * 2.7 * max(len(x) for x in lines) * pt + pt, 3.3 * len(lines) * pt + pt   # half of a 5.1 pt label
    best = None
    for step in (9, 13, 18, 24):
        for side in (1, -1):
            for along in (0, 7, -7, 14, -14):
                c = peak + side * step * pt * perp + along * pt * axis_dir
                if not (frame.x0 + half_w < c[0] < frame.x1 - half_w and frame.y0 + half_h < c[1] < frame.y1 - half_h):
                    continue
                under = np.sum((np.abs(cells_px[:, 0] - c[0]) < half_w) & (np.abs(cells_px[:, 1] - c[1]) < half_h))
                clash = sum((abs(c[0] - q[0]) < half_w + q[2]) and (abs(c[1] - q[1]) < half_h + q[3]) for q in placed)
                cost = under + 500 * clash + 2 * step + abs(along)
                if best is None or cost < best[0]:
                    best = (cost, c)
    c = best[1] if best is not None else peak
    placed.append((c[0], c[1], half_w, half_h))
    labels.append({"gene": gene, "label": label, "colour": str(colour),
                   "x": float((c[0] - (tight.x0 - PAD) * fig.dpi) / saved_w),             # fraction of the saved image, from its left
                   "y": float(((tight.y1 + PAD) * fig.dpi - c[1]) / saved_h)})           # and from its top
plt.savefig(out("Figure_Panels", "Overview_Differentiation_Progression.png"), dpi=DPI, bbox_inches="tight")
plt.close()
json.dump(labels, open(out("Overview_Differentiation_Labels.json"), "w"), indent=1)
print("wrote Overview_Differentiation_Progression.png and Overview_Differentiation_Labels.json")

# ---- where each gene of that panel peaks, as a guide for the population labels ---------------------
new_figure(2400, 2130)
plt.scatter(E[:, 0], E[:, 1], s=1, c="gainsboro", linewidths=0)
palette = np.delete(np.asarray(Colours), np.array([6, 12]))[: len(POPULATIONS)]
rows = []
for colour, (gene, label) in zip(palette, POPULATIONS.items()):
    exp = smoothed_expression(gene)
    top = np.where(exp >= np.percentile(exp, 99))[0]
    cx, cy = np.median(E[top, 0]), np.median(E[top, 1])
    plt.scatter(E[top, 0], E[top, 1], s=1.5, color=colour, linewidths=0)
    plt.text(cx, cy, label + "\n(" + gene + ")", fontsize=6, ha="center", va="center", color="black",
             fontweight="bold", bbox=dict(facecolor="white", edgecolor=colour, linewidth=0.8, pad=1.2, alpha=0.85))
    rows.append({"gene": gene, "label": label, "umap_1": cx, "umap_2": cy})
finish("Overview_Differentiation_Suggested_Labels")
pd.DataFrame(rows).round(3).to_csv(out("Overview_Differentiation_Suggested_Labels.csv"), index=False)
H.close()

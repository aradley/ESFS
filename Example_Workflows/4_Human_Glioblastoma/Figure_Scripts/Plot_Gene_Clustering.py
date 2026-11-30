"""The ES-GSS gene clustering of the Ravi et al. 2022 glioblastoma data, annotated.

ES-GSS clusters the 6000 batch-filtered HVGs into four gene clusters and keeps one, cluster 2
(894 genes).

  a  all 6000 genes on the ES gene UMAP, coloured by cluster, the kept cluster filled and dropped
     clusters drawn hollow. Cluster number at each centroid, size in the legend.
  b  the same embedding in grey with marker genes labelled, coloured by what they mark, each
     with [its cluster], bold where the cluster was dropped.
  c  with --colour rank (the published panel): the same embedding coloured by each gene's rank in
     the workflow's batch-filtered HVG ranking (var["ES_Rank"] of ES_adata.h5ad, 1 = most
     variable; the 6000 are ranks 1-6000), bright = more variable. Cluster numbers as in a. The
     median rank of each cluster is printed.
     With --colour detection (the default): by each gene's detection rate, the share of spots in
     which it is detected, bright = detected in more spots.

MARKERS IN PANEL b. Every marker gene named in the three papers on this data, plus the program
gene lists of the program-scoring cell of Human_Glioblastoma_Workflow.ipynb:
  - Ravi et al. 2022 Cancer Cell (Research Square rs-244902): reactive immune, reactive
    astrocyte, myeloid, neuronal, oligodendrocyte and IFN-gamma markers
  - Ravi et al. 2022 Nat Commun (Research Square rs-244157): the scRNA-seq cell-type
    markers (microglia, macrophage, T, NK, Treg, naive/memory T, endothelial, OPC) and HMOX1/IL10
  - Kueckelhaus et al. 2024 Nat Commun (SPATA2): necrosis/hypoxia gradient genes, EGFR/SNAP25,
    cytotoxic and exhausted CD8 T markers
Of the 72 distinct paper-named genes, 49 are removed by ES batch gene filtering, 6 are not in the
top 6000 HVGs and 17 remain -- 15 of those (T, NK, Treg and IL10) in dropped cluster 1. Of the 224
program genes, 10 remain, all in cluster 2. Every gene that is in the 6000 is labelled. ES batch
gene filtering removes almost every canonical tumour and brain marker (EGFR, GFAP, VIM, CD44,
CHI3L1, SPP1, CD163, SNAP25, MBP, PLP1, VEGFA, NDRG1, HMOX1 ...), so none of those can be shown.

Gene positions and cluster labels are the saved ESFS_Gene_Embedding.npy and
ESFS_Gene_Clust_Labels.npy (plot_top_ranked_genes_UMAP in the workflow). Detection rates come
from gene_clusters.csv (GeneCluster_Autocorrelation.py --prep), over the valid spots.

    python Figure_Scripts/Plot_Gene_Clustering.py --colour rank    the published panels

Writes: Outputs/Figure_Panels/Paper_Gene_Clustering_HVG_Rank.png (--colour rank)
        Outputs/Figure_Panels/Paper_Gene_Clustering.png (--colour detection)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from adjustText import adjust_text

TITLE = 11
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--colour", choices=["detection", "rank"], default="detection", help="what panel c shows")
COLOUR = _ap.parse_args().colour

### warm hues for function, plus purple and slate so seven
### categories stay distinguishable; the clusters keep tab10
MARKERS = {
    "Radial glia program": (["S100A16", "CD63", "SPRED1", "TFRC", "EIF1"], "#E8730C"),
    "Reactive hypoxia program": (["TPI1", "PKM", "ENO2", "RAB13", "SH3BGRL3"], "#A61C1C"),
    "T cells": (["CD3D", "CD8A", "CD4", "TRBC2", "LCK"], "#6E2142"),
    "Naive / memory T": (["SELL", "TCF7", "CCR7"], "#D6336C"),
    "Exhausted T / Treg": (["PDCD1", "LAG3", "FOXP3", "IL2RA"], "#B8941F"),
    "NK cells": (["KLRD1", "GZMH", "NKG7", "CD52"], "#7E57C2"),
    "IL-10 myeloid": (["IL10"], "#455A64"),
}

G = pd.read_csv(result("gene_clusters.csv"))
Top = np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True).astype(str)
Lab = np.asarray(np.load(result("ESFS_Gene_Clust_Labels.npy"), allow_pickle=True)).astype(int)
E = np.asarray(np.load(result("ESFS_Gene_Embedding.npy"), allow_pickle=True), dtype=float)
assert np.array_equal(G["gene"].astype(str).values, Top) and np.array_equal(G["cluster"].values, Lab)
assert len(E) == len(Top)
pos = {g: i for i, g in enumerate(Top)}
KEPT = sorted(G.loc[G["kept"], "cluster"].unique().tolist())
DROPPED = [c for c in sorted(set(Lab.tolist())) if c not in KEPT]
assert (G.loc[G["cluster"].isin(KEPT), "kept"]).all(), "a kept cluster is only partly in ES-GSS"

CL = sorted(set(Lab.tolist()))
CCOL = dict(zip(CL, [plt.get_cmap("tab10")(i) for i in range(len(CL))]))


def centroids(ax):
    for c in CL:
        ax.text(*np.median(E[Lab == c], axis=0), str(c), fontsize=15, fontweight="bold",
                ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=CCOL[c], lw=1.6))


def frame(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#BBBBBB")


fig, axs = plt.subplots(1, 3, figsize=(20.4, 6.6), gridspec_kw=dict(width_ratios=[1, 1, 1.08]))

# ------------------------------------------------------------------ a  the clusters
ax = axs[0]
### dropped clusters first, so the kept one is never hidden under hollow rings
for c in DROPPED + KEPT:
    m = Lab == c
    keep = c in KEPT
    ax.scatter(E[m, 0], E[m, 1], s=7, linewidths=0.6,
               facecolor=CCOL[c] if keep else "none",
               edgecolor="none" if keep else CCOL[c], rasterized=True)
centroids(ax)
ax.set_title(f"ES-GSS: {len(Top)} HVGs, {int(np.isin(Lab, KEPT).sum())} genes kept, "
             f"{int(np.isin(Lab, DROPPED).sum())} dropped", fontsize=TITLE, loc="left")
h = [plt.Line2D([], [], marker="o", lw=0, color=CCOL[c], label=f"cluster {c}  (n={int((Lab == c).sum())})")
     for c in CL]
h += [plt.Line2D([], [], marker="o", lw=0, color="black", label="Kept"),
      plt.Line2D([], [], marker="o", lw=0, markerfacecolor="none", markeredgecolor="black",
                 markeredgewidth=1.3, label="Dropped")]
ax.legend(handles=h, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
frame(ax)

# ------------------------------------------------------------- b  the labelled markers
ax = axs[1]
ax.scatter(E[:, 0], E[:, 1], s=7, c="#E4E4E4", linewidths=0, rasterized=True)
texts, missing = [], []
for cat, (genes, col) in MARKERS.items():
    missing += [g for g in genes if g not in pos]
    idx = [pos[g] for g in genes if g in pos]
    ax.scatter(E[idx, 0], E[idx, 1], s=42, color=col, linewidths=0.5, edgecolor="black",
               label=cat, zorder=3)
    for i in idx:
        texts.append(ax.text(E[i, 0], E[i, 1], f"{Top[i]} [{Lab[i]}]", fontsize=7.4, color=col,
                             fontweight="bold" if Lab[i] in DROPPED else "normal", zorder=4))
assert not missing, f"not in the top {len(Top)}: {missing}"
adjust_text(texts, ax=ax, expand=(1.3, 1.6), force_text=(0.6, 0.8), force_static=(0.3, 0.4),
            force_explode=(0.15, 0.2), max_move=25,
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5))
ax.set_title("Marker genes from the Ravi papers, labelled with [their cluster]\n"
             "bold = in a dropped cluster", fontsize=TITLE, loc="left")
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4)
frame(ax)

# ------------------------------------------------------------------ c  detection rate or HVG rank
ax = axs[2]
det = G["detection"].values
if COLOUR == "rank":
    import h5py
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem
    with h5py.File(result("ES_adata.h5ad"), "r") as f:
        var = np.asarray(f["var"][f["var"].attrs["_index"]]).astype(str)
        es_rank = dict(zip(var, np.asarray(read_elem(f["var"]["ES_Rank"]), float)))
    rank = np.array([es_rank[g] for g in Top]) + 1          # 1 = most variable
    assert set(rank.astype(int)) == set(range(1, len(Top) + 1)), "the 6000 are not ranks 1-6000"
    o = np.argsort(-rank)
    ### drawn lowest rank (least variable) first, so the most variable genes sit on top
    sc = ax.scatter(E[o, 0], E[o, 1], s=7, c=rank[o], cmap="viridis_r", linewidths=0, vmin=1, vmax=len(Top),
                    rasterized=True)
    centroids(ax)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.015)
    cb.set_label("HVG rank (1 = most variable)", fontsize=9)
    cb.ax.tick_params(labelsize=8); cb.ax.invert_yaxis()
    ax.set_title("HVG rank;  bright = more variable", fontsize=TITLE, loc="left")
    frame(ax)
    fig.tight_layout()
    fig.savefig(out("Figure_Panels", "Paper_Gene_Clustering_HVG_Rank.png"), dpi=400, bbox_inches="tight", facecolor="white")
    print("written: Paper_Gene_Clustering_HVG_Rank.png")
    print(pd.Series(rank, index=Lab).groupby(level=0).median().rename("median HVG rank").to_string())
    raise SystemExit
o = np.argsort(det)
### drawn low to high, so the widely detected genes sit on top
sc = ax.scatter(E[o, 0], E[o, 1], s=7, c=det[o], cmap="viridis", linewidths=0,
                norm=LogNorm(vmin=max(det.min(), 1e-3), vmax=det.max()), rasterized=True)
centroids(ax)
cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.015)
cb.set_label("share of spots detecting the gene (log scale)", fontsize=9)
cb.ax.tick_params(labelsize=8)
ax.set_title("Detection rate;  bright = detected in more spots", fontsize=TITLE, loc="left")
frame(ax)

fig.tight_layout()
fig.savefig(out("Figure_Panels", "Paper_Gene_Clustering.png"), dpi=400, bbox_inches="tight", facecolor="white")
print("written: Paper_Gene_Clustering.png")
print(G.groupby("cluster")["detection"].median().round(3).to_string())

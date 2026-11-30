"""The overview panels of the glioblastoma main figure: the gene clustering, the spots by tumour and
the over-clustering.

Drawn on the same square scatter box as every other UMAP panel
(Plot_Ravi_Figure_Panels.UMAP_SIDE):

  Gene_Clustering_Kept.png            The 6000 batch-filtered HVGs on the ES gene UMAP
                                      (ESFS_Gene_Embedding.npy), coloured by ES-GSS gene cluster
                                      (tab10), the embedding filling the same square box as the other
                                      UMAP canvases, a two-row cluster legend in a band below it
  Spot_UMAP_Tumours_Plain.png         Spots coloured by tumour
  Spot_UMAP_Overclustering_Plain.png  The Leiden resolution 5 over-clustering
  (both spot panels sized so that spots print at the program panels' size on the page
  (Plot_Ravi_Figure_Panels.page_matched_s) and faded by read depth as the program panels are (depth_alpha))

Reads:  gene_clusters.csv (GeneCluster_Autocorrelation.py --prep), ESFS_Top_ESS_Genes.npy,
        ESFS_Gene_Clust_Labels.npy, ESFS_Gene_Embedding.npy, ES_UMAP_Embedding.npy,
        Overclustering_Labels.npy, Spots.csv
Writes: Outputs/Figure_Panels/Main_Overview/

    python Figure_Scripts/Plot_Main_Overview_Panels.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import Plot_Ravi_Figure_Panels as F

SUB = "Main_Overview"


def main():
    G = pd.read_csv(result("gene_clusters.csv"))
    Top = np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True).astype(str)
    Lab = np.asarray(np.load(result("ESFS_Gene_Clust_Labels.npy"), allow_pickle=True)).astype(int)
    Eg = np.asarray(np.load(result("ESFS_Gene_Embedding.npy"), allow_pickle=True), dtype=float)
    assert np.array_equal(G["gene"].astype(str).values, Top) and np.array_equal(G["cluster"].values, Lab)
    kept = sorted(G.loc[G["kept"], "cluster"].unique().tolist())
    col = {c: plt.get_cmap("tab10")(c) for c in sorted(set(Lab))}

    ### gene clustering: the plain gene UMAP coloured by ES-GSS cluster, filling the same square box as every
    # UMAP canvas (same size and place, so the figure's layout and outline still fit it), with a two-row
    # cluster legend in a band added below the box
    from matplotlib.lines import Line2D
    M, SIDE, BAND = F.UMAP_MARGIN, F.UMAP_SIDE, 0.40
    W, H = SIDE + 2 * M, M + SIDE + BAND
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([M / W, 1 - (M + SIDE) / H, SIDE / W, SIDE / H])
    ax.set_xticks([]); ax.set_yticks([])
    pad = lambda v: (v.min() - 0.05 * np.ptp(v), v.max() + 0.05 * np.ptp(v))
    for c in sorted(set(Lab)):
        m = Lab == c
        ax.scatter(Eg[m, 0], Eg[m, 1], s=2.5, linewidths=0, color=col[c], rasterized=True)
    ax.set_xlim(pad(Eg[:, 0])); ax.set_ylim(pad(Eg[:, 1]))
    ### rows: clusters 0 and 1, then 2 and 3 (legend columns fill top to bottom, hence the order)
    order = sorted(set(Lab)); order = order[0::2] + order[1::2]
    fig.legend(handles=[Line2D([], [], marker="o", lw=0, markersize=5, color=col[c],
                               label=f"Cluster {c}{' (kept)' if c in kept else ''}") for c in order],
               loc="upper center", bbox_to_anchor=(0.5, 1 - (M + SIDE + 0.03) / H), ncol=2, frameon=False,
               fontsize=9.5, handletextpad=0.1, columnspacing=0.7, labelspacing=0.3, borderaxespad=0)
    fig.savefig(out("Figure_Panels", SUB, "Gene_Clustering_Kept.png"), dpi=600, facecolor="white"); plt.close(fig)

    ### spot UMAPs without legends
    S = pd.read_csv(result("Spots.csv")); sample = S["sample"].astype(str).values
    E = np.load(result("ES_UMAP_Embedding.npy")); lims = F.umap_limits(E)
    alpha = F.depth_alpha()
    fig, ax, _ = F.umap_canvas(lims, band=False)
    for i, s_ in enumerate(np.unique(sample)):
        m = sample == s_
        ax.scatter(E[m, 0], E[m, 1], s=F.page_matched_s("spot_umaps"), alpha=alpha[m], linewidths=0,
                   color=F.COLOURS[i % len(F.COLOURS)], rasterized=True)
    fig.savefig(out("Figure_Panels", SUB, "Spot_UMAP_Tumours_Plain.png"), dpi=600, facecolor="white"); plt.close(fig)
    lab = np.load(result("Overclustering_Labels.npy"), allow_pickle=True).astype(str)
    fig, ax, _ = F.umap_canvas(lims, band=False)
    for i, c in enumerate(np.unique(lab)):
        m = lab == c
        ax.scatter(E[m, 0], E[m, 1], s=F.page_matched_s("spot_umaps"), alpha=alpha[m], linewidths=0,
                   color=F.COLOURS[i % len(F.COLOURS)], rasterized=True)
    fig.savefig(out("Figure_Panels", SUB, "Spot_UMAP_Overclustering_Plain.png"), dpi=600, facecolor="white"); plt.close(fig)
    print("written: Outputs/Figure_Panels/" + SUB, flush=True)


if __name__ == "__main__":
    main()

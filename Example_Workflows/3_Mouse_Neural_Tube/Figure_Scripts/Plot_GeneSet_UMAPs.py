"""The ES-GSS subsetting step, shown as cell embeddings of three gene sets.

ES-GSS clusters the top 1000 highly variable genes into six gene clusters and keeps four of
them -- clusters [2,3,5,4], 265+102+137+228 = 732 genes. The question is whether dropping
clusters 0 and 1 (149+119 = 268 genes) clarifies the cell heterogeneity or discards it, so the
embeddings are drawn the same way and compared by eye before anything is measured.

    UMAP_1000Genes_Domain  all 1000 genes                 ( = clusters [2,3,5,4,0,1] )
    UMAP_881Genes_Domain   cell-cycle cluster 1 dropped   ( = clusters [2,3,5,4,0] )
    UMAP_732Genes_Domain   the 732 ES-GSS genes           ( = clusters [2,3,5,4] )

The middle one separates the two halves of the subsetting. Cluster 1 is the cell cycle (Ccnd2,
Hist2h2ac, Mki67, Top2a -- see Plot_Gene_Clustering.py) and cluster 0 is not: it holds Shh,
Olig2 and Gata3. Dropping only cluster 1 therefore shows what the cell-cycle removal alone
does, and the difference between this panel and the 732-gene one is what cluster 0 contributes.

The 732-gene panel is drawn from the SAVED ES_UMAP_Embedding.npy, which is the embedding of
ESFS_Embedding_Domains.png, so that panel is identical to it by construction rather than by a
stochastic re-run. The 1000-gene and 881-gene embeddings are read from ES_UMAP_Embedding_1000Genes.npy and
ES_UMAP_Embedding_881Genes.npy if those exist. Otherwise they are generated here with the same
ESFS call and the same parameters the workflow used for the 732-gene one:

    esfs.get_gene_cluster_cell_UMAPs(n_neighbors=50, min_dist=0.3, log_transformed=True,
                                     metric="correlation")

so the gene set is the only thing that differs between the two.

Generated from Delile2019_Raw_Counts.h5ad rather than the 6 GB ES_adata.h5ad: both carry the
same 25,135 cells in the same order, and all 1000 genes are present in it (asserted below).

Plotting is the embedding panel code of Mouse_Neural_Tube_Plotting.ipynb, so these sit beside
ESFS_Embedding_Domains.png unchanged -- same size, dpi, palette, marker size and Delile_domains colouring. Each
panel uses its own axis limits, since the embeddings have different coordinate ranges.

Each embedding is drawn twice. The Delile_domains colouring is the spatial read. The timepoint
colouring is the direct visual test of the cell-cycle claim: if cluster 1 is what carries the
temporal signal, the progenitor bands should be sharpest with all 1000 genes and blur once it
is removed, with little further change from cluster 0. Progenitors are highlighted and the rest
of the cells greyed, so the bands are read against the whole embedding.

Output: Outputs/ES_UMAP_Embedding_{1000,881}Genes.npy   (only when they are generated here)
        Outputs/Figure_Panels/UMAP_{1000,881,732}Genes_Domain.png
        Outputs/Figure_Panels/UMAP_{1000,881,732}Genes_Timepoint.png
        Outputs/Figure_Panels/UMAP_Timepoint_Legend.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import os
import numpy as np
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import plotly.express as px
import esfs

PANEL_SIZE = (2.33, 2.33)
PANEL_DPI = 600
PANEL_TITLE_SIZE = 9.5
N_NEIGHBORS, MIN_DIST = 50, 0.3

Colours = px.colors.qualitative.Dark24
Colours.remove('#222A2A')
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=Colours)

Top = np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True).astype(str)
GSS = np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str)
Emb732 = np.load(result("ES_UMAP_Embedding.npy"), allow_pickle=True)

GClust = np.asarray(np.load(result("ESFS_Gene_Clust_Labels.npy"), allow_pickle=True)).astype(int)
### clusters to KEEP for each generated embedding; the 732-gene one is not generated, it is
### read from the saved workflow output so that it is the workflow's embedding by construction
MADE = {"1000Genes": [0, 1, 2, 3, 4, 5], "881Genes": [0, 2, 3, 4, 5]}
EMB, adata = {}, None
for tag, keep in MADE.items():
    saved = result(f"ES_UMAP_Embedding_{tag}.npy")
    genes = Top[np.isin(GClust, keep)]
    if os.path.exists(saved):
        EMB[tag] = np.load(saved)
        print(f"re-using {os.path.basename(saved)} {EMB[tag].shape} ({len(genes)} genes)")
        continue
    if adata is None:
        adata = ad.read_h5ad(data("Delile2019_Raw_Counts.h5ad"))
        assert np.isin(Top, np.asarray(adata.var_names).astype(str)).all()
    Embs, Genes = esfs.get_gene_cluster_cell_UMAPs(
        adata, specific_genes=genes, n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST,
        log_transformed=True, metric="correlation")
    EMB[tag] = np.asarray(Embs[0])
    assert len(np.asarray(Genes[0])) == len(genes)
    np.save(out(f"ES_UMAP_Embedding_{tag}.npy"), EMB[tag])
    print(f"wrote {os.path.basename(saved)} {EMB[tag].shape} ({len(genes)} genes)")
del adata

A = ad.read_h5ad(data("Delile2019_Raw_Counts.h5ad"), backed="r")
Domain = np.asarray(A.obs["Delile_domains"])
TP = np.asarray(A.obs["timepoint"]).astype(float)
Cls = np.asarray(A.obs["Radley_cell_class"]).astype(str)
A.file.close()

### E8.5 is 71 cells among the progenitors, too few to read as a band of its own
BANDS = ["E8.5-9.5", "E10.5", "E11.5", "E12.5", "E13.5"]
Band = np.where(TP <= 9.5, BANDS[0], np.array([f"E{t}" for t in TP]))
BCOL = dict(zip(BANDS, [to_hex(plt.get_cmap("turbo")(v))
                        for v in np.linspace(0.04, 0.96, len(BANDS))]))
Prog = Cls == "Neural Progenitor Cells"


def embedding_panel(Embedding, Values, Title, Name):
    xp, yp = 0.03 * np.ptp(Embedding[:, 0]), 0.03 * np.ptp(Embedding[:, 1])
    plt.figure(figsize=PANEL_SIZE)
    plt.title(Title, fontsize=PANEL_TITLE_SIZE)
    for Group in np.unique(Values):
        Inds = np.where(Values == Group)[0]
        if Inds.shape[0] == 0:
            continue
        plt.scatter(Embedding[Inds, 0], Embedding[Inds, 1], s=0.5, linewidths=0,
                    label=str(Group))
    plt.xticks([]); plt.yticks([])
    plt.xlim(Embedding[:, 0].min() - xp, Embedding[:, 0].max() + xp)
    plt.ylim(Embedding[:, 1].min() - yp, Embedding[:, 1].max() + yp)
    plt.subplots_adjust(0.02, 0.02, 0.98, 0.9)
    plt.savefig(out("Figure_Panels", Name + ".png"), dpi=PANEL_DPI, bbox_inches="tight")
    plt.close()
    print("written:", Name + ".png")


def timepoint_panel(Embedding, Title, Name):
    """Progenitors by temporal band, the rest greyed so the bands read against the whole."""
    xp, yp = 0.03 * np.ptp(Embedding[:, 0]), 0.03 * np.ptp(Embedding[:, 1])
    plt.figure(figsize=PANEL_SIZE)
    plt.title(Title, fontsize=PANEL_TITLE_SIZE)
    plt.scatter(Embedding[:, 0], Embedding[:, 1], s=0.5, c="#F0F0F0", linewidths=0)
    ### largest band first, so the small ones are not painted over
    for b in sorted(BANDS, key=lambda x: -int(((Band == x) & Prog).sum())):
        i = np.where(Prog & (Band == b))[0]
        plt.scatter(Embedding[i, 0], Embedding[i, 1], s=0.5, c=BCOL[b], linewidths=0)
    plt.xticks([]); plt.yticks([])
    plt.xlim(Embedding[:, 0].min() - xp, Embedding[:, 0].max() + xp)
    plt.ylim(Embedding[:, 1].min() - yp, Embedding[:, 1].max() + yp)
    plt.subplots_adjust(0.02, 0.02, 0.98, 0.9)
    plt.savefig(out("Figure_Panels", Name + ".png"), dpi=PANEL_DPI, bbox_inches="tight")
    plt.close()
    print("written:", Name + ".png")


n881 = int(np.isin(GClust, MADE["881Genes"]).sum())

### each title names the gene clusters it contains, numbered as in Gene_Clustering.png,
### so the two figures can be read against each other. Two lines rather than one keeps the
### panels near their 2.33in width instead of letting the title stretch the canvas.
def clusters(keep):
    return "ES-GSS clusters " + ",".join(str(c) for c in sorted(keep))


TITLES = {
    "1000Genes": f"All {len(Top)} HVGs\n{clusters(MADE['1000Genes'])}",
    "881Genes": f"{n881} genes, cell cycle dropped\n{clusters(MADE['881Genes'])}",
    "732Genes": f"ES-GSS {len(GSS)} genes\n{clusters([2, 3, 4, 5])}",
}
PANEL = {"1000Genes": EMB["1000Genes"], "881Genes": EMB["881Genes"], "732Genes": Emb732}

for tag, emb in PANEL.items():
    embedding_panel(emb, Domain, TITLES[tag], f"UMAP_{tag}_Domain")
for tag, emb in PANEL.items():
    timepoint_panel(emb, TITLES[tag], f"UMAP_{tag}_Timepoint")

### a shared key, since the panels carry no legend of their own
plt.figure(figsize=(2.0, 1.5))
for b in BANDS:
    plt.scatter([], [], s=20, color=BCOL[b], label=f"{b} ({int(((Band == b) & Prog).sum())})")
plt.legend(markerscale=1.5, fontsize=8, loc="center", frameon=False,
           title="embryo timepoint\n(earlier  ->  later)", title_fontsize=8)
plt.axis("off")
plt.savefig(out("Figure_Panels", "UMAP_Timepoint_Legend.png"), dpi=PANEL_DPI, bbox_inches="tight")
plt.close()
print("written: UMAP_Timepoint_Legend.png")

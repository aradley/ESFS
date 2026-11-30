"""The ES-GSS gene clustering, annotated -- why dropping two clusters changes the embedding.

ES-GSS clusters the top 1000 highly variable genes into six gene clusters and keeps four of
them, [2,3,5,4] = 732 genes, dropping clusters 0 and 1 (268 genes). This figure shows what is in
each cluster, so the change the subsetting makes to the cell embedding can be told as a story
about gene content rather than asserted.

  a  all 1000 genes on the ES gene UMAP, coloured by cluster, kept clusters filled and dropped
     clusters drawn hollow. Cluster number and size at each centroid.
  b  the same embedding in grey with marker genes labelled, coloured by what they mark rather
     than by which cluster they are in, so the correspondence between the two is visible.

The point the figure has to carry: CLUSTER 1 IS THE CELL CYCLE. Ccnd2, Hist2h2ac, Mki67 and
Top2a all sit in it, and it is dropped. Progenitors proliferate at a rate that changes across
development, so cell-cycle genes carry the strongest temporal signal in the progenitors --
which is why removing this cluster lowers temporal neighbour purity while raising dorsoventral
purity (Plot_Neighbourhood_Purity_Gene_Sets.py). The subsetting is not discarding noise; it is choosing the spatial axis over
the proliferative one.

Cluster 0, also dropped, is not cell cycle -- it holds Shh, Olig2 and Gata3. Those are real
patterning genes, so the figure labels them too rather than implying everything dropped was
uninformative.

Gene positions and cluster labels are the saved ESFS_Gene_Embedding.npy and
ESFS_Gene_Clust_Labels.npy, i.e. the output of plot_top_ranked_genes_UMAP in the workflow --
nothing is recomputed here.

Output: Outputs/Figure_Panels/Gene_Clustering.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adjustText import adjust_text

KEPT, DROPPED = [2, 3, 5, 4], [0, 1]
TITLE, TICK = 11, 9

### The two panels encode DIFFERENT things -- a gene's cluster on the left, what it marks on
### the right -- so they are given disjoint hue families, cool for clusters and warm for
### function. Sharing one palette invited the reader to match a colour across panels and read
### an identity that is not there.
### matplotlib's default qualitative palette for the clusters
MARKERS = {
    "Cell cycle": (["Ccnd2", "Hist2h2ac", "Mki67", "Top2a"], "#A61C1C"),
    "Patterning (dropped)": (["Shh", "Olig2", "Gata3"], "#7B3F00"),
    "Progenitor DV": (["Nkx6-1", "Dbx1", "Nkx2-2", "Irx3", "Msx1", "Lmx1a", "Dbx2",
                       "Wnt1", "Pax6"], "#E8730C"),
    "Neuron DV": (["Barhl2", "Bhlhe23", "Otp", "En1", "Evx1os", "Sim1", "Shox2", "Slit3",
                   "Skor1", "Lmx1b"], "#B8941F"),
    "Neurogenesis": (["Neurog2", "Gadd45g", "Btg2", "Dll1", "Sox2", "Hes5"], "#D6336C"),
    "Progenitor maturation": (["Hopx", "Npas3", "Grid2"], "#F0915C"),
    "Neuron maturation": (["Neurod6", "St18", "Robo2"], "#6E2142"),
}

Top = np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True).astype(str)
Lab = np.asarray(np.load(result("ESFS_Gene_Clust_Labels.npy"), allow_pickle=True)).astype(int)
E = np.asarray(np.load(result("ESFS_Gene_Embedding.npy"), allow_pickle=True), dtype=float)
assert len(Top) == len(Lab) == len(E) == 1000
pos = {g: i for i, g in enumerate(Top)}

CL = sorted(set(Lab.tolist()))
CCOL = dict(zip(CL, [plt.get_cmap("tab10")(i) for i in range(len(CL))]))

fig, axs = plt.subplots(1, 2, figsize=(13.4, 6.2))

# ------------------------------------------------------------------ a  the clusters
ax = axs[0]
for c in CL:
    m = Lab == c
    keep = c in KEPT
    ax.scatter(E[m, 0], E[m, 1], s=16, linewidths=0.9,
               facecolor=CCOL[c] if keep else "none",
               edgecolor="none" if keep else CCOL[c])
texts = []
for c in CL:
    m = Lab == c
    texts.append(ax.text(*np.median(E[m], axis=0), str(c), fontsize=15, fontweight="bold",
                         ha="center", va="center",
                         bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=CCOL[c], lw=1.6)))
ax.set_title(f"ES-GSS: {len(Top)} HVGs, {sum((Lab == c).sum() for c in KEPT)} genes kept, "
             f"{sum((Lab == c).sum() for c in DROPPED)} dropped", fontsize=TITLE, loc="left")
ax.set_xticks([]); ax.set_yticks([])
### every cluster entry filled, so the legend reads as a colour key; whether a cluster was
### kept is carried by two separate black entries rather than by the fill of each colour, which
### made half the colours hard to see
h = [plt.Line2D([], [], marker="o", lw=0, color=CCOL[c], label=f"cluster {c}  (n={int((Lab == c).sum())})")
     for c in CL]
h += [plt.Line2D([], [], marker="o", lw=0, color="black", label="Kept"),
      plt.Line2D([], [], marker="o", lw=0, markerfacecolor="none", markeredgecolor="black",
                 markeredgewidth=1.3, label="Dropped")]
ax.legend(handles=h, fontsize=8, frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, -0.02), ncol=4)
for s in ax.spines.values():
    s.set_color("#BBBBBB")

# ------------------------------------------------------------- b  the labelled markers
ax = axs[1]
ax.scatter(E[:, 0], E[:, 1], s=14, c="#E4E4E4", linewidths=0)
texts, missing = [], []
for cat, (genes, col) in MARKERS.items():
    idx = [pos[g] for g in genes if g in pos]
    missing += [g for g in genes if g not in pos]
    ax.scatter(E[idx, 0], E[idx, 1], s=42, color=col, linewidths=0.5, edgecolor="black",
               label=cat, zorder=3)
    for g in genes:
        if g not in pos:
            continue
        i = pos[g]
        ### the cluster a gene sits in is the whole point, so it travels with the label
        texts.append(ax.text(E[i, 0], E[i, 1], f"{g} [{Lab[i]}]", fontsize=7.4, color=col,
                             fontweight="bold" if Lab[i] in DROPPED else "normal", zorder=4))
assert not missing, f"not in the top 1000: {missing}"
### force_static pushes labels off the grey gene points as well as off each other; without it
### three labels landed on top of plotted genes, which the text-vs-text pass cannot see
adjust_text(texts, ax=ax, expand=(1.6, 2.0), force_text=(0.8, 1.1),
            force_static=(0.35, 0.45), force_explode=(0.3, 0.4), max_move=60,
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5))
ax.set_title("Marker genes, labelled with [their cluster];  bold = in a dropped cluster",
             fontsize=TITLE, loc="left")
ax.set_xticks([]); ax.set_yticks([])
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4)
for s in ax.spines.values():
    s.set_color("#BBBBBB")

fig.tight_layout()
fig.savefig(out("Figure_Panels", "Gene_Clustering.png"), dpi=400, bbox_inches="tight",
            facecolor="white")
print("written: Gene_Clustering.png")
for cat, (genes, _) in MARKERS.items():
    print(f"  {cat:24s} " + "  ".join(f"{g}[{Lab[pos[g]]}]" for g in genes))

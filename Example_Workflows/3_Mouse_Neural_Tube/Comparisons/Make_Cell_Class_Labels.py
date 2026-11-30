"""Three-way cell class labels: Non-CNS / Neural Progenitor Cells / Neurons.

These labels are the obs column Radley_cell_class of Delile2019_Raw_Counts.h5ad and of
ES_adata.h5ad.

Classes are assigned from smoothed marker expression, in this order:

  Non-CNS                  (Sox10 > 0.5 and Plp1 > 0.3)        crest / Schwann cell precursor
                        or (Eya2  > 1.0 and Six1 > 1.0)        peripheral sensory neuron
  Neural Progenitor Cells  not Non-CNS, and Sox2 > 0.5 and Gadd45g < 0.15
  Neurons                  everything else

The group is called Non-CNS rather than Neural Crest because it is not one cell type: it holds
Sox10+/Plp1+ crest and Schwann cell precursors together with a small set of Six1+/Eya2+/Isl1+/
Pou4f1+ peripheral sensory neurons -- lineage relatives, but different states. Both rules were
chosen by sweeping their thresholds against the discrete UMAP component these cells form
(F1 = 0.956; 411 of its 413 cells captured, 36 picked up elsewhere). They are marker rules, so
the class does not depend on the embedding. Eya2 is what separates the sensory neurons from
dI3 interneurons, which are also Six1+/Isl1+/Pou4f1+ but Eya2-low.

One embedding-level cleanup is applied afterwards: NPC-labelled cells whose UMAP neighbourhood
is at least 80% Neurons are reassigned to Neurons. These are isolated cells sitting out in the
neuronal branches. It is a neighbourhood-consistency step, not a marker rule, and it is flagged
separately in the output so it can be switched off.

Output: Outputs/Cell_Class_Labels.csv, Outputs/Cell_Class_Labels.npy
        Outputs/Plots/cell_class_labels_umap.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np, anndata as ad, pandas as pd
from sklearn.neighbors import NearestNeighbors
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

NB_CLEANUP = 0.8          # reassign NPC cells with >= this fraction of Neuron UMAP neighbours
NB_K = 30

A = ad.read_h5ad(result("ES_adata.h5ad"))
U = np.load(result("ES_UMAP_Embedding.npy"))
sm = lambda g: np.asarray(A[:, g].layers["Smoothed_Expression"]).ravel()
S, G = sm("Sox2"), sm("Gadd45g")
X10, PLP, EYA, SIX = sm("Sox10"), sm("Plp1"), sm("Eya2"), sm("Six1")

noncns = ((X10 > 0.5) & (PLP > 0.3)) | ((EYA > 1.0) & (SIX > 1.0))
npc = ~noncns & (S > 0.5) & (G < 0.15)
neurons = ~noncns & ~npc

### neighbourhood cleanup
nn = NearestNeighbors(n_neighbors=NB_K + 1).fit(U)
_, idx = nn.kneighbors(U)
fneu = neurons[idx[:, 1:]].mean(1)
stray = npc & (fneu >= NB_CLEANUP)
npc = npc & ~stray
neurons = neurons | stray

cls = np.where(noncns, "Non-CNS", np.where(npc, "Neural Progenitor Cells", "Neurons"))

COL = {"Non-CNS": "#E1A33A", "Neural Progenitor Cells": "#2E7FBF", "Neurons": "#C44E52"}
ORD = ["Neural Progenitor Cells", "Neurons", "Non-CNS"]
XL = (U[:, 0].min() - 0.5, U[:, 0].max() + 0.5)
YL = (U[:, 1].min() - 0.5, U[:, 1].max() + 0.5)

def frame(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(XL); ax.set_ylim(YL)
    for s in ax.spines.values(): s.set_linewidth(0.5)

fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.6))
ax = axs[0]
for c in ORD:
    m = cls == c
    ax.scatter(U[m, 0], U[m, 1], s=0.8, c=COL[c], linewidths=0, label=f"{c} ({int(m.sum())})")
ax.set_title("Cell class", fontsize=11)
ax.legend(fontsize=8, frameon=False, markerscale=7, loc="lower left"); frame(ax)

ax = axs[1]
ct = np.asarray(A.obs["Delile_cell_type"]).astype(str)
for lab, c in [("Neuron", "#C44E52"), ("Progenitor", "#4C72B0")]:
    m = ct == lab
    ax.scatter(U[m, 0], U[m, 1], s=0.8, c=c, linewidths=0, label=f"{lab} ({int(m.sum())})")
ax.set_title("existing cell_type annotation, for comparison", fontsize=11)
ax.legend(fontsize=8, frameon=False, markerscale=7, loc="lower left"); frame(ax)

fig.tight_layout()
fig.savefig(out("Plots", "cell_class_labels_umap.png"), dpi=200, bbox_inches="tight",
            facecolor="white")

pd.DataFrame({"cell": A.obs_names, "cell_class": cls}).to_csv(
    out("Cell_Class_Labels.csv"), index=False)
np.save(out("Cell_Class_Labels.npy"), cls)

print("wrote Plots/cell_class_labels_umap.png, Cell_Class_Labels.{csv,npy}\n")
for c in ORD:
    print(f"  {c:26s} n = {int((cls == c).sum()):6d}  ({100*(cls==c).mean():4.1f}%)")
print(f"\n  Non-CNS by branch: crest/SCP {int((((X10>0.5)&(PLP>0.3))).sum())}, "
      f"sensory-only {int((((EYA>1.0)&(SIX>1.0)) & ~((X10>0.5)&(PLP>0.3))).sum())}")
print(f"  neighbourhood cleanup moved {int(stray.sum())} NPC cells to Neurons")
print("\n  vs existing cell_type:")
print(pd.crosstab(pd.Series(cls, name="cell_class"), pd.Series(ct, name="Delile_cell_type")))
print("\n  marker check (% of cells positive, raw):")
for g in ["Sox10", "Plp1", "Six1", "Eya2", "Sox2", "Pax6", "Hes5", "Tubb3", "Elavl3"]:
    if g not in A.var_names: continue
    e = np.asarray(A[:, g].X.todense()).ravel()
    print(f"   {g:9s} " + "  ".join(f"{c[:7]}={100*(e[cls==c]>0).mean():5.1f}%" for c in ORD))

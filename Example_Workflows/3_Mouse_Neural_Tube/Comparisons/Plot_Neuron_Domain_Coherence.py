"""Do the default Seurat / Scanpy neighbourhoods organise the dorsoventral domains as
coherently as the ESFS neighbourhood does? Writes the table that Plot_Neighbourhood_Purity.py draws.

Restricted to the 19,568 cells labelled `Radley_cell_class == "Neurons"`. The target is the
column `Radley_interneuron_domains` of Interneuron_Domain_Labels.csv -- the twelve-domain
ground truth built by Neuron_Spatial_Domains.py and put in cell order by
Make_Interneuron_Domain_Labels.py -- and each neighbourhood is scored for how consistent that
label is among a cell's 50 nearest neighbours.

The label is fixed, external and identical for all three arms: nothing a method does changes
what it is being scored against.

Three neighbourhoods are compared, each built in the space its own workflow defines:

    Seurat   PCs 1-10 of the default workflow        euclidean   (FindNeighbors' own dims)
    Scanpy   PCs 1-50 of the default workflow        euclidean   (neighbors' n_pcs=None)
    ESFS     the 732 ES-GSS genes, log2(X+1)         correlation (get_gene_cluster_cell_UMAPs)

k is held at 50 for all three. The PC counts and metrics are NOT held constant, because those
are part of what each default workflow is; k is, because neighbour purity falls with k and
comparing one k against another would confound the comparison with its own parameter.

Neighbourhoods are built in each workflow's PCA / gene space rather than in its UMAP. The UMAP
is a stochastic 2D projection of that space, so scoring it would add its own distortion to the
quantity being compared. The UMAP version is reported alongside as a check.

Scores, computed over neighbours only, excluding the cell itself:
    purity      mean fraction of a cell's 50 neighbours sharing its domain
    adj_purity  purity corrected for chance given the domain frequencies
    gini        mean Gini impurity of the neighbour domain distribution  (lower better)
    entropy     mean Shannon entropy of the same                         (lower better)
    knn_acc     leave-one-out majority-vote accuracy over neighbours

Per domain, purity is reported against that domain's own chance level (its frequency among
neurons), because the domains differ in size by more than an order of magnitude -- dI5 holds
5,250 cells and V2b 363 -- and a raw purity is not comparable across them without it.

Output: Outputs/neuron_domain_coherence.csv, Outputs/Plots/neuron_domain_coherence.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd
import anndata as ad
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

K, NBOOT, MIN_N = 50, 2000, 40
SEURAT_PCS, SCANPY_PCS = 10, 50
COL = {"Seurat": "#C44E52", "Scanpy": "#DD8452", "ESFS": "#4C72B0"}
METHODS = ["Seurat", "Scanpy", "ESFS"]
RNG = np.random.default_rng(0)


def csc_columns(h5, key, names, want):
    """Pull named columns out of a CSC matrix stored in an h5ad, as a dense array."""
    g = h5[key]
    shape = tuple(g.attrs["shape"])
    indptr, indices, data = g["indptr"], g["indices"], g["data"]
    pos = {n: i for i, n in enumerate(names)}
    out = np.zeros((shape[0], len(want)), np.float32)
    for j, w in enumerate(want):
        c = pos[w]
        a, b = int(indptr[c]), int(indptr[c + 1])
        out[np.asarray(indices[a:b]), j] = np.asarray(data[a:b])
    return out


# ---------------------------------------------------------------- load
A = ad.read_h5ad(result("ES_adata.h5ad"), backed="r")
Cls = np.asarray(A.obs["Radley_cell_class"]).astype(str)
Var = np.asarray(A.var_names).astype(str)
Cells = np.asarray(A.obs_names).astype(str)
A.file.close()

### the interneuron domain labels (Make_Interneuron_Domain_Labels.py), which must be the same
### cells in the same order. keep_default_na=False keeps the label N/A as text.
Tab = pd.read_csv(result("Interneuron_Domain_Labels.csv"), dtype=str, keep_default_na=False)
assert np.array_equal(Tab["cell"].values, Cells), "label table is not cell-aligned to ES_adata"
Dom = Tab["Radley_interneuron_domains"].values

Neuron = Cls == "Neurons"
assert (Dom[~Neuron] == "N/A").all() and (Dom[Neuron] != "N/A").all()
Y = Dom[Neuron]
DV = [d for d in np.load(result("Neuron_Spatial_Domain_Order.npy"), allow_pickle=True)
      .astype(str)]
assert set(Y) == set(DV)

ES_GSS = np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str)
ES_GSS = np.array([g for g in ES_GSS if g in set(Var)])

h5 = h5py.File(result("ES_adata.h5ad"), "r")
Gss = np.log2(csc_columns(h5, "X", Var, ES_GSS) + 1)
h5.close()

print(f"neurons {int(Neuron.sum())} of {len(Cls)}  |  ES-GSS genes {len(ES_GSS)}  |  k={K}",
      flush=True)

# ------------------------------------------------------------ the three spaces
Seurat_PCA = pd.read_csv(result("Seurat_PCA.csv"))
assert np.array_equal(Seurat_PCA["cell"].astype(str).values, Cells)
Scanpy_PCA = np.load(result("Scanpy_PCA.npy"))

SPACE = {
    "Seurat": (Seurat_PCA[[f"PC_{i}" for i in range(1, SEURAT_PCS + 1)]].values[Neuron],
               "euclidean"),
    "Scanpy": (Scanpy_PCA[:, :SCANPY_PCS][Neuron], "euclidean"),
    "ESFS":   (Gss[Neuron], "correlation"),
}
CHECK = {
    "Seurat": pd.read_csv(result("Seurat_umap_coordinates.csv"))[["umap_1", "umap_2"]]
                .values[Neuron],
    "Scanpy": np.load(result("Scanpy_UMAP.npy"))[Neuron],
    "ESFS":   np.load(result("ES_UMAP_Embedding.npy"))[Neuron],
}


def neighbours(X, k, metric):
    """Row-standardising makes euclidean order-equivalent to correlation, which lets BLAS do
    the work -- brute correlation on this many cells is not tractable otherwise."""
    Z = np.asarray(X, np.float32)
    if metric == "correlation":
        Z = Z - Z.mean(1, keepdims=True)
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", metric="euclidean").fit(Z)
    return nn.kneighbors(Z, return_distance=False)[:, 1:]


CODES, INV = np.unique(Y, return_inverse=True)
FREQ = np.bincount(INV, minlength=len(CODES)) / len(INV)


def summary(idx):
    nb = INV[idx]
    same = (nb == INV[:, None]).mean(1)
    counts = np.stack([(nb == c).sum(1) for c in range(len(CODES))], 1).astype(float)
    p = counts / counts.sum(1, keepdims=True)
    gini = 1 - (p ** 2).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(p * np.log(p, where=p > 0, out=np.zeros_like(p))).sum(1)
    base = (FREQ ** 2).sum()
    return dict(purity=same.mean(),
                adj_purity=(same.mean() - base) / max(1 - base, 1e-12),
                gini=gini.mean(), entropy=ent.mean(),
                knn_acc=(CODES[counts.argmax(1)] == Y).mean())


def per_cell_purity(idx):
    return (INV[idx] == INV[:, None]).mean(1)


IDX, Pu, Overall = {}, {}, []
for m in METHODS:
    X, metric = SPACE[m]
    IDX[m] = neighbours(X, K, metric)
    Pu[m] = per_cell_purity(IDX[m])
    Overall.append(dict(method=m, space=f"{X.shape[1]}D {metric}", **summary(IDX[m])))

    ### UMAP check: the same label scored on each method's saved 2D embedding
    Overall.append(dict(method=m, space="2D euclidean (UMAP check)",
                        **summary(neighbours(CHECK[m], K, "euclidean"))))
    print(f"  {m:8s} done", flush=True)

O = pd.DataFrame(Overall)
print("\n=== overall, neurons only, target = Radley_interneuron_domains ===")
print(O.round(4).to_string(index=False))

# ------------------------------------------------------ per domain, paired differences
Rows = []
for d in DV:
    sel = Y == d
    if sel.sum() < MIN_N:
        continue
    row = dict(domain=d, n=int(sel.sum()), chance=float(FREQ[list(CODES).index(d)]),
               **{m: Pu[m][sel].mean() for m in METHODS})
    for ref in ["Seurat", "Scanpy"]:
        diff = (Pu["ESFS"] - Pu[ref])[sel]
        bs = np.array([diff[RNG.integers(0, len(diff), len(diff))].mean()
                       for _ in range(NBOOT)])
        row[f"diff_vs_{ref}"] = diff.mean()
        row[f"lo_vs_{ref}"] = np.percentile(bs, 2.5)
        row[f"hi_vs_{ref}"] = np.percentile(bs, 97.5)
    Rows.append(row)
R = pd.DataFrame(Rows)
R.to_csv(out("neuron_domain_coherence.csv"), index=False)

# ------------------------------------------------------------------------- figure
### kept in dorsoventral order rather than sorted by effect: the domains are an ordered axis
### and re-ordering them would throw that away
order = list(R["domain"])
y = np.arange(len(order))
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})

ax = axs[0]
for i, d in enumerate(order):
    r = R[R.domain == d].iloc[0]
    vals = [r[m] for m in METHODS]
    ax.plot([min(vals), max(vals)], [i, i], color="#999999", lw=1.6, zorder=1)
    ax.scatter(r["chance"], i, marker="|", s=90, color="#444444", zorder=3, linewidth=1.3)
    for m in METHODS:
        ax.scatter(r[m], i, s=52, color=COL[m], zorder=2, edgecolor="black", linewidth=0.4)
    best = max(r["Seurat"], r["Scanpy"])
    rel = 100 * (r["ESFS"] - best) / best
    ax.text(max(vals) + 0.015, i, f"{rel:+.0f}%", va="center", fontsize=8,
            fontweight="bold" if abs(rel) > 15 else "normal")
ax.set_yticks(y)
ax.set_yticklabels([f"{d}  (n={int(R[R.domain == d]['n'].iloc[0])})" for d in order],
                   fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("mean neighbour purity")
ax.set_title("A  per dorsoventral domain, neurons only", fontsize=10, loc="left")
handles = [plt.Line2D([], [], marker="o", lw=0, color=COL[m], label=m) for m in METHODS]
handles.append(plt.Line2D([], [], marker="|", lw=0, color="#444444", label="chance"))
### below the axes: every interior position collides with a row, because the three points plus
### the chance tick plus the relative-change label leave no empty band at any height
ax.legend(handles=handles, fontsize=8, frameon=False, ncol=4,
          loc="upper center", bbox_to_anchor=(0.5, -0.10))
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(0, None)

ax = axs[1]
M = R.set_index("domain").loc[order]
for ref, off, mk, c in [("Seurat", -0.17, "o", "#C44E52"), ("Scanpy", 0.17, "s", "#DD8452")]:
    ax.errorbar(M[f"diff_vs_{ref}"], y + off,
                xerr=[M[f"diff_vs_{ref}"] - M[f"lo_vs_{ref}"],
                      M[f"hi_vs_{ref}"] - M[f"diff_vs_{ref}"]],
                fmt=mk, ms=5, color=c, ecolor=c, elinewidth=1.4, capsize=2.5, lw=0,
                label=f"ESFS - {ref}")
ax.axvline(0, color="k", lw=1, ls="--")
ax.set_yticks(y)
ax.set_yticklabels(order, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("purity change, 95% bootstrap CI")
ax.set_title("B  paired difference per domain", fontsize=10, loc="left")
ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.10))
ax.spines[["top", "right"]].set_visible(False)

ov = O[~O.space.str.contains("UMAP")].set_index("method")
fig.suptitle("Dorsoventral domain neighbourhood coherence in neurons  "
             f"(Radley_interneuron_domains, n={int(Neuron.sum())}, k={K})\n"
             f"mean purity  Seurat {ov.loc['Seurat','purity']:.3f}   "
             f"Scanpy {ov.loc['Scanpy','purity']:.3f}   "
             f"ESFS {ov.loc['ESFS','purity']:.3f}", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(out("Plots", "neuron_domain_coherence.png"), dpi=250, bbox_inches="tight",
            facecolor="white")

for ref in ["Seurat", "Scanpy"]:
    better = int((R[f"lo_vs_{ref}"] > 0).sum())
    worse = int((R[f"hi_vs_{ref}"] < 0).sum())
    print(f"\nvs {ref}: ESFS better on {better}, worse on {worse}, of {len(R)} domains "
          "(95% CI excluding zero)")
print()
print(R[["domain", "n", "chance"] + METHODS + ["diff_vs_Seurat", "diff_vs_Scanpy"]].round(3)
      .to_string(index=False))

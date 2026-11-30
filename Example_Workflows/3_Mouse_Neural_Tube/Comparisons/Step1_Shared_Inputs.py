"""Comparators, step 1: freeze the inputs that MRtree, CHOIR and Hotspot start from.

Fairness rests on one thing: each method sees the same cells, the same gene universe and the
same neighbourhood graph. Anything a method derives for itself is noted rather than silently
allowed to differ.

  * Counts come from Delile2019_Raw_Counts.h5ad. The ESFS workflow normalises and scales
    adata.X in place, so ES_adata.h5ad does not hold counts. The gene universe is the 15,933
    genes of ES_adata.h5ad, the ones that survive create_scaled_matrix, so every method
    searches exactly what ESFS searched.
  * Hotspot runs on all of these genes, CHOIR takes the ES-GSS set as var_features, and MRtree
    only ever sees the kNN graph.

Written to Outputs/Comparators/:
  shared_input.h5ad     raw counts over the 15,933 ESFS genes, plus obs
  shared_obs.csv        cell metadata, including Radley_cell_class
  shared_knn.npz        k=50 correlation kNN graph in the ES-GSS expression space
  shared_knn_dist.npz   the same graph's distances, which Hotspot consumes
  leiden_sweep.csv      Leiden labels over a resolution sweep -- MRtree's required input
  shared_pca.csv/.npy   PCA of the ES-GSS matrix, CHOIR's reduction
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import time
import numpy as np, pandas as pd, h5py, scipy.sparse as sp
import anndata as ad, scanpy as sc
from anndata.io import read_elem
from pynndescent import NNDescent

SUB = "Comparators"       # sub-folder that holds the comparator inputs and results
K_NN = 50
N_PCS = 50
RESOLUTIONS = np.round(np.arange(0.1, 3.01, 0.1), 2)   # MRtree reconciles across resolutions

print("reading Delile2019_Raw_Counts.h5ad", flush=True)
with h5py.File(data("Delile2019_Raw_Counts.h5ad"), "r", locking=False) as F:
    Names = np.array([x.decode() if isinstance(x, bytes) else x
                      for x in F["var"][F["var"].attrs.get("_index", "_index")][:]])
    X = read_elem(F["X"]); Obs = read_elem(F["obs"])

### the genes of the ESFS workflow: var_names of the saved ES_adata.h5ad
with h5py.File(result("ES_adata.h5ad"), "r", locking=False) as F:
    ESFS = np.array([x.decode() if isinstance(x, bytes) else x
                     for x in F["var"][F["var"].attrs.get("_index", "_index")][:]]).astype(str)
ES_GSS = np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str)
Pos = {g: i for i, g in enumerate(Names)}
Missing = [g for g in ESFS if g not in Pos]
if Missing:
    raise SystemExit(f"{len(Missing)} ESFS genes absent from the counts matrix: {Missing[:5]}")
Keep = np.array([Pos[g] for g in ESFS])
X = X.tocsc()[:, Keep].tocsr() if sp.issparse(X) else X[:, Keep]
Vals = X.data if sp.issparse(X) else np.asarray(X).ravel()
print(f"  counts {X.shape}, integer={np.allclose(Vals, np.round(Vals))}", flush=True)

A = ad.AnnData(X=X, obs=Obs, var=pd.DataFrame(index=ESFS))
A.write_h5ad(out(SUB, "shared_input.h5ad"), compression="gzip")
Obs.to_csv(out(SUB, "shared_obs.csv"))
print(f"  shared_input.h5ad {A.shape}; obs columns {list(Obs.columns)}", flush=True)

### ---- shared kNN graph, in the ES-GSS expression space -------------------------------------
Xc = X.tocsc() if sp.issparse(X) else sp.csc_matrix(X)
GI = {g: i for i, g in enumerate(ESFS)}
Space = np.log2(np.asarray(Xc[:, [GI[g] for g in ES_GSS]].todense()) + 1).astype(np.float32)
t = time.time()
ix = NNDescent(Space, metric="correlation", n_neighbors=K_NN + 1, random_state=42, verbose=False)
nb, dist = ix.neighbor_graph
nb = nb[:, 1:K_NN + 1]; dist = dist[:, 1:K_NN + 1]
n = Space.shape[0]
Rows = np.repeat(np.arange(n), K_NN)
W = sp.csr_matrix((np.ones(nb.size, dtype=np.float32), (Rows, nb.ravel())), shape=(n, n))
Dm = sp.csr_matrix((dist.ravel().astype(np.float32), (Rows, nb.ravel())), shape=(n, n))
sp.save_npz(out(SUB, "shared_knn.npz"), W); sp.save_npz(out(SUB, "shared_knn_dist.npz"), Dm)
print(f"  kNN graph k={K_NN} over {len(ES_GSS)} ES-GSS genes in {time.time()-t:.0f}s", flush=True)

### ---- PCA of the same space, CHOIR's reduction ----------------------------------------------
### sklearn PCA on the mean-centred matrix. The columns must be
### named "<something>_<positive integer>": Seurat's CreateDimReducObject parses the trailing
### integer off each column name and rejects the object otherwise.
from sklearn.decomposition import PCA
Emb = PCA(n_components=N_PCS, random_state=42).fit_transform(Space - Space.mean(0))
np.save(out(SUB, "shared_pca.npy"), Emb)
pd.DataFrame(Emb, index=Obs.index,
             columns=[f"PC_{i+1}" for i in range(N_PCS)]).to_csv(out(SUB, "shared_pca.csv"))
print(f"  PCA {Emb.shape}", flush=True)

### ---- Leiden sweep, MRtree's input ----------------------------------------------------------
L = ad.AnnData(X=sp.csr_matrix((n, 1), dtype=np.float32), obs=Obs)
L.obsp["connectivities"] = W; L.obsp["distances"] = Dm
L.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances",
                      "params": {"n_neighbors": K_NN, "method": "umap", "metric": "correlation"}}
Sweep = {}
for r in RESOLUTIONS:
    sc.tl.leiden(L, resolution=float(r), key_added=f"r{r}", flavor="igraph",
                 n_iterations=2, directed=False)
    Sweep[f"r{r}"] = L.obs[f"r{r}"].astype(str).values
    print(f"  leiden r={r}: {len(np.unique(Sweep[f'r{r}']))} clusters", flush=True)
pd.DataFrame(Sweep, index=Obs.index).to_csv(out(SUB, "leiden_sweep.csv"))
print("\nDone.", flush=True)

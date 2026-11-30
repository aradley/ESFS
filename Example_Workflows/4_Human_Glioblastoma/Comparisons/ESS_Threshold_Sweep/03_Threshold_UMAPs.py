"""Cell UMAPs of the glioblastoma ESFS embedding at five thresholds of ES batch gene filtering, for
the bottom row of the threshold figure.

Five thresholds from the sweep of 01_Prepare_Sweep.py, so each UMAP is a point drawn in the
figure's top panel: 0.003, 0.01, 0.03, 0.1 (a factor of about sqrt(10) apart, anchored on the
workflow's 0.01) and 0.6, where nothing is excluded at all (max ESS 0.594).

The embedding is built exactly as Human_Glioblastoma_Workflow.ipynb builds it, by the same
function: esfs.get_gene_cluster_cell_UMAPs on the threshold's ES-GSS genes, n_neighbors=50,
min_dist=0.1, log_transformed=True, correlation metric. The workflow leaves random_state unset,
so its own embedding (ES_UMAP_Embedding.npy) cannot be re-drawn bit for bit. All five here use
random_state=42 so they differ only by gene set. The agreement between the t = 0.01 run and the
stored embedding is printed as the share of each spot's 15 nearest UMAP neighbours they have in
common, a diagnostic and not a check. It is low (0.023): the two runs differ by UMAP's run-to-run
variability on these diffuse spot data.

UMAP axes carry no units and each run picks its own orientation, so for display every embedding
is rotated and reflected onto the t = 0.01 one by orthogonal Procrustes. A rigid transform
cannot move a spot relative to its neighbours. Raw and aligned coordinates are both saved.

Reads:  ESS_Threshold_Sweep/Sweep_Gene_Sets.npz and Sweep_Spots.npz, ES_adata.h5ad,
        ES_GSS_Genes.npy, ES_UMAP_Embedding.npy
Writes: Outputs/ESS_Threshold_Sweep/ESS_Threshold_UMAPs.npz

    python Comparisons/ESS_Threshold_Sweep/03_Threshold_UMAPs.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import time, warnings
import numpy as np, h5py, anndata as ad, pandas as pd
from scipy.linalg import orthogonal_procrustes
warnings.filterwarnings("ignore")
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem
import esfs

SW = "ESS_Threshold_Sweep"          # sub-folder that holds the sweep's files
THRESHOLDS, REF, SEED = [0.003, 0.01, 0.03, 0.1, 0.6], 0.01, 42

GS = np.load(result(SW, "Sweep_Gene_Sets.npz"), allow_pickle=True)
SP = np.load(result(SW, "Sweep_Spots.npz"), allow_pickle=True)
sets = {t: GS[f"gss_{t:g}"].astype(str) for t in THRESHOLDS}
assert np.array_equal(sets[REF], np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str))
with h5py.File(result("ES_adata.h5ad"), "r") as h5:
    var = h5["var/_index"][:].astype(str)
    X = read_elem(h5["X"]).tocsc()
union = sorted(set().union(*[set(v) for v in sets.values()]), key={g: i for i, g in enumerate(var)}.get)
pos = {g: i for i, g in enumerate(var)}
A = ad.AnnData(X=X[:, [pos[g] for g in union]].tocsr())
A.var_names = union
A.obs_names = SP["spots"].astype(str)
del X

UM = {}
for t in THRESHOLDS:
    t0 = time.time()
    E, _ = esfs.get_gene_cluster_cell_UMAPs(A, specific_genes=list(sets[t]), n_neighbors=50,
                                            min_dist=0.1, log_transformed=True,
                                            random_state=SEED)
    UM[f"{t:g}"] = np.asarray(E[0], np.float32)
    print(f"  t = {t:<6g} ({len(sets[t])} genes) umap done [{time.time()-t0:.0f}s]", flush=True)

# diagnostic: the stored workflow embedding is drawn with random_state unset
from sklearn.neighbors import NearestNeighbors
W = np.load(result("ES_UMAP_Embedding.npy"))
k = 15
a = NearestNeighbors(n_neighbors=k + 1).fit(UM[f"{REF:g}"]).kneighbors(return_distance=False)
b = NearestNeighbors(n_neighbors=k + 1).fit(W).kneighbors(return_distance=False)
share = np.mean([len(set(x) & set(y)) / (k + 1) for x, y in zip(a, b)])
print(f"t = {REF:g} (seed {SEED}) vs the workflow's stored embedding (seed unset): "
      f"{share:.3f} of each spot's {k} nearest UMAP neighbours shared", flush=True)

AL = {}
C0 = UM[f"{REF:g}"] - UM[f"{REF:g}"].mean(0)
for key, V in UM.items():
    Vc = V - V.mean(0)
    Rm, _ = orthogonal_procrustes(Vc, C0)
    assert abs(abs(np.linalg.det(Rm)) - 1) < 1e-6, "Procrustes matrix is not orthogonal"
    AL[key] = (Vc @ Rm).astype(np.float32)
np.savez_compressed(out(SW, "ESS_Threshold_UMAPs.npz"), spots=SP["spots"], tumour=SP["tumour"],
                    thresholds=np.array(THRESHOLDS), knn15_shared_with_workflow=share,
                    **{f"raw_{k_}": v for k_, v in UM.items()},
                    **{f"aligned_{k_}": v for k_, v in AL.items()})
print("wrote ESS_Threshold_UMAPs.npz")

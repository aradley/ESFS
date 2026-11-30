"""Hotspot on the Ravi et al. 2022 glioblastoma data, with the ESFS workflow's spot neighbourhoods.

  --stage knn       k = 50 correlation kNN over the 894 ES-GSS genes (ES_GSS_Genes.npy), on the
                    workflow's own normalised matrix (normalize_total(1e4, exclude_highly_expressed)
                    + scale, zero_center=False: the X of ES_adata.h5ad). NNDescent, correlation,
                    51 neighbours with self dropped, random_state 42. Spot order is checked against
                    ravi_counts.h5ad.
                                                -> Hotspot_ESGSS/ravi_knn_dist_esgss894.npz
  --stage hotspot   Hotspot with the DANB model on every gene passing min_cells=100 (17,134),
                    FDR 0.05, local correlations on all genes, package-default modules
                    (min_gene_threshold 20, core_only), on that graph.
                                                -> Hotspot_ESGSS/ravi_hotspot_*_esgss894.*
                    The local correlation Z matrix (about 21 h on 64 cores) is saved the moment it
                    is computed, before modules are built.
  --stage modules   modules and module scores only, from that saved matrix (no recomputation).

Module building recurses once per level of the gene dendrogram. On this graph the dendrogram is
deeper than Python's default limit of 1,000, so it runs in a thread with a 1 GB stack and a
recursion limit of 200,000 -- checked on a worst-case 17,134-leaf chain, which fails at the
default limit and passes with this.

The number of worker processes of the hotspot stage is read from SLURM_CPUS_PER_TASK and must
exceed 1.

Reads:  ES_adata.h5ad and ES_GSS_Genes.npy (workflow notebook), ravi_counts.h5ad (Step1_Ravi_Prep.py)
Writes: Outputs/Hotspot_ESGSS/

    python Comparisons/Hotspot_ESGSS.py --stage knn
    python Comparisons/Hotspot_ESGSS.py --stage hotspot
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import time
import threading
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp

HS = "Hotspot_ESGSS"                       # sub-folder that holds every Hotspot file
KNN = "ravi_knn_dist_esgss894.npz"
SFX = "_esgss894"
K_NN, FDR = 50, 0.05


def knn():
    import h5py
    import anndata as ad
    from pynndescent import NNDescent
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem
    with h5py.File(result("ES_adata.h5ad"), "r") as f:
        genes = np.asarray(f["var"][f["var"].attrs["_index"]]).astype(str)
        spots = np.asarray(f["obs"][f["obs"].attrs["_index"]]).astype(str)
        X = read_elem(f["X"]).tocsc()
    G = np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str)
    pos = {g: i for i, g in enumerate(genes)}
    assert all(g in pos for g in G), "an ES-GSS gene is missing from the matrix"
    Space = np.asarray(X[:, [pos[g] for g in G]].todense(), dtype=np.float32)
    counts_spots = np.asarray(ad.read_h5ad(result("ravi_counts.h5ad"), backed="r").obs_names).astype(str)
    assert np.array_equal(counts_spots, spots), "spot order differs from ravi_counts.h5ad"
    print(f"space {Space.shape} from {len(G)} ES-GSS genes", flush=True)
    t = time.time()
    nb, di = NNDescent(Space, metric="correlation", n_neighbors=K_NN + 1, random_state=42).neighbor_graph
    ### drop each spot's own entry wherever it sits (normally column 0)
    keep = nb != np.arange(len(nb))[:, None]
    nb = np.vstack([r[k][:K_NN] for r, k in zip(nb, keep)])
    di = np.vstack([r[k][:K_NN] for r, k in zip(di, keep)])
    ### correlation distance is 1 - r, which rounding takes just below 0 for near-identical spots;
    # Hotspot (sklearn, precomputed) refuses any negative distance, so those are set to 0
    neg = di < 0
    print(f"{int(neg.sum())} negative distances (min {di.min():.2e}) set to 0", flush=True)
    di = np.maximum(di, 0)
    n = Space.shape[0]
    Dist = sp.csr_matrix((di.ravel().astype(np.float32), (np.repeat(np.arange(n), K_NN), nb.ravel())), shape=(n, n))
    ### every spot keeps all K_NN neighbours as stored entries, zeros included
    assert np.all(np.diff(Dist.indptr) == K_NN) and Dist.data.min() >= 0
    sp.save_npz(out(HS, KNN), Dist)
    print(f"kNN k={K_NN} in {(time.time() - t) / 60:.1f} min -> {KNN}", flush=True)


def deep(fn, *args):
    """Run fn in a thread deep enough for Hotspot's recursive walk of a deep gene dendrogram."""
    sys.setrecursionlimit(200000)
    threading.stack_size(1 << 30)
    out, err = [], []
    def go():
        try:
            out.append(fn(*args))
        except BaseException as e:
            err.append(e)
    t = threading.Thread(target=go); t.start(); t.join()
    if err:
        raise err[0]
    return out[0]


def build_hotspot():
    import anndata as ad
    import hotspot
    A = ad.read_h5ad(result("ravi_counts.h5ad"))
    A.obsp["knn"] = sp.load_npz(result(HS, KNN))
    A.obs["total_counts"] = np.asarray(A.X.sum(1)).ravel()
    print(f"{A.shape}, {os.environ.get('SLURM_CPUS_PER_TASK', '1')} cores, graph {KNN}", flush=True)
    hs = hotspot.Hotspot(A, model="danb", distances_obsp_key="knn", umi_counts_obs_key="total_counts")
    hs.create_knn_graph(weighted_graph=False, n_neighbors=K_NN)
    return A, hs


def modules(hs):
    """Modules and module scores from hs.local_correlation_z, then everything written."""
    Modules = deep(lambda: hs.create_modules(min_gene_threshold=20, core_only=True, fdr_threshold=FDR))
    Scores = deep(hs.calculate_module_scores)
    Valid = [m for m in sorted(Modules.unique()) if m != -1]
    print(f"modules: {len(Valid)} (unassigned genes: {int((Modules == -1).sum())})", flush=True)
    Scores.to_csv(out(HS, f"ravi_hotspot_scores{SFX}.csv"))
    Modules.to_frame("module").to_csv(out(HS, f"ravi_hotspot_modules{SFX}.csv"))
    print("Done.", flush=True)


def hotspot_run():
    Jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    assert Jobs > 1, "jobs must exceed 1 or Hotspot silently runs serially"
    A, hs = build_hotspot()
    t = time.time()
    Auto = hs.compute_autocorrelations()
    print(f"autocorrelations {time.time() - t:.0f}s, {int((Auto.FDR < FDR).sum())} significant of {A.shape[1]}", flush=True)
    Auto.to_csv(out(HS, f"ravi_hotspot_autocorrelations{SFX}.csv"))
    Genes = list(A.var_names)
    print(f"local correlations on all {len(Genes)} genes", flush=True)
    t = time.time()
    hs.compute_local_correlations(Genes, jobs=Jobs)
    print(f"  took {(time.time() - t) / 3600:.2f} h", flush=True)
    ### checkpoint first: the matrix is the expensive part
    np.save(out(HS, f"ravi_hotspot_lcz{SFX}.npy"), hs.local_correlation_z.values.astype(np.float32))
    pd.Series(hs.local_correlation_z.index).to_csv(out(HS, f"ravi_hotspot_lcz_genes{SFX}.csv"), index=False, header=False)
    print("local correlation Z saved", flush=True)
    modules(hs)


def modules_run():
    A, hs = build_hotspot()
    genes = pd.read_csv(result(HS, f"ravi_hotspot_lcz_genes{SFX}.csv"), header=None)[0].astype(str).values
    Z = np.load(result(HS, f"ravi_hotspot_lcz{SFX}.npy")).astype(np.float64)
    hs.local_correlation_z = pd.DataFrame(Z, index=genes, columns=genes)
    print(f"local correlation Z {Z.shape} loaded", flush=True)
    modules(hs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["knn", "hotspot", "modules"])
    a = ap.parse_args()
    {"knn": knn, "hotspot": hotspot_run, "modules": modules_run}[a.stage]()

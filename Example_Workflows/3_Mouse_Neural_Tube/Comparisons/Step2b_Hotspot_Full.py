"""Comparators, step 5: Hotspot on the full 15,933-gene set, on the shared kNN graph.

Hotspot selects informative genes by local autocorrelation on a kNN graph, then groups the
correlated ones into modules and scores every cell against each module. Every gene enters the
module step, so that Hotspot searches the same genes ES-FMG does. What is shared with the other
methods is the neighbourhood -- the k=50 correlation graph in the ES-GSS space.

Two things make the full gene set possible:
  - fork, not spawn, so the dense count matrix is shared across workers instead of copied into
    each one (3.2 GB x N workers otherwise)
  - enough memory to absorb the pair and result lists that compute_hs_pairs_centered_cond
    materialises in full (126.9M entries each)

jobs is taken from SLURM_CPUS_PER_TASK, which must be set to more than 1. Hotspot dispatches on
`if jobs > 1`, so any non-positive value silently selects the SERIAL path.

Output (Outputs/Comparators/): hotspot_module_scores.npy (cells x modules, read by
Figure_Scripts/Plot_Cell_Population_Comparisons.py), hotspot_module_names.npy,
hotspot_autocorrelations_full.csv, hotspot_modules_full.csv, hotspot_module_scores_full.csv,
hotspot_local_correlation_z.npy, hotspot_lcz_genes.csv, results_Hotspot.npz
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import time
import numpy as np, pandas as pd, scipy.sparse as sp
import anndata as ad, hotspot

SUB = "Comparators"      # sub-folder that holds the comparator inputs and results
K_NN = 50                # matched to the ESFS workflow, not Hotspot's default of 30
FDR = 0.05
GROUP_PERCENTILE = 90    # a module's cell group = cells above this percentile of its score


def main():
    Jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    assert Jobs > 1, "jobs must exceed 1 or Hotspot silently runs serially"
    print(f"host {os.uname().nodename}, jobs={Jobs}", flush=True)

    A = ad.read_h5ad(result(SUB, "shared_input.h5ad"))
    A.obsp["shared_knn"] = sp.load_npz(result(SUB, "shared_knn_dist.npz"))
    A.obs["total_counts"] = np.asarray(A.X.sum(1)).ravel()
    print(f"{A.shape} on the shared k={K_NN} graph", flush=True)

    hs = hotspot.Hotspot(A, model="danb", distances_obsp_key="shared_knn",
                         umi_counts_obs_key="total_counts")
    hs.create_knn_graph(weighted_graph=False, n_neighbors=K_NN)

    t = time.time()
    Auto = hs.compute_autocorrelations()
    print(f"autocorrelations: {time.time()-t:.0f}s, "
          f"{int((Auto.FDR < FDR).sum())} significant of {A.shape[1]}", flush=True)
    Auto.to_csv(out(SUB, "hotspot_autocorrelations_full.csv"))

    ### ALL genes, not the significant subset and not a top-N cut: the whole point of this run is
    # that Hotspot gets to search the same space ES-FMG does.
    Genes = list(A.var_names)
    N_Pairs = len(Genes) * (len(Genes) - 1) // 2
    print(f"\nlocal correlations on all {len(Genes)} genes = {N_Pairs:,} pairs", flush=True)
    t = time.time()
    hs.compute_local_correlations(Genes, jobs=Jobs)
    print(f"  took {(time.time()-t)/3600:.2f} h", flush=True)

    ### package defaults -- not tuned to produce a target module count
    Modules = hs.create_modules(min_gene_threshold=20, core_only=True, fdr_threshold=FDR)
    Scores = hs.calculate_module_scores()
    Valid = [m for m in sorted(Modules.unique()) if m != -1]
    print(f"modules: {len(Valid)} (unassigned genes: {int((Modules==-1).sum())})", flush=True)

    Masks, Labels, GeneLists = [], [], []
    for m in Valid:
        s = Scores[m].values
        Masks.append(s > np.percentile(s, GROUP_PERCENTILE))
        Labels.append(f"Hotspot_module_{m}")
        gs = Modules[Modules == m].index.tolist()
        GeneLists.append(sorted(gs, key=lambda g: -Auto.loc[g, "Z"]))
    np.savez_compressed(out(SUB, "results_Hotspot.npz"), groups=np.vstack(Masks).T.astype(np.int8),
                        labels=np.array(Labels), genes=np.array(GeneLists, dtype=object))
    Modules.to_frame("module").to_csv(out(SUB, "hotspot_modules_full.csv"))
    Scores.to_csv(out(SUB, "hotspot_module_scores_full.csv"))
    ### float32 .npy, not CSV: this is a 15,933 x 15,933 matrix (254M values). As gzipped text it
    # would be tens of GB and unreadable in reasonable time; as float32 it is 1.0 GB and loads
    # with mmap, which is what the module-parameter sweep needs to re-cut modules cheaply.
    np.save(out(SUB, "hotspot_local_correlation_z.npy"),
            hs.local_correlation_z.values.astype(np.float32))
    pd.Series(hs.local_correlation_z.index).to_csv(out(SUB, "hotspot_lcz_genes.csv"),
                                                   index=False, header=False)
    ### Plot_Cell_Population_Comparisons.py reads the per-cell module scores as a cells x modules
    # matrix.
    np.save(out(SUB, "hotspot_module_scores.npy"),
            np.vstack([Scores[m].values for m in Valid]).T.astype(np.float32))
    np.save(out(SUB, "hotspot_module_names.npy"),
            np.array([f"Hotspot_m{m}" for m in Valid]))
    print("Done.", flush=True)


if __name__ == "__main__":
    main()

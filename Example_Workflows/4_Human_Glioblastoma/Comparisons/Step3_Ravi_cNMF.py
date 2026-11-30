"""cNMF on the Ravi et al. 2022 glioblastoma data, following the package's standard workflow:
prepare -> factorize -> combine -> k_selection_plot. Step3b_cNMF_Resume.py then chooses k and runs
the consensus step.

cNMF does its own gene selection (num_highvar_genes) and its own normalisation, so it is given
the raw counts over the same gene universe Hotspot searches. It does NOT take the ESFS kNN graph:
cNMF is a matrix factorisation with no neighbourhood concept, so there is nothing to supply it
with.

factorize is split across processes with cNMF's own worker_i/total_workers interface, which is
how the package intends replicates to be parallelised. The number of workers is read from
SLURM_CPUS_PER_TASK (1 if unset).

Reads:  ravi_counts.h5ad (Step1_Ravi_Prep.py)
Writes: Outputs/cnmf/ (the cNMF working directory), and, if cNMF rejects spots with no counts over
        its overdispersed genes, Outputs/ravi_cnmf_dropped_cells.csv and Outputs/ravi_counts_cnmf.h5ad

    python Comparisons/Step3_Ravi_cNMF.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import multiprocessing as mp
import numpy as np, pandas as pd
from cnmf import cNMF

OUT = out("cnmf") + os.sep          # the cNMF working directory
NAME = "ravi"
K_RANGE = np.arange(5, 31)
N_ITER = 100            # cNMF's standard replicate count
N_HIGHVAR = 2000        # cNMF default
DENSITY = 0.10          # standard consensus filtering threshold


def _worker(args):
    i, total = args
    cNMF(output_dir=OUT, name=NAME).factorize(worker_i=i, total_workers=total)
    return i


def main():
    W = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    os.makedirs(OUT, exist_ok=True)
    C = cNMF(output_dir=OUT, name=NAME)

    print(f"prepare: k={K_RANGE[0]}..{K_RANGE[-1]}, n_iter={N_ITER}, "
          f"{N_HIGHVAR} high-variance genes", flush=True)
    Counts_Fn = result("ravi_counts.h5ad")
    try:
        C.prepare(counts_fn=Counts_Fn, components=K_RANGE,
                  n_iter=N_ITER, seed=14, num_highvar_genes=N_HIGHVAR)
    except Exception as E:
        ### cNMF refuses to run when a cell has zero counts across the overdispersed genes it
        # selected -- it would divide by zero when normalising. A handful of spots in this
        # dataset are that sparse. The offending cells are identified using cNMF's OWN gene
        # list, written to disk before it quit, rather than by guessing a count threshold.
        if "zero counts of overdispersed genes" not in str(E): raise
        import anndata as ad, scipy.sparse as sp
        Genes = pd.read_csv(f"{OUT}{NAME}/{NAME}.overdispersed_genes.txt",
                            header=None)[0].astype(str).tolist()
        A = ad.read_h5ad(Counts_Fn)
        Use = [g for g in Genes if g in set(A.var_names)]
        Tot = np.asarray(A[:, Use].X.sum(1)).ravel()
        Drop = np.asarray(A.obs_names)[Tot <= 0]
        print(f"  {len(Drop)} cells have zero counts over cNMF's {len(Use)} overdispersed "
              f"genes; dropping them and retrying", flush=True)
        pd.Series(Drop).to_csv(out("ravi_cnmf_dropped_cells.csv"), index=False, header=False)
        A = A[Tot > 0].copy()
        Counts_Fn = out("ravi_counts_cnmf.h5ad")
        A.write_h5ad(Counts_Fn, compression="gzip")
        print(f"  retrying prepare on {A.shape[0]} cells", flush=True)
        C.prepare(counts_fn=Counts_Fn, components=K_RANGE,
                  n_iter=N_ITER, seed=14, num_highvar_genes=N_HIGHVAR)

    print(f"factorize across {W} workers...", flush=True)
    with mp.Pool(W) as p:
        for i in p.imap_unordered(_worker, [(i, W) for i in range(W)]):
            print(f"  worker {i} done", flush=True)

    C.combine()
    C.k_selection_plot(close_fig=True)



if __name__ == "__main__":
    main()

"""cNMF on the mouse colon counts: the factors that ES-FMG genes are compared with.

Run:  python Comparisons/Run_cNMF.py

Reads   Data/Paragi2022_Raw_Counts.h5ad
        cNMF_Genes.txt (saved output, see workflow_paths.result): the 2318 genes cNMF is run on
Writes  Outputs/cNMF/                         the counts file given to cNMF and the cNMF working folder
        Outputs/colon_cnmf_k_selection.csv    stability and error for each number of factors
        Outputs/colon_cnmf_usage_k90.csv      normalised usages at 90 factors
        Outputs/cNMF_Latent_Factors.txt       consensus usages at 90 factors, the file the figure code reads

Settings: the raw counts of 2318 genes, 20 to 200 factors in steps of 10, 500 iterations for each
number of factors, seed 14, then combine, k_selection_plot and consensus at 90 factors with
density threshold 2.0.

The factorisations are shared between SLURM_CPUS_PER_TASK single-threaded workers (1 if it is not
set). With RT_RESUME=1 the script continues an interrupted run in the same folder: it runs only the
factorisations that have no output file yet, then the remaining stages. RT_STAGE lines print the
wall-clock minutes of each stage.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out

import time, shutil, multiprocessing as mp
import numpy as np
import anndata as ad
from cnmf import cNMF
from cnmf.cnmf import load_df_from_npz

COUNTS = out("cNMF", "cNMF_adata.h5ad")
OUT = os.path.dirname(COUNTS) + "/"
NAME = "cNMF_Results"
K_RANGE = np.arange(20, 210, 10)
N_ITER = 500
N_GENES = 2318
SEED = 14
K_USED = 90
DENSITY = 2.00
RESUME = os.environ.get("RT_RESUME", "0") == "1"


def _worker(args):
    i, total = args
    cNMF(output_dir=OUT, name=NAME).factorize(worker_i=i, total_workers=total, skip_completed_runs=RESUME)
    return i


def stage(name, t0):
    print(f"RT_STAGE {name} {(time.time()-t0)/60:.4f}", flush=True)


def main():
    t_all = time.time()
    W = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    C = cNMF(output_dir=OUT, name=NAME)
    if RESUME:
        print("RT_RESUME: continuing the factorization of an earlier job in the same folder; prepare is not repeated", flush=True)
    else:
        ### The counts given to cNMF: the raw counts of the genes in cNMF_Genes.txt.
        Genes = [g.strip() for g in open(result("cNMF_Genes.txt")) if g.strip()]
        assert len(Genes) == N_GENES, "cNMF_Genes.txt should list %d genes" % N_GENES
        Counts = ad.read_h5ad(data("Paragi2022_Raw_Counts.h5ad"))[:, Genes].copy()
        del Counts.obsm["spatial_coordinates"]
        ### esfs.write_h5ad saves with gzip compression and also works with pandas 3 and later.
        import esfs
        esfs.write_h5ad(Counts, COUNTS)

        print(f"prepare: k={K_RANGE[0]}..{K_RANGE[-1]} step 10, n_iter={N_ITER}, {N_GENES} genes, seed {SEED}", flush=True)
        t0 = time.time()
        C.prepare(counts_fn=COUNTS, components=K_RANGE, n_iter=N_ITER, seed=SEED, num_highvar_genes=N_GENES)
        stage("cnmf_prepare", t0)

    print(f"factorize across {W} workers...", flush=True)
    t0 = time.time()
    with mp.Pool(W) as p:
        for i in p.imap_unordered(_worker, [(i, W) for i in range(W)]):
            print(f"  worker {i} done", flush=True)
    stage("cnmf_factorize", t0)

    t0 = time.time()
    C.combine()
    stage("cnmf_combine", t0)
    t0 = time.time()
    C.k_selection_plot(close_fig=True)
    stage("cnmf_k_selection", t0)
    Stats = load_df_from_npz(f"{OUT}{NAME}/{NAME}.k_selection_stats.df.npz")
    Stats.to_csv(out("colon_cnmf_k_selection.csv"))
    print("k selection stats:", flush=True)
    print(Stats.to_string(), flush=True)
    V = Stats.sort_values("k").reset_index(drop=True)
    Local = [int(V.k[i]) for i in range(1, len(V) - 1)
             if V["silhouette"][i] > V["silhouette"][i - 1] and V["silhouette"][i] > V["silhouette"][i + 1]]
    print(f"RT_CHECK interior local maxima of the stability: {Local} (the paper uses k = {K_USED})", flush=True)

    t0 = time.time()
    C.consensus(k=K_USED, density_threshold=DENSITY, show_clustering=True, close_clustergram_fig=True)
    Usage, Scores, TPM, Top = C.load_results(K=K_USED, density_threshold=DENSITY)
    Usage.to_csv(out(f"colon_cnmf_usage_k{K_USED}.csv"))
    print(f"usage {Usage.shape}, spectra {Scores.shape}", flush=True)
    ### The consensus usages written by cNMF, copied under the name the figure code reads.
    shutil.copyfile(f"{OUT}{NAME}/{NAME}.usages.k_{K_USED}.dt_{str(DENSITY).replace('.', '_')}.consensus.txt",
                    out("cNMF_Latent_Factors.txt"))
    stage("cnmf_consensus", t0)
    stage("cnmf_total_min", t_all)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()

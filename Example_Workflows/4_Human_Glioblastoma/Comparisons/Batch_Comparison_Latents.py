"""Latent spaces for the Scanpy arms of the batch average silhouette width comparison.
One arm per run.

The comparison runs the same workflows with and without ES batch gene filtering, plus batch
integration. Here the batch is the tumour sample. Ravi2022_Seurat_Workflow.R writes the Seurat arms.

    --arm 6000HVG       the first 6000 genes of the ESFS workflow's HVG ranking
    --arm 6000HVG_ESS   the same ranking with the ES batch genes removed first, cut at 6000 --
                        exactly the 6000 genes ES-GSS clusters
    --arm harmony       the default Scanpy PCA (Ravi2022_Scanpy_Workflow.py) corrected by
                        harmonypy with the tumour sample as the batch key

The two 6000-gene arms are processed exactly as the default Scanpy workflow processes its own
HVGs (normalize_total, log1p, scale, pca, every argument at default), so the gene set is the only
thing that differs from the default arm. The ESFS workflow's ranking is a Scanpy ranking
(highly_variable_genes, flavor="seurat"), so the Scanpy arms take it directly. Both gene lists are
written by Prep_Inputs.py.

With no --arm, the Slurm array index picks one: 0 = 6000HVG, 1 = 6000HVG_ESS.

Reads:  Data/Ravi2022_Combined.h5ad; Spots.csv and GeneSet_Top6000*.txt (Prep_Inputs.py);
        Scanpy_PCA.npy and Scanpy_Cell_Names.npy (Ravi2022_Scanpy_Workflow.py, harmony arm only)
Writes: Outputs/Scanpy_6000HVG_PCA.npy, Scanpy_6000HVG_ESS_PCA.npy, Scanpy_Harmony.npy
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import argparse
import numpy as np
import pandas as pd

ARRAY_ARMS = ["6000HVG", "6000HVG_ESS"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARRAY_ARMS + ["harmony"])
    arm = ap.parse_args().arm or ARRAY_ARMS[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    Spots = pd.read_csv(result("Spots.csv"))

    if arm == "harmony":
        import harmonypy
        assert np.array_equal(np.load(result("Scanpy_Cell_Names.npy"),
                                      allow_pickle=True).astype(str), Spots["spot"].astype(str).values)
        PCA = np.load(result("Scanpy_PCA.npy"))
        Ho = harmonypy.run_harmony(PCA, Spots[["sample"]], ["sample"], random_state=0)
        Z = np.asarray(Ho.Z_corr)
        Z = Z.T if Z.shape[0] != len(Spots) else Z
        np.save(out("Scanpy_Harmony.npy"), Z.astype(np.float32))
        print("wrote Scanpy_Harmony.npy", Z.shape, flush=True)
        return

    import scanpy as sc
    Genes = np.loadtxt(result({"6000HVG": "GeneSet_Top6000.txt",
                               "6000HVG_ESS": "GeneSet_Top6000_ESS.txt"}[arm]), dtype=str)
    adata = sc.read_h5ad(data("Ravi2022_Combined.h5ad"))
    assert np.array_equal(np.asarray(adata.obs_names).astype(str), Spots["spot"].astype(str).values)
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sub = adata[:, list(Genes)].copy()
    del adata
    sc.pp.scale(sub)
    sc.tl.pca(sub)
    np.save(out(f"Scanpy_{arm}_PCA.npy"), np.asarray(sub.obsm["X_pca"], np.float32))
    print(f"wrote Scanpy_{arm}_PCA.npy {sub.obsm['X_pca'].shape} from {len(Genes)} genes", flush=True)


if __name__ == "__main__":
    main()

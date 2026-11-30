"""Shared inputs for the glioblastoma comparison and metric scripts. Run once, first.

Everything downstream reads what this writes, so the large objects (ES_adata.h5ad at 7.6 GB, the
723 MB raw counts) are each opened by one job only.

From ES_adata.h5ad, read piecewise (the Self ESS/EP matrices are never loaded):
  ESS_Batch_Genes.txt          the workflow's batch genes: ESS against ANY tumour one-hot > 0.01
  GeneSet_ES_GSS.txt           the 894 ES-GSS genes (gene cluster 2)
  GeneSet_Top6000_ESS.txt      the 6000 HVGs ES-GSS clustered, i.e. after ES batch gene filtering
  GeneSet_Top6000.txt          the first 6000 of the same HVG ranking WITHOUT the batch filter
  ESFS_Space_ES_GSS.npy        log2(X+1) over the ES-GSS genes  -- the ESFS embedding's input
  ESFS_Space_Top6000_ESS.npy   log2(X+1) over the 6000 batch-filtered HVGs
  Program_Scores.csv           the five Ravi et al. 2022 program scores and each spot's label

From Ravi2022_Combined.h5ad:
  Counts_*.{f32,i32,txt,csv}   raw counts as CSC binaries (genes x spots), for the R scripts, which
                               rebuild the matrix directly as a dgCMatrix and need no h5ad reader
  Spots.csv                    spot order, tumour, total counts (the read depth used as a spot
                               weight) and the CNV score

THE ESFS SPACES are the workflow's own matrix: adata.X after normalize_total and scale, subset to
the gene set, then log2(X+1) -- what get_gene_cluster_cell_UMAPs(log_transformed=True) builds the
ESFS embedding from. Neighbourhoods on it are scored with correlation distance.

THE PROGRAM SCORES repeat the program scoring of Human_Glioblastoma_Workflow.ipynb exactly:
sc.tl.score_genes on the Scaled_Counts layer, n_bins=100, the first 25 genes of each Ravi et al.
2022 program list, every other argument at default (so random_state=0 and the control-gene draw is
fixed). The gene lists below are copied from that notebook.

THE LABEL is the program a spot ranks highest in, by percentile rank across all spots. It is the
rule the composite program panels (Plot_Ravi_Figure_Panels.py) use to colour each spot, so a
spot's label is the colour it carries there.

Reads:  Data/Ravi2022_Combined.h5ad, and the workflow notebook's saved ES_adata.h5ad,
        ES_GSS_Genes.npy and ESFS_Top_ESS_Genes.npy
Writes: every file above, into Outputs/

    python Comparisons/Prep_Inputs.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np
import pandas as pd


N_TOP = 6000

PROGRAMS = {
    "Radial glia": ['PSPH', 'LANCL2', 'S100A8', 'PTPRZ1', 'EGFR', 'PTN', 'KCNIP1', 'HAMP', 'CXCL10', 'SPP1', 'MDK', 'C1QB', 'B2M', 'S100A16', 'HOPX', 'TUBB2B', 'BST2', 'OXTR', 'ID3', 'HLA-C', 'CD63', 'IL1RAP', 'ACSS3', 'ITGAV', 'IFITM3'],
    "Reactive immune": ['CD74', 'C3', 'CCL3', 'APLNR', 'CCL4', 'HLA-DRA', 'CRYAB', 'EFEMP1', 'HLA-DPA1', 'PTGDS', 'FTL', 'CCL4L2', 'HLA-DRB1', 'IGFBP7', 'AZGP1', 'THY1', 'HSPA6', 'CCDC127', 'SDHA', 'PDCD6', 'MARCH6'],
    "Regional NPC": ['HPCA', 'SYN2', 'SNAP25', 'RTN1', 'STMN2', 'TMEM130', 'SYT1', 'ATP1A3', 'SYN1', 'NSG2', 'LY6H', 'VSNL1', 'CHGB', 'YWHAH', 'ENC1', 'CRYM', 'BASP1', 'SNCG', 'NELL2', 'KCNK1', 'PLD3', 'YWHAZ', 'TUBB2A', 'SNCA', 'PTPRN'],
    "Regional OPC": ['MT2A', 'SCD', 'OLIG1', 'MBP', 'NCAN', 'PLP1', 'FABP7', 'ANXA5', 'SDC3', 'SELENOP', 'FXYD6', 'TF', 'PFN2', 'CNP', 'JUNB', 'MEST', 'SNHG12', 'PPP3CA', 'NAPB', 'HLA-A', 'ATP1B2', 'MRC2', 'PLIN2', 'G0S2'],
    "Reactive hypoxia": ['ADM', 'VEGFA', 'HILPDA', 'ZNF395', 'ECE1', 'SULF2', 'IGFBP5', 'EPAS1', 'CA12', 'SLC6A6', 'GAPDH', 'SMIM3', 'MT1X', 'DDIT4', 'TPI1', 'AKAP12', 'SLC2A1', 'IGFBP2', 'LGALS3', 'LDHA', 'CD9', 'PKM', 'OLFM1', 'LOX', 'MT3'],
}


def main():
    import h5py
    import anndata as ad
    import scanpy as sc
    from scipy.stats import rankdata
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem

    # ------------------------------------------------------------ ES_adata, piecewise
    with h5py.File(result("ES_adata.h5ad"), "r") as h5:
        Obs = read_elem(h5["obs"])
        Var = np.asarray(read_elem(h5["var"]).index).astype(str)
        Ranking = np.asarray(read_elem(h5["uns/ESFS_HVG_Ranking"])).astype(str)
        Dataset_ESS = h5["varm/Dataset_Secondary_Features_ESSs"][:]
        X = read_elem(h5["X"]).tocsc()
        Scaled = read_elem(h5["layers/Scaled_Counts"]).tocsr()
    Spots = np.asarray(Obs.index).astype(str)
    Sample = np.asarray(Obs["sample"]).astype(str)
    print(f"ES_adata: {len(Spots)} spots x {len(Var)} genes", flush=True)

    Batch = np.unique(Var[np.where(Dataset_ESS > 0.01)[0]])
    Pool = set(Var)
    Unfiltered = [g for g in Ranking if g in Pool][:N_TOP]
    Filtered = [g for g in Ranking if g in Pool and g not in set(Batch)][:N_TOP]
    GSS = np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str)
    Top_ESS = np.load(result("ESFS_Top_ESS_Genes.npy"), allow_pickle=True).astype(str)
    assert set(Filtered) == set(Top_ESS), "the batch-filtered ranking does not reproduce Top_ESS_Genes"
    assert set(GSS) <= set(Filtered), "ES-GSS genes are not a subset of the 6000 they were chosen from"
    print(f"batch genes {len(Batch)} | ES-GSS {len(GSS)} | 6000 unfiltered vs filtered share "
          f"{len(set(Unfiltered) & set(Filtered))}", flush=True)
    for name, genes in [("ESS_Batch_Genes.txt", Batch), ("GeneSet_ES_GSS.txt", GSS),
                        ("GeneSet_Top6000_ESS.txt", Filtered), ("GeneSet_Top6000.txt", Unfiltered)]:
        np.savetxt(out(name), np.asarray(genes), fmt="%s")

    Pos = {g: i for i, g in enumerate(Var)}
    for name, genes in [("ESFS_Space_ES_GSS.npy", GSS), ("ESFS_Space_Top6000_ESS.npy", Filtered)]:
        M = X[:, [Pos[g] for g in genes]].toarray()
        np.save(out(name), np.log2(M + 1).astype(np.float32))
        print(f"wrote {name} {M.shape}", flush=True)
    del X

    # ------------------------------------------------------------ program scores and labels
    A = ad.AnnData(X=Scaled, obs=pd.DataFrame(index=Spots), var=pd.DataFrame(index=Var))
    Scores = pd.DataFrame(index=Spots)
    for name, genes in PROGRAMS.items():
        missing = [g for g in genes if g not in Pool]
        sc.tl.score_genes(A, gene_list=genes, score_name=name, n_bins=100)
        Scores[name] = np.asarray(A.obs[name]).astype(float)
        print(f"  {name:17s} {len(genes) - len(missing)} of {len(genes)} genes scored"
              + (f"  (absent: {', '.join(missing)})" if missing else ""), flush=True)
    Pct = np.column_stack([rankdata(Scores[c]) / len(Scores) for c in PROGRAMS])
    Scores["label"] = np.asarray(list(PROGRAMS))[Pct.argmax(1)]
    Scores["sample"] = Sample
    Scores.index.name = "spot"
    Scores.to_csv(out("Program_Scores.csv"))
    print(Scores["label"].value_counts().to_string(), flush=True)

    # ------------------------------------------------------------ raw counts, for R
    Raw = ad.read_h5ad(data("Ravi2022_Combined.h5ad"))
    assert np.array_equal(np.asarray(Raw.obs_names).astype(str), Spots), "spot order differs"
    C = Raw.X.tocsr()
    C.sort_indices()
    ### a CSR of spots x genes has the same three arrays as a CSC of genes x spots
    np.asarray(C.data, np.float32).tofile(out("Counts_data.f32"))
    np.asarray(C.indices, np.int32).tofile(out("Counts_indices.i32"))
    np.asarray(C.indptr, np.int32).tofile(out("Counts_indptr.i32"))
    np.savetxt(out("Counts_shape.txt"), np.array([C.shape[1], C.shape[0], C.nnz]), fmt="%d")
    np.savetxt(out("Counts_genes.txt"), np.asarray(Raw.var_names).astype(str), fmt="%s")
    pd.DataFrame({"cell": Spots, "sample": Sample}).to_csv(out("Counts_cells.csv"), index=False)
    pd.DataFrame({"spot": Spots, "sample": Sample,
                  "total_counts": np.asarray(C.sum(1)).ravel(),
                  "cnv_old": np.asarray(Obs["CNV_Scores"]).astype(float)}).to_csv(out("Spots.csv"),
                                                                                  index=False)
    print(f"wrote raw counts for R: {C.shape[1]} genes x {C.shape[0]} spots, nnz {C.nnz}", flush=True)


if __name__ == "__main__":
    main()

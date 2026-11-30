"""Comparators, step 3: write CHOIR's inputs, counts as Matrix Market plus the ES-GSS var features.

CHOIR does its own clustering, so the fair thing is to put it in the same space as the others:
it is given the PCA of the ES-GSS matrix the shared kNN graph was built from as its reduction,
and the ES-GSS genes as variable features, which CHOIR requires whenever a reduction is
supplied. Everything else is package default.

Output (Outputs/Comparators/): choir_counts.mtx, choir_genes.csv, choir_cells.csv,
                               choir_var_features.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workflow_paths import data, result, out
import numpy as np, pandas as pd, scipy.sparse as sp, scipy.io as sio
import anndata as ad

SUB = "Comparators"       # sub-folder that holds the comparator inputs and results
A = ad.read_h5ad(result(SUB, "shared_input.h5ad"))
ES_GSS = np.load(result("ES_GSS_Genes.npy"), allow_pickle=True).astype(str)
Index = set(np.asarray(A.var_names))
Keep = [g for g in ES_GSS if g in Index]
print(f"{A.shape}, ES-GSS genes found: {len(Keep)}/{len(ES_GSS)}", flush=True)

### Matrix Market wants genes x cells
sio.mmwrite(out(SUB, "choir_counts.mtx"), sp.csr_matrix(A.X).T.tocoo(), field="integer")
pd.Series(np.asarray(A.var_names)).to_csv(out(SUB, "choir_genes.csv"), index=False, header=False)
pd.Series(np.asarray(A.obs_names)).to_csv(out(SUB, "choir_cells.csv"), index=False, header=False)
pd.Series(Keep).to_csv(out(SUB, "choir_var_features.csv"), index=False, header=False)
print("wrote choir_counts.mtx, choir_genes.csv, choir_cells.csv, choir_var_features.csv",
      flush=True)

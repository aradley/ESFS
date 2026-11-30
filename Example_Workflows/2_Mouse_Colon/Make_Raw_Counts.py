"""Build Paragi2022_Raw_Counts.h5ad, the counts file the ESFS workflow starts from.

Run:  python Make_Raw_Counts.py

Reads from Data/ the two GEO 10x files of Parigi et al. 2022 (GSE169749, sample GSM5213483 /
V19S23-097_A1_S1): the filtered feature-barcode matrix and the tissue position list.

    Data/GSM5213483_V19S23-097_A1_S1_filtered_feature_bc_matrix.h5
    Data/GSM5213483_V19S23-097_A1_S1_tissue_positions_list.csv

Writes Outputs/Paragi2022_Raw_Counts.h5ad. Move it into Data/ before running the workflow notebook.

Output schema:
  X                           raw integer counts, spots x genes, sparse
  obsm["spatial_coordinates"] integer (row, col) array index of each spot on the Visium grid
  var                         gene names as var_names
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workflow_paths import data, result, out

import numpy as np, pandas as pd
import esfs

OUT = out("Paragi2022_Raw_Counts.h5ad")

### Sample A1_S1 of GSE169749, the section analysed in the paper.
SAMPLE = "GSM5213483_V19S23-097_A1_S1"
TENX_DIRS = [data()]


def have(p):
    """The file exists and is not empty."""
    return os.path.exists(p) and os.path.getsize(p) > 0


def find_10x():
    """The first directory holding both readable 10x files, or None."""
    for Directory in TENX_DIRS:
        Matrix = os.path.join(Directory, SAMPLE + "_filtered_feature_bc_matrix.h5")
        Positions = os.path.join(Directory, SAMPLE + "_tissue_positions_list.csv")
        if have(Matrix) and have(Positions):
            return Matrix, Positions
    return None


def from_10x(matrix, positions):
    import scanpy as sc
    adata = sc.read_10x_h5(matrix)
    ### The mm10 reference carries 36 duplicated gene symbols. Left as they are, adata[:, gene]
    # would return several columns for those and every downstream per-gene operation would
    # break on the shape rather than on the name.
    adata.var_names_make_unique()
    ### The position list covers all 4,992 array positions; the filtered matrix is already
    # restricted to the 2,604 under tissue, so the reindex does the subsetting.
    Cords = pd.read_csv(positions, index_col=0, header=None).loc[adata.obs_names]
    ### Columns 2 and 3 of the position list are the array row and column of the spot.
    adata.obsm["spatial_coordinates"] = np.asarray(Cords[[2, 3]]).astype(int)
    adata.uns["Raw_Counts_Source"] = "GEO 10x filtered_feature_bc_matrix, " + SAMPLE
    return adata


Found = find_10x()
assert Found is not None, "the two GEO 10x files of " + SAMPLE + " were not found in Data/"
print("reading the GEO 10x files of " + SAMPLE + " from Data/")
adata = from_10x(*Found)

### Raw counts, so every stored value must be a non-negative integer. A float matrix here would
# mean the source was normalised somewhere, which would silently corrupt the highly variable
# gene ranking downstream rather than raise.
Values = adata.X.data
assert Values.min() >= 0 and np.all(Values == np.round(Values)), \
    "X is not raw integer counts"

### esfs.write_h5ad saves with gzip compression and also works with pandas 3 and later.
esfs.write_h5ad(adata, OUT)
print(adata)
print("\nsource :", adata.uns["Raw_Counts_Source"])
print("wrote  :", OUT)

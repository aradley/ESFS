# Data

Input data for the mouse colon workflow. The files are not part of the repository: download them into this folder. Nothing in this folder is written to by the code.

| File | Size | Source | Read by |
|------|------|--------|---------|
| `Paragi2022_Raw_Counts.h5ad` | 27.6 MB | [figshare](https://figshare.com/s/4e445e7fa03cc4ccd289) | `Mouse_Colon_Workflow.ipynb`, `Comparisons/Run_cNMF.py` |

`Paragi2022_Raw_Counts.h5ad` holds the raw counts of 2,604 spots and 31,053 genes in `X`, and the array row and column of each spot in `obsm["spatial_coordinates"]`.

## Building the counts file from GEO

The counts file can be built from the GEO files of Parigi et al. 2022 (GSE169749, sample GSM5213483) instead of being downloaded.

| File | Size | Source |
|------|------|--------|
| `GSM5213483_V19S23-097_A1_S1_filtered_feature_bc_matrix.h5` | 15.2 MB | GEO, GSM5213483 |
| `GSM5213483_V19S23-097_A1_S1_tissue_positions_list.csv` | 0.2 MB | GEO, GSM5213483 (unpack it if GEO serves it compressed) |

1. Put the two files in this folder.
2. From the folder above, run `python Make_Raw_Counts.py`. It writes `Outputs/Paragi2022_Raw_Counts.h5ad`.
3. Move that file into this folder.

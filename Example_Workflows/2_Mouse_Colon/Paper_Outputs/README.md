# Paper outputs

The saved outputs behind the published figures of the mouse colon analysis. The figure code reads them through `result()` in `workflow_paths.py`. Nothing is ever written into this folder: the code writes to `Outputs/`.

## Files in this folder

| File | Size | Written by | Contents |
|------|------|------------|----------|
| `ES_UMAP_Embedding.npy` | 21 kB | `Mouse_Colon_Workflow.ipynb` | The cell embedding: UMAP coordinates of the 2,604 spots |
| `ES_GSS_Genes.npy` | 104 kB | `Mouse_Colon_Workflow.ipynb` | The 2000 genes selected by ES-GSS |
| `Overclustering_Labels.npy` | 6 kB | `Mouse_Colon_Workflow.ipynb` | The Leiden over-cluster of each spot (82 clusters) |
| `ES_FMG_Marker_Genes.npy` | 16 kB | `Mouse_Colon_Workflow.ipynb` | The 300 ES-FMG marker genes |
| `ES_FMG_Chosen_Clusters.npy` | 3 kB | `Mouse_Colon_Workflow.ipynb` | The index of the cluster combination of each ES-FMG marker gene |
| `ESFS_Top_ESS_Genes.npy` | 17 kB | `Mouse_Colon_Workflow.ipynb` | The top 2000 ranked genes that enter gene clustering |
| `ESFS_Gene_Clust_Labels.npy` | 8 kB | `Mouse_Colon_Workflow.ipynb` | The gene cluster of each of those genes |
| `ESFS_Gene_Embedding.npy` | 16 kB | `Mouse_Colon_Workflow.ipynb` | The UMAP coordinates of those genes |
| `cNMF_Genes.txt` | 15 kB | Not written by code in this folder | The 2318 genes cNMF was run on, one per line. Read by `Comparisons/Run_cNMF.py` |
| `cNMF_Latent_Factors.txt` | 3.1 MB | cNMF, with the settings of `Comparisons/Run_cNMF.py` | The consensus usage matrix of cNMF at 90 factors: one row per spot, one column per factor, tab-separated |
| `Metrics_Per_Test.csv` | 1 kB | `Comparisons/ES_FMG_vs_cNMF_Quantification.py` | The five metrics and their arithmetic and geometric means for each of the six tests, for the ES-FMG genes and for their matched cNMF factors |

## Download from figshare

Larger files are on [figshare](https://figshare.com/s/4e445e7fa03cc4ccd289). Put them in this folder.

| File | Size | Written by | Read by |
|------|------|------------|---------|
| `ES_adata.h5ad` | 2.15 GB | `Mouse_Colon_Workflow.ipynb` | `Mouse_Colon_Plotting.ipynb`, `Comparisons/ES_FMG_vs_cNMF_Quantification.py` |

`ES_adata.h5ad` holds the counts of 13,514 genes in `X`, the kNN-smoothed expression in `layers["Smoothed_Expression"]`, the spot coordinates in `obsm["spatial_coordinates"]`, and the ES-CCF results in `obsm` and `varm`.

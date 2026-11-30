# Paper_Outputs

The saved outputs behind the published figures. The figure code and the comparison scripts read them from here by default. Nothing writes into this folder.

## Files in this folder

| File | Written by | Contents |
|------|------------|----------|
| `ES_GSS_Genes.npy` | `Human_Embryo_Workflow.ipynb` | The 750 genes of the cell embedding |
| `ES_UMAP_Embedding.npy` | `Human_Embryo_Workflow.ipynb` | The cell embedding (7,732 cells, 2 dimensions) |
| `Overclustering_Labels.npy` | `Human_Embryo_Workflow.ipynb` | The over-clustering labels (129 clusters) |
| `ES_FMG_Marker_Genes.npy`, `ES_FMG_Chosen_Clusters.npy` | `Human_Embryo_Workflow.ipynb` | The 300 ES-FMG marker genes and their indices in `adata.var_names` |
| `ESFS_Top_ESS_Genes.npy`, `ESFS_Gene_Clust_Labels.npy`, `ESFS_Gene_Embedding.npy` | `Human_Embryo_Workflow.ipynb` | The top-ranked genes, their gene cluster labels and the gene embedding |
| `Seurat_HVG_Ranking.csv`, `Seurat_integrated_umap_coordinates.csv` | `Comparisons/01_Embryo_Seurat_Workflow.R` | The vst ranking of every gene, and the UMAP of Seurat with IntegrateData |
| `HVG_Scanpy_seurat_v3.csv`, `Gene_Sets.npz` | `Comparisons/02_Prepare_Gene_Sets.py` | The seurat_v3 ranking of every gene, and the gene set of each embedding condition |
| `UMAPs.npz`, `KNN_Indices.npz` | `Comparisons/03_Run_Conditions.py`, `05_Add_Seurat_IntegrateData.py` | The UMAP and the 30 nearest neighbours of every cell in each of the ten conditions |
| `Cond10_Seurat_Integrated_PCA.csv` | `Comparisons/04_Seurat_IntegrateData.R` | The 30 integrated principal components of Seurat with IntegrateData |
| `Cell_States.npz` | `Comparisons/06_Cell_States.py` | The cell state of every cell and the scores behind it |
| `Mixing_Scores_3way.csv`, `Conditions.csv` | `Comparisons/07_Score_Mixing.py` | The dataset mixing score of every condition, per dataset and overall |
| `Standard_Metrics.csv` | `Comparisons/08_Standard_Metrics.py`, `09_Cell_State_ASW.py` | iLISI, batch ASW and kBET acceptance of every condition |
| `Batch_ASW_PerCellState.csv` | `Comparisons/09_Cell_State_ASW.py` | Batch ASW of every condition within each cell state |
| `ESS_Threshold_Sweep.csv`, `ESS_Threshold_Sweep_PerTP.csv`, `ESS_Threshold_Sweep_PerState.csv` | `Comparisons/10_ESS_Threshold_Sweep.py` | Batch ASW at each threshold of ES batch gene filtering, overall, per timepoint and per cell state |
| `ESS_Threshold_UMAPs.npz` | `Comparisons/11_ESS_Threshold_UMAPs.py` | The ESFS embedding at five thresholds |
| `ESS_Threshold_Sweep_Record.json` | `Comparisons/12_ESS_Threshold_Summary.py` | The summary numbers of the sweep |
| `Comparison_Embeddings.npz` | `Comparisons/13_Embryo_Comparison_Workflow.py` | The latent spaces and UMAPs of the Seurat and Scanpy embeddings that the ESFS cell embedding is compared with |

## Download from figshare

These files are too large for the repository. Download them into this folder from the figshare record linked in [`Example_Workflows/README.md`](../../README.md).

| File | Size | Written by | Read by |
|------|------|------------|---------|
| `ES_adata.h5ad` | 4.3 GB | `Human_Embryo_Workflow.ipynb` | `Human_Embryo_Plotting.ipynb`, `Figure_Scripts/Plot_Workflow_Overview_Panels.py`, comparison scripts 02, 06, 10, 11 and 13 |
| `Latents.npz` | 23 MB | `Comparisons/08_Standard_Metrics.py` | comparison scripts 08 and 09 |
| `Seurat_Integrate_Input/data.f32` | 222 MB | an export of the counts in `Data/Compiled_Embryo_Data.h5ad` | `Comparisons/04_Seurat_IntegrateData.R` |
| `Seurat_Integrate_Input/indices.i32` | 222 MB | as above | as above |
| `Seurat_Integrate_Input/indptr.i32`, `shape.txt`, `genes.txt`, `cells.csv` | 0.4 MB | as above | as above |

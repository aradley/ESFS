# Human embryo scRNA-seq

scRNA-seq data of 7,732 cells from human embryos, compiled from eight studies. This folder holds the ESFS workflow for these data, the code that draws the figure panels of this dataset, and the Seurat and Scanpy analyses that ESFS is compared with.

## Files

| Item | Contents |
|------|----------|
| `Human_Embryo_Workflow.ipynb` | The ESFS workflow, from the counts matrix to marker genes |
| `Human_Embryo_Workflow.Rmd` | The same workflow in R, for Seurat users (see below) |
| `Human_Embryo_Plotting.ipynb` | Draws the panels that show genes, clusters or projected cells on the ESFS cell embedding |
| `Figure_Scripts/` | Scripts that draw the other panels |
| `Comparisons/` | The Seurat and Scanpy embeddings, the dataset mixing metrics and the threshold sweep of ES batch gene filtering, numbered in run order |
| `Data/` | Input data, to download (see `Data/README.md`) |
| `Paper_Outputs/` | The saved outputs behind the published figures (see `Paper_Outputs/README.md`). Never written to |
| `Outputs/` | Created when code is run. Everything is written here, and panels go in `Outputs/Figure_Panels/` |
| `workflow_paths.py` | Tells the notebooks and scripts where the three folders above are |
| `workflow_paths.R` | Tells the R workflow where `Data/` and `Outputs_R/` are |

## Data to download

All files are on the figshare record linked in [`../README.md`](../README.md).

| File | Size | Put it in |
|------|------|-----------|
| `Compiled_Embryo_Data.h5ad` | 131 MB | `Data/` |
| `West2019.h5ad` | 30 MB | `Data/` |
| `Liu2020.h5ad` | 44 MB | `Data/` |
| `ES_adata.h5ad` | 4.3 GB | `Paper_Outputs/` |
| `Latents.npz` | 23 MB | `Paper_Outputs/` |
| `Seurat_Integrate_Input/` (six files) | 443 MB | `Paper_Outputs/` |

The three files for `Data/` are enough to run the workflow. `ES_adata.h5ad` is needed to draw the published gene and cluster panels. `Latents.npz` and `Seurat_Integrate_Input/` are only needed to re-run comparison scripts 09 and 04.

The fitted UMAP model of the published analysis is not provided. The two panels that project other datasets onto the cell embedding need a model, so they are drawn from your own run of the workflow (see below).

## Run the ESFS workflow

Open `Human_Embryo_Workflow.ipynb` from inside this folder and run it from top to bottom. It reads the three files in `Data/` and writes to `Outputs/`:

- `ES_adata.h5ad`, the counts with every ES matrix and the kNN smoothed expression
- `ES_GSS_Genes.npy`, `ES_UMAP_Embedding.npy` and `ES_Embedding_Model.joblib`, the genes of the cell embedding, the cell embedding and the fitted UMAP model
- `Overclustering_Labels.npy`, `ES_FMG_Marker_Genes.npy` and `ES_FMG_Chosen_Clusters.npy`, the over-clustering labels and the marker genes
- `ESFS_Top_ESS_Genes.npy`, `ESFS_Gene_Clust_Labels.npy` and `ESFS_Gene_Embedding.npy`, the top-ranked genes, their gene clusters and the gene embedding
- `ES_FMG_Plots/`, one image per marker gene

The saved `ES_adata.h5ad` is 4.3 GB and the notebook holds it in memory. The pairwise ESS calculation between all genes is the slowest step. The run time was not recorded.

## Run the workflow in R

`Human_Embryo_Workflow.Rmd` is the same workflow for Seurat users. It uses the R package [`SeuratESFS`](../../SeuratESFS/README.md), which must be installed together with Seurat and rmarkdown. The steps and parameters are those of `Human_Embryo_Workflow.ipynb`.

From inside this folder, run in R:

```r
rmarkdown::render("Human_Embryo_Workflow.Rmd", output_dir = "Outputs_R", intermediates_dir = "Outputs_R")
```

or open the file in RStudio and run its chunks from top to bottom. It reads the three files in `Data/` and writes only to `Outputs_R/`:

- the files of the Python workflow, under the same names (`ES_adata.h5ad` and the `.npy` files)
- `ES_Seurat_Object.rds`, the Seurat object with the selected genes as variable features, the cell embedding as the reduction `esfs.umap` and the over-clustering in the cell metadata column `esfs_clusters`
- `ES_Embedding_Model.joblib`, `West2019_Projection.csv` and `Liu2020_Projection.csv` (the coordinates of the projected cells), `ES_FMG_Marker_Genes.csv` and the rendered notebook

The run took 41 minutes on 32 CPU cores, with a peak of 24 GB of memory.

## Reproduce the figures

The figure code reads the saved outputs in `Paper_Outputs/`. To plot the results of your own run instead, set the environment variable `ESFS_RESULTS=Outputs` before starting Python or Jupyter.

Run the scripts with `python Figure_Scripts/<script>`. They take no arguments. Open `Human_Embryo_Plotting.ipynb` from inside this folder. Its sections can be run separately after the setup cells.

Section 8 of the plotting notebook projects the West et al. 2019 and Liu et al. 2022 cells onto the cell embedding. It always reads the fitted UMAP model, the genes of the cell embedding and the cell embedding from your own run of the workflow in `Outputs/`, so that the projected cells and the embedding behind them belong together. Run `Human_Embryo_Workflow.ipynb` first. The section stops with a message if the model is not there.

| Panel | File in `Outputs/Figure_Panels/` | Code | Reads |
|-------|----------------------------------|------|-------|
| Fig 1A embeddings and legend | `Overview_Seurat_IntegrateData_Timepoints.png`, `Overview_ESFS_Timepoints.png`, `Overview_Timepoint_Legend.png` | `Plot_Workflow_Overview_Panels.py` | `Seurat_integrated_umap_coordinates.csv`, `ES_UMAP_Embedding.npy`, `ES_adata.h5ad` |
| Fig 1iii | `Overview_Overclustering.png` | `Plot_Workflow_Overview_Panels.py` | `Overclustering_Labels.npy`, `ES_UMAP_Embedding.npy` |
| Fig 1vi | `Overview_ES_CCF_FOXA2.png`, `Overview_ES_CCF_EMP2.png` | `Plot_Workflow_Overview_Panels.py` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 1xi | `Overview_Marker_Gene_PRSS3.png`, `Overview_Marker_Gene_PDGFRA.png`, `Overview_Marker_Gene_CCKBR.png`, `Overview_Marker_Gene_AKR1B1.png` | `Plot_Workflow_Overview_Panels.py` | `ES_adata.h5ad`, `ES_FMG_Marker_Genes.npy`, `ES_UMAP_Embedding.npy` |
| Fig 1xii | `Differentiation_Progression.png` (the same image as Fig 2J) | Plotting notebook, section 4 | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 1A flow diagram, Fig 1iv, v, vii, viii, ix, x | | not regenerated | |
| Fig 2A | `Method_Embedding_Seurat.png` | `Plot_Method_Embeddings.py` | `Comparison_Embeddings.npz` |
| Fig 2B | `Method_Embedding_Scanpy.png` | `Plot_Method_Embeddings.py` | `Comparison_Embeddings.npz` |
| Fig 2C | `Method_Embedding_Seurat_IntegrateData.png` | `Plot_Method_Embeddings.py` | `Comparison_Embeddings.npz` |
| Fig 2D | `Method_Embedding_Scanpy_Harmony.png` | `Plot_Method_Embeddings.py` | `Comparison_Embeddings.npz` |
| Fig 2E | `Method_Embedding_ESFS.png` | `Plot_Method_Embeddings.py` | `ES_UMAP_Embedding.npy`, `Comparison_Embeddings.npz` |
| Fig 2F | `Cells_By_Timepoint.png` | Plotting notebook, section 1 | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 2G | `Barplot_batch_ASW_within_tp.png` | `Plot_Batch_Metric_Barplots.py` | `Standard_Metrics.csv`, `Mixing_Scores_3way.csv` |
| Fig 2H | `Overclustering.png` | Plotting notebook, section 2 | `Overclustering_Labels.npy`, `ES_UMAP_Embedding.npy` |
| Fig 2I | `Marker_Gene_<gene>.png` for PODXL, LARP6, QSOX1, CDK6, FAM163B, PRSS3, VLDLR, PIP5K1B | Plotting notebook, section 3 | `ES_adata.h5ad`, `ES_FMG_Marker_Genes.npy`, `ES_UMAP_Embedding.npy` |
| Fig 2J | `Differentiation_Progression.png` | Plotting notebook, section 4 | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 2K | `Trophectoderm_Diversity.png` | Plotting notebook, section 4 | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 2L | `Cytotrophoblast_JAM3.png` | Plotting notebook, section 5 | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 2M | `West2019_Cell_Types.png` | Plotting notebook, section 8 | your own run: `Outputs/ES_Embedding_Model.joblib`, `Outputs/ES_GSS_Genes.npy`, `Outputs/ES_UMAP_Embedding.npy`. Also `Data/West2019.h5ad` |
| Fig 2 dataset legend | `Dataset_Legend.png` | `Plot_Condition_Embeddings.py` | `UMAPs.npz` |
| Fig 2 timepoint legend | `Timepoint_Legend.png` | Plotting notebook, section 1 | `ES_adata.h5ad` |
| Expression colour bar of Fig 1, Fig 2 and Fig S3 | `Expression_Colourbar.png` | Plotting notebook, section 7 | none |
| Fig S3A | `Condition_Embedding_seurat750_raw_pca.png`, `Condition_Embedding_scanpy750_raw_pca.png`, `Condition_Embedding_seurat750_ESS_pca.png`, `Condition_Embedding_scanpy750_ESS_pca.png` | `Plot_Condition_Embeddings.py` | `UMAPs.npz` |
| Fig S3B | `Literature_Marker_<gene>.png` for GATA4, FGF2, SFRP2, KLF17, LEFTY2, PRSS3, LAMA4 | Plotting notebook, section 6 | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig S3C | `CCKBR_Pathway_MMP2.png`, `CCKBR_Pathway_MMP3.png` | Plotting notebook, section 6 | as Fig S3B |
| Fig S3D | `Cytotrophoblast_LGR4.png` | Plotting notebook, section 6 | as Fig S3B |
| Fig S3E | `Syncytiotrophoblast_STRC.png` | Plotting notebook, section 6 | as Fig S3B |
| Fig S3F | `Extravillous_Trophoblast_STK26.png` | Plotting notebook, section 6 | as Fig S3B |
| Fig S3G | `Polar_Trophectoderm_GATA3.png` | Plotting notebook, section 6 | as Fig S3B |
| Fig S3H | `Validated_Polar_Trophectoderm_SDC1.png`, `Validated_Polar_Trophectoderm_PGF.png` | Plotting notebook, section 6 | as Fig S3B |
| Fig S3I | `Mural_Polar_Trophectoderm_CDX1.png`, `Mural_Polar_Trophectoderm_HAPLN1.png` | Plotting notebook, section 6 | as Fig S3B |
| Fig S3J | `Liu2022_Polar_Trophectoderm.png` | Plotting notebook, section 8 | your own run: `Outputs/ES_Embedding_Model.joblib`, `Outputs/ES_GSS_Genes.npy`, `Outputs/ES_UMAP_Embedding.npy`. Also `Data/Liu2020.h5ad` |
| Fig S4A,B | `ESS_Threshold_Panel.png` | `Plot_ESS_Threshold_Panel.py` | `ESS_Threshold_Sweep.csv`, `ESS_Threshold_UMAPs.npz`, `ESS_Threshold_Sweep_Record.json` |

`Plot_Workflow_Overview_Panels.py` reads the `plot_gene_embedding` function from `Human_Embryo_Plotting.ipynb`, so the two files must stay in this folder layout. It reads `ES_adata.h5ad` one gene at a time and needs little memory. The plotting notebook loads `ES_adata.h5ad` whole.

## Re-run the comparisons

Run the scripts in `Comparisons/` in the order of their numbers, with `python Comparisons/<script>` or `Rscript Comparisons/<script>`. Each script lists what it reads and writes at its top.

With the default setting every script reads the saved outputs in `Paper_Outputs/`, so any one script can be run on its own. To run the whole chain on your own results, set `ESFS_RESULTS=Outputs`. Each script then reads what the earlier scripts wrote to `Outputs/`. Copy any saved output that you do not regenerate from `Paper_Outputs/` into `Outputs/` first.

| Script | What it does | Writes | Needs |
|--------|--------------|--------|-------|
| `01_Embryo_Seurat_Workflow.R` | Seurat workflow: highly variable gene ranking (vst), and Seurat with IntegrateData | `Seurat_HVG_Ranking.csv`, `Seurat_integrated_umap_coordinates.csv`, `Seurat_umap_coordinates.csv`, `Seurat_Marker_Genes.csv` | R with Seurat, zellkonverter, SingleCellExperiment, dplyr, tidyr |
| `02_Prepare_Gene_Sets.py` | Gene sets of the embedding conditions | `HVG_Scanpy_seurat_v3.csv`, `Gene_Sets.npz` | scanpy, scikit-misc, h5py |
| `03_Run_Conditions.py` | Embeds the cells under nine conditions | `UMAPs.npz`, `KNN_Indices.npz`, `Mixing_Scores.csv`, `Conditions.csv` | scanpy, harmonypy, scikit-learn |
| `04_Seurat_IntegrateData.R` | Seurat with IntegrateData (SCTransform anchors), run on a compute cluster | `Cond10_Seurat_Integrated_PCA.csv`, `Cond10_Seurat_Integrated_UMAP.csv` | R with Seurat and Matrix |
| `05_Add_Seurat_IntegrateData.py` | Adds the result of script 04 as the tenth condition | `UMAPs.npz`, `KNN_Indices.npz` | scanpy, scikit-learn |
| `06_Cell_States.py` | Cell states for the cell-state-conditioned scores | `Cell_States.npz` | scanpy, h5py |
| `07_Score_Mixing.py` | Dataset mixing score of every condition | `Mixing_Scores_3way.csv`, `Conditions.csv` | pandas |
| `08_Standard_Metrics.py` | iLISI, batch ASW and kBET acceptance of every condition | `Latents.npz`, `Standard_Metrics.csv` | scanpy, harmonypy, scikit-learn |
| `09_Cell_State_ASW.py` | Batch ASW within cell state | `Standard_Metrics.csv`, `Batch_ASW_PerCellState.csv` | scikit-learn |
| `10_ESS_Threshold_Sweep.py` | Batch ASW at 18 thresholds of ES batch gene filtering | `ESS_Threshold_Sweep.csv`, `ESS_Threshold_Sweep_PerTP.csv`, `ESS_Threshold_Sweep_PerState.csv` | scanpy, scikit-learn, h5py |
| `11_ESS_Threshold_UMAPs.py` | ESFS embedding at five thresholds | `ESS_Threshold_UMAPs.npz` | scanpy, h5py |
| `12_ESS_Threshold_Summary.py` | Numbers and self-checks of the sweep, and a working figure | `ESS_Threshold_Sweep_Record.json` | matplotlib, scipy |
| `13_Embryo_Comparison_Workflow.py` | The Seurat and Scanpy embeddings that the ESFS cell embedding is compared with | `Comparison_Embeddings.npz` | scanpy, scikit-misc, harmonypy, h5py |

Scripts 02, 06, 10, 11 and 13 read `ES_adata.h5ad` through h5py and load only the gene names and one or two matrices.

Script 04 reads the counts from `Seurat_Integrate_Input/`. These six files hold the non-zero counts of `Compiled_Embryo_Data.h5ad` cell by cell, with the gene and cell names. Their format is described at the top of the script.

## Notes

- Published parameter values: the top 750 highly variable genes after ES batch gene filtering (threshold 0.01 against the dataset labels), five gene clusters in ES-GSS with all five kept, Leiden resolution 12 for over-clustering (129 clusters), and 300 ES-FMG marker genes with resolution 1.
- ES-FMG starts from a random set of genes and is not seeded. UMAP and Leiden clustering depend on the versions of the packages. A new run of the workflow therefore does not reproduce the saved embedding, clusters and marker genes exactly, and the two projection panels drawn from it differ in the same way.
- Comparison scripts 02, 06 to 10 and 12, `Plot_Method_Embeddings.py`, `Plot_Condition_Embeddings.py` and `Plot_Batch_Metric_Barplots.py` reproduce the saved tables and panels byte for byte with Python 3.11, matplotlib 3.10.8, pandas 2.2.3, scanpy 1.11.0, harmonypy 2.1.0 and scikit-learn 1.5.2. With matplotlib 3.11 the text of the panels shifts by a pixel or two, and `12_ESS_Threshold_Summary.py` stops at the layout check of its working figure after it has written `ESS_Threshold_Sweep_Record.json`.
- The scripts that compute a UMAP (03, 05, 11 and 13) and the two R scripts give different coordinates with other package versions.
- The timepoint panels colour the cells of E3 to E14. Three cells labelled E2 are not drawn.
- Population labels, axis labels and panel letters were added when the figures were assembled.

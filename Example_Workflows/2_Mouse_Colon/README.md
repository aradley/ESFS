# Mouse colon spatial transcriptomics

10x Visium spatial transcriptomics of one "Swiss roll" section of the mouse colon from Parigi et al. 2022 (GEO GSE169749, sample GSM5213483): 2,604 spots. This folder holds the ESFS workflow for this dataset, the cNMF comparison, and the code behind the mouse colon figures of the ESFS manuscript.

## Files

| Item | Purpose |
|------|---------|
| `Mouse_Colon_Workflow.ipynb` | The ESFS workflow, from the counts matrix to the ES-FMG marker genes |
| `Mouse_Colon_Workflow.Rmd` | The same workflow in R, for Seurat users (see below) |
| `Mouse_Colon_Plotting.ipynb` | Draws the figure panels from the saved outputs of the workflow and the cNMF factors |
| `Make_Raw_Counts.py` | Builds the counts file `Paragi2022_Raw_Counts.h5ad` from the GEO files |
| `Comparisons/Run_cNMF.py` | Runs cNMF on the counts |
| `Comparisons/ES_FMG_vs_cNMF_Quantification.py` | Scores the ES-FMG genes and their matched cNMF factors on five metrics, and draws the panels of that comparison |
| `Comparisons/METRICS.md` | Definitions of the five metrics |
| `workflow_paths.py` | The three functions the code uses to find files: `data()` for `Data/`, `result()` for saved outputs, `out()` for `Outputs/` |
| `workflow_paths.R` | Tells the R workflow where `Data/` and `Outputs_R/` are |
| `Data/` | Input data, downloaded by the user (see `Data/README.md`) |
| `Paper_Outputs/` | The saved outputs behind the published figures (see `Paper_Outputs/README.md`). Never written to |
| `Outputs/` | Created when the code is run. Everything the code writes goes here |

## Data to download

The files are on [figshare](https://figshare.com/s/4e445e7fa03cc4ccd289).

| File | Size | Put it in | Needed by |
|------|------|-----------|-----------|
| `Paragi2022_Raw_Counts.h5ad` | 27.6 MB | `Data/` | The workflow notebook, `Run_cNMF.py` |
| `ES_adata.h5ad` | 2.15 GB | `Paper_Outputs/` | The plotting notebook, `ES_FMG_vs_cNMF_Quantification.py` |

`Paragi2022_Raw_Counts.h5ad` can also be built from the GEO files of sample GSM5213483 (GSE169749) instead of being downloaded. Put the two files below in `Data/` (unpacked, if GEO serves them compressed), run `python Make_Raw_Counts.py`, and move `Outputs/Paragi2022_Raw_Counts.h5ad` into `Data/`.

| GEO file | Size |
|----------|------|
| `GSM5213483_V19S23-097_A1_S1_filtered_feature_bc_matrix.h5` | 15.2 MB |
| `GSM5213483_V19S23-097_A1_S1_tissue_positions_list.csv` | 0.2 MB |

## Run the ESFS workflow

Open `Mouse_Colon_Workflow.ipynb` from inside this folder and run it from top to bottom. It reads `Data/Paragi2022_Raw_Counts.h5ad` and writes to `Outputs/`:

- `ES_adata.h5ad` (about 2 GB): the counts, the kNN-smoothed expression and the ES-CCF results
- `ES_UMAP_Embedding.npy`, `ES_GSS_Genes.npy`, `Overclustering_Labels.npy`, `ES_FMG_Marker_Genes.npy`, `ES_FMG_Chosen_Clusters.npy`, `ESFS_Top_ESS_Genes.npy`, `ESFS_Gene_Clust_Labels.npy`, `ESFS_Gene_Embedding.npy`
- `ES_FMG_Plots/`: one image for each of the 300 ES-FMG marker genes

The steps from over-clustering to ES-FMG took 32 minutes on 32 CPU cores, with a peak of 4 GB of memory.

## Run the workflow in R

`Mouse_Colon_Workflow.Rmd` is the same workflow for Seurat users. It uses the R package [`SeuratESFS`](../../SeuratESFS/README.md), which must be installed together with Seurat and rmarkdown. The steps and parameters are those of `Mouse_Colon_Workflow.ipynb`.

From inside this folder, run in R:

```r
rmarkdown::render("Mouse_Colon_Workflow.Rmd", output_dir = "Outputs_R", intermediates_dir = "Outputs_R")
```

or open the file in RStudio and run its chunks from top to bottom. It reads `Data/Paragi2022_Raw_Counts.h5ad` and writes only to `Outputs_R/`:

- the files of the Python workflow, under the same names (`ES_adata.h5ad` and the `.npy` files)
- `ES_Seurat_Object.rds`, the Seurat object with the selected genes as variable features, the cell embedding as the reduction `esfs.umap` and the over-clustering in the cell metadata column `esfs_clusters`
- `ES_FMG_Marker_Genes.csv` and the rendered notebook

The run took 22 minutes on 32 CPU cores, with a peak of 7 GB of memory.

## Reproduce the figures

By default the figure code reads the saved outputs in `Paper_Outputs/`. To plot the results of your own run, set the environment variable `ESFS_RESULTS=Outputs` before starting the notebook or the script. Panels are written to `Outputs/Figure_Panels/`.

The plotting notebook is run from top to bottom and needs no arguments. It reads `ES_adata.h5ad`, `ES_UMAP_Embedding.npy`, `ES_FMG_Marker_Genes.npy`, `Overclustering_Labels.npy` and `cNMF_Latent_Factors.txt`.

| Panel | Code | File written in `Outputs/Figure_Panels/` |
|-------|------|------------------------------------------|
| Fig 3A | Schematic, not drawn by code | |
| Fig 3B | `Mouse_Colon_Plotting.ipynb`, section 6 | `Literature_Markers/Literature_Markers_Genes_UMAP.png`, `Literature_Markers/Literature_Markers_Genes_Spatial.png` |
| Fig 3C | `Mouse_Colon_Plotting.ipynb`, section 1 | `Gene_Selection/UMAP_Leiden.png` |
| Fig 3D | `Mouse_Colon_Plotting.ipynb`, section 2 | `Marker_Genes/Igsf9_ESS_Max.png` |
| Fig 3E | `Mouse_Colon_Plotting.ipynb`, section 3 | `Marker_Genes/Proximal.png`, `Mid.png`, `Distal.png`, `All_Domains.png` |
| Fig 3F, top row | `Mouse_Colon_Plotting.ipynb`, section 5 | `cNMF_Comparison/<gene>_Smoothed.png` for Krt20, 4930539E08Rik, Car4, Slc15a1, Trpv3 and Anxa8 |
| Fig 3F, bottom row | `Mouse_Colon_Plotting.ipynb`, section 5 | `cNMF_Comparison/<gene>_cNMF_Factor_10.png` for Krt20, 4930539E08Rik and Car4, `cNMF_Comparison/<gene>_cNMF_Factor_21.png` for Slc15a1, Trpv3 and Anxa8 |
| Fig 3F, High/Low colour bar | Not regenerated | |
| Fig 3G | `Mouse_Colon_Plotting.ipynb`, section 3 | `Marker_Genes/Markers_All_Domains_UMAP.png` |
| Fig S5A | `Mouse_Colon_Plotting.ipynb`, section 3 | `Marker_Genes/Markers_Proximal_UMAP.png`, `Markers_Mid_UMAP.png`, `Markers_Distal_UMAP.png`, `Markers_All_Domains_UMAP.png` |
| Fig S5B | `Mouse_Colon_Plotting.ipynb`, section 4 | `cNMF_Comparison/cNMF_Proximal.png`, `cNMF_Mid.png`, `cNMF_Distal.png`, `cNMF_All_Domains.png` |
| Fig S5C | `python Comparisons/ES_FMG_vs_cNMF_Quantification.py` (reads `ES_adata.h5ad` and `cNMF_Latent_Factors.txt`) | `Metric_Terms_Per_Layer.png` (left), `Metric_Composite_Arithmetic.png` (right) |
| Fig S5D | `Mouse_Colon_Plotting.ipynb`, section 5 | `cNMF_Comparison/Igha_Smoothed.png`, `Igha_cNMF_Factor_51.png` |
| Fig S5E | `Mouse_Colon_Plotting.ipynb`, section 5 | `cNMF_Comparison/H2-Ob_Smoothed.png`, `H2-Ob_cNMF_Factor_13.png` |
| Fig S5F | `Mouse_Colon_Plotting.ipynb`, section 5 | `cNMF_Comparison/Gp2_Raw.png`, `Gp2_cNMF_Factor_82.png` |
| Fig S5G | `Mouse_Colon_Plotting.ipynb`, section 5 | `cNMF_Comparison/Car1_Smoothed.png`, `Car1_cNMF_Factor_15.png` |
| Fig S5H | `Mouse_Colon_Plotting.ipynb`, section 5 | `cNMF_Comparison/Prkg2_Smoothed.png`, `Prkg2_cNMF_Factor_20.png` |
| Fig S5I | `Mouse_Colon_Plotting.ipynb`, section 5 | `cNMF_Comparison/Alpi_Smoothed.png` |

Section 5 of the plotting notebook draws, for each gene, the raw expression, the kNN-smoothed expression and the usage of the matched cNMF factor, in space. These panels are drawn in the notebook's own style: each panel has its own colour bar, and the title of a factor panel gives the correlation distance between the factor and the gene.

## Re-run the comparisons

1. `python Comparisons/Run_cNMF.py`
   - Needs the Python package `cnmf` (the published run used version 1.7.0) in an environment that also has `esfs`.
   - Reads `Data/Paragi2022_Raw_Counts.h5ad` and `cNMF_Genes.txt`, the 2318 genes cNMF is run on.
   - Writes `Outputs/cNMF/` (the cNMF working folder), `Outputs/colon_cnmf_k_selection.csv`, `Outputs/colon_cnmf_usage_k90.csv` and `Outputs/cNMF_Latent_Factors.txt`.
   - It runs 9,500 factorisations (19 numbers of factors, 500 iterations each). They are shared between as many single-threaded workers as the environment variable `SLURM_CPUS_PER_TASK` gives (1 if it is not set). The published run shared them between 62 single-CPU cluster tasks with 16 GB of memory each. Setting `RT_RESUME=1` continues an interrupted run.
2. `python Comparisons/ES_FMG_vs_cNMF_Quantification.py`
   - Needs numpy, pandas, scipy, h5py and matplotlib. It takes a few seconds.
   - Reads `ES_adata.h5ad` and `cNMF_Latent_Factors.txt`.
   - Writes `Outputs/Metrics_Per_Test.csv` and five panels to `Outputs/Figure_Panels/`. It prints the means, null means and z scores quoted in the figure legend.
   - The five metrics are defined in `Comparisons/METRICS.md`.

## Notes

- Published parameters of the ESFS workflow: the top 2000 highly variable genes, no ES batch gene filtering, ES-GSS with 3 gene clusters and all 3 kept, Leiden over-clustering at resolution 12 (82 clusters), ES-FMG with 300 genes and resolution 0.7.
- Published parameters of cNMF: the raw counts of 2318 genes, 20 to 200 factors in steps of 10, 500 iterations for each number of factors, seed 14, and the consensus at 90 factors with density threshold 2.0.
- Each gene is matched to the cNMF factor with the smallest correlation distance between the factor's usage and the gene's kNN-smoothed expression.
- The UMAP of the cell embedding and ES-FMG are not seeded. A new run of the workflow gives a different layout of the embedding and may select different marker genes.
- Factor numbers in the figures refer to the saved factors in `Paper_Outputs/cNMF_Latent_Factors.txt`. A new cNMF run may number its factors differently.
- The data file is named `Paragi2022_Raw_Counts.h5ad`. The study is Parigi et al. 2022.

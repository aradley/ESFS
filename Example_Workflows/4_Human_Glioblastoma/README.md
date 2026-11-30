# Human glioblastoma spatial transcriptomics (Ravi et al. 2022)

10x Visium spatial transcriptomics of 15 glioblastoma tumours from Ravi et al. 2022, combined into one dataset of 47,999 spots. This folder holds the ESFS workflow for the dataset, the code that draws the glioblastoma figures of the ESFS manuscript, the analyses ESFS is compared with (Seurat, Scanpy, Harmony, Seurat integration, cNMF and Hotspot), and the saved outputs behind the published figures.

## Files

| Item | Contents |
|------|----------|
| `Human_Glioblastoma_Workflow.ipynb` | The ESFS workflow, from the counts matrix to the ES-FMG marker genes. Its last section draws the grid of tumour-specific marker genes |
| `Human_Glioblastoma_Workflow.Rmd` | The same workflow in R, for Seurat users (see below) |
| `Figure_Scripts/` | The scripts that draw the figure panels (see "Reproduce the figures") |
| `Comparisons/` | The Seurat and Scanpy workflows, Harmony, Seurat integration, the batch average silhouette width and Moran's I metrics, cNMF and Hotspot (see "Re-run the comparisons") |
| `Comparisons/ESS_Threshold_Sweep/` | The threshold sweep of ES batch gene filtering |
| `Compile_Data_workflow.py` | Builds the counts file `Ravi2022_Combined.h5ad` from the Visium folders of the Dryad repository |
| `Run_Infercnvpy.py` | Builds `CNV_Scores.npy` from the counts file |
| `workflow_paths.py` | The three functions the code uses to find files: `data()` for `Data/`, `result()` for saved outputs, `out()` for `Outputs/` |
| `workflow_paths.R` | Tells the R workflow where `Data/` and `Outputs_R/` are |
| `Data/` | Input data, downloaded by the user (see `Data/README.md`) |
| `Paper_Outputs/` | The saved outputs behind the published figures (see `Paper_Outputs/README.md`). Never written to |
| `Outputs/` | Created when the code is run. Everything the code writes goes here |

## Data to download

The files are on [figshare](https://figshare.com/s/4e445e7fa03cc4ccd289).

| File | Size | Put it in | Needed by |
|------|------|-----------|-----------|
| `Ravi2022_Combined.h5ad` | 723 MB | `Data/` | The workflow notebook, `Plot_Factor_Comparison.py`, the comparisons |
| `CNV_Scores.npy` | 0.4 MB | `Data/` | The workflow notebook |
| `ES_adata.h5ad` | 7.6 GB | `Paper_Outputs/` | Most figure scripts, the comparisons |
| `Program_Scores.csv` | 8.5 MB | `Paper_Outputs/` | `Plot_Ravi_Figure_Panels.py`, `Plot_Broad_Leiden_Clusters.py`, the Moran's I metrics |
| `ravi_cnmf_usage_k7.csv` | 7.5 MB | `Paper_Outputs/` | `Plot_Factor_Comparison.py`, `Plot_Factor_Oversmoothing.py` |
| `ravi_hotspot_scores_esgss894.csv` | 165 MB | `Paper_Outputs/Hotspot_ESGSS/` | `Plot_Factor_Comparison.py`, `Plot_Factor_Oversmoothing.py` |

The two files for `Data/` are enough to run the workflow notebook. They can also be built from the Dryad repository of Ravi et al. 2022 with `Compile_Data_workflow.py` and `Run_Infercnvpy.py`: see `Data/README.md`. The four files for `Paper_Outputs/` are needed to redraw the published panels. `Paper_Outputs/README.md` describes every saved output.

## Run the ESFS workflow

Open `Human_Glioblastoma_Workflow.ipynb` from inside this folder and run it from top to bottom. It reads the two files in `Data/` and writes to `Outputs/`:

- `ES_adata.h5ad`, the `adata` object with every ES matrix (about 7.6 GB)
- `ES_UMAP_Embedding.npy`, `ES_GSS_Genes.npy`, `Overclustering_Labels.npy`, `ES_FMG_Marker_Genes.npy`, `ES_FMG_Chosen_Clusters.npy`, `ESFS_Top_ESS_Genes.npy`, `ESFS_Gene_Clust_Labels.npy`, `ESFS_Gene_Embedding.npy`, `Secondary_Features_Label.npy`
- `Tumour_Marker_Genes/`: the 16 panels of the grid of tumour-specific marker genes and the assembled grid `Tumour_Marker_Genes_4x4.png`

The two slowest steps, the ESS calculation between every pair of genes and the ESS calculation between every gene and every cluster combination, took about 13 minutes each on a laptop with an Apple GPU. On 32 CPU cores the steps from over-clustering to ES-FMG took 60 minutes and peaked at 23 GB of memory.

## Run the workflow in R

`Human_Glioblastoma_Workflow.Rmd` is the same workflow for Seurat users. It uses the R package [`SeuratESFS`](../../SeuratESFS/README.md), which must be installed together with Seurat and rmarkdown. The steps and parameters are those of `Human_Glioblastoma_Workflow.ipynb`.

From inside this folder, run in R:

```r
rmarkdown::render("Human_Glioblastoma_Workflow.Rmd", output_dir = "Outputs_R", intermediates_dir = "Outputs_R")
```

or open the file in RStudio and run its chunks from top to bottom. It reads the two files in `Data/` and writes only to `Outputs_R/`:

- the files of the Python workflow, under the same names (`ES_adata.h5ad` and the `.npy` files)
- `ES_Seurat_Object.rds`, the Seurat object with the selected genes as variable features, the cell embedding as the reduction `esfs.umap` and the over-clustering in the cell metadata column `esfs_clusters`
- `Tumour_Marker_Genes/Tumour_Marker_Genes_4x4.png` (the grid of tumour-specific marker genes), `ES_FMG_Marker_Genes.csv` and the rendered notebook

The run took 1 hour 52 minutes on 32 CPU cores, with a peak of 34 GB of memory.

## Reproduce the figures

Run each script from inside this folder with the command shown. Panels are written to `Outputs/Figure_Panels/` and tables to `Outputs/`.

By default the figure code reads the saved outputs in `Paper_Outputs/`. To plot the results of your own run, set the environment variable `ESFS_RESULTS=Outputs` before starting the script.

| Panel | Command | Saved outputs it reads | File written in `Outputs/Figure_Panels/` |
|-------|---------|------------------------|------------------------------------------|
| Fig 5A | Not drawn by code: H&E images of the Dryad repository | | |
| Fig 5B | `python Figure_Scripts/Plot_Main_Overview_Panels.py` | `gene_clusters.csv`, `ESFS_Top_ESS_Genes.npy`, `ESFS_Gene_Clust_Labels.npy`, `ESFS_Gene_Embedding.npy` | `Main_Overview/Gene_Clustering_Kept.png` |
| Fig 5C | same run | `Spots.csv`, `ES_UMAP_Embedding.npy` | `Main_Overview/Spot_UMAP_Tumours_Plain.png` |
| Fig 5D | same run | `Spots.csv`, `ES_UMAP_Embedding.npy`, `Overclustering_Labels.npy` | `Main_Overview/Spot_UMAP_Overclustering_Plain.png` |
| Fig 5E | `python Figure_Scripts/Plot_Ravi_Figure_Panels.py` | `ES_adata.h5ad`, `Program_Scores.csv`, `Spots.csv`, `ES_UMAP_Embedding.npy`, `ES_FMG_Marker_Genes.npy`, `Overclustering_Labels.npy`, `Factor_Oversmoothing/oversmoothing_metrics.csv` | `Programs_UMAP.png` (left), `Programs_Closest_ESFMG_UMAP.png` (right). The r values are in `Outputs/Programs_Closest_ESFMG.csv` |
| Fig 5F | same run | same | `Program_Split_Genes/PTN.png`, `LINC01445.png`, `GUSB.png`, `VEGFA.png`, `PCOLCE2.png`, `PCDHB4.png` |
| Fig 5G | `python Figure_Scripts/Plot_Spatial_Marker_Genes.py --tumour UKF269 --drop PTN NDRG1` | `ES_adata.h5ad`, `ES_FMG_Marker_Genes.npy` | `Spatial_Marker_Genes_UKF269/Matched_Genes_without_PTN_NDRG1.png` |
| Fig 5H | `python Figure_Scripts/Plot_Ravi_Figure_Panels.py` | as Fig 5E | `Tumour_Marker_Genes_Own_Tumour.png` |
| Fig 5I, J | `python Figure_Scripts/Plot_Factor_Oversmoothing.py` | `ES_adata.h5ad`, `Factor_Comparison_cnmf_k7/matches.csv`, `Factor_Comparison_hotspot_esgss/matches.csv`, `ravi_cnmf_usage_k7.csv`, `Hotspot_ESGSS/ravi_hotspot_scores_esgss894.csv` | `Oversmoothing_Main_Examples.png` |
| Fig S4C to E | `python Comparisons/ESS_Threshold_Sweep/05_Plot_Glioblastoma_Threshold.py` | `ESS_Threshold_Sweep/ESS_Threshold_Sweep.csv`, `ESS_Threshold_Sweep_PerProgram.csv`, `ESS_Threshold_UMAPs.npz`, `Sweep_Gene_Sets.npz` | `ESS_Threshold_Sweep/Panel_Glioblastoma.png` |
| Fig S8A to C | `python Figure_Scripts/Plot_Gene_Clustering.py --colour rank` | `gene_clusters.csv`, `ESFS_Top_ESS_Genes.npy`, `ESFS_Gene_Clust_Labels.npy`, `ESFS_Gene_Embedding.npy`, `ES_adata.h5ad` | `Paper_Gene_Clustering_HVG_Rank.png` |
| Fig S8D | `python Figure_Scripts/Plot_Ravi_Panels.py` | `program_autocorrelation_geneclusters.csv` | `Paper_GeneClusters_Moran_Within_Across.png` |
| Fig S8E | same run | `batch_asw.csv`, `Scanpy_HVG_Ranking.csv`, `ES_GSS_Genes.npy`, `ESFS_Top_ESS_Genes.npy` | `Batch_ASW.png` |
| Fig S8F | same run | `program_autocorrelation.csv` | `Paper_Program_CrossTumour_Moran.png` |
| Fig S8G | `BROAD_RES=1 python Figure_Scripts/Plot_Broad_Leiden_Clusters.py` | `ES_adata.h5ad`, `ES_GSS_Genes.npy`, `ES_FMG_Marker_Genes.npy`, `ES_UMAP_Embedding.npy`, `Overclustering_Labels.npy`, `Spots.csv`, `Program_Scores.csv` | `Broad_Leiden_res1/Broad_Leiden_UMAP.png` |
| Fig S8H | same run | same | `Broad_Leiden_res1/Broad_Leiden_Composition.png` |
| Fig S8I | same run | same, and `Broad_Leiden_res1/broad_clusters.csv`, `broad_leiden_labels.csv` | `Broad_Leiden_res1/Broad_Cluster_Program_Genes.png` |
| Fig S8J | same run | same | `Broad_Leiden_res1/Spatial_VEGFA.png`, `Spatial_PCOLCE2.png`, `Spatial_PCDHB4.png` |
| Fig S8K | same run | same | `Broad_Leiden_res1/Radial_Glia_Program_UKF275.png` |
| Fig S9A | `python Figure_Scripts/Plot_Spatial_Marker_Genes.py --tumour UKF334 --use MT1G=MT1E` | `ES_adata.h5ad`, `ES_FMG_Marker_Genes.npy` | `Spatial_Marker_Genes_UKF334/Matched_Genes_with_MT1E.png` |
| Fig S9B | `python Figure_Scripts/Plot_Spatial_Marker_Genes.py --tumour UKF243 --drop CHRNA1 ITM2A` | same | `Spatial_Marker_Genes_UKF243/Matched_Genes_without_CHRNA1_ITM2A.png` |
| Fig S9C | `python Figure_Scripts/Plot_Spatial_Marker_Genes.py --tumour UKF313 --rows 2` | same | `Spatial_Marker_Genes_UKF313/Matched_Genes_2rows.png` |
| Fig S9D | `Human_Glioblastoma_Workflow.ipynb`, section 8 | The `adata` object in memory: `ES_adata.h5ad`, or the rest of the notebook | `Outputs/Tumour_Marker_Genes/Tumour_Marker_Genes_4x4.png` (not in `Figure_Panels/`) |
| Fig S9E | `python Figure_Scripts/Plot_Factor_Comparison.py --method cnmf_k7` | `Data/Ravi2022_Combined.h5ad`, `ravi_cnmf_usage_k7.csv` | `Factor_Comparison_cnmf_k7/Factor_Comparison_4x4.png` |
| Fig S9F | `python Figure_Scripts/Plot_Factor_Comparison.py --method hotspot_esgss` | `Data/Ravi2022_Combined.h5ad`, `Hotspot_ESGSS/ravi_hotspot_scores_esgss894.csv` | `Factor_Comparison_hotspot_esgss/Factor_Comparison_4x4.png` |
| Fig S9G | `python Figure_Scripts/Plot_Ravi_Figure_Panels.py` | as Fig 5E | `Tumour_Marker_Genes_UMAP/UKF269_T_ST.png`, `UKF334_T_ST.png`, `UKF243_T_ST.png`, `UKF313_T_ST.png` |
| Fig S10A | `python Figure_Scripts/Plot_Factor_Oversmoothing.py` | as Fig 5I, J | `Oversmoothing_Scatters.png`, `Oversmoothing_Legend.png` |
| Fig S10B | same run | same | `Oversmoothing_Examples.png` |

Notes on the commands:

- Each script takes seconds to a minute and at most about 2 GB of memory, except `Plot_Broad_Leiden_Clusters.py`. That script needs the `esfs` package, reads the whole `Scaled_Counts` layer and calculates the ESS between every gene and every broad Leiden cluster, on 6 cores.
- `Plot_Broad_Leiden_Clusters.py` without `BROAD_RES=1` clusters at resolution 0.6 and writes to `Broad_Leiden/`.
- `Plot_Gene_Clustering.py` without `--colour rank` colours its third panel by detection rate and writes `Paper_Gene_Clustering.png`.
- `Plot_Spatial_Marker_Genes.py` finds, for a list of genes of interest in each of four tumours, the ES-FMG marker gene with the most similar spatial pattern. The genes shown in the published panels were then chosen by eye, and the `--drop` and `--use` arguments record those choices.
- `Plot_Factor_Oversmoothing.py` reads the two `matches.csv` files that `Plot_Factor_Comparison.py` writes, and `Plot_Ravi_Figure_Panels.py` reads the table that `Plot_Factor_Oversmoothing.py` writes. With your own results, run them in that order.
- To draw the grid of tumour-specific marker genes without running the whole notebook, run its cells up to the imports, load the saved object with `adata = ad.read_h5ad("Paper_Outputs/ES_adata.h5ad")` and `Chosen_Genes = np.load("Paper_Outputs/ES_FMG_Marker_Genes.npy", allow_pickle=True)`, then run section 8.
- `Figure_Scripts/Spatial_Panel_Functions.py` holds functions shared by the spatial panel scripts and is not run on its own.

## Re-run the comparisons

All commands are run from inside this folder. Every script writes to `Outputs/`. A script reads a saved file from `Paper_Outputs/` when it is there, and otherwise from `Outputs/`, so the large intermediate files of one step are found by the next. With `ESFS_RESULTS=Outputs` every saved file is read from `Outputs/`, which must then hold the outputs of your own run of the workflow notebook.

Python packages beyond `esfs` and `scanpy`: `anndata` 0.11 or later, `h5py`, `scikit-learn`, `umap-learn`, `pynndescent`, `leidenalg`, `harmonypy`, `hotspotsc`, `cnmf`, `adjustText`, `Pillow`. The R scripts need `Seurat` 5 or later and `Matrix`. The published runs of steps 1 to 11 and 14 were made on a Slurm cluster. The resources below are those given to or used by those jobs.

Seurat, Scanpy and batch mixing:

1. `python Comparisons/Prep_Inputs.py` (4 cores, 32 GB). Reads `ES_adata.h5ad` and the counts file. Writes the gene sets, the two ESFS expression spaces, `Program_Scores.csv`, `Spots.csv` and the raw counts for R.
2. `python Comparisons/Ravi2022_Scanpy_Workflow.py` (4 cores, 32 GB). The default Scanpy workflow.
3. `python Comparisons/Batch_Comparison_Latents.py --arm 6000HVG`, then `--arm 6000HVG_ESS` (4 cores, 32 GB each), then `--arm harmony` (4 cores, 16 GB). The harmony arm needs step 2.
4. `Rscript Comparisons/Ravi2022_Seurat_Workflow.R default`, then `6000HVG`, then `6000HVG_ESS` (4 cores, 48 GB each).
5. `Rscript Comparisons/Ravi2022_Seurat_Integrate.R rpca`. Seurat integration with reciprocal PCA anchors, the integration the paper reports. The job with CCA anchors (no argument) was given 8 cores, 128 GB and 12 hours.
6. `python Comparisons/Batch_ASW.py --condition <name>` (8 cores, 16 GB each) for each of `ESFS`, `Scanpy_6000HVG_ESS`, `Seurat_6000HVG_ESS`, `Scanpy_6000HVG`, `Seurat_6000HVG`, `Scanpy_default`, `Seurat_default`, `Scanpy_Harmony` and `Seurat_IntegrateData_RPCA`, then `python Comparisons/Batch_ASW.py --merge`. Writes `batch_asw.csv`.

Moran's I of the program scores:

7. `python Comparisons/Make_Top6000_UMAP.py` (4 cores, 16 GB), then `python Comparisons/Program_Autocorrelation.py --knn --space <name>` for each of `ESFS_ES_GSS`, `ESFS_Top6000`, `Seurat` and `Scanpy` (about 8 GB each), then `python Comparisons/Program_Autocorrelation.py --merge`. Writes `program_autocorrelation.csv`.
8. `python Comparisons/GeneCluster_Autocorrelation.py --prep`, then `--knn --cluster 0`, `1`, `2` and `3`, then `--merge`. Writes `gene_clusters.csv` and `program_autocorrelation_geneclusters.csv`.

cNMF and Hotspot:

9. `python Comparisons/Step1_Ravi_Prep.py` (16 cores, 256 GB requested). Writes `ravi_counts.h5ad`, the raw counts of the genes detected in at least 100 spots.
10. `python Comparisons/Step3_Ravi_cNMF.py`, then `CNMF_K=7 python Comparisons/Step3b_cNMF_Resume.py`. The first runs 2,600 factorisations (5 to 30 factors, 100 iterations each) shared between as many workers as `SLURM_CPUS_PER_TASK` gives (1 if it is not set): 1 hour 10 minutes on 32 workers, peak memory 7.6 GB. The second runs the consensus step in under a minute and writes `ravi_cnmf_usage_k7.csv`.
11. `python Comparisons/Hotspot_ESGSS.py --stage knn` (8 cores, 64 GB requested), then `--stage hotspot`. The hotspot stage took 40 hours on 64 cores with a peak of 54 GB of memory. It reads the number of cores from `SLURM_CPUS_PER_TASK`, which must be more than 1. Writes `Hotspot_ESGSS/ravi_hotspot_scores_esgss894.csv`.
12. `python Figure_Scripts/Plot_Factor_Comparison.py --method cnmf_k7` and `--method hotspot_esgss` match each tumour-specific marker gene to a factor or module and write the two `matches.csv` files.

Threshold sweep of ES batch gene filtering, in `Comparisons/ESS_Threshold_Sweep/`. It needs `Spots.csv` and `Program_Scores.csv` (step 1), and `04_Merge_Sweep.py` checks the results against `batch_asw.csv` and `program_autocorrelation.csv` (steps 6 and 7):

13. `python Comparisons/ESS_Threshold_Sweep/01_Prepare_Sweep.py` (peak memory 5 GB). Rebuilds the gene set at each of 15 thresholds.
14. `python Comparisons/ESS_Threshold_Sweep/02_Score_Threshold.py --index <i>` for i from 0 to 14 (8 cores, 9 to 16 minutes and a peak of 7.5 GB each).
15. `python Comparisons/ESS_Threshold_Sweep/02b_Program_Structure_Local.py` (about 15 minutes, peak 7 GB).
16. `python Comparisons/ESS_Threshold_Sweep/03_Threshold_UMAPs.py` (needs `esfs`; about 5 minutes, peak 14 GB).
17. `python Comparisons/ESS_Threshold_Sweep/04_Merge_Sweep.py`, then `05_Plot_Glioblastoma_Threshold.py`.

## Notes

- Published parameters of the ESFS workflow: genes ranked with Scanpy's "seurat" flavour, ES batch gene filtering at threshold 0.01 against the tumour labels, the top 6000 remaining genes, ES-GSS with 4 gene clusters and 1 kept (cluster 2, 894 genes), Leiden over-clustering at resolution 5 (194 clusters), ES-FMG with 300 genes, resolution 1 and `random_state` 0.
- Published parameters of the comparisons: default Seurat (2000 genes, principal components 1 to 10) and Scanpy (50 principal components, 15 neighbours) workflows; Harmony with tumour as batch; Seurat integration with SCTransform per tumour, 3000 integration features, reciprocal PCA anchors and 30 principal components; cNMF on raw counts with 2000 highly variable genes, 5 to 30 factors, 100 iterations and the consensus at 7 factors; Hotspot with the DANB model on the 17,134 genes detected in at least 100 spots, on a 50-nearest-neighbour graph of the 894 ES-GSS genes.
- cNMF's stability score is highest at 5 factors, the edge of the range. 7 factors is its first interior maximum, and `CNMF_K=7` selects it.
- The UMAP of the cell embedding is not seeded. A new run of the workflow gives a different layout of the embedding. The figure code reads the saved embedding, `ES_UMAP_Embedding.npy`.
- The Leiden over-clustering can differ between machines. A run on another machine gave 195 clusters instead of 194 (adjusted Rand index with the saved labels 0.65), and ES-FMG then selects from different clusters. The figure code reads the saved labels and marker genes. `Plot_Broad_Leiden_Clusters.py` prints whether its neighbour graph reproduces the saved over-clustering.
- `Plot_Broad_Leiden_Clusters.py` draws the program genes of the broad Leiden clusters from the cluster tables that `result()` finds: the published tables in `Paper_Outputs/Broad_Leiden_res1/` by default, and those of your own run with `ESFS_RESULTS=Outputs`.
- The gene labels of the annotated gene clustering panel and the example labels of the structure scatter are placed by `adjustText`, which stops after a fixed time. Their positions can differ slightly between runs and machines. The points and numbers do not.
- A new cNMF or Hotspot run may number its factors or modules differently. Factor and module numbers in the figures refer to the saved tables.
- `Plot_Ravi_Figure_Panels.py` also draws an overview of the H&E images of the 15 tumours when the Visium folders are in `Data/10XVisium/`. It is not a published panel and is skipped otherwise.

# Mouse neural tube (Delile et al. 2019)

scRNA-seq of the mouse neural tube between E8.5 and E13.5, 25,135 cells. This folder holds the ESFS workflow for the dataset, the code that draws the manuscript's figure panels for it, the analyses ESFS is compared with (Seurat, Scanpy, MRtree, CHOIR and Hotspot), and the saved outputs behind the published figures.

## Files

| Item | Contents |
|------|----------|
| `Mouse_Neural_Tube_Workflow.ipynb` | The ESFS workflow, from the counts matrix to the ES-FMG marker genes |
| `Mouse_Neural_Tube_Workflow.Rmd` | The same workflow in R, for Seurat users (see below) |
| `Mouse_Neural_Tube_Plotting.ipynb` | The ESFS embedding, over-clustering, marker gene and composite panels, and the ranked gene list table |
| `Figure_Scripts/` | One script for each remaining group of panels (see "Reproduce the figures") |
| `Comparisons/` | The Seurat and Scanpy workflows, the cell labels, the neighbourhood purity metrics, and the MRtree, CHOIR and Hotspot runs |
| `Data/` | Input data. Empty until you download the files listed below |
| `Paper_Outputs/` | Saved outputs of the published analysis. Never written to |
| `Outputs/` | Created when you run something. Everything is written here |
| `workflow_paths.py` | Tells every notebook and script where the three folders above are |
| `workflow_paths.R` | Tells the R workflow where `Data/` and `Outputs_R/` are |

## Data to download

All files are in the [figshare record](https://figshare.com/s/4e445e7fa03cc4ccd289) of the manuscript.

| File | Size | Put it in |
|------|------|-----------|
| `Delile2019_Raw_Counts.h5ad` | 146 MB | `Data/` |
| `Delile2019_Knowledge_Matrix_Genes.npy` | 60 kB | `Data/` |
| `ES_adata.h5ad` | 6.1 GB | `Paper_Outputs/` |
| `Seurat_PCA.csv` | 23 MB | `Paper_Outputs/` |
| `hotspot_module_scores.npy` | 22 MB | `Paper_Outputs/Comparators/` |

The two files for `Data/` are enough to run the workflow notebook. The three files for `Paper_Outputs/` are needed to redraw the published panels. `Data/README.md` and `Paper_Outputs/README.md` describe every file.

## Run the ESFS workflow

Open `Mouse_Neural_Tube_Workflow.ipynb` from inside this folder and run it from top to bottom. It reads the two files in `Data/` and writes to `Outputs/`:

- `ES_adata.h5ad`, the `adata` object with every ES matrix (about 6 GB)
- `ES_GSS_Genes.npy`, `ES_UMAP_Embedding.npy`, `Overclustering_Labels.npy`, `ES_FMG_Marker_Genes.npy`, `ES_FMG_Chosen_Clusters.npy`, `ESFS_Top_ESS_Genes.npy`, `ESFS_Gene_Clust_Labels.npy`, `ESFS_Gene_Embedding.npy`, `Secondary_Features_Label.npy`
- `ES_FMG_Plots/`, one image for each of the 400 marker genes

The object holds several 15,933 by 15,933 matrices of about 1 GB each, so allow at least 16 GB of memory. On 32 cores the steps from over-clustering to ES-FMG took about 70 minutes and peaked at 16 GB. The pairwise ESS calculation of ES-GSS comes on top of that.

## Run the workflow in R

`Mouse_Neural_Tube_Workflow.Rmd` is the same workflow for Seurat users. It uses the R package [`SeuratESFS`](../../SeuratESFS/README.md), which must be installed together with Seurat and rmarkdown. The steps and parameters are those of `Mouse_Neural_Tube_Workflow.ipynb`.

From inside this folder, run in R:

```r
rmarkdown::render("Mouse_Neural_Tube_Workflow.Rmd", output_dir = "Outputs_R", intermediates_dir = "Outputs_R")
```

or open the file in RStudio and run its chunks from top to bottom. It reads the two files in `Data/` and writes only to `Outputs_R/`:

- the files of the Python workflow, under the same names (`ES_adata.h5ad` and the `.npy` files)
- `ES_Seurat_Object.rds`, the Seurat object with the selected genes as variable features, the cell embedding as the reduction `esfs.umap` and the over-clustering in the cell metadata column `esfs_clusters`
- `ES_FMG_Marker_Genes.csv` and the rendered notebook

The run took 58 minutes on 32 CPU cores, with a peak of 26 GB of memory. ES-FMG takes most of that time, and its run time varies between runs.

## Reproduce the figures

Run the plotting notebook from inside this folder. Run each script with `python Figure_Scripts/<script>.py`. No script needs an argument. No two pieces of code write the same file, so the order does not matter. Panels are written to `Outputs/Figure_Panels/` and tables to `Outputs/`.

By default the code reads the saved outputs in `Paper_Outputs/`. To plot your own run, set the environment variable `ESFS_RESULTS=Outputs`. Every saved output a script reads must then be in `Outputs/`.

| Panel | Code | File written | Saved outputs read |
|-------|------|--------------|--------------------|
| Fig 4A, B | Schematics, no code | | |
| Fig 4C | `Plot_Seurat_Scanpy_Embeddings.py` | `Seurat_Embedding_Domains.png` | `Seurat_umap_coordinates_ESFSMatched.csv`, `Data/Delile2019_Raw_Counts.h5ad` |
| Fig 4D | `Plot_Seurat_Scanpy_Embeddings.py` | `Scanpy_Embedding_Domains.png` | `Scanpy_UMAP_ESFSMatched.npy`, `Scanpy_Cell_Names.npy`, `Data/Delile2019_Raw_Counts.h5ad` |
| Fig 4E | Plotting notebook, section 3 | `ESFS_Embedding_Domains.png` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 4F | Plotting notebook, section 3 | `Overclustering.png` | `Overclustering_Labels.npy`, `ES_UMAP_Embedding.npy` |
| Fig 4G | Plotting notebook, section 4 | `Marker_Gene_Shox2.png`, `Marker_Gene_Gadd45g.png`, `Marker_Gene_Ccnd2.png`, `Marker_Gene_En1.png`, `Marker_Gene_St18.png`, `Marker_Gene_Hopx.png` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 4H | Plotting notebook, section 5 | `Spatial_Markers.png` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 4I | Plotting notebook, section 4 | `Marker_Gene_Dmrt3.png`, `Marker_Gene_Elavl4.png`, `Marker_Gene_Irx1.png` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 4J | HCR microscopy images, experimental data with no code | | |
| Fig 4K | `Plot_Timepoints.py` | `Timepoints.png` | `ES_UMAP_Embedding.npy`, `Data/Delile2019_Raw_Counts.h5ad` |
| Fig 4L | Plotting notebook, section 5 | `Neuronal_Temporal_Markers.png` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 4M | Plotting notebook, section 5 | `Progenitor_Temporal_Markers.png` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 4N | `Plot_Neurogenesis_Markers.py` | `Neurogenesis_Markers.png` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` |
| Fig 4O to Q | `Plot_Cell_Population_Comparisons.py` | `Cell_Population_Comparisons/spatial_progenitor_final.png` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy`, and in `Comparators/`: `shared_obs.csv`, `mrtree_labels.csv`, `mrtree_chosen_level.txt`, `choir_labels.csv`, `hotspot_module_scores.npy` |
| Fig S6A, B | `Plot_Gene_Clustering.py` | `Gene_Clustering.png` | `ESFS_Top_ESS_Genes.npy`, `ESFS_Gene_Clust_Labels.npy`, `ESFS_Gene_Embedding.npy` |
| Fig S6C, D, E | `Plot_GeneSet_UMAPs.py` | `UMAP_1000Genes_Domain.png`, `UMAP_881Genes_Domain.png`, `UMAP_732Genes_Domain.png` | `ES_UMAP_Embedding_1000Genes.npy`, `ES_UMAP_Embedding_881Genes.npy`, `ES_UMAP_Embedding.npy`, `ESFS_Top_ESS_Genes.npy`, `ESFS_Gene_Clust_Labels.npy`, `ES_GSS_Genes.npy`, `Data/Delile2019_Raw_Counts.h5ad` |
| Fig S6F | `Plot_Neighbourhood_Purity_Gene_Sets.py` | `Progenitor_Domain_Purity_Gene_Sets.png` | `domain_coherence_three_sets.csv`, `Neuron_Spatial_Domain_Order.npy` |
| Fig S6G | `Plot_Neighbourhood_Purity.py` | `Progenitor_Domain_Purity.png` | `progenitor_domain_coherence_Delile.csv` |
| Fig S6H | `Plot_Neighbourhood_Purity.py` | `Neuron_Domain_Purity.png` | `neuron_domain_coherence.csv` |
| Fig S6I | `Plot_Cell_Population_Comparisons.py` | `Cell_Population_Comparisons/spatial_neuron_final.png` | as Fig 4O to Q |
| Fig S6J | `Plot_Cell_Population_Comparisons.py` | `Cell_Population_Comparisons/neurogenesis_final.png` | as Fig 4O to Q |
| Fig S7A | `Plot_Temporal_Supplemental.py` | In `Temporal_Supplemental/`: `Gene_Lin28a.png`, `Gene_Npas3.png`, `Gene_Nfia.png`, `Gene_Lin28b.png`, `Gene_Nr6a1.png`, `Gene_Nfib.png` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy`, `ES_FMG_Marker_Genes.npy`, `ES_FMG_Chosen_Clusters.npy` |
| Fig S7B | `Plot_Temporal_Supplemental.py` | `Gene_Onecut1.png`, `Gene_Zfhx3.png`, `Gene_Nfia.png`, `Gene_Onecut2.png`, `Gene_Nfib.png` | as Fig S7A |
| Fig S7C | `Plot_Temporal_Supplemental.py` | `Timepoint_Reference.png`, `Neuron_Temporal_Composite.png`, `Progenitor_Temporal_Composite.png` | as Fig S7A |
| Fig S7D | `Plot_Temporal_Supplemental.py` | `Gene_Tfap2b.png` | as Fig S7A |
| Fig S7E | `Plot_Temporal_Supplemental.py` | `Gene_Pax2.png`, `Gene_Gsg1l.png` | as Fig S7A |
| Fig S7F | `Plot_Temporal_Supplemental.py` | `Gene_Atoh1.png` | as Fig S7A |
| Fig S7G | `Plot_Temporal_Supplemental.py` | `Gene_Eya2.png` | as Fig S7A |
| Fig S7H | `Plot_Temporal_Supplemental.py` | `Gene_Cthrc1.png` | as Fig S7A |
| Fig S7I | `Plot_Temporal_Supplemental.py` | `Gene_Sstr2.png`, `Gene_St18.png` | as Fig S7A |
| Table S1 | Plotting notebook, section 6 | `Ranked_Gene_List.csv` | `ES_adata.h5ad`, `ES_FMG_Marker_Genes.npy`, `Secondary_Features_Label.npy` |

Numbers quoted in the text:

- The cosines, coverage, collapses and dorsoventral ordering quoted for the comparison with MRtree, CHOIR and Hotspot are written by `Plot_Cell_Population_Comparisons.py` to `match_quality.csv`, `match_summary.csv`, `match_collapses.csv` and `dv_ordering.csv`. The script ends by checking them against the quoted values. With results of your own run it therefore stops with an error after it has written the panels and tables.
- The "Rank N of X ES-FMG cluster" annotations of the temporal supplemental panels are written by `Plot_Temporal_Supplemental.py` to `panel_manifest.csv`.

## Re-run the comparisons

Run each script with `python Comparisons/<script>.py` or `Rscript Comparisons/<script>.R`. Each script reads its inputs from `Data/` and `Paper_Outputs/` and writes to `Outputs/`. A script reads a file from `Outputs/` when `Paper_Outputs/` does not hold it. To chain the scripts on your own results from the start, set `ESFS_RESULTS=Outputs`.

**1. Seurat and Scanpy.** R packages Seurat, zellkonverter, SingleCellExperiment and Matrix. Python package scanpy.

| Order | Script | Writes |
|-------|--------|--------|
| 1 | `Delile2019_Seurat_Workflow.R` | `Seurat_umap_coordinates.csv`, `Seurat_HVG_Ranking.csv` |
| 2 | `Export_Default_PCA.R` | `Seurat_PCA.csv` |
| 3 | `Export_ESFSMatched_UMAP.R` | `Seurat_umap_coordinates_ESFSMatched.csv` |
| 1 | `Delile2019_Scanpy_Workflow.py` | `Scanpy_UMAP.npy`, `Scanpy_Cell_Names.npy`, `Scanpy_HVG_Ranking.csv` |
| 2 | `Export_Default_PCA.py` | `Scanpy_PCA.npy` |
| 3 | `Export_ESFSMatched_UMAP.py` | `Scanpy_UMAP_ESFSMatched.npy` |

The Seurat and Scanpy embeddings shown in the manuscript are drawn with the neighbour count (50) and the minimum distance (0.3) of the ESFS workflow. This is intentional. It makes the visual comparison with the ESFS embedding fairer. `Export_ESFSMatched_UMAP.R` and `Export_ESFSMatched_UMAP.py` recompute each UMAP with these two values from the PCA of the default workflow. Every other step of the two workflows is left at its default.

**2. Cell labels.** Python packages scikit-learn, python-igraph, leidenalg and umap-learn.

| Order | Script | Reads | Writes |
|-------|--------|-------|--------|
| 1 | `Make_Cell_Class_Labels.py` | `ES_adata.h5ad`, `ES_UMAP_Embedding.npy` | `Cell_Class_Labels.csv`, `Cell_Class_Labels.npy` |
| 2 | `Make_Delile_Progenitor_Domains.py` | `Data/Delile2019_Raw_Counts.h5ad` | `Delile_Progenitor_Domains.csv`, the reference labels of the progenitor purity comparison |
| 3 | `Neuron_Spatial_Domains.py` | `ES_adata.h5ad`, `ES_GSS_Genes.npy`, `ES_UMAP_Embedding.npy` | `Neuron_Spatial_Domain_Labels.npy`, `Neuron_Spatial_Domain_Cells.npy`, `Neuron_Spatial_Domain_Order.npy`, `Neuron_Spatial_Domain_Reassigned.npy`, `neuron_spatial_domains_sweep.csv`, `neuron_spatial_domains_communities.csv` |
| 4 | `Make_Interneuron_Domain_Labels.py` | `Neuron_Spatial_Domain_Labels.npy`, `Neuron_Spatial_Domain_Cells.npy`, `Data/Delile2019_Raw_Counts.h5ad` | `Interneuron_Domain_Labels.csv`, the reference labels of the neuron purity comparison |

Scripts 2 and 3 take the cell class from the column `Radley_cell_class` of the object they read.

**3. Neighbourhood purity.** Python package scikit-learn.

| Order | Script | Writes |
|-------|--------|--------|
| 1 | `Plot_Domain_Coherence_ByDomain.py` | `domain_coherence_by_domain.csv` |
| 2 | `Domain_Coherence_Three_Sets.py` | `domain_coherence_three_sets.csv` |
| 3 | `Plot_Progenitor_Domain_Coherence.py` | `progenitor_domain_coherence_Delile.csv` |
| 4 | `Plot_Neuron_Domain_Coherence.py` | `neuron_domain_coherence.csv` |

Scripts 3 and 4 need the outputs of parts 1 and 2: the Seurat and Scanpy PCA and UMAP files, `Delile_Progenitor_Domains.csv` (script 3) and `Interneuron_Domain_Labels.csv` (script 4). The first two scripts read `ES_adata.h5ad` fully into memory. `Figure_Scripts/Plot_Neighbourhood_Purity_Gene_Sets.py` draws the table of script 2, and `Figure_Scripts/Plot_Neighbourhood_Purity.py` draws the tables of scripts 1, 3 and 4.

**4. MRtree, CHOIR and Hotspot.** All three start from one set of shared inputs: the counts of the 15,933 genes of the ESFS workflow and a 50-nearest-neighbour correlation graph of the 732 ES-GSS genes. Everything is written to `Outputs/Comparators/`.

| Order | Script | Needs | Writes |
|-------|--------|-------|--------|
| 1 | `Step1_Shared_Inputs.py` | Python packages scanpy, pynndescent, scikit-learn, python-igraph | `shared_input.h5ad`, `shared_obs.csv`, `shared_knn.npz`, `shared_knn_dist.npz`, `shared_pca.csv`, `shared_pca.npy`, `leiden_sweep.csv` |
| 2 | `Step3_MRtree.R` | R package mrtree | `mrtree_labels.csv`, `mrtree_chosen_level.txt`, `mrtree_fit_stability.csv`, `mrtree_fit.rds` |
| 3 | `Step4_Prep_CHOIR.py` | | `choir_counts.mtx`, `choir_genes.csv`, `choir_cells.csv`, `choir_var_features.csv` |
| 4 | `Step5_CHOIR.R` | R packages Seurat, Matrix and CHOIR v0.3.0 | `choir_labels.csv`, `choir_records.rds` |
| 5 | `Step2b_Hotspot_Full.py` | Python package hotspot v1.1.3 | `hotspot_module_scores.npy`, `hotspot_module_names.npy` and the Hotspot tables |

`Step5_CHOIR.R` and `Step2b_Hotspot_Full.py` read the number of cores from the environment variable `SLURM_CPUS_PER_TASK`. Hotspot stops unless it is set to more than 1, for example `SLURM_CPUS_PER_TASK=32 python Comparisons/Step2b_Hotspot_Full.py`.

These runs were made on a compute cluster. The shared inputs took 3 minutes. MRtree took 44 minutes on one core. CHOIR took about 2.4 hours on 32 cores. Hotspot on all 15,933 genes took about 8 hours on 32 cores and peaked at 40 GB of memory.

## Notes

- **Published parameters.** Top 1000 highly variable genes. No ES batch gene filtering. ES-GSS with 6 gene clusters, of which 4 are kept (732 genes). The cell cycle gene cluster and one other are removed. Leiden over-clustering at resolution 40 (369 clusters). ES-FMG with 400 genes and resolution 0.75. MRtree, CHOIR v0.3.0 and Hotspot v1.1.3 run on a shared 50-nearest-neighbour correlation graph of the 732 genes.
- **Runs that do not reproduce exactly.** The workflow notebook sets no random seed for ES-FMG, and UMAP and Leiden results change between machines and package versions. A new run therefore gives close but not identical gene sets, embeddings and clusters. A repeat of the over-clustering on another machine gave 362 clusters. The gene labels of `Gene_Clustering.png` are placed by adjustText, which is not seeded, so their positions change slightly from run to run.
- **Memory.** Any script that opens `ES_adata.h5ad` needs about 8 GB of memory, also when it opens the file in backed mode.
- **Cell labels.** Three label tables in `Paper_Outputs/` hold one row for each cell, in the cell order of the counts matrix.
  - `Cell_Class_Labels.csv`, written by `Make_Cell_Class_Labels.py`. The same labels are the column `Radley_cell_class` of `Data/Delile2019_Raw_Counts.h5ad` and of `Paper_Outputs/ES_adata.h5ad`.
  - `Delile_Progenitor_Domains.csv`, written by `Make_Delile_Progenitor_Domains.py`. These are the reference labels of the progenitor purity comparison.
  - `Interneuron_Domain_Labels.csv`, written by `Make_Interneuron_Domain_Labels.py` from the output of `Neuron_Spatial_Domains.py`. These are the reference labels of the neuron purity comparison. The same labels are the column `Radley_interneuron_domains` of `Paper_Outputs/ES_adata.h5ad`.
- **Cell class in your own run.** The figure and comparison code reads the cell class from the column `Radley_cell_class`. The downloaded counts object has this column, so an `ES_adata.h5ad` from your own run of the workflow has it too.
- **Panels that are not in the paper.** Some scripts also write panels that the paper does not use: `Progenitor_Domain_Purity_Two_Gene_Sets.png`, `UMAP_*_Timepoint.png`, `UMAP_Timepoint_Legend.png`, `temporal_progenitor_final.png`, `temporal_neuron_final.png`, and six further `Gene_*.png` files in `Temporal_Supplemental/`. `Plot_Neighbourhood_Purity_Gene_Sets.py neuron` draws the neuron version of its panel from `neuron_domain_coherence_three_sets.csv`, which is not provided. The comparison scripts write diagnostic plots to `Outputs/Plots/`.

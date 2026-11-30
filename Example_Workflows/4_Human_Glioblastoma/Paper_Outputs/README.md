# Paper outputs

The saved outputs behind the published figures of the human glioblastoma analysis. The figure code reads them through `result()` in `workflow_paths.py`. Nothing is ever written into this folder: the code writes to `Outputs/`.

## Download from figshare

Larger files are on [figshare](https://figshare.com/s/4e445e7fa03cc4ccd289). Put them in this folder, at the path shown.

| File | Size | Written by | Read by |
|------|------|------------|---------|
| `ES_adata.h5ad` | 7.6 GB | `Human_Glioblastoma_Workflow.ipynb` | Every figure script except `Plot_Ravi_Panels.py` and `Plot_Main_Overview_Panels.py`, and `Comparisons/Prep_Inputs.py`, `Hotspot_ESGSS.py` and sweep scripts 01, 02b and 03 |
| `Program_Scores.csv` | 8.5 MB | `Comparisons/Prep_Inputs.py` | `Plot_Ravi_Figure_Panels.py`, `Plot_Broad_Leiden_Clusters.py`, `Program_Autocorrelation.py`, `GeneCluster_Autocorrelation.py`, sweep scripts 02 and 02b |
| `ravi_cnmf_usage_k7.csv` | 7.5 MB | `Comparisons/Step3b_cNMF_Resume.py` | `Plot_Factor_Comparison.py`, `Plot_Factor_Oversmoothing.py` |
| `Hotspot_ESGSS/ravi_hotspot_scores_esgss894.csv` | 165 MB | `Comparisons/Hotspot_ESGSS.py` | `Plot_Factor_Comparison.py`, `Plot_Factor_Oversmoothing.py` |

`ES_adata.h5ad` holds the normalised and scaled counts of 18,497 genes in `X`, the scaled counts used by the Entropy Sort Score (ESS) calculations in `layers["Scaled_Counts"]`, the kNN-smoothed expression in `layers["Smoothed_Expression"]`, the spot coordinates in `obsm["spatial"]`, the tumour of each spot in `obs["sample"]`, the gene ranking in `uns["ESFS_HVG_Ranking"]` and `var["ES_Rank"]`, and the ES results in `obsm` and `varm`.

`Program_Scores.csv` has one row per spot: the five program scores of Ravi et al. 2022, the program the spot ranks highest in (`label`) and the tumour. `ravi_cnmf_usage_k7.csv` has one row per spot and one column per cNMF factor. The Hotspot file has one row per spot and one column per Hotspot module.

## Files in this folder

### Saved by the workflow notebook

| File | Size | Contents |
|------|------|----------|
| `ES_UMAP_Embedding.npy` | 376 kB | The cell embedding: UMAP coordinates of the 47,999 spots |
| `ES_GSS_Genes.npy` | 36 kB | The 894 genes selected by ES-GSS (gene cluster 2) |
| `Overclustering_Labels.npy` | 96 kB | The Leiden over-cluster of each spot (194 clusters) |
| `ES_FMG_Marker_Genes.npy` | 13 kB | The 300 ES-FMG marker genes |
| `ES_FMG_Chosen_Clusters.npy` | 3 kB | The index of the cluster combination of each ES-FMG marker gene |
| `ESFS_Top_ESS_Genes.npy` | 53 kB | The top 6000 ranked genes that enter gene clustering |
| `ESFS_Gene_Clust_Labels.npy` | 25 kB | The gene cluster of each of those genes |
| `ESFS_Gene_Embedding.npy` | 48 kB | The UMAP coordinates of those genes |
| `Secondary_Features_Label.npy` | 1 kB | The label under which the ESS matrix used by ES-FMG is stored in `ES_adata.h5ad` |

### Written by the comparison scripts

| File | Size | Written by | Contents |
|------|------|------------|----------|
| `Spots.csv` | 4.0 MB | `Prep_Inputs.py` | Spot order, tumour, total counts and CNV score of each spot |
| `Scanpy_HVG_Ranking.csv` | 1.2 MB | `Ravi2022_Scanpy_Workflow.py` | Every gene ranked by Scanpy's normalised dispersion, with the genes Scanpy selects |
| `Scanpy_UMAP.npy` | 376 kB | `Ravi2022_Scanpy_Workflow.py` | UMAP coordinates of the default Scanpy workflow |
| `Seurat_HVG_Ranking.csv` | 2.6 MB | `Ravi2022_Seurat_Workflow.R default` | Every gene ranked by Seurat's standardised variance, with the genes Seurat selects |
| `Seurat_umap_coordinates.csv` | 4.5 MB | `Ravi2022_Seurat_Workflow.R default` | UMAP coordinates of the default Seurat workflow |
| `ES_UMAP_Embedding_Top6000.npy` | 376 kB | `Make_Top6000_UMAP.py` | UMAP coordinates of the spots from the 6000 genes that enter gene clustering |
| `batch_asw.csv` | 2 kB | `Batch_ASW.py --merge` | Batch average silhouette width of each condition |
| `program_autocorrelation.csv` | 90 kB | `Program_Autocorrelation.py --merge` | Moran's I of each program score for the four spaces |
| `gene_clusters.csv` | 325 kB | `GeneCluster_Autocorrelation.py --prep` | For each of the 6000 genes: gene cluster, kept or not, share of spots detecting it, mean log2 expression |
| `program_autocorrelation_geneclusters.csv` | 33 kB | `GeneCluster_Autocorrelation.py --merge` | Moran's I of each program score for each of the four gene clusters |
| `ravi_cnmf_k_selection.csv` | 2 kB | `Step3b_cNMF_Resume.py` | The stability score of cNMF for 5 to 30 factors |
| `Hotspot_ESGSS/ravi_hotspot_modules_esgss894.csv` | 168 kB | `Hotspot_ESGSS.py` | The Hotspot module of each gene |
| `Hotspot_ESGSS/ravi_hotspot_autocorrelations_esgss894.csv` | 1.3 MB | `Hotspot_ESGSS.py` | Hotspot's autocorrelation statistics for each of the 17,134 genes |

### Written by the figure scripts

| File | Size | Written by | Contents |
|------|------|------------|----------|
| `Programs_Closest_ESFMG.csv` | 1 kB | `Plot_Ravi_Figure_Panels.py` | The ES-FMG gene matched to each program and its correlation (the r values quoted in the paper) |
| `Programs_Closest_ESFMG_Variants.csv` | 4 kB | `Plot_Ravi_Figure_Panels.py` | The top five genes of each program under five ways of matching |
| `Spatial_Marker_Genes_UKF269/matches.csv`, `Spatial_Marker_Genes_UKF334/matches.csv`, `Spatial_Marker_Genes_UKF243/matches.csv`, `Spatial_Marker_Genes_UKF313/matches.csv` | 1 kB each | `Plot_Spatial_Marker_Genes.py --tumour UKF269`, `UKF334`, `UKF243`, `UKF313` | For each gene of interest of the tumour: the ES-FMG marker gene with the most similar spatial pattern, and the correlation |
| `Factor_Comparison_cnmf_k7/matches.csv` | 1 kB | `Plot_Factor_Comparison.py --method cnmf_k7` | The cNMF factor matched to each of the 22 tumour-specific marker genes, and its correlation |
| `Factor_Comparison_hotspot_esgss/matches.csv` | 1 kB | `Plot_Factor_Comparison.py --method hotspot_esgss` | The Hotspot module matched to each of those genes, and its correlation |
| `Factor_Oversmoothing/oversmoothing_metrics.csv` | 27 kB | `Plot_Factor_Oversmoothing.py` | For each method, gene and tumour: Moran's I of the gene and of its matched feature, fidelity, and the structure retained, removed and added |
| `Factor_Oversmoothing/examples.csv` | 3 kB | `Plot_Factor_Oversmoothing.py` | The examples drawn across the four tumours |
| `Factor_Oversmoothing/panel_visibility.csv`, `niche_overlay_summary.csv` | 44 kB, 5 kB | `Plot_Factor_Oversmoothing.py` | How much of each panel each gene and its matched feature occupy |
| `Broad_Leiden_res1/broad_leiden_labels.csv` | 2.2 MB | `Plot_Broad_Leiden_Clusters.py` | The broad Leiden cluster of each spot (resolution 1, 13 clusters) |
| `Broad_Leiden_res1/broad_clusters.csv` | 2 kB | `Plot_Broad_Leiden_Clusters.py` | For each broad cluster: size, tumour entropy, top-ranked gene, best-ranked ES-FMG gene and its rank, mean program scores |
| `Broad_Leiden_res1/broad_cluster_rankings.csv` | 10 kB | `Plot_Broad_Leiden_Clusters.py` | The 100 top-ranked genes of each broad cluster |
| `Broad_Leiden_res1/program_gene_sheet.csv` | 1 kB | `Plot_Broad_Leiden_Clusters.py` | The broad clusters that carry the radial glia or reactive hypoxia program, with their top-ranked genes |
| `Broad_Leiden_res1/program_split_gene_ranks.csv` | 1 kB | `Plot_Broad_Leiden_Clusters.py` | The rank of each program split gene in its closest broad cluster |
| `Broad_Leiden_res1/spatial_genes_morans_I.csv` | 1 kB | `Plot_Broad_Leiden_Clusters.py` | Moran's I of VEGFA, PCOLCE2 and PCDHB4 in each of four tumours |

### `ESS_Threshold_Sweep/`: the threshold sweep of ES batch gene filtering

| File | Size | Written by | Contents |
|------|------|------------|----------|
| `Sweep_Gene_Sets.npz`, `Sweep_Gene_Sets.csv` | 1.5 MB, 3 kB | `01_Prepare_Sweep.py` | The gene set at each of the 15 thresholds, and one summary row per threshold |
| `Sweep_Spots.npz` | 492 kB | `01_Prepare_Sweep.py` | Spot order, tumour, total counts and the spots that are scored |
| `cluster_scores/score_<t>.json` | 4 to 6 kB each | `02_Score_Threshold.py` | Batch average silhouette width and Moran's I at threshold t |
| `Program_Structure_Local.csv` | 26 kB | `02b_Program_Structure_Local.py` | Tumour-centred Moran's I of each program at each threshold |
| `ESS_Threshold_UMAPs.npz` | 3.6 MB | `03_Threshold_UMAPs.py` | The cell embedding at five thresholds |
| `ESS_Threshold_Sweep.csv`, `ESS_Threshold_Sweep_PerProgram.csv`, `ESS_Threshold_Sweep_PerLabel.csv` | 6 kB, 23 kB, 4 kB | `04_Merge_Sweep.py` | The merged tables that the figure is drawn from |
| `Panel_Glioblastoma_Record.json`, `Panel_Glioblastoma_Geometry.json` | 2 kB, 1 kB | `05_Plot_Glioblastoma_Threshold.py` | Every number in the title of the panel, and the boxes of its three parts |

## Not saved here

The comparison scripts also write large intermediate files that the figure code does not read: the two ESFS expression spaces, the principal components of each Seurat and Scanpy condition, the kNN graphs, the raw counts for R, the counts object for cNMF and Hotspot, and `X_union.npz` of the sweep. They are written to `Outputs/` when the comparisons are re-run (see the README one folder up).

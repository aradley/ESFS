# Paper_Outputs

The saved outputs of the published mouse neural tube analysis. The figure code reads them from here by default, so the published panels are reproduced exactly. Nothing is ever written here. Every file is produced by the notebook or script named beside it, which writes its own copy to `Outputs/`.

## Download from figshare

Three files are too large for the repository. Download them from the [figshare record](https://figshare.com/s/4e445e7fa03cc4ccd289) of the manuscript.

| File | Size | Put it in | Produced by |
|------|------|-----------|-------------|
| `ES_adata.h5ad` | 6.1 GB | `Paper_Outputs/` | `Mouse_Neural_Tube_Workflow.ipynb`. The `adata` object with the scaled counts, the kNN smoothed expression and every ES matrix |
| `Seurat_PCA.csv` | 23 MB | `Paper_Outputs/` | `Comparisons/Export_Default_PCA.R` |
| `hotspot_module_scores.npy` | 22 MB | `Paper_Outputs/Comparators/` | `Comparisons/Step2b_Hotspot_Full.py`. 25,135 cells by 216 modules |

## ESFS workflow outputs

Written by `Mouse_Neural_Tube_Workflow.ipynb`.

| File | Size | Contents |
|------|------|----------|
| `ES_GSS_Genes.npy` | 38 kB | The 732 genes selected by ES-GSS |
| `ES_UMAP_Embedding.npy` | 201 kB | The cell embedding, 25,135 cells by 2 |
| `Overclustering_Labels.npy` | 76 kB | Leiden over-clustering labels, 369 clusters |
| `ES_FMG_Marker_Genes.npy` | 21 kB | The 400 marker genes selected by ES-FMG |
| `ES_FMG_Chosen_Clusters.npy` | 3 kB | The index of each marker gene in `adata.var_names` |
| `ESFS_Top_ESS_Genes.npy` | 15 kB | The top 1000 highly variable genes |
| `ESFS_Gene_Clust_Labels.npy` | 4 kB | The gene cluster (0 to 5) of each of the 1000 genes |
| `ESFS_Gene_Embedding.npy` | 8 kB | The gene embedding, 1000 genes by 2 |
| `Secondary_Features_Label.npy` | 0.3 kB | The name under which the ES-FMG ESS matrix is stored in `adata.varm` |

## Seurat and Scanpy

| File | Size | Produced by |
|------|------|-------------|
| `Seurat_umap_coordinates.csv` | 1.8 MB | `Comparisons/Delile2019_Seurat_Workflow.R` |
| `Seurat_umap_coordinates_ESFSMatched.csv` | 1.1 MB | `Comparisons/Export_ESFSMatched_UMAP.R` |
| `Scanpy_UMAP.npy` | 201 kB | `Comparisons/Delile2019_Scanpy_Workflow.py` |
| `Scanpy_Cell_Names.npy` | 195 kB | `Comparisons/Delile2019_Scanpy_Workflow.py` |
| `Scanpy_PCA.npy` | 5.0 MB | `Comparisons/Export_Default_PCA.py` |
| `Scanpy_UMAP_ESFSMatched.npy` | 201 kB | `Comparisons/Export_ESFSMatched_UMAP.py` |

## Cell labels

Each CSV holds one row for each cell, in the cell order of the counts matrix.

| File | Size | Produced by |
|------|------|-------------|
| `Cell_Class_Labels.csv` | 427 kB | `Comparisons/Make_Cell_Class_Labels.py`. Also the column `Radley_cell_class` of the downloaded objects |
| `Delile_Progenitor_Domains.csv` | 512 kB | `Comparisons/Make_Delile_Progenitor_Domains.py`. Reference labels of the progenitor purity comparison |
| `Interneuron_Domain_Labels.csv` | 241 kB | `Comparisons/Make_Interneuron_Domain_Labels.py`. Reference labels of the neuron purity comparison. Also the column `Radley_interneuron_domains` of `ES_adata.h5ad` |
| `Neuron_Spatial_Domain_Labels.npy` | 235 kB | `Comparisons/Neuron_Spatial_Domains.py`. One label for each of the 19,568 neurons |
| `Neuron_Spatial_Domain_Cells.npy` | 391 kB | `Comparisons/Neuron_Spatial_Domains.py`. The cell names of those neurons |
| `Neuron_Spatial_Domain_Order.npy` | 0.3 kB | `Comparisons/Neuron_Spatial_Domains.py`. The twelve domains, dorsal to ventral |
| `Neuron_Spatial_Domain_Reassigned.npy` | 20 kB | `Comparisons/Neuron_Spatial_Domains.py`. Which neurons were reassigned by the neighbour vote |
| `neuron_spatial_domains_sweep.csv` | 3 kB | `Comparisons/Neuron_Spatial_Domains.py`. The resolution sweep |
| `neuron_spatial_domains_communities.csv` | 1 kB | `Comparisons/Neuron_Spatial_Domains.py`. The domain given to each community |

## Gene set comparison and neighbourhood purity

| File | Size | Produced by |
|------|------|-------------|
| `ES_UMAP_Embedding_1000Genes.npy` | 201 kB | `Figure_Scripts/Plot_GeneSet_UMAPs.py` |
| `ES_UMAP_Embedding_881Genes.npy` | 201 kB | `Figure_Scripts/Plot_GeneSet_UMAPs.py` |
| `domain_coherence_by_domain.csv` | 4 kB | `Comparisons/Plot_Domain_Coherence_ByDomain.py` |
| `domain_coherence_three_sets.csv` | 4 kB | `Comparisons/Domain_Coherence_Three_Sets.py` |
| `progenitor_domain_coherence_Delile.csv` | 3 kB | `Comparisons/Plot_Progenitor_Domain_Coherence.py` |
| `neuron_domain_coherence.csv` | 3 kB | `Comparisons/Plot_Neuron_Domain_Coherence.py` |

## MRtree, CHOIR and Hotspot (`Comparators/`)

| File | Size | Produced by |
|------|------|-------------|
| `shared_obs.csv` | 1.2 MB | `Comparisons/Step1_Shared_Inputs.py`. The cell annotations |
| `mrtree_labels.csv` | 1.5 MB | `Comparisons/Step3_MRtree.R`. One column for each level of the tree |
| `mrtree_chosen_level.txt` | 3 bytes | `Comparisons/Step3_MRtree.R`. The level chosen by the stability analysis, 35 |
| `choir_labels.csv` | 213 kB | `Comparisons/Step5_CHOIR.R`. 120 clusters |

## Numbers quoted in the manuscript

| File | Size | Produced by |
|------|------|-------------|
| `match_quality.csv` | 14 kB | `Figure_Scripts/Plot_Cell_Population_Comparisons.py`. One row for each panel, method and gene |
| `match_summary.csv` | 2 kB | Same script. Mean cosine, distinct groups and coverage for each panel and method |
| `match_collapses.csv` | 0.4 kB | Same script. Groups that are the closest match of more than one gene |
| `dv_ordering.csv` | 0.2 kB | Same script. Dorsoventral ordering of the progenitor marker genes |
| `panel_manifest.csv` | 1 kB | `Figure_Scripts/Plot_Temporal_Supplemental.py`. The group, slot and annotation text of each temporal supplemental panel |

## Not included

Outputs that no figure code reads are not kept here: `Seurat_HVG_Ranking.csv`, `Scanpy_HVG_Ranking.csv`, `Cell_Class_Labels.npy`, the diagnostic plots, and the intermediate files of the MRtree, CHOIR and Hotspot runs (`shared_input.h5ad`, `shared_knn.npz`, `shared_knn_dist.npz`, `shared_pca.csv`, `leiden_sweep.csv`, the CHOIR input files and the other Hotspot tables). The scripts in `Comparisons/` write them to `Outputs/` when they are run.

# Getting Started

The best way to learn ESFS is to follow one of the example workflows in the [`Example_Workflows/`](../Example_Workflows/) folder. Each is a Jupyter notebook that runs the full ESFS workflow on a published dataset.

## Typical workflow

**Part 1: cell neighbourhoods in gene expression space**

1. **Rank genes by variability.** Run Scanpy's `highly_variable_genes()` on a copy of the raw counts and store the rank of every gene in `adata.var["ES_Rank"]`.
2. **Scale the counts.** `create_scaled_matrix()` scales each gene to between 0 and 1, the form the ES calculations need.
3. *(Optional)* **ES batch gene filtering.** Calculate the Entropy Sort Score (ESS) between every gene and each dataset label with `parallel_calc_es_matrices()`, and remove genes above a threshold from the ranking.
4. *(Optional)* **ES gene set selection (ES-GSS).** Calculate the ESS between every pair of genes with `parallel_calc_es_matrices(adata, secondary_features_label="Self")`. Cluster the top-ranked genes with `plot_top_ranked_genes_UMAP()`, view the cell embedding of each gene cluster with `get_gene_cluster_cell_UMAPs()` and `plot_gene_cluster_cell_UMAPs()`, and choose the gene clusters to keep.
5. **Build the cell embedding.** Use correlation distance on the log-transformed counts of the selected genes, with no PCA.

**Part 2: unsupervised marker gene identification**

6. **Over-cluster the cells**, for example with Leiden clustering at a high resolution on the neighbourhood graph from step 5.
7. **ES-CCF.** `ES_CCF()` finds, for each gene, the combination of clusters that maximises its ESS.
8. **ES-FMG.** `ES_FMG()` selects *N* genes with distinct, minimally overlapping expression profiles.

## Example workflows

| Workflow | Dataset | Optional steps used |
|----------|---------|---------------------|
| [Human embryo](../Example_Workflows/1_Human_Embryo/) | scRNA-seq of human embryos from eight studies, E3 to E14 | ES batch gene filtering |
| [Mouse colon](../Example_Workflows/2_Mouse_Colon/) | Spatial transcriptomics of the mouse colon (Parigi et al. 2022) | none |
| [Mouse neural tube](../Example_Workflows/3_Mouse_Neural_Tube/) | scRNA-seq of the mouse neural tube, E8.5 to E13.5 (Delile et al. 2019) | ES-GSS gene cluster removal |
| [Human glioblastoma](../Example_Workflows/4_Human_Glioblastoma/) | Spatial transcriptomics of 15 glioblastoma tumours (Ravi et al. 2022) | ES batch gene filtering and ES-GSS gene cluster removal |

Each folder also holds the code that draws the manuscript's figure panels and the comparison analyses. See [`Example_Workflows/README.md`](../Example_Workflows/README.md).

### In R, with Seurat

Each folder also holds the workflow as an R Markdown notebook, `*_Workflow.Rmd`, which uses the R package [`SeuratESFS`](../SeuratESFS/README.md). The steps and parameters are those of the Python notebook. The table in the [R package README](../SeuratESFS/README.md#functions) lists the R function for each step.

## Datasets

The datasets used in the example workflows can be downloaded from the [figshare repository](https://figshare.com/s/4e445e7fa03cc4ccd289).

---

## Parameter guide

### Number of top-ranked genes

**Function:** `plot_top_ranked_genes_UMAP(adata, top_ranked_genes)`

This sets how many of the top-ranked highly variable genes are carried forward. The example notebooks hold it in a variable named `N_Top`.

| If the cell embedding looks like... | Try... |
|-------------------------------------|--------|
| Unstructured, with no clear groupings | Fewer genes |
| Cells grouped by batch or dataset | ES batch gene filtering, or fewer genes |
| Related cell types merged | More genes |

The example workflows use 750 (human embryo), 1000 (mouse neural tube), 2000 (mouse colon) and 6000 (human glioblastoma).

### ES batch gene filtering threshold

Genes whose ESS with any dataset label exceeds the threshold are removed from the ranking. The example workflows use 0.01. A lower threshold removes more genes. This increases dataset mixing and can remove biological signal.

### Gene clusters to keep

`plot_top_ranked_genes_UMAP(..., clustering=k)` splits the top-ranked genes into `k` gene clusters. Inspect the cell embedding of each gene cluster and keep those that resolve the cell states of interest. Keeping every gene cluster is a valid outcome.

### `N` — number of ES-FMG marker genes

**Function:** `ES_FMG(adata, N, secondary_features_label, ...)`

*N* sets how many marker genes are returned.

- Start at 100 to 300.
- Increase it if populations of interest are missing from the selected genes.
- Decrease it if many of the selected genes mark the same population.

The example workflows use 300 or 400.

### `resolution` — ES-FMG overlap penalty (ρ in the manuscript)

**Function:** `ES_FMG(adata, N, secondary_features_label, resolution=1)`

`resolution` takes a value between 0 and 1 and sets how strongly overlap between the selected genes' expression profiles is penalised.

| Value | Effect | Suited to |
|-------|--------|-----------|
| 1 | Overlap is penalised strongly | Discrete, non-overlapping cell types |
| 0.5 to 0.75 | Partial overlap is allowed | Data with both discrete states and gradients |
| below 0.5 | Overlap is penalised weakly | Graded or transitional expression |

The example workflows use 1 (human embryo, human glioblastoma), 0.75 (mouse neural tube) and 0.7 (mouse colon).

### Reproducible ES-FMG runs

ES-FMG starts from a random set of genes. Pass `random_state` to `ES_FMG()` to make a run repeatable.

# ESFS (Entropy Sorting Feature Selection)

[![Version](https://img.shields.io/badge/version-3.0.1-blue.svg)](https://github.com/aradley/ESFS)

**Version 3.0.1**

ESFS is an Entropy Sorting based feature selection package primarily developed for feature selection and marker gene identification in single cell RNA sequencing datasets.

## Documentation

Full documentation is available in the [`docs/`](docs/) folder:

- [Installation](docs/installation.md)
- [Getting Started](docs/getting_started.md)
- [Understanding ESFS](docs/understanding_esfs.md)
- [API Reference](docs/api/index.md)

## Why ESFS?

Standard scRNA-seq workflows rely on two steps that can introduce computational artefacts:

- **Highly variable gene (HVG) selection** — ranks genes by dispersion alone, a univariate measure that says nothing about which genes vary *together*
- **PCA / batch integration** — compresses data into a latent space that can blend biologically distinct signals and distort true biological relationships

ESFS works directly in gene expression space, using information theory to identify genes where biological signal outweighs technical noise — without requiring dimensionality reduction or batch correction.

| Challenge | ESFS solution |
|-----------|---------------|
| A dispersion ranking says nothing about which genes vary *together*, so it cannot separate co-expressed modules from unstructured noise | **ES-GSS** — resolves a candidate gene set into modules by pairwise information content, so you can keep the module that gives the clearest embedding |
| Fixing a clustering resolution forces a trade-off between over- and under-partitioning | **ES-CCF** — finds the optimal combination of clusters for each individual gene |
| Differential expression analysis is tied to discrete cluster boundaries | **ES-FMG** — selects N marker genes capturing distinct, non-redundant expression profiles |

For a deeper explanation of how each algorithm works and why, see [Understanding ESFS](docs/understanding_esfs.md).

### Helpful tips

- ESFS is designed to be used on raw counts matrices or read depth normalised counts matrices. We recommend that users do not apply additional data transformations or regress out potential confounders before running ESFS.
- The counts matrix you input to ESFS should have only basic quality control sample and gene filtering, such as removing cells with unusually low/high counts and genes expressed in only a small proportion of cells.
- The example workflows use a dispersion ranking (scanpy's `highly_variable_genes`) as a pre-filter, and apply ES-GSS to that shortlist rather than to the whole transcriptome. The ranking is computed once, on a copy of the counts taken *before* any normalisation or scaling — `sc.pp.scale` divides each gene by its own standard deviation, which is the quantity the ranking measures, so a ranking computed afterwards measures something else. The full ordering is kept rather than cut to a gene count, so the number of genes carried forward can be changed without recomputing it.
- The main parameter to vary is how many of those ranked genes reach the gene UMAP — the second argument of `plot_top_ranked_genes_UMAP()`, held in a variable named `N_Top` in both example notebooks. The examples use 750 (human embryo) and 1000 (mouse neural tube), and 750–4000 is a reasonable range to explore. You are looking for cell embeddings that improve data interpretability by revealing distinct cellular states with minimised batch effects. The second parameter worth tuning is that function's `clustering` argument, which decides how the ranked genes are grouped into modules. See supplemental figure S14 from the manuscript for a visualised example.
- Having identified an optimised gene set and high-resolution embedding, proceed to applying ES-CCF and ES-FMG to identify robust marker genes that characterise distinct and hierarchical cellular populations in your data.


## Citation & Data

Please see our [manuscript](https://www.biorxiv.org/content/10.64898/2026.01.26.701684v1) for details regarding ESFS.

Datasets for reproducing the example workflows are available at the [figshare repository](https://figshare.com/s/4e445e7fa03cc4ccd289).

![ESFS is comprised of 3 main algorithms - ES-GSS, ES-CCF and ES-FMG](Figure_1.png)


> **Looking for the paper version?** Install v1.0.0 for exact reproducibility:
> ```
> pip install git+https://github.com/aradley/ESFS.git@v1.0.0
> ```

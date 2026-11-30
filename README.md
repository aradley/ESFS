# ESFS (Entropy Sorting Feature Selection)

[![Version](https://img.shields.io/badge/version-3.0.2-blue.svg)](https://github.com/aradley/ESFS)

**Version 3.0.2**

ESFS is a Python package for interpretable single-cell RNA sequencing analysis and unsupervised marker gene identification in gene expression space. It is built on the Entropy Sorting (ES) mathematical framework and works with [AnnData](https://anndata.readthedocs.io/) and [Scanpy](https://scanpy.readthedocs.io/).

## Python package and R package

This repository holds two packages.

### Python package

`esfs`, in [`src/esfs/`](src/esfs/), works with AnnData and Scanpy. See [Installation](docs/installation.md).

```bash
pip install git+https://github.com/aradley/ESFS.git
```

### R package (Seurat)

`SeuratESFS`, in [`SeuratESFS/`](SeuratESFS/), runs the same workflow on Seurat objects. It installs Python and `esfs` itself the first time it is used. See the [R package README](SeuratESFS/README.md).

```r
remotes::install_github("aradley/ESFS", subdir = "SeuratESFS")
```

### Where things are

| Folder | Contents |
|--------|----------|
| [`src/esfs/`](src/esfs/) | The Python package |
| [`SeuratESFS/`](SeuratESFS/) | The R package for Seurat objects |
| [`docs/`](docs/) | Documentation of the Python package |
| [`Example_Workflows/`](Example_Workflows/) | One folder for each dataset of the manuscript. Each holds the workflow as a Python notebook (`.ipynb`) and as an R notebook (`.Rmd`), the code that draws the figure panels, and the saved outputs behind the published figures |

## Documentation

Full documentation is in the [`docs/`](docs/) folder:

- [Installation](docs/installation.md)
- [Getting Started](docs/getting_started.md)
- [Understanding ESFS](docs/understanding_esfs.md)
- [API Reference](docs/api/index.md)

## What ESFS does

![The ESFS workflow compared with the standard Seurat/Scanpy workflow](Figure_1.png)

ESFS has two parts.

**1. Cell neighbourhoods in gene expression space.** The counts are not transformed into a latent space.

| Step | What it does | |
|------|--------------|---|
| HVG ranking | Genes are ranked by variability, as in standard workflows | core |
| ES batch gene filtering | Genes whose expression is associated with an individual dataset or sample are removed from the ranking | optional |
| ES gene set selection (ES-GSS) | The top-ranked genes are clustered by their pairwise Entropy Sort Score (ESS), so that gene clusters carrying unwanted signals can be removed | optional |
| Correlation distance | Cells are compared by correlation distance on the selected genes, without PCA or batch integration | core |

**2. Unsupervised marker gene identification.**

| Step | What it does |
|------|--------------|
| Over-cluster the cells | The cells are deliberately split into more clusters than are biologically meaningful |
| ES-CCF (Combinatorial Cluster Finder) | For each gene, finds the combination of clusters that maximises its ESS. A combinatorial search is reduced to a linear one |
| ES-FMG (Find Marker Genes) | Selects *N* genes whose expression profiles are distinct and minimally overlapping |

For the reasoning behind each step, see [Understanding ESFS](docs/understanding_esfs.md).

## Example workflows

[`Example_Workflows/`](Example_Workflows/) holds one folder for each dataset in the manuscript. Each folder contains the ESFS workflow notebook, the code that draws the figure panels, the comparison analyses, and the saved outputs behind the published figures.

| Folder | Data | ES batch gene filtering | Gene clusters kept | Marker genes (*N*, ρ) |
|--------|------|-------------------------|--------------------|-----------------------|
| [`1_Human_Embryo`](Example_Workflows/1_Human_Embryo/) | scRNA-seq, eight studies, E3 to E14 | yes | 5 of 5 (750 genes) | 300, 1 |
| [`2_Mouse_Colon`](Example_Workflows/2_Mouse_Colon/) | Spatial transcriptomics | no | 3 of 3 (2000 genes) | 300, 0.7 |
| [`3_Mouse_Neural_Tube`](Example_Workflows/3_Mouse_Neural_Tube/) | scRNA-seq, E8.5 to E13.5 | no | 4 of 6 (732 genes) | 400, 0.75 |
| [`4_Human_Glioblastoma`](Example_Workflows/4_Human_Glioblastoma/) | Spatial transcriptomics, 15 tumours | yes | 1 of 4 (894 genes) | 300, 1 |

See [`Example_Workflows/README.md`](Example_Workflows/README.md) for how to get the data and run them. Each folder holds the workflow as a Python notebook and as an R Markdown notebook for Seurat users.

## Helpful tips

- Give ESFS a raw counts matrix, or a read depth normalised counts matrix, with only basic quality control (removal of low quality cells and of genes detected in very few cells). Do not regress out confounders or apply other transformations first.
- Rank genes by variability once, on a copy of the counts taken before any normalisation or scaling, and keep the full ranking. The number of top-ranked genes carried forward can then be changed without recomputing it.
- The main parameter to vary is the number of top-ranked genes. The example workflows use 750 to 6000. You are looking for cell embeddings in which distinct cell states are resolved and samples from different datasets mix.
- ES batch gene filtering is only needed when the data combine several datasets or samples. ES-GSS gene clusters only need to be removed when one of them carries a signal you do not want, such as the cell cycle.
- ES-FMG has two parameters: the number of marker genes *N*, and the overlap penalty `resolution` (ρ in the manuscript). The expression profiles it selects are stable across a wide range of both.

## Citation and data

Please cite the ESFS [manuscript](https://www.biorxiv.org/content/10.64898/2026.01.26.701684v1) if you use this package.

The datasets for the example workflows are available from the [figshare repository](https://figshare.com/s/4e445e7fa03cc4ccd289).

> **Reproducing the first preprint?** Its results were produced with v1.0.0:
> ```
> pip install git+https://github.com/aradley/ESFS.git@v1.0.0
> ```

## Licence

Both packages are released under the [MIT licence](LICENSE).

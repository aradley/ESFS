# ESFS — Entropy Sorting Feature Selection

[![Version](https://img.shields.io/badge/version-3.0.2-blue.svg)](https://github.com/aradley/ESFS)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

ESFS is a package for interpretable single-cell RNA sequencing analysis and unsupervised marker gene identification in gene expression space. It is built on the **Entropy Sorting (ES)** mathematical framework and works with [AnnData](https://anndata.readthedocs.io/) and [Scanpy](https://scanpy.readthedocs.io/).

## Overview

![The ESFS workflow compared with the standard Seurat/Scanpy workflow](../Figure_1.png)

ESFS has two parts.

| Part | Steps |
|------|-------|
| **1. Cell neighbourhoods in gene expression space** | HVG ranking, optional ES batch gene filtering, optional ES gene set selection (ES-GSS), correlation distance |
| **2. Unsupervised marker gene identification** | Over-clustering, ES-CCF (Combinatorial Cluster Finder), ES-FMG (Find Marker Genes) |

## Quick install

```bash
pip install git+https://github.com/aradley/ESFS.git
```

See [Installation](installation.md) for GPU acceleration options (NVIDIA/CUDA and Apple Silicon/MLX).

### R package (Seurat)

The R package `SeuratESFS` runs the same workflow on Seurat objects. See the [R package README](../SeuratESFS/README.md).

```r
remotes::install_github("aradley/ESFS", subdir = "SeuratESFS")
```

## Understanding ESFS

New to ESFS? The [Understanding ESFS](understanding_esfs.md) page explains the reasoning behind each step: why gene expression space matters, what the two optional gene filtering steps do, why the cells are over-clustered on purpose, and how to read ES-FMG results.

## Getting started

The best way to get started is to follow one of the four [example workflows](getting_started.md) included in the repository. The [parameter guide](getting_started.md#parameter-guide) explains how to choose the parameters for your data.

## API reference

Full documentation for all public functions is available in the [API Reference](api/index.md).

## Citation

Please cite the ESFS [manuscript](https://www.biorxiv.org/content/10.64898/2026.01.26.701684v1) if you use this package in your work. Datasets used in the example workflows are available at the [figshare repository](https://figshare.com/s/4e445e7fa03cc4ccd289).

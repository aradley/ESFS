# SeuratESFS: the R package (ESFS for Seurat objects)

`SeuratESFS` runs the ESFS workflow on [Seurat](https://satijalab.org/seurat/) objects from R. This folder is the R package. The Python package `esfs` is in [`src/esfs/`](../src/esfs/) and is documented in [`docs/`](../docs/).

The calculations are done by the Python package. You do not need to install Python or `esfs` yourself: [reticulate](https://rstudio.github.io/reticulate/) downloads both the first time an ESFS function is called.

## Install

```r
install.packages("remotes")
remotes::install_github("aradley/ESFS", subdir = "SeuratESFS")
```

With [pak](https://pak.r-lib.org/):

```r
pak::pak("aradley/ESFS/SeuratESFS")
```

The package needs R 4.0 or later. It depends on three CRAN packages (`reticulate`, `Matrix` and `SeuratObject`) and on no Bioconductor package. It works with the objects of Seurat 4.4 and later, and can be loaded before or after Seurat.

## Check the set-up

```r
library(SeuratESFS)
check_esfs()
```

`check_esfs()` starts Python, prints which Python is used and how it was chosen, and lists the versions of `esfs` and of the Python packages it relies on. If something is missing, it says what to do.

The first call downloads Python and the Python packages (about 2 GB on disk) and takes one to a few minutes. They are kept in reticulate's cache, at `tools::R_user_dir("reticulate", "cache")`, and reused in later sessions. To keep the cache somewhere else, for example on a cluster with a small home folder, set the environment variable `R_USER_CACHE_DIR` before starting R.

## A small example

```r
library(SeuratESFS)

object <- ESFSExampleData()                  # 400 simulated cells, 300 genes

object <- RankVariableGenes(object)          # 1. rank genes by variability
object <- NormalizeESFS(object)              #    depth normalise and scale
object <- ScaleESFS(object)                  #    scale each gene to between 0 and 1
object <- FindBatchGenes(object, batch = "batch", threshold = 0.05)   # 2. ES batch gene filtering
object <- CalcGeneESS(object)                # 3. ESS between every pair of genes
object <- FindGeneClusters(object, n_top = 150, clustering = 3)
object <- SelectGeneClusters(object, n_neighbors = 15)                # 4. cell embedding
object <- FindESFSClusters(object, n_neighbors = 15, resolution = 3)  # 5. over-cluster
object <- RunESCCF(object)                   #    ES-CCF
object <- RunESFMG(object, n_genes = 20, seed = 0)                    #    ES-FMG

ESFSMarkers(object)
```

## Functions

| Step | R function | What it does | Python function behind it |
|------|------------|--------------|---------------------------|
| Read data | `H5ADToSeurat()` | Reads an `.h5ad` file into a Seurat object | `anndata.read_h5ad()` |
| 1. HVG ranking | `RankVariableGenes()` | Ranks every gene by variability | `scanpy.pp.highly_variable_genes()` |
| | `NormalizeESFS()` | Depth normalises and scales the counts (optional) | `scanpy.pp.normalize_total()`, `scanpy.pp.scale()` |
| | `ScaleESFS()` | Scales each gene to between 0 and 1 | `esfs.create_scaled_matrix()` |
| 2. ES batch gene filtering (optional) | `FindBatchGenes()` | Finds genes associated with a dataset or sample | `esfs.parallel_calc_es_matrices()` |
| 3. ES-GSS | `CalcGeneESS()` | Calculates the ESS between every pair of genes | `esfs.parallel_calc_es_matrices()` |
| | `FindGeneClusters()`, `GeneClusterPlot()` | Clusters the top-ranked genes | `esfs.plot_top_ranked_genes_UMAP()` |
| | `RunGeneClusterUMAPs()` | Builds a cell embedding from each gene cluster | `esfs.get_gene_cluster_cell_UMAPs()` |
| 4. Correlation distance | `SelectGeneClusters()` | Keeps the chosen gene clusters and builds the cell embedding | `esfs.get_gene_cluster_cell_UMAPs()` |
| | `RunESFSUMAP()`, `ProjectESFSUMAP()` | Fits a UMAP model that other cells can be projected onto | `umap.UMAP()` |
| | `SmoothESFS()` | kNN-smooths gene expression | `esfs.knn_smooth_gene_expression()` |
| 5. Over-clustering | `FindESFSClusters()` | Neighbourhood graph and Leiden clustering | `scanpy.pp.neighbors()`, `scanpy.tl.leiden()` |
| 6. ES-CCF | `RunESCCF()` | Finds the best combination of clusters for each gene | `esfs.ES_CCF()` |
| 7. ES-FMG | `RunESFMG()` | Selects the marker genes | `esfs.ES_FMG()` |
| Results | `ESFSMarkers()`, `ESFSResults()`, `RankGenesByESS()`, `ESCCFCells()`, `GetESFSData()`, `ESFSFeaturePlot()` | Read and plot results | |
| Files | `SaveESFS()`, `LoadESFS()`, `ReadNPY()` | Save and load the ESFS data | `esfs.write_h5ad()` |

Each function has a help page, for example `?RunESFMG`. The reasoning behind each step is explained in [Understanding ESFS](../docs/understanding_esfs.md), and the parameters in the [parameter guide](../docs/getting_started.md#parameter-guide).

## Where the results are

| Result | Place in the Seurat object |
|--------|----------------------------|
| Selected genes (ES-GSS) | `VariableFeatures(object)` |
| Cell embedding | Reduction `esfs.umap` |
| Cell embedding of each gene cluster | Reductions `esfs.gc0`, `esfs.gc1`, ... |
| Over-clustering | Cell metadata column `esfs_clusters` |
| Cell neighbourhood graph | Graph `esfs_nn` |
| Marker genes (ES-FMG) | `ESFSMarkers(object)` |
| Gene ranking, batch genes, gene clusters, ES-CCF table | `ESFSResults(object)` |

The matrices that ESFS calculates between all genes are large (several gigabytes for 16,000 genes). They stay in Python, in an AnnData object that belongs to the Seurat object for the length of the R session. `ESFSAnnData(object)` returns it. The counts in the Seurat object are never changed.

- To continue an analysis in a new R session, save with `SaveESFS(object, dir)` and `saveRDS(object, file)`, then read with `readRDS(file)` and `LoadESFS(object, dir)`.
- The ESFS data belong to the cells the object had when the workflow was started. After subsetting or reordering cells, start the workflow again on the new object.

## Options that use Seurat instead of Scanpy

By default every step follows the Python workflow, so that R and Python give the same results. Three steps can use Seurat instead:

- `RankVariableGenes(object, method = "seurat")` ranks the genes with `Seurat::FindVariableFeatures()`.
- `FindESFSClusters()` stores the neighbourhood graph in the Seurat object, so it can be clustered with `Seurat::FindClusters(object, graph.name = "esfs_nn")`.
- `RunESCCF(object, clusters = "<column>")` accepts any cell metadata column as the over-clustering, for example `seurat_clusters`.

## Other ways to provide Python

SeuratESFS uses the first of these that applies:

1. A Python you chose: the environment variable `RETICULATE_PYTHON`, or `reticulate::use_virtualenv()`, `use_condaenv()` or `use_python()` called before the first ESFS function. That Python must have `esfs` installed. `check_esfs()` prints the `pip` command that installs it.
2. A Python environment named `r-esfs`, if it has `esfs` 3.0.1 or later. `install_esfs()` builds it:

   ```r
   SeuratESFS::install_esfs()
   ```

   Use this on computers that have no internet access when the analysis is run, such as some cluster compute nodes: run `install_esfs()` once where there is internet access.
3. The Python that reticulate provisions on its own. This is what happens when you do nothing.

One R session uses one Python. Restart R after changing the set-up.

### Where esfs is installed from

The Python package is installed from this repository. To install it from somewhere else, such as another branch or a local copy of the repository, set the source before the first ESFS function is called:

```r
SeuratESFS::esfs_source("https://github.com/aradley/ESFS/archive/refs/heads/main.zip")   # the default
SeuratESFS::esfs_source("/path/to/ESFS")                                                 # a local copy
```

The same can be set with `options(SeuratESFS.esfs_source = ...)` or the environment variable `SEURATESFS_ESFS_SOURCE`.

## Notes

- **Apple Silicon.** Inside R, numba versions before 0.62 cannot be loaded on Apple Silicon Macs. SeuratESFS therefore asks for numba 0.62 or later there, although `esfs` asks for an older one. If you provide your own Python on such a Mac, run `pip install "numba>=0.62"` in it after installing `esfs`.
- **Cores.** The ES calculations use all but one of the available CPU cores by default. Each function that calculates ES matrices has a `cores` argument. On a cluster, the cores given to the job are used.
- **GPU.** `ESFSBackend()` shows the backend in use, and `ESFSBackend("cpu")` switches to the CPU. The GPU backends of `esfs` need extra Python packages. Ask for them in the source, before the first ESFS function is called: `esfs_source("esfs[mlx] @ https://github.com/aradley/ESFS/archive/refs/heads/main.zip")` for Apple Silicon, or `esfs[gpu]` for NVIDIA. With `install_esfs()`, use `install_esfs(extra_packages = "mlx")` or `install_esfs(extra_packages = "cupy-cuda12x")`.
- **No internet at run time.** With the provisioned Python, reticulate checks the Python packages each time Python starts, which needs a connection. Set the environment variable `UV_OFFLINE=1` to use the packages downloaded in an earlier session without a connection, or use `install_esfs()`.
- **Same results as Python.** With the same versions of the Python packages, every step that is not random gives the same result in R and in Python. Two steps are random unless a `seed` is given: the cell embeddings of `RunGeneClusterUMAPs()` and `SelectGeneClusters()`, and ES-FMG (`RunESFMG()`). Different versions of the Python packages (umap-learn, leidenalg, scanpy) can change the gene embedding and the Leiden clusters, in R and in Python alike.
- **Cluster modules and conda.** If R is provided by environment modules and you choose a conda Python with `RETICULATE_PYTHON`, the libraries of the modules can hide those of the conda environment, and Python then fails to load with an `undefined symbol` error. The Python that reticulate provisions does not have this problem.

## Example workflows

The four example workflows of the ESFS manuscript are available as R Markdown notebooks, beside the Python notebooks, in [`Example_Workflows/`](../Example_Workflows/):

- [`1_Human_Embryo/Human_Embryo_Workflow.Rmd`](../Example_Workflows/1_Human_Embryo/Human_Embryo_Workflow.Rmd)
- [`2_Mouse_Colon/Mouse_Colon_Workflow.Rmd`](../Example_Workflows/2_Mouse_Colon/Mouse_Colon_Workflow.Rmd)
- [`3_Mouse_Neural_Tube/Mouse_Neural_Tube_Workflow.Rmd`](../Example_Workflows/3_Mouse_Neural_Tube/Mouse_Neural_Tube_Workflow.Rmd)
- [`4_Human_Glioblastoma/Human_Glioblastoma_Workflow.Rmd`](../Example_Workflows/4_Human_Glioblastoma/Human_Glioblastoma_Workflow.Rmd)

## Tests

```r
testthat::test_local("SeuratESFS")
```

The tests that start Python run only when the environment variable `SEURATESFS_TEST_PYTHON` is set to `true`.

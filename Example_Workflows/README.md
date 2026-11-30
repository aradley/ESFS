# Example workflows

One folder for each dataset analysed in the ESFS manuscript.

| Folder | Dataset | Manuscript figures |
|--------|---------|--------------------|
| [`1_Human_Embryo`](1_Human_Embryo/) | scRNA-seq of human embryos from eight studies, E3 to E14 | Fig 2, Fig S3, Fig S4A,B |
| [`2_Mouse_Colon`](2_Mouse_Colon/) | Spatial transcriptomics of the mouse colon (Parigi et al. 2022) | Fig 3, Fig S5 |
| [`3_Mouse_Neural_Tube`](3_Mouse_Neural_Tube/) | scRNA-seq of the mouse neural tube, E8.5 to E13.5 (Delile et al. 2019) | Fig 4, Fig S6, Fig S7 |
| [`4_Human_Glioblastoma`](4_Human_Glioblastoma/) | Spatial transcriptomics of 15 glioblastoma tumours (Ravi et al. 2022) | Fig 5, Fig S4C–E, Fig S8–S10 |

## What each folder contains

| Item | Purpose |
|------|---------|
| `*_Workflow.ipynb` | The ESFS workflow, from the counts matrix to marker genes |
| `*_Workflow.Rmd` | The same workflow in R, for Seurat users, with the R package [`SeuratESFS`](../SeuratESFS/) |
| `*_Plotting.ipynb` | Draws figure panels from the saved outputs (human embryo, mouse colon, mouse neural tube) |
| `Figure_Scripts/` | Scripts that draw the other figure panels (human embryo, mouse neural tube, human glioblastoma) |
| `Comparisons/` | The analyses ESFS is compared with (Seurat, Scanpy, cNMF, MRtree, CHOIR, Hotspot) and the metrics |
| `Paper_Outputs/` | The saved outputs behind the published figures: selected genes, cell embeddings, cluster labels, marker genes and comparison results. Never written to |
| `Data/` | Input data, to download |
| `workflow_paths.py` | Tells the notebooks and scripts where `Data/`, `Paper_Outputs/` and `Outputs/` are |
| `workflow_paths.R` | Tells the R workflow where `Data/` and `Outputs_R/` are |
| `README.md` | What to download, how to run the workflow, and which code draws which figure panel |

## Getting the data

The input data and the large saved objects are on [figshare](https://figshare.com/s/4e445e7fa03cc4ccd289). Each folder's `README.md` lists the files it needs and where to put them:

- input data go in `Data/`
- the large saved objects of the published analysis go in `Paper_Outputs/`, beside the small files already there

## Running a workflow

1. Install ESFS (see [Installation](../docs/installation.md)).
2. Download the folder's input data into its `Data/` folder.
3. Open the workflow notebook from inside its folder and run it from top to bottom. Results are written to `Outputs/`.

Every notebook and script writes only to `Outputs/`, which is created when the code runs. `Paper_Outputs/` and `Data/` are never written to, so running a workflow cannot overwrite the published results.

## Running a workflow in R

1. Install the R package `SeuratESFS` (see [`SeuratESFS/README.md`](../SeuratESFS/README.md)). Seurat and rmarkdown must also be installed.
2. Download the folder's input data into its `Data/` folder.
3. From inside the folder, render the R Markdown notebook, or open it in RStudio and run its chunks from top to bottom:

   ```r
   rmarkdown::render("Mouse_Colon_Workflow.Rmd", output_dir = "Outputs_R", intermediates_dir = "Outputs_R")
   ```

The R workflow writes only to `Outputs_R/`, which is created when the code runs. It saves the results under the file names of the Python workflow, together with the Seurat object (`ES_Seurat_Object.rds`) and the rendered notebook.

## Reproducing the published figures

The figure code reads the saved outputs in `Paper_Outputs/` by default, so that it reproduces the published panels exactly. To plot the results of your own run, point it at `Outputs/` instead.

A new run of a workflow does not give exactly the published results, for two reasons:

- ES-FMG starts its search from a random set of genes. A new run selects marker genes whose expression profiles closely match the published ones (manuscript Fig S11), but they are not always the same genes.
- The gene embedding, the gene clusters, the cell embedding and the Leiden over-clustering depend on the versions of the Python packages (UMAP, scikit-learn, Scanpy, leidenalg). With other versions the gene clusters can be numbered differently and can differ by a few genes, so check the gene cluster plot before choosing which clusters to keep.

[`Environments/`](Environments/) holds the package versions of two environments: the one in which all four workflows were run from start to finish on Linux, and the one of the machine on which the published analyses were run.

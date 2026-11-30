# =============================================================================
# Seurat workflow - human embryo scRNA-seq
#
# Writes the ranked list of highly variable genes (vst) that the comparison
# scripts use, and the UMAP of Seurat with IntegrateData that Plot_Workflow_Overview_Panels.py draws.
#
# Input : Data/Compiled_Embryo_Data.h5ad          (raw counts, 7732 x 17348)
# Output: Seurat_HVG_Ranking.csv                  every gene, most variable first
#         Seurat_integrated_umap_coordinates.csv  UMAP of Seurat with IntegrateData
#         Seurat_umap_coordinates.csv             UMAP of the standard Seurat workflow
#         Seurat_Marker_Genes.csv                 FindAllMarkers per Seurat cluster
#
# Run with:
#   Rscript 01_Embryo_Seurat_Workflow.R
# =============================================================================

suppressPackageStartupMessages({
  library(zellkonverter)
  library(Seurat)
  library(SingleCellExperiment)
  library(dplyr)
  library(tidyr)
})

set.seed(42)

# Folders, found from the location of this script (run it with Rscript):
#   Data/           input data, read only
#   Paper_Outputs/  saved results, read only. Set the environment variable ESFS_RESULTS=Outputs to
#                   read the results of your own run instead.
#   Outputs/        everything this script writes
script <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))
if (length(script) != 1) stop("Run this script with Rscript, so that it can find its folder.")
root <- dirname(dirname(normalizePath(script)))
data_dir <- file.path(root, "Data")
results_dir <- file.path(root, Sys.getenv("ESFS_RESULTS", "Paper_Outputs"))
out_dir <- file.path(root, "Outputs")
data_file <- function(...) file.path(data_dir, ...)
result_file <- function(...) {
  saved <- file.path(results_dir, ...)
  fresh <- file.path(out_dir, ...)
  if (file.exists(saved) || !file.exists(fresh)) saved else fresh
}
out_file <- function(...) {
  path <- file.path(out_dir, ...)
  dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
  path
}

# -----------------------------------------------------------------------------
# Load the counts matrix that the ESFS workflow starts from, so that every
# gene selection method sees an identical set of genes.
# -----------------------------------------------------------------------------
message("Reading ", data_file("Compiled_Embryo_Data.h5ad"))
sce <- readH5AD(data_file("Compiled_Embryo_Data.h5ad"))

metadata <- as.data.frame(colData(sce))
adata <- CreateSeuratObject(counts = assays(sce)$X, meta.data = metadata)
rm(sce); invisible(gc())

message("Seurat object: ", nrow(adata), " genes x ", ncol(adata), " cells")

# Cell order is written out with every table below so that alignment against
# adata.obs can be checked on the Python side rather than assumed.
Cell_Names <- colnames(adata)

# -----------------------------------------------------------------------------
# Standard Seurat workflow
# -----------------------------------------------------------------------------
adata <- NormalizeData(adata, normalization.method = "LogNormalize", scale.factor = 10000)
adata <- FindVariableFeatures(adata, selection.method = "vst", nfeatures = 3000)

# HVFInfo carries the vst statistic for EVERY gene, not just the top 3000. The
# full ranking is what allows the Seurat gene set to be size-matched to whatever
# number of genes ESFS selects.
HVG_Info <- HVFInfo(adata)
HVG_Info$gene <- rownames(HVG_Info)
HVG_Info <- HVG_Info[order(-HVG_Info$variance.standardized), ]
HVG_Info$rank <- seq_len(nrow(HVG_Info))
write.csv(HVG_Info, file = out_file("Seurat_HVG_Ranking.csv"), row.names = FALSE)
message("Wrote Seurat_HVG_Ranking.csv (", nrow(HVG_Info), " genes)")

adata <- ScaleData(adata, features = rownames(adata))
adata <- RunPCA(adata, features = VariableFeatures(object = adata), verbose = FALSE)

adata <- FindNeighbors(adata, dims = 1:20)
adata <- FindClusters(adata, resolution = 1)
adata <- RunUMAP(adata, dims = 1:20, verbose = FALSE)

umap_df <- as.data.frame(Embeddings(adata, reduction = "umap"))
umap_df$cell <- rownames(umap_df)
umap_df$Dataset <- adata@meta.data$Dataset
umap_df$Timepoint <- adata@meta.data$Timepoint
umap_df$seurat_clusters <- adata@meta.data$seurat_clusters
write.csv(umap_df, file = out_file("Seurat_umap_coordinates.csv"), row.names = FALSE)
message("Wrote Seurat_umap_coordinates.csv")

# -----------------------------------------------------------------------------
# Differentially expressed genes per Seurat cluster
# -----------------------------------------------------------------------------
markers <- FindAllMarkers(adata, only.pos = TRUE, verbose = FALSE)
write.csv(markers, file = out_file("Seurat_Marker_Genes.csv"), row.names = FALSE)
message("Wrote Seurat_Marker_Genes.csv (", nrow(markers), " rows)")

# -----------------------------------------------------------------------------
# Seurat integration workflow
#
# k.weight is lowered to 20 because the smallest study (Yan2013) contributes
# only 46 cells, which is below Seurat's default anchor weighting neighbourhood.
# -----------------------------------------------------------------------------
message("Starting integration (SCTransform per dataset)")

objs.list <- SplitObject(adata, split.by = "Dataset")
objs.list <- lapply(objs.list, function(x) SCTransform(x, verbose = FALSE))

features <- SelectIntegrationFeatures(object.list = objs.list, nfeatures = 3000)
objs.list <- PrepSCTIntegration(object.list = objs.list, anchor.features = features)

anchors <- FindIntegrationAnchors(object.list = objs.list,
                                  normalization.method = "SCT",
                                  anchor.features = features)
integrated <- IntegrateData(anchorset = anchors,
                            normalization.method = "SCT",
                            k.weight = 20)

DefaultAssay(integrated) <- "integrated"
integrated <- RunPCA(integrated, verbose = FALSE)
integrated <- RunUMAP(integrated, dims = 1:30, verbose = FALSE)

int_umap_df <- as.data.frame(Embeddings(integrated, reduction = "umap"))
int_umap_df$cell <- rownames(int_umap_df)
int_umap_df$Dataset <- integrated@meta.data$Dataset
int_umap_df$Timepoint <- integrated@meta.data$Timepoint
write.csv(int_umap_df, file = out_file("Seurat_integrated_umap_coordinates.csv"),
          row.names = FALSE)
message("Wrote Seurat_integrated_umap_coordinates.csv")

message("Done.")

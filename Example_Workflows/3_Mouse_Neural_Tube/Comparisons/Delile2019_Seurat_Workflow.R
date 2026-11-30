# =============================================================================
# Seurat comparison workflow - Delile et al. 2019 mouse neural tube scRNA-seq
#
# This is the DEFAULT Seurat workflow: every parameter is left at its package
# default. The only argument supplied anywhere is RunUMAP(dims = 1:10), because
# RunUMAP has no default for dims - 1:10 is FindNeighbors' own default, so the
# two steps use the same principal components. The workflow stops at the UMAP.
#
# Its PCA space (Export_Default_PCA.R) is the starting point of the Seurat
# embedding that is drawn in the paper (Export_ESFSMatched_UMAP.R) and of the
# neighbourhood purity comparison.
#
# Input : Data/Delile2019_Raw_Counts.h5ad   (raw integer counts, 25135 x 19179)
# Output: Outputs/Seurat_umap_coordinates.csv     the default-parameter UMAP
#         Outputs/Seurat_HVG_Ranking.csv          every gene, most variable first
#
# Run non-interactively with:
#   Rscript Delile2019_Seurat_Workflow.R
# =============================================================================

suppressPackageStartupMessages({
  library(zellkonverter)
  library(Seurat)
  library(SingleCellExperiment)
})

set.seed(42)


# Folders. Inputs are read from Data/. Saved results are read from Paper_Outputs/, or from the
# folder named by the environment variable ESFS_RESULTS. Everything is written into Outputs/.
script_file <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1])
root <- dirname(dirname(normalizePath(gsub("~+~", " ", script_file, fixed = TRUE))))
data_path <- function(...) file.path(root, "Data", ...)
result_path <- function(...) {
  saved <- file.path(root, Sys.getenv("ESFS_RESULTS", "Paper_Outputs"), ...)
  fresh <- file.path(root, "Outputs", ...)
  if (file.exists(saved) || !file.exists(fresh)) saved else fresh
}
out_path <- function(...) {
  p <- file.path(root, "Outputs", ...)
  dir.create(dirname(p), recursive = TRUE, showWarnings = FALSE)
  p
}

# -----------------------------------------------------------------------------
# The same counts the ESFS workflow starts from, so all three gene
# selection methods see an identical gene universe.
# -----------------------------------------------------------------------------
message("Reading Delile2019_Raw_Counts.h5ad")
sce <- readH5AD(data_path("Delile2019_Raw_Counts.h5ad"))

metadata <- as.data.frame(colData(sce))
adata <- CreateSeuratObject(counts = assays(sce)$X, meta.data = metadata)
rm(sce); invisible(gc())

message("Seurat object: ", nrow(adata), " genes x ", ncol(adata), " cells")
message("Seurat ", as.character(packageVersion("Seurat")))

# -----------------------------------------------------------------------------
# Default Seurat workflow
#
# NormalizeData()        normalization.method = "LogNormalize", scale.factor = 10000
# FindVariableFeatures() selection.method = "vst", nfeatures = 2000
# ScaleData()            features = NULL -> variable features only, scale.max = 10
# RunPCA()               features = NULL -> variable features, npcs = 50, seed.use = 42
# RunUMAP()              n.neighbors = 30, min.dist = 0.3, metric = "cosine", seed.use = 42
# -----------------------------------------------------------------------------
adata <- NormalizeData(adata)
adata <- FindVariableFeatures(adata)

message("variable features selected: ", length(VariableFeatures(adata)))

# HVFInfo carries the vst statistic for EVERY gene, not just the selected ones, so the
# ranking below is read off the same call the workflow uses - it is a record of that call,
# not an alteration of it. The ranking is what allows the Seurat gene set to be
# size-matched to whatever number of genes ESFS selects.
HVG_Info <- HVFInfo(adata)
HVG_Info$gene <- rownames(HVG_Info)
HVG_Info$variable <- HVG_Info$gene %in% VariableFeatures(adata)
HVG_Info <- HVG_Info[order(-HVG_Info$variance.standardized), ]
HVG_Info$rank <- seq_len(nrow(HVG_Info))
write.csv(HVG_Info, file = out_path("Seurat_HVG_Ranking.csv"), row.names = FALSE)
message("Wrote Seurat_HVG_Ranking.csv (", nrow(HVG_Info), " genes)")

adata <- ScaleData(adata)
adata <- RunPCA(adata, verbose = FALSE)
adata <- RunUMAP(adata, dims = 1:10, verbose = FALSE)

umap_df <- as.data.frame(Embeddings(adata, reduction = "umap"))
umap_df$cell <- rownames(umap_df)
# Carried through so the Python side can colour the panel without a second lookup,
# and so cell order can be verified rather than assumed.
umap_df$Delile_domains <- adata@meta.data$Delile_domains
umap_df$timepoint <- adata@meta.data$timepoint
umap_df$Delile_cell_type <- adata@meta.data$Delile_cell_type
umap_df$This_Paper_Reannoations <- adata@meta.data$This_Paper_Reannoations
write.csv(umap_df, file = out_path("Seurat_umap_coordinates.csv"), row.names = FALSE)
message("Wrote Seurat_umap_coordinates.csv")

message("Done.")

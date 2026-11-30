# =============================================================================
# Export the PCA space of the default Seurat workflow.
#
# The neighbourhood purity comparison scores each workflow's own neighbour graph,
# which lives in that workflow's PCA space - not in its UMAP, which is a stochastic 2D
# projection that would add its own distortion to the quantity being compared.
#
# This repeats Delile2019_Seurat_Workflow.R exactly up to RunPCA() and stops there, so the
# space exported here is the one that workflow's FindNeighbors(dims = 1:10) call would use.
#
# Output: Outputs/Seurat_PCA.csv   (n_cells x 50, the default npcs, plus a cell column)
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

sce <- readH5AD(data_path("Delile2019_Raw_Counts.h5ad"))
adata <- CreateSeuratObject(counts = assays(sce)$X, meta.data = as.data.frame(colData(sce)))
rm(sce); invisible(gc())

adata <- NormalizeData(adata)
adata <- FindVariableFeatures(adata)
adata <- ScaleData(adata)
adata <- RunPCA(adata, verbose = FALSE)

pca_df <- as.data.frame(Embeddings(adata, reduction = "pca"))
pca_df$cell <- rownames(pca_df)
write.csv(pca_df, file = out_path("Seurat_PCA.csv"), row.names = FALSE)
message("Wrote Seurat_PCA.csv (", nrow(pca_df), " x ", ncol(pca_df) - 1, ")")

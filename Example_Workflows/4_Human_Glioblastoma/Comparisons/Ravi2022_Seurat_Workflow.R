# =============================================================================
# Seurat comparison workflow - Ravi et al. 2022 glioblastoma spatial transcriptomics
#
# One arm per run, chosen by argument or by the Slurm array index (0, 1, 2):
#
#   default       The DEFAULT Seurat workflow, every parameter at its package default. The only
#                 argument supplied is RunUMAP(dims = 1:10), because RunUMAP has no default for
#                 dims and 1:10 is FindNeighbors' own default. It is the Seurat arm of the batch
#                 average silhouette width comparison and of the program Moran's I
#                 comparison.
#   6000HVG       the size-matched arm of the batch comparison: the first 6000 genes of the vst
#                 ranking,
#                 processed exactly as the default arm except for the gene set.
#   6000HVG_ESS   the same, with the ES batch genes removed from the ranking before the cut.
#
# Every arm recomputes the vst ranking itself (NormalizeData + FindVariableFeatures, a few
# seconds), so the three runs are independent and can go in parallel.
#
# Raw counts arrive as CSC binaries written by Prep_Inputs.py, so that R needs no h5ad reader.
# The batch genes come from the same script.
#
# Reads:  Counts_* and ESS_Batch_Genes.txt (Prep_Inputs.py)
# Writes: Outputs/Seurat_PCA.csv, Seurat_umap_coordinates.csv, Seurat_HVG_Ranking.csv
#         Outputs/Seurat_6000HVG_PCA.csv, Seurat_6000HVG_ESS_PCA.csv
#
#   Rscript Comparisons/Ravi2022_Seurat_Workflow.R [default|6000HVG|6000HVG_ESS]
# =============================================================================
suppressPackageStartupMessages({ library(Matrix); library(Seurat) })
set.seed(42)

arms <- c("default", "6000HVG", "6000HVG_ESS")
args <- commandArgs(trailingOnly = TRUE)
arm  <- if (length(args) > 0) args[1] else arms[as.integer(Sys.getenv("SLURM_ARRAY_TASK_ID")) + 1]
stopifnot(arm %in% arms)
# Folders. The dataset folder is the parent of this script's folder.
#   Data/           downloaded input data, never written to
#   Paper_Outputs/  the saved results. Set the environment variable ESFS_RESULTS=Outputs to
#                   read the results of your own run instead.
#   Outputs/        everything this script writes
# Rscript writes a space in the script's path as "~+~".
script <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))
if (length(script) != 1) stop("Run this script with Rscript, so that it can find its folder.")
root <- dirname(dirname(normalizePath(gsub("~+~", " ", script, fixed = TRUE))))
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

read_counts <- function() {
  shp <- scan(result_file("Counts_shape.txt"), what = integer(), quiet = TRUE)
  ngene <- shp[1]; ncell <- shp[2]; nnz <- shp[3]
  x <- readBin(result_file("Counts_data.f32"),    "double",  n = nnz,       size = 4)
  i <- readBin(result_file("Counts_indices.i32"), "integer", n = nnz,       size = 4)
  p <- readBin(result_file("Counts_indptr.i32"),  "integer", n = ncell + 1, size = 4)
  genes <- readLines(result_file("Counts_genes.txt"))
  cells <- read.csv(result_file("Counts_cells.csv"), stringsAsFactors = FALSE)
  stopifnot(length(genes) == ngene, nrow(cells) == ncell)
  counts <- new("dgCMatrix", i = i, p = p, x = x, Dim = c(ngene, ncell),
                Dimnames = list(genes, cells$cell))
  CreateSeuratObject(counts = counts,
                     meta.data = data.frame(sample = cells$sample, row.names = cells$cell))
}

write_pca <- function(obj, file) {
  pca_df <- as.data.frame(Embeddings(obj, reduction = "pca"))
  pca_df$cell <- rownames(pca_df)
  write.csv(pca_df, file = out_file(file), row.names = FALSE)
  message("wrote ", file, " (", nrow(pca_df), " x ", ncol(pca_df) - 1, ")")
}

adata <- read_counts()
message(arm, ": ", nrow(adata), " genes x ", ncol(adata), " spots; Seurat ",
        as.character(packageVersion("Seurat")))

# NormalizeData()        LogNormalize, scale.factor = 10000
# FindVariableFeatures() vst, nfeatures = 2000
adata <- NormalizeData(adata)
adata <- FindVariableFeatures(adata)
HVG_Info <- HVFInfo(adata)
HVG_Info$gene <- rownames(HVG_Info)
HVG_Info <- HVG_Info[order(-HVG_Info$variance.standardized), ]

if (arm == "default") {
  # ScaleData()  variable features only, scale.max = 10
  # RunPCA()     variable features, npcs = 50
  HVG_Info$variable <- HVG_Info$gene %in% VariableFeatures(adata)
  HVG_Info$rank <- seq_len(nrow(HVG_Info))
  write.csv(HVG_Info, file = out_file("Seurat_HVG_Ranking.csv"), row.names = FALSE)
  adata <- ScaleData(adata)
  adata <- RunPCA(adata, verbose = FALSE)
  adata <- RunUMAP(adata, dims = 1:10, verbose = FALSE)
  write_pca(adata, "Seurat_PCA.csv")
  umap_df <- as.data.frame(Embeddings(adata, reduction = "umap"))
  umap_df$cell <- rownames(umap_df)
  umap_df$sample <- adata@meta.data$sample
  write.csv(umap_df, file = out_file("Seurat_umap_coordinates.csv"), row.names = FALSE)
} else {
  ranking <- HVG_Info$gene
  if (arm == "6000HVG_ESS") {
    batch_genes <- readLines(result_file("ESS_Batch_Genes.txt"))
    ranking <- ranking[!(ranking %in% batch_genes)]
  }
  genes <- head(ranking, 6000)
  adata <- ScaleData(adata, features = genes, verbose = FALSE)
  adata <- RunPCA(adata, features = genes, verbose = FALSE)
  write_pca(adata, paste0("Seurat_", arm, "_PCA.csv"))
}
message("Done.")

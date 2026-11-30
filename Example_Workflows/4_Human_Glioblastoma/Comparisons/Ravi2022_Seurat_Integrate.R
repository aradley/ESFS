# =============================================================================
# Seurat + IntegrateData() for the batch average silhouette width comparison, with the
# tumour sample as the batch.
#
# SplitObject by batch, SCTransform per batch, SelectIntegrationFeatures(3000),
# PrepSCTIntegration, FindIntegrationAnchors(normalization.method = "SCT"), IntegrateData, then
# PCA and UMAP on dims 1:30. The smallest tumour holds 1,937 spots, so IntegrateData keeps its
# default k.weight of 100.
#
# Raw counts arrive as CSC binaries from Prep_Inputs.py. The 30-dim integrated PCA is exported
# so batch mixing is scored in a latent space, not from 2D coordinates.
#
# RPCA. With the argument "rpca", anchors are found in reciprocal PCA space (Seurat's documented
# option for large data): each tumour gets a PCA on the 3000 integration features, then
# FindIntegrationAnchors(reduction = "rpca"). Every other step and default is unchanged. The paper
# reports the rpca run. With CCA anchors the last IntegrateData merge (6 tumours into the other 9,
# about 495k anchors over all pairs) passes a 64 GB vector-memory limit.
#
# Reads:  Counts_* (Prep_Inputs.py)
# Writes: Outputs/Seurat_Integrated_PCA.csv, Seurat_Integrated_UMAP.csv            (CCA)
#         Outputs/Seurat_Integrated_RPCA_PCA.csv, Seurat_Integrated_RPCA_UMAP.csv  (rpca)
#
#   Rscript Comparisons/Ravi2022_Seurat_Integrate.R rpca     RPCA anchors (the published run)
#   Rscript Comparisons/Ravi2022_Seurat_Integrate.R          CCA anchors
# =============================================================================
suppressPackageStartupMessages({ library(Matrix); library(Seurat) })
set.seed(42)
options(future.globals.maxSize = 64 * 1024^3)

args <- commandArgs(trailingOnly = TRUE)
RPCA <- length(args) > 0 && args[1] == "rpca"
OUT <- if (RPCA) "Seurat_Integrated_RPCA_" else "Seurat_Integrated_"
message("anchor reduction: ", if (RPCA) "rpca" else "cca")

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
rm(x, i, p); invisible(gc())
adata <- CreateSeuratObject(counts = counts,
                            meta.data = data.frame(sample = cells$sample, row.names = cells$cell))
rm(counts); invisible(gc())
### Four spots hold no counts at all (1 in #UKF262_T_ST, 3 in #UKF265_T_ST). SCTransform models
### log UMI per spot and stops on log(0), so they are dropped here. Batch_ASW.py scores every
### condition on the same 47,995 spots, so no bar is computed on a different set.
n_before <- ncol(adata)
adata <- subset(adata, subset = nCount_RNA > 0)
message("dropped ", n_before - ncol(adata), " zero-count spots")
message("Seurat object: ", nrow(adata), " genes x ", ncol(adata), " spots, ",
        length(unique(adata$sample)), " tumours; Seurat ", as.character(packageVersion("Seurat")))

message("SCTransform per tumour")
objs.list <- SplitObject(adata, split.by = "sample")
rm(adata); invisible(gc())
objs.list <- lapply(objs.list, function(x) SCTransform(x, verbose = FALSE))
features <- SelectIntegrationFeatures(object.list = objs.list, nfeatures = 3000)
objs.list <- PrepSCTIntegration(object.list = objs.list, anchor.features = features)
if (RPCA) objs.list <- lapply(objs.list, function(x) RunPCA(x, features = features, verbose = FALSE))

message("FindIntegrationAnchors")
anchors <- FindIntegrationAnchors(object.list = objs.list, normalization.method = "SCT",
                                  anchor.features = features,
                                  reduction = if (RPCA) "rpca" else "cca")
rm(objs.list); invisible(gc())
message("IntegrateData")
integrated <- IntegrateData(anchorset = anchors, normalization.method = "SCT")

DefaultAssay(integrated) <- "integrated"
integrated <- RunPCA(integrated, verbose = FALSE)
integrated <- RunUMAP(integrated, dims = 1:30, verbose = FALSE)

pca <- as.data.frame(Embeddings(integrated, reduction = "pca")[, 1:30])
pca$cell <- rownames(pca)
write.csv(pca, out_file(paste0(OUT, "PCA.csv")), row.names = FALSE)
um <- as.data.frame(Embeddings(integrated, reduction = "umap"))
colnames(um)[1:2] <- c("umap_1", "umap_2")
um$cell <- rownames(um)
um$sample <- integrated@meta.data$sample
write.csv(um, out_file(paste0(OUT, "UMAP.csv")), row.names = FALSE)
message("DONE: wrote ", OUT, "{PCA,UMAP}.csv")

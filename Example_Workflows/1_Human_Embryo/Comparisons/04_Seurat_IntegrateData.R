# Condition 10: the Seurat workflow with IntegrateData() batch integration.
#
# The same steps as the integration block of 01_Embryo_Seurat_Workflow.R: SplitObject by Dataset,
# SCTransform per dataset, SelectIntegrationFeatures(nfeatures = 3000), PrepSCTIntegration,
# FindIntegrationAnchors(normalization.method = "SCT"), IntegrateData(k.weight = 20), then
# PCA and UMAP on dims 1:30.
#
# The counts are read as raw compressed-column binaries rather than from the h5ad, so that R needs
# neither zellkonverter nor hdf5r: the matrix is rebuilt directly into a dgCMatrix. The six input
# files are in Seurat_Integrate_Input/:
#   shape.txt     number of genes, number of cells, number of non-zero counts
#   data.f32      the non-zero counts, cell by cell (32-bit floats)
#   indices.i32   the gene index of each non-zero count (32-bit integers, starting at 0)
#   indptr.i32    where each cell starts in the two files above (32-bit integers)
#   genes.txt     one gene name per line
#   cells.csv     columns cell, Dataset, Timepoint
#
# Writes the 30-dimension integrated PCA as well as the UMAP, so that mixing is scored in a latent
# space rather than from 2-D coordinates.
#
# Run with:
#   Rscript 04_Seurat_IntegrateData.R
suppressPackageStartupMessages({ library(Matrix); library(Seurat) })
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
input_file <- function(name) result_file("Seurat_Integrate_Input", name)

shp <- scan(input_file("shape.txt"), what = integer(), quiet = TRUE)
ngene <- shp[1]; ncell <- shp[2]; nnz <- shp[3]
message("rebuilding ", ngene, " x ", ncell, " matrix, nnz = ", nnz)

x <- readBin(input_file("data.f32"),    "double",  n = nnz,       size = 4)
i <- readBin(input_file("indices.i32"), "integer", n = nnz,       size = 4)
p <- readBin(input_file("indptr.i32"),  "integer", n = ncell + 1, size = 4)
genes <- readLines(input_file("genes.txt"))
cells <- read.csv(input_file("cells.csv"), stringsAsFactors = FALSE)
stopifnot(length(genes) == ngene, nrow(cells) == ncell)

counts <- new("dgCMatrix", i = i, p = p, x = x, Dim = c(ngene, ncell),
              Dimnames = list(genes, cells$cell))
message("matrix rebuilt; sum = ", format(sum(counts), big.mark = ","))

meta <- data.frame(Dataset = cells$Dataset, Timepoint = cells$Timepoint,
                   row.names = cells$cell)
adata <- CreateSeuratObject(counts = counts, meta.data = meta)
rm(counts, x, i, p); invisible(gc())
message("Seurat object: ", nrow(adata), " genes x ", ncol(adata), " cells")

adata <- NormalizeData(adata, normalization.method = "LogNormalize", scale.factor = 10000)
adata <- FindVariableFeatures(adata, selection.method = "vst", nfeatures = 3000)

message("SCTransform per dataset")
objs.list <- SplitObject(adata, split.by = "Dataset")
objs.list <- lapply(objs.list, function(x) SCTransform(x, verbose = FALSE))
features <- SelectIntegrationFeatures(object.list = objs.list, nfeatures = 3000)
objs.list <- PrepSCTIntegration(object.list = objs.list, anchor.features = features)

message("FindIntegrationAnchors")
anchors <- FindIntegrationAnchors(object.list = objs.list,
                                  normalization.method = "SCT",
                                  anchor.features = features)
message("IntegrateData")
integrated <- IntegrateData(anchorset = anchors, normalization.method = "SCT", k.weight = 20)

DefaultAssay(integrated) <- "integrated"
integrated <- RunPCA(integrated, verbose = FALSE)
integrated <- RunUMAP(integrated, dims = 1:30, verbose = FALSE)

pca <- as.data.frame(Embeddings(integrated, reduction = "pca")[, 1:30])
pca$cell <- rownames(pca)
write.csv(pca, out_file("Cond10_Seurat_Integrated_PCA.csv"), row.names = FALSE)
um <- as.data.frame(Embeddings(integrated, reduction = "umap"))
colnames(um)[1:2] <- c("umap_1", "umap_2"); um$cell <- rownames(um)
um$Dataset <- integrated@meta.data$Dataset
write.csv(um, out_file("Cond10_Seurat_Integrated_UMAP.csv"), row.names = FALSE)
message("DONE: wrote Cond10_Seurat_Integrated_{PCA,UMAP}.csv")

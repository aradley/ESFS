# =============================================================================
# Run the default Seurat workflow's UMAP with the ESFS workflow's neighbour count. This is the
# Seurat embedding that is drawn in the paper.
#
# Everything in Delile2019_Seurat_Workflow.R is left at its library default except:
#
#     RunUMAP  n.neighbors  30 -> 50        (ESFS get_gene_cluster_cell_UMAPs)
#     RunUMAP  min.dist    0.3 -> 0.3       (already the Seurat default, so unchanged)
#
# dims = 1:10 is kept, since that is FindNeighbors' own default and part of the default
# workflow rather than a UMAP parameter.
#
# It starts from Seurat_PCA.csv rather than re-running NormalizeData / FindVariableFeatures
# / ScaleData / RunPCA. That export is the default workflow's own PCA space, and feeding it back
# through RunUMAP(dims = 1:10) at the default settings reproduces Seurat_umap_coordinates.csv
# to 5e-14, so the only thing that differs between the default embedding and the one
# written here is n.neighbors.
#
# Output: Outputs/Seurat_umap_coordinates_ESFSMatched.csv
# =============================================================================

suppressPackageStartupMessages({ library(Seurat); library(Matrix) })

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
N_NEIGHBORS <- 50
MIN_DIST    <- 0.3

pca <- read.csv(result_path("Seurat_PCA.csv"), check.names = FALSE)
cells <- as.character(pca$cell); pca$cell <- NULL
E <- as.matrix(pca); rownames(E) <- cells

m <- Matrix(0, nrow = 2, ncol = length(cells), sparse = TRUE)
rownames(m) <- c("g1", "g2"); colnames(m) <- cells
o <- CreateSeuratObject(counts = m)
o[["pca"]] <- CreateDimReducObject(embeddings = E, key = "PC_", assay = "RNA")

o <- RunUMAP(o, dims = 1:10, n.neighbors = N_NEIGHBORS, min.dist = MIN_DIST, verbose = FALSE)

U <- Embeddings(o, "umap")
out <- data.frame(cell = rownames(U), umap_1 = U[, 1], umap_2 = U[, 2])
write.csv(out, file = out_path("Seurat_umap_coordinates_ESFSMatched.csv"), row.names = FALSE)

S <- read.csv(result_path("Seurat_umap_coordinates.csv"))
cat("cells aligned:", identical(as.character(S$cell), rownames(U)), "\n")
cat("drift from the default-parameter embedding:",
    max(abs(unname(U) - as.matrix(S[, c("umap_1", "umap_2")]))), "\n")
message("Wrote Seurat_umap_coordinates_ESFSMatched.csv (", nrow(out),
        ") n.neighbors=", N_NEIGHBORS, " min.dist=", MIN_DIST)

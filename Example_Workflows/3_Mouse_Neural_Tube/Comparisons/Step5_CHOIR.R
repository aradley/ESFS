### Comparators, step 4: CHOIR on the shared starting point.
#
# CHOIR builds a hierarchical clustering tree and then uses permutation tests with random forest
# classifiers to decide which splits are supported by more than noise, pruning the rest. Unlike
# MRtree it does its own clustering, so the fair thing is to put it in the same space: it is
# given the PCA of the ES-GSS matrix the shared kNN graph was built from (reduction), and the
# ES-GSS genes as variable features, which CHOIR requires whenever a reduction is supplied.
#
# Everything else is package default. The number of cores is read from SLURM_CPUS_PER_TASK
# (16 if it is not set).
#
# Output (Outputs/Comparators/): choir_labels.csv, choir_records.rds

suppressMessages({library(Seurat); library(CHOIR); library(Matrix)})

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
N_Cores <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "16"))

Counts <- readMM(result_path("Comparators", "choir_counts.mtx"))
Genes <- read.csv(result_path("Comparators", "choir_genes.csv"), header = FALSE)[[1]]
Cells <- read.csv(result_path("Comparators", "choir_cells.csv"), header = FALSE)[[1]]
VarFeat <- read.csv(result_path("Comparators", "choir_var_features.csv"), header = FALSE)[[1]]
Red <- as.matrix(read.csv(result_path("Comparators", "shared_pca.csv"), row.names = 1))
rownames(Counts) <- Genes; colnames(Counts) <- Cells; rownames(Red) <- Cells

cat(sprintf("CHOIR input: %d genes x %d cells, reduction %d PCs, %d var features, %d cores\n",
            nrow(Counts), ncol(Counts), ncol(Red), length(VarFeat), N_Cores))

### CHOIR expects normalized input; counts stay in the counts layer.
Obj <- CreateSeuratObject(counts = as(Counts, "dgCMatrix"), min.cells = 0, min.features = 0)
Obj <- NormalizeData(Obj, verbose = FALSE)
Obj[["shared"]] <- CreateDimReducObject(embeddings = Red, key = "shared_", assay = "RNA")

t0 <- Sys.time()
Obj <- CHOIR(Obj, reduction = Red, var_features = VarFeat,
             n_cores = N_Cores, random_seed = 1, verbose = TRUE)
cat(sprintf("\nCHOIR took %.1f min on %d cells\n",
            as.numeric(difftime(Sys.time(), t0, units = "mins")), ncol(Obj)))

Meta <- Obj@meta.data
Keep_Cols <- grep("CHOIR", colnames(Meta), value = TRUE)
cat(sprintf("CHOIR columns: %s\n", paste(Keep_Cols, collapse = ", ")))
for (cl in Keep_Cols) cat(sprintf("  %s: %d clusters\n", cl, length(unique(Meta[[cl]]))))
write.csv(Meta[, Keep_Cols, drop = FALSE], out_path("Comparators", "choir_labels.csv"), quote = FALSE)
saveRDS(getRecords(Obj, key = "CHOIR"), out_path("Comparators", "choir_records.rds"))
cat("Done.\n")

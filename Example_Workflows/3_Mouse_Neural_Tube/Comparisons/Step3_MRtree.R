### Comparators, step 2: MRtree on the shared Leiden sweep.
#
# MRtree does not cluster. It takes flat clusterings computed across a resolution sweep and
# reconciles them into a hierarchical tree, resolving the inconsistencies that make a raw
# clustree non-nested. Its input is leiden_sweep.csv, produced by Step1_Shared_Inputs.py from the
# SAME k=50 kNN graph the ES-GSS embedding was built on, so MRtree and ES-FMG reconcile structure
# in the same space.
#
# The level used downstream is chosen by MRtree's own stability analysis rather than by hand:
# stability_plot() gives an AMRI per resolution, and the level taken is the FINEST whose AMRI is
# within TOL of the maximum. stability_plot() defaults to index.name = "ari", so "amri" is
# requested explicitly.
#
# Output (Outputs/Comparators/): mrtree_labels.csv, mrtree_fit.rds, mrtree_fit_stability.csv,
#                                mrtree_chosen_level.txt

suppressMessages({library(mrtree)})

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
TOL <- 0.03

Sweep <- read.csv(result_path("Comparators", "leiden_sweep.csv"), row.names = 1, check.names = FALSE)
Cells <- rownames(Sweep)
Labels <- as.matrix(Sweep)
cat(sprintf("Leiden sweep: %d cells x %d resolutions (k = %s)\n", nrow(Labels), ncol(Labels),
            paste(range(apply(Labels, 2, function(y) length(unique(y)))), collapse = "-")))

t0 <- Sys.time()
### Package defaults throughout: consensus = FALSE, sample.weighted = FALSE, augment.path = FALSE.
Out <- mrtree(Labels, verbose = TRUE, n.cores = 1)
cat(sprintf("mrtree took %.1f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))

Tree <- Out$labelmat.mrtree
rownames(Tree) <- Cells
cat(sprintf("tree levels: %s\n", paste(colnames(Tree), collapse = ", ")))
write.csv(Tree, out_path("Comparators", "mrtree_labels.csv"), quote = FALSE)
saveRDS(Out, out_path("Comparators", "mrtree_fit.rds"))

### stability analysis -> the level the figures will use
Stab <- stability_plot(Out, index.name = "amri")
S <- Stab$df
write.csv(S[, c("resolution", "amri")], out_path("Comparators", "mrtree_fit_stability.csv"),
          row.names = FALSE, quote = FALSE)
Ok <- S[S$amri >= max(S$amri) - TOL, ]
Chosen <- max(Ok$resolution)
cat(sprintf("\nstability: max AMRI %.4f over %d levels\n", max(S$amri), nrow(S)))
for (i in seq_len(nrow(S))) cat(sprintf("  k=%-4s amri=%.4f%s\n", S$resolution[i], S$amri[i],
                                        ifelse(S$amri[i] >= max(S$amri) - TOL, "  <- within TOL", "")))
cat(sprintf("\nCHOSEN LEVEL: K%d  (finest within %.2f of the max AMRI)\n", Chosen, TOL))
writeLines(as.character(Chosen), out_path("Comparators", "mrtree_chosen_level.txt"))
cat("Done.\n")

#' ESFS results kept in a Seurat object
#'
#' `ESFSResults()` returns the list of small results that the ESFS functions keep in the
#' Seurat object. `ESFSMarkers()` returns the table of ES-FMG marker genes.
#'
#' The list can hold: `ranking` (every gene, most variable first), `batch_genes` and
#' `batch_ess`, `top_genes`, `gene_clusters` and `gene_embedding`, `selected_genes`, `ccf`
#' (one row per gene) and `markers`.
#'
#' @param object A Seurat object.
#'
#' @return `ESFSResults()` returns a list. `ESFSMarkers()` returns a data frame with the
#'   columns `gene`, `max_ess` (the ESS of the gene with its cluster combination), `n_cells`
#'   (the number of cells in the combination) and `index` (the position of the gene in the
#'   ESFS data).
#' @examples
#' \dontrun{
#' names(ESFSResults(object))
#' ESFSMarkers(object)
#' }
#' @export
ESFSResults <- function(object) {
  misc <- .esfs_misc(object)
  misc[setdiff(names(misc), c("session", "source", "feature_map"))]
}

#' @rdname ESFSResults
#' @export
ESFSMarkers <- function(object) {
  markers <- .esfs_misc(object)$markers
  if (is.null(markers)) {
    stop("No marker genes yet. Run RunESFMG() first.", call. = FALSE)
  }
  markers
}

#' Rank genes by their ESS with a gene of interest
#'
#' @param object A Seurat object on which [CalcGeneESS()] has been run.
#' @param gene The gene whose ranked list is returned.
#' @param n Number of top-ranked genes to return.
#' @param against Optional gene. Its rank in the full list is printed.
#'
#' @return A data frame with the `n` genes most correlated with `gene` by ESS, and their ESS
#'   and Error Potential (EP).
#' @examples
#' \dontrun{
#' RankGenesByESS(object, "Gene1", n = 10)
#' }
#' @export
RankGenesByESS <- function(object, gene, n = 10, against = NULL) {
  session <- .session(object)
  result <- session$py$ranked_genes(.to_esfs_names(object, gene), n = as.integer(n))
  if (!is.null(against)) {
    all_genes <- as.character(unlist(result$all_genes))
    hit <- match(.to_esfs_names(object, against), all_genes)
    if (is.na(hit)) {
      stop("'", against, "' is not in the ESFS data.", call. = FALSE)
    }
    message(against, " is the number ", as.integer(result$rank)[hit],
            " most ESS-correlated gene with ", gene, " (ESS = ",
            round(as.numeric(result$all_ess)[hit], 4), ", EP = ",
            round(as.numeric(result$all_ep)[hit], 4), ")")
  }
  data.frame(gene = .to_seurat_names(object, as.character(unlist(result$genes))),
             ESS = round(as.numeric(result$ess), 4), EP = round(as.numeric(result$ep), 4),
             stringsAsFactors = FALSE)
}

#' Expression values from the ESFS data
#'
#' Returns values of chosen genes from the ESFS data held in Python.
#'
#' @param object A Seurat object with ESFS data.
#' @param features Genes to return.
#' @param layer `"smoothed"` for the kNN-smoothed expression of [SmoothESFS()], `"expression"`
#'   for the expression matrix that ESFS works on, or `"scaled"` for the values between 0 and
#'   1 of [ScaleESFS()].
#'
#' @return A matrix with one row per gene and one column per cell.
#' @examples
#' \dontrun{
#' smoothed <- GetESFSData(object, c("Gene1", "Gene2"), layer = "smoothed")
#' }
#' @export
GetESFSData <- function(object, features, layer = c("smoothed", "expression", "scaled")) {
  layer <- match.arg(layer)
  session <- .session(object)
  key <- c(smoothed = "Smoothed_Expression", expression = "X", scaled = "Scaled_Counts")[[layer]]
  if (layer == "smoothed" && !isTRUE(.esfs_misc(object)$smoothed)) {
    stop("Run SmoothESFS() first.", call. = FALSE)
  }
  genes <- as.character(unlist(session$py$genes()))
  wanted <- .to_esfs_names(object, features)
  if (!all(wanted %in% genes)) {
    stop("Not in the ESFS data: ", paste(utils::head(features[!wanted %in% genes], 10), collapse = ", "),
         call. = FALSE)
  }
  values <- session$py$expression(as.list(wanted), layer = key)
  values <- t(matrix(as.numeric(values), nrow = ncol(object)))
  dimnames(values) <- list(features, colnames(object))
  values
}

#' Cells of a gene's cluster combination
#'
#' Returns, for each gene, which cells belong to the combination of clusters that ES-CCF found
#' for it.
#'
#' @param object A Seurat object on which [RunESCCF()] has been run.
#' @param features Genes to return.
#'
#' @return A logical matrix with one row per gene and one column per cell.
#' @examples
#' \dontrun{
#' in_combination <- ESCCFCells(object, "Gene1")
#' sum(in_combination)
#' }
#' @export
ESCCFCells <- function(object, features) {
  session <- .session(object)
  if (is.null(.esfs_misc(object)$ccf)) {
    stop("Run RunESCCF() first.", call. = FALSE)
  }
  values <- session$py$cluster_combination(as.list(.to_esfs_names(object, features)),
                                           label = .esfs_misc(object)$ccf_label)
  values <- t(matrix(as.numeric(values) > 0, nrow = ncol(object)))
  dimnames(values) <- list(features, colnames(object))
  values
}

#' Score cells for a gene list
#'
#' Scores each cell for a list of genes with Scanpy's `score_genes()`, on the values of the
#' ESFS data, and writes the score to the cell metadata.
#'
#' @param object A Seurat object with ESFS data.
#' @param features The gene list.
#' @param name Name of the cell metadata column for the score.
#' @param layer `"scaled"` for the values between 0 and 1 of [ScaleESFS()], or `"expression"`
#'   for the expression matrix that ESFS works on.
#' @param n_bins Number of expression bins used to choose the control genes.
#' @param seed Seed of the choice of control genes.
#'
#' @return The Seurat object with the score in its cell metadata.
#' @examples
#' \dontrun{
#' object <- ScoreGenesESFS(object, features = c("Gene1", "Gene2", "Gene3"), name = "Program")
#' }
#' @export
ScoreGenesESFS <- function(object, features, name, layer = c("scaled", "expression"),
                           n_bins = 100, seed = 0) {
  layer <- match.arg(layer)
  session <- .session(object)
  key <- if (layer == "scaled") "Scaled_Counts" else NULL
  score <- session$py$score_genes(as.list(.to_esfs_names(object, features)), name = name,
                                  layer = key, n_bins = as.integer(n_bins),
                                  random_state = as.integer(seed))
  meta <- data.frame(as.numeric(score), row.names = colnames(object))
  colnames(meta) <- name
  SeuratObject::AddMetaData(object, metadata = meta)
}

# The ESFS data of a Seurat object live in Python, in an AnnData object. The Seurat object
# holds an id that points to them, and the small results.

.new_session_id <- function() {
  paste0("esfs_", format(Sys.time(), "%Y%m%d%H%M%S"), "_", paste(sample(letters, 6), collapse = ""))
}

.register_session <- function(object, py, assay) {
  id <- .new_session_id()
  assign(id, list(py = py, cells = colnames(object), assay = assay), envir = .state$sessions)
  .update_esfs_misc(object, session = id, assay = assay)
}

.find_session <- function(object) {
  id <- .esfs_misc(object)$session
  if (is.null(id) || !exists(id, envir = .state$sessions, inherits = FALSE)) {
    return(NULL)
  }
  session <- get(id, envir = .state$sessions, inherits = FALSE)
  if (reticulate::py_is_null_xptr(session$py)) {
    return(NULL)
  }
  session
}

# The session of a Seurat object. Stops with an explanation when there is none or when the
# cells of the Seurat object have changed since it was created.
.session <- function(object) {
  session <- .find_session(object)
  if (is.null(session)) {
    stop("This Seurat object has no ESFS data in the current R session.\n",
         "Start with RankVariableGenes() or ScaleESFS(), or read data saved by SaveESFS() ",
         "with LoadESFS().", call. = FALSE)
  }
  if (!identical(session$cells, colnames(object))) {
    stop("The cells of this Seurat object no longer match its ESFS data: the object was ",
         "subset or reordered after the ESFS data were created.\n",
         "Use the object as it was, or call ResetESFS() and start the ESFS workflow again.",
         call. = FALSE)
  }
  session
}

# The session of a Seurat object, created from its counts when there is none yet.
.ensure_session <- function(object, assay = NULL, layer = "counts", verbose = TRUE) {
  if (!is.null(.find_session(object))) {
    .session(object)
    return(object)
  }
  bridge <- .bridge()
  assay <- assay %||% SeuratObject::DefaultAssay(object)
  counts <- .get_matrix(object, assay, layer)
  source <- .esfs_misc(object)$source
  format <- source$format %||% "csr"
  dtype <- source$dtype %||% "float32"
  if (!format %in% c("csr", "csc", "dense")) format <- "csr"
  .say("Copying the '", layer, "' matrix of assay '", assay, "' to Python (", ncol(counts),
       " cells, ", nrow(counts), " genes)", verbose = verbose)
  # Arrays that came from the obsm of an .h5ad file go back under their own names.
  obsm <- list()
  for (key in intersect(source$obsm, names(object))) {
    obsm[[key]] <- unname(SeuratObject::Embeddings(object, reduction = key))
  }
  py <- bridge$Session$from_counts(
    counts,
    as.list(colnames(counts)),
    as.list(.to_esfs_names(object, rownames(counts))),
    .frame_to_columns(object[[]]),
    format, dtype, obsm)
  .register_session(object, py, assay)
}

#' Remove the ESFS data of a Seurat object
#'
#' Removes the Python data and the ESFS results of a Seurat object, which frees the memory
#' they use. Reductions, variable features and cell metadata already written to the object
#' are kept.
#'
#' @param object A Seurat object.
#'
#' @return The Seurat object without ESFS data.
#' @examples
#' \dontrun{
#' object <- ResetESFS(object)
#' }
#' @export
ResetESFS <- function(object) {
  misc <- .esfs_misc(object)
  id <- misc$session
  if (!is.null(id) && exists(id, envir = .state$sessions, inherits = FALSE)) {
    rm(list = id, envir = .state$sessions)
  }
  .set_esfs_misc(object, misc[intersect(names(misc), c("source", "feature_map"))])
}

#' The AnnData object behind a Seurat object
#'
#' Returns the Python AnnData object that holds the ESFS data of a Seurat object: the
#' normalised counts, the scaled counts, the ES matrices and the kNN-smoothed expression. It
#' is a reference, not a copy, and can be used with `reticulate`.
#'
#' @param object A Seurat object with ESFS data.
#'
#' @return A Python object of class `anndata.AnnData`.
#' @examples
#' \dontrun{
#' adata <- ESFSAnnData(object)
#' adata$shape
#' }
#' @export
ESFSAnnData <- function(object) {
  .session(object)$py$adata
}

#' Save and load the ESFS data
#'
#' `SaveESFS()` writes the ESFS data and results of a Seurat object to a folder, under the
#' file names of the Python workflows: `ES_adata.h5ad` (the AnnData object with every ES
#' matrix) and one `.npy` file for each result, such as `ES_GSS_Genes.npy`,
#' `ES_UMAP_Embedding.npy`, `Overclustering_Labels.npy` and `ES_FMG_Marker_Genes.npy`.
#' `LoadESFS()` reads them back, so that an analysis can be continued in a new R session.
#'
#' The Seurat object itself is saved separately, with `saveRDS()`.
#'
#' @param object A Seurat object.
#' @param dir Folder to write to or read from.
#' @param adata Also write `ES_adata.h5ad`. It holds genes by genes matrices and can be
#'   several gigabytes.
#' @param meta.data Copy the cell metadata of the Seurat object into the AnnData object
#'   before saving.
#' @param compression Compression of the `.h5ad` file.
#' @param verbose Print progress.
#'
#' @return `SaveESFS()` returns the names of the files written, invisibly. `LoadESFS()`
#'   returns the Seurat object, connected to the loaded data.
#' @examples
#' \dontrun{
#' SaveESFS(object, "Outputs_R")
#' saveRDS(object, "Outputs_R/ES_Seurat_Object.rds")
#'
#' object <- readRDS("Outputs_R/ES_Seurat_Object.rds")
#' object <- LoadESFS(object, "Outputs_R")
#' }
#' @export
SaveESFS <- function(object, dir, adata = TRUE, meta.data = TRUE, compression = "gzip",
                     verbose = TRUE) {
  session <- .session(object)
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  if (meta.data) {
    session$py$set_obs(.frame_to_columns(object[[]]))
  }
  written <- session$py$save(normalizePath(dir), adata = adata, compression = compression)
  written <- as.character(unlist(written))
  .say("Wrote ", length(written), " files to ", dir, verbose = verbose)
  invisible(written)
}

#' @rdname SaveESFS
#' @export
LoadESFS <- function(object, dir, verbose = TRUE) {
  file <- file.path(dir, "ES_adata.h5ad")
  if (!file.exists(file)) {
    stop("No ES_adata.h5ad in ", dir, call. = FALSE)
  }
  bridge <- .bridge()
  py <- bridge$Session$from_h5ad(normalizePath(file))
  cells <- as.character(unlist(py$cells()))
  if (!identical(cells, colnames(object))) {
    stop("The cells of ", file, " are not the cells of this Seurat object.", call. = FALSE)
  }
  py$load_results(normalizePath(dir))
  object <- .register_session(object, py, .esfs_misc(object)$assay %||% SeuratObject::DefaultAssay(object))
  .say("Loaded ESFS data: ", length(cells), " cells, ", length(py$genes()), " genes",
       verbose = verbose)
  object
}

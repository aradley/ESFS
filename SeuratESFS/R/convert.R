# ---------------------------------------------------------------------------------------------
# The ESFS record kept in the Seurat object
# ---------------------------------------------------------------------------------------------

.esfs_misc <- function(object) {
  value <- SeuratObject::Misc(object, slot = "ESFS")
  if (is.null(value)) list() else value
}

.set_esfs_misc <- function(object, value) {
  suppressWarnings(SeuratObject::Misc(object, slot = "ESFS") <- value)
  object
}

.update_esfs_misc <- function(object, ...) {
  value <- .esfs_misc(object)
  new <- list(...)
  for (name in names(new)) value[name] <- list(new[[name]])
  .set_esfs_misc(object, value)
}

# Seurat may rename features (underscores become dashes). `feature_map` holds the names that
# differ, as c(<name in the Seurat object> = <name in the ESFS data>).
.to_esfs_names <- function(object, features) {
  map <- .esfs_misc(object)$feature_map
  if (is.null(features) || !length(map)) {
    return(features)
  }
  hit <- match(features, names(map))
  features[!is.na(hit)] <- unname(map[hit[!is.na(hit)]])
  features
}

.to_seurat_names <- function(object, features) {
  map <- .esfs_misc(object)$feature_map
  if (is.null(features) || !length(map)) {
    return(features)
  }
  hit <- match(features, unname(map))
  features[!is.na(hit)] <- names(map)[hit[!is.na(hit)]]
  features
}

# ---------------------------------------------------------------------------------------------
# Reading the expression matrix of a Seurat object, with SeuratObject 4 or 5
# ---------------------------------------------------------------------------------------------

.seurat_v5 <- function() utils::packageVersion("SeuratObject") >= "5.0.0"

.get_matrix <- function(object, assay = NULL, layer = "counts") {
  assay <- assay %||% SeuratObject::DefaultAssay(object)
  if (!assay %in% names(object)) {
    stop("The Seurat object has no assay named '", assay, "'.", call. = FALSE)
  }
  assay_object <- object[[assay]]
  if (.seurat_v5()) {
    # These functions exist from SeuratObject 5.0.0, so they are looked up when needed.
    layers <- getExportedValue("SeuratObject", "Layers")
    layer_data <- getExportedValue("SeuratObject", "LayerData")
    found <- suppressWarnings(layers(assay_object, search = layer))
    if (!length(found)) {
      stop("Assay '", assay, "' has no layer named '", layer, "'.", call. = FALSE)
    }
    if (length(found) > 1) {
      # The layer is split, for example by sample. Join it in a copy of the assay.
      join_layers <- getExportedValue("SeuratObject", "JoinLayers")
      assay_object <- join_layers(assay_object, layers = layer)
    }
    mat <- layer_data(assay_object, layer = layer)
  } else {
    mat <- SeuratObject::GetAssayData(assay_object, slot = layer)
  }
  if (!length(mat) || any(dim(mat) == 0)) {
    stop("The '", layer, "' matrix of assay '", assay, "' is empty.", call. = FALSE)
  }
  if (!inherits(mat, "dgCMatrix")) {
    if (is.matrix(mat)) {
      mat <- Matrix::Matrix(mat, sparse = TRUE)
    }
    mat <- methods::as(methods::as(methods::as(mat, "dMatrix"), "generalMatrix"), "CsparseMatrix")
  }
  cells <- colnames(object)
  if (!identical(colnames(mat), cells)) {
    if (!all(cells %in% colnames(mat))) {
      stop("Assay '", assay, "' does not hold every cell of the Seurat object.", call. = FALSE)
    }
    mat <- mat[, cells, drop = FALSE]
  }
  mat
}

# ---------------------------------------------------------------------------------------------
# Tables are passed to and from Python as plain columns
# ---------------------------------------------------------------------------------------------

.frame_to_columns <- function(frame) {
  columns <- list()
  for (name in colnames(frame)) {
    value <- frame[[name]]
    if (is.factor(value)) {
      codes <- as.integer(value)
      codes[is.na(codes)] <- 0L
      columns[[name]] <- list(kind = "factor", codes = as.list(codes),
                              levels = as.list(levels(value)))
    } else if (is.logical(value)) {
      columns[[name]] <- list(kind = "logical", values = as.list(value))
    } else if (is.integer(value) && !anyNA(value)) {
      columns[[name]] <- list(kind = "integer", values = as.list(value))
    } else if (is.numeric(value)) {
      columns[[name]] <- list(kind = "numeric", values = as.list(as.numeric(value)))
    } else if (is.character(value)) {
      columns[[name]] <- list(kind = "character", values = as.list(value))
    }
  }
  columns
}

.columns_to_frame <- function(columns, row_names) {
  frame <- data.frame(row.names = row_names, stringsAsFactors = FALSE)
  for (name in names(columns)) {
    column <- columns[[name]]
    kind <- column$kind
    value <- if (kind == "factor") {
      codes <- as.integer(unlist(column$codes))
      codes[codes < 1L] <- NA_integer_
      lev <- as.character(unlist(column$levels))
      factor(lev[codes], levels = lev)
    } else if (kind == "logical") {
      as.logical(unlist(column$values))
    } else if (kind == "numeric") {
      as.numeric(unlist(column$values))
    } else {
      vapply(column$values, function(x) if (is.null(x)) NA_character_ else as.character(x), "")
    }
    if (length(value) == length(row_names)) frame[[name]] <- value
  }
  frame
}

# ---------------------------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------------------------

#' Read an .h5ad file into a Seurat object
#'
#' Reads an AnnData `.h5ad` file through Python and builds a Seurat object from it. No R
#' package for HDF5 or AnnData files is needed.
#'
#' The expression matrix becomes the `counts` of the assay, the cell annotations (`obs`)
#' become cell metadata, and every numeric array of `obsm` becomes a reduction. Seurat does
#' not allow underscores in feature names and replaces them with dashes. The original names
#' are remembered, and ESFS results are reported with the names used in the Seurat object.
#'
#' @param file Path of the `.h5ad` file.
#' @param assay Name of the assay to create.
#' @param layer Name of a layer of the file to read instead of its main matrix `X`.
#' @param project Project name of the Seurat object.
#' @param make.unique Make duplicated cell and gene names unique, as AnnData does.
#' @param verbose Print a summary of what was read.
#'
#' @return A Seurat object.
#' @examples
#' \dontrun{
#' object <- H5ADToSeurat("Data/Counts.h5ad")
#' }
#' @export
H5ADToSeurat <- function(file, assay = "RNA", layer = NULL, project = "ESFS",
                         make.unique = TRUE, verbose = TRUE) {
  if (!file.exists(file)) {
    stop("File not found: ", file, call. = FALSE)
  }
  bridge <- .bridge()
  parts <- bridge$read_h5ad(normalizePath(file), layer = layer, make_unique = make.unique)
  counts <- parts$counts
  cells <- as.character(unlist(parts$cells))
  genes <- as.character(unlist(parts$genes))
  dimnames(counts) <- list(genes, cells)
  meta <- .columns_to_frame(parts$obs, cells)
  object <- suppressWarnings(SeuratObject::CreateSeuratObject(
    counts = counts, assay = assay, project = project,
    meta.data = if (ncol(meta)) meta else NULL))
  if (ncol(object) != length(cells) || nrow(object) != length(genes)) {
    stop("The Seurat object does not hold every cell and gene of the file.", call. = FALSE)
  }
  seurat_genes <- rownames(object)
  changed <- seurat_genes != genes
  feature_map <- stats::setNames(genes[changed], seurat_genes[changed])
  for (key in names(parts$obsm)) {
    emb <- parts$obsm[[key]]
    if (!is.matrix(emb) || nrow(emb) != length(cells) || ncol(emb) < 1) next
    red_key <- paste0(gsub("[^A-Za-z0-9]", "", key), "_")
    dimnames(emb) <- list(cells, paste0(red_key, seq_len(ncol(emb))))
    object[[key]] <- suppressWarnings(SeuratObject::CreateDimReducObject(
      embeddings = emb, key = red_key, assay = assay))
  }
  object <- .update_esfs_misc(object,
                              source = list(format = parts$format, dtype = parts$dtype,
                                            obsm = names(parts$obsm)),
                              feature_map = feature_map)
  .say("Read ", length(cells), " cells and ", length(genes), " genes",
       if (length(parts$obsm)) paste0("; reductions: ", paste(names(parts$obsm), collapse = ", ")),
       if (any(changed)) paste0("; ", sum(changed), " gene names changed by Seurat"),
       verbose = verbose)
  object
}

#' Read a NumPy .npy file
#'
#' @param file Path of the `.npy` file.
#'
#' @return A vector, matrix or array. Text arrays are returned as character vectors.
#' @examples
#' \dontrun{
#' scores <- ReadNPY("Data/Scores.npy")
#' }
#' @export
ReadNPY <- function(file) {
  if (!file.exists(file)) {
    stop("File not found: ", file, call. = FALSE)
  }
  value <- .bridge()$read_npy(normalizePath(file))
  if (is.list(value)) value <- unlist(value)
  if (is.array(value) && length(dim(value)) == 1) value <- as.vector(value)
  value
}

#' A small simulated data set
#'
#' Simulates counts for cells of several groups from two batches. Each group has its own
#' marker genes and each batch has a few batch-specific genes. The object is small enough to
#' run the whole ESFS workflow in about a minute.
#'
#' @param n_cells,n_genes Size of the data set.
#' @param n_groups Number of cell groups.
#' @param seed Seed of the simulation.
#'
#' @return A Seurat object with the cell metadata columns `group` and `batch`.
#' @examples
#' object <- ESFSExampleData()
#' object
#' @export
ESFSExampleData <- function(n_cells = 400, n_genes = 300, n_groups = 4, seed = 1) {
  if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
    old_seed <- get(".Random.seed", envir = globalenv(), inherits = FALSE)
    on.exit(assign(".Random.seed", old_seed, envir = globalenv()), add = TRUE)
  }
  set.seed(seed)
  group <- rep(seq_len(n_groups), length.out = n_cells)
  batch <- sample(c("A", "B"), n_cells, replace = TRUE)
  rate <- matrix(stats::runif(n_genes, 0.3, 1.5), n_genes, n_cells)
  n_marker <- floor(n_genes / (2 * n_groups))
  for (g in seq_len(n_groups)) {
    rows <- (g - 1) * n_marker + seq_len(n_marker)
    rate[rows, group == g] <- rate[rows, group == g] + 6
  }
  batch_rows <- n_genes - seq_len(10) + 1
  rate[batch_rows, batch == "A"] <- rate[batch_rows, batch == "A"] + 4
  depth <- stats::runif(n_cells, 0.7, 1.3)
  counts <- matrix(stats::rpois(n_genes * n_cells, t(t(rate) * depth)), n_genes, n_cells)
  dimnames(counts) <- list(paste0("Gene", seq_len(n_genes)), paste0("Cell", seq_len(n_cells)))
  meta <- data.frame(group = factor(paste0("Group", group)), batch = factor(batch),
                     row.names = colnames(counts))
  suppressWarnings(SeuratObject::CreateSeuratObject(
    counts = methods::as(counts, "CsparseMatrix"), meta.data = meta, project = "ESFSExample"))
}

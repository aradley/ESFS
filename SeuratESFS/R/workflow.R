#' Rank genes by variability
#'
#' Ranks every gene of the counts matrix by variability and keeps the full ranking. This is
#' the first step of the ESFS workflow.
#'
#' With `method = "scanpy"` the ranking is calculated by Scanpy's `highly_variable_genes()`,
#' which is what the Python workflows of ESFS use. With `method = "seurat"` it is calculated
#' by `Seurat::FindVariableFeatures()` (`selection.method = "vst"`). The two give similar but
#' not identical rankings.
#'
#' @param object A Seurat object holding counts.
#' @param method `"scanpy"` or `"seurat"`.
#' @param flavor For `method = "scanpy"`: `"seurat_v3"` ranks on the counts, `"seurat"` and
#'   `"cell_ranger"` rank on log-normalised counts.
#' @param n_top_genes Passed to Scanpy or Seurat as the number of variable genes. Every gene
#'   is ranked whatever its value.
#' @param assay Assay to use. The default assay if `NULL`.
#' @param layer Layer holding the counts.
#' @param verbose Print progress.
#'
#' @return The Seurat object. The ranking is returned by `ESFSResults(object)$ranking`, most
#'   variable gene first.
#' @examples
#' \dontrun{
#' object <- ESFSExampleData()
#' object <- RankVariableGenes(object)
#' head(ESFSResults(object)$ranking)
#' }
#' @export
RankVariableGenes <- function(object, method = c("scanpy", "seurat"), flavor = "seurat_v3",
                              n_top_genes = 4000, assay = NULL, layer = "counts",
                              verbose = .verbose()) {
  method <- match.arg(method)
  object <- .ensure_session(object, assay, layer, verbose)
  session <- .session(object)
  if (method == "scanpy") {
    ranked <- .quietly(session$py$rank_variable_genes(flavor = flavor,
                                                      n_top_genes = as.integer(n_top_genes)),
                       verbose)
    ranked <- as.character(unlist(ranked))
  } else {
    if (!requireNamespace("Seurat", quietly = TRUE)) {
      stop("method = \"seurat\" needs the Seurat package. Install it, or use method = \"scanpy\".",
           call. = FALSE)
    }
    assay <- assay %||% SeuratObject::DefaultAssay(object)
    tmp <- Seurat::FindVariableFeatures(object, assay = assay, selection.method = "vst",
                                        nfeatures = n_top_genes, verbose = FALSE)
    info <- SeuratObject::HVFInfo(tmp, assay = assay)
    column <- grep("variance.standardized", colnames(info), value = TRUE)[1]
    score <- info[[column]]
    score[is.na(score)] <- -Inf
    ranked <- .to_esfs_names(object, rownames(info)[order(-score)])
    session$py$set_ranking(as.list(ranked))
  }
  .say(length(ranked), " genes ranked by ", if (method == "scanpy") flavor else "Seurat vst",
       verbose = verbose)
  .update_esfs_misc(object, ranking = .to_seurat_names(object, ranked))
}

#' Depth normalise and scale the counts
#'
#' Normalises each cell to the same total with Scanpy's `normalize_total()`, then divides
#' each gene by its standard deviation without centring it, with Scanpy's `scale()`. The
#' result replaces the expression matrix of the ESFS data. The Seurat object is not changed.
#'
#' This step is optional. Rank the genes with [RankVariableGenes()] first, because the
#' ranking is calculated on the counts.
#'
#' @param object A Seurat object.
#' @param target_sum Total of each cell after normalisation.
#' @param exclude_highly_expressed Leave very highly expressed genes out of each cell's total.
#' @param scale Divide each gene by its standard deviation.
#' @param scale_max Largest value kept after scaling.
#' @inheritParams RankVariableGenes
#'
#' @return The Seurat object.
#' @examples
#' \dontrun{
#' object <- NormalizeESFS(object)
#' }
#' @export
NormalizeESFS <- function(object, target_sum = 1e4, exclude_highly_expressed = TRUE,
                          scale = TRUE, scale_max = 10, assay = NULL, layer = "counts",
                          verbose = .verbose()) {
  object <- .ensure_session(object, assay, layer, verbose)
  session <- .session(object)
  .quietly(session$py$normalise(target_sum = target_sum,
                                exclude_highly_expressed = exclude_highly_expressed,
                                scale = scale, max_value = scale_max), verbose)
  .update_esfs_misc(object, normalised = TRUE)
}

#' Scale each gene to between 0 and 1
#'
#' Clips each gene at a percentile of its expression and divides it by its maximum, with
#' `esfs.create_scaled_matrix()`. The Entropy Sort Score (ESS) calculations need values
#' between 0 and 1. Genes detected in `min_cells` cells or fewer are removed from the ESFS
#' data.
#'
#' @param object A Seurat object.
#' @param clip_percentile Percentile of each gene above which values are clipped.
#' @param log_scale Log-transform the expression before scaling.
#' @param min_cells Genes detected in this number of cells or fewer are removed.
#' @inheritParams RankVariableGenes
#'
#' @return The Seurat object.
#' @examples
#' \dontrun{
#' object <- ScaleESFS(object)
#' }
#' @export
ScaleESFS <- function(object, clip_percentile = 97.5, log_scale = FALSE, min_cells = 50,
                      assay = NULL, layer = "counts", verbose = .verbose()) {
  object <- .ensure_session(object, assay, layer, verbose)
  session <- .session(object)
  genes <- .quietly(session$py$scale01(clip_percentile = clip_percentile, log_scale = log_scale,
                                       min_cells = min_cells), verbose)
  .say(length(genes), " genes kept in the ESFS data", verbose = verbose)
  .update_esfs_misc(object, n_genes = length(genes))
}

#' ES batch gene filtering
#'
#' Calculates the ESS between every gene and every label of a cell metadata column, such as
#' the dataset or sample of each cell. Genes whose ESS with any label exceeds `threshold` are
#' batch genes. They are removed from the gene ranking by [FindGeneClusters()].
#'
#' Calling the function again with another `threshold` reuses the ESS values already
#' calculated for the same `batch` column.
#'
#' @param object A Seurat object.
#' @param batch Name of the cell metadata column holding the dataset or sample labels.
#' @param threshold ESS above which a gene is a batch gene.
#' @param cores Number of CPU cores. `-1` uses all but one.
#' @param key Name under which the ES matrices are stored in the AnnData object.
#' @param save_matrices ES matrices to keep: `"ESSs"`, `"EPs"`, `"SGs"`, `"SWs"`.
#' @param verbose Print progress.
#'
#' @return The Seurat object. `ESFSResults(object)$batch_genes` holds the batch genes and
#'   `ESFSResults(object)$batch_ess` the largest ESS of each gene with any label.
#' @examples
#' \dontrun{
#' object <- FindBatchGenes(object, batch = "batch", threshold = 0.01)
#' }
#' @export
FindBatchGenes <- function(object, batch, threshold = 0.01, cores = -1,
                           key = "Dataset_Secondary_Features", save_matrices = "ESSs",
                           verbose = .verbose()) {
  session <- .session(object)
  if (!batch %in% colnames(object[[]])) {
    stop("'", batch, "' is not a cell metadata column of the Seurat object.", call. = FALSE)
  }
  misc <- .esfs_misc(object)
  if (!identical(misc$batch_column, batch) || !identical(misc$batch_key, key)) {
    session$py$set_obs(.frame_to_columns(object[[]][, batch, drop = FALSE]))
    ess <- .quietly(session$py$batch_ess(batch, key = key,
                                         save_matrices = as.list(save_matrices),
                                         use_cores = as.integer(cores)), verbose)
    genes <- .to_seurat_names(object, as.character(unlist(session$py$genes())))
    object <- .update_esfs_misc(object, batch_column = batch, batch_key = key,
                                batch_ess = stats::setNames(as.numeric(ess), genes))
  }
  found <- as.character(unlist(session$py$batch_genes(key = key, threshold = threshold)))
  .say(length(found), " batch genes with an ESS above ", threshold, verbose = verbose)
  .update_esfs_misc(object, batch_genes = .to_seurat_names(object, found),
                    batch_threshold = threshold)
}

#' Calculate the ESS between every pair of genes
#'
#' Calculates the Entropy Sort Score (ESS) and Error Potential (EP) between every pair of
#' genes. This is the slowest step of the workflow. The two genes by genes matrices stay in
#' Python.
#'
#' @param object A Seurat object.
#' @param cores Number of CPU cores. `-1` uses all but one.
#' @param verbose Print progress.
#'
#' @return The Seurat object.
#' @examples
#' \dontrun{
#' object <- CalcGeneESS(object)
#' }
#' @export
CalcGeneESS <- function(object, cores = -1, verbose = .verbose()) {
  session <- .session(object)
  .quietly(session$py$gene_ess(use_cores = as.integer(cores)), verbose)
  .update_esfs_misc(object, gene_ess = TRUE)
}

#' ES gene set selection: cluster the top-ranked genes
#'
#' Takes the `n_top` top-ranked genes, after removing the batch genes, embeds them by their
#' pairwise ESS with UMAP and splits them into gene clusters.
#'
#' @param object A Seurat object on which [CalcGeneESS()] has been run.
#' @param n_top Number of top-ranked genes to carry forward.
#' @param clustering The number of k-means clusters, `"hdbscan"`, or `NULL` for no clustering.
#' @param exclude Genes to remove from the ranking. By default the batch genes found by
#'   [FindBatchGenes()], if it was run.
#' @param label_genes Genes to mark on the figure written to `plot_file`.
#' @param plot_file Path of an image file for the figure drawn by `esfs`. Not written if
#'   `NULL`. [GeneClusterPlot()] draws the same embedding in R.
#' @param ... Further arguments of `esfs.plot_top_ranked_genes_UMAP()`, such as
#'   `hdbscan_min_cluster_size`.
#' @param verbose Print progress.
#'
#' @return The Seurat object. `ESFSResults(object)` holds `top_genes`, `gene_clusters` (the
#'   gene cluster of each top gene, numbered from 0) and `gene_embedding`.
#' @examples
#' \dontrun{
#' object <- FindGeneClusters(object, n_top = 200, clustering = 3)
#' table(ESFSResults(object)$gene_clusters)
#' }
#' @export
FindGeneClusters <- function(object, n_top, clustering = NULL, exclude = NULL,
                             label_genes = NULL, plot_file = NULL, ..., verbose = .verbose()) {
  session <- .session(object)
  misc <- .esfs_misc(object)
  if (!isTRUE(misc$gene_ess)) {
    stop("Run CalcGeneESS() first.", call. = FALSE)
  }
  if (is.null(misc$ranking)) {
    stop("Run RankVariableGenes() first.", call. = FALSE)
  }
  exclude <- exclude %||% misc$batch_genes
  ranked <- session$py$set_rank(exclude = as.list(.to_esfs_names(object, exclude)))
  .say(ranked, " genes ranked, after excluding ", length(exclude), " genes", verbose = verbose)
  if (ranked < n_top) {
    stop("Only ", ranked, " genes are ranked, fewer than n_top = ", n_top, ".", call. = FALSE)
  }
  if (is.numeric(clustering)) clustering <- as.integer(clustering)
  if (!is.null(plot_file)) {
    dir.create(dirname(plot_file), recursive = TRUE, showWarnings = FALSE)
    plot_file <- file.path(normalizePath(dirname(plot_file)), basename(plot_file))
  }
  result <- .quietly(session$py$gene_clusters(
    as.integer(n_top), clustering = clustering,
    known_genes = as.list(.to_esfs_names(object, label_genes)),
    plot_file = plot_file, ...), verbose)
  genes <- .to_seurat_names(object, as.character(unlist(result$genes)))
  embedding <- result$embedding
  dimnames(embedding) <- list(genes, c("UMAP_1", "UMAP_2"))
  .update_esfs_misc(object, n_top = n_top, top_genes = genes,
                    gene_clusters = stats::setNames(as.integer(result$labels), genes),
                    gene_embedding = embedding)
}

.add_reduction <- function(object, embedding, name, key) {
  dimnames(embedding) <- list(colnames(object), paste0(key, seq_len(ncol(embedding))))
  assay <- .esfs_misc(object)$assay %||% SeuratObject::DefaultAssay(object)
  object[[name]] <- suppressWarnings(SeuratObject::CreateDimReducObject(
    embeddings = embedding, key = key, assay = assay))
  object
}

#' Cell embeddings from gene clusters
#'
#' `RunGeneClusterUMAPs()` builds one cell embedding from each gene cluster, so that the gene
#' clusters can be compared. `SelectGeneClusters()` keeps the chosen gene clusters: their
#' genes become the variable features of the Seurat object, and the cell embedding built from
#' them is stored as a reduction.
#'
#' The embeddings are UMAPs with correlation distance on the expression of the genes, without
#' PCA.
#'
#' @param object A Seurat object on which [FindGeneClusters()] has been run.
#' @param clusters Gene clusters to keep, numbered from 0 as in
#'   `ESFSResults(object)$gene_clusters`. All of them if `NULL`.
#' @param n_neighbors,min_dist UMAP parameters.
#' @param log_transformed Log-transform the expression before calculating distances.
#' @param seed Seed of the UMAP. The layout differs between runs if `NULL`.
#' @param reduction.prefix Reductions are named with this prefix followed by the gene cluster.
#' @param reduction.name Name of the reduction.
#' @param verbose Print progress.
#'
#' @return The Seurat object with the new reductions.
#' @examples
#' \dontrun{
#' object <- RunGeneClusterUMAPs(object)
#' object <- SelectGeneClusters(object, clusters = c(0, 2))
#' SeuratObject::VariableFeatures(object)
#' }
#' @export
RunGeneClusterUMAPs <- function(object, n_neighbors = 50, min_dist = 0.1,
                                log_transformed = TRUE, seed = NULL,
                                reduction.prefix = "esfs.gc", verbose = .verbose()) {
  session <- .session(object)
  if (is.null(.esfs_misc(object)$gene_clusters)) {
    stop("Run FindGeneClusters() first.", call. = FALSE)
  }
  result <- .quietly(session$py$cell_umaps(
    n_neighbors = as.integer(n_neighbors), min_dist = min_dist,
    log_transformed = log_transformed, random_state = .as_int(seed)), verbose)
  for (item in result) {
    label <- gsub("[^A-Za-z0-9]", "", item$label)
    object <- .add_reduction(object, item$embedding, paste0(reduction.prefix, label),
                             paste0("ESGC", label, "_"))
  }
  object
}

#' @rdname RunGeneClusterUMAPs
#' @export
SelectGeneClusters <- function(object, clusters = NULL, n_neighbors = 50, min_dist = 0.1,
                               log_transformed = TRUE, seed = NULL,
                               reduction.name = "esfs.umap", verbose = .verbose()) {
  session <- .session(object)
  available <- .esfs_misc(object)$gene_clusters
  if (is.null(available)) {
    stop("Run FindGeneClusters() first.", call. = FALSE)
  }
  clusters <- clusters %||% sort(unique(available))
  result <- .quietly(session$py$cell_umaps(
    n_neighbors = as.integer(n_neighbors), min_dist = min_dist,
    log_transformed = log_transformed, clusters = as.list(as.integer(clusters)),
    random_state = .as_int(seed), keep = TRUE), verbose)
  if (!length(result)) {
    stop("The chosen gene clusters hold no genes.", call. = FALSE)
  }
  genes <- .to_seurat_names(object, as.character(unlist(result[[1]]$genes)))
  object <- .add_reduction(object, result[[1]]$embedding, reduction.name, "ESUMAP_")
  SeuratObject::VariableFeatures(object) <- genes
  .say(length(genes), " genes selected", verbose = verbose)
  .update_esfs_misc(object, selected_genes = genes, selected_clusters = as.integer(clusters))
}

.selected_genes <- function(object, features = NULL) {
  features <- features %||% .esfs_misc(object)$selected_genes
  if (is.null(features)) {
    features <- SeuratObject::VariableFeatures(object)
  }
  if (!length(features)) {
    stop("No genes selected. Run SelectGeneClusters(), or give the genes as `features`.",
         call. = FALSE)
  }
  features
}

#' Cell embedding of the selected genes, kept for projection
#'
#' `RunESFSUMAP()` fits a UMAP with correlation distance on the expression of the selected
#' genes and keeps the fitted model. `ProjectESFSUMAP()` places the cells of another Seurat
#' object on that embedding. Genes absent from the other object are set to zero.
#'
#' @param object A Seurat object with ESFS data.
#' @param features Genes to use. By default the genes kept by [SelectGeneClusters()].
#' @param n_neighbors,min_dist UMAP parameters.
#' @param log_transformed Log-transform the expression before calculating distances.
#' @param seed Seed of the UMAP. A seed is needed for a repeatable embedding.
#' @param reduction.name Name of the reduction.
#' @param query A Seurat object whose cells are projected.
#' @param assay,layer Assay and layer of `query` holding its counts.
#' @param verbose Print progress.
#'
#' @return `RunESFSUMAP()` returns `object` with the reduction. `ProjectESFSUMAP()` returns
#'   `query` with the projected coordinates as a reduction of the same name.
#' @examples
#' \dontrun{
#' object <- RunESFSUMAP(object, seed = 1)
#' query <- ProjectESFSUMAP(object, query)
#' }
#' @export
RunESFSUMAP <- function(object, features = NULL, n_neighbors = 50, min_dist = 0.1,
                        log_transformed = TRUE, seed = NULL, reduction.name = "esfs.umap",
                        verbose = .verbose()) {
  session <- .session(object)
  features <- .selected_genes(object, features)
  embedding <- .quietly(session$py$fit_umap(
    as.list(.to_esfs_names(object, features)), n_neighbors = as.integer(n_neighbors),
    min_dist = min_dist, log_transformed = log_transformed, random_state = .as_int(seed)),
    verbose)
  object <- .add_reduction(object, embedding, reduction.name, "ESUMAP_")
  SeuratObject::VariableFeatures(object) <- features
  .update_esfs_misc(object, selected_genes = features, umap_reduction = reduction.name)
}

#' @rdname RunESFSUMAP
#' @export
ProjectESFSUMAP <- function(object, query, assay = NULL, layer = "counts",
                            reduction.name = "esfs.umap", verbose = .verbose()) {
  session <- .session(object)
  genes <- .to_esfs_names(object, .selected_genes(object))
  counts <- .get_matrix(query, assay, layer)
  query_genes <- .to_esfs_names(query, rownames(counts))
  keep <- query_genes %in% genes
  result <- .quietly(session$py$project(counts[keep, , drop = FALSE], as.list(query_genes[keep])),
                     verbose)
  .say(result$found, " of ", length(genes), " genes found in the query; ", result$missing,
       " set to zero", verbose = verbose)
  embedding <- result$embedding
  dimnames(embedding) <- list(colnames(query), paste0("ESUMAP_", seq_len(ncol(embedding))))
  query[[reduction.name]] <- suppressWarnings(SeuratObject::CreateDimReducObject(
    embeddings = embedding, key = "ESUMAP_",
    assay = assay %||% SeuratObject::DefaultAssay(query)))
  query
}

#' Smooth gene expression over each cell's nearest neighbours
#'
#' Replaces the expression of every gene in each cell by its mean over the cell's nearest
#' neighbours, with `esfs.knn_smooth_gene_expression()`. Neighbours are found by correlation
#' distance on `features`. The smoothed expression stays in Python. [GetESFSData()] returns
#' it for chosen genes.
#'
#' @param object A Seurat object with ESFS data.
#' @param features Genes used to find the neighbours. By default the selected genes.
#' @param knn Number of neighbours, including the cell itself.
#' @param log_scale Log-transform the expression before smoothing.
#' @param verbose Print progress.
#'
#' @return The Seurat object.
#' @examples
#' \dontrun{
#' object <- SmoothESFS(object, knn = 30)
#' }
#' @export
SmoothESFS <- function(object, features = NULL, knn = 30, log_scale = FALSE,
                       verbose = .verbose()) {
  session <- .session(object)
  features <- .selected_genes(object, features)
  .quietly(session$py$smooth(as.list(.to_esfs_names(object, features)), knn = as.integer(knn),
                             log_scale = log_scale), verbose)
  .update_esfs_misc(object, smoothed = TRUE)
}

#' Over-cluster the cells
#'
#' Builds a cell neighbourhood graph by correlation distance on the selected genes, without
#' PCA, and clusters it with the Leiden algorithm, using Scanpy. A high `resolution` splits
#' the cells into more clusters than are biologically meaningful, which is what
#' [RunESCCF()] needs.
#'
#' The graph is also stored in the Seurat object, so that it can be clustered with
#' `Seurat::FindClusters(object, graph.name = "esfs_nn")` instead. Any cell metadata column
#' can be given to [RunESCCF()] as the over-clustering.
#'
#' @param object A Seurat object with ESFS data.
#' @param features Genes to use. By default the selected genes.
#' @param n_neighbors Number of neighbours of each cell.
#' @param log_transformed Log-transform the expression before calculating distances.
#' @param resolution Resolution of the Leiden clustering.
#' @param cluster.name Name of the cell metadata column for the cluster labels.
#' @param graph.name Name under which the neighbourhood graph is stored in the Seurat object.
#'   Not stored if `NULL`.
#' @param obs_key Name of a column of the AnnData object in which the labels are also stored.
#' @param umap_min_dist If a number, Scanpy's UMAP of the neighbourhood graph is calculated with
#'   this `min_dist` before the clustering and stored as the reduction `scanpy.umap`. Three of
#'   the four Python example workflows do this. With some versions of the Python packages,
#'   Scanpy's UMAP sets the weakest connections of the graph to zero, so the clusters can
#'   differ slightly from those found without it.
#' @param seed Seed of the neighbour search and of the clustering.
#' @param verbose Print progress.
#'
#' @return The Seurat object with the cluster labels in its cell metadata.
#' @examples
#' \dontrun{
#' object <- FindESFSClusters(object, resolution = 12)
#' table(object$esfs_clusters)
#' }
#' @export
FindESFSClusters <- function(object, features = NULL, n_neighbors = 50, log_transformed = TRUE,
                             resolution = 1, cluster.name = "esfs_clusters",
                             graph.name = "esfs_nn", obs_key = NULL, umap_min_dist = NULL,
                             seed = 0, verbose = .verbose()) {
  session <- .session(object)
  features <- .selected_genes(object, features)
  result <- .quietly(session$py$cluster(
    as.list(.to_esfs_names(object, features)), n_neighbors = as.integer(n_neighbors),
    log_transformed = log_transformed, resolution = resolution, obs_key = obs_key,
    return_graph = !is.null(graph.name), random_state = as.integer(seed),
    umap_min_dist = umap_min_dist), verbose)
  labels <- as.character(unlist(result$labels))
  if (!is.null(result$umap)) {
    object <- .add_reduction(object, result$umap, "scanpy.umap", "SCUMAP_")
  }
  meta <- data.frame(factor(labels, levels = .sorted_levels(labels)), row.names = colnames(object))
  colnames(meta) <- cluster.name
  object <- SeuratObject::AddMetaData(object, metadata = meta)
  if (!is.null(graph.name) && !is.null(result$connectivities)) {
    graph <- result$connectivities
    dimnames(graph) <- list(colnames(object), colnames(object))
    object <- tryCatch({
      graph <- SeuratObject::as.Graph(graph)
      SeuratObject::DefaultAssay(graph) <- .esfs_misc(object)$assay %||%
        SeuratObject::DefaultAssay(object)
      object[[graph.name]] <- graph
      object
    }, error = function(e) object)
  }
  .say(length(unique(labels)), " clusters", verbose = verbose)
  .update_esfs_misc(object, cluster_column = cluster.name)
}

#' ES-CCF: the best combination of clusters for each gene
#'
#' For each gene, the Entropy Sorting Combinatorial Cluster Finder finds the combination of
#' clusters that maximises the ESS between the gene's expression and membership of that
#' combination. The function calculates the ESS and Sort Gain of every gene with every
#' cluster, runs ES-CCF, and then calculates the ESS of every gene with every gene's cluster
#' combination, which [RunESFMG()] needs.
#'
#' @param object A Seurat object with ESFS data.
#' @param clusters Name of the cell metadata column holding the over-clustering. By default
#'   the column written by [FindESFSClusters()].
#' @param cores Number of CPU cores. `-1` uses all but one.
#' @param key Name under which the ES matrices are stored in the AnnData object.
#' @param verbose Print progress.
#'
#' @return The Seurat object. `ESFSResults(object)$ccf` is a table with, for each gene, the
#'   ESS of its cluster combination (`max_ess`), the Error Potential (`ep`) and the number of
#'   cells in the combination (`n_cells`).
#' @examples
#' \dontrun{
#' object <- RunESCCF(object)
#' head(ESFSResults(object)$ccf)
#' }
#' @export
RunESCCF <- function(object, clusters = NULL, cores = -1, key = "Clusts_Secondary_Features",
                     verbose = .verbose()) {
  session <- .session(object)
  clusters <- clusters %||% .esfs_misc(object)$cluster_column
  meta <- object[[]]
  if (is.null(clusters) || !clusters %in% colnames(meta)) {
    stop("Give the name of a cell metadata column as `clusters`, or run FindESFSClusters() first.",
         call. = FALSE)
  }
  labels <- as.character(meta[[clusters]])
  if (anyNA(labels)) {
    stop("The column '", clusters, "' has missing values.", call. = FALSE)
  }
  result <- .quietly(session$py$ccf(as.list(labels), key = key, use_cores = as.integer(cores)),
                     verbose)
  genes <- .to_seurat_names(object, as.character(unlist(session$py$genes())))
  ccf <- data.frame(gene = genes, max_ess = as.numeric(result$max_ess),
                    ep = as.numeric(result$ep), n_cells = as.numeric(result$n_cells),
                    stringsAsFactors = FALSE)
  .update_esfs_misc(object, ccf = ccf, ccf_label = result$label, ccf_clusters = clusters)
}

#' ES-FMG: find marker genes
#'
#' Entropy Sorting Find Marker Genes selects `n_genes` genes whose expression profiles are
#' distinct and minimally overlapping, from the cluster combinations found by [RunESCCF()].
#' The search starts from a random set of genes, so two runs can select different genes with
#' closely matching expression profiles. Give a `seed` to make a run repeatable.
#'
#' @param object A Seurat object on which [RunESCCF()] has been run.
#' @param n_genes Number of marker genes to select.
#' @param resolution Between 0 and 1. How strongly overlap between the expression profiles of
#'   the selected genes is penalised.
#' @param num_reheats Number of times part of the gene set is re-randomised.
#' @param seed Seed of the random choices.
#' @param cores Number of CPU cores. `-1` uses all but one.
#' @param verbose Print progress.
#'
#' @return The Seurat object. [ESFSMarkers()] returns the marker genes.
#' @examples
#' \dontrun{
#' object <- RunESFMG(object, n_genes = 20, resolution = 1, seed = 0)
#' ESFSMarkers(object)
#' }
#' @export
RunESFMG <- function(object, n_genes, resolution = 1, num_reheats = 3, seed = NULL,
                     cores = -1, verbose = .verbose()) {
  session <- .session(object)
  misc <- .esfs_misc(object)
  if (is.null(misc$ccf)) {
    stop("Run RunESCCF() first.", call. = FALSE)
  }
  result <- .quietly(session$py$fmg(
    as.integer(n_genes), label = misc$ccf_label, resolution = resolution,
    num_reheats = as.integer(num_reheats), random_state = .as_int(seed),
    use_cores = as.integer(cores)), verbose)
  genes <- .to_seurat_names(object, as.character(unlist(result$genes)))
  row <- match(genes, misc$ccf$gene)
  markers <- data.frame(gene = genes, max_ess = misc$ccf$max_ess[row],
                        n_cells = misc$ccf$n_cells[row],
                        index = as.integer(result$index) + 1L, stringsAsFactors = FALSE)
  .say(nrow(markers), " marker genes selected", verbose = verbose)
  .update_esfs_misc(object, markers = markers, fmg = list(n_genes = n_genes,
                                                           resolution = resolution, seed = seed))
}

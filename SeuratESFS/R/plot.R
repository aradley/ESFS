#' Plot the gene embedding
#'
#' Plots the embedding of the top-ranked genes made by [FindGeneClusters()], coloured by gene
#' cluster.
#'
#' @param object A Seurat object on which [FindGeneClusters()] has been run.
#' @param label Genes to mark and name on the plot.
#' @param pt.cex Point size.
#' @param main Title.
#'
#' @return `NULL`, invisibly. Called for the plot.
#' @examples
#' \dontrun{
#' GeneClusterPlot(object, label = c("Gene1", "Gene2"))
#' }
#' @export
GeneClusterPlot <- function(object, label = NULL, pt.cex = 0.6, main = NULL) {
  misc <- .esfs_misc(object)
  embedding <- misc$gene_embedding
  if (is.null(embedding)) {
    stop("Run FindGeneClusters() first.", call. = FALSE)
  }
  clusters <- factor(misc$gene_clusters, levels = sort(unique(misc$gene_clusters)))
  colours <- grDevices::hcl.colors(max(nlevels(clusters), 2), "Dark 3")
  graphics::plot(embedding, col = colours[as.integer(clusters)], pch = 16, cex = pt.cex,
                 xlab = "UMAP 1", ylab = "UMAP 2", xaxt = "n", yaxt = "n",
                 main = main %||% paste("Top", nrow(embedding), "genes"))
  graphics::legend("topright", legend = paste0(levels(clusters), " (", table(clusters), ")"),
                   col = colours[seq_len(nlevels(clusters))], pch = 16, bty = "n", cex = 0.8,
                   title = "Gene cluster")
  label <- intersect(label, rownames(embedding))
  if (length(label)) {
    graphics::points(embedding[label, , drop = FALSE], pch = 4, cex = 1, lwd = 1.5)
    graphics::text(embedding[label, , drop = FALSE], labels = label, pos = 3, cex = 0.7)
  }
  invisible(NULL)
}

#' Plot the expression of a gene on a cell embedding
#'
#' Plots the cells of a reduction coloured by the expression of one gene, taken from the ESFS
#' data. Values above a percentile are clipped.
#'
#' @param object A Seurat object with ESFS data.
#' @param feature The gene to plot.
#' @param reduction Name of the reduction holding the cell embedding.
#' @param layer `"smoothed"`, `"expression"` or `"scaled"`. See [GetESFSData()].
#' @param values Expression values to plot, one per cell, instead of reading them from the
#'   ESFS data.
#' @param clip Percentile above which values are clipped.
#' @param order Draw the cells with the highest values last.
#' @param pt.cex Point size.
#' @param dims The two dimensions of the reduction to plot.
#' @param palette Colours from low to high expression. Blue, white, red if `NULL`.
#' @param main Title.
#' @param ... Further arguments of [graphics::plot()], such as `ylim` or `asp`.
#'
#' @return `NULL`, invisibly. Called for the plot.
#' @examples
#' \dontrun{
#' ESFSFeaturePlot(object, "Gene1", layer = "smoothed")
#' }
#' @export
ESFSFeaturePlot <- function(object, feature, reduction = "esfs.umap",
                            layer = c("smoothed", "expression", "scaled"), values = NULL,
                            clip = 97.5, order = TRUE, pt.cex = 0.4, dims = c(1, 2),
                            palette = NULL, main = feature, ...) {
  layer <- match.arg(layer)
  coords <- SeuratObject::Embeddings(object, reduction = reduction)[, dims, drop = FALSE]
  if (is.null(values)) {
    values <- GetESFSData(object, feature, layer = layer)[1, ]
  }
  values <- as.numeric(values)
  upper <- stats::quantile(values, clip / 100, names = FALSE)
  if (upper > 0) values <- pmin(pmax(values, 0), upper)
  index <- if (order) base::order(values) else seq_along(values)
  palette <- palette %||% c("#0000FF", "#FFFFFF", "#FF0000")
  ramp <- grDevices::colorRampPalette(palette)(101)
  span <- range(values)
  scaled <- if (diff(span) > 0) (values - span[1]) / diff(span) else rep(0, length(values))
  graphics::plot(coords[index, , drop = FALSE], col = ramp[1 + round(100 * scaled[index])],
                 pch = 16, cex = pt.cex, xaxt = "n", yaxt = "n", xlab = "", ylab = "",
                 main = main, ...)
  invisible(NULL)
}

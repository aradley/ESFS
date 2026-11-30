test_that("the example data are a Seurat object with groups and batches", {
  object <- ESFSExampleData(n_cells = 120, n_genes = 80)
  expect_s4_class(object, "Seurat")
  expect_equal(dim(object), c(80, 120))
  expect_true(all(c("group", "batch") %in% colnames(object[[]])))
  expect_identical(ESFSExampleData(n_cells = 120, n_genes = 80)[[]], object[[]])
})

test_that("counts are read as a sparse numeric matrix in cell order", {
  object <- ESFSExampleData(n_cells = 120, n_genes = 80)
  counts <- SeuratESFS:::.get_matrix(object)
  expect_s4_class(counts, "dgCMatrix")
  expect_equal(dim(counts), c(80, 120))
  expect_identical(colnames(counts), colnames(object))
  expect_true(all(counts@x == round(counts@x)))
  expect_error(SeuratESFS:::.get_matrix(object, assay = "missing"), "no assay")
})

test_that("tables survive the conversion to plain columns", {
  frame <- data.frame(f = factor(c("b", "a", NA, "b"), levels = c("b", "a")),
                      n = c(1.5, 2, NA, 4), i = 1:4, l = c(TRUE, FALSE, TRUE, TRUE),
                      s = c("x", "y", "z", "x"), row.names = paste0("c", 1:4),
                      stringsAsFactors = FALSE)
  columns <- SeuratESFS:::.frame_to_columns(frame)
  expect_equal(vapply(columns, function(x) x$kind, ""),
               c(f = "factor", n = "numeric", i = "integer", l = "logical", s = "character"))
  expect_equal(unlist(columns$f$codes), c(1L, 2L, 0L, 1L))
  columns$i$kind <- "numeric"
  back <- SeuratESFS:::.columns_to_frame(columns, rownames(frame))
  expect_identical(back$f, frame$f)
  expect_equal(back$n, frame$n)
  expect_equal(back$s, frame$s)
  expect_identical(rownames(back), rownames(frame))
})

test_that("gene names are translated between Seurat and the ESFS data", {
  object <- ESFSExampleData(n_cells = 120, n_genes = 80)
  object <- SeuratESFS:::.update_esfs_misc(object, feature_map = c("A-1" = "A_1"))
  expect_equal(SeuratESFS:::.to_esfs_names(object, c("A-1", "Gene1")), c("A_1", "Gene1"))
  expect_equal(SeuratESFS:::.to_seurat_names(object, c("A_1", "Gene1")), c("A-1", "Gene1"))
  expect_null(ESFSResults(object)$feature_map)
})

test_that("functions explain what to run first", {
  object <- ESFSExampleData(n_cells = 120, n_genes = 80)
  expect_error(CalcGeneESS(object), "no ESFS data")
  expect_error(ESFSMarkers(object), "RunESFMG")
  expect_error(GeneClusterPlot(object), "FindGeneClusters")
})

test_that("split layers are joined and older assay classes are read", {
  skip_if(utils::packageVersion("SeuratObject") < "5.0.0", "needs SeuratObject 5")
  object <- ESFSExampleData(n_cells = 120, n_genes = 80)
  whole <- SeuratESFS:::.get_matrix(object)

  object[["RNA3"]] <- suppressWarnings(SeuratObject::CreateAssayObject(counts = whole))
  expect_equal(SeuratESFS:::.get_matrix(object, assay = "RNA3"), whole)

  object[["RNA"]] <- split(object[["RNA"]], f = object$batch)
  expect_gt(length(SeuratObject::Layers(object[["RNA"]])), 1)
  expect_equal(SeuratESFS:::.get_matrix(object), whole)
})

test_that("the whole workflow runs on the example data", {
  skip_without_python()
  object <- ESFSExampleData()
  cells <- colnames(object)

  object <- RankVariableGenes(object, verbose = FALSE)
  ranking <- ESFSResults(object)$ranking
  expect_setequal(ranking, rownames(object))

  object <- NormalizeESFS(object, verbose = FALSE)
  object <- ScaleESFS(object, verbose = FALSE)
  object <- FindBatchGenes(object, batch = "batch", threshold = 0.05, verbose = FALSE)
  batch_genes <- ESFSResults(object)$batch_genes
  expect_true(all(batch_genes %in% rownames(object)))
  expect_true(length(batch_genes) >= 5)
  expect_true(all(paste0("Gene", 291:300) %in% batch_genes))

  object <- CalcGeneESS(object, verbose = FALSE)
  object <- FindGeneClusters(object, n_top = 150, clustering = 3, verbose = FALSE)
  results <- ESFSResults(object)
  expect_length(results$top_genes, 150)
  expect_false(any(results$top_genes %in% batch_genes))
  expect_equal(sort(unique(unname(results$gene_clusters))), 0:2)
  expect_equal(dim(results$gene_embedding), c(150, 2))

  object <- RunGeneClusterUMAPs(object, n_neighbors = 15, verbose = FALSE)
  expect_true(all(paste0("esfs.gc", 0:2) %in% names(object)))
  object <- SelectGeneClusters(object, n_neighbors = 15, verbose = FALSE)
  expect_setequal(SeuratObject::VariableFeatures(object), results$top_genes)
  expect_equal(dim(SeuratObject::Embeddings(object, "esfs.umap")), c(length(cells), 2))

  object <- RunESFSUMAP(object, n_neighbors = 15, seed = 1, verbose = FALSE)
  first <- SeuratObject::Embeddings(object, "esfs.umap")
  object <- RunESFSUMAP(object, n_neighbors = 15, seed = 1, verbose = FALSE)
  expect_equal(SeuratObject::Embeddings(object, "esfs.umap"), first)

  object <- SmoothESFS(object, knn = 10, verbose = FALSE)
  smoothed <- GetESFSData(object, c("Gene1", "Gene2"), layer = "smoothed")
  expect_equal(dim(smoothed), c(2, length(cells)))
  expect_identical(colnames(smoothed), cells)

  object <- FindESFSClusters(object, n_neighbors = 15, resolution = 3, verbose = FALSE)
  expect_true("esfs_clusters" %in% colnames(object[[]]))
  expect_gt(nlevels(object$esfs_clusters), 4)
  expect_true("esfs_nn" %in% names(object))
  with_umap <- FindESFSClusters(object, n_neighbors = 15, resolution = 3, umap_min_dist = 0.3,
                                cluster.name = "with_umap", verbose = FALSE)
  expect_equal(dim(SeuratObject::Embeddings(with_umap, "scanpy.umap")), c(length(cells), 2))
  expect_gt(nlevels(with_umap$with_umap), 4)

  object <- RunESCCF(object, verbose = FALSE)
  ccf <- ESFSResults(object)$ccf
  expect_equal(nrow(ccf), ESFSResults(object)$n_genes)
  inside <- ESCCFCells(object, "Gene1")
  expect_equal(sum(inside), ccf$n_cells[ccf$gene == "Gene1"])
  # Gene1 marks the first simulated group.
  expect_gt(mean(object$group[inside[1, ]] == "Group1"), 0.9)

  object <- RunESFMG(object, n_genes = 20, seed = 0, verbose = FALSE)
  markers <- ESFSMarkers(object)
  expect_equal(nrow(markers), 20)
  expect_true(all(markers$gene %in% rownames(object)))
  again <- ESFSMarkers(RunESFMG(object, n_genes = 20, seed = 0, verbose = FALSE))
  expect_identical(again$gene, markers$gene)

  ranked <- RankGenesByESS(object, "Gene1", n = 5)
  expect_equal(nrow(ranked), 5)
  expect_true(all(diff(ranked$ESS) <= 0))

  object <- ScoreGenesESFS(object, paste0("Gene", 1:10), name = "Group1_Score")
  expect_gt(mean(object$Group1_Score[object$group == "Group1"]),
            mean(object$Group1_Score[object$group != "Group1"]))

  query <- ProjectESFSUMAP(object, ESFSExampleData(n_cells = 60, seed = 2), verbose = FALSE)
  expect_equal(dim(SeuratObject::Embeddings(query, "esfs.umap")), c(60, 2))

  folder <- file.path(tempdir(), "esfs_test_outputs")
  written <- SaveESFS(object, folder, verbose = FALSE)
  expect_true(all(c("ES_adata.h5ad", "ES_GSS_Genes.npy", "ES_UMAP_Embedding.npy",
                    "Overclustering_Labels.npy", "ES_FMG_Marker_Genes.npy",
                    "ES_Embedding_Model.joblib") %in% written))
  expect_identical(ReadNPY(file.path(folder, "ES_FMG_Marker_Genes.npy")), markers$gene)
  expect_identical(ReadNPY(file.path(folder, "Overclustering_Labels.npy")),
                   as.character(object$esfs_clusters))

  expect_error(CalcGeneESS(object[, 1:50]), "no longer match")

  scaled <- GetESFSData(object, "Gene1", layer = "scaled")
  reloaded <- LoadESFS(ResetESFS(object), folder, verbose = FALSE)
  expect_equal(GetESFSData(reloaded, "Gene1", layer = "scaled"), scaled)
  expect_error(GetESFSData(object, "Gene1", layer = "scaled"), "no ESFS data")
})

test_that("an h5ad file is read into Seurat and passed back to Python unchanged", {
  skip_without_python()
  object <- ESFSExampleData(n_cells = 150, n_genes = 100)
  object <- ScaleESFS(object, min_cells = 0, verbose = FALSE)
  adata <- ESFSAnnData(object)
  reticulate::py_set_item(adata$obsm, "X_umap", matrix(stats::rnorm(300), 150, 2))
  folder <- file.path(tempdir(), "esfs_test_h5ad")
  SaveESFS(object, folder, verbose = FALSE)

  read <- H5ADToSeurat(file.path(folder, "ES_adata.h5ad"), verbose = FALSE)
  expect_identical(colnames(read), colnames(object))
  expect_identical(rownames(read), rownames(object))
  expect_equal(SeuratESFS:::.get_matrix(read), SeuratESFS:::.get_matrix(object))
  expect_identical(as.character(read$group), as.character(object$group))

  expect_true("X_umap" %in% names(read))
  read <- ScaleESFS(read, min_cells = 0, verbose = FALSE)
  expect_true("X_umap" %in% unlist(SeuratESFS:::.session(read)$py$info()$obsm))
  original <- SeuratESFS:::.session(object)$py$fingerprint()
  rebuilt <- SeuratESFS:::.session(read)$py$fingerprint()
  expect_identical(rebuilt, original)
})

test_that("genes can be ranked with Seurat", {
  skip_without_python()
  skip_if_not_installed("Seurat")
  object <- ESFSExampleData(n_cells = 150, n_genes = 100)
  with_seurat <- ESFSResults(RankVariableGenes(object, method = "seurat", verbose = FALSE))$ranking
  with_scanpy <- ESFSResults(RankVariableGenes(object, method = "scanpy", verbose = FALSE))$ranking
  expect_setequal(with_seurat, rownames(object))
  expect_gt(length(intersect(head(with_seurat, 30), head(with_scanpy, 30))), 20)
})

test_that("gene names changed by Seurat are translated", {
  skip_without_python()
  object <- ESFSExampleData(n_cells = 150, n_genes = 100)
  counts <- SeuratESFS:::.get_matrix(object)
  genes <- sub("Gene", "Gene_", rownames(counts))
  folder <- file.path(tempdir(), "esfs_test_names")
  dir.create(folder, showWarnings = FALSE)
  py <- SeuratESFS:::.bridge()$Session$from_counts(counts, as.list(colnames(counts)), as.list(genes),
                                                  NULL, "csc", "float64")
  py$save(folder)

  read <- H5ADToSeurat(file.path(folder, "ES_adata.h5ad"), verbose = FALSE)
  if (!identical(rownames(read), genes)) {
    expect_identical(rownames(read), sub("_", "-", genes))
  }
  seurat_name <- rownames(read)[1]
  read <- RankVariableGenes(read, verbose = FALSE)
  read <- ScaleESFS(read, min_cells = 0, verbose = FALSE)
  expect_setequal(ESFSResults(read)$ranking, rownames(read))
  expect_identical(SeuratESFS:::.session(read)$py$genes()[[1]], "Gene_1")
  expect_equal(rownames(GetESFSData(read, seurat_name, layer = "scaled")), seurat_name)
  rebuilt <- SeuratESFS:::.session(read)$py$fingerprint()
  expect_identical(rebuilt$format, "csc")
  expect_identical(rebuilt$dtype, "float64")
  expect_identical(rebuilt[c("data", "indices", "indptr", "genes")],
                   py$fingerprint()[c("data", "indices", "indptr", "genes")])
})

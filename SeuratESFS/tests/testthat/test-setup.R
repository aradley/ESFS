test_that("the esfs source becomes a pip requirement", {
  url <- "https://github.com/aradley/ESFS/archive/refs/heads/main.zip"
  expect_equal(SeuratESFS:::.esfs_requirement(url), paste("esfs @", url))
  expect_equal(SeuratESFS:::.esfs_requirement("esfs>=3.0.1"), "esfs>=3.0.1")
  expect_equal(SeuratESFS:::.esfs_requirement("esfs[mlx] @ git+https://example.org/x.git"),
               "esfs[mlx] @ git+https://example.org/x.git")
  expect_error(SeuratESFS:::.esfs_requirement("not a source"), "Cannot use")

  folder <- file.path(tempdir(), "esfs source")
  dir.create(folder, showWarnings = FALSE)
  expect_error(SeuratESFS:::.esfs_requirement(folder), "pyproject.toml")
  file.create(file.path(folder, "pyproject.toml"))
  requirement <- SeuratESFS:::.esfs_requirement(folder)
  expect_match(requirement, "^esfs @ file:///")
  expect_false(grepl(" ", sub("^esfs @ ", "", requirement)))
})

test_that("package options are read from options and environment variables", {
  expect_equal(SeuratESFS:::.pkg_option("no_such_option", "default"), "default")
  old <- options(SeuratESFS.no_such_option = "from option")
  expect_equal(SeuratESFS:::.pkg_option("no_such_option", "default"), "from option")
  options(old)
})

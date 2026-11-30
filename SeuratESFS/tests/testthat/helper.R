# Tests that start Python run only when SEURATESFS_TEST_PYTHON=true, because starting Python
# may download and install the Python packages.
skip_without_python <- function() {
  if (!identical(tolower(Sys.getenv("SEURATESFS_TEST_PYTHON")), "true")) {
    testthat::skip("Set SEURATESFS_TEST_PYTHON=true to run the tests that need Python")
  }
}

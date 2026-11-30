`%||%` <- function(x, y) if (is.null(x)) y else x

# A package option, read from options(SeuratESFS.<name>) or the environment variable
# SEURATESFS_<NAME>.
.pkg_option <- function(name, default = NULL) {
  value <- getOption(paste0("SeuratESFS.", name))
  if (!is.null(value)) {
    return(value)
  }
  value <- Sys.getenv(paste0("SEURATESFS_", toupper(name)), unset = NA)
  if (!is.na(value) && nzchar(value)) {
    return(value)
  }
  default
}

.verbose <- function() isTRUE(.pkg_option("verbose", TRUE))

.say <- function(..., verbose = TRUE) {
  if (isTRUE(verbose)) message(...)
  invisible(NULL)
}

# Run a Python call, hiding what Python prints unless `verbose`.
.quietly <- function(expr, verbose = TRUE) {
  if (isTRUE(verbose)) {
    return(force(expr))
  }
  value <- NULL
  reticulate::py_capture_output(value <- force(expr))
  value
}

.as_int <- function(x) if (is.null(x)) NULL else as.integer(x)

# Sort labels numerically when they are all numbers, otherwise alphabetically.
.sorted_levels <- function(x) {
  u <- unique(as.character(x))
  n <- suppressWarnings(as.numeric(u))
  if (all(!is.na(n))) u[order(n)] else sort(u)
}

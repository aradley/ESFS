# Folders used by the R workflow of this dataset.
#
#   DATA    input data, downloaded by the user. Read only.
#   PAPER   the saved outputs behind the published figures. Never written to.
#   OUT     everything the R workflow writes. Always Outputs_R/.
#
# `out()` is the only way the R workflow builds an output path, and it refuses any path that
# is not inside Outputs_R/.

ROOT <- local({
  # The folder that holds this file, or the working directory if the file was not sourced.
  for (frame in rev(sys.frames())) {
    if (!is.null(frame$ofile)) {
      return(dirname(normalizePath(frame$ofile)))
    }
  }
  normalizePath(getwd())
})
DATA <- file.path(ROOT, "Data")
PAPER <- file.path(ROOT, "Paper_Outputs")
OUT <- file.path(ROOT, "Outputs_R")

# Path of a file to write, inside Outputs_R/. The folder is created if needed.
out <- function(...) {
  given <- as.character(c(...))
  parts <- unlist(strsplit(given, "[/\\\\]"))
  if (any(parts %in% c("..", "Paper_Outputs", "Data")) || any(grepl("^(/|[A-Za-z]:)", given))) {
    stop("outputs must be written inside Outputs_R/: ", paste(given, collapse = "/"))
  }
  path <- if (length(parts)) file.path(OUT, ...) else OUT
  dir.create(if (length(parts)) dirname(path) else path, recursive = TRUE, showWarnings = FALSE)
  path
}

# Path of a downloaded input file to read.
data_path <- function(...) {
  file.path(DATA, ...)
}

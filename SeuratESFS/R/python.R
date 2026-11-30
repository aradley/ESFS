.default_source <- "https://github.com/aradley/ESFS/archive/refs/heads/main.zip"
.min_esfs <- "3.0.1"
.python_versions <- ">=3.10,<3.14"
# Scanpy needs scikit-misc for the "seurat_v3" gene ranking. It is not a dependency of esfs.
.extra_packages <- "scikit-misc"

# Turn a source (a folder, a URL or a full requirement) into a pip requirement for esfs.
.esfs_requirement <- function(source = NULL) {
  source <- source %||% .pkg_option("esfs_source", .default_source)
  source <- trimws(as.character(source)[1])
  if (grepl("^esfs(\\[[^]]*\\])?\\s*(@|[<>=!~]|$)", source)) {
    return(source)
  }
  if (dir.exists(source)) {
    path <- normalizePath(source, winslash = "/", mustWork = TRUE)
    if (!file.exists(file.path(path, "pyproject.toml"))) {
      stop("'", source, "' is a folder but holds no pyproject.toml. ",
           "Give the top folder of a copy of the ESFS repository.", call. = FALSE)
    }
    if (!startsWith(path, "/")) path <- paste0("/", path)
    return(paste0("esfs @ file://", utils::URLencode(path)))
  }
  if (file.exists(source) && grepl("\\.(zip|tar\\.gz|whl)$", source)) {
    path <- normalizePath(source, winslash = "/", mustWork = TRUE)
    if (!startsWith(path, "/")) path <- paste0("/", path)
    return(paste0("esfs @ file://", utils::URLencode(path)))
  }
  if (grepl("^(https?://|git\\+|file:)", source)) {
    return(paste0("esfs @ ", source))
  }
  stop("Cannot use '", source, "' as the source of the esfs Python package. Give a folder ",
       "that holds a copy of the ESFS repository, an archive of it, a URL, or a pip requirement such as ",
       "'esfs @ ", .default_source, "'.", call. = FALSE)
}

# On Apple Silicon, the llvmlite builds that numba releases before 0.62 depend on cannot be
# loaded inside R: they look for two system libraries in a folder list that R replaces.
.apple_silicon <- function() {
  identical(Sys.info()[["sysname"]], "Darwin") && R.version$arch %in% c("aarch64", "arm64")
}
.numba_fix <- "numba>=0.62"
.numba_note <- paste0(
  "\nUpdating numba, which Apple Silicon needs inside R. pip will report that esfs asks for an ",
  "older numba. This is expected.")

# For the Python that reticulate provisions, the numba version is raised through a uv
# override, which takes precedence over the version range that esfs asks for. uv reads
# UV_OVERRIDE as a list of files separated by spaces, so the file path must not contain one.
.set_numba_override <- function() {
  if (!.apple_silicon() || nzchar(Sys.getenv("UV_OVERRIDE"))) {
    return(invisible(FALSE))
  }
  file <- system.file("python", "apple-silicon-overrides.txt", package = "SeuratESFS")
  if (!nzchar(file) || grepl(" ", file, fixed = TRUE)) {
    file <- file.path(tempdir(), "SeuratESFS-apple-silicon-overrides.txt")
    ok <- tryCatch({
      writeLines(.numba_fix, file)
      TRUE
    }, error = function(e) FALSE)
    if (!ok || grepl(" ", file, fixed = TRUE)) {
      return(invisible(FALSE))
    }
  }
  Sys.setenv(UV_OVERRIDE = file)
  invisible(TRUE)
}

# Tell reticulate which Python packages this package needs. Nothing is installed here:
# reticulate provisions them when Python first starts, unless the user chose a Python.
.declare_python <- function() {
  .set_numba_override()
  requirement <- tryCatch(.esfs_requirement(), error = function(e) NULL)
  packages <- c(requirement, .extra_packages)
  ok <- tryCatch({
    reticulate::py_require(packages, python_version = .pkg_option("python_version", .python_versions))
    TRUE
  }, error = function(e) FALSE, warning = function(w) FALSE)
  if (ok) .state$declared <- packages
  invisible(ok)
}

#' Source of the esfs Python package
#'
#' Shows or sets where the `esfs` Python package is installed from. The source applies to the
#' Python that `reticulate` provisions and to [install_esfs()].
#'
#' The source can also be set before the package is loaded, with
#' `options(SeuratESFS.esfs_source = ...)` or the environment variable
#' `SEURATESFS_ESFS_SOURCE`.
#'
#' @param source A folder holding a copy of the ESFS repository, a URL of an archive or git
#'   repository, or a full pip requirement. `NULL` leaves the source unchanged.
#'
#' @return The pip requirement for `esfs`, invisibly when `source` is given.
#' @examples
#' esfs_source()
#' @export
esfs_source <- function(source = NULL) {
  if (is.null(source)) {
    return(.esfs_requirement())
  }
  if (reticulate::py_available(initialize = FALSE)) {
    stop("Python has already started in this R session, so the source can no longer be ",
         "changed. Restart R and call esfs_source() before any other SeuratESFS function.",
         call. = FALSE)
  }
  requirement <- .esfs_requirement(source)
  if (!is.null(.state$declared)) {
    try(reticulate::py_require(.state$declared, action = "remove"), silent = TRUE)
  }
  options(SeuratESFS.esfs_source = source)
  .declare_python()
  invisible(requirement)
}

# The version of esfs in a Python, asked without starting Python in the R session: a version
# string, "unknown" when esfs is there without version information, or NA when it is absent.
.esfs_version_in <- function(python) {
  code <- paste0(
    "import importlib.util, sys\n",
    "if importlib.util.find_spec('esfs') is None: sys.exit(1)\n",
    "try:\n",
    "    from importlib.metadata import version\n",
    "    print(version('esfs'))\n",
    "except Exception:\n",
    "    print('unknown')\n")
  out <- tryCatch(
    suppressWarnings(system2(python, c("-c", shQuote(code)), stdout = TRUE, stderr = FALSE)),
    error = function(e) character())
  if (!length(out) || !is.null(attr(out, "status"))) NA_character_ else trimws(out[length(out)])
}

.python_has_esfs <- function(python) !is.na(.esfs_version_in(python))

.esfs_version_ok <- function(version) {
  !is.na(version) &&
    (identical(version, "unknown") || utils::compareVersion(version, .min_esfs) >= 0)
}

# Before Python starts, look at the Python reticulate would pick. Environments named
# "r-esfs" and "r-reticulate" are picked ahead of the Python that reticulate provisions. When
# such an environment has no esfs, or one that is too old, the provisioned Python is used
# instead. A Python the user chose explicitly is never overridden.
.choose_python <- function() {
  if (reticulate::py_available(initialize = FALSE)) {
    return(invisible(NULL))
  }
  if (nzchar(Sys.getenv("RETICULATE_PYTHON")) || nzchar(Sys.getenv("RETICULATE_PYTHON_ENV"))) {
    return(invisible(NULL))
  }
  if (tolower(Sys.getenv("RETICULATE_USE_MANAGED_VENV")) %in% c("false", "0", "no")) {
    return(invisible(NULL))
  }
  config <- tryCatch(reticulate::py_discover_config(required_module = "esfs"),
                     error = function(e) NULL)
  if (is.null(config) || isTRUE(config$ephemeral)) {
    return(invisible(NULL))
  }
  by_name <- identical(config$forced, "import(\"esfs\")") ||
    (is.null(config$forced) && grepl("r-reticulate", config$python, fixed = TRUE))
  if (!by_name) {
    return(invisible(NULL))
  }
  version <- .esfs_version_in(config$python)
  if (.esfs_version_ok(version)) {
    return(invisible(NULL))
  }
  message("SeuratESFS: reticulate found the Python at ", config$python, ", which ",
          if (is.na(version)) "does not have the esfs package" else
            paste0("has esfs ", version, " (", .min_esfs, " or later is needed)"),
          ". It is not used: Python is provisioned by reticulate for this session instead.\n",
          "To use that Python, update it with\n  ", .pip_command(config$python),
          "\nor choose a Python with RETICULATE_PYTHON, reticulate::use_virtualenv() or ",
          "use_condaenv() before the first SeuratESFS call.")
  Sys.setenv(RETICULATE_PYTHON = "managed")
  invisible(NULL)
}

.pip_command <- function(python = "python") {
  packages <- c(tryCatch(.esfs_requirement(), error = function(e) "esfs"), .extra_packages)
  paste0(shQuote(python), " -m pip install --upgrade ", paste(shQuote(packages), collapse = " "))
}

# The last line of a Python error, which names the exception.
.short_reason <- function(message) {
  lines <- trimws(unlist(strsplit(message, "\n", fixed = TRUE)))
  lines <- lines[nzchar(lines)]
  cut <- grep("R Traceback|^Run `reticulate|^See `reticulate", lines)
  if (length(cut)) lines <- lines[seq_len(cut[1] - 1)]
  hit <- grep("^[A-Za-z_.]*(Error|Exception)\\b", lines, value = TRUE)
  if (length(hit)) hit[length(hit)] else utils::tail(lines, 1)
}

.python_help <- function(reason = NULL) {
  config <- if (reticulate::py_available(initialize = FALSE)) {
    tryCatch(reticulate::py_config(), error = function(e) NULL)
  }
  if (is.null(config)) {
    # Python did not start at all: reticulate could not find or provision one.
    lines <- c(
      "Python could not be started, so the esfs Python package could not be loaded.",
      "The messages printed above by reticulate say why.",
      "If this computer has no internet connection: set the environment variable UV_OFFLINE=1",
      "to use the Python packages downloaded in an earlier session, or run install_esfs() once",
      "on a computer with a connection that shares this home folder.",
      "Other ways to get a working Python:",
      "  install_esfs()   builds a virtual environment named 'r-esfs' that is used automatically",
      "  check_esfs()     prints what was found and what is missing",
      "Restart R after changing the Python set-up.")
    return(paste(lines, collapse = "\n"))
  }
  lines <- "The esfs Python package could not be loaded."
  if (!is.null(reason) && length(reason) && nzchar(reason)) {
    lines <- c(lines, paste0("Reason: ", reason))
  }
  python <- if (!is.null(config)) config$python else "python"
  if (!is.null(config)) {
    lines <- c(lines, paste0("Python in use: ", config$python,
                             if (!is.null(config$forced)) paste0(" (chosen by ", config$forced, ")")))
  }
  if (.apple_silicon() && !is.null(reason) && grepl("shared object file|libllvmlite", reason)) {
    lines <- c(lines,
               "On Apple Silicon, numba older than 0.62 cannot be loaded inside R.",
               "Update it in this Python by running in a terminal:",
               paste0("  ", shQuote(python), " -m pip install ", shQuote(.numba_fix)),
               "then restart R.")
  } else if (!is.null(reason) &&
             grepl("undefined symbol|cannot open shared object|GLIBC|version `", reason)) {
    lines <- c(lines,
               "This Python cannot load one of its own libraries inside R. This happens when R",
               "was started with library paths that hide the libraries of the Python environment,",
               "for example LD_LIBRARY_PATH set by environment modules on a cluster.",
               "The Python that reticulate provisions is not affected: unset RETICULATE_PYTHON",
               "and do not call reticulate::use_*() to use it.")
  } else if (!is.null(config) && !isTRUE(config$ephemeral)) {
    lines <- c(lines, "To add esfs to this Python, run in a terminal:",
               paste0("  ", .pip_command(config$python)),
               "then restart R.")
  }
  lines <- c(lines,
             "Other ways to get a working Python:",
             "  install_esfs()   builds a virtual environment named 'r-esfs' that is used automatically",
             "  check_esfs()     prints what was found and what is missing",
             "Restart R after changing the Python set-up.")
  paste(lines, collapse = "\n")
}

# The Python helper module. Python starts here, on the first call.
.bridge <- function() {
  if (!is.null(.state$bridge)) {
    return(.state$bridge)
  }
  .choose_python()
  # Importing esfs by name lets reticulate find an environment named "r-esfs".
  loaded <- tryCatch({
    reticulate::import("esfs", convert = FALSE)
    TRUE
  }, error = function(e) .short_reason(conditionMessage(e)))
  if (!isTRUE(loaded)) {
    stop(.python_help(loaded), call. = FALSE)
  }
  bridge <- tryCatch(
    reticulate::import_from_path("seurat_esfs_bridge",
                                 path = system.file("python", package = "SeuratESFS"),
                                 convert = TRUE, delay_load = FALSE),
    error = function(e) stop(.python_help(.short_reason(conditionMessage(e))), call. = FALSE))
  found <- bridge$versions()
  if (utils::compareVersion(as.character(found$esfs), .min_esfs) < 0) {
    stop("SeuratESFS needs esfs ", .min_esfs, " or later, but version ", found$esfs,
         " is installed in ", found$executable, ".\nUpdate it with:\n  ",
         .pip_command(found$executable), "\nthen restart R.", call. = FALSE)
  }
  .state$bridge <- bridge
  bridge
}

#' Check the Python set-up for ESFS
#'
#' Prints the R packages found, which Python `reticulate` uses and how it was chosen, whether
#' the `esfs` Python package can be loaded, and the versions of the Python packages it relies
#' on. When something is missing, the message says what to do.
#'
#' Python starts when this function is called, and one R session can only use one Python. To
#' change the Python afterwards, restart R.
#'
#' @return Invisibly, a list with `ok` (`TRUE` when ESFS is ready to use) and the versions
#'   found.
#' @examples
#' \dontrun{
#' check_esfs()
#' }
#' @export
check_esfs <- function() {
  line <- function(...) cat(..., "\n", sep = "")
  version_of <- function(pkg) {
    tryCatch(as.character(utils::packageVersion(pkg)), error = function(e) "not installed")
  }
  line("SeuratESFS set-up")
  line("  R              ", as.character(getRversion()), " (", R.version$platform, ")")
  for (pkg in c("SeuratESFS", "SeuratObject", "Seurat", "reticulate", "Matrix")) {
    line("  ", format(pkg, width = 15), version_of(pkg))
  }
  line("  esfs source    ", tryCatch(.esfs_requirement(), error = function(e) conditionMessage(e)))
  out <- list(ok = FALSE)
  bridge <- tryCatch(.bridge(), error = function(e) e)
  config <- if (reticulate::py_available(initialize = FALSE)) {
    tryCatch(reticulate::py_config(), error = function(e) NULL)
  }
  if (!is.null(config)) {
    how <- if (isTRUE(config$ephemeral)) {
      "provisioned by reticulate"
    } else if (!is.null(config$forced)) {
      paste0("chosen by ", config$forced)
    } else {
      "found by reticulate"
    }
    line("  Python         ", config$python, " (", how, ")")
    out$python <- config$python
  } else {
    line("  Python         not started")
  }
  if (inherits(bridge, "error")) {
    line("  esfs           NOT AVAILABLE")
    line("")
    line(conditionMessage(bridge))
    return(invisible(out))
  }
  found <- bridge$versions()
  out$versions <- found
  line("  Python version ", found$python)
  line("  esfs           ", found$esfs, "  [", found$backend, "]")
  for (pkg in c("numpy", "scipy", "pandas", "anndata", "scanpy", "umap-learn", "numba",
                "scikit-learn", "scikit-misc", "leidenalg", "igraph")) {
    line("  ", format(pkg, width = 15), found[[pkg]] %||% "MISSING")
  }
  missing <- Filter(function(pkg) is.null(found[[pkg]]), c("scikit-misc", "leidenalg", "igraph"))
  if (length(missing)) {
    line("")
    line("Missing Python packages: ", paste(missing, collapse = ", "), ".")
    line("scikit-misc is needed for RankVariableGenes(flavor = \"seurat_v3\"), leidenalg and ",
         "igraph for FindESFSClusters(). Install them with:")
    line("  ", shQuote(found$executable), " -m pip install ", paste(missing, collapse = " "))
  } else {
    line("")
    line("ESFS is ready to use.")
    out$ok <- TRUE
  }
  invisible(out)
}

# A Python that reticulate provisions, copied to a folder that reticulate does not clear, so
# that a virtual environment built on it keeps working.
.standalone_python <- function(version) {
  code <- "import sys; print(sys.base_prefix)"
  prefix <- suppressWarnings(tryCatch(
    reticulate::uv_run_tool("python", c("-c", shQuote(code)), python_version = version,
                            stdout = TRUE),
    error = function(e) character()))
  prefix <- prefix[nzchar(prefix)]
  if (!length(prefix) || !dir.exists(prefix[length(prefix)])) {
    return(NULL)
  }
  prefix <- prefix[length(prefix)]
  home <- file.path(tools::R_user_dir("SeuratESFS", "data"), "python")
  dir.create(home, recursive = TRUE, showWarnings = FALSE)
  target <- file.path(home, basename(prefix))
  if (!dir.exists(target)) {
    message("Copying Python to ", target)
    if (.Platform$OS.type == "windows") {
      file.copy(prefix, home, recursive = TRUE)
    } else {
      status <- system2("cp", c("-R", shQuote(prefix), shQuote(target)))
      if (!identical(as.integer(status), 0L)) return(NULL)
    }
  }
  candidates <- if (.Platform$OS.type == "windows") {
    file.path(target, "python.exe")
  } else {
    file.path(target, "bin", c("python3", "python"))
  }
  candidates <- candidates[file.exists(candidates)]
  if (length(candidates)) candidates[1] else NULL
}

#' Install the esfs Python package into a named environment
#'
#' Builds a Python environment named `r-esfs` and installs `esfs` and its dependencies into
#' it. An environment with this name is used automatically by SeuratESFS in every later R
#' session, ahead of the Python that `reticulate` provisions on its own.
#'
#' This function is only needed when the automatic provisioning cannot be used, for example
#' on a computer or compute node without internet access at run time, or when one fixed
#' environment is wanted. Run it in a fresh R session.
#'
#' @param envname Name of the environment, or a path to it. SeuratESFS finds the environment
#'   automatically only when it is named `r-esfs`.
#' @param source Where to install `esfs` from. See [esfs_source()].
#' @param method `"virtualenv"` or `"conda"`.
#' @param python For `method = "virtualenv"`: the path of a Python (3.10 to 3.13) to build the
#'   environment on. With `NULL`, a suitable installed Python is looked for, and if there is
#'   none a standalone Python is downloaded.
#' @param python_version The Python version to download or to ask conda for.
#' @param extra_packages Further Python packages to install, for example `"mlx"` or
#'   `"cupy-cuda12x"` for the GPU backends of `esfs`.
#' @param force Remove an existing environment of the same name first.
#'
#' @return The name of the environment, invisibly.
#' @examples
#' \dontrun{
#' install_esfs()
#' }
#' @export
install_esfs <- function(envname = "r-esfs", source = NULL, method = c("virtualenv", "conda"),
                         python = NULL, python_version = "3.12", extra_packages = NULL,
                         force = FALSE) {
  method <- match.arg(method)
  packages <- c(.esfs_requirement(source), .extra_packages, extra_packages)
  if (method == "conda") {
    if (force && reticulate::condaenv_exists(envname)) {
      reticulate::conda_remove(envname)
    }
    if (!reticulate::condaenv_exists(envname)) {
      reticulate::conda_create(envname, python_version = python_version)
    }
    reticulate::conda_install(envname, packages = packages, pip = TRUE)
    if (.apple_silicon()) {
      message(.numba_note)
      reticulate::conda_install(envname, packages = .numba_fix, pip = TRUE)
    }
  } else {
    if (force && reticulate::virtualenv_exists(envname)) {
      reticulate::virtualenv_remove(envname, confirm = FALSE)
    }
    if (!reticulate::virtualenv_exists(envname)) {
      if (is.null(python)) {
        python <- reticulate::virtualenv_starter(version = .python_versions)
      }
      if (is.null(python)) {
        message("No installed Python between 3.10 and 3.13 was found. Downloading one.")
        python <- .standalone_python(python_version)
      }
      if (is.null(python)) {
        stop("No Python between 3.10 and 3.13 was found and none could be downloaded.\n",
             "Install Python 3.12 (for example from https://www.python.org/downloads/), ",
             "then run install_esfs(python = \"<path to python>\").", call. = FALSE)
      }
      reticulate::virtualenv_create(envname, python = python, packages = NULL)
    }
    reticulate::virtualenv_install(envname, packages = packages)
    if (.apple_silicon()) {
      message(.numba_note)
      reticulate::virtualenv_install(envname, packages = .numba_fix)
    }
  }
  python_path <- tryCatch(
    if (method == "conda") reticulate::conda_python(envname) else reticulate::virtualenv_python(envname),
    error = function(e) NA_character_)
  if (!is.na(python_path) && .python_has_esfs(python_path)) {
    message("\nesfs is installed in the ", method, " environment '", envname, "'.\n",
            if (identical(envname, "r-esfs")) {
              "Restart R. SeuratESFS will use this environment automatically."
            } else {
              paste0("Restart R, then select it before the first SeuratESFS call with ",
                     if (method == "conda") "reticulate::use_condaenv" else "reticulate::use_virtualenv",
                     "(\"", envname, "\").")
            })
  } else {
    warning("The environment '", envname, "' was built but esfs cannot be found in it. ",
            "Look at the installation messages above.", call. = FALSE)
  }
  invisible(envname)
}

#' Show or switch the ESFS backend
#'
#' `esfs` calculates the ES matrices on the CPU, on an NVIDIA GPU (CUDA) or on an Apple Silicon
#' GPU (MLX), depending on which Python packages are installed.
#'
#' @param backend `NULL` to show the backend in use, or one of `"cpu"`, `"gpu"`, `"mlx"`.
#'
#' @return A sentence describing the backend in use.
#' @examples
#' \dontrun{
#' ESFSBackend()
#' ESFSBackend("cpu")
#' }
#' @export
ESFSBackend <- function(backend = NULL) {
  bridge <- .bridge()
  info <- bridge$set_backend(backend %||% "auto")
  if (is.null(backend)) info else invisible(info)
}

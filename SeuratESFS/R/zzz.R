# Package state. `sessions` maps a session id to the Python object that holds the AnnData.
.state <- new.env(parent = emptyenv())
.state$sessions <- new.env(parent = emptyenv())
.state$bridge <- NULL
.state$declared <- NULL

.onLoad <- function(libname, pkgname) {
  .declare_python()
}

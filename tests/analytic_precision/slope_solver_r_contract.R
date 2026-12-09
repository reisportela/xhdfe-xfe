# Rscript --vanilla slope_solver_r_contract.R <candidate lib> <synthetic CSV>
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
lib <- normalizePath(args[1], mustWork = TRUE)
suppressPackageStartupMessages(library(xhdfe, lib.loc = lib))
dll <- normalizePath(getLoadedDLLs()[["xhdfe"]][["path"]])
stopifnot(dll == file.path(lib, "xhdfe", "libs", "xhdfe.so"))
d <- read.csv(args[2])
stopifnot(nrow(d) == 1333L, identical(names(d), c("w","t","f","s","h","h_near","y","x1","x2","x3","x4")))
Sys.unsetenv(grep("^XHDFE_", names(Sys.getenv()), value = TRUE))
Sys.setenv(XHDFE_EXPERIMENT_SLOPE_DIRECT = "1",
           XHDFE_ABSORPTION_CACHE_MODE = "off", XHDFE_FE_STRUCTURE_MODE = "off",
           XHDFE_MOBILITY_MODE = "off")
controls <- list(threads = 4L, backend = "cpu",
                 ssc = list(ssc_k_adj = FALSE, ssc_g_adj = TRUE, ssc_g_df = "conventional"))
x <- as.matrix(d[c("x1", "x2", "x3", "x4")])
matrix_fit <- function(...) {
  input <- list(y = d$y, X = x, fes = list(d$w, d$t, d$f, d$f),
                cluster = list(d$w, d$f),
                slopes = list(list(fe = 3L, values = d$s, intercept = TRUE),
                              list(fe = 4L, values = d$h)))
  do.call(xhdfe_fit, c(input, controls, list(...)))
}
formula_fit <- function(...) {
  input <- list(fml = y ~ x1 + x2 + x3 + x4 | w + t + f[s, h], data = d, cluster = ~w + f)
  do.call(xhdfe, c(input, controls, list(...)))
}
for (mode in c("off", "schur", "network", "direct", NA_character_)) {
  request <- if (is.na(mode)) NULL else mode
  m <- matrix_fit(slope_solver = request)
  f <- formula_fit(slope_solver = request)
  expected <- if (is.na(mode)) "direct" else mode
  source <- if (is.na(mode)) "environment" else "option"
  for (out in list(m, f)) {
    stopifnot(out$slope_solver_request == expected, out$slope_solver_source == source,
              isTRUE(out$converged), isTRUE(out$precision_certified), !out$gpu_used,
              out$threads_used == 4, out$nobs == 1332,
              identical(as.integer(out$sample), which(d$w != max(d$w))))
    if (expected == "off") {
      stopifnot(out$slope_solver_status == "off", out$slope_solver_used == "none",
                !out$slope_solver_scores_used, !out$slope_solver_csr_owner_used)
    } else {
      stopifnot(out$absorption_method_code == 9L, out$slope_solver_status == "accepted",
                out$slope_solver_used == expected,
                out$slope_solver_scores_used == !is.na(mode), out$slope_solver_csr_owner_used == !is.na(mode))
    }
  }
  stopifnot(identical(unname(m$coefficients), unname(f$coefficients)),
            identical(unname(m$vcov), unname(f$vcov)))
}
no_helpers <- formula_fit(slope_solver = "schur", slope_scores = FALSE, slope_csr_owner = FALSE)
stopifnot(no_helpers$slope_solver_used == "schur",
          !no_helpers$slope_solver_scores_used, !no_helpers$slope_solver_csr_owner_used)

native <- get(".xhdfe_cpp_fit", asNamespace("xhdfe"))
raw_fit <- function(...) native(d$y, x, list(as.integer(d$w), as.integer(d$t)), NULL,
                              NULL, NULL, integer(), list(), NULL, NULL, "mean",
                              c(list(num_threads = 4L), list(...)))
bad <- list(
  # "auto" is a request since G7 stage 3; its capitalised form is not.
  slope_solver = list("", "Auto", NA_character_, c("off", "schur"), matrix("off"), factor("off"), 1L, NaN),
  slope_scores = list("on", NA, c(TRUE, FALSE), matrix(FALSE), 0L, NaN),
  slope_csr_owner = list("off", NA, c(TRUE, FALSE), matrix(TRUE), 1L, NaN)
)
n_bad <- 0L
for (entry in list(matrix_fit, formula_fit, raw_fit)) {
  for (key in names(bad)) {
    for (value in bad[[key]]) {
      result <- tryCatch(do.call(entry, setNames(list(value), key)), error = conditionMessage)
      stopifnot(is.character(result), grepl(key, result, fixed = TRUE))
      n_bad <- n_bad + 1L
    }
  }
}
cat("F1_R_CONTRACT_PASS", n_bad, "invalid requests;", dll, "\n")

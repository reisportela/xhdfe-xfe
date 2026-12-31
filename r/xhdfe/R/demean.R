# Within-transform (partialling out) without running the regression.

#' Within-transform variables (partialling out fixed effects)
#'
#' Applies the xhdfe absorber to a set of variables without running the
#' final regression, exposing the core's \code{partial_out} entry point.
#' This is the analogue of \code{fixest::demean()}, with the full xhdfe
#' grammar: multiple dimensions, combined effects \code{f1^f2}, and
#' heterogeneous slopes \code{fe[x]} / \code{fe[[x]]}.
#'
#' @param fml a formula \code{y ~ x1 + x2 | fe1 + fe2}; every variable to
#'   the left of the \code{|} (response and regressors alike) is transformed.
#'   No IV part is accepted.
#' @param data,weights as in \code{\link{xhdfe}}.
#' @param tol,maxiter,tolerance_mode,absorption_method,symmetric_sweep,backend
#'   absorber controls, as in \code{\link{xhdfe}}. An explicit
#'   \code{backend = "cuda"} requires a device result or a certified CPU
#'   restart. The regression's \code{weighted_cpu_route} option applies only
#'   to regression fits.
#' @param threads OpenMP thread request. Must be one nonnegative integer;
#'   \code{0} selects the automatic policy, while a positive request is
#'   limited only by runtime-visible processor capacity.
#' @param drop_singletons defaults to \code{FALSE} here (transform-only use
#'   normally wants all rows kept), unlike \code{xhdfe()}.
#' @return An object of class \code{xhdfe_demean}: a list with
#'   \code{demeaned} (matrix of transformed columns, one per variable),
#'   \code{rows} (the input rows present in \code{demeaned}, after NA
#'   filtering and, when \code{drop_singletons = TRUE}, singleton dropping),
#'   \code{num_singletons}, \code{fe_labels}, \code{fe_num_levels},
#'   \code{iterations}, \code{converged}, \code{abs_residual},
#'   \code{abs_residual_rel}, \code{krylov_internal_tolerance},
#'   \code{krylov_max_final_backward_error}, \code{krylov_max_condition},
#'   \code{krylov_max_condition_times_backward_error}, \code{precision_certified},
#'   \code{absorption_method_used}, \code{schwarz_used}, \code{mlsmr_used},
#'   \code{gpu_used}, \code{gpu_attempted}, \code{gpu_status},
#'   \code{cuda_tail_code}, \code{cuda_tail}, \code{cuda_tail_source} and
#'   \code{threads_used}. The CUDA-tail fields identify the completion route
#'   and the input to CPU MLSMR when it completed the projection.
#'   The relative absorption diagnostic is
#'   the maximum \eqn{\|D'W\widetilde v\|_2 /
#'   (\|D'W\|_F\|v\|_2)} across transformed columns.
#' @examples
#' d <- data.frame(f1 = rep(1:25, 20), f2 = rep(1:20, each = 25))
#' d$x <- rnorm(500); d$y <- d$x + d$f1 / 10 + d$f2 / 5 + rnorm(500)
#' dm <- xhdfe_demean(y ~ x | f1 + f2, d)
#' # regression on the transformed data reproduces the within estimate:
#' coef(lm(dm$demeaned[, "y"] ~ 0 + dm$demeaned[, "x"]))
#' @seealso \code{\link{xhdfe}}
#' @name xhdfe_demean
xhdfe_demean <- function(fml, data = NULL, weights = NULL,
                         tol = 1e-8, maxiter = 100000,
                         tolerance_mode = "reghdfe-comparable",
                         absorption_method = "auto",
                         symmetric_sweep = FALSE,
                         drop_singletons = FALSE,
                         threads = 0,
                         backend = c("default", "cpu", "cuda", "metal")) {
  backend <- match.arg(backend)
  if (length(threads) != 1L || !is.numeric(threads) ||
      is.logical(threads) || is.na(threads) ||
      !is.finite(threads) || threads < 0 ||
      threads != floor(threads)) {
    stop("threads must be one nonnegative integer", call. = FALSE)
  }
  check_flags(list(drop_singletons = drop_singletons, symmetric_sweep = symmetric_sweep))
  env <- environment(fml)
  if (is.null(env)) env <- parent.frame()
  spec <- split_xhdfe_formula(fml)
  if (!is.null(spec$endogenous)) {
    stop("xhdfe_demean() takes no IV part", call. = FALSE)
  }
  if (is.null(spec$fe)) {
    stop("xhdfe_demean() requires a fixed-effects part: vars ~ 1 | fe1 + fe2 ",
         "or y ~ x | fe", call. = FALSE)
  }

  # All variables on the left of `|` (LHS and RHS alike) are transformed.
  lhs_vars <- eval(spec$lhs, data, env)
  rhs_fml <- stats::as.formula(call("~", spec$regressors), env = env)
  tf <- stats::terms(rhs_fml, data = data)
  mf <- stats::model.frame(tf, data = data, na.action = stats::na.pass)
  X <- stats::model.matrix(tf, mf)
  int_col <- match("(Intercept)", colnames(X))
  if (!is.na(int_col)) X <- X[, -int_col, drop = FALSE]

  require_numeric(lhs_vars, "response")
  y <- as.numeric(lhs_vars)
  n_input <- length(y)

  fe_raw <- list(); slope_meta <- list(); fe_labels <- character(0)
  for (term in split_plus_terms(spec$fe)) {
    parsed <- parse_fe_term(term)
    ids <- eval_fe_expr(parsed$fe_expr, data, env, estimation = TRUE)
    if (length(ids) != n_input) stop("fixed effect has wrong length", call. = FALSE)
    if (length(parsed$slopes) == 0L) {
      fe_raw[[length(fe_raw) + 1L]] <- ids
      fe_labels <- c(fe_labels, parsed$label)
    } else {
      for (j in seq_along(parsed$slopes)) {
        values <- eval(parsed$slopes[[j]], data, env)
        if (!is.numeric(values) || length(values) != n_input) {
          stop("slope value must be numeric and have length n", call. = FALSE)
        }
        fe_raw[[length(fe_raw) + 1L]] <- ids
        slope_meta[[length(slope_meta) + 1L]] <-
          list(fe_index = length(fe_raw),
               values = as.numeric(values),
               include_intercept = parsed$include_intercept && j == 1L)
        fe_labels <- c(fe_labels, parsed$label)
      }
    }
  }

  if (inherits(weights, "formula")) {
    wenv <- environment(weights)
    if (is.null(wenv)) wenv <- env
    weights <- eval(weights[[length(weights)]], data, wenv)
  } else if (is.character(weights) && length(weights) == 1L &&
             !is.null(data) && weights %in% names(data)) {
    weights <- data[[weights]]
  }
  if (!is.null(weights)) {
    if (!is.numeric(weights) || length(weights) != n_input) {
      stop("`weights` must be a numeric vector with one entry per observation",
           call. = FALSE)
    }
  }

  ok <- !is.na(y) & stats::complete.cases(X)
  for (v in fe_raw) ok <- ok & !is.na(v)
  for (s in slope_meta) ok <- ok & !is.na(s$values)
  if (!is.null(weights)) ok <- ok & !is.na(weights)
  rows_used <- which(ok)

  fes_use <- lapply(fe_raw, sample_ids, rows = rows_used, label = "fixed effect")
  slopes_use <- lapply(slope_meta, function(s) {
    list(fe_index = s$fe_index - 1L, values = s$values[rows_used],
         include_intercept = s$include_intercept)
  })

  opts <- list(tol = tol, max_iter = integer_arg(maxiter, "maxiter", minimum = 0L),
               tolerance_mode = tolerance_mode,
               absorption_method = absorption_method,
               symmetric_sweep = isTRUE(symmetric_sweep),
               drop_singletons = isTRUE(drop_singletons),
               num_threads = as.integer(threads),
               se_type = "unadjusted")

  res <- run_with_backend(backend, function() {
    .xhdfe_cpp_partial_out(y[rows_used], X[rows_used, , drop = FALSE],
                           fes_use,
                           if (is.null(weights)) NULL
                           else numeric_weights(weights[rows_used]),
                           slopes_use, opts)
  })

  if (!isTRUE(res$converged) || !isTRUE(res$precision_certified)) {
    stop("xhdfe: within-transform did not pass convergence and precision checks; ",
         "no transformed data returned", call. = FALSE)
  }

  out_mat <- cbind(res$y_tilde, res$X_tilde)
  colnames(out_mat) <- c(deparse1(spec$lhs), colnames(X))
  # With drop_singletons = TRUE the core removes rows; realign `rows` to the
  # rows actually present in `demeaned` (identity map otherwise).
  if (length(res$sample_index0) != nrow(out_mat) || anyNA(res$sample_index0) ||
      any(res$sample_index0 < 0L | res$sample_index0 >= length(rows_used)) ||
      anyDuplicated(res$sample_index0)) {
    stop("xhdfe: within-transform sample mapping is invalid; no transformed data returned",
         call. = FALSE)
  }
  rows_used <- rows_used[res$sample_index0 + 1L]
  structure(list(demeaned = out_mat,
                 rows = rows_used,
                 num_singletons = res$num_singletons,
                 fe_labels = fe_labels,
                 fe_num_levels = res$fe_num_levels,
                 iterations = res$iterations,
                 converged = res$converged,
                 abs_residual = res$abs_residual,
                 abs_residual_rel = res$abs_residual_rel,
                 krylov_internal_tolerance = res$krylov_internal_tolerance,
                 krylov_max_final_backward_error = res$krylov_max_final_backward_error,
                 krylov_max_condition = res$krylov_max_condition,
                 krylov_max_condition_times_backward_error =
                   res$krylov_max_condition_times_backward_error,
                 slope_block_checked = res$slope_block_checked,
                 slope_block_residual_rel = res$slope_block_residual_rel,
                 slope_block_frobenius_rel = res$slope_block_frobenius_rel,
                 slope_block_rms_rel = res$slope_block_rms_rel,
                 slope_block_max_rel = res$slope_block_max_rel,
                 slope_block_skipped_max_rel = res$slope_block_skipped_max_rel,
                 slope_certificate_worst_fe = res$slope_certificate_worst_fe,
                 slope_certificate_worst_moment = res$slope_certificate_worst_moment,
                 slope_accuracy_retry_stages = res$slope_accuracy_retry_stages,
                 slope_accuracy_retry_iterations = res$slope_accuracy_retry_iterations,
                 slope_internal_tolerance = res$slope_internal_tolerance,
                 precision_certified = res$precision_certified,
                 absorption_method_used = res$absorption_method_used,
                 schwarz_used = res$schwarz_used,
                 mlsmr_used = res$mlsmr_used,
                 gpu_used = res$gpu_used,
                 gpu_attempted = res$gpu_attempted,
                 gpu_status = gpu_status_label(res$gpu_status_code),
                 cuda_tail_code = res$cuda_tail_code,
                 cuda_tail = res$cuda_tail,
                 cuda_tail_source = cuda_tail_source(res$cuda_tail),
                 threads_used = res$threads_used),
            class = "xhdfe_demean")
}

print.xhdfe_demean <- function(x, ...) {
  cat("xhdfe within-transform:", ncol(x$demeaned), "columns,",
      nrow(x$demeaned), "rows\n")
  legacy_tail <- legacy_cuda_tail(x)
  cat(sprintf("Absorbed: %s | %s in %d iterations%s\n",
              paste(x$fe_labels, collapse = ", "),
              ifelse(x$converged, "converged", "NOT converged"),
              x$iterations,
              if (isTRUE(x$gpu_used) && !legacy_tail) " (GPU)" else ""))
  if (identical(x$gpu_status, "cpu_restart_after_cuda")) {
    cat("Note: CPU MLSMR restarted absorption from the original data after the CUDA attempt.\n")
  } else if (identical(x$cuda_tail_source, "cuda_sweeps")) {
    cat("Note: CUDA sweeps contributed to absorption. CPU MLSMR completed the projection.\n")
  } else if (legacy_tail) {
    cat("Note: CPU MLSMR completed absorption. The source of its input is unavailable in this stored result.\n")
  }
  invisible(x)
}

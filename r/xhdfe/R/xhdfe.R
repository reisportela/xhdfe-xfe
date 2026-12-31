# Main user-facing estimator: formula interface.

xhdfe <- function(fml, data = NULL,
                  vcov = NULL, cluster = NULL,
                  weights = NULL, weights_type = c("analytic", "frequency", "importance", "probability"),
                  subset = NULL,
                  group = NULL, individual = NULL, aggregation = "mean",
                  save_fe = FALSE, groupvar = FALSE,
                  tol = 1e-8, maxiter = 100000,
                  tolerance_mode = "reghdfe-comparable",
                  convergence = "auto", check_interval = 1,
                  absorption_method = "auto", symmetric_sweep = FALSE,
                  jacobi_relaxation = 0,
                  fe_tolerance = 1e-6, fe_recovery_method = "hybrid",
                  drop_singletons = TRUE, keep_singletons = NULL,
                  dof = NULL, ssc = NULL, stats_style = "reghdfe",
                  level = 95,
                  threads = 0, default_threads = 0, max_threads = 0,
                  min_parallel_rows = 20000, target_rows_per_thread = 0,
                  backend = c("default", "cpu", "cuda", "metal"),
                  na.action = c("omit", "fail"),
                  reduced_pcg = NULL, reduced_pcg_cuda = NULL,
                  weighted_cpu_route = FALSE, reduced_pcg_apply_fine = NULL,
                  slope_solver = NULL, slope_scores = NULL, slope_csr_owner = NULL,
                  reduced_pcg_joint = NULL, reduced_pcg_runs = NULL,
                  reduced_pcg_split = NULL) {
  cl <- match.call()
  subset_expr <- substitute(subset)
  backend <- match.arg(backend)
  weights_type <- match.arg(weights_type)
  if (weights_type %in% c("importance", "probability") && is.null(weights)) {
    stop("weights_type requires weights", call. = FALSE)
  }
  na.action <- match.arg(na.action)
  env <- environment(fml)
  if (is.null(env)) env <- parent.frame()

  spec <- split_xhdfe_formula(fml)

  # ---- dependent variable -------------------------------------------------
  y <- eval(spec$lhs, data, env)
  if (!is.numeric(y)) stop("the dependent variable must be numeric", call. = FALSE)
  n_input <- length(y)
  y <- as.numeric(y)

  # ---- regressor design ---------------------------------------------------
  tf <- regressor_terms(spec, data, env)
  fit_intercept <- attr(tf, "intercept") == 1L
  mf <- stats::model.frame(tf, data = data, na.action = stats::na.pass)
  offset <- stats::model.offset(mf)
  X <- stats::model.matrix(tf, mf)
  xlevels <- stats::.getXlevels(tf, mf)
  contrasts_fit <- attr(X, "contrasts")
  int_col <- match("(Intercept)", colnames(X))
  if (!is.na(int_col)) X <- X[, -int_col, drop = FALSE]
  coef_names <- colnames(X)

  # ---- IV parts -----------------------------------------------------------
  endogenous_idx <- integer(0)
  Z <- NULL
  endo_tf <- NULL
  endo_xlevels <- NULL
  endo_contrasts <- NULL
  if (!is.null(spec$endogenous)) {
    endo_fml <- stats::as.formula(call("~", spec$endogenous), env = env)
    endo_tf <- stats::terms(endo_fml, data = data)
    endo_mf <- stats::model.frame(endo_tf, data = data,
                                  na.action = stats::na.pass)
    Xe <- stats::model.matrix(endo_tf, endo_mf)
    endo_contrasts <- attr(Xe, "contrasts")
    endo_xlevels <- stats::.getXlevels(endo_tf, endo_mf)
    ic <- match("(Intercept)", colnames(Xe))
    if (!is.na(ic)) Xe <- Xe[, -ic, drop = FALSE]
    endogenous_idx <- ncol(X) + seq_len(ncol(Xe))  # 1-based, converted below
    X <- cbind(X, Xe)
    coef_names <- c(coef_names, colnames(Xe))

    inst_fml <- stats::as.formula(call("~", spec$instruments), env = env)
    inst_tf <- stats::terms(inst_fml, data = data)
    Z <- stats::model.matrix(inst_tf,
                             stats::model.frame(inst_tf, data = data,
                                                na.action = stats::na.pass))
    ic <- match("(Intercept)", colnames(Z))
    if (!is.na(ic)) Z <- Z[, -ic, drop = FALSE]
  }
  if (nrow(X) != n_input) {
    stop("regressors and dependent variable have different lengths", call. = FALSE)
  }

  # ---- fixed effects and heterogeneous slopes -----------------------------
  fe_raw <- list()        # raw id vectors, one per absorbed dimension
  slope_meta <- list()    # list(fe_index (1-based), values, include_intercept)
  fe_labels <- character(0)
  fe_has_intercept <- logical(0)
  if (!is.null(spec$fe)) {
    for (term in split_plus_terms(spec$fe)) {
      parsed <- parse_fe_term(term)
      ids <- eval_fe_expr(parsed$fe_expr, data, env, estimation = TRUE)
      if (length(ids) != n_input) {
        stop("fixed effect `", deparse1(parsed$fe_expr),
             "` has the wrong length", call. = FALSE)
      }
      if (length(parsed$slopes) == 0L) {
        fe_raw[[length(fe_raw) + 1L]] <- ids
        fe_has_intercept <- c(fe_has_intercept, TRUE)
        fe_labels <- c(fe_labels, parsed$label)
      } else {
        # One absorbed dimension per slope variable, all on the same carrier
        # ids; the intercept (if any) rides on the first term. This matches
        # Stata's absorb(fe##c.x1 fe#c.x2 ...) expansion.
        for (j in seq_along(parsed$slopes)) {
          values <- eval(parsed$slopes[[j]], data, env)
          if (!is.numeric(values) || length(values) != n_input) {
            stop("slope variable `", deparse1(parsed$slopes[[j]]),
                 "` must be numeric with the same length as the data",
                 call. = FALSE)
          }
          fe_raw[[length(fe_raw) + 1L]] <- ids
          include_int <- parsed$include_intercept && j == 1L
          fe_has_intercept <- c(fe_has_intercept, include_int)
          slope_meta[[length(slope_meta) + 1L]] <-
            list(fe_index = length(fe_raw), values = as.numeric(values),
                 include_intercept = include_int,
                 shares_intercept = parsed$include_intercept && j > 1L)
          fe_labels <- c(fe_labels,
                         paste0(deparse1(parsed$fe_expr),
                                if (include_int) "[" else "[[",
                                deparse1(parsed$slopes[[j]]),
                                if (include_int) "]" else "]]"))
        }
      }
    }
  }

  # ---- clusters -----------------------------------------------------------
  if (inherits(vcov, "formula")) {
    if (!is.null(cluster)) {
      stop("supply the clusters either through `vcov` or `cluster`, not both",
           call. = FALSE)
    }
    cluster <- vcov
    vcov <- "cluster"
  }
  cluster_list <- normalize_cluster_spec(cluster, data, env)
  se_type <- resolve_vcov(vcov, length(cluster_list) > 0L)
  if (weights_type == "probability" && se_type == "unadjusted") {
    if (!is.null(vcov)) stop("probability weights require robust or clustered inference", call. = FALSE)
    se_type <- "robust"
  }
  cluster_names <- names(cluster_list)
  for (v in cluster_list) {
    if (length(v) != n_input) stop("cluster variable has the wrong length", call. = FALSE)
  }

  # ---- weights ------------------------------------------------------------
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

  # ---- group / individual -------------------------------------------------
  eval_id_arg <- function(arg, label) {
    if (is.null(arg)) return(NULL)
    if (inherits(arg, "formula")) {
      aenv <- environment(arg)
      if (is.null(aenv)) aenv <- env
      arg <- eval(arg[[length(arg)]], data, aenv)
    }
    else if (is.character(arg) && length(arg) == 1L && !is.null(data) &&
             arg %in% names(data)) arg <- data[[arg]]
    if (length(arg) != n_input) {
      stop("`", label, "` has the wrong length", call. = FALSE)
    }
    arg
  }
  group_raw <- eval_id_arg(group, "group")
  individual_raw <- eval_id_arg(individual, "individual")
  if (!is.null(individual_raw) && is.null(group_raw)) {
    stop("`individual` requires `group`", call. = FALSE)
  }

  # ---- subset / NA handling ----------------------------------------------
  keep <- rep(TRUE, n_input)
  if (!is.null(subset_expr)) {
    sub <- eval(subset_expr, data, parent.frame())
    if (is.logical(sub)) {
      keep <- keep & !is.na(sub) & sub
    } else {
      keep <- rep(FALSE, n_input)
      keep[sub] <- TRUE
    }
  }
  ok <- !is.na(y) & stats::complete.cases(X)
  if (!is.null(offset)) ok <- ok & !is.na(offset)
  if (!is.null(Z)) ok <- ok & stats::complete.cases(Z)
  for (v in fe_raw) ok <- ok & !is.na(v)
  for (s in slope_meta) ok <- ok & !is.na(s$values)
  for (v in cluster_list) ok <- ok & !is.na(v)
  if (!is.null(weights)) ok <- ok & !is.na(weights)
  if (!is.null(group_raw)) ok <- ok & !is.na(group_raw)
  if (!is.null(individual_raw)) ok <- ok & !is.na(individual_raw)
  if (na.action == "fail" && any(keep & !ok)) {
    stop("missing values in the estimation variables (na.action = \"fail\")",
         call. = FALSE)
  }
  keep <- keep & ok
  rows_used <- which(keep)
  if (length(rows_used) == 0L) stop("no observations", call. = FALSE)

  subset_vec <- function(v) if (is.null(v)) NULL else v[rows_used]

  y_use <- y[rows_used]
  if (!is.null(offset)) y_use <- y_use - offset[rows_used]
  X_use <- X[rows_used, , drop = FALSE]
  Z_use <- if (is.null(Z)) NULL else Z[rows_used, , drop = FALSE]
  fes_use <- lapply(fe_raw, sample_ids, rows = rows_used, label = "fixed effect")
  clusters_use <- lapply(cluster_list, sample_ids, rows = rows_used, label = "cluster")
  weights_use <- if (is.null(weights)) NULL else numeric_weights(weights[rows_used])
  slopes_use <- lapply(slope_meta, function(s) {
    list(fe_index = s$fe_index - 1L,  # 0-based for the C++ layer
         values = s$values[rows_used],
         include_intercept = s$include_intercept,
         shares_intercept = s$shares_intercept)
  })
  group_use <- if (is.null(group_raw)) NULL else to_ids(subset_vec(group_raw), "group")
  individual_use <- if (is.null(individual_raw)) NULL else
    to_ids(subset_vec(individual_raw), "individual")

  # The core requires the individual ids to also appear among the absorbed
  # dimensions; Stata appends them (last) automatically -- mirror that.
  if (!is.null(individual_use)) {
    already <- any(vapply(fes_use, function(f) identical(f, individual_use), TRUE))
    if (!already) {
      fes_use[[length(fes_use) + 1L]] <- individual_use
      fe_has_intercept <- c(fe_has_intercept, TRUE)
      fe_labels <- c(fe_labels, "individual")
    }
  }

  opts <- build_opts(se_type, tol, maxiter, check_interval, convergence,
                     fit_intercept, threads, default_threads, max_threads,
                     min_parallel_rows, target_rows_per_thread,
                     drop_singletons, keep_singletons, save_fe,
                     symmetric_sweep, absorption_method, jacobi_relaxation,
                     level, dof, ssc, tolerance_mode, fe_tolerance,
                     fe_recovery_method, stats_style, weights_type, groupvar,
                     reduced_pcg = reduced_pcg, reduced_pcg_cuda = reduced_pcg_cuda,
                     weighted_cpu_route = weighted_cpu_route,
                     reduced_pcg_apply_fine = reduced_pcg_apply_fine,
                     slope_solver = slope_solver, slope_scores = slope_scores,
                     slope_csr_owner = slope_csr_owner,
                     reduced_pcg_joint = reduced_pcg_joint, reduced_pcg_runs = reduced_pcg_runs,
                     reduced_pcg_split = reduced_pcg_split)

  res <- run_with_backend(backend, function() {
    .xhdfe_cpp_fit(y_use, X_use, fes_use, weights_use, clusters_use,
                   Z_use, as.integer(endogenous_idx - 1L), slopes_use,
                   group_use, individual_use, aggregation, opts)
  })

  out <- finalize_xhdfe(res, coef_names, n_input, rows_used, cl, level,
                        backend, se_type, cluster_names, fe_labels,
                        tolerance_mode, stats_style = stats_style,
                        model_has_cons = isTRUE(fit_intercept) || any(fe_has_intercept),
                        weights_sum = if (is.null(weights_use) ||
                                          length(res$sample_index0) == 0L) NULL
                                      else sum(weights_use[res$sample_index0 + 1L]),
                        X_used = X_use, y_used = y_use, grouped_fit = !is.null(group_use))
  if (!is.null(offset)) {
    out$offset <- offset
    out$xb_cache[out$sample] <- out$xb_cache[out$sample] + offset[out$sample]
    out$y_cache[out$sample] <- y[out$sample]
  }
  out$fml <- fml
  out$terms <- attr(mf, "terms")
  out$terms_endo <- if (is.null(endo_tf)) NULL else attr(endo_mf, "terms")
  out$xlevels <- c(xlevels, endo_xlevels)
  out$contrasts <- contrasts_fit
  out$contrasts_endo <- endo_contrasts
  out$data_name <- deparse1(substitute(data))
  out$weights_type <- if (is.null(weights)) NULL else weights_type
  out$group_name <- if (!is.null(group)) deparse1(substitute(group)) else NULL
  out$individual_name <- if (!is.null(individual)) deparse1(substitute(individual)) else NULL
  out$aggregation <- if (!is.null(group)) aggregation else NULL
  out
}

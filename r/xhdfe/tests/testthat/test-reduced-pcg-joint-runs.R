# reduced_pcg_joint, reduced_pcg_runs and reduced_pcg_split: the joint factor of the CPU reduced-system tier, its
# product through the runs of consecutive periods and its experimental short-effect operator, as requests of the fit
# (the Python interface has the three). On data too small for any of them to act, what is checked is that the
# arguments exist, reach the core, refuse what is not NULL, TRUE or FALSE, and change nothing; on the periodic grid
# of tests/reduced_pcg_runs_unit.cpp (package H, 15dec2026), that the runs act through this interface.

set.seed(20261215)
jr_n <- 6000
jr_dd <- data.frame(
  f1 = sample.int(300, jr_n, replace = TRUE),
  f2 = sample.int(40, jr_n, replace = TRUE),
  x1 = rnorm(jr_n)
)
jr_dd$y <- 0.5 * jr_dd$x1 + rnorm(300)[jr_dd$f1] + rnorm(40)[jr_dd$f2] + rnorm(jr_n)

test_that("reduced_pcg_joint, reduced_pcg_runs and reduced_pcg_split accept NULL, TRUE and FALSE, in both interfaces", {
  ref <- xhdfe(y ~ x1 | f1 + f2, jr_dd)
  X <- cbind(x1 = jr_dd$x1)
  fes <- list(f1 = jr_dd$f1, f2 = jr_dd$f2)
  ref_fit <- xhdfe_fit(jr_dd$y, X, fes)
  for (value in list(NULL, TRUE, FALSE)) {
    joint <- xhdfe(y ~ x1 | f1 + f2, jr_dd, reduced_pcg_joint = value)
    expect_identical(coef(joint), coef(ref))
    expect_identical(vcov(joint), vcov(ref))
    runs <- xhdfe(y ~ x1 | f1 + f2, jr_dd, reduced_pcg_runs = value)
    expect_identical(coef(runs), coef(ref))
    expect_identical(vcov(runs), vcov(ref))
    split <- xhdfe(y ~ x1 | f1 + f2, jr_dd, reduced_pcg_split = value)
    expect_identical(coef(split), coef(ref))
    expect_identical(vcov(split), vcov(ref))
    all3 <- xhdfe_fit(jr_dd$y, X, fes, reduced_pcg_joint = value, reduced_pcg_runs = value,
                      reduced_pcg_split = value)
    expect_identical(coef(all3), coef(ref_fit))
    expect_identical(vcov(all3), vcov(ref_fit))
  }
})

test_that("reduced_pcg_joint, reduced_pcg_runs and reduced_pcg_split refuse any other value", {
  for (bad in list("on", 1, NA, c(TRUE, FALSE), logical(0))) {
    expect_error(xhdfe(y ~ x1 | f1 + f2, jr_dd, reduced_pcg_joint = bad),
                 "reduced_pcg_joint must be NULL, TRUE or FALSE")
    expect_error(xhdfe(y ~ x1 | f1 + f2, jr_dd, reduced_pcg_runs = bad),
                 "reduced_pcg_runs must be NULL, TRUE or FALSE")
    expect_error(xhdfe(y ~ x1 | f1 + f2, jr_dd, reduced_pcg_split = bad),
                 "reduced_pcg_split must be NULL, TRUE or FALSE")
  }
})

test_that("the options list carries the three requests only when they are given", {
  opts <- function(...) {
    xhdfe:::build_opts("unadjusted", 1e-8, 1000, 1, "auto", TRUE, 0, 0, 0, 20000, 0, TRUE, NULL, FALSE, FALSE,
                       "auto", 0, 95, NULL, NULL, "reghdfe-comparable", 1e-6, "hybrid", "reghdfe", "analytic",
                       FALSE, ...)
  }
  expect_null(opts()$reduced_pcg_joint)
  expect_null(opts()$reduced_pcg_runs)
  expect_null(opts()$reduced_pcg_split)
  expect_identical(opts(reduced_pcg_joint = FALSE)$reduced_pcg_joint, FALSE)
  expect_identical(opts(reduced_pcg_runs = FALSE)$reduced_pcg_runs, FALSE)
  expect_identical(opts(reduced_pcg_split = TRUE)$reduced_pcg_split, TRUE)
  expect_null(opts(reduced_pcg_runs = TRUE)$reduced_pcg_joint)
  expect_null(opts(reduced_pcg_runs = TRUE)$reduced_pcg_split)
})

# The periodic grid (128 x 24 firms, 256 months, two workers per initial firm, one change of firm at month 128;
# 1 572 864 rows): the joint factor's probe closes with "budget" and the runs act. Where they act, the last digits
# change within the precision of the mode; FALSE gives the earlier order of the sums.
jr_grid <- function(months = 256L, A = 128L, Bn = 24L, per_firm = 2L) {
  set.seed(20261215)
  half <- months %/% 2L
  a <- rep(seq.int(0L, A - 1L), each = Bn)
  b <- rep(seq.int(0L, Bn - 1L), times = A)
  f0 <- a * Bn + b
  parts <- lapply(seq.int(0L, per_firm - 1L), function(j) {
    a1 <- if (j == 1L) a else (a + 1L) %% A
    b1 <- if (j == 0L) b else (b + 1L) %% Bn
    f1 <- a1 * Bn + b1
    t <- rep(seq.int(0L, months - 1L), times = length(f0))
    data.frame(w = rep(f0 * per_firm + j, each = months), t = t,
               f = ifelse(t < half, rep(f0, each = months), rep(f1, each = months)))
  })
  d <- do.call(rbind, parts)
  d <- d[order(d$w, d$t), ]
  s <- ifelse(d$f %/% Bn < A %/% 2L, 1, -1)
  u <- ifelse(d$t < half, 1, -1)
  x1 <- ifelse((d$f %% Bn + d$t) %% 2L == 0L, 1, -1) + ifelse(d$w %% per_firm == 0L, s * u, 0)
  rest <- matrix(rnorm(nrow(d) * 4L), ncol = 4L)
  X <- cbind(x1 = x1, x2 = rest[, 1], x3 = rest[, 2], x4 = rest[, 3], x5 = rest[, 4])
  y <- 0.5 * x1 - 0.3 * rest[, 1] + 0.2 * rest[, 2] + 0.1 * rest[, 3] - 0.05 * rest[, 4] + rnorm(nrow(d))
  list(y = y, X = X, fes = list(w = d$w, f = d$f, t = d$t))
}

test_that("the runs act through xhdfe_fit() on the periodic grid, within the precision of the mode", {
  g <- jr_grid()
  fit <- function(...) xhdfe_fit(g$y, g$X, g$fes, cluster = g$fes$w, threads = 8, ...)
  started <- proc.time()[["elapsed"]]
  on <- fit()
  off <- fit(reduced_pcg_runs = FALSE)
  asked <- fit(reduced_pcg_runs = TRUE)
  split <- fit(reduced_pcg_split = TRUE)
  message(sprintf("periodic grid: %d rows, four fits in %.1f s", length(g$y), proc.time()[["elapsed"]] - started))
  # The runs acted: the order of the sums changed.
  expect_false(identical(coef(on), coef(off)))
  expect_lte(max(abs(coef(on) - coef(off)) / pmax(1, abs(coef(off)))), 1e-9)
  scale <- sqrt(outer(diag(vcov(off)), diag(vcov(off))))
  expect_lte(max(abs(vcov(on) - vcov(off)) / scale), 1e-8)
  # TRUE is the default. A fit that asks for the short-effect operator keeps the runs out (their admission rule), and
  # 256 months are outside the operator's range: the fit of the runs off.
  expect_identical(coef(asked), coef(on))
  expect_identical(vcov(asked), vcov(on))
  expect_identical(coef(split), coef(off))
  expect_identical(vcov(split), vcov(off))
})

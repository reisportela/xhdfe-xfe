# Inputs that were accepted and read as something else (2.45.2): missing, infinite
# and negative identifiers inside a^b, weights given as a factor, positions with a
# fraction, repeated column names, ssc entries, and a regressor with the name of
# the constant. Synthetic data; the references are lm() and the valid spelling.

guard_data <- function() {
  d <- data.frame(
    y = c(0, 1, 2, 5, 9, 10, 14, 18, 24, 30, 36, 38),
    x = c(1, 3, 2, 4, 0, 1, 2, 4, 0, 7, 9, 10),
    g = rep(1:3, each = 4), h = rep(1:2, 6), w = rep(1:3, 4)
  )
  d$a <- as.numeric(d$g)
  d
}

test_that("a missing identifier is missing inside a^b too", {
  for (value in list(NaN, NA_real_)) {
    d <- guard_data()
    d$a[1:4] <- value
    fit <- xhdfe(y ~ x | a^h, d, threads = 1)
    ref <- lm(y ~ x + factor(a):factor(h), d[5:12, ])
    expect_identical(fit$sample, 5:12)
    expect_equal(coef(fit)[["x"]], coef(ref)[["x"]], tolerance = 1e-10)
    expect_equal(fit$se[[1]], summary(ref)$coefficients["x", "Std. Error"], tolerance = 1e-10)
    expect_identical(xhdfe(y ~ x, d, cluster = ~a^h, threads = 1)$sample, 5:12)
    expect_length(xhdfe_demean(y ~ x | a^h, d, threads = 1)$rows, 8L)
    expect_error(xhdfe(y ~ x | a^h, d, na.action = "fail", threads = 1), "missing values")
  }
})

test_that("negative and infinite identifiers are refused inside a^b, but only in the rows used", {
  for (value in c(-1, -1.5, Inf, -Inf)) {
    d <- guard_data()
    d$a[1:4] <- value
    expect_error(xhdfe(y ~ x | a^h, d, threads = 1), "identifier")
    expect_error(xhdfe(y ~ x, d, cluster = ~a^h, threads = 1), "identifier")
    expect_error(xhdfe_demean(y ~ x | a^h, d, threads = 1), "identifier")
    d$keep <- d$g > 1
    chosen <- xhdfe(y ~ x | a^h, d, subset = keep, threads = 1)
    clean <- xhdfe(y ~ x | a^h, d[5:12, ], threads = 1)
    expect_equal(coef(chosen), coef(clean), tolerance = 0)
    expect_equal(vcov(chosen), vcov(clean), tolerance = 0)
  }
  # A level of a factor is a category, whatever its label.
  d <- guard_data()
  d$a <- factor(c("-1", "Inf", "NaN")[d$g])
  expect_equal(coef(xhdfe(y ~ x | a^h, d, threads = 1)),
               coef(xhdfe(y ~ x | g^h, d, threads = 1)), tolerance = 0)
})

test_that("a factor is not taken for its codes", {
  d <- guard_data()
  expect_error(xhdfe_fit(d$y, d$x, d$g, weights = factor(5 * d$w),
                         weights_type = "frequency", threads = 1), "numeric")
  expect_error(xhdfe_akm_leave_out_set(d$g, d$h, fweights = factor(d$w), num_threads = 1), "numeric")
  expect_error(xhdfe_fit(factor(d$y), d$x, d$g, threads = 1), "numeric")
  expect_error(xhdfe_fit(d$y, factor(d$x), d$g, threads = 1), "numeric")
  weighted <- xhdfe_fit(d$y, d$x, d$g, weights = 5 * d$w, weights_type = "frequency", threads = 1)
  ref <- lm(y ~ x + factor(g), d[rep(1:12, 5 * d$w), ])
  expect_equal(weighted$se[[1]], summary(ref)$coefficients["x", "Std. Error"], tolerance = 1e-10)
  # TRUE and FALSE still serve as 1 and 0.
  expect_equal(coef(xhdfe_fit(d$y > 9, d$x, d$g, threads = 1)),
               coef(xhdfe_fit(as.numeric(d$y > 9), d$x, d$g, threads = 1)), tolerance = 0)
})

test_that("the endogenous column is one that exists, given once", {
  d <- guard_data()
  X <- cbind(x = d$x, z = d$w)
  iv <- function(endogenous, X. = X) {
    xhdfe_fit(d$y, X., d$g, instruments = sin(1:12), endogenous = endogenous, threads = 1)
  }
  expect_equal(coef(iv(1)), coef(iv("x")), tolerance = 0)
  expect_error(iv(1.5), "endogenous")
  expect_error(iv(3), "endogenous")
  expect_error(iv(c(1, 1)), "distinct")
  expect_error(iv("x", cbind(x = d$x, x = d$w)), "single columns")
})

test_that("an invalid small-sample specification is an error", {
  d <- guard_data()
  se <- function(ssc) xhdfe(y ~ x | g, d, vcov = "robust", ssc = ssc, threads = 1)$se[[1]]
  for (bad in list("K.adj=0=1", "K.adj=0 K.adj=1", "t.df=0", "t.df=-1", "t.df=Inf", list(FALSE),
                   list(ssc_k_adj = NA), list(ssc_k_adj = TRUE, ssc_k_adj = FALSE), list(ssc_k_adj = 2))) {
    expect_error(se(bad), "ssc")
  }
  expect_equal(se("K.adj=0"), se(list(ssc_k_adj = FALSE)), tolerance = 0)
  expect_equal(se(list(ssc_k_adj = 0)), se(list(ssc_k_adj = FALSE)), tolerance = 0)
  expect_false(se("K.adj=0") == se("K.adj=1"))
})

test_that("a regressor named like the constant is not taken for it", {
  d <- guard_data()
  fit <- xhdfe_fit(d$y, cbind("(Intercept)" = d$x), d$g, threads = 1)
  ref <- xhdfe_fit(d$y, cbind(x = d$x), d$g, threads = 1)
  expect_equal(unname(coef(fit)), unname(coef(ref)), tolerance = 0)
  expect_equal(predict(fit), predict(ref), tolerance = 0)
  expect_equal(fit$F_stat, ref$F_stat, tolerance = 0)
  expect_false(anyDuplicated(names(coef(fit))) > 0)
})

test_that("statistics do not depend on the case of stats_style", {
  d <- guard_data()
  lower <- xhdfe(y ~ x | g, d, cluster = ~g, stats_style = "reghdfe", threads = 1)
  upper <- xhdfe(y ~ x | g, d, cluster = ~g, stats_style = "REGHDFE", threads = 1)
  expect_equal(upper$rmse, lower$rmse, tolerance = 0)
})

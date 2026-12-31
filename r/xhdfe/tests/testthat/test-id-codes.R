testthat::test_that("AKM keeps all 30 worker and four firm ids at double precision", {
  worker <- rep(seq_len(30L), each = 4L)
  firm <- rep(1:4, 30L)
  for (gap in c(1e-7, 2^-52)) {
    labels <- c(1, 1 + gap, 3:30)
    testthat::expect_identical(.akm_id_codes(labels[worker], "worker"), worker)
    testthat::expect_identical(.akm_id_codes(labels[firm], "firm"), firm)
  }
})

testthat::test_that("AKM preserves existing codes and rejects invalid ids", {
  ids <- c(3L, -2L, 3L, 0L)
  testthat::expect_identical(.akm_id_codes(ids, "id"), ids)
  for (x in list(ids + 0.25, ids + 2^36, c("b", "a", "b", "c"),
                 factor(c("b", "a", "b", "c"), levels = c("c", "unused", "b", "a")))) {
    testthat::expect_identical(.akm_id_codes(x, "id"), as.integer(as.factor(x)))
  }
  for (x in list(NA_real_, NaN, Inf, -Inf, NA_character_, factor(c("a", NA)))) {
    testthat::expect_error(.akm_id_codes(x, "id"), "missing")
  }
})

testthat::test_that("compound effects and clusters distinguish nearby doubles", {
  for (values in list(c(1, 1 + 2^-52), c(1e15, 1e15 + 1),
                      c(1234567890123456, 1234567890123457))) {
    d <- data.frame(a = values[c(2L, 1L, 2L, 1L, 2L)], b = c(2L, 2L, 1L, 1L, 2L))
    ids <- eval_fe_expr(quote(a^b), d, environment())
    testthat::expect_identical(as.integer(ids), c(4L, 2L, 3L, 1L, 4L))
    testthat::expect_identical(nlevels(ids), 4L)
    testthat::expect_identical(normalize_cluster_spec(~a^b, d, environment())[[1L]], ids)
  }
})

testthat::test_that("dots in labels cannot merge distinct pairs or chained effects", {
  d <- data.frame(a = c(1.2, 1, 1.2, 1), b = c(3, 2.3, 3, 2.3), z = c(1L, 1L, 2L, 2L))
  ids <- eval_fe_expr(quote(a^b), d, environment())
  testthat::expect_identical(as.integer(ids), c(2L, 1L, 2L, 1L))
  testthat::expect_identical(nlevels(ids), 2L)
  for (expr in list(quote((a^b)^z), quote(a^(b^z)))) {
    testthat::expect_identical(as.integer(eval_fe_expr(expr, d, environment())),
                               c(3L, 1L, 4L, 2L))
  }
})

testthat::test_that("AsIs preserves numeric precision and class-specific date labels", {
  a <- I(c(1 + 2^-52, 1))
  testthat::expect_identical(.akm_id_codes(a, "worker"), c(2L, 1L))
  testthat::expect_identical(to_ids(a), c(1L, 2L))
  d <- data.frame(a = a, b = 1L)
  ids <- eval_fe_expr(quote(a^b), d, environment())
  testthat::expect_identical(as.integer(ids), c(2L, 1L))
  d$a <- I(as.Date("2024-01-01") + 1:2)
  testthat::expect_identical(eval_fe_expr(quote(a^b), d, environment()),
                             interaction(d$a, d$b, drop = TRUE, lex.order = TRUE))
})

testthat::test_that("Gelbach resamples distinct AsIs clusters before and after singleton removal", {
  set.seed(20261227)
  i <- seq_len(121L)
  z <- rnorm(length(i))
  x <- z + rnorm(length(i))
  y <- 3 * x + z + sin(i) + rnorm(length(i))
  for (drop_last in c(FALSE, TRUE)) {
    fe <- i %% 6L
    cluster <- 1L + i %% 2L
    ids <- 1 + (cluster - 1L) * 2^-52
    if (drop_last) {
      # Only the singleton belongs to the third cluster, so the two close
      # values must still be distinguished on the retained sample.
      fe[121L] <- 999L
      cluster[121L] <- 3L
      ids[121L] <- 2
    }
    boot <- function(w) {
      xhdfe_gelbach_bootstrap(y, cbind(x), list(a = z), fes = list(g = fe),
                             method = "cluster_pairs", bootstrap_cluster = w,
                             num_threads = 1L, reps = 8L, seed = 711L)$bootstrap
    }
    reference <- boot(cluster)
    actual <- boot(I(ids))
    testthat::expect_identical(actual$n_rows_population, if (drop_last) 120L else 121L)
    testthat::expect_identical(actual$reps_valid, 8L)
    testthat::expect_identical(actual$draws, reference$draws)
  }
})

testthat::test_that("ordinary interactions preserve factor levels, order and missingness", {
  d <- data.frame(a = c(2.5, NA, Inf, -Inf, NaN, 1, 2.5),
                  b = factor(c("b", "a", "a", "b", "b", NA, "a"),
                             levels = c("b", "unused", "a")),
                  z = c("x.1", "x", "z", "z", "z", "x", "y"))
  combine <- function(x, y) interaction(x, y, drop = TRUE, lex.order = TRUE)
  ab <- combine(d$a, d$b)
  testthat::expect_identical(eval_fe_expr(quote(a^b), d, environment()), ab)
  testthat::expect_identical(eval_fe_expr(quote((a^b)^z), d, environment()), combine(ab, d$z))
  testthat::expect_identical(eval_fe_expr(quote(a^b^z), d, environment()),
                             combine(d$a, combine(d$b, d$z)))
  d$a[] <- NA_real_
  testthat::expect_identical(eval_fe_expr(quote(a^b), d, environment()), combine(d$a, d$b))
})

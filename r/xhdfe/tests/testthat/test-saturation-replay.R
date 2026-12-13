test_that("replay uses the design degrees of freedom of a saved fit", {
  # Windows low-noise probe, k = 30. The old RSS-based flag was true while
  # the variance was positive and the fit had 952 residual DoF.
  variance <- 1.6164575632544371e-21
  old <- structure(list(
    coefficients = c(x = 0.75), vcov = matrix(variance, 1, 1),
    se = sqrt(variance), tvalues = 0.75 / sqrt(variance), pvalues = 0,
    nobs = 960L, nobs_full = 960L, num_singletons = 0L,
    df_r = 952, df_r_unadj = 952, saturated = TRUE,
    se_type = "unadjusted", converged = TRUE, iterations = 20L,
    absorption_method_used = "mlsmr", r2 = 1, r2_within = 1,
    r2_a = 1, F_stat = NA_real_, rmse = sqrt(variance)
  ), class = "xhdfe")
  snapshot <- serialize(old, NULL)
  restored <- unserialize(snapshot)
  note <- "the fitted design has no positive residual degrees of freedom"
  output_has_note <- function(fit) any(grepl(note, capture.output(print(fit)), fixed = TRUE))
  expect_false(output_has_note(restored))
  expect_identical(serialize(restored, NULL), snapshot)

  # An inferential cap for one cluster leaves the design DoF positive.
  restored$df_r <- 0
  expect_false(output_has_note(restored))
  restored$df_r_unadj <- 0
  restored$saturated <- FALSE
  expect_true(output_has_note(restored))

  # The legacy weighted value cannot recover the design decision. A new
  # result carries the decision separately from the reported iweight DoF.
  restored$weights_type <- "importance"
  restored$saturated <- TRUE
  expect_false(output_has_note(restored))
  restored$saturation_basis <- "design_df"
  restored$df_r_unadj <- 2
  expect_true(output_has_note(restored))
})

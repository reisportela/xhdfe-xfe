test_that("saved CUDA handovers print the source of the accepted projection", {
  old <- structure(list(
    coefficients = c(x = 0.75), vcov = matrix(0.01, 1, 1),
    se = 0.1, tvalues = 7.5, pvalues = 0, nobs = 240000L,
    nobs_full = 240000L, num_singletons = 0L, se_type = "unadjusted",
    df_r = 239000, df_r_unadj = 239000, df_a = 998L, df_m = 1L,
    df_a_exact = 998L, df_a_nested = 0L, saturated = FALSE,
    r2 = 0.97, r2_within = 0.9, r2_a = 0.97, F_stat = NA_real_, rmse = 0.2,
    rss = 100, tss = 3100, tss_within = 1000, sigma2 = 0.04,
    threads_used = 1L, tolerance_mode = "reghdfe-comparable", converged = TRUE,
    iterations = 32L, absorption_method_used = "mlsmr", gpu_used = TRUE,
    gpu_status_code = 1L, gpu_status = "used", gpu_absorption_iterations = 32L,
    cuda_tail = "host-mlsmr", cuda_tail_code = 2L
  ), class = "xhdfe")

  show_saved <- function(fit) {
    saved <- serialize(fit, NULL)
    restored <- unserialize(saved)
    output <- paste(capture.output(print(summary(restored))), collapse = "\n")
    expect_identical(serialize(restored, NULL), saved)
    output
  }
  old_output <- show_saved(old)
  expect_match(old_output, "The source of its input is unavailable", fixed = TRUE)
  expect_false(grepl("GPU: used", old_output, fixed = TRUE))
  expect_false(grepl("CUDA sweeps contributed", old_output, fixed = TRUE))

  warm <- old
  warm$cuda_tail_source <- "cuda_sweeps"
  warm$gpu_absorption_iterations <- 9L
  warm_output <- show_saved(warm)
  expect_match(warm_output, "Backend: CUDA with CPU MLSMR", fixed = TRUE)
  expect_match(warm_output, "CUDA sweeps contributed", fixed = TRUE)

  cold <- old
  cold$cuda_tail <- "host-mlsmr-restart"
  cold$cuda_tail_code <- 3L
  cold$cuda_tail_source <- "original_data"
  cold$gpu_status <- "cpu_restart_after_cuda"
  cold$gpu_status_code <- 9L
  cold$gpu_used <- FALSE
  cold$gpu_absorption_iterations <- 1L
  cold_output <- show_saved(cold)
  expect_match(cold_output, "Backend: CPU", fixed = TRUE)
  expect_match(cold_output, "restarted absorption from the original data", fixed = TRUE)
  expect_false(grepl("GPU: used", cold_output, fixed = TRUE))

})

test_that("Gelbach replay preserves the accepted full-model backend distinction", {
  old <- structure(list(
    n_obs_effective = 240000L, vce = "unadjusted", n_mobility_components = 0L,
    b_base = c(x = 0.8), b_full = c(x = 0.75), b_full_status = c(x = "estimated"),
    delta = matrix(0.05, 1L, 1L, dimnames = list("x", "observed")),
    se = matrix(0.01, 1L, 1L), regular_inference_valid = matrix(TRUE, 1L, 1L),
    total = 0.05, total_se = 0.01, total_se_type = "full_observed",
    converged = TRUE, notes = "", gpu_requested = TRUE, gpu_attempted = TRUE,
    gpu_status_code = 1L, gpu_status = "used", gpu_backend = "cuda", gpu_used = TRUE,
    gpu_absorption_iterations = 32L, cuda_tail = "host-mlsmr", cuda_tail_code = 2L
  ), class = "xhdfe_gelbach")

  show_saved <- function(fit) {
    saved <- serialize(fit, NULL)
    restored <- unserialize(saved)
    output <- paste(capture.output(print(restored)), collapse = "\n")
    expect_identical(serialize(restored, NULL), saved)
    output
  }
  old_output <- show_saved(old)
  expect_match(old_output, "The source of the accepted MLSMR input is unavailable", fixed = TRUE)
  expect_false(grepl("used=yes", old_output, fixed = TRUE))

  warm <- old
  warm$cuda_tail_source <- "cuda_sweeps"
  warm$gpu_absorption_iterations <- 9L
  expect_match(show_saved(warm), "backend=cuda with CPU MLSMR, used=yes", fixed = TRUE)

  cold <- old
  cold$cuda_tail <- "host-mlsmr-restart"
  cold$cuda_tail_code <- 3L
  cold$cuda_tail_source <- "original_data"
  cold$gpu_status <- "cpu_restart_after_cuda"
  cold$gpu_status_code <- 9L
  cold$gpu_backend <- "cpu"
  cold$gpu_used <- FALSE
  cold$gpu_absorption_iterations <- 1L
  expect_match(show_saved(cold), "backend=cpu (MLSMR restart from the original data), used=no", fixed = TRUE)
})

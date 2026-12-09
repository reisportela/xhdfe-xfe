#!/usr/bin/env python3
"""Reproduce the shifted-response OLS regression on exact represented inputs."""
import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np


SEED = 3436731603685010789
BETA = (-778, -822, 669)
RSS = 4168457494824
UNIT_ROUNDOFF = 2.0 ** -53


def fixture():
    rng = np.random.Generator(np.random.PCG64(SEED))
    half = 5000
    common = rng.standard_normal((half, 1))
    x_half = np.rint(16 * (np.sqrt(0.3) * common +
                          np.sqrt(0.7) * rng.standard_normal((half, 2)))).astype(np.int64)
    x_half += 16_000_000
    slopes = rng.integers(256, 1024, 2) * rng.choice([-1, 1], 2)
    constant = int(rng.integers(-4096, 4096))
    signal = (x_half - x_half.mean(axis=0).astype(np.int64)) @ slopes
    noise = np.rint(np.std(signal) * rng.standard_normal(half)).astype(np.int64)
    mean = x_half @ slopes + constant
    order = rng.permutation(2 * half)
    x = np.vstack((x_half, x_half))[order]
    y = np.concatenate((mean + noise, mean - noise))[order]
    assert np.max(np.abs(x)) < 2**53 and np.max(np.abs(y)) < 2**53
    return x, y


def cluster_meat(scores, labels):
    _, indices = np.unique(labels, axis=0, return_inverse=True)
    totals = np.zeros((int(indices.max()) + 1, scores.shape[1]), dtype=object)
    np.add.at(totals, indices, scores)
    return totals.T @ totals, len(totals)


def exact_ols(x, y, vce="unadjusted", clusters=None):
    # In particular, the products in X'y can sum beyond the int64 domain.
    design = np.column_stack((x, np.ones(len(y), dtype=np.int64))).astype(object)
    response = y.astype(object)
    gram = design.T @ design
    rhs = design.T @ response
    size = design.shape[1]
    augmented = [[Fraction(gram[i, j]) for j in range(size)] +
                 [Fraction(int(i == j)) for j in range(size)] + [Fraction(rhs[i])]
                 for i in range(size)]
    for j in range(size):
        pivot = augmented[j][j]
        assert pivot > 0
        augmented[j] = [value / pivot for value in augmented[j]]
        for i in range(size):
            if i != j:
                factor = augmented[i][j]
                augmented[i] = [a - factor * b for a, b in zip(augmented[i], augmented[j])]
    beta = tuple(row[-1] for row in augmented)
    assert beta == BETA, beta
    residuals = response - design @ np.array(BETA, dtype=object)
    rss = int(residuals @ residuals)
    assert rss == RSS, rss
    n = len(y)
    bread = np.array([row[size:2*size] for row in augmented], dtype=object)
    if vce == "unadjusted":
        covariance = bread * Fraction(rss, n - size)
    else:
        scores = design * residuals[:, None]
        if clusters is None:
            assert vce == "robust"
            meat = scores.T @ scores
            multiplier = Fraction(n, n - size)
        else:
            meat, groups = cluster_meat(scores, clusters[:, 0])
            if clusters.shape[1] == 2:
                second, second_groups = cluster_meat(scores, clusters[:, 1])
                pair, _ = cluster_meat(scores, clusters)
                meat = meat + second - pair
                groups = min(groups, second_groups)
            multiplier = Fraction(n - 1, n - size) * Fraction(groups, groups - 1)
        covariance = (bread @ meat @ bread) * multiplier
    return np.array(beta, dtype=np.float64), covariance.astype(np.float64), residuals.astype(np.float64)


def evaluate(core, mode, x, y, beta, covariance, residuals, omitted_reasons, vce, clusters):
    n = len(y)
    model = core.HdfeRegressor(num_threads=1, se_type=vce, fit_intercept=True,
                               tolerance_mode=mode)
    model.fit(y, x, clusters=clusters)
    residual_df = n - len(BETA)
    assert model.nobs_ == n and model.nobs_full_ == n and model.df_resid_unadj_ == residual_df
    if clusters is not None:
        counts = [len(np.unique(column)) for column in clusters.T]
        if len(counts) == 2:
            counts.append(len(np.unique(clusters, axis=0)))
        assert list(model.cluster_combo_counts_) == counts
        assert model.num_clusters_ == min(counts)
        residual_df = min(residual_df, min(counts) - 1)
    assert model.df_resid_ == residual_df
    assert model.converged_ and model.precision_certified_ and model.num_iterations_ == 0
    assert model.threads_used_ == 1 and not model.gpu_used_
    omitted = np.asarray(omitted_reasons) != 0
    np.testing.assert_array_equal(model.omitted_, omitted)
    np.testing.assert_array_equal(model.omitted_reason_, omitted_reasons)
    np.testing.assert_array_equal(model.sample_index_, np.arange(n))

    fitted_beta = model.coef_
    fitted_v = model.covariance_
    fitted_residuals = model.residuals_
    fitted_rss = model.rss_
    assert all(np.isfinite(value).all() for value in (fitted_beta, fitted_v, fitted_residuals, fitted_rss))
    coefficient_error = np.abs(fitted_beta - beta)
    coefficient_scale = np.maximum(1.0, np.abs(beta))
    kept = np.ix_(~omitted, ~omitted)
    v_sd = np.sqrt(covariance.diagonal()[~omitted])
    v_error = float(np.max(np.abs(fitted_v[kept] - covariance[kept]) / np.outer(v_sd, v_sd)))
    assert not np.any(fitted_beta[omitted])
    assert not np.any(fitted_v[omitted, :]) and not np.any(fitted_v[:, omitted])
    assert np.isnan(model.stderr_[omitted]).all()
    rss_error = abs(fitted_rss - RSS)
    rss_bound = (n * UNIT_ROUNDOFF / (1 - n * UNIT_ROUNDOFF)) * RSS
    # An eight-operation FP64 envelope for forming y - Xb on the known
    # represented inputs. This covers the products, sums and subtraction.
    formation_scale = np.abs(y) + np.abs(x) @ np.abs(beta[:-1]) + abs(beta[-1])
    residual_bound = (8 * UNIT_ROUNDOFF / (1 - 8 * UNIT_ROUNDOFF)) * formation_scale
    residual_error = np.abs(fitted_residuals - residuals)
    checks = {
        "slopes": bool(np.all(coefficient_error[:-1] <= 1e-9 * coefficient_scale[:-1])),
        "constant": bool(coefficient_error[-1] <= 1e-9 * coefficient_scale[-1]),
        "covariance": v_error <= 1e-8,
        "rss": rss_error <= rss_bound,
        "residuals": bool(np.all(residual_error <= residual_bound)),
    }
    return {
        "mode": mode,
        "vce": vce,
        "df_resid": residual_df,
        "omitted_reasons": omitted_reasons,
        "coefficient": fitted_beta.tolist(),
        "coefficient_absolute_error": coefficient_error.tolist(),
        "covariance_scaled_error": v_error,
        "rss_absolute_error": rss_error,
        "residual_absolute_error": float(np.max(residual_error)),
        "checks": checks,
        "hashes": {name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                   for name, value in (("b", fitted_beta), ("V", fitted_v), ("rss", fitted_rss),
                                       ("residuals", fitted_residuals))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True, help="Exact native Python extension to exercise")
    args = parser.parse_args()
    module = args.module.resolve(strict=True)
    os.environ.update(XHDFE_GPU_BACKEND="cpu", XHDFE_CERTIFY="0",
                      XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_FE_STRUCTURE_MODE="off",
                      XHDFE_MOBILITY_MODE="off")
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", module)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)

    x, y = fixture()
    n = len(y)
    # Crossed groups, each drawn independently of the mirrored noise pairs.
    i = np.arange(n)
    groups = np.column_stack((i % 31, (i // 31) % 19))
    vce_cases = [("ols", "unadjusted", None), ("hc1", "robust", None),
                 ("cluster1", "cluster", groups[:, :1]), ("cluster2", "cluster", groups)]
    orders = (("original", np.arange(n)), ("reverse", np.arange(n - 1, -1, -1)),
              ("shuffle", np.random.default_rng(4271).permutation(n)))
    comparable = []
    fast = []
    for covariance_name, vce, group_ids in vce_cases:
        beta, covariance, residuals = exact_ols(x, y, vce, group_ids)
        for name, rows in orders:
            for columns in ((0, 1), (1, 0)):
                design = np.asfortranarray(x[rows][:, columns], dtype=np.float64)
                response = y[rows].astype(np.float64)
                parameters = [*columns, 2]
                full_beta = beta[parameters]
                full_cov = covariance[np.ix_(parameters, parameters)]
                cluster_ids = group_ids[rows] if group_ids is not None else None
                for omitted_value, position, reason in ((None, 0, 0), (0.0, 1, 1), (3.0, 0, 2)):
                    if reason:
                        # Reinsert the dropped column as zeros in the reference
                        # coefficient vector and both covariance dimensions.
                        trial_x = np.asfortranarray(np.insert(design, position, omitted_value, axis=1))
                        trial_beta = np.insert(full_beta, position, 0.0)
                        trial_cov = np.insert(np.insert(full_cov, position, 0.0, axis=0),
                                              position, 0.0, axis=1)
                        reasons = np.insert(np.zeros(3, dtype=int), position, reason).tolist()
                    else:
                        trial_x, trial_beta, trial_cov, reasons = design, full_beta, full_cov, [0, 0, 0]
                    operands = (trial_x, response, trial_beta, trial_cov, residuals[rows], reasons,
                                vce, cluster_ids)
                    comparable.append(dict(order=name, columns=columns, covariance=covariance_name,
                                           **evaluate(core, "reghdfe-comparable", *operands)))
                    fast.append(dict(order=name, columns=columns, covariance=covariance_name,
                                     **evaluate(core, "xhdfe-fast", *operands)))

    # Fast is the negative control for the original case, in which the old
    # arithmetic loses the constant while still returning a full-rank fit.
    fast_negative = not fast[0]["checks"]["constant"]
    comparable_pass = all(all(case["checks"].values()) for case in comparable)
    unidentifiable = core.HdfeRegressor(num_threads=1, se_type="cluster", fit_intercept=True,
                                         tolerance_mode="reghdfe-comparable")
    unidentifiable.fit(y.astype(float), np.asfortranarray(x, dtype=float),
                       clusters=np.zeros(n, dtype=np.int64))
    assert unidentifiable.num_clusters_ == 1 and unidentifiable.df_resid_ == 0
    assert unidentifiable.nobs_ == n and unidentifiable.converged_
    assert np.isnan(unidentifiable.stderr_).all() and np.isnan(unidentifiable.pvalues_).all()
    undefined_b = np.asarray(unidentifiable.coef_)
    unidentified_inference = bool(np.all(np.abs(undefined_b - BETA) <= 1e-9 * np.abs(BETA)))
    verdict = "GREEN" if comparable_pass and fast_negative and unidentified_inference else "RED"
    print(json.dumps({"module": str(module), "module_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
                      "n": n, "exact_b": BETA, "exact_rss": RSS, "fast_negative": fast_negative,
                      "verdict": verdict, "comparable": comparable, "fast": fast,
                      "single_group_cluster": {"coefficient": undefined_b.tolist(),
                                               "constant_accurate": unidentified_inference,
                                               "inference": "unavailable"}},
                     indent=2, allow_nan=False))
    if verdict != "GREEN":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

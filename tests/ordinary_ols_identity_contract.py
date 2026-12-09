"""Record bitwise OLS parity and verify prediction and covariance with QR."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np


OUTPUTS = (
    "coef_", "covariance_", "stderr_", "tvalues_", "pvalues_", "conf_int_",
    "residuals_", "sample_index_", "omitted_", "omitted_reason_", "nobs_", "nobs_full_",
    "df_m_", "df_a_", "df_resid_", "df_resid_unadj_", "rss_", "tss_", "tss_within_",
    "r2_", "r2_within_", "model_has_constant_", "converged_", "precision_certified_",
    "num_iterations_", "abs_residual_rel_", "gpu_used_", "gpu_status_code_",
    "gpu_attempted_", "threads_used_", "parallel_workers_active_", "threads_effective_",
)


def bits(value):
    array = np.asarray(value)
    return [array.dtype.str, list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()]


def snapshot(model):
    return {field: bits(getattr(model, field)) for field in OUTPUTS}


def check_qr(model, y, x, omitted, unmix_third_column=False):
    keep = ~np.asarray(model.omitted_, dtype=bool)
    assert np.count_nonzero(~keep) == omitted
    assert np.all(np.asarray(model.omitted_reason_)[~keep] == 2)
    assert model.df_resid_ == len(y) - np.count_nonzero(keep)
    np.testing.assert_array_equal(model.sample_index_, np.arange(len(y)))
    design = np.column_stack((x, np.ones(len(y))))[:, keep]
    raw_q, raw_r = np.linalg.qr(design)
    raw_reference = np.linalg.solve(raw_r, raw_q.T @ y)
    transform = np.eye(design.shape[1])
    if unmix_third_column:
        # This Walsh fixture has x3 = x1 + 2^-15 * s3, exactly. Solve in
        # its independent dyadic coordinates before mapping b and V back.
        transform[0, 2] = -32768
        transform[2, 2] = 32768
        np.testing.assert_array_equal(model.coef_, [0.5, -2.0, 0.25, 3.0])
    q, r = np.linalg.qr(design @ transform) if unmix_third_column else (raw_q, raw_r)
    basis_coefficients = np.linalg.solve(r, q.T @ y)
    reference = transform @ basis_coefficients
    u = y - (design @ transform) @ basis_coefficients
    inverse_r = transform @ np.linalg.solve(r, np.eye(len(reference)))
    covariance = (inverse_r @ inverse_r.T) * (u @ u / model.df_resid_)
    got_v = model.covariance_[np.ix_(keep, keep)]
    error = {
        "b_scaled": float(np.max(np.abs(model.coef_[keep] - reference) / np.maximum(1, np.abs(reference)))),
        "raw_qr_b_scaled": float(np.max(np.abs(model.coef_[keep] - raw_reference) / np.maximum(1, np.abs(raw_reference)))),
        "v_scaled": float(np.max(np.abs(got_v - covariance) / np.sqrt(np.outer(covariance.diagonal(), covariance.diagonal())))),
        "u_absolute": float(np.max(np.abs(model.residuals_ - u))),
        "fitted_absolute": float(np.max(np.abs((design @ model.coef_[keep]) - (y - model.residuals_)))),
    }
    assert error["b_scaled"] <= 1e-9, error
    assert error["v_scaled"] <= 1e-8, error
    assert error["u_absolute"] <= 1e-9 and error["fitted_absolute"] <= 1e-9, error
    return error


def record(module_path, destination, threads):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    index = np.arange(8192)
    x = np.asfortranarray(np.column_stack([1.0 - 2 * ((index >> shift) & 1) for shift in range(3)]))
    noise = (1.0 - 2 * ((index >> 3) & 1)) / 8
    beta = np.array([0.5, -2.0, 0.25])
    y = 3 + x @ beta + noise
    weights = 1.0 + index % 3
    groups = (index >> 4) % 64
    instrument = x[:, 0] + 0.25 * np.roll(noise, 3)
    common = dict(se_type="unadjusted", fit_intercept=True, num_threads=threads,
                  tolerance_mode="reghdfe-comparable", reduced_pcg=True, reduced_pcg_cuda=False)

    c_order = x.copy(order="C")
    strided = np.empty((len(y), 6))[:, ::2]
    strided[...] = x
    origin = x.copy(order="F")
    origin[:, 0] += 256
    dependent = x.copy(order="F")
    dependent[:, 1] = 2 * dependent[:, 0]
    wide = x.copy(order="F")
    wide[:, 2] = wide[:, 0] + x[:, 2] / 32768
    weights_with_zero = weights.copy()
    weights_with_zero[::9] = 0

    cases = [
        ("ordinary_f", y, x, {}, {}, 0),
        ("ordinary_c", y, c_order, {}, {}, 0),
        ("ordinary_strided", y, strided, {}, {}, 0),
        ("origin", y, origin, {}, {}, 0),
        ("origin_reverse", y[::-1].copy(), origin[::-1].copy(order="F"), {}, {}, 0),
        ("rank", y, dependent, {}, {}, 1),
        ("wide", 3 + wide @ beta + noise, wide, {}, {}, 0),
        ("no_constant", y, x, dict(fit_intercept=False), {}, None),
        ("weighted", y, x, {}, dict(weights=weights), None),
        ("weighted_zero", y, x, {}, dict(weights=weights_with_zero), None),
        ("frequency", y, x, {}, dict(weights=weights, fweights=True), None),
        ("iv", y, x, {}, dict(instruments=instrument.reshape(-1,1), endogenous_idx=[0]), None),
        ("robust", y, x, dict(se_type="robust"), {}, None),
        ("one_fe", y, x, {}, dict(fes=[groups]), None),
        ("fast", y, x, dict(tolerance_mode="xhdfe-fast"), {}, 0),
        ("fast_rank", y, dependent, dict(tolerance_mode="xhdfe-fast"), {}, 1),
        ("fast_one_fe", y, x, dict(tolerance_mode="xhdfe-fast"), dict(fes=[groups]), None),
    ]
    results = {}
    qr = {}
    for label, outcome, data, options, inputs, omitted in cases:
        outcome.setflags(write=False)
        data.setflags(write=False)
        model = module.HdfeRegressor(**(common | options))
        model.fit(outcome, data, **inputs)
        assert model.converged_ and model.precision_certified_ and not model.gpu_used_, label
        if omitted is not None:
            assert model.num_iterations_ == 0, label
            qr[label] = check_qr(model, outcome, data, omitted, unmix_third_column=label == "wide")
        results[label] = snapshot(model)

    # Exercise state reuse after a failed attempt on the same Python object.
    model = module.HdfeRegressor(**common)
    model.fit(y, x)
    non_finite_y = y.copy()
    non_finite_y[0] = np.nan
    try:
        model.fit(non_finite_y, x)
    except RuntimeError as error:
        assert "finite" in str(error), error
    else:
        raise AssertionError("The fit accepted a non-finite dependent variable")
    assert model.coef_.size == 0
    model.fit(y, x)
    assert snapshot(model) == results["ordinary_f"]

    # Compare cache handling with an explicit write/read in fresh result objects.
    cache = destination.with_suffix(".absorption_cache")
    assert not cache.exists()
    os.environ["XHDFE_ABSORPTION_CACHE"] = str(cache)
    for mode in ("write", "read"):
        os.environ["XHDFE_ABSORPTION_CACHE_MODE"] = mode
        model = module.HdfeRegressor(**common)
        model.fit(y, x)
        assert cache.is_file()
        results[f"cache_{mode}"] = snapshot(model)

    receipt = {"module": str(module_path), "module_sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),
               "threads": threads, "qr": qr, "results": results}
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
    print(f"OLS_PARITY_RECORDED cases={len(results)} qr={len(qr)} module={module_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, help="Exact py_hdfe_v11 extension to load")
    parser.add_argument("--out", type=Path, help="New receipt for this artifact")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    args = parser.parse_args()
    if args.compare:
        baseline, candidate = [json.loads(path.read_text()) for path in args.compare]
        assert baseline["threads"] == candidate["threads"]
        assert baseline["results"].keys() == candidate["results"].keys()
        for case, reference in baseline["results"].items():
            changed = [field for field, value in reference.items() if value != candidate["results"][case][field]]
            assert not changed, (case, changed)
        print(f"OLS_PARITY_BITWISE_PASS cases={len(baseline['results'])}")
    elif args.module and args.out:
        record(args.module.resolve(strict=True), args.out.resolve(), args.threads)
    else:
        parser.error("use --compare or provide both --module and --out")


if __name__ == "__main__":
    main()

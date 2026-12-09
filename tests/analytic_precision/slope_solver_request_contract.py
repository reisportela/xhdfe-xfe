#!/usr/bin/env python3
"""Synthetic end-to-end controls for the per-fit heterogeneous-slope request."""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from secondreg_near_slopes_contract import make_panel, reference_covariance


MODES = ("schur", "network", "direct")
REQUESTS = tuple("XHDFE_EXPERIMENT_SLOPE_" + mode.upper() for mode in MODES)
HELPERS = ("XHDFE_EXPERIMENT_NETWORK_SCORES", "XHDFE_EXPERIMENT_NETWORK_CSR_OWNER")
FIELDS = ("request", "source", "used", "status", "reason", "discarded_iters", "scores_used", "csr_owner_used")
ARRAYS = ("coef_", "covariance_", "stderr_", "residuals_", "sample_index_", "omitted_reason_")
METADATA = ("converged_", "precision_certified_", "nobs_", "nobs_full_", "num_iterations_",
            "df_resid_", "df_resid_unadj_", "df_m_", "df_a_", "gpu_used_", "gpu_status_code_",
            "threads_used_", "reduced_pcg_status_", "reduced_pcg_reason_", "slope_block_residual_rel_")


def configure_env(bits):
    for key, value in zip(REQUESTS + HELPERS, bits, strict=True):
        os.environ[key] = value


def load_native(path):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == path
    return module


def options(backend):
    return dict(se_type="cluster", num_threads=4, tol=1e-8, max_iter=100000,
                ssc_k_adj=False, ssc_g_adj=True, ssc_g_df="conventional",
                reduced_pcg=True, reduced_pcg_cuda=backend == "cuda")


def fit(model, panel, **overrides):
    fopts = dict(fes=[panel.worker, panel.period, panel.firm, panel.firm],
                 clusters=list(panel.clusters),
                 slopes=[
                     dict(fe_index=2, include_intercept=True, values=panel.seniority),
                     dict(fe_index=3, include_intercept=False, values=panel.near_seniority),
                 ])
    fopts.update(overrides)
    model.fit(panel.outcome, np.asfortranarray(panel.regressors), **fopts)
    return model


def fit_signature(model):
    sig = {}
    for field in ARRAYS:
        array = np.asarray(getattr(model, field))
        sig[field] = dict(shape=list(array.shape), dtype=array.dtype.str,
                          sha256=hashlib.sha256(array.tobytes()).hexdigest())
    sig.update({field: getattr(model, field) for field in METADATA})
    sig["method"] = int(model.absorption_method_used)
    return sig


def diagnostics(model):
    return {key: getattr(model, "slope_solver_" + key + "_") for key in FIELDS}


def estimate_contract(model, ref, panel, backend, *, accepted=True):
    assert model.converged_ and model.precision_certified_, fit_signature(model)
    assert model.gpu_used_ == (backend == "cuda"), fit_signature(model)
    assert model.gpu_status_code_ == (1 if backend == "cuda" else 0), fit_signature(model)
    assert model.threads_used_ == 4
    assert model.nobs_ == panel.sample.size and np.array_equal(model.sample_index_, panel.sample)
    v = np.asarray(model.covariance_)
    assert v.shape == ref.shape and np.isfinite(v).all()
    se = np.sqrt(ref.diagonal())
    error = float(np.max(np.abs(v - ref) / np.outer(se, se)))
    if accepted:
        assert error <= 1e-8, (error, fit_signature(model))
    else:
        # A route not held to the full-V check against the SVD (the ordinary CUDA
        # route, see requests()) is held to the precision contract's limit on
        # standard errors, a relative difference of 1e-7 (CLAUDE.md, Acceptance
        # references); its full-V error is returned and recorded.
        se_error = float(np.max(np.abs(np.sqrt(v.diagonal()) / se - 1)))
        assert se_error <= 1e-7, (se_error, fit_signature(model))
    return error


def compare_fit(model, ref, backend):
    if backend == "cpu":
        assert fit_signature(model) == fit_signature(ref)
        return
    for field in ("sample_index_", "omitted_reason_"):
        np.testing.assert_array_equal(getattr(model, field), getattr(ref, field))
    for field in ("df_resid_", "df_a_", "nobs_", "converged_", "precision_certified_",
                  "gpu_used_", "gpu_status_code_"):
        assert getattr(model, field) == getattr(ref, field)
    assert model.absorption_method_used == ref.absorption_method_used
    b = np.asarray(ref.coef_)
    assert np.max(np.abs(np.asarray(model.coef_) - b) / np.maximum(1, np.abs(b))) <= 1e-9
    v = np.asarray(ref.covariance_)
    se = np.sqrt(v.diagonal())
    assert np.max(np.abs(np.asarray(model.covariance_) - v) / np.outer(se, se)) <= 1e-8


def legacy(native, panel, svd, base, backend):
    default = "off"
    if not base:
        header = Path(__file__).resolve().parents[2] / "include" / "hdfe" / "hdfe_regressor.hpp"
        default = re.search(r"kSlopeSolverBuiltIn = SlopeSolverRequest::(\w+)", header.read_text())[1].lower()
    rows = {}
    cases = ["".join(flags) for flags in product("01", repeat=5)]
    cases.append(("true", "01", "on", "yes", "0"))
    for bits in cases:
        configure_env(bits)
        m = fit(native.HdfeRegressor(**options(backend)), panel)
        # As in requests(): on CUDA only the slope solver's route (method 9) is
        # held to the full-V check; the ordinary route, whose constant sits above
        # 1e-8 of the SVD in this fixture, is held to the contract's limit on
        # standard errors, and its full-V error is recorded.
        accepted = backend == "cpu" or int(m.absorption_method_used) == 9
        oracle_error = estimate_contract(m, svd, panel, backend, accepted=accepted)
        fit_row = dict(signature=fit_signature(m), full_V_svd=oracle_error,
                       oracle_status="PASS" if oracle_error <= 1e-8 else "FAIL")
        if not base:
            enabled = [mode for mode, flag in zip(MODES, bits[:3], strict=True) if flag == "1"]
            result = diagnostics(m)
            want = enabled[-1] if enabled else default
            assert result["request"] == want, (bits, result)
            assert result["source"] == ("environment" if enabled else "builtin"), (bits, result)
            if want == "off":
                assert result["status"] == "off" and result["used"] == "none", (bits, result)
                assert not result["scores_used"] and not result["csr_owner_used"], (bits, result)
            elif backend == "cpu" or want == "schur":
                assert result["status"] == "accepted" and result["used"] == want, (bits, result)
                assert result["scores_used"] == (bits[3] == "1"), (bits, result)
                assert result["csr_owner_used"] == (bits[4] == "1"), (bits, result)
            else:
                assert result["status"] == "declined" and result["reason"] == "device_preconditioner", (bits, result)
            fit_row["diagnostics"] = result
        rows[bits if isinstance(bits, str) else "nonliteral"] = fit_row
    return rows


def requests(native, panel, near, svd, backend):
    rows = {}
    kwargs = options(backend)
    off_device = (fit(native.HdfeRegressor(slope_solver="off", **kwargs), panel)
                  if backend == "cuda" else None)
    for mode in MODES:
        old = ["0"] * len(REQUESTS)
        old[MODES.index(mode)] = "1"
        configure_env(tuple(old) + ("1", "1"))
        env_model = fit(native.HdfeRegressor(**kwargs), panel)
        configure_env("00000")
        m = fit(native.HdfeRegressor(slope_solver=mode, **kwargs), panel)
        compare_fit(m, env_model, backend)
        result = diagnostics(m)
        assert result == (diagnostics(env_model) | {"source": "option"}), result
        accepted = backend == "cpu" or mode == "schur"
        if accepted:
            assert int(m.absorption_method_used) == 9 and result["status"] == "accepted"
        else:
            assert result["status"] == "declined" and result["reason"] == "device_preconditioner"
            compare_fit(m, off_device, backend)
        # The ordinary CUDA route of X is also reported against this SVD. It
        # can fail the independent covariance check for the constant in this
        # fixture, so retain that outcome separately from routing and parity.
        error = estimate_contract(m, svd, panel, backend, accepted=accepted)
        rows[mode] = dict(diagnostics=result, signature=fit_signature(m),
                          full_V_svd=error, oracle_status="PASS" if error <= 1e-8 else "FAIL")

    # Exercise per-object isolation and repeated fits, including explicit off
    # while all five legacy variables request work.
    configure_env("11111")
    before = dict(os.environ)
    a = native.HdfeRegressor(slope_solver="off", **kwargs)
    b = native.HdfeRegressor(slope_solver="schur", **kwargs)
    for index, request in enumerate(("off", "schur", "off", "schur", "off"), 1):
        a.slope_solver = request
        assert a.slope_solver == request and b.slope_solver == "schur"
        fit(a, panel)
        ref = fit(native.HdfeRegressor(slope_solver=request, **kwargs), panel)
        compare_fit(a, ref, backend)
        assert diagnostics(a) == diagnostics(ref)
        fit(b, panel)
        assert diagnostics(b)["used"] == "schur"
        rows[f"refit_{index}"] = dict(diagnostics=diagnostics(a), signature=fit_signature(a))
    assert dict(os.environ) == before
    a.slope_solver = None
    assert a.slope_solver is None
    fit(a, panel)
    assert diagnostics(a)["request"] == "direct" and diagnostics(a)["source"] == "environment"
    configure_env("10011")
    fit(a, panel)
    assert diagnostics(a)["used"] == "schur" and diagnostics(a)["source"] == "environment"
    rows["changed_environment"] = dict(diagnostics=diagnostics(a), signature=fit_signature(a))

    for scores, owner in product((False, True), repeat=2):
        m = fit(native.HdfeRegressor(slope_solver="schur", slope_scores=scores,
                                     slope_csr_owner=owner, **kwargs), panel)
        result = diagnostics(m)
        assert result["used"] == "schur" and result["scores_used"] == scores, result
        assert result["csr_owner_used"] == owner, result
        rows[f"helpers_{int(scores)}{int(owner)}"] = dict(
            diagnostics=result, signature=fit_signature(m), full_V_svd=estimate_contract(m, svd, panel, backend))

    switched = fit(native.HdfeRegressor(slope_solver="schur", **kwargs), panel,
                   clusters=[panel.worker, panel.period])
    assert diagnostics(switched)["used"] == "schur" and not diagnostics(switched)["scores_used"]
    rows["different_cluster_partition"] = dict(diagnostics=diagnostics(switched))

    if backend == "cpu":
        ordinary = fit(native.HdfeRegressor(slope_solver="off", **kwargs), near)
        declined = fit(native.HdfeRegressor(slope_solver="schur", **kwargs), near)
        assert diagnostics(declined)["reason"] == "ill_conditioned_local_slopes", diagnostics(declined)
        assert diagnostics(declined)["status"] == "declined" and diagnostics(declined)["used"] == "none"
        assert not diagnostics(declined)["scores_used"]
        compare_fit(declined, ordinary, backend)
        rows["decline"] = dict(diagnostics=diagnostics(declined), signature=fit_signature(declined))

    invalid = {
        # "auto" is a request since G7 stage 3 (slope_auto_contract.py); its capitalised form is not.
        "slope_solver": ("", "Auto", "SCHUR", " schur", True, 1, float("nan"), ["schur"], b"off"),
        "slope_scores": ("on", 0, 1, float("nan"), [True], np.bool_(True)),
        "slope_csr_owner": ("off", 0, 1, float("nan"), [False], np.bool_(False)),
    }
    for option, bad_values in invalid.items():
        for value in bad_values:
            try:
                native.HdfeRegressor(**kwargs, **{option: value})
            except (ValueError, TypeError) as error:
                assert option in str(error)
            else:
                raise AssertionError((option, value))
    ready = fit(native.HdfeRegressor(slope_solver="schur", **kwargs), panel)
    for invalid_value in invalid["slope_solver"]:
        try:
            ready.slope_solver = invalid_value
        except (ValueError, TypeError):
            assert ready.slope_solver == "schur" and diagnostics(ready)["used"] == "schur"
        else:
            raise AssertionError(invalid_value)
    try:
        ready.fit(panel.outcome[:-1], panel.regressors)
    except RuntimeError:
        assert ready.lifecycle_state_ == "failed" and not ready.coef_.size
        assert diagnostics(ready)["used"] == "none"
    else:
        raise AssertionError("failed refit did not refuse a shortened outcome")
    rows["invalid_count"] = sum(map(len, invalid.values())) + len(invalid["slope_solver"]) + 1
    if backend == "cpu":
        # The existing formula frontend supports ordinary categorical FEs and
        # passes constructor keywords through to both native entry points.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        sys.modules["xhdfe.py_hdfe_v11"] = native
        from xhdfe import feols, prepare_formula
        import pandas as pd

        d = pd.DataFrame(dict(y=panel.outcome, x=panel.regressors[:, 0], w=panel.worker, t=panel.period))
        spec = "y ~ x | w + t"
        for model in (feols(spec, d, num_threads=4, slope_solver="schur"),
                      prepare_formula(spec, d, num_threads=4, slope_solver="schur").fit()):
            result = diagnostics(model)
            assert result["source"] == "option" and result["reason"] == "no_slopes"
        rows["formula_forwarding"] = dict(diagnostics=result, entries=2)
    return rows


def vetoes(native, panel, svd, backend, output):
    configure_env("00000")
    kwargs = options(backend)
    rows = {}

    def check(case, expected, extra=None, what=None, mode="schur"):
        opts = kwargs | (extra or {})
        m = fit(native.HdfeRegressor(slope_solver=mode, **opts), panel, **(what or {}))
        off = fit(native.HdfeRegressor(slope_solver="off", **opts), panel, **(what or {}))
        compare_fit(m, off, backend)
        result = diagnostics(m)
        assert result["status"] == "ineligible" and result["reason"] == expected, (case, result)
        assert not result["scores_used"] and not result["csr_owner_used"], (case, result)
        rows[case] = dict(diagnostics=result, signature=fit_signature(m))

    check("tier_off", "tier_off", {"reduced_pcg": False})
    check("method", "method", {"absorption_method": "gauss-seidel"})
    check("criterion", "criterion", {"convergence": "reghdfe"})
    check("fast", "tolerance_mode", {"tolerance_mode": "xhdfe-fast"})
    check("weighted", "weights", what={"weights": np.ones_like(panel.outcome)})
    check("savefe", "savefe", {"retain_fes": True})
    check("groupvar", "groupvar", {"groupvar": True})
    check("IV", "iv", what={"instruments": panel.regressors[:, [0]], "endogenous_idx": [0]})
    check("without_slopes", "no_slopes", what={"slopes": None})
    check("group_only", "group", what={"slopes": None, "group": np.arange(panel.outcome.size)})
    # The single-slope form (G7): schur and direct on the CPU only.
    single = {"slopes": [dict(fe_index=2, include_intercept=True, values=panel.seniority)],
              "fes": [panel.worker, panel.period, panel.firm]}
    if backend == "cuda":
        for mode in MODES:
            check(f"single_slope_{mode}", "single_slope_device", what=single, mode=mode)
    else:
        check("single_slope_network", "single_slope_network", what=single, mode="network")
        off = fit(native.HdfeRegressor(slope_solver="off", **kwargs), panel, **single)
        for mode in ("schur", "direct"):
            m = fit(native.HdfeRegressor(slope_solver=mode, **kwargs), panel, **single)
            result = diagnostics(m)
            assert result["status"] == "accepted" and result["used"] == mode, result
            assert int(m.absorption_method_used) == 9 and m.precision_certified_
            np.testing.assert_array_equal(m.sample_index_, off.sample_index_)
            for field in ("df_a_", "df_resid_", "nobs_", "fe_num_levels_", "fe_num_coefs_"):
                np.testing.assert_array_equal(getattr(m, field), getattr(off, field))
            b = np.asarray(off.coef_)
            assert np.max(np.abs(np.asarray(m.coef_) - b) / np.maximum(1, np.abs(b))) <= 1e-9
            v = np.asarray(off.covariance_)
            se = np.sqrt(v.diagonal())
            assert np.max(np.abs(np.asarray(m.covariance_) - v) / np.outer(se, se)) <= 1e-8
            rows[f"single_slope_{mode}"] = dict(diagnostics=result, signature=fit_signature(m))
    pure = [dict(fe_index=2, include_intercept=False, values=panel.seniority)]
    check("single_pure_slope", "shape", what={"slopes": pure, "fes": [panel.worker, panel.period, panel.firm]})
    if backend == "cuda":
        check("device_tier_off", "gpu", {"reduced_pcg_cuda": False})

    absent = output.with_name("absorption-entry-not-present.bin")
    assert not absent.exists()
    os.environ["XHDFE_ABSORPTION_CACHE"] = str(absent)
    os.environ["XHDFE_ABSORPTION_CACHE_MODE"] = "read"
    if backend == "cpu":
        m = fit(native.HdfeRegressor(slope_solver="schur", **kwargs), panel)
        assert diagnostics(m)["used"] == "schur" and not absent.exists()
        rows["absorption_config_only"] = dict(diagnostics=diagnostics(m),
            full_V_svd=estimate_contract(m, svd, panel, backend))
    else:
        check("absorption_config_only", "absorption_cache")
    del os.environ["XHDFE_ABSORPTION_CACHE"]
    os.environ["XHDFE_ABSORPTION_CACHE_MODE"] = "off"
    os.environ["XHDFE_FE_STRUCTURE_MODE"] = "read"
    os.environ["XHDFE_FE_STRUCTURE_CACHE"] = str(absent)
    check("fe_structure_config_only", "fe_structure_cache")
    del os.environ["XHDFE_FE_STRUCTURE_CACHE"]
    os.environ["XHDFE_FE_STRUCTURE_MODE"] = "off"
    os.environ["XHDFE_MOBILITY_PROFILE"] = str(absent)
    os.environ["XHDFE_MOBILITY_MODE"] = "read"
    check("profile_config_only", "mobility_profile")
    del os.environ["XHDFE_MOBILITY_PROFILE"]
    os.environ["XHDFE_MOBILITY_MODE"] = "off"
    assert not absent.exists()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--phase", choices=("legacy", "requests", "vetoes"), required=True)
    parser.add_argument("--base", action="store_true")
    parser.add_argument("--old-result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.base and args.phase != "legacy":
        parser.error("--base is the legacy comparison")
    for key in tuple(os.environ):
        if key.startswith("XHDFE_"):
            del os.environ[key]
    os.environ.update(XHDFE_GPU_BACKEND=args.backend, XHDFE_ABSORPTION_CACHE_MODE="off",
                      XHDFE_FE_STRUCTURE_MODE="off", XHDFE_MOBILITY_MODE="off")
    path = args.module.resolve(strict=True)
    native = load_native(path)
    near = make_panel()
    panel = replace(near, near_seniority=np.ldexp(near.near_seniority - near.seniority, 12))
    np.testing.assert_array_equal(near.seniority + np.ldexp(panel.near_seniority, -12), near.near_seniority)
    ref = reference_covariance(panel)
    if args.phase == "legacy":
        rows = legacy(native, panel, ref, args.base, args.backend)
        if args.old_result:
            old = json.loads(args.old_result.read_text())
            assert set(rows) == set(old["cases"])
            for key, row in rows.items():
                assert row["signature"] == old["cases"][key]["signature"], key
    elif args.phase == "requests":
        rows = requests(native, panel, near, ref, args.backend)
    else:
        rows = vetoes(native, panel, ref, args.backend, args.output)
    payload = dict(status="PASS", phase=args.phase, backend=args.backend, module=str(path),
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cases=rows)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"F1_{args.phase.upper()}_PASS {args.backend} {len(rows)}", flush=True)


if __name__ == "__main__":
    main()

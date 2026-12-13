"""Check the ordinary weighted CUDA projection above the former size cutoff."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuda_weighted_cpu_route_contract import cov240k, grade, weight_vector, weighted_oracle


BASE = 240_000
BEFORE_SPLIT = 2_000_000
N = BEFORE_SPLIT + 1


def fit_boundary(module):
    y, x, fes = cov240k(3)
    w = weight_vector("aw", BASE)
    repeated, extra = divmod(BEFORE_SPLIT, BASE)
    duplicated = np.r_[np.arange(extra), extra - 1]
    indices = np.r_[np.tile(np.arange(BASE), repeated), duplicated]
    weights = w[indices]
    weights[-2:] *= 0.5
    assert y.shape == (BASE,) and (repeated, extra) == (8, 80_000)
    assert weights[-2:].sum() == w[extra - 1] and np.all(weights > 0)

    # Replace eight exact copies by one row at eight times its weight.
    # This preserves the represented weighted moments and cluster scores.
    folded = np.r_[np.arange(BASE), duplicated]
    oracle = weighted_oracle(y[folded], x[folded], [fe[folded] for fe in fes],
                             np.r_[8 * w, weights[-len(duplicated):]], False)
    assert oracle["defect"] < 5e-14 and oracle["df_a"] == 118
    # Change only the finite-sample multiplier to use the actual row count.
    p, df_a = x.shape[1], oracle["df_a"]
    folded_n = len(folded)
    oracle["V"] *= ((N - 1) / (N - p - df_a - 1)
                    / ((folded_n - 1) / (folded_n - p - df_a - 1)))

    spec = importlib.util.spec_from_file_location("py_hdfe_v11", module)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    assert Path(core.__file__).resolve(strict=True) == module
    reg = core.HdfeRegressor(se_type="cluster", tol=1e-8, max_iter=100000,
                             num_threads=24, drop_singletons=True, retain_fes=False,
                             absorption_method="auto", tolerance_mode="reghdfe-comparable")
    reg.fit(y[indices], np.asfortranarray(x[indices]), fes=[fe[indices] for fe in fes],
            weights=weights, clusters=fes[0][indices, None], weighted_cpu_route=False)
    fit = {"b": np.asarray(reg.coef_), "V": np.asarray(reg.covariance_)}
    accuracy = grade(oracle, fit)
    if "ungraded" in accuracy:
        raise RuntimeError(accuracy["ungraded"])
    sd = np.sqrt(np.diag(oracle["V"]))
    accuracy["V_scaled"] = float(np.max(np.abs(fit["V"] - oracle["V"]) / np.outer(sd, sd)))
    sample = np.asarray(reg.sample_index_, dtype="<i8")
    ordered = np.array_equal(sample, np.arange(N))
    df = [int(reg.df_a_), int(reg.df_m_), int(reg.df_resid_), int(reg.df_resid_unadj_)]
    iterations = int(reg.num_iterations_)
    threads = int(reg.threads_used_)
    std_errors = np.asarray(reg.stderr_)
    if std_errors.shape != sd.shape or not np.isfinite(std_errors).all():
        raise RuntimeError("Invalid standard-error vector")
    se_rel = float(np.max(np.abs(std_errors - sd) / sd))
    accuracy["se_returned_rel"] = se_rel
    if not all(np.isfinite(value) for value in accuracy.values()):
        raise RuntimeError("Non-finite accuracy metric")
    checks = {
        "sample": ordered and reg.nobs_rows_ == N,
        "degrees": df == [118, 4, 5999, N - 122],
        "device": bool(reg.gpu_used_) and reg.gpu_status_code_ == 1,
        "certificate": bool(reg.converged_) and bool(reg.precision_certified_),
        "budget": 0 < iterations <= 100000,
        "threads": threads == 24 and reg.threads_effective_ == 24,
        "accuracy": accuracy["b_scaled"] <= 1e-8 and accuracy["V_scaled"] <= 1e-8
                    and accuracy["se_rel"] <= 1e-7 and se_rel <= 1e-7,
    }
    return dict(status="PASS" if all(checks.values()) else "FAIL", rows=N, checks=checks,
                accuracy=accuracy, oracle_defect=oracle["defect"], degrees=df,
                sample_sha256=hashlib.sha256(sample.tobytes()).hexdigest(),
                threads_used=threads, iterations=iterations,
                cuda_tail=reg.cuda_tail_, gpu_status_code=int(reg.gpu_status_code_))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--module-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    module = args.module.resolve(strict=True)
    for name in tuple(os.environ):
        if name.startswith("XHDFE_"):
            del os.environ[name]
    os.environ.update(XHDFE_GPU_BACKEND="cuda", XHDFE_ABSORPTION_CACHE_MODE="off",
                      XHDFE_MOBILITY_MODE="off", XHDFE_FE_STRUCTURE_MODE="off",
                      CUDA_CACHE_DISABLE="1")
    with module.open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    if args.module_sha256 is not None and digest != args.module_sha256:
        parser.error("The module differs from the sealed SHA-256")
    with args.output.open("x", encoding="utf-8") as stream:
        try:
            row = fit_boundary(module)
        except (RuntimeError, ValueError, AssertionError, ImportError) as error:
            row = {"status": "FAIL", "reason": str(error) or type(error).__name__}
        with module.open("rb") as binary:
            if hashlib.file_digest(binary, "sha256").hexdigest() != digest:
                row = {"status": "FAIL", "reason": "The module changed during the test"}
        row["module_sha256"] = digest
        json.dump(row, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("cuda_weighted_projection_boundary_contract", row["status"], flush=True)
    return 0 if row["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

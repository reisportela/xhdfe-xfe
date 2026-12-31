#!/usr/bin/env python3
"""Contract of the Gram formed once (perf/fora-iteracoes-20261206, candidate 2): in reghdfe-comparable fits the
collinearity pass (above I1a's eight columns) and the cross-products of unweighted unclustered and grouped fits
accumulate in local tables (at most 64 columns); above eight columns, in unweighted fits with explicit threads, the
OLS takes the normal equations those passes formed instead of forming them again.

    python3 -I -B tests/gram_once_contract.py --module <candidate .so> [--base-module <main .so>]

Every fit runs in a fresh child process; every public attribute of the fitted regressor (names ending in "_", except
the clock auto_routing_retry_elapsed_seconds_) must be equal bit for bit, floats by their hexadecimal form:
  always, the module against itself with XHDFE_COLLINEARITY_FIXED=0 (the switch that restores the dynamic code of
    the collinearity pass, the cross-products and the OLS's own normal equations): the CTest registration;
  with --base-module, the module against that module (the frozen main before the change), on the attributes they
    share; an attribute of the base module that the candidate lacks fails, an attribute new in the candidate is
    listed and does not fail.
The designs cross each routine and each excluded case:
  compute_rank_collinearity_mask (clustered, 9 to 65 columns, an exact combination and a near copy, offsets,
    analytic, probability and frequency weights, IV, two-way clusters, no FE: its anchored branch);
  compute_crossproducts_selected (unweighted, unclustered, 3 to 10 columns, robust, an offset, retained FE);
  run_ols_with_moments and run_ols_fast_from_xtx_moments (above eight columns, clustered and not);
  where the OLS forms its normal equations as before: weighted fits (analytic, probability and frequency weights,
  5 to 16 columns; their cross-products keep the dynamic matrices too), automatic threads, two-way clusters, no FE
  (an intercept column); and the fast mode, which keeps the former code throughout.
Near copies x_p = x_(p-1) + s z put the rank decision (drop when the residual norm is at most 1e-6 of the column's)
on both sides of the threshold (s = 0.9e-6, 1.1e-6), on the edges of its separation band (s = 1e-4, 1e-8), and keep
a column whose normalised Gram has rcond below 1e-8 (s = 1e-5): the wide normal equations, reached through
run_ols_fast_from_xtx_moments's prelude (unclustered) and through the OLS's own check (clustered).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from later_switches import LATER  # noqa: E402

DESIGNS = {
    "cl_p9": dict(p=9, se="cluster"),
    "cl_p10_aw": dict(p=10, se="cluster", weights="aw"),
    "cl_p16_fw": dict(p=16, se="cluster", weights="fw"),
    "cl_p33_coll": dict(p=33, se="cluster", collinear=True),
    "cl_p64": dict(p=64, se="cluster"),
    "cl_p65": dict(p=65, se="cluster"),
    "cl_p10_off": dict(p=10, se="cluster", offset=1e8),
    "iv_p12": dict(p=12, se="cluster", iv=True),
    "iid_p3_rob": dict(p=3, se="robust"),
    "iid_p5_off": dict(p=5, se="unadjusted", offset=1e8),
    "iid_p10_pw": dict(p=10, se="robust", weights="pw"),
    "iid_p12_coll_aw": dict(p=12, se="unadjusted", collinear=True, weights="aw"),
    "iid_p5_aw": dict(p=5, se="unadjusted", weights="aw"),
    "iid_p8_fw": dict(p=8, se="unadjusted", weights="fw"),
    "iid_p16_fw": dict(p=16, se="unadjusted", weights="fw"),
    "cl_p10_pw": dict(p=10, se="cluster", weights="pw"),
    "cl_p10_auto": dict(p=10, se="cluster", threads=0),
    "iid_p10_fast": dict(p=10, se="unadjusted", mode="xhdfe-fast"),
    "cl2_p10": dict(p=10, se="cluster", twoway=True),
    "noabs_p10": dict(p=10, se="cluster", nofe=True),
    "iid_p10_retain": dict(p=10, se="unadjusted", retain=True),
    "iid_p10_wide": dict(p=10, se="unadjusted", nearcopy=1e-5),
    "cl_p10_wide": dict(p=10, se="cluster", nearcopy=1e-5),
    "cl_p10_lim_drop": dict(p=10, se="cluster", nearcopy=0.9e-6),
    "cl_p10_lim_keep": dict(p=10, se="cluster", nearcopy=1.1e-6),
    "cl_p10_band_keep": dict(p=10, se="cluster", nearcopy=1e-4),
    "cl_p10_band_drop": dict(p=10, se="cluster", nearcopy=1e-8),
    "cl_p10_lim_aw": dict(p=10, se="cluster", nearcopy=1e-6, weights="aw"),
    "iid_p10_lim": dict(p=10, se="unadjusted", nearcopy=1e-6),
    "cl_p40_lim": dict(p=40, se="cluster", nearcopy=1e-6),
}
EXCLUDED = {"auto_routing_retry_elapsed_seconds_"}


def data(name, spec):
    import numpy as np
    rng = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
    n, p = 60_000, spec["p"]
    a = np.sort(rng.integers(0, 9_000, n))
    b = rng.integers(0, 600, n)
    X = rng.normal(size=(n, p))
    if spec.get("collinear"):
        X[:, 1] = 2.0 * X[:, 0] - 0.5 * X[:, 2]
        X[:, p - 1] = X[:, p - 2] * (1.0 + 1e-9 * rng.normal(size=n))
    if spec.get("offset"):
        X[:, 0] += spec["offset"]
        X[:, p - 1] -= 0.5 * spec["offset"]
    if spec.get("nearcopy"):
        X[:, p - 1] = X[:, p - 2] + spec["nearcopy"] * rng.normal(size=n)
    out = dict(a=a.astype(np.int32), b=b.astype(np.int32))
    if spec.get("iv"):
        Z = rng.normal(size=(n, 3))
        X[:, :2] += 0.7 * Z[:, :2] + 0.3 * Z[:, 2:3]
        out["Z"] = np.asfortranarray(Z)
    out["y"] = X @ np.linspace(1.0, -1.0, p) + rng.normal(size=9_000)[a] + rng.normal(size=600)[b] + rng.normal(size=n)
    out["X"] = np.asfortranarray(X)
    if spec.get("weights") == "fw":
        out["w"] = rng.integers(1, 4, n).astype(np.float64)
    elif spec.get("weights"):
        out["w"] = rng.uniform(0.2, 3.0, n)
    return out


def child(module, name):
    import numpy as np
    spec = DESIGNS[name]
    d = data(name, spec)
    sys.path.insert(0, str(Path(module).resolve().parent))
    import py_hdfe_v11 as mod
    reg = mod.HdfeRegressor(se_type=spec["se"], num_threads=spec.get("threads", 8), tol=1e-8, max_iter=100000,
                            tolerance_mode=spec.get("mode", "reghdfe-comparable"), absorption_method="auto",
                            retain_fes=bool(spec.get("retain")))
    kw = {}
    if not spec.get("nofe"):
        kw["fes"] = [d["a"], d["b"]]
    if spec["se"] == "cluster":
        kw["clusters"] = [d["a"], d["b"]] if spec.get("twoway") else d["a"]
    if "w" in d:
        kw.update(weights=d["w"], fweights=spec.get("weights") == "fw", pweights=spec.get("weights") == "pw")
    if spec.get("iv"):
        kw.update(instruments=d["Z"], endogenous_idx=[0, 1])
    try:
        reg.fit(d["y"], d["X"], **kw)
    except Exception as error:  # a refusal is compared like any result: the same text in both
        print("RESULT " + json.dumps({"error": f"{type(error).__name__}: {error}"}))
        return

    def enc(v):
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return float(v).hex()
        if isinstance(v, np.ndarray):
            flat = v.ravel()
            return ([float(x).hex() for x in flat] if v.dtype.kind == "f" else [str(x) for x in flat]) + [
                list(v.shape)]
        if isinstance(v, (list, tuple)):
            return [enc(x) for x in v]
        if isinstance(v, dict):
            return {str(k): enc(x) for k, x in v.items()}
        return repr(type(v))
    out = {}
    for attr in sorted(dir(reg)):
        if attr.endswith("_") and not attr.startswith("_") and attr not in EXCLUDED:
            try:
                value = getattr(reg, attr)
            except Exception as error:
                out[attr] = f"<{type(error).__name__}>"
                continue
            if not callable(value):
                out[attr] = enc(value)
    print("RESULT " + json.dumps(out, sort_keys=True))


def fit(module, name, env_extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_") and k != "OMP_THREAD_LIMIT"}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_ABSORPTION_CACHE_MODE="off", PYTHONDONTWRITEBYTECODE="1")
    # The absorption routes of the base module, which iv_p12 left on 23dec2026 (tests/comparable_full_scope_contract.py).
    env.update(LATER, XHDFE_COMPARABLE_FULL_SCOPE="0")
    env.update(env_extra or {})
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), name], env=env,
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"child failed ({name}): {done.stderr[-1500:]}")
    return json.loads([line for line in done.stdout.splitlines() if line.startswith("RESULT ")][-1][7:])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--base-module")
    args = ap.parse_args()
    failures = 0

    def compare(name, what, cand, other, base=False):
        # The same module: every attribute. The base module: the shared attributes, and none of its own missing.
        nonlocal failures
        keys = set(cand) & set(other) if base else set(cand) | set(other)
        diff = sorted(k for k in keys if cand.get(k) != other.get(k))
        missing = sorted(set(other) - set(cand)) if base else []
        new = sorted(set(cand) - set(other)) if base else []
        bad = bool(diff or missing)
        print(("PASS " if not bad else "FAIL ") + f"{name} ({what}): {len(cand)} attributes" +
              (f", differing {diff[:6]}" if diff else "") +
              (f", missing in the candidate {missing[:6]}" if missing else "") +
              (f", new in the candidate {new}" if new else ""), flush=True)
        failures += bad

    for name in DESIGNS:
        cand = fit(args.module, name)
        compare(name, "XHDFE_COLLINEARITY_FIXED=0", cand, fit(args.module, name, {"XHDFE_COLLINEARITY_FIXED": "0"}))
        if args.base_module:
            compare(name, "base module", cand, fit(args.base_module, name), base=True)
    print("ALL PASS" if not failures else f"{failures} FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

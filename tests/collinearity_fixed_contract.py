#!/usr/bin/env python3
"""Contract of I1a (perf/cpu-overheads-20261130): the collinearity Gram of the clustered path in fixed local arrays
(at most 8 columns), reghdfe-comparable fits only.

    python3 -I -B tests/collinearity_fixed_contract.py --module <candidate .so> [--base-module <2.37.1 .so>]

Every fit runs in a fresh child process with XHDFE_OLS_FUSED_CLUSTER=0 and XHDFE_FIT_STATS_CHUNKED=0 (I1a alone).
Designs with 3, 6, 8 and 9 regressors, one of them an exact linear combination of two others and one a near copy
(relative noise 1e-9), clustered, with an intercept:
  1. comparable, I1a against XHDFE_COLLINEARITY_FIXED=0: the same omitted columns, b and V bit for bit (with 9
     regressors, the local tables of perf/fora-iteracoes-20261206 against the same switch);
  2. comparable, I1a: the same bits at 1, 8 and 24 threads;
  3. xhdfe-fast and comparable with XHDFE_COLLINEARITY_FIXED=0: the candidate gives the bits of the base module;
  4. 9 regressors (the dynamic path): the candidate gives the bits of the base module with I1a on.
Without --base-module (the CTest registration, one module) checks 3 and 4 are skipped.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from later_switches import LATER  # noqa: E402


def data(p, seed=20261130):
    import numpy as np
    rng = np.random.default_rng(seed + p)
    n = 250_000
    a = np.sort(rng.integers(0, 30_000, n))
    b = rng.integers(0, 2_000, n)
    X = rng.normal(size=(n, p))
    X[:, 1] = 2.0 * X[:, 0] - 0.5 * X[:, 2]                    # exact combination
    X[:, p - 1] = X[:, p - 2] * (1.0 + 1e-9 * rng.normal(size=n))  # near copy
    X = np.asfortranarray(X)
    y = X @ np.linspace(1.0, -1.0, p) + rng.normal(size=30_000)[a] + rng.normal(size=2_000)[b] + rng.normal(size=n)
    return y, X, [a.astype(np.int32), b.astype(np.int32)]


def child(module, case):
    import numpy as np
    sys.path.insert(0, str(Path(module).resolve().parent))
    import py_hdfe_v11 as mod
    y, X, fes = data(case["p"])
    m = mod.HdfeRegressor(se_type="cluster", num_threads=case["threads"], tol=1e-8, max_iter=100000,
                          tolerance_mode=case["mode"], absorption_method="auto")
    m.fit(y, X, fes=fes, clusters=fes[0])
    coef = np.asarray(m.coef_, dtype=np.float64)
    print("RESULT " + json.dumps(dict(
        coef=[float(v).hex() for v in coef],
        cov=[float(v).hex() for v in np.asarray(m.covariance_, dtype=np.float64).ravel()],
        omitted=[int(i) for i, v in enumerate(coef) if v == 0.0])))


def fit(module, case, env_extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_OLS_FUSED_CLUSTER": "0", "XHDFE_FIT_STATS_CHUNKED": "0",
                "PYTHONDONTWRITEBYTECODE": "1", **LATER})
    env.update(env_extra or {})
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), json.dumps(case)],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"child failed: {done.stderr[-1500:]}")
    return json.loads([l for l in done.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--base-module")
    args = ap.parse_args()
    failures = 0

    def check(ok, what):
        nonlocal failures
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        failures += 0 if ok else 1

    off = {"XHDFE_COLLINEARITY_FIXED": "0"}
    for p in (3, 6, 8, 9):
        comp = dict(p=p, mode="reghdfe-comparable", threads=8)
        fixed, dynamic = fit(args.module, comp), fit(args.module, comp, off)
        if p <= 8:
            check(fixed == dynamic, f"1 p={p}: I1a against the dynamic Gram (omitted {fixed['omitted']}; b, V equal)")
            check(all(fit(args.module, dict(comp, threads=t)) == fixed for t in (1, 24)),
                  f"2 p={p}: I1a bits equal at 1, 8 and 24 threads")
            if args.base_module:
                fast = dict(comp, mode="xhdfe-fast")
                check(fit(args.module, fast) == fit(args.base_module, fast),
                      f"3 p={p}: xhdfe-fast bits of the base module")
                check(dynamic == fit(args.base_module, comp), f"3 p={p}: dynamic Gram gives the bits of the base module")
        else:
            check(fixed == dynamic,
                  f"1 p={p}: the local tables against the dynamic Gram (omitted {fixed['omitted']}; b, V equal)")
            if args.base_module:
                check(fixed == fit(args.base_module, comp),
                      f"4 p={p}: the dynamic path gives the bits of the base module")
    if not args.base_module:
        print("SKIP 3 and 4: no base module", flush=True)
    print("COLLINEARITY_FIXED_CONTRACT PASS" if failures == 0 else f"COLLINEARITY_FIXED_CONTRACT FAIL {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], json.loads(sys.argv[3]))
    else:
        sys.exit(main())

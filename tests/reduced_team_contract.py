#!/usr/bin/env python3
"""A team smaller than the request gives the bits of the full team (1dec2026).

    python3 -I -B tests/reduced_team_contract.py --module <build>/py_hdfe_v11....so

With OMP_MAX_ACTIVE_LEVELS=0 every parallel region runs on one thread while the fit asks for eight. Each fit runs in a
fresh child process; for each design, the result with the reduced team must equal, bit for bit, the result of the same
module with its full team (coefficients, covariance, N and singletons), and the reduced fit must report one thread.

Two defects this contract caught (Astra round 03, 1dec2026):
- the frequency-weighted singleton scan with private counters merged a slot for every requested member, and read the
  empty vectors of the members the team did not have (2.37.1 and candidate 8: a segmentation fault);
- parallel_copy_doubles (src/fe_absorption.cpp) cut the copy into chunks of the requested count, so a smaller team
  copied only the first chunk and the accelerator diverged (2.37.1 with only the first correction: b off by 3.5 %).

Designs, all with three regressors and clusters on the first effect, reghdfe-comparable:
  private_weighted    the "private" shape of tests/singleton_runs_contract.py (two effects of 70,000 and 66,000
                      groups and a small one, 600,000 rows), frequency weights: both defects;
  private_unweighted  the same without weights;
  one_large_weighted  one effect of 200,000 groups (the atomic updates), frequency weights.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DESIGNS = ("private_weighted", "private_unweighted", "one_large_weighted")


def load_exact(module):
    """The extension at exactly this path (Astra round 04: importing by name from its folder took whichever module
    sat there)."""
    from importlib.machinery import ExtensionFileLoader
    from importlib.util import module_from_spec, spec_from_file_location
    path = Path(module).resolve(strict=True)
    loader = ExtensionFileLoader("py_hdfe_v11", str(path))
    spec = spec_from_file_location("py_hdfe_v11", path, loader=loader)
    mod = module_from_spec(spec)
    loader.exec_module(mod)
    sys.modules["py_hdfe_v11"] = mod
    return mod


def child(module, design):
    import numpy as np
    sys.path.insert(0, str(HERE))
    mod = load_exact(module)
    if design.startswith("private"):
        from singleton_runs_contract import data
        y, X, fes, w = data(False, design.endswith("_weighted"), "private")
    else:
        rng = np.random.default_rng(20261201)
        n = 600_000
        fes = [rng.integers(0, 200_000, n).astype(np.int32)]
        X = rng.normal(size=(n, 3))
        y = X @ np.array([0.3, -0.7, 1.1]) + rng.normal(size=200_000)[fes[0]] + rng.normal(size=n)
        w = rng.integers(1, 4, n).astype(np.float64)
    m = mod.HdfeRegressor(se_type="cluster", num_threads=8, tol=1e-8, max_iter=100000,
                          tolerance_mode="reghdfe-comparable", absorption_method="auto")
    if w is None:
        m.fit(y, X, fes=fes, clusters=fes[0])
    else:
        m.fit(y, X, fes=fes, weights=w, clusters=fes[0], fweights=True)
    print("RESULT " + json.dumps(dict(
        coef=[float(v).hex() for v in np.asarray(m.coef_, dtype=np.float64)],
        cov=[float(v).hex() for v in np.asarray(m.covariance_, dtype=np.float64).ravel()],
        nobs=int(m.nobs_), singletons=int(m.num_singletons_), threads_used=int(m.threads_used_))))


def fit(module, design, reduced):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "PYTHONDONTWRITEBYTECODE": "1"})
    if reduced:
        env["OMP_MAX_ACTIVE_LEVELS"] = "0"
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), design],
                          env=env, capture_output=True, text=True, timeout=900)
    if done.returncode != 0:
        return {"error": f"child exit {done.returncode}: {done.stderr[-300:]}"}
    return json.loads([l for l in done.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    args = ap.parse_args()
    failures = 0
    for design in DESIGNS:
        full, reduced = fit(args.module, design, False), fit(args.module, design, True)
        same = "error" not in full and "error" not in reduced and all(
            full[k] == reduced[k] for k in ("coef", "cov", "nobs", "singletons"))
        ok = same and reduced.get("threads_used") == 1 and full.get("threads_used") == 8
        failures += 0 if ok else 1
        detail = (f"N {reduced['nobs']}, singletons {reduced['singletons']}, threads {full['threads_used']} and "
                  f"{reduced['threads_used']}" if same else f"full {full.get('error') or full.get('coef')} / reduced "
                  f"{reduced.get('error') or reduced.get('coef')}")
        print(f"{'PASS' if ok else 'FAIL'} {design}: the reduced team gives the bits of the full team ({detail})",
              flush=True)
    print("REDUCED_TEAM_CONTRACT " + ("PASS" if failures == 0 else f"FAIL {failures}"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

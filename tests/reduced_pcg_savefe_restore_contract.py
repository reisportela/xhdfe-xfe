#!/usr/bin/env python3
"""The tier's diagnostics after an abandoned E1 projection (package D, round 09 E.2, 24 November 2026).

E1 (publish_savefe_projection, src/hdfe_regressor_v11.cpp) recomputes the projection of a comparable fit with
saved effects through the reduced tier; when that projection is not published (not certified, other levels,
an exception), the fit publishes its capturing primary and restores the tier's diagnostics, the finer blocks'
(reduced_pcg_fine_*_) included, to what they were before the projection. The test hook
XHDFE_TEST_SAVEFE_PROJECTION_ABANDON=1 makes E1 compute the projection and then not publish it.

Builds nothing; synthetic data only (the "lowmob" panel of tests/reduced_pcg_trace_final_contract.py, whose
E1 projection goes through the tier); one fresh process per fit, the caches off.

    python3 -I tests/reduced_pcg_savefe_restore_contract.py --module <build>/py_hdfe_v11....so

Checks (one FAIL line each; the last line is PASS or the count), every fit at the request 8:
  1. published: without the hook the projection goes through the tier (status 1) and the fit reports the
     attempt's finer blocks (reduced_pcg_fine_used_ at least 1, its blocks);
  2. abandoned: with the hook, the fit gives the bits and the tier diagnostics of the same fit with E1 off
     (XHDFE_SAVEFE_ACCURATE_PROJECTION=0: the capturing primary, the tier never entered): status 0, reason
     "savefe", no factor, no blocks, no kernel application, no repetition; the request and its source stay;
  3. the projection did run under the hook (the trace has its plan line), so check 2 is a restore, not an
     absence.
A module whose abandoned projection does not restore the finer blocks' diagnostics fails check 2.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def run_child(*args, **kwargs):
    """subprocess.run of one child fit; with XHDFE_TEST_LOCK naming a lock file (read by this parent only), the
    child runs holding that file's flock, one hold per child (package D, 24nov2026: a machine shared with timing
    measurements)."""
    path = os.environ.get("XHDFE_TEST_LOCK")
    if not path:
        return subprocess.run(*args, **kwargs)
    import fcntl
    with open(path) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return subprocess.run(*args, **kwargs)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)

FIELDS = ("reduced_pcg_status_", "reduced_pcg_reason_", "reduced_pcg_fine_request_", "reduced_pcg_fine_source_",
          "reduced_pcg_fine_used_", "reduced_pcg_fine_parts_", "reduced_pcg_hinted_applies_",
          "reduced_pcg_fine_alloc_failed_", "reduced_pcg_fine_retry_", "reduced_pcg_fine_retry_factor_",
          "reduced_pcg_cache_hit_")


def load(path: str):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lowmob():
    rng = np.random.default_rng(20261117)
    workers, years, firms = 20_000, 8, 2_000
    n = workers * years
    worker = np.repeat(np.arange(workers, dtype=np.int32), years)
    home = rng.integers(0, firms, workers, dtype=np.int32)
    firm = np.repeat(home, years)
    move = rng.random(n) < 0.03
    firm = np.where(move, rng.integers(0, firms, n, dtype=np.int32), firm).astype(np.int32)
    year = np.tile(np.arange(years, dtype=np.int32), workers)
    X = np.empty((n, 3), dtype=np.float64, order="F")
    for j in range(3):
        X[:, j] = rng.standard_normal(n)
    a_w, a_f = rng.standard_normal(workers), rng.standard_normal(firms)
    X[:, 0] += 0.4 * a_w[worker] + 0.4 * a_f[firm]
    y = 0.5 * X[:, 0] - 0.25 * X[:, 1] + a_w[worker] + a_f[firm] + year / 8.0 + rng.standard_normal(n)
    return y, X, [worker, firm, year]


def child(args) -> int:
    core = load(args.module)
    y, X, fes = lowmob()
    reg = core.HdfeRegressor(se_type="unadjusted", tol=1e-8, max_iter=100000, num_threads=4, symmetric_sweep=False,
                             absorption_method="auto", tolerance_mode="reghdfe-comparable", retain_fes=True,
                             drop_singletons=True, reduced_pcg_apply_fine=8)
    reg.fit(y, X, fes=fes)
    h = hashlib.sha256()
    for name in ("coef_", "covariance_", "residuals_", "num_iterations_", "abs_residual_rel_"):
        a = np.ascontiguousarray(np.asarray(getattr(reg, name)))
        h.update(name.encode() + a.tobytes())
    for e in reg.fe_effects_:
        h.update(np.ascontiguousarray(np.asarray(e)).tobytes())
    out = {"digest": h.hexdigest(), "method": int(reg.absorption_method_used),
           **{k: (v if isinstance(v, (bool, str)) else int(v)) for k, v in
              ((k, getattr(reg, k)) for k in FIELDS)}}
    Path(args.out).write_text(json.dumps(out, sort_keys=True))
    return 0


def run(script, module, out_dir, label, env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_ABSORPTION_CACHE_MODE": "off", "XHDFE_FE_STRUCTURE_MODE": "off",
                "XHDFE_MOBILITY_MODE": "off", "XHDFE_REDUCED_PCG_TRACE": "1", "OMP_WAIT_POLICY": "passive"})
    env.update(env_extra)
    out = out_dir / f"{label}.json"
    done = run_child([sys.executable, "-B", "-I", str(script), "--child", "--module", str(module), "--out",
                           str(out)], env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{label}: child failed ({done.returncode}): {done.stderr[-2000:]}")
    result = json.loads(out.read_text())
    result["plans"] = sum(1 for l in done.stderr.splitlines() if "xhdfe reduced_pcg event=plan" in l)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.child:
        return child(args)
    script, module = Path(__file__).resolve(), Path(args.module).resolve()
    checks = failures = 0

    def check(ok, what):
        nonlocal checks, failures
        checks += 1
        if not ok:
            failures += 1
            print(f"FAIL {what}")

    with tempfile.TemporaryDirectory(prefix="savefe_restore_") as tmp:
        out = Path(tmp)
        published = run(script, module, out, "published", {})
        abandoned = run(script, module, out, "abandoned", {"XHDFE_TEST_SAVEFE_PROJECTION_ABANDON": "1"})
        e1_off = run(script, module, out, "e1_off", {"XHDFE_SAVEFE_ACCURATE_PROJECTION": "0"})
        check(published["reduced_pcg_status_"] == 1 and published["reduced_pcg_fine_used_"] >= 1 and
              published["reduced_pcg_fine_parts_"] > 0,
              f"published: status {published['reduced_pcg_status_']}, factor {published['reduced_pcg_fine_used_']}, "
              f"blocks {published['reduced_pcg_fine_parts_']}")
        same = {k: (abandoned[k], e1_off[k]) for k in ("digest", "method") + FIELDS if abandoned[k] != e1_off[k]}
        check(not same and abandoned["reduced_pcg_status_"] == 0 and abandoned["reduced_pcg_reason_"] == "savefe" and
              abandoned["reduced_pcg_fine_used_"] == 0 and abandoned["reduced_pcg_fine_parts_"] == 0 and
              abandoned["reduced_pcg_hinted_applies_"] == 0 and not abandoned["reduced_pcg_fine_retry_"] and
              abandoned["reduced_pcg_fine_request_"] == "8" and abandoned["reduced_pcg_fine_source_"] == "request",
              f"abandoned: differs from E1 off in {same}; status {abandoned['reduced_pcg_status_']} reason "
              f"{abandoned['reduced_pcg_reason_']} factor {abandoned['reduced_pcg_fine_used_']} blocks "
              f"{abandoned['reduced_pcg_fine_parts_']}")
        check(abandoned["plans"] >= 1 and e1_off["plans"] == 0,
              f"the projection ran under the hook ({abandoned['plans']} plan lines; E1 off: {e1_off['plans']})")
        print(f"  published: status {published['reduced_pcg_status_']}, factor {published['reduced_pcg_fine_used_']} "
              f"on {published['reduced_pcg_fine_parts_']} blocks; abandoned: the bits and diagnostics of E1 off "
              f"({abandoned['plans']} plan line(s) of the abandoned projection)")
    if failures == 0:
        print(f"SAVEFE_RESTORE_PASS {checks} checks")
        return 0
    print(f"SAVEFE_RESTORE_FAIL {failures} of {checks} checks")
    return 1


if __name__ == "__main__":
    sys.exit(main())

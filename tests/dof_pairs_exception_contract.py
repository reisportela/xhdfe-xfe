#!/usr/bin/env python3
"""An exception inside the parallel region of the degrees-of-freedom pairs (package E, E2, 23 November
2026): in compute_fe_dof_reghdfe() (src/hdfe_regressor_v11.cpp), the loop that counts the components of
two or more pairs of effects on the fit's team when the team pass does not count them (it is also the
fallback taken when that pass has just failed for memory). A UnionFind that cannot get its memory there
used to end the process. The test hook XHDFE_TEST_DOF_TEAM_ALLOC_FAIL=pairs makes the team pass fall back
at its first allocation and the thread of the second pair throw std::bad_alloc.

Builds nothing; synthetic data generated in each child process; nothing is read from disk but the module.

    python3 -I tests/dof_pairs_exception_contract.py --module <build>/py_hdfe_v11....so

Checks (one FAIL line each; the last line is PASS or the count), on two designs of three effects (three
pairs): 300 000 rows, below the team pass's floor of 1 048 576 rows, where only the region fails; and (round
11, 24nov2026) 1 100 000 rows, above it, where the two failures follow each other (the team pass's first
allocation, then the region's second pair):
  1. with the hook, the fit at 4 threads raises MemoryError in Python and the process survives it (the child
     goes on, writes its receipt and exits normally);
  2. the regressor that raised publishes no estimates: its coefficient vector has exactly 0 entries (round 11:
     an exact size; a residual vector of any other size fails);
  3. without the hook the same fit succeeds at 4 threads with the degrees of freedom of the fit at one
     thread (today's serial loop, which never enters the region);
  4. (the large design) without the hook the team pass counts the pairs (its profile line
     "site=components_pass" under XHDFE_PROFILE_CPU=1); with XHDFE_TEST_DOF_TEAM_ALLOC_FAIL=1 (the first
     failure alone) it writes no such line, the region counts the pairs and the degrees of freedom are those
     of the plain fit; with the hook (both failures) no such line either.
A module whose region lets the exception escape fails check 1: its child dies (a negative return code).
"""
from __future__ import annotations

import argparse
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


def load(path: str):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def design(large=False):
    rng = np.random.default_rng(20261123)
    n = 1_100_000 if large else 300_000  # the large one above the team pass's floor of 1 048 576 rows
    fes = [rng.integers(0, 20_000, size=n), rng.integers(0, 3_000, size=n), rng.integers(0, 40, size=n)]
    X = rng.normal(size=(n, 2))
    y = X @ np.array([0.5, -0.2]) + rng.normal(size=n)
    for f in fes:
        y = y + rng.normal(size=int(f.max()) + 1)[f]
    return y, np.asfortranarray(X), [np.ascontiguousarray(f, dtype=np.int32) for f in fes]


def child(args) -> int:
    module = load(args.module)
    y, X, fes = design(args.large)
    out = {}
    reg = module.HdfeRegressor(se_type="robust", tol=1e-8, num_threads=args.threads,
                               tolerance_mode="reghdfe-comparable")
    try:
        reg.fit(y, X, fes=fes, clusters=None, weights=None, instruments=None, endogenous_idx=[], slopes=[])
        out["fit"] = "ok"
        out["df_a"] = float(reg.df_a_)
    except MemoryError:
        out["fit"] = "MemoryError"
    except Exception as exc:  # any other refusal is reported as such
        out["fit"] = type(exc).__name__
    try:
        out["coef_after"] = len(np.asarray(reg.coef_))
    except Exception as exc:
        out["coef_after"] = type(exc).__name__
    out["survived"] = True
    Path(args.out).write_text(json.dumps(out, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default="")
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    if args.child:
        return child(args)
    script = Path(__file__).resolve()
    checks = failures = 0

    def check(ok, what):
        nonlocal checks, failures
        checks += 1
        if not ok:
            failures += 1
            print(f"FAIL {what}")

    def run(label, threads, hook, large=False):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))}
        env.update({"XHDFE_GPU_BACKEND": "cpu", "OMP_WAIT_POLICY": "passive", "XHDFE_PROFILE_CPU": "1"})
        if hook:
            env["XHDFE_TEST_DOF_TEAM_ALLOC_FAIL"] = hook
        out = Path(tmp) / f"{label}.json"
        done = run_child([sys.executable, "-B", "-I", str(script), "--child", "--module",
                          str(Path(args.module).resolve()), "--threads", str(threads), "--out", str(out)] +
                         (["--large"] if large else []),
                         env=env, capture_output=True, text=True)
        result = json.loads(out.read_text()) if out.exists() else {}
        result["team_pass_lines"] = sum("site=components_pass" in line for line in (done.stderr or "").splitlines())
        return done.returncode, result

    with tempfile.TemporaryDirectory(prefix="dof_pairs_") as tmp:
        for large in (False, True):
            name = "1 100 000 rows" if large else "300 000 rows"
            tag = "large" if large else "small"
            rc, failed = run(f"{tag}_hook_t4", 4, "pairs", large)
            check(rc == 0 and failed.get("survived") is True,
                  f"{name}: the process survives the exception in the region (return code {rc})")
            check(failed.get("fit") == "MemoryError", f"{name}: the fit raises MemoryError: {failed.get('fit')}")
            check(failed.get("coef_after") == 0,
                  f"{name}: no estimates published after the failure (coefficients: {failed.get('coef_after')}, "
                  f"exactly 0 required)")
            rc4, plain4 = run(f"{tag}_plain_t4", 4, None, large)
            rc1, plain1 = run(f"{tag}_plain_t1", 1, None, large)
            check(rc4 == 0 and rc1 == 0 and plain4.get("fit") == "ok" and plain1.get("fit") == "ok" and
                  plain4.get("df_a") == plain1.get("df_a"),
                  f"{name}: without the hook the fit succeeds, df_a at 4 threads {plain4.get('df_a')} = at 1 "
                  f"{plain1.get('df_a')}")
            line = (f"  {name}: hook: return code {rc}, fit {failed.get('fit')}, coefficients after "
                    f"{failed.get('coef_after')}; without it: df_a {plain4.get('df_a')}")
            if large:
                rcf, first = run("large_first_failure_t4", 4, "1", True)
                check(plain4.get("team_pass_lines", 0) >= 1,
                      f"{name}: the team pass counts the pairs without the hook (components_pass lines "
                      f"{plain4.get('team_pass_lines')})")
                check(rcf == 0 and first.get("fit") == "ok" and first.get("team_pass_lines") == 0 and
                      first.get("df_a") == plain4.get("df_a"),
                      f"{name}: the first failure alone (k=1): the team pass falls back (components_pass lines "
                      f"{first.get('team_pass_lines')}), the region counts, df_a {first.get('df_a')} = "
                      f"{plain4.get('df_a')}")
                check(failed.get("team_pass_lines") == 0,
                      f"{name}: with the hook the team pass falls back before the region fails (components_pass "
                      f"lines {failed.get('team_pass_lines')})")
                line += (f"; team pass lines: plain {plain4.get('team_pass_lines')}, first failure "
                         f"{first.get('team_pass_lines')}, both {failed.get('team_pass_lines')}")
            print(line)
    if failures == 0:
        print(f"DOF_PAIRS_EXCEPTION_PASS {checks} checks")
        return 0
    print(f"DOF_PAIRS_EXCEPTION_FAIL {failures} of {checks} checks")
    return 1


if __name__ == "__main__":
    sys.exit(main())

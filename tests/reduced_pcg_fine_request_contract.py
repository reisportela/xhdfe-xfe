#!/usr/bin/env python3
"""The finer blocks of the reduced tier's segment pass as a request of the fit
(package D, 23 November 2026): the constructor argument
reduced_pcg_apply_fine=None|"auto"|1..8 (HdfeOptions::reduced_pcg_apply_fine),
with the process value behind it (XHDFE_REDUCED_PCG_APPLY_FINE, else the built-in
value), and the diagnostics of the fit (reduced_pcg_fine_*_, reduced_pcg_hinted_applies_,
reduced_pcg_cache_hit_).

Builds nothing; never run during a timing campaign. Synthetic data generated in
each child process (a worker-firm-year panel of about 2.4 M rows whose firms
take 2.5 MB at 4 lanes and whose 12 years are small levels, so that the factor
changes the last bits); nothing is read from disk except the module.

    python3 -I tests/reduced_pcg_fine_request_contract.py --module <build>/py_hdfe_v11....so

Each child runs with no XHDFE_* variable but those its step names, the absorption
cache off. A fit is compared by the raw bytes of its coefficients, covariance,
residuals, iterations, certificate and degrees of freedom. Checks (each failure
prints one FAIL line; the last line is PASS or the count):
  1. fresh processes, one fit each, at the requests 1, 8 and "auto": the design
     separates 1 from 8 (the residuals differ); 1 reports factor 1, 8 reports
     factor 8 on 8 x the blocks of 1; "auto" reports the factor its rule chose and
     gives the bits of a fresh process with that explicit factor;
  2. ONE process, the sequences 1 -> 8 -> 1 -> auto -> 1 and, in another,
     8 -> 1 -> 8 -> auto -> 8, one regressor object per request, each object used
     again later in the sequence: every fit gives the bits of the fresh process of
     its request (nothing of one request leaks into a fit of another); and (round 09,
     E.4) the same sequences on ONE regressor object reused, its request changed
     between fits through the property reduced_pcg_apply_fine, with the absorption
     cache on (XHDFE_ABSORPTION_CACHE in auto mode: the cache whose key carries the
     request; the FE-structure cache holds no request and stays off, as in the fresh
     processes): every fit misses the cache (the entry there is the previous
     request's) and gives the bits of the fresh process of its request, and a last fit
     at the same request as the one before reads its entry (a hit with the same
     bits), so the cache was on;
  3. precedence: the request against a contradicting environment (request 1 with
     XHDFE_REDUCED_PCG_APPLY_FINE=8, request 8 with it at 1), and no request with
     the environment at 8, at auto and at a value that is no request (9): the bits
     follow the request, else the environment, and reduced_pcg_fine_source_ says
     which ("request", "environment", "built-in"); the expectation of the built-in
     cases is kReducedPcgApplyFineBuiltIn as written in src/reduced_schur_pcg_entry.hpp
     of this test's tree (round 11: derived from the constant, never written here,
     never taken from the fit's own answer);
  4. invalid requests are refused at the constructor and by the property ("8",
     "Auto", 0, 9, -1, True, 2.0, numpy.True_); valid ones are read through
     __index__ (round 09, D): numpy.int64(8) and numpy.int32(3) are accepted, and an
     object whose __index__ is 8 and whose __int__ is 2 asks for 8;
  5. the repetition on the coarse blocks (package D, 2.5) through the test hook
     XHDFE_TEST_REDUCED_PCG_DECLINE=fine_memory at request 8: the attempt that took
     factor 8 declines for memory, the repetition publishes the fit (status 1)
     with the bits of a fresh factor-1 fit, reduced_pcg_fine_retry_ True,
     reduced_pcg_fine_retry_factor_ 8; and the failed reservation of the finer
     blocks (fine_alloc) at request 8: the coarse blocks run, the bits of factor 1,
     reduced_pcg_fine_alloc_failed_ True;
  6. (round 11, 24nov2026) the trace says what the fit's results say: at request 8 with
     XHDFE_TEST_REDUCED_PCG_DECLINE=geometry (the attempt declines before it chose a
     partition) and XHDFE_REDUCED_PCG_TRACE=1, the plan line's apply_fine_used equals
     reduced_pcg_fine_used_ (0) and its apply_parts reduced_pcg_fine_parts_ (0);
  7. (round 11) the constructor's docstring documents reduced_pcg_apply_fine and the
     property of that name has a docstring.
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
import re


def built_in_fine_request() -> str:
    """kReducedPcgApplyFineBuiltIn of this test's tree as the request the fit reports: "auto" for
    kReducedPcgApplyFineAuto (or -1), otherwise the factor (round 11, 24nov2026)."""
    text = (Path(__file__).resolve().parents[1] / "src" / "reduced_schur_pcg_entry.hpp").read_text()
    m = re.search(r"constexpr\s+int\s+kReducedPcgApplyFineBuiltIn\s*=\s*([^;]+);", text)
    if m is None:
        raise SystemExit("cannot read kReducedPcgApplyFineBuiltIn")
    value = m.group(1).strip()
    if value in ("kReducedPcgApplyFineAuto", "-1"):
        return "auto"
    if not value.isdigit() or not 1 <= int(value) <= 8:
        raise SystemExit(f"kReducedPcgApplyFineBuiltIn is neither automatic nor 1 to 8: {value}")
    return str(int(value))


FINE_BUILT_IN = built_in_fine_request()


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

SEED = 20261123
COMPARED = ("coef_", "covariance_", "residuals_", "num_iterations_", "abs_residual_rel_", "df_a_",
            "df_resid_", "nobs_", "converged_")
DIAGNOSTICS = ("reduced_pcg_status_", "reduced_pcg_reason_", "reduced_pcg_fine_request_",
               "reduced_pcg_fine_source_", "reduced_pcg_fine_used_", "reduced_pcg_fine_parts_",
               "reduced_pcg_hinted_applies_", "reduced_pcg_fine_alloc_failed_", "reduced_pcg_fine_retry_",
               "reduced_pcg_fine_retry_factor_", "reduced_pcg_fine_retry_parts_",
               "reduced_pcg_fine_retry_iters_", "reduced_pcg_cache_hit_")


def load(path: str):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def design(seed: int):
    rng = np.random.default_rng(seed)
    workers, firms, years = 300_000, 80_000, 12
    rows = rng.integers(4, 13, size=workers)
    worker = np.repeat(np.arange(workers), rows)
    n = worker.size
    start = rng.integers(0, 2, size=workers)
    year = np.minimum(start[worker] + np.concatenate([np.arange(r) for r in rows]), years - 1)
    home = rng.integers(0, firms, size=workers)
    move = rng.random(n) < 0.2
    firm = np.where(move, rng.integers(0, firms, size=n), home[worker])
    fes = [worker, firm, year]
    X = np.column_stack([rng.normal(size=n), 1.0e3 + rng.normal(size=n)])
    y = X @ np.array([0.5, 0.01]) + 0.3 * rng.normal(size=n)
    for f in fes:
        y = y + rng.normal(size=int(f.max()) + 1)[f]
    return y, np.asfortranarray(X), [np.ascontiguousarray(f, dtype=np.int32) for f in fes]


def digest(reg) -> str:
    h = hashlib.sha256()
    for name in COMPARED:
        value = np.ascontiguousarray(np.asarray(getattr(reg, name)))
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def make(module, request):
    kwargs = dict(se_type="cluster", tol=1e-8, max_iter=100000, fit_intercept=True, num_threads=16,
                  drop_singletons=True, retain_fes=False, symmetric_sweep=False, absorption_method="auto",
                  tolerance_mode="reghdfe-comparable")
    if request != "none":
        kwargs["reduced_pcg_apply_fine"] = request if request == "auto" else int(request)
    return module.HdfeRegressor(**kwargs)


def fit_once(reg, data):
    y, X, fes = data
    reg.fit(y, X, fes=fes, clusters=fes[0], weights=None, instruments=None, endogenous_idx=[], slopes=[])
    return {"digest": digest(reg), **{name: getattr(reg, name) for name in DIAGNOSTICS}}


class IndexNotInt:
    """__index__ and __int__ disagree: the request must be read through __index__ (round 09, D)."""

    def __index__(self):
        return 8

    def __int__(self):
        return 2


def child(args) -> int:
    module = load(args.module)
    out = Path(args.out)
    if args.kind == "badarg":
        values = {"'8'": "8", "'Auto'": "Auto", "0": 0, "9": 9, "-1": -1, "True": True, "2.0": 2.0,
                  "numpy.True_": np.True_, "numpy.int64(8)": np.int64(8), "numpy.int32(3)": np.int32(3),
                  "IndexNotInt": IndexNotInt()}
        outcome = {}
        for label, value in values.items():
            try:
                reg = module.HdfeRegressor(reduced_pcg_apply_fine=value)
                outcome["ctor " + label] = ["accepted", reg.reduced_pcg_apply_fine]
            except Exception as exc:
                outcome["ctor " + label] = [type(exc).__name__, None]
            reg = module.HdfeRegressor()
            try:
                reg.reduced_pcg_apply_fine = value
                outcome["set " + label] = ["accepted", reg.reduced_pcg_apply_fine]
            except Exception as exc:
                outcome["set " + label] = [type(exc).__name__, reg.reduced_pcg_apply_fine]
        # round 11: the docstrings of the argument and of the property
        outcome["doc ctor"] = any(
            line.startswith("reduced_pcg_apply_fine: the finer blocks")
            for line in (module.HdfeRegressor.__init__.__doc__ or "").splitlines()
        )
        outcome["doc property"] = "finer blocks" in (module.HdfeRegressor.reduced_pcg_apply_fine.__doc__ or "")
        (out / f"{args.label}.json").write_text(json.dumps(outcome, sort_keys=True))
        return 0
    if args.kind == "reuse":
        # One object, its request changed between fits; the caches come from the environment (launch).
        data = design(SEED)
        reg = make(module, "none")
        results = []
        sequence = args.requests.split(",")
        for request in sequence + [sequence[-1]]:
            reg.reduced_pcg_apply_fine = request if request == "auto" else int(request)
            results.append({"request": request, "property": reg.reduced_pcg_apply_fine, **fit_once(reg, data)})
        (out / f"{args.label}.json").write_text(json.dumps(results, sort_keys=True))
        return 0
    data = design(SEED)
    objects = {}
    results = []
    for request in args.requests.split(","):
        if request not in objects:
            objects[request] = make(module, request)
        results.append({"request": request, **fit_once(objects[request], data)})
    (out / f"{args.label}.json").write_text(json.dumps(results, sort_keys=True))
    return 0


def launch(script, module, out, label, kind, requests="", env_extra=None, keep_stderr=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_ABSORPTION_CACHE_MODE": "off",
                "XHDFE_FE_STRUCTURE_MODE": "off", "XHDFE_MOBILITY_MODE": "off", "OMP_WAIT_POLICY": "passive"})
    if env_extra:
        env.update(env_extra)
    command = [sys.executable, "-B", "-I", str(script), "--child", "--module", str(module), "--kind", kind,
               "--requests", requests, "--label", label, "--out", str(out)]
    done = run_child(command, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{label}: child failed ({done.returncode}): {done.stderr[-2000:]}")
    result = json.loads((out / f"{label}.json").read_text())
    return (result, done.stderr) if keep_stderr else result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--kind", default="")
    parser.add_argument("--requests", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if args.child:
        return child(args)

    script = Path(__file__).resolve()
    module = Path(args.module).resolve()
    checks = 0
    failures = 0

    def check(ok, what):
        nonlocal checks, failures
        checks += 1
        if not ok:
            failures += 1
            print(f"FAIL {what}")

    with tempfile.TemporaryDirectory(prefix="fine_request_") as tmp:
        out = Path(tmp)
        # 1. fresh references
        fresh = {}
        for request in ("1", "8", "auto"):
            fresh[request] = launch(script, module, out, f"fresh_{request}", "fit", request)[0]
        f1, f8, fa = fresh["1"], fresh["8"], fresh["auto"]
        check(f1["reduced_pcg_status_"] == 1 and f8["reduced_pcg_status_"] == 1 and fa["reduced_pcg_status_"] == 1,
              f"the tier publishes the three fresh fits: {f1['reduced_pcg_status_']} {f8['reduced_pcg_status_']} "
              f"{fa['reduced_pcg_status_']}")
        check(f1["digest"] != f8["digest"], "the design separates the factors 1 and 8 (equal residuals)")
        check(f1["reduced_pcg_fine_used_"] == 1 and f8["reduced_pcg_fine_used_"] == 8 and
              f8["reduced_pcg_fine_parts_"] == 8 * f1["reduced_pcg_fine_parts_"] and f8["reduced_pcg_hinted_applies_"] > 0,
              f"factors and blocks: 1 -> {f1['reduced_pcg_fine_used_']}/{f1['reduced_pcg_fine_parts_']}, "
              f"8 -> {f8['reduced_pcg_fine_used_']}/{f8['reduced_pcg_fine_parts_']}")
        for r, f in fresh.items():
            check(f["reduced_pcg_fine_request_"] == r and f["reduced_pcg_fine_source_"] == "request" and
                  not f["reduced_pcg_fine_retry_"] and not f["reduced_pcg_cache_hit_"],
                  f"request {r}: reported request {f['reduced_pcg_fine_request_']} from {f['reduced_pcg_fine_source_']}")
        chosen = str(fa["reduced_pcg_fine_used_"])
        if chosen not in fresh:
            fresh[chosen] = launch(script, module, out, f"fresh_{chosen}", "fit", chosen)[0]
        check(fa["digest"] == fresh[chosen]["digest"] and
              fa["reduced_pcg_fine_parts_"] == fresh[chosen]["reduced_pcg_fine_parts_"],
              f"auto chose factor {chosen} and gives the bits of a fresh explicit factor {chosen}")
        print(f"  fresh: factor 1 on {f1['reduced_pcg_fine_parts_']} blocks, factor 8 on "
              f"{f8['reduced_pcg_fine_parts_']}, auto chose {chosen} ({fa['reduced_pcg_fine_parts_']} blocks)")

        # 2. sequences in one process, objects reused
        for label, sequence in (("seq_181", "1,8,1,auto,1"), ("seq_818", "8,1,8,auto,8")):
            results = launch(script, module, out, label, "fit", sequence)
            for i, r in enumerate(results):
                ref = fresh[r["request"]]
                check(r["digest"] == ref["digest"] and r["reduced_pcg_fine_used_"] == ref["reduced_pcg_fine_used_"] and
                      r["reduced_pcg_fine_parts_"] == ref["reduced_pcg_fine_parts_"],
                      f"{label} fit {i} (request {r['request']}) differs from its fresh process")
            print(f"  {label}: {sequence} in one process, every fit equal to its fresh process")

        # 2b. (round 09, E.4) one object reused, its request changed through the property, caches on
        for label, sequence in (("reuse_181", "1,8,1,auto,1"), ("reuse_818", "8,1,8,auto,8")):
            caches = {"XHDFE_ABSORPTION_CACHE": str(out / f"{label}.abs"), "XHDFE_ABSORPTION_CACHE_MODE": "auto"}
            results = launch(script, module, out, label, "reuse", sequence, caches)
            for i, r in enumerate(results[:-1]):
                ref = fresh[r["request"]]
                check(r["digest"] == ref["digest"] and r["reduced_pcg_fine_used_"] == ref["reduced_pcg_fine_used_"] and
                      r["reduced_pcg_fine_parts_"] == ref["reduced_pcg_fine_parts_"] and
                      not r["reduced_pcg_cache_hit_"] and str(r["property"]) == r["request"] and
                      r["reduced_pcg_fine_request_"] == r["request"],
                      f"{label} fit {i} (request {r['request']}, property {r['property']}): hit "
                      f"{r['reduced_pcg_cache_hit_']} (must miss), bits of its fresh process "
                      f"{r['digest'] == ref['digest']}")
            last = results[-1]
            check(last["reduced_pcg_cache_hit_"] and last["digest"] == fresh[last["request"]]["digest"],
                  f"{label}: the last fit, at the request of the one before, reads its entry: hit "
                  f"{last['reduced_pcg_cache_hit_']}, bits of the fresh {last['request']} "
                  f"{last['digest'] == fresh[last['request']]['digest']}")
            print(f"  {label}: {sequence} on one object with the caches on, every fit equal to its fresh "
                  f"process, then a hit at the same request")

        # 3. precedence
        cases = (("req1_env8", "1", {"XHDFE_REDUCED_PCG_APPLY_FINE": "8"}, "1", "request"),
                 ("req8_env1", "8", {"XHDFE_REDUCED_PCG_APPLY_FINE": "1"}, "8", "request"),
                 ("none_env8", "none", {"XHDFE_REDUCED_PCG_APPLY_FINE": "8"}, "8", "environment"),
                 ("none_envauto", "none", {"XHDFE_REDUCED_PCG_APPLY_FINE": "auto"}, "auto", "environment"),
                 ("none_env0", "none", {"XHDFE_REDUCED_PCG_APPLY_FINE": "0"}, "1", "environment"),
                 ("none_env9", "none", {"XHDFE_REDUCED_PCG_APPLY_FINE": "9"}, None, "built-in"),
                 ("none_unset", "none", {}, None, "built-in"))
        for label, request, env, expected, source in cases:
            r = launch(script, module, out, label, "fit", request, env)[0]
            want = expected if expected is not None else FINE_BUILT_IN
            if want not in fresh:
                fresh[want] = launch(script, module, out, f"fresh_{want}", "fit", want)[0]
            check(r["reduced_pcg_fine_request_"] == want and r["reduced_pcg_fine_source_"] == source and
                  r["digest"] == fresh[want]["digest"],
                  f"{label}: request {r['reduced_pcg_fine_request_']} from {r['reduced_pcg_fine_source_']} "
                  f"(expected {want} from {source}), bits of fresh {want}: {r['digest'] == fresh[want]['digest']}")
        print(f"  precedence: request over environment, environment over the built-in value; built-in request "
              f"{FINE_BUILT_IN} (kReducedPcgApplyFineBuiltIn)")

        # 4. invalid requests
        bad = launch(script, module, out, "badarg", "badarg")
        expected = {"'8'": ["ValueError", None], "'Auto'": ["ValueError", None], "0": ["ValueError", None],
                    "9": ["ValueError", None], "-1": ["ValueError", None], "True": ["TypeError", None],
                    "2.0": ["TypeError", None], "numpy.True_": ["TypeError", None],
                    "numpy.int64(8)": ["accepted", 8], "numpy.int32(3)": ["accepted", 3],
                    "IndexNotInt": ["accepted", 8]}
        for label, want in expected.items():
            for where in ("ctor", "set"):
                got = bad.get(f"{where} {label}")
                check(got == want, f"{where} {label}: {got} (expected {want})")
        # 7. (round 11) the docstrings
        check(bad.get("doc ctor") is True and bad.get("doc property") is True,
              f"docstrings: the constructor documents reduced_pcg_apply_fine {bad.get('doc ctor')}, the property "
              f"{bad.get('doc property')}")

        # 5. the repetition and the failed reservation, through the test hook
        rep = launch(script, module, out, "hook_fine_memory", "fit", "8",
                     {"XHDFE_TEST_REDUCED_PCG_DECLINE": "fine_memory"})[0]
        check(rep["reduced_pcg_status_"] == 1 and rep["reduced_pcg_fine_retry_"] and
              rep["reduced_pcg_fine_retry_factor_"] == 8 and
              rep["reduced_pcg_fine_retry_parts_"] == f8["reduced_pcg_fine_parts_"] and
              rep["reduced_pcg_fine_used_"] == 1 and rep["digest"] == f1["digest"],
              f"fine_memory at 8: status {rep['reduced_pcg_status_']} retry {rep['reduced_pcg_fine_retry_']} "
              f"from {rep['reduced_pcg_fine_retry_factor_']}, factor {rep['reduced_pcg_fine_used_']}, bits of factor 1 "
              f"{rep['digest'] == f1['digest']}")
        alloc = launch(script, module, out, "hook_fine_alloc", "fit", "8",
                       {"XHDFE_TEST_REDUCED_PCG_DECLINE": "fine_alloc"})[0]
        check(alloc["reduced_pcg_status_"] == 1 and alloc["reduced_pcg_fine_alloc_failed_"] and
              not alloc["reduced_pcg_fine_retry_"] and alloc["reduced_pcg_fine_used_"] == 1 and
              alloc["digest"] == f1["digest"],
              f"fine_alloc at 8: status {alloc['reduced_pcg_status_']} alloc_failed "
              f"{alloc['reduced_pcg_fine_alloc_failed_']}, factor {alloc['reduced_pcg_fine_used_']}, bits of factor 1 "
              f"{alloc['digest'] == f1['digest']}")
        # 6. (round 11) the trace against the fit's results, an attempt that declines before its partition
        geo, err = launch(script, module, out, "hook_geometry_trace", "fit", "8",
                          {"XHDFE_TEST_REDUCED_PCG_DECLINE": "geometry", "XHDFE_REDUCED_PCG_TRACE": "1"},
                          keep_stderr=True)
        geo = geo[0]
        plans = [dict(t.split("=", 1) for t in line.split() if "=" in t)
                 for line in err.splitlines() if "reduced_pcg event=plan" in line]
        check(geo["reduced_pcg_status_"] == 2 and len(plans) == 1 and
              plans[0].get("apply_fine_used") == "0" and geo["reduced_pcg_fine_used_"] == 0 and
              plans[0].get("apply_parts") == "0" and geo["reduced_pcg_fine_parts_"] == 0,
              f"geometry decline at 8: status {geo['reduced_pcg_status_']}, plan lines {len(plans)}, trace "
              f"apply_fine_used {plans[0].get('apply_fine_used') if plans else None} apply_parts "
              f"{plans[0].get('apply_parts') if plans else None}, results {geo['reduced_pcg_fine_used_']} "
              f"{geo['reduced_pcg_fine_parts_']}")
        print(f"  hooks: fine_memory -> repetition from factor {rep['reduced_pcg_fine_retry_factor_']} "
              f"({rep['reduced_pcg_fine_retry_iters_']} iterations discarded), bits of factor 1; fine_alloc -> "
              f"coarse blocks, bits of factor 1")

    if failures == 0:
        print(f"FINE_REQUEST_PASS {checks} checks")
        return 0
    print(f"FINE_REQUEST_FAIL {failures} of {checks} checks")
    return 1


if __name__ == "__main__":
    sys.exit(main())

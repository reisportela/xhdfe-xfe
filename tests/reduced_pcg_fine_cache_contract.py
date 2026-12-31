#!/usr/bin/env python3
"""The identity of the absorption cache under the finer blocks of the reduced tier (package D, 3.1,
23 November 2026, with the additions of round 09, 24 November 2026): for a fit the CPU tier can take by
its options, the key identifies the partition of the tier's segment pass (the policy in force, the
explicit factor or the automatic rule with its version, and the base blocks). Other fits share the
key across factor requests. A fit whose tier took a transient memory fallback writes no entry.

Builds nothing; never run during a timing campaign. Synthetic data generated in each child process
(the worker-firm-year panel of tests/reduced_pcg_fine_request_contract.py, about 2.4 M rows, on which
the factors 1 and 8 give different last bits; for saved effects the low-mobility panel of
tests/reduced_pcg_trace_final_contract.py, whose E1 projection goes through the tier); nothing is read
from disk but the modules and the cache files this test writes in its own temporary folder.

    python3 -I tests/reduced_pcg_fine_cache_contract.py --module <build>/py_hdfe_v11....so \\
        [--published-module <a 2.34.2 module>]

Each child is a fresh process with no XHDFE_* variable but those its step names; one fit; the cache is
configured through XHDFE_ABSORPTION_CACHE and XHDFE_ABSORPTION_CACHE_MODE (read or write). A fit is
compared by the raw bytes of its coefficients, covariance, residuals, iterations, certificate and
degrees of freedom (and of its saved effects); a hit is reduced_pcg_cache_hit_ True (for the 2.34.2
module, which has no such result, its reduced_pcg_reason_ "cache"). Checks (one FAIL line each; the
last line is PASS or the count):
  1. across processes, one file per writer: a writer at the request 1, 8 or "auto" writes its entry
     (its bits are those of the fresh fit); a reader at the same request hits it and gives the writer's
     bits; a reader at either other request misses it and gives its own fresh bits;
  2. the four transient fallbacks, each "inject the failure -> write -> remove the failure -> read ->
     compare with a fresh fit": the finer blocks not allocated (XHDFE_TEST_REDUCED_PCG_DECLINE=fine_alloc),
     the repetition on the coarse blocks (fine_memory), a decline for memory that leaves the fit to the
     chain (bad_alloc), and an exception where the repetition starts (fine_retry_throw, round 09 A: the
     fit reports the repetition, reduced_pcg_fine_retry_ True); each at the request 8: the fit completes
     and writes no entry (the file is not created), and the reader without the failure misses and gives
     the fresh bits of the request 8; the positive control writes and is read without any failure;
  3. two capacities: base blocks of 64 (XHDFE_TEST_DETERMINISTIC_CAPACITY=64) and of 48 (this host,
     the floor) give different bits at the request 8; the entry written under 64 is a miss under 48
     (the reader's fresh bits) and a hit under 64 (the writer's bits), the positive control at equal
     capacity;
  4. (round 09 B, round 11) the fits the tier cannot take share entries between factor requests: in the fast mode, in a
     weighted comparable fit, in an unweighted IV fit and with a forced solver (XHDFE_USE_KRYLOV=1), an entry
     written at the request 1 is read at "auto" and at 8, and an entry written at "auto" is read at 1, each
     with the writer's bits (the IV fit under XHDFE_COMPARABLE_FULL_SCOPE=0 and the weighted one under
     XHDFE_REDUCED_PCG_WEIGHTS=0: by default the tier takes both since 23dec2026, and an entry written at 8 is
     a miss at 1 and a hit at 8). With --published-module
     the ambiguous v5 fast and three-effect weighted entries miss both ways. The migration fixture covers v5 compatibility for the proven families.
     The parity floor off is not reachable from
     Python (only slope fits, which use no cache, turn it off) and is covered by inspection;
  5. (round 09 B) a fit with saved effects that the tier serves keeps the partition in
     its key: its entry written at 8 is a miss at 1 (the reader's fresh bits) and a hit at 8. What the hit
     gives after G1: the writer's b, V, residuals, each saved effect and recovery diagnostics by bytes.
     The writer's residuals, b and V equal those of the fit without saved effects. Both pass the reconstruction criterion at the FE tolerance.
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

SEED = 20261123
COMPARED = ("coef_", "covariance_", "residuals_", "num_iterations_", "abs_residual_rel_", "df_a_",
            "df_resid_", "nobs_", "converged_")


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


def lowmob_design():
    """The "lowmob" panel of tests/reduced_pcg_trace_final_contract.py: E1 projects it through the tier."""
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
    module = load(args.module)
    savefe = args.kind in ("savefe", "savefe_plain")  # the plain one: the same fit without saved effects
    retain = args.kind == "savefe"
    if savefe:
        y, X, fes = lowmob_design()
        weights = None
        kwargs = dict(se_type="unadjusted", tol=1e-8, max_iter=100000, num_threads=4, symmetric_sweep=False,
                      absorption_method="auto", tolerance_mode="reghdfe-comparable", retain_fes=retain,
                      drop_singletons=True)
        clusters = None
    else:
        y, X, fes = design(SEED)
        weights = np.random.default_rng(31).uniform(0.5, 2.0, size=y.size) if args.kind == "weighted" else None
        instruments, endogenous = None, []
        if args.kind == "iv":  # x1 endogenous, instrumented by a column correlated with it
            z = X[:, 0] + np.random.default_rng(37).normal(size=y.size)
            instruments, endogenous = np.asfortranarray(z.reshape(-1, 1)), [0]
        kwargs = dict(se_type="cluster", tol=1e-8, max_iter=100000, fit_intercept=True, num_threads=16,
                      drop_singletons=True, retain_fes=False, symmetric_sweep=False, absorption_method="auto",
                      tolerance_mode="xhdfe-fast" if args.kind == "fast" else "reghdfe-comparable")
        clusters = fes[0]
    if savefe:
        instruments, endogenous = None, []
    if not args.published:
        kwargs["reduced_pcg_apply_fine"] = args.request if args.request == "auto" else int(args.request)
    reg = module.HdfeRegressor(**kwargs)
    reg.fit(y, X, fes=fes, clusters=clusters, weights=weights, instruments=instruments, endogenous_idx=endogenous,
            slopes=[])
    h = hashlib.sha256()
    for name in COMPARED:
        value = np.ascontiguousarray(np.asarray(getattr(reg, name)))
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(value.tobytes())
    fe = hashlib.sha256()
    fe_aggr = []
    effect_digests = []
    extra = {}
    if savefe:
        # Digests of the published blocks and the reconstruction under the FE tolerance.
        r = np.ascontiguousarray(np.asarray(reg.residuals_, dtype=np.float64))
        b = np.asarray(reg.coef_, dtype=np.float64).ravel()
        fe_sum = np.zeros_like(y)
        for effect in (reg.fe_effects_ if retain else []):
            a = np.asarray(effect, dtype=np.float64)
            fe_sum += a
        if r.size == y.size and b.size == X.shape[1] + 1:
            partial = (y - X @ b[:-1]) - b[-1]
            defect = np.abs(partial.astype(np.longdouble) - fe_sum - r)
            operations = 2 * b.size + len(fes) + 8
            u = np.longdouble(2) ** -53
            gamma = operations * u / (1 - operations * u)
            rounding = gamma * (np.abs(partial) + np.abs(fe_sum) + np.abs(r))
            beyond_roundoff = np.maximum(0, defect - rounding)
            extra["recon"] = float(np.max(defect))
            extra["recon_relative"] = float(
                np.linalg.norm(beyond_roundoff) / np.hypot(np.linalg.norm(partial), np.linalg.norm(r))
            )
        extra["res_digest"] = hashlib.sha256(r.tobytes()).hexdigest()
        extra["b_digest"] = hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()
        extra["V_digest"] = hashlib.sha256(
            np.ascontiguousarray(np.asarray(reg.covariance_, dtype=np.float64)).tobytes()).hexdigest()
    if retain:
        for effect in reg.fe_effects_:
            a = np.asarray(effect, dtype=np.float64)
            bits = np.ascontiguousarray(a).tobytes()
            fe.update(bits)
            effect_digests.append(hashlib.sha256(bits).hexdigest())
            fe_aggr.append([float(np.nanmean(a)), float(np.nanstd(a, ddof=1)), float(np.nanmin(a)),
                            float(np.nanmax(a))])
    reason = str(reg.reduced_pcg_reason_)
    out = {"digest": h.hexdigest(), "fe_digest": fe.hexdigest(), "fe_aggr": fe_aggr,
           "effects": effect_digests, **extra,
           "b": np.asarray(reg.coef_, dtype=np.float64).ravel().tolist(),
           "V": np.asarray(reg.covariance_, dtype=np.float64).tolist(),
           "hit": bool(getattr(reg, "reduced_pcg_cache_hit_", reason == "cache")) or reason == "cache",
           "status": int(reg.reduced_pcg_status_), "reason": reason,
           "used": int(getattr(reg, "reduced_pcg_fine_used_", -1)),
           "parts": int(getattr(reg, "reduced_pcg_fine_parts_", -1)),
           "retry": bool(getattr(reg, "reduced_pcg_fine_retry_", False)),
           "alloc_failed": bool(getattr(reg, "reduced_pcg_fine_alloc_failed_", False)),
           "method": int(reg.absorption_method_used),
           "recovery": [bool(reg.fe_recovery_converged_), int(reg.fe_recovery_iterations_),
                        float(reg.fe_recovery_max_delta_).hex()]}
    Path(args.out).write_text(json.dumps(out, sort_keys=True))
    return 0


def bounded_gaps(w, r):
    """The reader r against the writer w (the reference): max |db|/max(1,|b_w|), max |dV|/sqrt(Vw_jj Vw_kk) over
    the entries whose writer's diagonal is positive. Nonfinite and negative variances fail, and a zero variance
    requires a zero row and column on both sides. The third value is the largest
    relative gap of the saved effects' mean, sd, min and max, |dx|/max(1,|x_w|)."""
    bw, br = np.asarray(w["b"]), np.asarray(r["b"])
    if bw.shape != br.shape or not (np.isfinite(bw).all() and np.isfinite(br).all()):
        return float("inf"), float("inf"), float("inf")
    gap_b = float(np.max(np.abs(br - bw) / np.maximum(1.0, np.abs(bw)))) if bw.size else 0.0
    Vw, Vr = np.asarray(w["V"]), np.asarray(r["V"])
    gap_v = float("inf")
    if Vw.shape == Vr.shape == (bw.size, bw.size) and np.isfinite(Vw).all() and np.isfinite(Vr).all():
        dw, dr = np.diag(Vw), np.diag(Vr)
        if not (np.any(dw < 0) or np.any(dr < 0)) and np.array_equal(dw == 0, dr == 0):
            pos = dw > 0
            mask = np.outer(pos, pos)
            if np.all(Vw[~mask] == 0) and np.all(Vr[~mask] == 0):
                sd = np.sqrt(dw[pos])
                gap_v = float(np.max(np.abs(Vr - Vw)[mask] / np.outer(sd, sd).ravel())) if pos.any() else 0.0
    ew, er = np.asarray(w["fe_aggr"], dtype=float), np.asarray(r["fe_aggr"], dtype=float)
    if ew.shape != er.shape or not (np.isfinite(ew).all() and np.isfinite(er).all()):
        gap_e = float("inf")
    else:
        gap_e = float(np.max(np.abs(er - ew) / np.maximum(1.0, np.abs(ew)))) if ew.size else 0.0
    return gap_b, gap_v, gap_e


def run(script, module, out_dir, label, request, cache=None, mode="off", env_extra=None, kind="main",
        published=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_FE_STRUCTURE_MODE": "off", "XHDFE_MOBILITY_MODE": "off",
                "OMP_WAIT_POLICY": "passive", "XHDFE_ABSORPTION_CACHE_MODE": mode})
    if cache is not None:
        env["XHDFE_ABSORPTION_CACHE"] = str(cache)
    if env_extra:
        env.update(env_extra)
    out = out_dir / f"{label}.json"
    command = [sys.executable, "-B", "-I", str(script), "--child", "--module", str(module), "--request",
               str(request), "--out", str(out), "--kind", kind] + (["--published"] if published else [])
    done = run_child(command, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{label}: child failed ({done.returncode}): {done.stderr[-2000:]}")
    result = json.loads(out.read_text())
    result["label"] = label  # round 11: the saved-effects children leave <label>.resid.npy beside it
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--published-module", default="")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--request", default="1")
    parser.add_argument("--kind", default="main")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if args.child:
        return child(args)
    script = Path(__file__).resolve()
    module = Path(args.module).resolve()
    checks = failures = 0

    def check(ok, what):
        nonlocal checks, failures
        checks += 1
        if not ok:
            failures += 1
            print(f"FAIL {what}")

    with tempfile.TemporaryDirectory(prefix="fine_cache_") as tmp:
        out = Path(tmp)
        fresh = {r: run(script, module, out, f"fresh_{r}", r) for r in ("1", "8", "auto")}
        check(fresh["1"]["digest"] != fresh["8"]["digest"], "the design separates the factors 1 and 8")
        # 1. one file per writer, read by fresh processes at every request
        for w in ("1", "8", "auto"):
            cache = out / f"w{w}.cache"
            wr = run(script, module, out, f"write_{w}", w, cache, "write")
            check(cache.exists() and not wr["hit"] and wr["digest"] == fresh[w]["digest"],
                  f"writer {w}: entry written {cache.exists()}, bits of its fresh fit {wr['digest'] == fresh[w]['digest']}")
            for r in ("1", "8", "auto"):
                rd = run(script, module, out, f"read_{w}_by_{r}", r, cache, "read")
                if r == w:
                    check(rd["hit"] and rd["digest"] == wr["digest"],
                          f"entry of {w} read at {r}: hit {rd['hit']}, writer's bits {rd['digest'] == wr['digest']}")
                else:
                    check(not rd["hit"] and rd["digest"] == fresh[r]["digest"],
                          f"entry of {w} read at {r}: hit {rd['hit']} (must miss), own fresh bits "
                          f"{rd['digest'] == fresh[r]['digest']}")
        print("  1: entries of 1, 8 and auto each read only at their own request, across processes")
        # 2. the four transient fallbacks, and the positive control
        for hook in ("fine_alloc", "fine_memory", "bad_alloc", "fine_retry_throw"):
            cache = out / f"fallback_{hook}.cache"
            wr = run(script, module, out, f"fallback_write_{hook}", "8", cache, "write",
                     {"XHDFE_TEST_REDUCED_PCG_DECLINE": hook})
            memory = wr["status"] == 2 and wr["reason"] == "memory"
            took = {"fine_alloc": wr["alloc_failed"], "fine_memory": wr["retry"], "bad_alloc": memory,
                    "fine_retry_throw": wr["retry"] and memory}[hook]
            check(took and not cache.exists(),
                  f"{hook} at 8: fallback taken {took} (status {wr['status']} reason {wr['reason']} repetition "
                  f"{wr['retry']}), entry written {cache.exists()} (must not be)")
            rd = run(script, module, out, f"fallback_read_{hook}", "8", cache, "read")
            check(not rd["hit"] and rd["digest"] == fresh["8"]["digest"],
                  f"{hook}: the reader without the failure misses ({not rd['hit']}) and gives the fresh bits of 8 "
                  f"({rd['digest'] == fresh['8']['digest']})")
        cache = out / "fallback_control.cache"
        wr = run(script, module, out, "fallback_write_control", "8", cache, "write")
        rd = run(script, module, out, "fallback_read_control", "8", cache, "read")
        check(cache.exists() and rd["hit"] and rd["digest"] == wr["digest"] == fresh["8"]["digest"],
              "the positive control: written, read back, the fresh bits of 8")
        print("  2: no entry after fine_alloc, fine_memory, bad_alloc or fine_retry_throw (which reports the "
              "repetition); the control writes and reads")
        # 3. two capacities
        cap = {"XHDFE_TEST_DETERMINISTIC_CAPACITY": "64"}
        f64 = run(script, module, out, "fresh_8_cap64", "8", env_extra=cap)
        check(f64["digest"] != fresh["8"]["digest"] and f64["parts"] != fresh["8"]["parts"],
              f"capacities 64 and 48 give other blocks ({f64['parts']} and {fresh['8']['parts']}) and other bits")
        cache = out / "cap64.cache"
        wr = run(script, module, out, "cap_write_64", "8", cache, "write", cap)
        rd48 = run(script, module, out, "cap_read_48", "8", cache, "read")
        rd64 = run(script, module, out, "cap_read_64", "8", cache, "read", cap)
        check(cache.exists() and wr["digest"] == f64["digest"], "the writer under 64 gives its fresh bits")
        check(not rd48["hit"] and rd48["digest"] == fresh["8"]["digest"],
              f"the entry of 64 read under 48: hit {rd48['hit']} (must miss), fresh bits of 48 "
              f"{rd48['digest'] == fresh['8']['digest']}")
        check(rd64["hit"] and rd64["digest"] == wr["digest"],
              f"the entry of 64 read under 64 (positive control): hit {rd64['hit']}, writer's bits "
              f"{rd64['digest'] == wr['digest']}")
        print(f"  3: base blocks of 64 ({f64['parts']} blocks at 8) and 48 ({fresh['8']['parts']}): a miss across, "
              f"a hit at equal capacity")
        # 4. the fits the tier cannot take share the key across factor requests
        published = Path(args.published_module).resolve() if args.published_module else None
        for kind in ("fast", "weighted", "iv", "krylov"):
            env_kind = {"krylov": {"XHDFE_USE_KRYLOV": "1"}, "iv": {"XHDFE_COMPARABLE_FULL_SCOPE": "0"},
                        "weighted": {"XHDFE_REDUCED_PCG_WEIGHTS": "0"}}.get(kind)
            child_kind = "main" if kind == "krylov" else kind
            base = run(script, module, out, f"{kind}_fresh_1", "1", kind=child_kind, env_extra=env_kind)
            for w, readers in (("1", ("auto", "8")), ("auto", ("1",))):
                cache = out / f"{kind}_w{w}.cache"
                wr = run(script, module, out, f"{kind}_write_{w}", w, cache, "write", env_kind, kind=child_kind)
                check(cache.exists() and not wr["hit"] and wr["digest"] == base["digest"],
                      f"{kind}: writer {w} wrote {cache.exists()} with the fresh bits {wr['digest'] == base['digest']}")
                for r in readers:
                    rd = run(script, module, out, f"{kind}_read_{w}_by_{r}", r, cache, "read", env_kind,
                             kind=child_kind)
                    check(rd["hit"] and rd["digest"] == wr["digest"],
                          f"{kind}: the entry of {w} read at {r}: hit {rd['hit']} (must hit), writer's bits "
                          f"{rd['digest'] == wr['digest']}")
            if published is not None and kind in ("fast", "weighted"):
                cache = out / f"{kind}_published.cache"
                wp = run(script, published, out, f"{kind}_published_write", "1", cache, "write", kind=kind,
                         published=True)
                rd = run(script, module, out, f"{kind}_read_published_by_auto", "auto", cache, "read", env_kind,
                         kind=kind)
                check(cache.exists() and not rd["hit"] and rd["digest"] == base["digest"],
                      f"{kind}: the old ambiguous entry is a miss with the reader's fresh bits")
                cache = out / f"{kind}_new_for_published.cache"
                wn = run(script, module, out, f"{kind}_new_write_auto", "auto", cache, "write", env_kind, kind=kind)
                rp = run(script, published, out, f"{kind}_published_read", "1", cache, "read", kind=kind,
                         published=True)
                check(cache.exists() and not rp["hit"] and rp["digest"] == wp["digest"],
                      f"{kind}: the old reader misses a v6 writer and gives its own bits")
        print("  4: fast, weighted, IV and forced-solver fits: entries shared across requests" +
              (", with misses of the ambiguous families across versions" if published is not None else
               " (no --published-module: no check against 2.34.2)"))
        for kind in ("iv", "weighted"):
            own1 = run(script, module, out, f"{kind}_tier_fresh_1", "1", kind=kind)
            cache = out / f"{kind}_tier_w8.cache"
            own8 = run(script, module, out, f"{kind}_tier_write_8", "8", cache, "write", kind=kind)
            by1 = run(script, module, out, f"{kind}_tier_read_8_by_1", "1", cache, "read", kind=kind)
            by8 = run(script, module, out, f"{kind}_tier_read_8_by_8", "8", cache, "read", kind=kind)
            check(cache.exists() and own8["status"] == 1 and not by1["hit"] and by1["digest"] == own1["digest"] and
                  by8["hit"] and by8["digest"] == own8["digest"],
                  f"{kind} by default: served by the tier (status {own8['status']}), the entry of 8 read at 1: hit "
                  f"{by1['hit']} (must miss), fresh bits {by1['digest'] == own1['digest']}; at 8: hit {by8['hit']}, "
                  f"writer's bits {by8['digest'] == own8['digest']}")
        # 5. saved effects through the tier keep the partition in their key (what the hit gives: round 11)
        s1 = run(script, module, out, "savefe_fresh_1", "1", kind="savefe")
        cache = out / "savefe_w8.cache"
        w8 = run(script, module, out, "savefe_write_8", "8", cache, "write", kind="savefe")
        r1 = run(script, module, out, "savefe_read_8_by_1", "1", cache, "read", kind="savefe")
        r8 = run(script, module, out, "savefe_read_8_by_8", "8", cache, "read", kind="savefe")
        # Since 23dec2026 the tier serves the fit with saved effects itself, joint factor included
        # (tests/savefe_tier_effects_contract.py), so its pair is the plain fit as it runs by default.
        p8 = run(script, module, out, "savefe_plain_8", "8", kind="savefe_plain")
        check(cache.exists() and w8["status"] == 1 and w8["used"] >= 1,
              f"saved effects at 8: entry written {cache.exists()}, served by the tier (status "
              f"{w8['status']}, factor {w8['used']})")
        check(not r1["hit"] and r1["digest"] == s1["digest"],
              f"saved effects: the entry of 8 read at 1: hit {r1['hit']} (must miss), own fresh bits "
              f"{r1['digest'] == s1['digest']}")
        check(r1["fe_digest"] == s1["fe_digest"],
              "saved effects: the reader at 1 gives the saved effects of its own fresh fit")
        check(r8["hit"], f"saved effects: the entry of 8 read at 8 (positive control): hit {r8['hit']}")
        for field in ("b_digest", "V_digest", "res_digest", "effects", "recovery", "digest"):
            check(r8[field] == w8[field], f"saved effects: the hit restitutes the writer's {field} by bytes")
        gap_b, gap_v, _ = bounded_gaps(w8, r8)
        check(gap_b <= 1e-9 and gap_v <= 1e-8,
              f"saved effects: the hit's b and V within the contract of the writer's: b {gap_b:.2e} (1e-9), "
              f"V {gap_v:.2e} (1e-8)")
        # the bound's own negative control: a reader moved beyond each limit fails it
        off_b = dict(r8, b=[x + 1e-8 * max(1.0, abs(x)) for x in r8["b"]])
        off_v = dict(r8, V=[[v + 1e-7 * abs(v) + 1e-300 for v in row] for row in r8["V"]])
        caught = (bounded_gaps(w8, off_b)[0] > 1e-9, bounded_gaps(w8, off_v)[1] > 1e-8)
        check(all(caught), f"saved effects: the bound fails a reader moved beyond it (b, V): {caught}")
        check(w8.get("res_digest") == p8.get("res_digest") and w8.get("b_digest") == p8.get("b_digest") and
              w8.get("V_digest") == p8.get("V_digest"),
              f"saved effects: the writer's residuals, b and V equal the fit without saved effects bit for bit: "
              f"residuals {w8.get('res_digest') == p8.get('res_digest')}, b {w8.get('b_digest') == p8.get('b_digest')}, "
              f"V {w8.get('V_digest') == p8.get('V_digest')}")
        check(r8.get("recon_relative") == w8.get("recon_relative") and
              w8.get("recon_relative", float("inf")) <= 1e-6,
              f"saved effects: reader and writer have the same reconstruction under the FE tolerance "
              f"({r8.get('recon_relative')}, limit 1e-6)")
        print(f"  5: saved effects through the tier (status {w8['status']}, factor {w8['used']}, method "
              f"{w8['method']}): a miss at 1, a hit at 8 with b {gap_b:.2e} and V {gap_v:.2e} from the writer; the "
              f"writer equals the fit without saved effects; the reader's reconstruction {r8.get('recon')}")
    if failures == 0:
        print(f"FINE_CACHE_PASS {checks} checks")
        return 0
    print(f"FINE_CACHE_FAIL {failures} of {checks} checks")
    return 1


if __name__ == "__main__":
    sys.exit(main())

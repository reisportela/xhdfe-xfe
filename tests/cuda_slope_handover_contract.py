#!/usr/bin/env python3
"""Contract of the acceptance of a stalled CG stage's iterate in the CUDA heterogeneous-slope continuation (2.38.1,
fix/gpu-slope-seed-20261201; slopecgaccept(), slope_cg_accept, HdfeOptions::cuda_slope_cg_accept). The file keeps the
name of the first version of the fix (the hand-over, withdrawn after Astra's round 01); renaming it is the owner's call.

In an automatic refinement stage of a reghdfe-comparable CUDA fit with heterogeneous slopes, when the slow-mode stall
rule stops the block CG (cuda_cg_breakdown_reason 1), the iterate it left is certified on the original data and
accepted when the certificate and the slope-block target pass; any other breakdown, the budget, an explicit criterion
and fits with retained effects keep the restarts of 2.38.0. Evidence: Verifications/gpu_slope_seed_20261201/.

    python3 -I -B tests/cuda_slope_handover_contract.py --module <CUDA .so> --cpu-module <CPU .so> \
        [--base-module <CUDA .so of the published release>]

Every fit runs in a fresh child process (switches and test hooks are read once per process). Synthetic data only.
Two designs: the large one (600,000 rows, 60,000 workers, 20,000 firms, two slopes on the firm; its first solve stops
at a slope-block residual of about 1.1e-9, so the continuation runs; with XHDFE_CG_ITER_CAP=10 the first refinement
stage hands its iterate to the CG, which converges in 3) and Astra's small one (2,048 rows, 480 workers, 160 firms,
tol 1e-6). XHDFE_TEST_CUDA_CG_BREAKDOWN=k breaks the first CG stage at its iteration k as a plain breakdown, "k:stall"
as the slow-mode stall rule, "k:all" every CG stage. Checks, graded on the traces stage by stage:
  1. slope_cg_accept accepts None, True and False and rejects anything else with TypeError;
  2. large design without a forced breakdown: on and off agree with the CPU (|db| <= 1e-9 max(1,|b|), |dse| <= 1e-7);
  3. large design, stall at CG iteration 3: on certifies and accepts the iterate (no cold MAP), off runs the cold MAP;
     both agree with the CPU;
  4. large design, a plain breakdown at CG iteration 3: on does not consult the iterate (not a stall) and runs the
     restarts of off: same decisions, iterations and cold MAP count;
  5. small design, stall at CG iteration 1: the iterate fails the stage's rule ("decision=restart"); on and off give
     the same decisions, iterations, refinement stages and coefficients;
  6. small design with Astra's weak slopes (z2 = z1 + 1e-5 z), cascade (1:all, cap 13, max_iter 400): at least two
     observed breakdowns in each arm; on and off take the same path (decisions, breakdowns, cold MAP count and
     outcome; with every CG broken the fit is refused in 2.38.0 too);
  7. small design, the explicit criterion convergence="reghdfe" with max_iter 36 (Astra's debate case, no hook): on
     gives off's outcome (a refusal in 2.38.0);
  8. small design, retained effects (retain_fes, max_iter 46, plain breakdown at 1): on and off give the same
     iterations and coefficients, and these are the coefficients, constant included, of the fit without them (1e-12);
  9. small design, unforced: the CUDA coefficients against explicit dense OLS on the same estimation sample (1e-9);
 10. with --base-module: checks 6, 7 and 8 give the base module's outcome; with retained effects its path and its
     slopes, and the three coefficients of its fit without them, because 2.43.0 publishes another constant with them
     (-0.0094, against -0.0191 without; 24dec2026).
 11. Fable's low-mobility design (4,096 rows, 1,000 workers, 40 firms, 2 % movers, tol 1e-6, cap 100, clustered by
     worker), a stall at CG iteration 62 of refinement stage 2, mid-way through it: the iterate is accepted, and graded
     against dense OLS on the estimation sample (b to 1e-9, RSS to 1e-9) and against the restart path of off (clustered
     standard errors to 1e-7); the part of the residuals outside the effects' span (projected with an SVD basis of the
     dense effects design) stays below 1e-10 of the exact residual's norm (Fable's review, 1dec2026);
 12. the same design, a stall at CG iteration 20, which is the first solve's CG: the iterate is never consulted
     (the first solve is out of scope) and on takes off's path;
 13. the same design, "20:stall:all": every CG stage stalls at its iteration 20; graded by the stage number in the
     trace, only refinement stages (stage >= 1) consult the iterate, and on agrees with off within the contract.
Every forced stall, consultation of a stalled iterate and cold MAP is attributed to the stage whose trace line follows
it, in both arms (Astra round 02, 2dec2026: counts over the whole trace lose the stage). Check 3 requires the forced
stall in stage 1 of both arms; check 5 a consultation with certified=1, target_met=0, one cold MAP in that stage and a
final success; check 12 the stall and the cold MAP in stage 0 of both arms; check 13 one consultation per stall in every
refinement stage and none in stage 0.
 14. the budget (Astra round 02): the same low-mobility design with XHDFE_CG_ITER_CAP=20 and "84:stall" (the primary
     counts 62 CG iterations, stage 1 78, stage 2 stalls at 84: 224 counted, plus 60 Irons-Tuck sweeps and 12
     polishing sweeps that `iterations` leaves out, so the work at the stall is 296). With the default budget the
     iterate is accepted (the control gives the work W); with max_iter 224, 225 and W the acceptance declines
     ("restart-budget"), no later consultation accepts, and the arms agree up to the stall stage (the final outcome
     depends on the GPU's nondeterministic counts in later stages and is only reported); with W + 1 it is accepted.
Astra round 03 (2dec2026): the ledger charges the sweeps before the CG before the CG starts, the whole budget of a
discarded GPU attempt (an upper bound) and the optional probe's sweeps; check 13 also requires, in every stall stage,
the cold MAP that its decision implies.
 15. an exception after a hand-off (XHDFE_TEST_CUDA_THROW_AT_HANDOFF=2: stage 1 fails half-way): the next stall's
     consultation declines on the budget (the failed attempt is charged its whole budget) and on takes off's path;
 16. the optional Schwarz probe of the first solve (XHDFE_GPU_CG_AUTO=1, XHDFE_SCHWARZ_NMIN=1, three effect terms): its
     9 sweeps enter the ledger (work = counted + 72 + 9 + 84), and the budget boundary follows that work;
 17. a failed cold MAP (max_iter 600, "78:stall:all"): every later consultation declines on the budget and on takes
     off's path stage by stage.
A run in which a forced event did not happen fails as missing coverage, never as a pass.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def data(small, weak=False):
    import numpy as np
    rng = np.random.default_rng(20261201)
    n, workers, firms = (2048, 480, 160) if small else (600_000, 60_000, 20_000)
    worker = rng.integers(0, workers, n).astype(np.int32)
    firm = rng.integers(0, firms, n).astype(np.int32)
    year = rng.integers(0, 10, n).astype(np.int32)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    x = np.asfortranarray(rng.normal(size=(n, 2)))
    y = (x @ np.array([0.3, -0.2]) + rng.normal(size=firms)[firm] * z1 + rng.normal(size=workers)[worker]
         + rng.normal(size=n))
    if weak:  # Astra's weak fixture: two nearly collinear slopes
        z2 = z1 + 1e-5 * z2
    return y, x, worker, year, firm, z1, z2


def lowmob(seed=11, n=4096, workers=1000, firms=40, pmove=0.02):
    """Fable's low-mobility design (review of H5, 1dec2026): each worker has a home firm and sits in the next firm of
    a ring with probability pmove; regressors correlated with the worker and firm structure."""
    import numpy as np
    rng = np.random.default_rng(seed)
    w = rng.integers(0, workers, n, dtype=np.int32)
    home = rng.integers(0, firms, workers, dtype=np.int32)
    move = rng.random(n) < pmove
    f = ((home[w] + move.astype(np.int32)) % firms).astype(np.int32)
    t = rng.integers(0, 10, n, dtype=np.int32)
    z1, z2 = rng.normal(size=(2, n))
    x = np.asfortranarray(rng.normal(size=(n, 2)))
    fe_w = rng.normal(size=workers)
    fe_f = rng.normal(size=firms)
    x[:, 0] += 0.8 * fe_w[w] + 0.5 * fe_f[f]
    x[:, 1] += 0.6 * fe_f[f] * z1
    y = x @ np.array([0.3, -0.2]) + rng.normal(size=firms)[f] * z1 + fe_w[w] + 0.7 * fe_f[f] + rng.normal(size=n)
    return y, x, w, t, f, z1, z2


def oracle(y, x, worker, year, firm, z1, z2, keep):
    """Dense LSDV on the estimation sample: an SVD basis of the effects design, the projected columns, b and the
    residuals."""
    import numpy as np
    y, x, worker, year, firm, z1, z2 = (a[keep] for a in (y, x, worker, year, firm, z1, z2))
    n = y.size
    blocks = []
    for codes, mult in ((worker, None), (year, None), (firm, None), (firm, z1), (firm, z2)):
        levels, inv = np.unique(codes, return_inverse=True)
        block = np.zeros((n, levels.size))
        block[np.arange(n), inv] = 1.0 if mult is None else mult
        blocks.append(block)
    D = np.hstack(blocks)
    U, sv, _ = np.linalg.svd(D, full_matrices=False)
    q = U[:, : int((sv > sv[0] * 1e-11).sum())]
    def out(v):
        r = v - q @ (q.T @ v)
        return r - q @ (q.T @ r)
    yt, Xt = out(y), out(x)
    b = np.linalg.solve(Xt.T @ Xt, Xt.T @ yt)
    e = yt - Xt @ b
    return q, b, e


def dense_ols(y, x, worker, year, firm, z1, z2, keep):
    """Explicit OLS of y on x, the worker, year and firm dummies and the firm-by-z1 and firm-by-z2 slopes."""
    import numpy as np
    y, x, worker, year, firm, z1, z2 = (a[keep] for a in (y, x, worker, year, firm, z1, z2))
    def dummies(g):
        levels, codes = np.unique(g, return_inverse=True)
        out = np.zeros((g.size, levels.size))
        out[np.arange(g.size), codes] = 1.0
        return out
    F = dummies(firm)
    design = np.column_stack([x, dummies(worker), dummies(year)[:, 1:], F, F * z1[:, None], F * z2[:, None]])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return coef[:2].tolist()


def child(module, case):
    import numpy as np
    sys.path.insert(0, str(Path(module).resolve().parent))
    import py_hdfe_v11 as mod
    if case.get("plumbing"):
        out = {}
        for value in (None, True, False, 1, "on"):
            try:
                mod.HdfeRegressor(slope_cg_accept=value)
                out[repr(value)] = "accepted"
            except TypeError:
                out[repr(value)] = "TypeError"
        print("RESULT " + json.dumps(out))
        return
    small = case.get("small", False)
    if case.get("lowmob"):
        y, x, worker, year, firm, z1, z2 = lowmob()
        extra = {} if case.get("accept") is None else {"slope_cg_accept": case["accept"]}
        m = mod.HdfeRegressor(se_type="cluster", tol=1e-6, max_iter=case.get("budget", 100000), num_threads=1,
                              tolerance_mode="reghdfe-comparable", absorption_method="auto", **extra)
        # "three": three effect terms (the worker and two firm terms), the shape in which the optional Schwarz probe
        # of the first solve can run (it needs two or three terms; Astra round 03).
        if case.get("three"):
            fes = [worker, firm, firm]
            slopes = [dict(fe_index=1, values=z1, include_intercept=True),
                      dict(fe_index=2, values=z2, include_intercept=False)]
        else:
            fes = [worker, year, firm, firm]
            slopes = [dict(fe_index=2, values=z1, include_intercept=True),
                      dict(fe_index=3, values=z2, include_intercept=False)]
        try:
            m.fit(y, x, fes=fes, clusters=worker, slopes=slopes)
        except (RuntimeError, ValueError) as err:
            print("RESULT " + json.dumps(dict(refused=True, error=str(err)[:200])))
            return
        out = dict(refused=False, coef=[float(v) for v in np.asarray(m.coef_)],
                   se=[float(v) for v in np.asarray(m.stderr_)], iterations=int(m.num_iterations_),
                   stages=int(m.slope_accuracy_retry_stages_), gpu_used=bool(m.gpu_used_), rss=float(m.rss_))
        if case.get("oracle"):
            keep = np.zeros(y.size, dtype=bool)
            keep[np.asarray(m.sample_index_, dtype=int)] = True
            q, b, e = oracle(y, x, worker, year, firm, z1, z2, keep)
            delta = np.asarray(m.residuals_, dtype=np.float64) - e
            null = delta - q @ (q.T @ delta)
            out.update(ols_b=b.tolist(), ols_rss=float(e @ e),
                       d_null=float(np.linalg.norm(null) / np.linalg.norm(e)),
                       d_range=float(np.linalg.norm(delta - null) / np.linalg.norm(e)))
        print("RESULT " + json.dumps(out))
        return
    y, x, worker, year, firm, z1, z2 = data(small, case.get("weak", False))
    extra = {} if case.get("accept") is None else {"slope_cg_accept": case["accept"]}
    if small:
        kwargs = dict(tol=1e-6, max_iter=case.get("budget", 56), num_threads=1,
                      convergence=case.get("criterion", "auto"), retain_fes=case.get("retain", False))
        if case.get("retain"):
            kwargs["fe_tolerance"] = 1e-4
    else:
        kwargs = dict(tol=1e-8, max_iter=100000, num_threads=16, se_type="cluster")
    m = mod.HdfeRegressor(tolerance_mode="reghdfe-comparable", absorption_method="auto", **kwargs, **extra)
    fit_kw = {} if small else {"clusters": worker}
    try:
        m.fit(y, x, fes=[worker, year, firm, firm],
              slopes=[dict(fe_index=2, values=z1, include_intercept=True),
                      dict(fe_index=3, values=z2, include_intercept=False)], **fit_kw)
    except (RuntimeError, ValueError) as err:
        print("RESULT " + json.dumps(dict(refused=True, error=str(err)[:200])))
        return
    out = dict(refused=False, coef=[float(v) for v in np.asarray(m.coef_)],
               se=[float(v) for v in np.asarray(m.stderr_)], iterations=int(m.num_iterations_),
               stages=int(getattr(m, "slope_accuracy_retry_stages_", -1)), gpu_used=bool(getattr(m, "gpu_used_", False)))
    if case.get("oracle"):
        keep = np.zeros(y.size, dtype=bool)
        index = np.asarray(m.sample_index_, dtype=int)
        keep[index] = True
        out["ols"] = dense_ols(y, x, worker, year, firm, z1, z2, keep)
        out["nobs"] = int(m.nobs_)
    print("RESULT " + json.dumps(out))


def fit(module, case, env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "XHDFE_SLOPE_STAGE_TRACE": "1", "XHDFE_ACCEL_DEBUG": "1",
                "OPENBLAS_NUM_THREADS": "2"})
    env.update(env_extra)
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), json.dumps(case)],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"child failed: {done.stderr[-1500:]}")
    result = json.loads([l for l in done.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
    trace = done.stderr
    result["breakdowns"] = trace.count("CG breakdown")
    result["cold_map"] = trace.count("cuda_cold_map_restart")
    result["cg_iterate"] = re.findall(r"cg_iterate .*decision=([a-z-]+)", trace)
    result["cg_iterate_stages"] = [int(v) for v in re.findall(r"cg_iterate stage=(\d+)", trace)]
    result["stalls"] = trace.count("test-forced-stall")
    result["decisions"] = re.findall(r"slope_stage_trace solve=([a-z-]+) stage=(\d+) .*decision=([a-z-]+)", trace)
    result["per_stage"] = stage_events(trace)
    return result


def stage_events(trace):
    """The forced stalls, the consultations of a stalled iterate and the cold MAP restarts, each attributed to the stage
    whose slope_stage_trace solve line follows it in the trace."""
    stages, pending = [], dict(stalls=0, consults=[], cold_maps=0)
    for line in trace.splitlines():
        if "CG breakdown stage=test-forced-stall" in line:
            pending["stalls"] += 1
        m = re.search(r"slope_stage_trace cg_iterate stage=(\d+) .*work=(\d+) max_iter=(\d+) .*certified=(-?\d+) "
                      r"target_met=(-?\d+) decision=([a-z-]+)", line)
        if m:
            pending["consults"].append(dict(stage=int(m.group(1)), work=int(m.group(2)), max_iter=int(m.group(3)),
                                            certified=int(m.group(4)), target_met=int(m.group(5)),
                                            decision=m.group(6)))
        if line.startswith("cuda_cold_map_restart_trace"):
            pending["cold_maps"] += 1
        m = re.search(r"slope_stage_trace solve=([a-z-]+) stage=(\d+) .*cumulative_iterations=(\d+) .*"
                      r"decision=([a-z-]+)", line)
        if m:
            stages.append(dict(solve=m.group(1), stage=int(m.group(2)), cumulative=int(m.group(3)),
                               decision=m.group(4), **pending))
            pending = dict(stalls=0, consults=[], cold_maps=0)
    return stages


def stalled(r):
    """The stages in which a forced stall happened."""
    return [st for st in r["per_stage"] if st["stalls"]]


def consults_in(st):
    """The decisions of the consultations attributed to a stage, which must name that stage."""
    return [c["decision"] for c in st["consults"] if c["stage"] == st["stage"]] + \
        ["wrong-stage" for c in st["consults"] if c["stage"] != st["stage"]]


def close(a, b, tol):
    return len(a) == len(b) and all(abs(x - y) <= tol * max(1.0, abs(y)) for x, y in zip(a, b))


def same_path(a, b):
    """Two arms took the same path: the same outcome, decisions, iterations, stages and cold MAP count."""
    if a["refused"] or b["refused"]:
        return (a["refused"] == b["refused"] and a["decisions"] == b["decisions"]
                and a["breakdowns"] == b["breakdowns"] and a["cold_map"] == b["cold_map"])
    return (a["decisions"] == b["decisions"] and a["iterations"] == b["iterations"] and a["stages"] == b["stages"]
            and a["cold_map"] == b["cold_map"] and close(a["coef"], b["coef"], 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--cpu-module", required=True)
    ap.add_argument("--base-module")
    args = ap.parse_args()
    failures = 0

    def check(ok, what):
        nonlocal failures
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        failures += 0 if ok else 1

    def against_cpu(got, ref):
        if got["refused"]:
            return False, "refused"
        db = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(got["coef"], ref["coef"]))
        dse = max(abs(a - b) / abs(b) for a, b in zip(got["se"], ref["se"]))
        return got["gpu_used"] and db <= 1e-9 and dse <= 1e-7, f"|db| {db:.1e}, |dse| {dse:.1e}"

    plumbing = fit(args.module, dict(plumbing=True), {})
    plumbing = {k: v for k, v in plumbing.items()
                if k not in ("breakdowns", "cold_map", "cg_iterate", "cg_iterate_stages", "stalls", "decisions",
                             "per_stage")}
    check(plumbing == {"None": "accepted", "True": "accepted", "False": "accepted", "1": "TypeError",
                       "'on'": "TypeError"}, f"1 slope_cg_accept accepts None/True/False only ({plumbing})")

    ref = fit(args.cpu_module, dict(accept=None), {"XHDFE_GPU_BACKEND": "cpu"})
    cuda = {"XHDFE_GPU_BACKEND": "cuda", "XHDFE_CG_ITER_CAP": "10"}
    for accept in (True, False):
        got = fit(args.module, dict(accept=accept), {"XHDFE_GPU_BACKEND": "cuda"})
        ok, what = against_cpu(got, ref)
        check(ok, f"2 unforced, accept={'on' if accept else 'off'}: against the CPU {what}")

    on = fit(args.module, dict(accept=True), dict(cuda, XHDFE_TEST_CUDA_CG_BREAKDOWN="3:stall"))
    off = fit(args.module, dict(accept=False), dict(cuda, XHDFE_TEST_CUDA_CG_BREAKDOWN="3:stall"))
    ok_on, what_on = against_cpu(on, ref)
    ok_off, what_off = against_cpu(off, ref)
    s_on, s_off = stalled(on), stalled(off)
    check(ok_on and ok_off and on["breakdowns"] == 1 and off["breakdowns"] == 1 and on["stages"] == 1
          and [st["stage"] for st in s_on] == [1] and [st["stage"] for st in s_off] == [1]
          and consults_in(s_on[0]) == ["accept-cg-iterate"] and s_on[0]["cold_maps"] == 0
          and consults_in(s_off[0]) == [] and s_off[0]["cold_maps"] == 1,
          f"3 stall in stage 1 of both arms: on accepts the certified iterate ({on['iterations']} iterations, cold MAP "
          f"{on['cold_map']}, {what_on}); off runs the cold MAP ({off['iterations']} iterations, cold MAP "
          f"{off['cold_map']}, {what_off})")

    on = fit(args.module, dict(accept=True), dict(cuda, XHDFE_TEST_CUDA_CG_BREAKDOWN="3"))
    off = fit(args.module, dict(accept=False), dict(cuda, XHDFE_TEST_CUDA_CG_BREAKDOWN="3"))
    check(on["breakdowns"] == 1 and on["cg_iterate"] == [] and on["cold_map"] == 1 and same_path(on, off),
          f"4 plain breakdown: on does not consult the iterate and runs off's restarts (cg_iterate {on['cg_iterate']}, "
          f"cold MAP {on['cold_map']}/{off['cold_map']}, iterations {on['iterations']}/{off['iterations']})")

    small = dict(small=True)
    hard = {"XHDFE_GPU_BACKEND": "cuda", "XHDFE_CG_ITER_CAP": "13"}
    on = fit(args.module, dict(small, accept=True), dict(hard, XHDFE_TEST_CUDA_CG_BREAKDOWN="1:stall"))
    off = fit(args.module, dict(small, accept=False), dict(hard, XHDFE_TEST_CUDA_CG_BREAKDOWN="1:stall"))
    s_on, s_off = stalled(on), stalled(off)
    c5 = s_on[0]["consults"] if len(s_on) == 1 else []
    check(not on["refused"] and on["breakdowns"] == 1 and len(s_on) == 1 and len(s_off) == 1
          and s_on[0]["stage"] == s_off[0]["stage"] >= 1 and consults_in(s_on[0]) == ["restart"]
          and c5[0]["certified"] == 1 and c5[0]["target_met"] == 0 and s_on[0]["cold_maps"] == 1
          and s_off[0]["cold_maps"] == 1 and same_path(on, off),
          f"5 stall with a certified iterate below the target: on restarts as off (stage "
          f"{[st['stage'] for st in s_on]}, consultations {c5}, iterations {on.get('iterations')}/{off.get('iterations')}, "
          f"cold MAP {on['cold_map']}/{off['cold_map']})")

    cascade = dict(hard, XHDFE_TEST_CUDA_CG_BREAKDOWN="1:all")
    weak = dict(small, weak=True, budget=400)
    c_on = fit(args.module, dict(weak, accept=True), cascade)
    c_off = fit(args.module, dict(weak, accept=False), cascade)
    check(c_on["breakdowns"] >= 2 and c_off["breakdowns"] >= 2 and same_path(c_on, c_off),
          f"6 cascade: at least two breakdowns per arm ({c_on['breakdowns']}/{c_off['breakdowns']}) and the same path "
          f"(iterations {c_on.get('iterations')}/{c_off.get('iterations')}, cold MAP {c_on['cold_map']}/{c_off['cold_map']})")

    explicit = dict(small, criterion="reghdfe", budget=36)
    e_on = fit(args.module, dict(explicit, accept=True), hard)
    e_off = fit(args.module, dict(explicit, accept=False), hard)
    check(same_path(e_on, e_off) and e_on["cg_iterate"] == [],
          f"7 explicit criterion, max_iter 36: on gives off's outcome (refused {e_on['refused']}/{e_off['refused']}, "
          f"cg_iterate {e_on['cg_iterate']})")

    retained = dict(small, retain=True, budget=46)
    r_on = fit(args.module, dict(retained, accept=True), dict(hard, XHDFE_TEST_CUDA_CG_BREAKDOWN="1"))
    r_off = fit(args.module, dict(retained, accept=False), dict(hard, XHDFE_TEST_CUDA_CG_BREAKDOWN="1"))
    check(same_path(r_on, r_off) and r_on["cg_iterate"] == [],
          f"8 retained effects: on gives off's outcome (iterations {r_on.get('iterations')}/{r_off.get('iterations')})")
    r_plain = fit(args.module, dict(small, budget=46, accept=True), dict(hard, XHDFE_TEST_CUDA_CG_BREAKDOWN="1"))
    check(not r_on["refused"] and not r_plain["refused"] and len(r_on["coef"]) == 3
          and close(r_on["coef"], r_plain["coef"], 1e-12),
          f"8 retained effects: the coefficients of the fit without them, constant included ({r_on.get('coef')} against "
          f"{r_plain.get('coef')})")

    oracle = fit(args.module, dict(small, accept=True, oracle=True), {"XHDFE_GPU_BACKEND": "cuda"})
    check(not oracle["refused"] and close(oracle["coef"][:2], oracle["ols"], 1e-9),
          f"9 against explicit dense OLS on the estimation sample (N {oracle.get('nobs')}): "
          f"|db| {max(abs(a - b) for a, b in zip(oracle['coef'][:2], oracle['ols'])):.1e}")

    if args.base_module:
        b_cascade = fit(args.base_module, dict(weak), cascade)
        b_explicit = fit(args.base_module, dict(explicit), hard)
        b_retained = fit(args.base_module, dict(retained), dict(hard, XHDFE_TEST_CUDA_CG_BREAKDOWN="1"))
        b_plain = fit(args.base_module, dict(small, budget=46), dict(hard, XHDFE_TEST_CUDA_CG_BREAKDOWN="1"))
        slopes = [r if r["refused"] else dict(r, coef=r["coef"][:2]) for r in (r_on, b_retained)]
        check(same_path(c_on, b_cascade) and same_path(e_on, b_explicit) and same_path(*slopes)
              and not b_plain["refused"] and close(r_on["coef"], b_plain["coef"], 1e-12),
              f"10 against the base module: cascade, explicit criterion and retained effects take its path, and these the "
              f"coefficients of its fit without them ({r_on.get('coef')} against {b_plain.get('coef')}) "
              f"(cascade iterations {c_on.get('iterations')}/{b_cascade.get('iterations')}, explicit refused "
              f"{e_on['refused']}/{b_explicit['refused']}, retained iterations {r_on.get('iterations')}/"
              f"{b_retained.get('iterations')})")
    low = dict(lowmob=True)
    lowenv = {"XHDFE_GPU_BACKEND": "cuda", "XHDFE_CG_ITER_CAP": "100"}
    l_on = fit(args.module, dict(low, accept=True, oracle=True), dict(lowenv, XHDFE_TEST_CUDA_CG_BREAKDOWN="62:stall"))
    l_off = fit(args.module, dict(low, accept=False), dict(lowenv, XHDFE_TEST_CUDA_CG_BREAKDOWN="62:stall"))
    if l_on["refused"] or l_off["refused"]:
        check(False, f"11 mid-stage stall: refused (on {l_on['refused']}, off {l_off['refused']})")
    else:
        db = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(l_on["coef"][:2], l_on["ols_b"]))
        drss = abs(l_on["rss"] - l_on["ols_rss"]) / l_on["ols_rss"]
        dse = max(abs(a - b) / abs(b) for a, b in zip(l_on["se"], l_off["se"]))
        check(l_on["stalls"] == 1 and l_on["cg_iterate"] == ["accept-cg-iterate"]
              and l_on["cg_iterate_stages"] == [2] and l_on["cold_map"] == 0 and l_off["cold_map"] >= 1
              and db <= 1e-9 and drss <= 1e-9 and dse <= 1e-7 and l_on["d_null"] <= 1e-10,
              f"11 mid-stage stall accepted (stage {l_on['cg_iterate_stages']}, off: {l_off['cold_map']} cold MAP): "
              f"against dense OLS |db| {db:.1e}, RSS {drss:.1e}; against off's clustered SE {dse:.1e}; residuals "
              f"outside the effects' span {l_on['d_null']:.1e} (inside {l_on['d_range']:.1e})")

    p_on = fit(args.module, dict(low, accept=True), dict(lowenv, XHDFE_TEST_CUDA_CG_BREAKDOWN="20:stall"))
    p_off = fit(args.module, dict(low, accept=False), dict(lowenv, XHDFE_TEST_CUDA_CG_BREAKDOWN="20:stall"))
    # The GPU's reductions are not bit-reproducible, so on and off are compared by their stage decisions and within
    # the contract, not by iteration counts (which can differ by a few between two processes).
    sp_on, sp_off = stalled(p_on), stalled(p_off)
    ok_first = (not p_on["refused"] and not p_off["refused"] and p_on["stalls"] == 1
                and [st["stage"] for st in sp_on] == [0] and [st["stage"] for st in sp_off] == [0]
                and consults_in(sp_on[0]) == [] and sp_on[0]["cold_maps"] >= 1 and sp_off[0]["cold_maps"] >= 1)
    if ok_first:
        ok_first = (close(p_on["coef"], p_off["coef"], 1e-9)
                    and max(abs(a - b) / abs(b) for a, b in zip(p_on["se"], p_off["se"])) <= 1e-7)
    # Both arms run the same algorithm (the first solve is never consulted), but the cold MAP's counts are the GPU's
    # (nondeterministic between processes: 501 against 369 and 393 iterations in teste_h5e/), which can change
    # whether the first solve already meets the slope target. So the check requires the stall and the cold MAP in
    # stage 0 of both arms, no consultation there, and results within the contract.
    check(ok_first, f"12 a stall in the first solve: never consulted (cg_iterate {p_on['cg_iterate']}, "
                    f"{p_on['cold_map']} cold MAP in both arms), results within the contract; iterations "
                    f"{p_on.get('iterations')}/{p_off.get('iterations')}")

    a_on = fit(args.module, dict(low, accept=True), dict(lowenv, XHDFE_TEST_CUDA_CG_BREAKDOWN="20:stall:all"))
    a_off = fit(args.module, dict(low, accept=False), dict(lowenv, XHDFE_TEST_CUDA_CG_BREAKDOWN="20:stall:all"))
    sa_on, sa_off = stalled(a_on), stalled(a_off)
    def map_follows(st, arm_on):
        """In a stall stage, the cold MAP that the decision implies: none after an accepted iterate, one otherwise
        (the budget is ample here); stage 0 and the off arm never consult."""
        decisions = consults_in(st)
        if st["stage"] == 0 or not arm_on:
            return decisions == [] and st["cold_maps"] == 1
        return (len(decisions) == st["stalls"] and "wrong-stage" not in decisions
                and st["cold_maps"] == sum(d != "accept-cg-iterate" for d in decisions))
    ok_all = (not a_on["refused"] and not a_off["refused"] and a_on["stalls"] >= 2
              and any(st["stage"] == 0 for st in sa_on) and any(st["stage"] == 0 for st in sa_off)
              and any(st["stage"] >= 1 for st in sa_on)
              and all(map_follows(st, True) for st in sa_on) and all(map_follows(st, False) for st in sa_off))
    if ok_all:
        db = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(a_on["coef"], a_off["coef"]))
        dse = max(abs(a - b) / abs(b) for a, b in zip(a_on["se"], a_off["se"]))
        ok_all = db <= 1e-9 and dse <= 1e-7
    check(ok_all, f"13 every CG stage stalls at 20: {a_on['stalls']} stalls, consulted in stages "
                  f"{a_on['cg_iterate_stages']} ({a_on['cg_iterate']}); on against off within the contract")
    benv = {"XHDFE_GPU_BACKEND": "cuda", "XHDFE_CG_ITER_CAP": "20", "XHDFE_TEST_CUDA_CG_BREAKDOWN": "84:stall"}

    def budget_run(r, budget, extra=0):
        """The stall stage, the consultation's work and decision, and whether they are right: the decision must follow
        the run's own work against the budget, and the work must be the counted iterations before the stage plus 72
        (three hand-offs after 20 Irons-Tuck sweeps, two converged attempts with 6 polishing sweeps) plus the 84 CG
        attempts of the stall. The GPU's counts can differ between processes, so every run is judged on its own."""
        st = stalled(r)
        if len(st) != 1 or st[0]["stage"] < 1 or len(st[0]["consults"]) != 1:
            return None, None, None, False
        stage = st[0]["stage"]
        before = [x["cumulative"] for x in r["per_stage"] if x["stage"] == stage - 1]
        c = st[0]["consults"][0]
        run_work = c["work"]
        expected = "restart-budget" if run_work >= budget else "accept-cg-iterate"
        ok = (len(before) == 1 and run_work == before[0] + 72 + extra + 84 and consults_in(st[0]) == [expected])
        return stage, run_work, c["decision"], ok

    def through(r, stage):
        """The stage decisions up to the stall stage; later stages depend on the GPU's nondeterministic counts."""
        return [d for d in r["decisions"] if int(d[1]) <= stage]

    ctl = fit(args.module, dict(low, accept=True), benv)
    c_stage, work, c_dec, ok14 = budget_run(ctl, 100000)
    ok14 = ok14 and c_dec == "accept-cg-iterate" and not ctl["refused"]
    lines = [f"control (max_iter 100000): stage {c_stage}, work {work}, {c_dec}, {'ok' if ok14 else 'FAIL'}"]
    if work is not None:
        for budget in (224, 225, work, work + 1):
            b_on = fit(args.module, dict(low, accept=True, budget=budget), benv)
            b_off = fit(args.module, dict(low, accept=False, budget=budget), benv)
            stage, run_work, decision, ok = budget_run(b_on, budget)
            refused = f"{b_on['refused']}/{b_off['refused']}"
            if ok and decision == "restart-budget":
                # Once the acceptance declines, every arm runs 2.38.0's algorithm; whether a later stage still fits in
                # the budget depends on the GPU's nondeterministic counts (validacao_h5e: at 296, off refused while on
                # and 2.38.0 accepted). So the arms must agree up to the stall stage, no later consultation of on may
                # accept, and the final outcome is reported, not compared.
                every = [x["decision"] for st2 in b_on["per_stage"] for x in st2["consults"]]
                ok = (all(d == "restart-budget" for d in every) and through(b_on, stage) == through(b_off, stage))
                if args.base_module:
                    b_base = fit(args.base_module, dict(low, budget=budget),
                                 dict(benv, XHDFE_TEST_CUDA_CG_BREAKDOWN="84"))
                    ok = ok and through(b_base, stage) == through(b_on, stage)
                    refused += f"/{b_base['refused']}"
            elif ok:
                ok = not b_on["refused"]
            lines.append(f"max_iter {budget}: stage {stage}, work {run_work}, {decision}, refused on/off"
                         f"{'/2.38.0' if args.base_module and decision == 'restart-budget' else ''} {refused}, "
                         f"{'ok' if ok else 'FAIL'}")
            ok14 = ok14 and ok
    check(ok14, "14 the budget counts the work that `iterations` leaves out: " + "; ".join(lines))
    # 15: an attempt that fails half-way is charged its whole budget.
    tenv = dict(benv, XHDFE_TEST_CUDA_THROW_AT_HANDOFF="2")
    t_on = fit(args.module, dict(low, accept=True), tenv)
    t_off = fit(args.module, dict(low, accept=False), tenv)
    st_on, st_off = stalled(t_on), stalled(t_off)
    c15 = st_on[0]["consults"] if len(st_on) == 1 else []
    stage15 = st_on[0]["stage"] if len(st_on) == 1 else None
    ok15 = (len(st_on) == 1 and len(st_off) == 1 and stage15 == st_off[0]["stage"] >= 2
            and consults_in(st_on[0]) == ["restart-budget"] and c15[0]["work"] >= 100000
            and ("stage-cold", "1", "reject-stage") in t_on["decisions"]
            and all(x["decision"] == "restart-budget" for st2 in t_on["per_stage"] for x in st2["consults"])
            and through(t_on, stage15) == through(t_off, stage15))
    check(ok15, f"15 an exception after the second hand-off (stage 1 fails half-way): the stall in stage {stage15} "
                f"is consulted with work {c15[0]['work'] if c15 else None} >= max_iter 100000 "
                f"({consults_in(st_on[0]) if st_on else []}); refused on/off {t_on['refused']}/{t_off['refused']}")

    # 16: the optional probe's sweeps enter the ledger.
    penv = dict(benv, XHDFE_GPU_CG_AUTO="1", XHDFE_SCHWARZ_NMIN="1")
    three = dict(low, three=True)
    p_ctl = fit(args.module, dict(three, accept=True), penv)
    _, p_work, p_dec, ok16 = budget_run(p_ctl, 100000, extra=9)
    ok16 = ok16 and p_dec == "accept-cg-iterate" and not p_ctl["refused"]
    lines16 = [f"control: work {p_work}, {p_dec}, {'ok' if ok16 else 'FAIL'}"]
    if p_work is not None:
        for budget in (p_work, p_work + 1):
            r = fit(args.module, dict(three, accept=True, budget=budget), penv)
            _, w, d, ok = budget_run(r, budget, extra=9)
            if ok and d == "accept-cg-iterate":
                ok = not r["refused"]
            lines16.append(f"max_iter {budget}: work {w}, {d}, {'ok' if ok else 'FAIL'}")
            ok16 = ok16 and ok
    check(ok16, "16 the optional Schwarz probe's 9 sweeps enter the ledger: " + "; ".join(lines16))

    # 17: a failed cold MAP is charged its whole budget; every later consultation declines on the budget.
    menv = {"XHDFE_GPU_BACKEND": "cuda", "XHDFE_CG_ITER_CAP": "20", "XHDFE_TEST_CUDA_CG_BREAKDOWN": "78:stall:all"}
    m_on = fit(args.module, dict(low, accept=True, budget=600), menv)
    m_off = fit(args.module, dict(low, accept=False, budget=600), menv)
    sm_on, sm_off = stalled(m_on), stalled(m_off)
    later = [consults_in(st) for st in sm_on[1:]]
    ok17 = (len(sm_on) >= 2 and [st["stage"] for st in sm_on] == [st["stage"] for st in sm_off]
            and [st["cold_maps"] for st in sm_on] == [st["cold_maps"] for st in sm_off]
            and consults_in(sm_on[0]) == ["restart"] and all(c == ["restart-budget"] for c in later)
            and all(consults_in(st) == [] for st in sm_off)
            and m_on["refused"] == m_off["refused"] and m_on["decisions"] == m_off["decisions"])
    check(ok17, f"17 a failed cold MAP is charged its whole budget: stall stages {[st['stage'] for st in sm_on]}, "
                f"consultations {[consults_in(st) for st in sm_on]}, refused on/off {m_on['refused']}/{m_off['refused']}")
    print("CUDA_SLOPE_CG_ACCEPT_CONTRACT PASS" if failures == 0 else f"CUDA_SLOPE_CG_ACCEPT_CONTRACT FAIL {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], json.loads(sys.argv[3]))
    else:
        sys.exit(main())

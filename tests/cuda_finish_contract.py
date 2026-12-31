#!/usr/bin/env python3
"""The sweeps of a CUDA device end by the rule of the CPU (25dec2026, docs/LICOES_ATHENA_244_20261225.md).

An automatic reghdfe-comparable fit on the card published every certified sweep. With five or more effects, weights, saved
effects or instruments some were up to 7e-7 from the right coefficient and 8.5e-6, in relative terms, from the right standard
error, and others were refused although the CPU solves them in a few iterations. Such a sweep is now solved again by LSMR on
the device when its residual is above 1e-11 (with weights, also with its levels counted by rows), after more than 200
iterations, or when the weights are more than 65,536 times apart. XHDFE_CUDA_FINISH=0 publishes the sweep.

    python3 -B tests/cuda_finish_contract.py --module <py_hdfe_v11...so with CUDA> [--random 30] [--jobs 3]
        [--stata <package folder>]

Synthetic data only: the designs of comparable_full_scope_contract.py, against its dense solution, and the random ones of
slow_sweep_retry_contract.py, against MLSMR on the CPU at 1e-13. The card does not repeat its last digits, so nothing is
compared bit for bit. Parts:
  accuracy   by default every fit is on the card, none is outside 1e-8 in b or 1e-7 in the standard errors, and none is
             refused that the switch at 0 accepts; with the switch at 0 some are outside (a control);
  profile    a fit that writes a mobility profile times its methods and publishes the fastest; on the card, only one that the
             rule leaves as it is;
  weights    with weights and up to five effects the second solve is the reduced system of the CPU, with its products on the
             device; one that declines leaves the fit to LSMR, within the limits and with all the iterations of the sweep's
             rest (one design with a limit of three, two of them for the sweep, that LSMR solves in one);
  fallback   an LSMR that fails or throws, or saved effects that do not converge, refuse no fit that the switch at 0 accepts.
             The card does not repeat its sweeps, and one that ends near the limit of iterations converges in some runs only:
             a fit refused in these arms runs three times more with the switch at 0, and counts unless one of them refuses it
             for the same cause;
  stata      (--stata) group() without individual(), whose caller asks for no retry, ends as the regression with one row per
             group: within the limits by default, outside with cuda_finish(off).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comparable_full_scope_contract as scope  # noqa: E402
import slow_sweep_retry_contract as retry  # noqa: E402

THREADS = int(os.environ.get("TEST_THREADS", 4))
ARMS = {"off": {"XHDFE_CUDA_FINISH": "0"}, "default": {}, "profile": {"XHDFE_MOBILITY_MODE": "write"}, "fail": {retry.FAIL: "1"},
        "declined": {"XHDFE_TEST_REDUCED_PCG_DECLINE": "certificate"},
        "throw": {retry.THROW: "1"}, "recovery": {"XHDFE_TEST_FULL_SCOPE_RECOVERY_FAIL": "1"}}
CASES = {"unweighted": ("plain", "k6", "k8", "iv+k6"), "saved": ("saved", "saved+iv", "saved+iv+gv", "saved+k6"),
         "weighted": ("aw", "aw+k4", "aw+iv", "fw+k4", "saved+aw+k4", "saved+aw+iv"), "groups": ("aw+gv", "k4+gv")}
FEW = 14  # of the designs that LSMR solved again by default: those of the last four arms
MAX_ITER = 3000  # of every fit: enough for LSMR, and the sweeps that need more are refused in all the arms
DO = """version 16
set linesize 255
adopath ++ "{package}"
use panel, clear
foreach finish in off on {{
    xhdfe y x1 x2 [aw=w], absorb({effects}) group(g) gpubackend(cuda) numthreads({threads}) optsettings(cuda_finish(`finish'))
    assert e(gpu_used) == 1
    matrix V = e(V)
    display "FIT `finish' " e(auto_retry_status_code) %24.16e _b[x1] %24.16e _b[x2] %24.16e sqrt(V[1,1]) %24.16e sqrt(V[2,2])
}}
"""


def designs(count):
    """(name, panel, case) of every design: a case of scope.ACCURACY, or a random one, whose case is its seed."""
    return [(f"{panel} {case}", panel, case) for panel, cases in CASES.items() for case in cases] + [
        (f"random {seed}", None, seed) for seed in [*retry.FOUND, *range(count)]]


def reference(path, design):
    """b and the standard errors (of a case of scope, up to the residual degrees of freedom); None where no method solves it."""
    name, panel, case = design
    os.environ.update(XHDFE_GPU_BACKEND="cpu", OPENBLAS_NUM_THREADS="1")
    if panel:
        data, spec = scope.panel(panel), scope.ACCURACY[panel][case]
        x, z, w = scope.design(data, spec)
        b, inverse, ssr = scope.reference(data["y"], x, z, data["fes"][:spec["effects"]], w)
        return name, [b.tolist(), np.sqrt(np.diag(inverse) * ssr).tolist()]
    try:
        exact = retry.exact(retry.load(path), retry.case(case))
    except RuntimeError:
        return name, None
    b, se, used = np.asarray(exact.coef_), np.asarray(exact.stderr_), ~np.asarray(exact.omitted_, dtype=bool)
    perfect = np.all(se[used] <= 1e-9 * np.abs(b[used]))  # its standard errors are rounding
    return name, None if perfect else [b.tolist(), se.tolist()]


def away(reg, b, se, scoped):
    """The larger of the deviations of b and of the standard errors, each over its limit."""
    b, se, b_fit, se_fit = (np.asarray(v, float) for v in (b, se, reg.coef_, reg.stderr_))
    if scoped:
        se, b_fit, se_fit = se / np.sqrt(reg.df_resid_), b_fit[:b.size], se_fit[:b.size]
    if b.shape != b_fit.shape:
        return None
    seen = se > 0  # of the reference: a standard error that only the fit loses (nan or 0) is outside
    return float(np.max(np.r_[np.abs(b_fit - b) / np.maximum(1, np.abs(b)) / scope.B_LIMIT,
                              np.abs(se_fit[seen] / se[seen] - 1) / scope.SE_LIMIT], initial=0))


def stata(package):
    """The weighted fit with six effects, each row three times under one group: status and distance of each arm."""
    import pandas as pd
    data, spec = scope.panel("weighted"), scope.combination(6, "aw")
    x, z, w = scope.design(data, spec)
    b, inverse, ssr = scope.reference(data["y"], x, z, data["fes"][:6], w)
    n, effects = data["y"].size, [f"f{j}" for j in range(6)]
    copies = np.concatenate([np.arange(n)] * 3)
    frame = pd.DataFrame(dict(y=data["y"], x1=x[:, 0], x2=x[:, 1], w=w, g=np.arange(n)) | dict(zip(effects, data["fes"])))
    levels = sum(np.unique(f).size - 1 for f in data["fes"][:6]) + 1
    se = np.sqrt(np.diag(inverse) * ssr / (n - levels - b.size))
    with tempfile.TemporaryDirectory() as folder:
        frame.iloc[copies].to_stata(f"{folder}/panel.dta", write_index=False)
        Path(folder, "group.do").write_text(DO.format(package=Path(package).resolve(), effects=" ".join(effects), threads=THREADS))
        clean = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_") and k != "LD_LIBRARY_PATH"}
        subprocess.run(["stata-mp", "-q", "-b", "do", "group.do"], cwd=folder, env={**clean, "STATATMP": folder}, check=True)
        lines = [r.split()[1:] for r in Path(folder, "group.log").read_text().splitlines() if r.startswith("FIT ")]
    out = {}
    for arm, status, *values in lines:
        values = np.array(values, float)
        out[arm] = (int(status), max(np.max(np.abs(values[:2] - b) / np.maximum(1, np.abs(b))) / scope.B_LIMIT, np.max(np.abs(values[2:] / se - 1)) / scope.SE_LIMIT))
    return out


def budget(module):
    """The status and the method of a balanced design with weights 2^18 apart and three iterations."""
    os.environ.update(XHDFE_GPU_BACKEND="cuda", XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_MOBILITY_MODE="off")
    levels = np.indices((4, 2, 2, 2, 2)).reshape(5, -1).astype("i4")
    s = 2.0 * levels - 1
    reg = retry.load(module).HdfeRegressor(tol=1e-8, max_iter=3, num_threads=THREADS)
    x = s[1] * s[2] * s[3]
    reg.fit(s[1] + s[2] * s[3] + .5 * x, np.asfortranarray(x[:, None]), fes=list(levels[:4]), weights=np.where(s[4] > 0, 2.0 ** 18, 1.0))
    print(int(reg.auto_routing_retry_status_), int(reg.absorption_method_used))


def child(module, count, given):
    os.environ.update(XHDFE_GPU_BACKEND="cuda", XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_FE_STRUCTURE_MODE="off")
    os.environ.setdefault("XHDFE_MOBILITY_MODE", "off")
    module, folder, data, given = retry.load(module), tempfile.TemporaryDirectory(), {}, json.loads(Path(given).read_text())
    for name, panel, case in designs(count):
        if name not in given:
            continue
        os.environ["XHDFE_MOBILITY_PROFILE"] = f"{folder.name}/{name.replace(' ', '_')}.txt"
        start = time.perf_counter()
        try:
            if panel:
                if panel not in data:
                    data = {panel: scope.panel(panel)}
                reg = scope.fit(module, data[panel], scope.ACCURACY[panel][case], threads=THREADS, max_iter=MAX_ITER)
            else:
                c = retry.case(case)
                reg = retry.fit(module, c, num_threads=THREADS, max_iter=MAX_ITER)
        except RuntimeError as error:
            print(json.dumps(dict(name=name, refused=str(error)[:200], seconds=time.perf_counter() - start)), flush=True)
            continue
        print(json.dumps(dict(name=name, card=bool(reg.gpu_used_), status=int(reg.auto_routing_retry_status_),
                              method=int(reg.absorption_method_used), away=away(reg, *given[name], panel is not None),
                              seconds=time.perf_counter() - start)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--module", required=True)
    p.add_argument("--random", type=int, default=30)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--stata")
    p.add_argument("--child", metavar="REFERENCES")
    a = p.parse_args()
    if a.child:
        return budget(a.module) if a.child == "budget" else child(a.module, a.random, a.child)
    clean = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    failures = []
    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(8) as references, ThreadPoolExecutor(a.jobs) as card:
        given = dict(references.map(reference, *zip(*[(a.module, d) for d in designs(a.random)])))

        def run(arm, names):
            path = Path(folder, f"{arm}.json")
            path.write_text(json.dumps({n: given[n] for n in names if given[n] is not None}))
            done = subprocess.run([sys.executable, "-B", __file__, "--child", str(path), "--module", a.module, "--random", str(a.random)],
                                  env={**clean, **ARMS[arm]}, stdout=subprocess.PIPE, text=True)
            if done.returncode:
                failures.append(arm)
            return {r["name"]: r for r in map(json.loads, done.stdout.splitlines())}
        arms = dict(zip(("off", "default"), card.map(run, ("off", "default"), (given, given))))
        again = [n for n, r in arms["default"].items() if r.get("status") in (2, 4)][:FEW]
        others = [arm for arm in ARMS if arm not in arms]
        arms.update(zip(others, card.map(run, others, [again] * len(others))))
        off = arms["off"]
        doubt = sorted({n for arm in ("fail", "throw", "recovery") for n, r in arms[arm].items() if "refused" in r and "refused" not in off[n]})
        repeated = [run("off", doubt) for _ in range(3)] if doubt else []

    def cause(r):
        return r.get("refused", "").split(";")[0]  # what follows are the iterations and the residual of that run

    def check(ok, text):
        print(("ok    " if ok else "FAIL  ") + text)
        if not ok:
            failures.append(text)
    for arm, fits in arms.items():
        done = [r for r in fits.values() if "refused" not in r]
        out = [r["name"] for r in done if r["away"] is not None and not r["away"] <= 1]
        new = [n for n in fits if "refused" in fits[n] and "refused" not in off[n]]
        if arm in ("fail", "throw", "recovery"):
            same = {n: sum(cause(r[n]) == cause(fits[n]) for r in repeated) for n in new}
            if same:
                print(f"      {arm}: refused here and not at first by the switch at 0, which refuses in {same} of 3 more runs")
            new = [n for n in new if not same[n]]
        text = (f"{arm}: {len(fits)} fits in {sum(r['seconds'] for r in fits.values()):.0f} s, {len(out)} outside the limits, "
                f"{len(fits) - len(done)} refused")
        if arm == "off":
            check(len(out) + len(fits) - len(done) >= 10, text)
        elif arm == "profile":  # it does not enter the reduced system, which can solve what sweeps and LSMR do not
            check(not out, text)
        else:
            check(not new, f"{text}, {len(new)} of them only here {new[:5]}")
        if arm == "declined":
            check(not out and not any(r["method"] == 8 for r in done), f"{arm}: outside the limits: {out[:5]}")
        if arm == "default":
            check(not out, f"{arm}: outside the limits: {out[:5]}")
            check(all(r["card"] for r in done), f"{arm}: every fit on the card")
            served = [r["name"] for r in done if r["status"] in (2, 4) and r["method"] == 8]
            check(len(served) >= 5, f"{arm}: {len(served)} second solves by the reduced system")
            check({r["status"] for r in done} >= {0, 1, 2, 4}, f"{arm}: fits with and without a second solve, statuses {sorted({r['status'] for r in done})}")
    done = subprocess.run([sys.executable, "-B", __file__, "--child", "budget", "--module", a.module], env=clean, stdout=subprocess.PIPE, text=True)
    check(done.stdout.split() == ["2", "5"], f"budget: a declined attempt leaves LSMR its iteration (status, method) {done.stdout.split()}")
    if a.stata:
        fits = stata(a.stata)
        check(fits["off"][1] > 1 >= fits["on"][1] and fits["off"][0] == 0 and fits["on"][0] in (2, 4), f"stata: group(), (status, distance) {fits}")
    print("CUDA_FINISH_CONTRACT " + ("PASS" if not failures else f"FAIL ({len(failures)})"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

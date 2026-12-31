#!/usr/bin/env python3
"""Weighted fits in the reduced tier (24dec2026, src/reduced_schur_weighted.hpp, docs/LICOES_AUDITORIA_244_20261224.md).

Until then a weighted reghdfe-comparable fit was solved by sweeps or MLSMR. XHDFE_REDUCED_PCG_WEIGHTS, on by default, lets
the tier serve it as it serves the others; 0 restores the earlier route.

    python3 -I tests/reduced_pcg_weights_contract.py --module <py_hdfe_v11...so> [--base-module <the module before>] \
        [--only random,replication,...] [--jobs 4]

Synthetic data only: the random designs of slow_sweep_retry_contract.py (1 to 7 effects, instruments, saved effects, three
covariances, tolerances down to 1e-12), all of them weighted. Weights further apart are in weights_far_apart_contract.py.

Parts:
  random       240 designs, against the dense solution and MLSMR at 1e-13: none outside the limits of the contract, 1e-8 in b
               and 1e-7 in the standard errors, none refused that the switch at 0 finishes, and y = xb + effects + residuals;
  replication  a frequency weight is so many copies of its row, for the three covariances: within the limits;
  units        all weights times a power of 4: the same bits (the regression takes the square root of the weights). Times
               2 or 3: b and SE to 1e-11;
  outside      weights more than 2^80 apart, and the switches at 0: the earlier route, bit for bit, with the reason;
  declined     the tier made to fail at each stage, and out of memory: the fit of the switch at 0, bit for bit;
  threads      1, 2, 4 and 8 threads (and TEST_THREADS): the same bits, effects included;
  cache        a fit reads its own entry back and never one of the switch at 0 (nor the reverse);
  identity     with --base-module: the switch at 0 is the base bit for bit, and so are by default the fits without weights,
               xhdfe-fast, strict-residual and MLSMR asked by name.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve()
SWITCH = "XHDFE_REDUCED_PCG_WEIGHTS"
OFF = {SWITCH: "0"}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


slow = load(HERE.with_name("slow_sweep_retry_contract.py"), "slow_sweep_retry_contract")


def design(seed, weights=True):
    c = slow.case(seed)
    rng = np.random.default_rng((seed, 5))
    if not weights:
        c["w"], c["weights"] = None, ""
    elif c["weights"] in ("", "zeros"):
        c["w"], c["weights"] = (np.exp(rng.normal(size=c["y"].size)), "aw") if seed % 2 else (
            rng.integers(1, 5, c["y"].size) * 1.0, "fw")
    c["options"]["max_iter"] = 20000
    return c


def described(reg, c):
    return dict(bits=slow.bits([reg.coef_, reg.covariance_, reg.residuals_, *(getattr(reg, "fe_effects_", None) or [])]),
                b=np.asarray(reg.coef_).tolist(), se=np.asarray(reg.stderr_).tolist(),
                iterations=int(reg.num_iterations_),
                method=str(reg.absorption_method_used).split(".")[-1], status=int(reg.reduced_pcg_status_),
                reason=str(reg.reduced_pcg_reason_), dof=float(reg.df_resid_),
                cache_hit=bool(reg.reduced_pcg_cache_hit_) or reg.reduced_pcg_reason_ == "cache",
                what=f"{c['kind']} n={c['y'].size} k={len(c['fes'])} {c['weights'] or 'unweighted'} {c['options']['se_type']}"
                     f"{' iv' if c['z'] is not None else ''}{' saved' if c['options']['retain_fes'] else ''}")


def replicated(c):
    """The same rows, each as many times as its weight, without weights."""
    copies = np.repeat(np.arange(c["y"].size), c["w"].astype(int))
    return {**c, "y": c["y"][copies], "x": np.asfortranarray(c["x"][copies]), "w": None, "weights": "",
            "fes": [f[copies] for f in c["fes"]], "z": None if c["z"] is None else np.asfortranarray(c["z"][copies])}


def child(args):
    module, job, out = load(args.module, "py_hdfe_v11"), json.loads(args.child), {}
    for seed in job["seeds"]:
        c = design(seed, job.get("weights", True))
        c["options"].update(job.get("options", {}))
        if job["kind"] in ("replication", "whole"):
            c["w"], c["weights"] = np.random.default_rng((seed, 6)).integers(1, 5, c["y"].size) * 1.0, "fw"
            c["options"].update(retain_fes=False, se_type=("unadjusted", "robust", "cluster")[seed % 3])
        if "far" in job:
            c["w"] = 2.0 ** (job["far"] * np.random.default_rng((seed, 7)).permutation(np.linspace(0, 1, c["y"].size)))
            c["weights"] = "aw"
        if "times" in job:
            c["w"] = c["w"] * job["times"]
        try:
            reg = slow.fit(module, c)
            out[seed] = described(reg, c)
            if job["kind"] == "replication":
                out[seed]["rows"] = described(slow.fit(module, replicated(c)), c)
        except RuntimeError as error:
            out[seed] = dict(refusal=str(error)[:160], bits=str(error)[:60])
            continue
        if job["kind"] == "reference":
            small = c["y"].size <= 4000
            try:
                reference = slow.exact(module, c)
                away, held = slow.distance(reg, reference), slow.held(reference, c) if small else None
            except RuntimeError:  # out of reach at 1e-13: the dense solution alone
                reference = reg
                away, held = slow.held(reg, c) if small else None, None
            coef, se = np.asarray(reference.coef_), np.asarray(reference.stderr_)
            coef, se = coef[np.isfinite(se)], se[np.isfinite(se)]  # without the omitted regressors
            out[seed].update(distance=away, held=held, identity=slow.identity(reg, c),
                             recovery=int(reg.fe_recovery_iterations_),
                             fe_tolerance=c["options"].get("fe_tolerance", 1e-6) / float(np.ptp(c["y"])),
                             perfect=bool(np.all(se <= 1e-9 * np.maximum(1e-300, np.abs(coef)))))
    Path(args.out).write_text(json.dumps(out))


def run(root, label, module, job, env=None):
    path = Path(root) / f"{label}.json"
    clean = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    clean.update({"OMP_WAIT_POLICY": "passive", "XHDFE_ABSORPTION_CACHE_MODE": "off", **(env or {})})
    done = subprocess.run([sys.executable, "-B", "-I", str(HERE), "--module", str(module), "--child", json.dumps(job),
                           "--out", str(path)], capture_output=True, text=True, env=clean)
    if done.returncode:
        raise RuntimeError(f"{label}: {done.stderr[-1500:]}")
    return {int(k): v for k, v in json.loads(path.read_text()).items()}


def apart(a, b):
    """The largest differences between two fits: b, and the standard errors in relative terms."""
    ba, bb, sa, sb = (np.asarray(v, float) for v in (a["b"], b["b"], a["se"], b["se"]))
    seen = sb > 1e-9 * np.abs(bb)  # the others are rounding: a fit without noise, or an omitted regressor
    return (float(np.max(np.abs(ba - bb) / np.maximum(1, np.abs(bb)), initial=0)),
            float(np.max(np.abs(sa[seen] / sb[seen] - 1), initial=0)))


def parent(args):
    failures, checks = [], 0

    def check(ok, text):
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(text)
            print("FAIL", text, flush=True)

    parts = args.only.split(",") if args.only else ["random", "replication", "units", "outside", "declined", "threads", "cache",
                                                    "identity"]
    first, few = args.first, list(range(args.first + 500, args.first + 540))
    with tempfile.TemporaryDirectory(prefix="tier_weights_") as root, ThreadPoolExecutor(args.jobs) as pool:
        def go(label, job, env=None, module=None):
            return pool.submit(run, root, label, module or args.module, job, env)

        def served(fits):
            return sum(r.get("method") == "reduced_pcg" for r in fits.values())

        plain = dict(kind="plain", seeds=few)
        if any(p in parts for p in ("units", "declined", "threads", "cache")):
            usual, earlier = go("usual", plain), go("earlier", plain, OFF)
        if "random" in parts:
            blocks = [list(range(first + 30 * i, first + 30 * (i + 1))) for i in range(8)]
            on = [go(f"r_on{i}", dict(kind="reference", seeds=b)) for i, b in enumerate(blocks)]
            off = [go(f"r_off{i}", dict(kind="plain", seeds=b), OFF) for i, b in enumerate(blocks)]
            fits, before = ({s: r for job in jobs for s, r in job.result().items()} for jobs in (on, off))
            worst, gap = 0.0, 0.0
            for seed, r in fits.items():
                if "refusal" in r:
                    check("refusal" in before[seed], f"random {seed}: refused by default only: {r['refusal']}")
                    continue
                if r["held"] is not None and r["held"] > 0.1:  # the reference itself is not good enough here
                    continue
                if not r["perfect"] and r["distance"] is not None:
                    worst = max(worst, r["distance"])
                    check(r["distance"] <= 1, f"random {seed} {r['what']}: {r['distance']:.2g} of the limits, {r['method']}")
                if r["identity"] is not None and r["method"] == "reduced_pcg":
                    limit = 1e-10 if not r["recovery"] else max(1e-10, 20 * r["fe_tolerance"])
                    gap = max(gap, 0.0 if r["recovery"] else r["identity"])
                    check(r["identity"] <= limit, f"random {seed} {r['what']}: y left by {r['identity']:.1e}")
            check(served(fits) >= 160, f"random: only {served(fits)} fits by the tier")
            print(f"random: {len(fits)} fits, {served(fits)} by the tier, the worst at {worst:.1e} of the limits, y left by "
                  f"{gap:.1e}", flush=True)
        if "replication" in parts:
            fits, worst = go("replication", dict(kind="replication", seeds=few)).result(), [0.0, 0.0]
            for seed, r in fits.items():
                if "refusal" in r:
                    continue
                gap = apart(r, r["rows"])
                worst = [max(u, v) for u, v in zip(worst, gap)]
                check(gap[0] <= 1e-8 and gap[1] <= 1e-7 and r["dof"] == r["rows"]["dof"],
                      f"replication {seed} {r['what']}: b {gap[0]:.1e}, SE {gap[1]:.1e}, df {r['dof']} and {r['rows']['dof']}")
            print(f"replication: {len(fits)} fits, {served(fits)} by the tier, b {worst[0]:.1e} SE {worst[1]:.1e}", flush=True)
        if "units" in parts:
            aweights = [s for s, r in usual.result().items() if r.get("method") == "reduced_pcg" and " aw " in r["what"]]
            check(len(aweights) >= 10, f"units: only {len(aweights)} fits")
            for power in (-20, -2, 3, 20):
                fits = go(f"u{power}", dict(kind="plain", seeds=aweights, times=4.0 ** power)).result()
                for seed, r in fits.items():
                    check(r["bits"] == usual.result()[seed]["bits"], f"units 4^{power} {seed}: {r} for {usual.result()[seed]}")
            worst = [0.0, 0.0]
            for times in (2.0, 3.0):
                for seed, r in go(f"u{times}", dict(kind="plain", seeds=aweights, times=times)).result().items():
                    gap = apart(r, usual.result()[seed])
                    worst = [max(u, v) for u, v in zip(worst, gap)]
                    check(max(gap) <= 1e-11, f"units {times} {seed} {r['what']}: b {gap[0]:.1e}, SE {gap[1]:.1e}")
            print(f"units: {len(aweights)} fits; weights times 2 or 3 change b by {worst[0]:.1e} and SE by {worst[1]:.1e}",
                  flush=True)
        if "outside" in parts:
            same = dict(options=dict(tol=1e-8, retain_fes=False, groupvar=None))
            for label, job, env, reason in (("far", dict(far=81), {}, "weights"), ("switch", {}, OFF, "weights"),
                                            ("scope", {}, {"XHDFE_COMPARABLE_FULL_SCOPE": "0"}, "weights"),
                                            ("tier", {}, {"XHDFE_REDUCED_PCG": "0"}, "off")):
                fits = go(f"x_{label}", {**plain, **same, **job}, env).result()
                former = go(f"y_{label}", {**plain, **same, **job}, {**env, **OFF}).result()
                kept = [r for r in fits.values() if "refusal" not in r and " k=1 " not in r["what"]]
                reasons = {r["reason"] for r in kept}
                # so far apart, the earlier route refuses most of them too
                check(len(kept) >= (1 if label == "far" else 15) and all(r["method"] != "reduced_pcg" for r in kept) and
                      reason in reasons and reasons <= {reason, "iv", "effects"},
                      f"outside {label}: {len(kept)} fits, reasons {reasons}")
                check(all(r["bits"] == former[seed]["bits"] for seed, r in fits.items()),
                      f"outside {label}: not the earlier fit")
            print("outside: done", flush=True)
        if "declined" in parts:
            for stage, reason in (("geometry", "forced"), ("iterate", "forced"), ("residuals", "forced"),
                                  ("certificate", "forced"), ("bad_alloc", "memory")):
                fits, count = go(f"d_{stage}", plain, {"XHDFE_TEST_REDUCED_PCG_DECLINE": stage}).result(), 0
                for seed, r in fits.items():
                    if usual.result()[seed].get("method") != "reduced_pcg" or " saved" in usual.result()[seed]["what"]:
                        continue  # saved effects: the retry of the projection has a test of its own
                    count += 1  # an attempt may also stall before the stage where it is made to fail
                    check(r["bits"] == earlier.result()[seed]["bits"] and
                          ("refusal" in r or r["status"] == 2 and r["reason"] in (reason, "stall")),
                          f"declined {stage} {seed}: {r} against {earlier.result()[seed]}")
                check(count >= 15, f"declined {stage}: only {count} fits")
            print("declined: done", flush=True)
        if "threads" in parts:
            jobs = {t: go(f"t{t}", {**plain, "options": dict(num_threads=t)}) for t in slow.TEAMS}
            for seed, one in jobs[1].result().items():
                for t in slow.TEAMS[1:]:
                    r = jobs[t].result()[seed]
                    check(one.get("method") != "reduced_pcg" or r["bits"] == one["bits"], f"threads {t} {seed}: {r} for {one}")
            print(f"threads: {served(jobs[1].result())} fits by the tier", flush=True)
        if "cache" in parts:
            def cached(seed):
                out = []
                for writer, env in (("on", {}), ("off", OFF)):
                    path = Path(root) / f"{seed}_{writer}.cache"
                    one, where = dict(kind="plain", seeds=[seed]), {"XHDFE_ABSORPTION_CACHE": str(path)}
                    wrote = run(root, f"c_{seed}_{writer}", args.module, one,
                                {**env, **where, "XHDFE_ABSORPTION_CACHE_MODE": "write"})
                    if not path.exists():
                        out += [] if "refusal" in wrote[seed] else [f"cache {seed}: {writer} wrote nothing"]
                        continue
                    for reader, other in (("on", {}), ("off", OFF)):
                        got = run(root, f"c_{seed}_{writer}_{reader}", args.module, one,
                                  {**other, **where, "XHDFE_ABSORPTION_CACHE_MODE": "read"})[seed]
                        if reader == writer and (got["bits"] != wrote[seed]["bits"] or not got["cache_hit"]):
                            out.append(f"cache {seed}: {writer} did not read its entry back: {got} against {wrote[seed]}")
                        if reader != writer and got["cache_hit"]:
                            out.append(f"cache {seed}: {writer}'s entry read by {reader}")
                return out

            chosen = [s for s, r in usual.result().items() if r.get("method") == "reduced_pcg"][:8]
            for messages in pool.map(cached, chosen):
                check(not messages, "; ".join(messages))
            print(f"cache: {len(chosen)} fits", flush=True)
        if "identity" in parts and args.base_module:
            seeds = list(range(first + 1000, first + 1060))
            for label, job, env in (("switch at 0", {}, OFF), ("unweighted", dict(weights=False), {}),
                                    ("fast", dict(options=dict(tolerance_mode="xhdfe-fast")), {}),
                                    ("strict", dict(options=dict(tolerance_mode="strict-residual")), {}),
                                    ("mlsmr", dict(options=dict(absorption_method="mlsmr", retain_fes=False)), {})):
                job = dict(kind="plain", seeds=seeds, **job)
                # Later changes of the last bits, with switches and tests of their own.
                env = {**env, "XHDFE_REDUCED_PCG_FIXED_LOOPS": "0", "XHDFE_REDUCED_PCG_JOINT_BLOCKS": "0", "XHDFE_REDUCED_PCG_NARROW": "0", "XHDFE_FUSED_PASSES": "0"}
                mine = go(f"i_{label[:6]}", job, env).result()
                base = go(f"b_{label[:6]}", job, env, args.base_module).result()
                for seed in seeds:
                    check(mine[seed]["bits"] == base[seed]["bits"],
                          f"identity {label} {seed}: {mine[seed]} against {base[seed]}")
            print(f"identity: {len(seeds)} fits by five routes", flush=True)
        elif "identity" in parts:
            print("NOT_RUN identity: no --base-module", flush=True)
    print(f"REDUCED_PCG_WEIGHTS_CONTRACT {'FAIL' if failures else 'PASS'}: {checks - len(failures)} of {checks} checks")
    return 1 if failures else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--module", required=True)
    p.add_argument("--base-module")
    p.add_argument("--only")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--first", type=int, default=50000)
    p.add_argument("--child")
    p.add_argument("--out")
    args = p.parse_args()
    if args.child:
        child(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())

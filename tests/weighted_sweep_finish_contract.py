#!/usr/bin/env python3
"""How the sweep of a weighted reghdfe-comparable fit ends (23dec2026, docs/LICOES_PERDA_PESOS_244_20261223.md).

A certified sweep stops at a relative residual of 8e-9; above 1e-11 the retry solves the fit again with MLSMR, from the
original data. XHDFE_WEIGHTED_SWEEP_FINISH, on by default, avoids paying for both: the sweeps go on to 1e-11 where that
is cheaper than MLSMR, and give way to it at once where it is not. 0 restores all of the sweeps followed by the retry.
The reduced tier serves weighted fits first (reduced_pcg_weights_contract.py); the sweeps are for those it declines, and
every fit here runs with XHDFE_REDUCED_PCG_WEIGHTS=0.

    python3 -I tests/weighted_sweep_finish_contract.py --module <py_hdfe_v11...so> \
        [--base-module <the module before the change>] [--only either,finish,...] [--jobs 3]

Synthetic data only, made in each child process. The drifting panels, the exact reference and the comparison of two fits
are those of comparable_full_scope_contract.py, beside this file.

Parts:
  either     within the limits of the contract against the exact solution and certified at the retry's trigger, by
             either solver; on weakly connected graphs, with less than half of the iterations;
  groupvar   groupvar() changes no bit of a weighted fit, nor its route;
  unequal    one weight up to 2^40 times the others, ten up to 2^20 times, those of a whole level up to 2^30, or all
             of them from 1 to 2^40: within the limits against the exact solution in rational arithmetic, with saved
             effects too (24dec2026, AbsorptionResult::weighted_level_rel; with the switch at 0 some are not: a control),
             and so by the reduced tier;
  finish     where a few more sweeps reach the trigger they do it and MLSMR does not run, in each of the three loops
             (with the switch at 0 it runs: a control); where the stop is enough, no sweep is added;
  long       sweeps that stop only after 200 iterations are not prolonged, as the error of a slow sweep is far above its
             certificate: MLSMR gives the answer, to 1e-12 (prolonged, the sweeps would leave 8e-9 in b here);
  stars      large stars that hold many levels with few rows: MLSMR needs half of the iterations;
  saved      saved effects: no sweep is repeated for the projection, and y = xb + effects + residuals holds to rounding,
             or as closely as with the switch at 0 (captured effects are held to the tolerance of the effects); the
             residuals have no mean left at any level, with instruments too, where they are formed from the effects;
  threads    1, 2, 4 and 8 threads (and TEST_THREADS): the same decision and iterations, and b to 1e-12;
  fallback   early routing off: the sweep never leaves; an MLSMR that fails, or that throws: the fit is the one with
             the switch at 0, or further solved where the weights are more than four times apart; max_iter is never
             exceeded, refuses no fit that the switch at 0 finishes, and leaves no certificate above the trigger where
             MLSMR had the iterations to bring it there;
  cache      a weighted fit reads its own entry back and never one of the switch at 0 (or of the base module);
  identity   with --base-module: the switch at 0 is the base bit for bit; by default so are the unweighted fits,
             xhdfe-fast, strict-residual and the explicit methods, with and without weights, but for the weighted
             sweeps that weights_far_apart_contract.py tests (an explicit method, or a tolerance above the default).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def sibling(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


full = sibling("comparable_full_scope_contract")
C, B_LIMIT, SE_LIMIT, TRIGGER = full.combination, full.B_LIMIT, full.SE_LIMIT, 1.0e-11
SWITCH = "XHDFE_WEIGHTED_SWEEP_FINISH"
# Later changes with tests of their own (slow_sweep_retry_contract.py, savefe_tier_effects_contract.py,
# reduced_pcg_null_loops_contract.py and fused_passes_contract.py): they stay out of the comparison with the base module.
LATER = {"XHDFE_SLOW_SWEEP_RETRY": "0", "XHDFE_SAVEFE_PROJECTION_FIRST": "0", "XHDFE_REDUCED_PCG_JOINT_NULL": "0",
         "XHDFE_REDUCED_PCG_FIXED_LOOPS": "0", "XHDFE_REDUCED_PCG_JOINT_BLOCKS": "0", "XHDFE_REDUCED_PCG_NARROW": "0", "XHDFE_FUSED_PASSES": "0"}


def neighbours(workers, firms, rows, reach):
    """Each worker has `rows` rows in `reach` neighbouring firms of a ring: the larger the reach, the better connected."""
    rng = np.random.default_rng(1)
    worker = np.repeat(np.arange(workers), rows)
    firm = (rng.integers(0, firms, workers)[worker] + rng.integers(0, reach, worker.size)) % firms
    return columns(rng, worker, np.unique(firm, return_inverse=True)[1])


def stars(levels, rows):
    """Both sides follow a power law: many levels with one to four rows hang from a few large ones."""
    rng = np.random.default_rng(7)
    share = 1.0 / np.arange(1, levels + 1)

    def side():
        return np.unique(rng.permutation(levels)[rng.choice(levels, rows, p=share / share.sum())], return_inverse=True)[1]

    return columns(rng, side(), side())


def slow(firms, per_firm, rows, amplitude, seed):
    """One row of each firm of a ring is in the next firm, and y and x drift along the ring: the slowest sweeps."""
    rng = np.random.default_rng(seed)
    worker = np.repeat(np.arange(firms * per_firm), rows)
    firm = np.repeat(np.arange(firms), per_firm)[worker]
    block = per_firm * rows
    firm[np.arange(firms) * block + rng.integers(0, block, firms)] = (np.arange(firms) + 1) % firms
    data = columns(rng, worker, firm)
    around = 2 * np.pi * np.arange(firms)[firm] / firms
    data["x"][:, 0] += amplitude * np.sin(around + rng.random())
    data["y"] += amplitude * np.sin(around + rng.random())
    return data


def columns(rng, first, second):
    n = first.size
    a, b = rng.normal(size=first.max() + 1)[first], rng.normal(size=second.max() + 1)[second]
    x = np.column_stack([rng.normal(size=n) + b, rng.normal(size=n) + a])
    z = rng.normal(size=(n, 2))
    endogenous = 0.7 * z[:, 0] + 0.4 * z[:, 1] + rng.normal(size=n)
    y = x @ [0.5, -0.25] + 0.3 * endogenous + 3.0 * a + 3.0 * b + rng.normal(size=n)
    return dict(y=y, x=x, endogenous=endogenous, z=z, fes=[first, second] + [rng.integers(0, 10, n) for _ in range(9)],
                aw=np.exp(0.8 * rng.normal(size=n)), fw=rng.integers(1, 5, n).astype(float))


# "large" and "middle" reach the 200,000 rows from which three or more effects are swept in two stages.
PANELS = {"connected": lambda: neighbours(3000, 200, 8, 200), "near": lambda: neighbours(3000, 200, 8, 60),
          "ring": lambda: neighbours(3000, 200, 8, 20), "middle": lambda: neighbours(40000, 500, 5, 40),
          "large": lambda: neighbours(40000, 500, 5, 20), "stars": lambda: stars(3000, 8000),
          "slow": lambda: slow(97, 5, 4, 3000.0, 6),
          **{name: (lambda name=name: full.panel(name)) for name in ("weighted", "groups", "saved")}}
WEAK = ("weighted", "groups")  # thousands of sweeps with the switch at 0
EITHER = {"aw": C(weights="aw"), "fw": C(weights="fw"), "aw+k3": C(3, "aw"), "fw+k3": C(3, "fw"), "aw+iv": C(2, "aw", 2),
          "aw+k4": C(4, "aw"), "fw+k4": C(4, "fw"), "aw+k6": C(6, "aw"), "aw 1e-9": C(weights="aw", tol=1e-9)}
GROUPS = {name: C(spec["effects"], spec["weights"], groupvar=True) for name, spec in EITHER.items() if spec["tol"] == 1e-8
          and not spec["instruments"]}
SAVED = {"aw+sv": C(weights="aw", saved=True, fe_tolerance=1e-6), "aw+sv+iv": C(2, "aw", 2, saved=True, fe_tolerance=1e-6),
         "aw+sv+k4": C(4, "aw", saved=True, fe_tolerance=1e-6), "fw+sv+k4": C(4, "fw", saved=True, fe_tolerance=1e-6),
         "fw+sv+iv+k3": C(3, "fw", 2, saved=True, fe_tolerance=1e-6)}
OUTSIDE = {}  # what the switch does not reach
for _name, _more in (("fast", dict(tolerance_mode="xhdfe-fast")), ("strict", dict(tolerance_mode="strict-residual")),
                     ("mlsmr", dict(absorption_method="mlsmr")), ("gauss-seidel", dict(absorption_method="gauss-seidel"))):
    OUTSIDE.update({f"{_name} aw": C(weights="aw", **_more), f"{_name} fw+k4": C(4, "fw", **_more),
                    f"{_name} aw+iv": C(2, "aw", 2, **_more), f"{_name} aw+sv": C(weights="aw", saved=True, **_more)})
OUTSIDE.update({"plain": C(), "gv": C(groupvar=True), "iv": C(instruments=2), "k4": C(4), "k6": C(6), "saved": C(saved=True),
                "saved+iv": C(instruments=2, saved=True), "aw loose": C(weights="aw", tol=1e-6)})
LIGHT_ROWS = [name for name, spec in OUTSIDE.items() if spec["weights"] and (name.startswith("gauss") or "loose" in name)]
CASES = {"either": EITHER, "groupvar": GROUPS, "saved": SAVED, "fits": {**EITHER, **SAVED},
         "all": {**EITHER, "aw+gv": GROUPS["aw"], **SAVED, **OUTSIDE}}


UNEQUAL = (("row", 12), ("row", 16), ("row", 20), ("row", 30), ("row", 40), ("ten", 20), ("level", 30), ("spread", 40))


def tiny(seed):
    """Up to 260 rows in 12 to 39 workers and 5 to 13 firms, every value a multiple of 2^-8."""
    rng = np.random.default_rng(seed)
    n, workers, firms = (int(rng.integers(*r)) for r in ((120, 260), (12, 40), (5, 14)))
    first = np.repeat(np.arange(workers), -(-n // workers))[:n]
    near = (first * firms // workers + (rng.random(n) < 0.25) * rng.integers(1, firms, n)) % firms
    second = np.unique(near if seed % 2 else rng.integers(0, firms, n), return_inverse=True)[1]
    first = np.unique(first, return_inverse=True)[1]
    grid = lambda size, scale: np.round(rng.normal(size=size) * scale) / 256  # noqa: E731
    x = grid((n, 2), 256) + grid(firms, 1024)[second][:, None]
    return rng, x @ [0.5, -0.25] + grid(n, 256) + grid(firms, 4096)[second], x, first, second


def unequal_weights(rng, kind, power, second):
    w = np.ones(second.size)
    if kind == "spread":
        return 2.0 ** rng.integers(0, power + 1, w.size)
    rows = {"row": 1, "ten": 10}.get(kind)
    w[rng.choice(w.size, rows, replace=False) if rows else second == rng.integers(second.max() + 1)] = 2.0 ** power
    return w


def exact(y, x, first, second, weights):
    """b and its standard errors clustered by the first effect, without their factor, in rational arithmetic."""
    w = [Fraction(v) for v in weights.tolist()]
    columns = [[Fraction(v) for v in c.tolist()] for c in (*x.T, y, *(second == j for j in range(1, second.max() + 1)))]
    members = [np.flatnonzero(first == g).tolist() for g in range(first.max() + 1)]
    for c in columns:
        for rows in members:
            mean = sum(w[i] * c[i] for i in rows) / sum(w[i] for i in rows)
            for i in rows:
                c[i] -= mean

    def dot(a, b):
        return sum(v * p * q for v, p, q in zip(w, a, b) if p and q)

    def slopes(targets, on):  # of each target on the columns `on`: Gauss-Jordan on the normal equations
        rows = [[dot(a, b) for b in on + targets] for a in on]
        for i in range(len(on)):
            rows[i] = [v / rows[i][i] for v in rows[i]]
            for j in range(len(on)):
                if j != i and rows[j][i]:
                    rows[j] = [a - rows[j][i] * b for a, b in zip(rows[j], rows[i])]
        return [[r[len(on) + t] for r in rows] for t in range(len(targets))]

    levels = columns[3:]
    x0, x1, left = ([v - sum(c * d[i] for c, d in zip(slope, levels) if d[i]) for i, v in enumerate(target)]
                    for target, slope in zip(columns[:3], slopes(columns[:3], levels)))
    b = slopes([left], [x0, x1])[0]
    left = [v - b[0] * p - b[1] * q for p, q, v in zip(x0, x1, left)]
    variance = []
    for own, other in ((x0, x1), (x1, x0)):
        ratio = dot(own, other) / dot(other, other)
        own = [p - ratio * q for p, q in zip(own, other)]
        variance.append(sum(sum(w[i] * own[i] * left[i] for i in rows) ** 2 for rows in members) / dot(own, own) ** 2)
    return np.array([float(v) for v in b]), np.sqrt([float(v) for v in variance])


def unequal(module, seeds):
    """Every kind of weights on the designs of `seeds`, without and with saved effects."""
    records = {}
    for seed in seeds:
        rng, y, x, first, second = tiny(seed)

        def fitted(weights, saved):
            reg = module.HdfeRegressor(se_type="cluster", tol=1e-8, max_iter=100000, num_threads=UNEQUAL_THREADS, retain_fes=saved)
            reg.fit(y, np.asfortranarray(x), fes=[first.astype(np.int32), second.astype(np.int32)], weights=weights,
                    clusters=[first.astype(np.int32)])
            return reg, np.sqrt(np.diag(np.asarray(reg.covariance_)))[:2]

        factor = fitted(None, False)[1] / exact(y, x, first, second, np.ones(y.size))[1]  # that of the clusters
        for kind, power in UNEQUAL:
            weights = unequal_weights(rng, kind, power, second)
            b, se = exact(y, x, first, second, weights)
            for saved in (False, True):
                reg, got = fitted(weights, saved)
                records[f"{seed} {kind} 2^{power}{' saved' if saved else ''}"] = dict(
                    db=float(np.max(np.abs(np.asarray(reg.coef_)[:2] - b) / np.maximum(1.0, np.abs(b)))),
                    ds=float(np.max(np.abs(got / (se * factor) - 1.0))), certified=bool(reg.precision_certified_),
                    method=str(reg.absorption_method_used).split(".")[-1], status=int(reg.auto_routing_retry_status_),
                    primary_rel=float(reg.auto_routing_retry_primary_abs_residual_rel_))
    return records


def child(args):
    module = full.load(args.module)
    if args.child == "unequal":
        Path(args.output).write_text(json.dumps(unequal(module, [int(v) for v in args.pick.split(",")])))
        np.savez(args.arrays)
        return
    data = PANELS[args.panel]()
    records, arrays = {}, {}
    threads = [int(v) for v in args.threads.split(",")]
    for name, spec in CASES[args.child].items():
        if args.pick and name not in args.pick.split(","):
            continue
        for team in threads:
            key = name if len(threads) == 1 else f"{name} t{team}"
            x, z, weights = full.design(data, spec)
            try:
                reg = full.fit(module, data, spec, threads=team, max_iter=args.max_iter)
            except RuntimeError as error:  # to be compared with the other arm's
                records[key] = dict(error=str(error)[:200])
                continue
            records[key], found = full.record(reg)
            if args.reference:
                db, ds = full.deviation(reg, data["y"], x, z, data["fes"][:spec["effects"]], weights)
                records[key].update(db=db, ds=ds)
            if spec["saved"]:
                left = data["y"] - x @ np.asarray(reg.coef_)[:x.shape[1]] - sum(map(np.asarray, reg.fe_effects_))
                residual, w = np.asarray(reg.residuals_), np.ones(left.size) if weights is None else weights
                records[key]["gap"] = float(np.ptp(left - residual) / np.ptp(data["y"]))
                records[key]["means"] = float(max(np.abs(np.bincount(f, w * residual) / np.bincount(f, w)).max()
                                                  for f in data["fes"][:spec["effects"]]) / np.ptp(data["y"]))
            arrays.update({f"{key}|{k}": v for k, v in found.items()})
    Path(args.output).write_text(json.dumps(records))
    np.savez(args.arrays, **arrays)


def run(root, label, module, panel, cases, env=None, pick="", threads=str(full.THREADS), reference=False, max_iter=100000):
    output, arrays = root / f"{label}.json", root / f"{label}.npz"
    environment = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    environment.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_ABSORPTION_CACHE_MODE": "off", "XHDFE_FE_STRUCTURE_MODE": "off",
                        "XHDFE_MOBILITY_MODE": "off", "OMP_WAIT_POLICY": "passive", "OPENBLAS_NUM_THREADS": "1",
                        "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1", "XHDFE_EARLY_ROUTING_TRACE": "1",
                        "XHDFE_REDUCED_PCG_WEIGHTS": "0", **(env or {})})
    command = [sys.executable, "-B", "-I", str(Path(__file__).resolve()), "--child", cases, "--module", str(module),
               "--panel", panel, "--pick", pick, "--threads", threads, "--max-iter", str(max_iter), "--output", str(output),
               "--arrays", str(arrays)] + (["--reference"] if reference else [])
    done = subprocess.run(command, env=environment, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{label}: child failed ({done.returncode}): {done.stderr[-1500:]}")
    routes = {line.split("route=")[1].split()[0] for line in done.stderr.splitlines() if "route=" in line}
    with np.load(arrays) as stored:
        return json.loads(output.read_text()), {k: stored[k].copy() for k in stored.files}, routes


CUTS = (14, *range(40, 151, 10))  # of max_iter
TEAMS = sorted({1, 2, 4, 8, full.THREADS})
UNEQUAL_THREADS = int(os.environ.get("TEST_THREADS", 1))
MEANS_LIMIT = 1e-9  # the means of the residuals within each level, against the range of y
sweeps = lambda r: r["auto_routing_retry_primary_iterations_"]  # noqa: E731
again = lambda r: r["auto_routing_retry_iterations_"]  # noqa: E731
status = lambda r: r["auto_routing_retry_status_"]  # noqa: E731
RESULT = ("coef_", "covariance_", "residuals_")


def equal(a, b, name, keys=RESULT):
    return all(a[1][f"{name}|{k}"].tobytes() == b[1][f"{name}|{k}"].tobytes() for k in keys)


def parent(args):
    failures, off = [], {SWITCH: "0"}
    parts = ("either", "groupvar", "unequal", "finish", "long", "stars", "saved", "threads", "fallback", "cache", "identity")
    wanted = args.only.split(",") if args.only else parts

    def check(good, message):
        if not good:
            failures.append(message)
            print("FAIL", message, flush=True)

    with tempfile.TemporaryDirectory(prefix="sweep_finish_") as tmp, ThreadPoolExecutor(args.jobs) as pool:
        root, jobs = Path(tmp), {}

        def start(key, *a, **k):
            jobs[key] = pool.submit(run, root, "_".join(key), *a, **k)

        def both(part, panel, cases, **k):
            start((part, panel, "on"), args.module, panel, cases, **k)
            start((part, panel, "off"), args.module, panel, cases, off, **k)

        def pair(part, panel):
            return jobs[part, panel, "on"].result(), jobs[part, panel, "off"].result()

        panels = ("connected", "near", "ring", "middle", "stars", *WEAK)
        for panel in panels:
            pick = "aw,aw+iv,aw+k4" if panel in WEAK else ""
            if "either" in wanted:
                both("either", panel, "either", reference=True, pick=pick)
            if "groupvar" in wanted:
                start(("groupvar", panel, "plain"), args.module, panel, "either", pick=pick or ",".join(GROUPS))
                start(("groupvar", panel, "groups"), args.module, panel, "groupvar", pick=pick)
        if "unequal" in wanted:
            for seeds in ("1,2", "3,4", "5,6"):
                both("unequal", "tiny " + seeds, "unequal", pick=seeds)
                start(("unequal", "tiny " + seeds, "tier"), args.module, "tiny " + seeds, "unequal", pick=seeds,
                      env={"XHDFE_REDUCED_PCG_WEIGHTS": "1"})
        if "finish" in wanted:
            both("finish", "connected", "either", pick="aw,aw+iv,aw+k4,aw+k6,aw 1e-9")
            both("finish", "ring", "either", pick="aw,aw+iv")
            both("finish", "near", "either", pick="fw,fw+k4")
            both("finish", "middle", "either", pick="aw+k4,fw+k4")
        if "long" in wanted:
            both("long", "slow", "saved", pick="aw+sv+k4", reference=True)
        if "stars" in wanted:
            both("stars", "stars", "either", pick="fw,fw+k4", reference=True)
        if "saved" in wanted:
            for panel in ("near", "ring", "large", "saved"):
                both("saved", panel, "saved", reference=True, pick="aw+sv,aw+sv+k4" if panel == "saved" else "")
        if "threads" in wanted:
            for panel in ("ring", "middle"):
                start(("threads", panel), args.module, panel, "fits", threads=",".join(map(str, TEAMS)))
        if "fallback" in wanted:
            late = {"XHDFE_AUTO_EARLY_ROUTING": "0"}
            for arm, env in (("late", late), ("fails", {"XHDFE_TEST_AUTO_ROUTING_RETRY_FAIL": "1"}),
                             ("throws", {"XHDFE_TEST_AUTO_ROUTING_RETRY_THROW": "1"})):
                start(("fallback", arm, "on"), args.module, "large", "either", env)
                start(("fallback", arm, "off"), args.module, "large", "either", {**env, **off})
            for cut in CUTS:
                both(f"budget {cut}", "ring", "fits", max_iter=cut)
        if "identity" in wanted and args.base_module:
            for panel in ("ring", "large"):
                start(("identity", panel, "base"), args.base_module, panel, "all")
                start(("identity", panel, "off"), args.module, panel, "all", {**off, **LATER})
                start(("identity", panel, "on"), args.module, panel, "all", LATER)

        if "either" in wanted or "stars" in wanted:
            worst = [0.0, 0.0, 0.0]
            methods = {}
            for part, where in (("either", panels), ("stars", ("stars",))):
                for panel in where if part in wanted else ():
                    on, control = pair(part, panel)
                    for case, r in on[0].items():
                        c = control[0][case]
                        worst = [max(a, b) for a, b in zip(worst, (r["db"], r["ds"], r["abs_residual_rel_"]))]
                        methods[r["method"]] = methods.get(r["method"], 0) + 1
                        check(r["db"] <= B_LIMIT and r["ds"] <= SE_LIMIT and r["abs_residual_rel_"] <= TRIGGER and
                              r["precision_certified_"], f"{part} {panel}/{case}: b {r['db']:.1e}, SE {r['ds']:.1e}, "
                              f"certificate {r['abs_residual_rel_']:.1e} ({r['method']})")
                        if panel in WEAK and c["num_iterations_"] > 100:
                            check(2 * r["num_iterations_"] < c["num_iterations_"],
                                  f"{part} {panel}/{case}: {r['num_iterations_']} iterations for {c['num_iterations_']}")
                        if part == "stars":
                            check(r["method"] == c["method"] == "mlsmr" and 10 * again(r) <= 6 * again(c),
                                  f"stars {case}: {again(r)} iterations of MLSMR for {again(c)}")
            check("either" not in wanted or min(methods.get(m, 0) for m in ("mlsmr", "gauss_seidel")) >= 10,
                  f"either: {methods}, so the panels do not cover both solvers")
            print(f"either, stars: {methods}, worst b {worst[0]:.1e} SE {worst[1]:.1e}, certificate {worst[2]:.1e}", flush=True)
        if "groupvar" in wanted:
            count = 0
            for panel in panels:
                plain, groups = (jobs["groupvar", panel, arm].result() for arm in ("plain", "groups"))
                for case in groups[0]:
                    count += 1
                    wrong = full.differences(({case: plain[0][case]}, {k: v for k, v in plain[1].items() if "groupvar_" not in k}),
                                             ({case: groups[0][case]}, {k: v for k, v in groups[1].items() if "groupvar_" not in k}),
                                             case)
                    check(not wrong, f"groupvar {panel}/{case}: groupvar() changes {wrong}")
            print(f"groupvar: {count} fits", flush=True)
        if "unequal" in wanted:
            worst, methods, outside, count = [0.0, 0.0], {}, 0, 0
            for seeds in ("1,2", "3,4", "5,6"):
                on, control = pair("unequal", "tiny " + seeds)
                outside += sum(r["db"] > B_LIMIT or r["ds"] > SE_LIMIT for r in control[0].values())
                for case, r in [*on[0].items(), *jobs["unequal", "tiny " + seeds, "tier"].result()[0].items()]:
                    count += 1
                    worst = [max(worst[0], r["db"]), max(worst[1], r["ds"])]
                    methods[r["method"]] = methods.get(r["method"], 0) + 1
                    check(r["db"] <= B_LIMIT and r["ds"] <= SE_LIMIT and r["certified"],
                          f"unequal {case}: b {r['db']:.1e}, SE {r['ds']:.1e} ({r['method']})")
            check(methods.get("reduced_pcg", 0) >= count // 3, f"unequal: the reduced tier serves too few fits: {methods}")
            check(outside > 0, "unequal: no fit leaves the limits with the switch at 0")
            print(f"unequal: {count} fits by {methods}, worst b {worst[0]:.1e} SE {worst[1]:.1e}; with the switch at 0 "
                  f"{outside} leave the limits", flush=True)
        if "finish" in wanted:
            on, control = pair("finish", "connected")
            for case in on[0]:
                wrong = full.differences(on[:2], control[:2], case)
                check(not wrong, f"finish connected/{case}: sweeps added to a stop that was enough: {wrong}")
            routes = set()
            for panel in ("ring", "near", "middle"):
                on, control = pair("finish", panel)
                routes |= on[2]
                for case, r in on[0].items():
                    check(status(r) == 1 and r["method"] != "mlsmr" and r["abs_residual_rel_"] <= TRIGGER,
                          f"finish {panel}/{case}: {r['method']}, status {status(r)}, {r['abs_residual_rel_']:.1e}")
                    check(control[0][case]["method"] == "mlsmr", f"finish {panel}/{case}: the switch at 0 needs no MLSMR")
            want = {"column_accel", "column_plain", "column_two_stage_accel"}
            check(routes >= want, f"finish: the loops {sorted(want - routes)} did not run")
            print(f"finish: {sorted(routes)}", flush=True)
        if "long" in wanted:
            on, control = pair("long", "slow")
            for case, r in on[0].items():
                check(r["method"] == control[0][case]["method"] == "mlsmr" and max(r["db"], r["ds"]) <= 1e-12,
                      f"long {case}: {r['method']}, b {r['db']:.1e}, SE {r['ds']:.1e}")
                print(f"long: {case} by {r['method']}, b {r['db']:.1e} SE {r['ds']:.1e}", flush=True)
        if "saved" in wanted:
            straight, means = 0, 0.0
            for panel in ("near", "ring", "large", "saved"):
                on, control = pair("saved", panel)
                for case, r in on[0].items():
                    c = control[0][case]
                    means = max(means, r["means"])
                    # Where MLSMR finished the effects, y = xb + effects + residuals holds to its own accuracy.
                    check(r["gap"] <= max(1e-10 if status(r) == 4 else 1e-12, 1.01 * c["gap"]) and r["means"] <= MEANS_LIMIT and
                          r["abs_residual_rel_"] <= TRIGGER and r["db"] <= B_LIMIT and r["ds"] <= SE_LIMIT,
                          f"saved {panel}/{case}: b {r['db']:.1e}, SE {r['ds']:.1e}, y left by {r['gap']:.1e} "
                          f"({c['gap']:.1e} with the switch at 0), means of the residuals {r['means']:.1e} "
                          f"({c['means']:.1e}), certificate {r['abs_residual_rel_']:.1e}")
                    if status(r) == 4:  # MLSMR at once, after the sweeps that captured the effects
                        straight += 1
                        check(sweeps(r) == 0, f"saved {panel}/{case}: {sweeps(r)} sweeps repeated")
            check(straight >= 3, f"saved: MLSMR after the captured sweeps in {straight} fits only")
            print(f"saved: {straight} fits took MLSMR after the captured sweeps; means of the residuals to {means:.1e}",
                  flush=True)
        if "threads" in wanted:
            count = 0
            for panel in ("ring", "middle"):
                r, x, _ = jobs["threads", panel].result()
                for case in sorted({k.rsplit(" t", 1)[0] for k in r}):
                    count += 1
                    one = r[f"{case} t1"]
                    for team in TEAMS[1:]:
                        other = r[f"{case} t{team}"]
                        check(all(one[k] == other[k] for k in ("method", "num_iterations_")) and status(one) == status(other)
                              and sweeps(one) == sweeps(other),
                              f"threads {panel}/{case}: {one['method']} {sweeps(one)}+{again(one)} with 1, "
                              f"{other['method']} {sweeps(other)}+{again(other)} with {team}")
                        gap = np.abs(x[f"{case} t{team}|coef_"] - x[f"{case} t1|coef_"]).max()
                        check(gap <= 1e-12 * max(1.0, np.abs(x[f"{case} t1|coef_"]).max()),
                              f"threads {panel}/{case}: b differs by {gap:.1e} with {team}")
            print(f"threads: {count} fits", flush=True)
        if "fallback" in wanted:
            count = lost = 0
            for arm in ("late", "fails", "throws"):
                on, control = jobs["fallback", arm, "on"].result(), jobs["fallback", arm, "off"].result()
                for case, r in on[0].items():
                    c = control[0][case]
                    count += 1
                    if arm == "late":
                        check(status(r) != 4 and r["abs_residual_rel_"] <= TRIGGER,
                              f"fallback late/{case}: status {status(r)}, certificate {r['abs_residual_rel_']:.1e}")
                    elif status(r) == 3:
                        lost += 1
                        # Weights more than four times apart: the sweep then goes on until the light rows are solved.
                        same = equal(on, control, case) and r["abs_residual_rel_"] == c["abs_residual_rel_"]
                        further = EITHER[case]["weights"] == "aw" and r["abs_residual_rel_"] < c["abs_residual_rel_"]
                        check(status(c) == 3 and (same or further), f"fallback {arm}/{case}: not the fit with the switch at 0")
                    else:
                        check(status(r) == 1 and r["abs_residual_rel_"] <= TRIGGER, f"fallback {arm}/{case}: status {status(r)}")
            check(lost >= 6, f"fallback: MLSMR was called for in {lost} fits only")
            for cut in CUTS:
                on, control = pair(f"budget {cut}", "ring")
                for case, r in on[0].items():
                    c, count = control[0][case], count + 1
                    check("error" in c if "error" in r else r["num_iterations_"] <= cut * (2 if "sv" in case else 1),
                          f"fallback budget/{case}: {r.get('num_iterations_', r)} iterations with max_iter {cut}")
                    if "error" not in r and "error" not in c and c["abs_residual_rel_"] <= TRIGGER:
                        check(r["abs_residual_rel_"] <= TRIGGER, f"fallback budget/{case}: certificate "
                              f"{r['abs_residual_rel_']:.1e} with max_iter {cut}, {c['abs_residual_rel_']:.1e} with the switch at 0")
            print(f"fallback: {count} fits", flush=True)
        if "cache" in wanted:
            writers = [("on", args.module, {}), ("off", args.module, off)]
            if args.base_module:
                writers.append(("base", args.base_module, {}))

            def cached(case):
                def go(label, module, env, **more):
                    return run(root, f"cache_{case}_{label}", module, "ring", "fits", {**env, **more}, pick=case)

                out = []
                fresh = {arm: go(f"fresh_{arm}", module, env) for arm, module, env in writers}
                for arm, module, env in writers:
                    path = str(root / f"{case}_{arm}.cache")
                    go(f"write_{arm}", module, env, XHDFE_ABSORPTION_CACHE=path, XHDFE_ABSORPTION_CACHE_MODE="write")
                    if not Path(path).exists():
                        out.append(f"cache {case}: {arm} wrote nothing")
                        continue
                    for reader, reader_module, reader_env in writers:
                        got = go(f"{arm}_by_{reader}", reader_module, reader_env, XHDFE_ABSORPTION_CACHE=path,
                                 XHDFE_ABSORPTION_CACHE_MODE="read")
                        r = got[0][case]
                        hit = bool(r["reduced_pcg_cache_hit_"]) or r["reduced_pcg_reason_"] == "cache"
                        wrong = full.differences(got[:2], fresh[reader][:2], case, ignore=(
                            "reduced_pcg_cache_hit_", "reduced_pcg_status_", "reduced_pcg_reason_"))
                        # a switch in the environment is in the key: "off" and "base" do not share either
                        if hit != (reader == arm) or wrong:
                            out.append(f"cache {case}: {arm}'s entry read by {reader}: hit {hit}, {wrong}")
                return out

            for messages in pool.map(cached, ("aw", "aw+iv", "aw+k4")):
                for message in messages:
                    check(False, message)
            print(f"cache: 3 fits, writers {[w[0] for w in writers]}", flush=True)
        if "identity" in wanted:
            if not args.base_module:
                print("NOT_RUN identity: no --base-module", flush=True)
            else:
                count = 0
                for panel in ("ring", "large"):
                    base, previous, on = (jobs["identity", panel, arm].result() for arm in ("base", "off", "on"))
                    for case in base[0]:
                        count += 1
                        check(not full.differences(base[:2], previous[:2], case), f"identity {panel}/{case}: the switch at 0 "
                              f"is not the base: {full.differences(base[:2], previous[:2], case)}")
                        if case in OUTSIDE and case not in LIGHT_ROWS:
                            check(not full.differences(base[:2], on[:2], case), f"identity {panel}/{case}: changed: "
                                  f"{full.differences(base[:2], on[:2], case)}")
                print(f"identity: {count} fits", flush=True)
    print("WEIGHTED_SWEEP_FINISH_PASS" if not failures else f"WEIGHTED_SWEEP_FINISH_FAIL {len(failures)}", flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--base-module", type=Path)
    parser.add_argument("--only")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--child")
    parser.add_argument("--panel")
    parser.add_argument("--pick", default="")
    parser.add_argument("--threads", default="2")
    parser.add_argument("--max-iter", type=int, default=100000)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arrays", type=Path)
    args = parser.parse_args()
    if args.child:
        child(args)
        return 0
    for path in (args.module, args.base_module):
        if path:
            print(f"module {path.name}: {hashlib.sha256(path.read_bytes()).hexdigest()[:16]}", flush=True)
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())

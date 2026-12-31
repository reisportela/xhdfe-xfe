#!/usr/bin/env python3
"""The certified fits that the retry above 1e-11 left out until 23dec2026 (docs/LICOES_CORRECOES_244_20261223.md).

In reghdfe-comparable a sweep is certified at a relative residual of 8e-9. On weakly connected graphs that is not
enough: fits with instruments, groupvar(), weights and four or more effects, six or more effects (five when the
reduced-system tier declines), any tolerance other than 1e-8 and group() without individual() published coefficients
and standard errors outside the limits of the contract (1e-8 and 1e-7 against the exact solution).
XHDFE_COMPARABLE_FULL_SCOPE, on by default, gives them the routes of the plain fits; 0 restores the previous scope.

    python3 -I tests/comparable_full_scope_contract.py --module <py_hdfe_v11...so> \
        [--base-module <the module before the change>] [--only accuracy,identity,...] [--jobs 3]

Synthetic data only, made in each child process: firms on a ring, a few movers between neighbours, effects and
regressors that drift along the ring. The reference is independent of the module: the first effect is eliminated
exactly, the others through a dense eigendecomposition of their Schur complement, and OLS or 2SLS on what is left.

Parts:
  accuracy   every combination within the limits, the weighted ones also with XHDFE_REDUCED_PCG_WEIGHTS=0, by the retry;
             with the switch at 0 the combinations marked as reproducers are outside them (a control: without it the
             panels would prove nothing);
  effects    7, 10 and 13 effects, with a duplicate, a nested and a constant one; 1, 2, 4 and 8 threads (and TEST_THREADS);
  groupvar   groupvar() changes no bit of the fit, and its groups are the connected components; the weighted fit that the
             reduced tier leaves takes the MLSMR that the automatic selector chooses without groupvar(), not the sweeps
             first;
  recovery   saved effects: with instruments, or where the recovery sweeps stop short, MLSMR completes them and
             y = xb + effects + residuals holds to rounding, also under XHDFE_CERTIFY=1, and to the accuracy of MLSMR
             when no effect was captured (more than eight columns) or the capturing sweep ran out of iterations,
             which the previous scope refused; should the recovery fail, the fit is that of the previous scope, bit
             for bit, with one final line in the trace;
  collapse   group() without individual() is the regression with one row per group, bit for bit, whatever its weights,
             effects, saved effects, groupvar() and tolerance; with the switch at 0 it is outside the limits (a control);
  budget     a weighted fit outside the reduced tier that leaves its sweep early publishes the iterations of both, spends
             no more than max_iter, and falls back as with early routing off when its MLSMR fails, throws or has no
             budget left (when it fails, without the rules for rows of small weight: with them the sweep that no
             MLSMR follows goes on a little longer);
  cache      a fit reads its own entry back and never one stored under the previous scope (or by the base module),
             nor the reverse;
  identity   with --base-module: the switch at 0 is the base bit for bit, and so is the default wherever the scope
             does not reach (plain fits, xhdfe-fast, strict-residual, explicit methods, slopes, group() with
             individual()).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

B_LIMIT, SE_LIMIT = 1e-8, 1e-7
THREADS = int(os.environ.get("TEST_THREADS", 2))  # of every fit; the batteries of each machine set it
SWITCH = "XHDFE_COMPARABLE_FULL_SCOPE"
# Weighted fits in the reduced tier (reduced_pcg_weights_contract.py).
SWEEPS = {"XHDFE_REDUCED_PCG_WEIGHTS": "0"}
ROWS = {"XHDFE_WEIGHTED_SWEEP_FINISH": "0"}  # and those of its sweeps, which read the rows of small weight
# Later changes with tests of their own (slow_sweep_retry_contract.py, savefe_tier_effects_contract.py,
# reduced_pcg_null_loops_contract.py and fused_passes_contract.py): they stay out of the comparison with the base module.
LATER = {"XHDFE_SLOW_SWEEP_RETRY": "0", "XHDFE_SAVEFE_PROJECTION_FIRST": "0", "XHDFE_REDUCED_PCG_JOINT_NULL": "0",
         "XHDFE_REDUCED_PCG_FIXED_LOOPS": "0", "XHDFE_REDUCED_PCG_JOINT_BLOCKS": "0", "XHDFE_REDUCED_PCG_NARROW": "0", "XHDFE_FUSED_PASSES": "0", **SWEEPS, **ROWS}
ARRAYS = ("coef_", "covariance_", "residuals_", "groupvar_", "sample_index_")
SCALARS = ("num_iterations_", "abs_residual_rel_", "df_resid_", "nobs_", "num_singletons_", "converged_",
           "precision_certified_", "reduced_pcg_status_", "reduced_pcg_reason_", "reduced_pcg_cache_hit_",
           "auto_routing_retry_eligible_", "auto_routing_retry_status_", "auto_routing_retry_iterations_",
           "auto_routing_retry_primary_iterations_")
# firms, workers per firm, rows per worker, movers per link, size of the drift, seed
PANELS = {"unweighted": (300, 10, 8, 12, 300.0, 437), "saved": (300, 10, 6, 3, 100.0, 896),
          "weighted": (500, 5, 8, 5, 30.0, 275), "groups": (300, 10, 8, 5, 300.0, 648),
          "recovery": (150, 4, 6, 1, 100.0, 4)}


def load(path):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def panel(name):
    firms, per_firm, rows, movers, size, seed = PANELS[name]
    rng = np.random.default_rng(seed)
    workers = firms * per_firm
    n = workers * rows
    worker = np.repeat(np.arange(workers), rows)
    firm = np.repeat(np.arange(firms), per_firm)[worker]
    block = per_firm * rows
    moved = np.arange(firms)[:, None] * block + np.sort(np.argsort(rng.random((firms, block)), 1)[:, :movers], 1)
    firm[moved.ravel()] = np.repeat((np.arange(firms) + 1) % firms, movers)

    def drift():  # a random walk closed on the ring
        walk = np.cumsum(rng.normal(size=firms))
        walk -= np.linspace(walk[0], walk[-1], firms)
        return (size * (walk - walk.mean()) / walk.std())[firm]

    x = rng.normal(size=(n, 2))
    x[:, 0] += drift()
    x[:, 1] += drift() + rng.normal(size=workers)[worker]
    z = rng.normal(size=(n, 2))
    endogenous = 0.7 * z[:, 0] + 0.4 * z[:, 1] + rng.normal(size=n) + drift()
    z[:, 0] += drift()
    extra = [rng.integers(0, 10, n) for _ in range(9)]
    y = (x @ [0.5, -0.25] + 0.3 * endogenous + drift() + rng.normal(size=workers)[worker] + rng.normal(size=n) +
         sum(0.1 * e for e in extra))
    return dict(y=y, x=x, endogenous=endogenous, z=z, fes=[worker, firm] + extra,
                aw=np.exp(0.8 * rng.normal(size=n)), fw=rng.integers(1, 5, n).astype(float),
                wide=np.random.default_rng(seed + 1000).normal(size=(n, 9)))


# name: effects, weights ("", "aw", "fw"), instruments (0, 1 or 2), saved effects, groupvar, tolerance
def combination(effects=2, weights="", instruments=0, saved=False, groupvar=False, tol=1e-8, **more):
    return dict(effects=effects, weights=weights, instruments=instruments, saved=saved, groupvar=groupvar, tol=tol,
                more=more)


C = combination
ACCURACY = {
    "unweighted": {"plain": C(), "plain3": C(3), "gv": C(groupvar=True), "iv": C(instruments=1),
                   "iv+gv": C(instruments=1, groupvar=True), "iv2": C(instruments=2), "k5": C(5), "k6": C(6), "k8": C(8),
                   "k6+gv": C(6, groupvar=True), "iv+k4": C(4, instruments=1), "iv+k6": C(6, instruments=1),
                   "gv 5e-9": C(groupvar=True, tol=5e-9), "iv 1e-9": C(instruments=1, tol=1e-9)},
    "saved": {"saved": C(saved=True), "saved+gv": C(saved=True, groupvar=True),
              "saved+iv": C(saved=True, instruments=1), "saved+iv+gv": C(saved=True, instruments=1, groupvar=True),
              "saved+iv+k4": C(4, saved=True, instruments=1), "saved+k6": C(6, saved=True)},
    "weighted": {"aw": C(weights="aw"), "aw+k4": C(4, "aw"), "aw+k6": C(6, "aw"), "aw+iv": C(2, "aw", 2),
                 "aw+iv+k4": C(4, "aw", 1), "fw+k4": C(4, "fw"), "aw 5e-9": C(weights="aw", tol=5e-9),
                 "saved+aw+k4": C(4, "aw", saved=True), "saved+aw+iv": C(2, "aw", 2, saved=True)},
    "groups": {"gv": C(groupvar=True), "aw+gv": C(weights="aw", groupvar=True), "fw+gv": C(weights="fw", groupvar=True),
               "aw+iv+gv": C(2, "aw", 1, groupvar=True), "k4+gv": C(4, groupvar=True)}}
# Sweeps alone stop short of these tolerances on this panel, even with twice the iterations of the absorption.
# With nine more regressors no effect is captured; "cut" ends the capturing sweep before it converges.
RECOVERY = {"iv": C(instruments=1, saved=True, fe_tolerance=1e-6), "aw+iv": C(2, "aw", 2, saved=True, fe_tolerance=1e-6),
            "aw+k4": C(4, "aw", saved=True, fe_tolerance=1e-9), "k6": C(6, saved=True, fe_tolerance=1e-12),
            "wide+iv": C(instruments=2, saved=True, fe_tolerance=1e-6, wide=True),
            "wide+aw+k4": C(4, "aw", saved=True, fe_tolerance=1e-9, wide=True),
            "cut+iv": C(instruments=1, saved=True, fe_tolerance=1e-6, max_iter=60)}
# Outside a limit by a factor of two or more under the previous scope.
REPRODUCERS = {"unweighted": ("iv", "iv+gv", "k6", "k8", "iv+k6"), "saved": ("saved+iv", "saved+iv+gv"),
               "weighted": ("aw+k4", "aw+iv"), "groups": ("gv", "aw+gv")}


def design(data, spec):
    if spec["instruments"] == 1:  # just identified, no exogenous regressor: too few columns for the selector
        x, z = data["endogenous"].reshape(-1, 1), data["z"][:, :1]
    elif spec["instruments"] == 2:
        x, z = np.column_stack([data["x"], data["endogenous"]]), data["z"]
    else:
        x, z = data["x"], None
    if spec["more"].get("wide"):
        x = np.column_stack([data["wide"], x])
    weights = data[spec["weights"]] if spec["weights"] else None
    return np.asfortranarray(x), None if z is None else np.asfortranarray(z), weights


def reference(y, x, z, fes, weights):
    """b, (X'X)^-1 (2SLS: of the projected X) and the residual sum of squares, without the module."""
    n = y.size
    w = np.ones(n) if weights is None else weights
    first, groups = fes[0], int(fes[0].max()) + 1
    mass = np.bincount(first, w, groups)
    offsets = np.cumsum([0] + [int(f.max()) + 1 for f in fes[1:]])
    others = [f + o for f, o in zip(fes[1:], offsets)]
    levels = int(offsets[-1])
    schur, cross = np.zeros((levels, levels)), np.zeros((groups, levels))
    for a in others:
        cross += np.bincount(first * levels + a, w, groups * levels).reshape(groups, levels)
        for b in others:
            schur += np.bincount(a * levels + b, w, levels * levels).reshape(levels, levels)
    schur -= cross.T @ (cross / mass[:, None])
    values, vectors = np.linalg.eigh(schur)
    keep = values > values[-1] * 1e-12
    inverse = (vectors[:, keep] / values[keep]) @ vectors[:, keep].T
    m = np.column_stack([y, x] + ([] if z is None else [z]))

    def within(a):
        return a - (np.column_stack([np.bincount(first, w * c, groups) for c in a.T]) / mass[:, None])[first]

    for _ in range(4):
        m = within(m)
        moments = sum(np.column_stack([np.bincount(a, w * c, levels) for c in m.T]) for a in others)
        effects = inverse @ moments
        m = m - sum(effects[a] for a in others)
    m = within(m) * np.sqrt(w)[:, None]
    k = x.shape[1]
    yt, xt = m[:, 0], m[:, 1:1 + k]
    fitted = xt
    if z is not None:
        zt = np.column_stack([xt[:, :k - 1], m[:, 1 + k:]])
        fitted = zt @ np.linalg.solve(zt.T @ zt, zt.T @ xt)
    b = np.linalg.solve(fitted.T @ xt, fitted.T @ yt)
    e = yt - xt @ b
    return b, np.linalg.inv(fitted.T @ fitted), e @ e


def fit(module, data, spec, fes=None, threads=THREADS, max_iter=100000):
    x, z, weights = design(data, spec)
    fes = fes or data["fes"][:spec["effects"]]
    more = dict(spec["more"])
    slopes = more.pop("slopes", None)
    group = more.pop("group", None)
    alone = more.pop("alone", None)
    more.pop("wide", None)
    reg = module.HdfeRegressor(**{**dict(se_type="unadjusted", tol=spec["tol"], max_iter=max_iter, num_threads=threads,
                                         retain_fes=spec["saved"], fe_tolerance=1e-3,
                                         groupvar=True if spec["groupvar"] else None), **more})
    arguments = dict(fes=[np.ascontiguousarray(f, dtype=np.int32) for f in fes], weights=weights,
                     fweights=spec["weights"] == "fw")
    if z is not None:
        arguments.update(instruments=z, endogenous_idx=[x.shape[1] - 1])
    if alone:  # group() without individual(): each row three times, the first of each group in the order of the rows
        copies = np.concatenate([np.arange(data["y"].size)] * 3)
        x, y = np.asfortranarray(x[copies]), np.ascontiguousarray(data["y"][copies])
        arguments.update(fes=[f[copies] for f in arguments["fes"]], group=copies.astype(np.int64),
                         weights=None if weights is None else weights[copies])
    if slopes:
        arguments["slopes"] = [(1, data["x"][:, 0], True)]
        x = np.asfortranarray(data["x"][:, 1:])
    if group:  # three rows per outcome: the firm as an effect of the team, the worker as its member
        rows = data["y"].size // 3 * 3
        team = np.repeat(np.arange(rows // 3), 3)
        first = team * 3
        x = np.asfortranarray(x[:rows][first])
        arguments = dict(fes=[np.ascontiguousarray(data["fes"][1][:rows][first], dtype=np.int32),
                              np.ascontiguousarray(data["fes"][0][:rows], dtype=np.int32)], group=team.astype(np.int64),
                         individual=data["fes"][0][:rows].astype(np.int64), aggregation="mean")
        reg.fit(data["y"][:rows][first], x, **arguments)
    else:
        reg.fit(y if alone else data["y"], x, **arguments)
    return reg


def record(reg):
    out = {}
    for name in SCALARS:
        v = getattr(reg, name, None)
        out[name] = v if v is None or isinstance(v, str) else float(v) if isinstance(v, float) else int(v)
    out["method"] = str(reg.absorption_method_used).split(".")[-1]
    arrays = {}
    for name in ARRAYS:
        v = getattr(reg, name, None)
        if v is not None and np.size(v):
            arrays[name] = np.asarray(v).copy()
    for j, v in enumerate(getattr(reg, "fe_effects_", None) or []):
        arrays[f"effect{j}"] = np.asarray(v).copy()
    return out, arrays


def deviation(reg, y, x, z, fes, weights):
    b, inverse, rss = reference(y, x, z, fes, weights)
    k = b.size
    got, cov = np.asarray(reg.coef_)[:k], np.asarray(reg.covariance_)[:k, :k]
    se = np.sqrt(np.diag(inverse) * rss / reg.df_resid_)
    return (float(np.max(np.abs(got - b) / np.maximum(1.0, np.abs(b)))),
            float(np.max(np.abs(np.sqrt(np.diag(cov)) / se - 1.0))))


def components(a, b):
    """Connected components of the bipartite graph of two effects, by label propagation."""
    label = np.arange(int(a.max()) + 1)
    while True:
        other = np.full(int(b.max()) + 1, label.size)
        np.minimum.at(other, b, label[a])
        new = label.copy()
        np.minimum.at(new, a, other[b])
        if np.array_equal(new, label):
            return label[a]
        label = new


def child(args):
    module = load(args.module)
    data = panel(args.panel)
    records, arrays = {}, {}

    def keep(name, reg, **more):
        records[name], a = record(reg)
        records[name].update(more)
        arrays.update({f"{name}|{k}": v for k, v in a.items()})

    if args.child == "accuracy":
        for name, spec in ACCURACY[args.panel].items():
            x, z, weights = design(data, spec)
            reg = fit(module, data, spec)
            db, ds = deviation(reg, data["y"], x, z, data["fes"][:spec["effects"]], weights)
            keep(name, reg, db=db, ds=ds)
    elif args.child == "effects":
        worker, firm, extra = data["fes"][0], data["fes"][1], data["fes"][2:]
        for effects in (7, 10, 13):
            fes = [worker, firm] + extra
            fes = (fes[:4] + [extra[0], worker // 7, np.zeros_like(worker)] + fes[4:])[:effects]
            for weights, instruments in (("", 0), ("", 1), ("aw", 0)):
                spec = C(effects, weights, instruments)
                x, z, w = design(data, spec)
                for threads in sorted({1, 2, 4, 8, THREADS}):
                    reg = fit(module, data, spec, fes=fes, threads=threads)
                    db, ds = deviation(reg, data["y"], x, z, fes, w)
                    keep(f"k{effects} {weights or 'unweighted'} iv{instruments} t{threads}", reg, db=db, ds=ds)
    elif args.child == "groupvar":
        same = components(data["fes"][0], data["fes"][1])
        for name, spec in (("k2", C()), ("k4", C(4)), ("aw", C(weights="aw")), ("iv", C(instruments=1)),
                           ("saved", C(saved=True))):
            keep(name, fit(module, data, spec))
            reg = fit(module, data, dict(spec, groupvar=True))
            labels, rows = np.asarray(reg.groupvar_), np.asarray(reg.sample_index_)
            wanted = same[rows] if rows.size == labels.size else same
            pairs = np.unique(np.column_stack([labels, wanted]), axis=0)
            keep(name + "+gv", reg, groups=int(np.unique(labels).size), components=int(np.unique(wanted).size),
                 pairs=int(len(pairs)))
    elif args.child == "recovery":
        for name, spec in RECOVERY.items():
            if args.combination and name not in args.combination.split(","):
                continue
            x, z, weights = design(data, spec)
            try:
                reg = fit(module, data, spec)
            except RuntimeError as error:
                records[name] = dict(error=str(error)[:200])
                continue
            db, ds = deviation(reg, data["y"], x, z, data["fes"][:spec["effects"]], weights)
            left = data["y"] - x @ np.asarray(reg.coef_)[:x.shape[1]] - sum(map(np.asarray, reg.fe_effects_))
            keep(name, reg, db=db, ds=ds, fe_iterations=int(reg.fe_recovery_iterations_),
                 gap=float(np.ptp(left - np.asarray(reg.residuals_)) / np.ptp(data["y"])))
    elif args.child == "collapse":
        for name, spec in COLLAPSE.items():
            if args.combination and name not in args.combination.split(","):
                continue
            for alone in (False, True):
                reg = fit(module, data, dict(spec, more=dict(spec["more"], alone=alone)))
                x, z, weights = design(data, spec)
                more = {}
                if not spec["more"]:  # the standard errors of the reference are the unadjusted ones
                    more = dict(zip(("db", "ds"), deviation(reg, data["y"], x, z, data["fes"][:spec["effects"]], weights)))
                keep(f"{name} alone" if alone else name, reg, **more)
    elif args.child == "budget":
        spec = C(4, "aw")
        full = fit(module, data, spec)
        keep("full", full)
        try:
            keep("short", fit(module, data, spec, max_iter=args.max_iter) if args.max_iter else full)
        except RuntimeError as error:  # max_iter too small for either solver
            records["short"] = dict(error=str(error)[:60])
    elif args.child == "cache":
        keep(args.combination, fit(module, data, CACHED[args.combination]))
    elif args.child == "identity":
        for name, spec in IDENTITY[args.panel].items():
            try:
                keep(name, fit(module, data, spec))
            except RuntimeError as error:  # the same refusal in both
                records[name] = dict(error=str(error)[:200])
    Path(args.output).write_text(json.dumps(records))
    np.savez(args.arrays, **arrays)


CACHED = {"plain": C(), "gv": C(groupvar=True), "iv": C(instruments=1), "k6": C(6), "aw+k4": C(4, "aw"),
          "iv 1e-9": C(instruments=1, tol=1e-9)}
OUTSIDE = {}  # the fits that the scope does not reach
for _name, _more in (("fast", dict(tolerance_mode="xhdfe-fast")), ("strict", dict(tolerance_mode="strict-residual")),
                     ("mlsmr", dict(absorption_method="mlsmr")), ("gauss-seidel", dict(absorption_method="gauss-seidel"))):
    OUTSIDE.update({f"{_name} plain": C(**_more), f"{_name} iv": C(instruments=2, **_more),
                    f"{_name} gv": C(groupvar=True, **_more), f"{_name} k6": C(6, **_more),
                    f"{_name} aw": C(4, "aw", **_more)})
OUTSIDE.update({"plain": C(), "k3": C(3), "k4": C(4), "saved": C(saved=True), "loose": C(tol=1e-6),
                "robust": C(se_type="robust"), "slopes": C(slopes=True), "group": C(group=True),
                "alone fast": C(alone=True, tolerance_mode="xhdfe-fast"), "alone strict": C(alone=True, tolerance_mode=
                "strict-residual"), "alone gauss-seidel": C(alone=True, absorption_method="gauss-seidel"),
                "alone mlsmr": C(alone=True, absorption_method="mlsmr")})
COLLAPSE = {"k2": C(), "k3": C(3), "k4": C(4), "k6": C(6), "gv": C(groupvar=True), "aw": C(weights="aw"), "fw": C(weights="fw"),
            "aw+k4": C(4, "aw"), "fw+k6": C(6, "fw"), "1e-9": C(tol=1e-9), "robust": C(se_type="robust"),
            "saved": C(saved=True), "saved+k6": C(6, saved=True), "saved+aw": C(weights="aw", saved=True),
            "saved+aw+k4": C(4, "aw", saved=True)}
IDENTITY = {name: {**{f"scope {k}": v for k, v in ACCURACY[name].items()},
                   "scope alone": C(alone=True), "scope alone aw+k4": C(4, "aw", alone=True),
                   "scope alone saved": C(saved=True, alone=True), **OUTSIDE}
            for name in ("unweighted", "groups")}


def run(root, label, kind, module, name, env=None, **more):
    output, arrays = root / f"{label}.json", root / f"{label}.npz"
    environment = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    environment.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_ABSORPTION_CACHE_MODE": "off", "XHDFE_FE_STRUCTURE_MODE": "off",
                        "XHDFE_MOBILITY_MODE": "off", "OMP_WAIT_POLICY": "passive", "OPENBLAS_NUM_THREADS": "1",
                        "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1", **(env or {})})
    command = [sys.executable, "-B", "-I", str(Path(__file__).resolve()), "--child", kind, "--module", str(module),
               "--panel", name, "--output", str(output), "--arrays", str(arrays)]
    for key, value in more.items():
        command += [f"--{key.replace('_', '-')}", str(value)]
    done = subprocess.run(command, env=environment, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{label}: child failed ({done.returncode}): {done.stderr[-1500:]}")
    (root / f"{label}.err").write_text(done.stderr)
    with np.load(arrays) as stored:
        return json.loads(output.read_text()), {k: stored[k].copy() for k in stored.files}


def differences(a, b, name, ignore=()):
    """What differs between two (records, arrays) of one combination."""
    (ra, xa), (rb, xb) = a, b
    out = [k for k in ra[name] if k not in ignore and ra[name][k] != rb[name].get(k)]
    keys = lambda x: {k.split("|", 1)[1] for k in x if k.split("|", 1)[0] == name}  # noqa: E731
    if keys(xa) != keys(xb):
        out.append("arrays")
    return out + [k for k in sorted(keys(xa) & keys(xb)) if xa[f"{name}|{k}"].tobytes() != xb[f"{name}|{k}"].tobytes()]


def parent(args):
    failures, off = [], {SWITCH: "0", **ROWS}
    wanted = (args.only.split(",") if args.only else
              ["accuracy", "effects", "groupvar", "recovery", "collapse", "budget", "cache", "identity"])

    def check(good, message):
        if not good:
            failures.append(message)
            print("FAIL", message, flush=True)

    with tempfile.TemporaryDirectory(prefix="full_scope_") as tmp, ThreadPoolExecutor(args.jobs) as pool:
        root = Path(tmp)
        jobs = {}

        def start(key, *a, **k):
            jobs[key] = pool.submit(run, root, "_".join(map(str, key)).replace(" ", "").replace("+", "-"), *a, **k)

        if "accuracy" in wanted:
            for name in ACCURACY:
                start(("accuracy", name, "on"), "accuracy", args.module, name)
                start(("accuracy", name, "off"), "accuracy", args.module, name, off)
            for name in ("weighted", "groups"):
                start(("accuracy", name, "sweeps"), "accuracy", args.module, name, SWEEPS)
        if "effects" in wanted:
            start(("effects",), "effects", args.module, "unweighted")
        if "groupvar" in wanted:
            start(("groupvar", "default"), "groupvar", args.module, "groups")
            start(("groupvar", "selector"), "groupvar", args.module, "groups",  # the selector on so small a panel
                  {"XHDFE_AUTO_MLSMR_MIN_ROWS": "1", "XHDFE_AUTO_MLSMR_MIN_LEVELS": "1", **SWEEPS})
        if "recovery" in wanted:
            # The previous scope with the passes before XHDFE_FUSED_PASSES. On this panel its map recovery of aw+iv stops, or
            # reaches max_iter, by the last digits of its input: weights multiplied by 3, 5, 7 or 11 already made it refuse.
            earlier = {"XHDFE_FUSED_PASSES": "0", **ROWS}
            fails = {"XHDFE_TEST_FULL_SCOPE_RECOVERY_FAIL": "1", "XHDFE_REDUCED_PCG_TRACE": "1", **earlier}
            start(("recovery", "on"), "recovery", args.module, "recovery")
            start(("recovery", "audit"), "recovery", args.module, "recovery", {"XHDFE_CERTIFY": "1"})
            start(("recovery", "fails"), "recovery", args.module, "recovery", fails, combination="iv,aw+iv,wide+iv,cut+iv")
            start(("recovery", "off"), "recovery", args.module, "recovery", {**off, **earlier},
                  combination="iv,aw+iv,wide+iv,cut+iv")
            start(("recovery", "sweeps"), "recovery", args.module, "recovery", LATER, combination="aw+k4,k6,wide+aw+k4")
        if "collapse" in wanted:
            for name in ("unweighted", "weighted", "groups"):
                start(("collapse", name, "on"), "collapse", args.module, name)
            for name in ("unweighted", "groups"):  # thousands of sweeps each
                # not the saved effects: with some compilers (gcc 11 with AVX-512) those sweeps end within the limits
                start(("collapse", name, "off"), "collapse", args.module, name, off, combination="aw,aw+k4")
        if "budget" in wanted:
            no_early, fail = {"XHDFE_AUTO_EARLY_ROUTING": "0"}, {"XHDFE_TEST_AUTO_ROUTING_RETRY_FAIL": "1"}
            start(("budget", "early"), "budget", args.module, "weighted", SWEEPS)
            start(("budget", "late"), "budget", args.module, "weighted", {**no_early, **SWEEPS})
            start(("budget", "early_failed"), "budget", args.module, "weighted", {**fail, **SWEEPS, **ROWS})
            start(("budget", "early_thrown"), "budget", args.module, "weighted",
                  {"XHDFE_TEST_AUTO_ROUTING_RETRY_THROW": "1", **SWEEPS, **ROWS})
            start(("budget", "late_failed"), "budget", args.module, "weighted", {**fail, **no_early, **SWEEPS, **ROWS})
        if "identity" in wanted and args.base_module:
            for name in IDENTITY:
                for arm, module, env in (("base", args.base_module, None), ("off", args.module, {**off, **LATER}),
                                         ("on", args.module, LATER)):
                    start(("identity", name, arm), "identity", module, name, env)
        done = {key: job.result() for key, job in jobs.items()}

        if "accuracy" in wanted:
            inside = []
            for name in ACCURACY:
                on, control = done["accuracy", name, "on"][0], done["accuracy", name, "off"][0]
                sweeps = done["accuracy", name, "sweeps"][0] if ("accuracy", name, "sweeps") in done else {}
                for case, r in [*on.items(), *((f"{case}, tier off", r) for case, r in sweeps.items())]:
                    check(r["db"] <= B_LIMIT and r["ds"] <= SE_LIMIT and r["precision_certified_"],
                          f"accuracy {name}/{case}: b {r['db']:.1e}, SE {r['ds']:.1e} ({r['method']})")
                outside = [c for c, r in control.items() if r["db"] > B_LIMIT or r["ds"] > SE_LIMIT]
                inside += [f"{name}/{case} (b {control[case]['db']:.1e}, SE {control[case]['ds']:.1e})"
                           for case in REPRODUCERS[name] if case not in outside]
                print(f"accuracy {name}: {len(on)} fits, worst b {max(r['db'] for r in on.values()):.1e} SE "
                      f"{max(r['ds'] for r in on.values()):.1e}; previous scope {len(outside)} outside, worst b "
                      f"{max(r['db'] for r in control.values()):.1e} SE {max(r['ds'] for r in control.values()):.1e}",
                      flush=True)
            # Without the controls the designs would prove nothing. Which sweep of the previous scope ends outside the
            # limits depends on the last digits of the build (24dec2026: gcc 16 leaves two of the eleven within).
            reproducers = sum(len(v) for v in REPRODUCERS.values())
            check(4 * len(inside) <= reproducers, f"control: {len(inside)} of {reproducers} reproducers within the limits "
                                                  f"under the previous scope: {', '.join(inside)}")
            print(f"accuracy controls: {reproducers - len(inside)} of {reproducers} outside the limits under the previous "
                  f"scope; within: {', '.join(inside) or 'none'}", flush=True)
        if "effects" in wanted:
            r, x = done["effects",]
            for case, v in r.items():
                check(v["db"] <= B_LIMIT and v["ds"] <= SE_LIMIT, f"effects {case}: b {v['db']:.1e}, SE {v['ds']:.1e}")
                if v["method"] == "reduced_pcg":
                    first = case.rsplit(" ", 1)[0] + " t1"
                    check(x[f"{case}|coef_"].tobytes() == x[f"{first}|coef_"].tobytes() and
                          x[f"{case}|covariance_"].tobytes() == x[f"{first}|covariance_"].tobytes(),
                          f"effects {case}: the number of threads changes the bits")
            print(f"effects: {len(r)} fits, worst b {max(v['db'] for v in r.values()):.1e} SE "
                  f"{max(v['ds'] for v in r.values()):.1e}, methods {sorted({v['method'] for v in r.values()})}", flush=True)
        if "groupvar" in wanted:
            for arm in ("default", "selector"):
                r, x = done["groupvar", arm]
                for case in [c for c in r if not c.endswith("+gv")]:
                    with_groups = case + "+gv"
                    same = all(x[f"{case}|{k}"].tobytes() == x[f"{with_groups}|{k}"].tobytes()
                               for k in ("coef_", "covariance_", "residuals_"))
                    route = ("method", "num_iterations_", "auto_routing_retry_status_")
                    check(same and all(r[case][k] == r[with_groups][k] for k in route),
                          f"groupvar {arm} {case}: groupvar() changes the fit")
                    g = r[with_groups]
                    check(g["groups"] == g["components"] == g["pairs"], f"groupvar {arm} {case}: groups {g}")
            chosen = [r["aw+gv"][k] for k in ("method", "auto_routing_retry_status_")]
            check(chosen == ["mlsmr", 0], f"groupvar: the selector did not choose MLSMR for the weighted fit: {chosen}")
            print(f"groupvar: 2 x {len(r) // 2} pairs", flush=True)
        if "recovery" in wanted:
            on, audit, fails, previous, sweeps = (done["recovery", a] for a in ("on", "audit", "fails", "off", "sweeps"))
            check(set(on[0]) == set(RECOVERY) and not any("error" in r for r in on[0].values()), f"recovery: refused {on[0]}")
            check("recovery did not converge" in previous[0]["cut+iv"].get("error", ""),
                  "recovery cut+iv: the previous scope does not refuse the fit, so the case proves nothing")
            for case, r in on[0].items():
                check(r["db"] <= B_LIMIT and r["ds"] <= SE_LIMIT and r["gap"] <= 1e-10 and r["fe_iterations"] <= 200,
                      f"recovery {case}: b {r['db']:.1e}, SE {r['ds']:.1e}, y left by {r['gap']:.1e}, "
                      f"{r['fe_iterations']} iterations")
                # The audited fit computes the certificate's residual in another function: with gcc its last bit may move.
                rel, certified = r["abs_residual_rel_"], audit[0][case]["abs_residual_rel_"]
                check(not differences(on, audit, case, ("abs_residual_rel_",)) and abs(rel - certified) <= 1e-12 * rel,
                      f"recovery {case}: XHDFE_CERTIFY=1 changes the fit: {differences(on, audit, case)}")
            for case, r in sweeps[0].items():  # without the later changes the sweeps spend their iterations before MLSMR
                check(r["fe_iterations"] > max(1000, 2 * r["num_iterations_"]) and r["gap"] <= 1e-10,
                      f"recovery {case}: {r['fe_iterations']} iterations by sweeps, y left by {r['gap']:.1e}")
            for case in fails[0]:
                check(fails[0][case] == previous[0][case] if "error" in previous[0][case]
                      else not differences(fails, previous, case),
                      f"recovery {case}: a failed recovery is not the previous scope: {fails[0][case]}")
                check("error" in previous[0][case] or bool(differences(on, previous, case)),
                      f"recovery {case}: the scope changes nothing")
            lines = [q for q in (root / "recovery_fails.err").read_text().splitlines() if "reduced_pcg event=final" in q]
            check(len(lines) == len(fails[0]), f"recovery: {len(lines)} final trace lines for {len(fails[0])} fits: {lines}")
            print(f"recovery: {len(on[0])} fits, worst b {max(r['db'] for r in on[0].values()):.1e} SE "
                  f"{max(r['ds'] for r in on[0].values()):.1e}, y left by {max(r['gap'] for r in on[0].values()):.1e}", flush=True)
        if "collapse" in wanted:
            worst = [0.0, 0.0]
            control = {f"{name}/{case}": r for name in ("unweighted", "groups")
                       for case, r in done["collapse", name, "off"][0].items() if case.endswith(" alone")}
            inside = [f"{case} (b {r['db']:.1e}, SE {r['ds']:.1e})" for case, r in control.items()
                      if r["db"] <= B_LIMIT and r["ds"] <= SE_LIMIT]
            check(4 * len(inside) <= len(control), f"control collapse: {len(inside)} of {len(control)} within the limits "
                                                   f"under the previous scope: {', '.join(inside)}")  # see accuracy
            for name in ("unweighted", "weighted", "groups"):
                on = done["collapse", name, "on"]
                for case in COLLAPSE:
                    one = f"{case} alone"
                    # The same names for both, to compare them; sample_index_ is the row of the first copy, the same.
                    plain = ({"fit": on[0][case]}, {k.replace(f"{case}|", "fit|"): v for k, v in on[1].items()
                                                    if k.startswith(f"{case}|")})
                    collapsed = ({"fit": on[0][one]}, {k.replace(f"{one}|", "fit|"): v for k, v in on[1].items()
                                                       if k.startswith(f"{one}|")})
                    check(not differences(plain, collapsed, "fit"),
                          f"collapse {name}/{case}: not the regression with one row per group: {differences(plain, collapsed, 'fit')}")
                    r = on[0][one]
                    if "db" in r:
                        worst = [max(worst[0], r["db"]), max(worst[1], r["ds"])]
                        check(r["db"] <= B_LIMIT and r["ds"] <= SE_LIMIT,
                              f"collapse {name}/{case}: b {r['db']:.1e}, SE {r['ds']:.1e} ({r['method']})")
            print(f"collapse: {3 * len(COLLAPSE)} pairs, worst b {worst[0]:.1e} SE {worst[1]:.1e}; previous scope worst b "
                  f"{max(r['db'] for r in control.values()):.1e} SE {max(r['ds'] for r in control.values()):.1e}", flush=True)
        if "budget" in wanted:
            early, late = done["budget", "early"], done["budget", "late"]
            e, l = early[0]["full"], late[0]["full"]
            check(e["auto_routing_retry_status_"] == 4 and l["auto_routing_retry_status_"] == 2,
                  f"budget: status {e['auto_routing_retry_status_']} and {l['auto_routing_retry_status_']}, not 4 and 2")
            for r in (e, l):
                check(r["num_iterations_"] == r["auto_routing_retry_primary_iterations_"] + r["auto_routing_retry_iterations_"],
                      f"budget: {r['num_iterations_']} iterations published")
            check(all(early[1][f"full|{k}"].tobytes() == late[1][f"full|{k}"].tobytes()
                      for k in ("coef_", "covariance_", "residuals_")), "budget: leaving early changes the MLSMR result")
            check(not differences(done["budget", "early_failed"], done["budget", "late_failed"], "full"),
                  "budget: a failed MLSMR does not fall back to the fit with early routing off")
            failed, thrown = done["budget", "early_failed"], done["budget", "early_thrown"]
            spent = [r[0]["full"]["num_iterations_"] - r[0]["full"]["auto_routing_retry_iterations_"] for r in (failed, thrown)]
            wrong = differences(failed, thrown, "full", ignore=("num_iterations_", "auto_routing_retry_iterations_"))
            check(not wrong and spent[0] == spent[1],
                  f"budget: an MLSMR that throws is not a failed MLSMR: {wrong}, sweeps {spent}")
            # A budget that ends with the sweep's checkpoint, and one that leaves MLSMR too few iterations.
            for cut in (e["auto_routing_retry_primary_iterations_"], e["num_iterations_"] - 2):
                a = run(root, f"cut{cut}", "budget", args.module, "weighted", SWEEPS, max_iter=cut)
                b = run(root, f"cut{cut}_late", "budget", args.module, "weighted", {**no_early, **SWEEPS}, max_iter=cut)
                check(a[0]["short"].get("num_iterations_", 0) <= cut and not differences(a, b, "short"),
                      f"budget: max_iter {cut}: {differences(a, b, 'short')}")
            print(f"budget: {e['auto_routing_retry_primary_iterations_']} + {e['auto_routing_retry_iterations_']} "
                  f"iterations, {l['auto_routing_retry_primary_iterations_']} + {l['auto_routing_retry_iterations_']} "
                  "with early routing off", flush=True)
        if "cache" in wanted:
            writers = [("on", args.module, {}), ("off", args.module, off)]
            if args.base_module:
                writers.append(("base", args.base_module, {}))

            def cached(case):
                panel_name = "weighted" if "aw" in case else "unweighted"

                def go(label, module, env, **more):
                    return run(root, f"cache_{case}_{label}".replace(" ", "").replace("+", "-"), "cache", module,
                               panel_name, {**env, **more}, combination=case)

                out = []
                fresh = {arm: go(f"fresh_{arm}", module, env) for arm, module, env in writers}
                for arm, module, env in writers:
                    path = str(root / f"{case}_{arm}.cache".replace(" ", ""))
                    go(f"write_{arm}", module, env, XHDFE_ABSORPTION_CACHE=path, XHDFE_ABSORPTION_CACHE_MODE="write")
                    if not Path(path).exists():
                        out.append(f"cache {case}: {arm} wrote nothing")
                        continue
                    for reader, reader_module, reader_env in writers:
                        # A switch in the environment is in the key. So is, for the plain fit too, the switch of the
                        # slow sweeps (slow_sweep_retry_contract.py), which an earlier base module does not have.
                        shared = reader == arm
                        got = go(f"{arm}_by_{reader}", reader_module, reader_env, XHDFE_ABSORPTION_CACHE=path,
                                 XHDFE_ABSORPTION_CACHE_MODE="read")
                        r = got[0][case]
                        hit = bool(r["reduced_pcg_cache_hit_"]) or r["reduced_pcg_reason_"] == "cache"
                        wrong = differences(got, fresh[arm if shared else reader], case, ignore=(
                            "reduced_pcg_cache_hit_", "reduced_pcg_status_", "reduced_pcg_reason_"))
                        if hit != shared or wrong:
                            out.append(f"cache {case}: {arm}'s entry read by {reader}: hit {hit} (want {shared}), {wrong}")
                return out

            for messages in pool.map(cached, CACHED):
                for message in messages:
                    check(False, message)
            print(f"cache: {len(CACHED)} fits, writers {[w[0] for w in writers]}", flush=True)
        if "identity" in wanted:
            if not args.base_module:
                print("NOT_RUN identity: no --base-module", flush=True)
            else:
                count = 0
                for name in IDENTITY:
                    base, previous, on = (done["identity", name, arm] for arm in ("base", "off", "on"))
                    for case in base[0]:
                        count += 1
                        check(not differences(base, previous, case),
                              f"identity {name}/{case}: the switch at 0 is not the base: {differences(base, previous, case)}")
                        if not case.startswith("scope "):
                            check(not differences(base, on, case),
                                  f"identity {name}/{case}: changed outside the scope: {differences(base, on, case)}")
                print(f"identity: {count} fits", flush=True)
    print("COMPARABLE_FULL_SCOPE_PASS" if not failures else f"COMPARABLE_FULL_SCOPE_FAIL {len(failures)}", flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--base-module", type=Path)
    parser.add_argument("--only")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--child")
    parser.add_argument("--panel", default="unweighted")
    parser.add_argument("--combination")
    parser.add_argument("--max-iter", type=int, default=0)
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

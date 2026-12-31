#!/usr/bin/env python3
"""Sweeps that stop below the retry's trigger after hundreds of iterations (23dec2026, docs/LICOES_RAPIDO_244_20261223.md).

A sweep of a reghdfe-comparable fit was replaced by MLSMR only when its relative residual ended above 1e-11. A sweep that
needs hundreds of iterations decays slowly, and its error is then many times its residual: on small weakly connected
graphs, mostly with saved effects, coefficients and standard errors were published outside the limits of the contract
(1e-8 and 1e-7) with a residual between 1e-13 and 1e-11. XHDFE_SLOW_SWEEP_RETRY, on by default, replaces a sweep of more
than 200 iterations whatever its residual; 0 restores the trigger alone.

    python3 -I tests/slow_sweep_retry_contract.py --module <py_hdfe_v11...so> [--base-module <the module before>] \
        [--only accuracy,random,...] [--jobs 3]

Synthetic data only. The reference is a dense solution made without the module (comparable_full_scope_contract.py), here
with the cluster sandwich.

Parts:
  accuracy   seven designs found among 2200 random ones: within the limits, by MLSMR or the reduced tier; before the rule
             they are outside (a control: without it the designs would prove nothing). Where a sweep stops depends on the
             last digits of the build: one that ends above the older trigger was replaced before the rule too, and at
             most two of the seven may be so (24dec2026: 6113 with gcc 16);
  random     240 fresh random designs with saved effects or weights: none outside the limits, and no refusal that the
             switch at 0 does not make;
  saved      y = xb + effects + residuals to 1e-10 of the range of y;
  fallback   an MLSMR that fails or throws leaves the sweep: the fit is the one before the rule under the same failure,
             bit for bit, except where MLSMR finishes the saved effects (b and SE to 1e-9); max_iter is never exceeded,
             and refuses no fit that the switch at 0 finishes;
  threads    1, 2, 4 and 8 threads (and TEST_THREADS): the same method and iterations, b to 1e-11;
  cache      a replaced fit reads its own entry back and never one of the switch at 0 (nor the reverse);
  identity   with --base-module: the switch at 0 is the base bit for bit, and so are by default xhdfe-fast, strict-residual,
             explicit methods, a tolerance above 1e-8 and the fits without a slow sweep, except those whose saved effects
             MLSMR now finishes (b and SE to 1e-9).

Without weights the reduced tier now serves the fits with saved effects before any sweep (savefe_tier_effects_contract.py).
XHDFE_SAVEFE_PROJECTION_FIRST=0 brings their sweeps back; "before the rule" is with both switches at 0. Weighted fits leave
fewer slow sweeps since 24dec2026: the tier serves them too (reduced_pcg_weights_contract.py), and the others have rules of
their own for rows of small weight (weights_far_apart_contract.py). Every fit here runs with XHDFE_REDUCED_PCG_WEIGHTS and
XHDFE_WEIGHTED_SWEEP_FINISH at 0.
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

HERE = Path(__file__).resolve().parent
SWITCH, FIRST = "XHDFE_SLOW_SWEEP_RETRY", "XHDFE_SAVEFE_PROJECTION_FIRST"
FAIL = "XHDFE_TEST_AUTO_ROUTING_RETRY_FAIL"
THROW = "XHDFE_TEST_AUTO_ROUTING_RETRY_THROW"
LIMIT_B, LIMIT_SE = 1e-8, 1e-7
THREADS = int(os.environ.get("TEST_THREADS", 0))  # of every fit, if set; the batteries of each machine set it
TEAMS = sorted({1, 2, 4, 8, THREADS or 1})


def load(path, name="py_hdfe_v11"):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def panel(rng):
    """Small designs: a ring of firms with few movers, a sparse graph, a tiny one, a dense one or a path."""
    kind = rng.choice(["ring", "sparse", "tiny", "dense", "path"], p=[.4, .2, .15, .1, .15])
    if kind == "ring":
        f, per, r, m = int(rng.integers(20, 200)), int(rng.integers(2, 8)), int(rng.integers(3, 8)), int(rng.integers(1, 6))
        w = np.repeat(np.arange(f * per), r)
        firm = np.repeat(np.arange(f), per)[w]
        block = per * r
        m = min(m, block)
        movers = np.arange(f)[:, None] * block + np.sort(np.argsort(rng.random((f, block)), 1)[:, :m], 1)
        firm[movers.ravel()] = np.repeat((np.arange(f) + 1) % f, m)
    elif kind == "path":
        n = int(rng.integers(60, 1500))
        firm = np.concatenate([np.arange(n), np.arange(1, n + 1)])
        w = np.concatenate([np.arange(n), np.arange(n)])
        f = n + 1
    elif kind == "sparse":
        n = int(rng.integers(200, 6000))
        f = max(3, n // int(rng.integers(3, 12)))
        w = rng.integers(0, max(2, n // int(rng.integers(2, 5))), n)
        firm = np.minimum((rng.pareto(1.2, n) * f / 20).astype(int), f - 1)
    elif kind == "tiny":
        n = int(rng.integers(20, 120))
        w, firm, f = rng.integers(0, n // 5 + 2, n), rng.integers(0, n // 10 + 2, n), n // 10 + 2
    else:
        n = int(rng.integers(500, 6000))
        w, firm, f = rng.integers(0, 50, n), rng.integers(0, 30, n), 30
    n = w.size
    size = float(rng.choice([1, 30, 300, 1e4]))

    def drift():
        c = np.cumsum(rng.normal(size=f))
        c -= np.linspace(c[0], c[-1], f)
        s = c.std() or 1.0
        return (size * (c - c.mean()) / s)[firm]
    x = rng.normal(size=(n, 3))
    x[:, 0] += drift()
    x[:, 1] += drift()
    if rng.random() < .1:
        x[:, 2] = x[:, 0] - 2 * x[:, 1]
    elif rng.random() < .1:
        x[:, 2] = firm * 1.0
    z = rng.normal(size=(n, 2))
    e = .7 * z[:, 0] + .4 * z[:, 1] + rng.normal(size=n) + drift()
    z[:, 0] += drift()
    more = [rng.integers(0, int(rng.integers(2, 12)), n) for _ in range(4)] + [firm // 3, w.copy()]
    y = x @ [.5, -.25, .1] + .3 * e + drift() + rng.normal(size=w.max() + 1)[w] + rng.normal(size=n)
    scale = float(rng.choice([1, 1, 1, 1e-6, 1e6]))
    return str(kind), y * scale, x, e, z, [w, firm] + more


def case(seed):
    """The random fit of one seed: data and options."""
    rng = np.random.default_rng(seed)
    kind, y, x, e, z, fes = panel(rng)
    n = y.size
    k = int(rng.choice([1, 2, 3, 4, 5, 6, 7], p=[.05, .4, .15, .15, .05, .15, .05]))
    fes = fes[:k]
    if rng.random() < .3:
        fes = [fes[i] for i in rng.permutation(k)]
    iv = int(rng.choice([0, 1, 2], p=[.4, .3, .3]))
    exogenous = int(rng.integers(0 if iv else 1, 4))
    columns = np.column_stack([x[:, :exogenous], e]) if iv else x[:, :exogenous]
    weights = str(rng.choice(["", "aw", "fw", "wide", "zeros"], p=[.4, .3, .1, .1, .1]))
    # every kind is drawn, so that the options below do not depend on the one chosen
    drawn = {"": None, "aw": np.exp(.8 * rng.normal(size=n)), "fw": rng.integers(1, 5, n) * 1.0,
             "wide": 10.0 ** rng.uniform(-4, 4, n), "zeros": np.where(rng.random(n) < .1, 0.0, np.exp(rng.normal(size=n)))}
    options = dict(tol=float(rng.choice([1e-8, 5e-9, 1e-9, 1e-10, 1e-12], p=[.6, .1, .1, .1, .1])),
                   max_iter=int(rng.choice([20000, 20000, 20000, 40, 400])), num_threads=int(rng.choice([1, 2, 4])),
                   retain_fes=bool(rng.random() < .4), groupvar=True if k >= 2 and rng.random() < .25 else None)
    if rng.random() < .3:
        options["fe_tolerance"] = float(rng.choice([1e-3, 1e-8]))
    options["se_type"] = str(rng.choice(["unadjusted", "robust", "cluster"]))
    if THREADS:
        options["num_threads"] = THREADS
    return dict(seed=seed, kind=kind, y=y, x=np.asfortranarray(columns), fes=[np.ascontiguousarray(f, dtype=np.int32) for f in fes],
                w=drawn[weights], weights=weights, z=np.asfortranarray(z[:, :iv]) if iv else None, options=options)


def fit(module, c, **changes):
    options = {**c["options"], **changes}
    reg = module.HdfeRegressor(**options)
    more = {} if c["z"] is None else dict(instruments=c["z"], endogenous_idx=[c["x"].shape[1] - 1])
    if options["se_type"] == "cluster":
        more["clusters"] = [c["fes"][0]]
    reg.fit(c["y"], c["x"], fes=c["fes"], weights=c["w"], fweights=c["weights"] == "fw", **more)
    return reg


def exact(module, c):
    """The same model by MLSMR at 1e-13, itself held to the dense solution below."""
    return fit(module, c, tol=1e-13, max_iter=200000, num_threads=THREADS or 2, retain_fes=False, groupvar=None, absorption_method="mlsmr")


def dense(c, keep):
    """b and the standard errors, up to one factor, of the columns `keep`, without the module."""
    y, x, z, fes = c["y"], c["x"][:, keep], c["z"], c["fes"]
    n = y.size
    w = np.ones(n) if c["w"] is None else c["w"]
    if len(fes) == 1:
        fes = fes + [np.zeros(n, dtype=np.int64)]
    first, groups = np.unique(fes[0][w > 0], return_inverse=True)[1], 0
    use = w > 0
    y, x, w = y[use], x[use], w[use]
    z = None if z is None else z[use]
    groups, n = int(first.max()) + 1, y.size
    others, levels = [], 0
    for f in fes[1:]:
        g = np.unique(f[use], return_inverse=True)[1]
        others.append(g + levels)
        levels += int(g.max()) + 1
    if levels > 1500:
        return None
    mass = np.bincount(first, w, groups)
    schur, cross = np.zeros((levels, levels)), np.zeros((groups, levels))
    for a in others:
        cross += np.bincount(first * levels + a, w, groups * levels).reshape(groups, levels)
        for b in others:
            schur += np.bincount(a * levels + b, w, levels * levels).reshape(levels, levels)
    schur -= cross.T @ (cross / mass[:, None])
    values, vectors = np.linalg.eigh(schur)
    good = values > values[-1] * 1e-12
    inverse = (vectors[:, good] / values[good]) @ vectors[:, good].T
    m = np.column_stack([y, x] + ([] if z is None else [z]))

    def within(a):
        return a - (np.column_stack([np.bincount(first, w * v, groups) for v in a.T]) / mass[:, None])[first]

    for _ in range(5):
        m = within(m)
        moments = sum(np.column_stack([np.bincount(a, w * v, levels) for v in m.T]) for a in others)
        effects = inverse @ moments
        m = m - sum(effects[a] for a in others)
    m = within(m)
    k = x.shape[1]
    yt, xt = m[:, 0], m[:, 1:1 + k]
    fitted = xt
    if z is not None:
        zt = np.column_stack([xt[:, :k - 1], m[:, 1 + k:]])
        fitted = zt @ np.linalg.lstsq((zt * w[:, None]).T @ zt, (zt * w[:, None]).T @ xt, rcond=None)[0]
    bread = np.linalg.inv((fitted * w[:, None]).T @ fitted)
    b = bread @ ((fitted * w[:, None]).T @ yt)
    e = yt - xt @ b
    kind = c["options"]["se_type"]
    if kind == "unadjusted":
        return b, np.sqrt(np.diag(bread) * (w @ (e * e)))
    score = fitted * (w * e)[:, None]
    if kind == "robust":
        meat = (score / w[:, None]).T @ score if c["weights"] == "fw" else score.T @ score
    else:
        cluster = np.unique(c["fes"][0][use], return_inverse=True)[1]
        sums = np.column_stack([np.bincount(cluster, v) for v in score.T])
        meat = sums.T @ sums
    return b, np.sqrt(np.diag(bread @ meat @ bread))


def distance(a, b):
    """The larger of the two deviations of a fit from a reference, each over its limit; None if they are not comparable."""
    ba, bb, sa, sb = (np.asarray(v, float) for v in (a.coef_, b.coef_, a.stderr_, b.stderr_))
    if ba.shape != bb.shape:
        return None
    seen = sb > 0  # of the reference: a standard error that only the fit loses (nan or 0) is outside
    return float(np.max(np.r_[np.abs(ba - bb) / np.maximum(1, np.abs(bb)) / LIMIT_B, np.abs(sa[seen] / sb[seen] - 1) / LIMIT_SE], initial=0))


def held(reference, c):
    """How far the MLSMR reference is from the dense solution, over the limits (None where it is not computed)."""
    k = c["x"].shape[1]
    se = np.asarray(reference.stderr_)[:k]
    keep = se > 0
    if not keep.any() or (c["z"] is not None and not keep[-1]):
        return None
    out = dense(c, keep)
    if out is None:
        return None
    b, s = out
    r = se[keep] / s
    return max(float(np.max(np.abs(np.asarray(reference.coef_)[:k][keep] - b) / np.maximum(1, np.abs(b)))) / LIMIT_B,
               float(np.max(np.abs(r / r[0] - 1))) / LIMIT_SE)


def identity(reg, c):
    """max |y - xb - constant - effects - residuals| over the range of y."""
    if reg.num_singletons_ or not c["options"]["retain_fes"]:
        return None
    b = np.asarray(reg.coef_)[:c["x"].shape[1]]
    use = np.ones(c["y"].size, bool) if c["w"] is None else c["w"] > 0
    effects, residuals = sum(np.asarray(v) for v in reg.fe_effects_), np.asarray(reg.residuals_)
    if residuals.size != use.size:  # the rows of zero weight are not in the estimation sample
        if residuals.size != use.sum():
            return None
        y, x = c["y"][use], c["x"][use]
        effects = effects if effects.size == residuals.size else effects[use]
    else:
        y, x, effects, residuals = c["y"][use], c["x"][use], effects[use], residuals[use]
    return float(np.ptp(y - x @ b - effects - residuals) / np.ptp(c["y"]))


def bits(arrays):
    h = hashlib.sha256()
    for v in arrays:
        h.update(np.asarray(v).tobytes())
    return h.hexdigest()[:16]


FOUND = (121, 387, 1183, 3020, 6113, 6155, 7157)
FAST = dict(tolerance_mode="xhdfe-fast")


def random_case(seed):
    c = case(seed)
    if not c["weights"]:
        c["options"]["retain_fes"] = True  # without weights the reduced tier would answer
    c["options"]["max_iter"] = 20000
    return c


def child(args):
    module, job = load(args.module), json.loads(args.child)
    out = {}
    kind, seeds, changes = job["kind"], job["seeds"], job.get("changes", {})
    for seed in seeds:
        c = random_case(seed) if job.get("random") else case(seed)
        try:
            reg = fit(module, c, **changes)
        except RuntimeError as error:
            out[seed] = dict(refusal=str(error)[:160])
            continue
        r = dict(bits=bits((reg.coef_, reg.covariance_)), residuals=bits([reg.residuals_]),
                 effects=bits(getattr(reg, "fe_effects_", None) or []), iterations=int(reg.num_iterations_), status=int(reg.auto_routing_retry_status_),
                 recovery=int(reg.fe_recovery_iterations_),
                 method=str(reg.absorption_method_used).split(".")[-1], b=np.asarray(reg.coef_).tolist(),
                 se=np.asarray(reg.stderr_).tolist(),
                 rel=float(reg.abs_residual_rel_), identity=identity(reg, c) if c["options"]["retain_fes"] else None,
                 cache_hit=bool(reg.reduced_pcg_cache_hit_) or reg.reduced_pcg_reason_ == "cache",
                 saved=c["options"]["retain_fes"], what=f"{c['kind']} n={c['y'].size} k={len(c['fes'])} {c['weights'] or 'unweighted'}"
                 f"{' iv' if c['z'] is not None else ''}{' saved' if c['options']['retain_fes'] else ''}")
        if kind == "reference":
            small = c["y"].size <= 4000
            try:
                e = exact(module, c)
                r["distance"], r["held"] = distance(reg, e), held(e, c) if small else None
            except RuntimeError:  # out of reach at 1e-13: the dense solution alone
                e = reg
                r["distance"], r["held"] = held(reg, c) if small else None, None
            s = np.asarray(e.stderr_)
            r["perfect"] = bool(np.all(s <= 1e-9 * np.maximum(1e-300, np.abs(np.asarray(e.coef_)))))
        out[seed] = r
    Path(args.out).write_text(json.dumps(out))


def run(root, label, module, job, env=None):
    path = Path(root) / f"{label}.json"
    clean = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    clean.update({"OMP_WAIT_POLICY": "passive", "XHDFE_REDUCED_PCG_WEIGHTS": "0", "XHDFE_WEIGHTED_SWEEP_FINISH": "0",
                  **(env or {})})
    done = subprocess.run([sys.executable, "-B", "-I", __file__, "--module", str(module), "--child", json.dumps(job),
                           "--out", str(path)], capture_output=True, text=True, env=clean)
    if done.returncode:
        raise RuntimeError(f"{label}: {done.stderr[-1500:]}")
    return {int(k): v for k, v in json.loads(path.read_text()).items()}


def parent(args):
    failures, checks = [], 0

    def check(ok, text):
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(text)
            print("FAIL", text, flush=True)

    parts = args.only.split(",") if args.only else ["accuracy", "random", "saved", "fallback", "threads", "cache", "identity"]
    with tempfile.TemporaryDirectory(prefix="slow_sweep_") as root, ThreadPoolExecutor(args.jobs) as pool:
        def go(label, job, env=None, module=None):
            return pool.submit(run, root, label, module or args.module, job, env)
        off, before = {SWITCH: "0"}, {SWITCH: "0", FIRST: "0"}
        found = dict(kind="reference", seeds=FOUND)
        on, base = go("found_on", found), go("found_off", found, before)

        def key(r):  # what must be the same, bit for bit
            return [r.get(k) for k in ("refusal", "bits", "residuals", "effects", "iterations", "method")]

        def near(r, want):  # the effects of one of them were finished by another solver
            return r.get("saved") and "recovery" in want and r["recovery"] != want["recovery"] and all(
                abs(u - v) <= 1e-9 * max(floor, abs(v)) for k, floor in (("b", 1), ("se", 0)) for u, v in zip(r[k], want[k]))
        if "accuracy" in parts:
            sweeps, older = ("gauss_seidel", "symmetric_gauss_seidel"), []
            for seed in FOUND:
                a, b = on.result()[seed], base.result()[seed]
                check(a["held"] is not None and a["held"] < 0.05, f"accuracy {seed}: reference held at {a['held']}")
                check(a["distance"] <= 0.1, f"accuracy {seed} {a['what']}: {a['distance']:.2g} of the limits, {a['method']}")
                check(a["method"] not in sweeps, f"accuracy {seed}: {a['method']}")
                if b["method"] not in sweeps:
                    older.append(seed)
                    continue
                check(b["distance"] > 1 and b["iterations"] > 200, f"accuracy {seed}: the control is within the limits ({b['distance']:.2g})")
            check(len(older) <= 2, f"accuracy: the older trigger already replaced the sweeps of {older}")
            print(f"accuracy: from {max(base.result()[s]['distance'] for s in FOUND):.2g} to "
                  f"{max(on.result()[s]['distance'] for s in FOUND):.2g} times the limits; replaced before the rule too: "
                  f"{older or 'none'}", flush=True)
        if "random" in parts:
            blocks = [list(range(args.first + 30 * i, args.first + 30 * (i + 1))) for i in range(8)]
            jobs = [(go(f"r_on{i}", dict(kind="reference", seeds=b, random=1)),
                     go(f"r_off{i}", dict(kind="reference", seeds=b, random=1), off)) for i, b in enumerate(blocks)]
            A, B = {}, {}
            for a, b in jobs:
                A.update(a.result())
                B.update(b.result())
            slow = 0
            for seed in A:
                a, b = A[seed], B[seed]
                if "refusal" in a:
                    check("refusal" in b, f"random {seed}: refused by default only: {a['refusal']}")
                    continue
                if "refusal" in b or a["perfect"] or a["distance"] is None:
                    continue
                changed = (a["bits"], a["residuals"]) != (b["bits"], b["residuals"])
                slow += changed
                check(a["distance"] <= 1, f"random {seed} {a['what']}: {a['distance']:.2g} of the limits, {a['method']} "
                                          f"{a['iterations']} it, rel {a['rel']:.1e}; switch at 0: {b['distance']:.2g}")
                check(not changed or b["iterations"] > 200, f"random {seed}: changed without a slow sweep ({b['iterations']} it)")
            out = [s for s in B if "refusal" not in B[s] and not B[s]["perfect"] and (B[s]["distance"] or 0) > 1]
            print(f"random: {len(A)} fits, {slow} replaced; outside the limits with the switch at 0: {len(out)}", flush=True)
        if "saved" in parts:
            for seed in FOUND:
                a, b = on.result()[seed], base.result()[seed]
                if a["saved"]:
                    check(a["identity"] is not None and a["identity"] <= 1e-10,
                          f"saved {seed}: identity {a['identity']} against {b['identity']}")
            print("saved: y = xb + effects + residuals to",
                  f"{max(on.result()[s]['identity'] or 0 for s in FOUND):.1e} of the range of y", flush=True)
        if "fallback" in parts:
            plain = dict(kind="plain", seeds=FOUND)
            usual = go("plain_on", plain)
            for name in (FAIL, THROW):
                want = go(f"before_{name[-4:]}", plain, {**before, name: "1"})
                got = go(f"fall_{name[-4:]}", plain, {name: "1"}).result()
                for seed in FOUND:
                    wanted = (usual if usual.result()[seed]["method"] == "reduced_pcg" else want).result()[seed]
                    same = all(got[seed].get(k) == wanted[k] for k in ("bits", "residuals", "effects"))
                    check(same or near(got[seed], wanted), f"fallback {name[-5:]} {seed}: {got[seed]} != {wanted}")
            for limit in (210, 300, 450, 1000, 4000):
                job = dict(kind="plain", seeds=FOUND, changes=dict(max_iter=limit))
                a, b = go(f"budget_on{limit}", job).result(), go(f"budget_off{limit}", job, off).result()
                for seed in FOUND:
                    check("refusal" not in a[seed] or "refusal" in b[seed], f"fallback max_iter={limit} {seed}: {a[seed]}")
                    if "refusal" not in a[seed]:
                        weighted = "unweighted" not in a[seed]["what"]
                        check(not weighted or a[seed]["saved"] or a[seed]["iterations"] <= limit,
                              f"fallback max_iter={limit} {seed}: {a[seed]['iterations']} iterations")
            print("fallback: done", flush=True)
        if "threads" in parts:
            jobs = {t: go(f"t{t}", dict(kind="plain", seeds=FOUND, changes=dict(num_threads=t))) for t in TEAMS}
            for seed in FOUND:
                one = jobs[1].result()[seed]
                for t in TEAMS[1:]:
                    r = jobs[t].result()[seed]
                    check((r["method"], r["iterations"]) == (one["method"], one["iterations"]),
                          f"threads {t} {seed}: {r['method']} {r['iterations']} against {one['method']} {one['iterations']}")
                    d = max(abs(a - b) / max(1, abs(b)) for a, b in zip(r["b"], one["b"]))
                    check(d <= 1e-11, f"threads {t} {seed}: b differs by {d:.1e}")
            print("threads: done", flush=True)
        if "cache" in parts:
            arms = {"on": ({}, on.result()), "off": (before, base.result())}

            def cached(seed):
                out = []
                for writer, (env, _) in arms.items():
                    path = Path(root) / f"{seed}_{writer}.cache"
                    job = dict(kind="plain", seeds=[seed])
                    where = {"XHDFE_ABSORPTION_CACHE": str(path)}
                    run(root, f"c_{seed}_{writer}", args.module, job, {**env, **where, "XHDFE_ABSORPTION_CACHE_MODE": "write"})
                    if not path.exists():
                        out.append(f"cache {seed}: {writer} wrote nothing")
                        continue
                    for reader, (other, want) in arms.items():
                        got = run(root, f"c_{seed}_{writer}_{reader}", args.module, job,
                                  {**other, **where, "XHDFE_ABSORPTION_CACHE_MODE": "read"})[seed]
                        if key(got) != key(want[seed]) or got["cache_hit"] != (reader == writer):
                            out.append(f"cache {seed}: {writer}'s entry read by {reader}: hit {got.get('cache_hit')}, "
                                       f"{key(got)} against {key(want[seed])}")
                return out

            for messages in pool.map(cached, FOUND):
                check(not messages, "; ".join(messages))
            print("cache: done", flush=True)
        if "identity" in parts and args.base_module:
            seeds = list(FOUND) + list(range(args.first + 1000, args.first + 1060))
            # Later changes with switches and tests of their own (reduced_pcg_null_loops_contract.py and
            # fused_passes_contract.py).
            apart = {"XHDFE_REDUCED_PCG_JOINT_NULL": "0", "XHDFE_REDUCED_PCG_FIXED_LOOPS": "0",
                     "XHDFE_REDUCED_PCG_JOINT_BLOCKS": "0", "XHDFE_REDUCED_PCG_NARROW": "0", "XHDFE_FUSED_PASSES": "0", FIRST: "0"}
            for label, changes, env in (("switch at 0", {}, off), ("fast", FAST, {}), ("strict", dict(tolerance_mode="strict-residual"), {}),
                                        ("gauss-seidel", dict(absorption_method="gauss-seidel"), {}), ("tol 1e-7", dict(tol=1e-7), {})):
                job = dict(kind="plain", seeds=seeds, changes=changes)
                a, b = go(f"i_{label[:4]}", job, {**apart, **env}), go(f"b_{label[:4]}", job, {}, args.base_module)
                for seed in seeds:
                    x, y = a.result()[seed], b.result()[seed]
                    check(key(x) == key(y), f"identity {label} {seed}: {x} != {y}")
            a = go("i_def", dict(kind="plain", seeds=seeds), apart).result()
            b = go("b_def", dict(kind="plain", seeds=seeds), {}, args.base_module).result()
            same = 0
            for seed in seeds:
                x, y = a[seed], b[seed]
                if y.get("iterations", 0) <= 200:
                    same += 1
                    check(key(x) == key(y) or near(x, y), f"identity default {seed}: {x} != {y}")
            print(f"identity: {len(seeds)} fits by six routes, {same} without a slow sweep", flush=True)
        elif "identity" in parts:
            print("NOT_RUN identity: no --base-module", flush=True)
    print(f"{'FAIL' if failures else 'PASS'}: {checks - len(failures)} of {checks} checks")
    return 1 if failures else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--module", required=True)
    p.add_argument("--base-module")
    p.add_argument("--only")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--first", type=int, default=20000)
    p.add_argument("--child")
    p.add_argument("--out")
    args = p.parse_args()
    if args.child:
        child(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())

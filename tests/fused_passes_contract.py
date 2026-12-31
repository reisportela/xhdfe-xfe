#!/usr/bin/env python3
"""The passes over the rows after the absorption, fused and separate (24dec2026).

XHDFE_FUSED_PASSES=0 keeps the separate passes. With the switch on:
  1. a fit without weights and without instruments has the same bits (b, V, residuals, groups, saved effects);
  2. a weighted or IV fit agrees to rounding (b and the variance within 1e-11 of their scale), and what is refused
     without the fused passes is refused with them, with the same message;
  3. the thread count changes no bit.
Synthetic panels: 1 to 18 regressors, odd and even, omitted columns, one-way, two-way and no clusters, unsorted rows,
levels with more than 256 rows, frequency and analytic weights, and first stages that are plain, weak, redundant,
measured from a constant or not identified.
The switch is read once per process, so each setting runs in its own.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROUNDING = 1.0e-11


def load(path):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def panel(seed, n, workers, firms, shuffled=False):
    g = np.random.default_rng(seed)
    w = np.sort(g.integers(0, workers, n))
    f = (w * firms // workers + g.integers(0, 4, n) * g.integers(0, 2, n)) % firms
    t = g.integers(0, 9, n)
    order = g.permutation(n) if shuffled else np.arange(n)
    effects = g.normal(size=workers)[w] + g.normal(size=firms)[f] + 0.1 * t
    return g, [w[order].astype(np.int32), f[order].astype(np.int32), t[order].astype(np.int32)], effects[order]


def cases():
    """name, whether the fit has weights or instruments, and the arguments of the fit."""
    for k in (1, 2, 3, 5, 8, 9, 15, 16, 17, 18):
        g, fe, a = panel(100 + k, 9000, 900, 60, shuffled=k % 2 == 0)
        x = g.normal(size=(9000, k)) + 0.3 * a[:, None]
        if k >= 5:
            x[:, 3] = 2.0 * x[:, 0] - x[:, 1]  # an omitted column
        y = x @ np.linspace(1.0, -1.0, k) + a + g.normal(size=9000)
        aw, fw = np.exp(g.normal(size=9000)), g.integers(1, 5, 9000).astype(float)
        two = [fe[0], g.integers(0, 40, 9000).astype(np.int32)]
        yield f"k{k} cluster", False, dict(y=y, x=x, fe=fe[:2], cl=[fe[0]])
        yield f"k{k} firm cluster", False, dict(y=y, x=x, fe=fe, cl=[fe[1]])
        yield f"k{k} two-way", False, dict(y=y, x=x, fe=fe[:2], cl=two)
        yield f"k{k} robust", False, dict(y=y, x=x, fe=fe[:2], se="robust")
        yield f"k{k} unadjusted", False, dict(y=y, x=x, fe=fe[:2], se="unadjusted")
        yield f"k{k} saved effects", False, dict(y=y, x=x, fe=fe, cl=[fe[0]], sfe=True)
        yield f"k{k} aweight", True, dict(y=y, x=x, fe=fe, cl=[fe[0]], w=aw)
        yield f"k{k} aweight two-way", True, dict(y=y, x=x, fe=fe[:2], cl=two, w=aw)
        yield f"k{k} fweight", True, dict(y=y, x=x, fe=fe[:2], cl=[fe[1]], w=fw, freq=True)
    g, fe, a = panel(7, 60000, 40, 30, shuffled=True)  # levels of 1,500 rows
    x = g.normal(size=(60000, 3)) + 0.3 * a[:, None]
    y = x.sum(axis=1) + a + g.normal(size=60000)
    yield "long levels", False, dict(y=y, x=x, fe=fe, cl=[fe[0]])
    yield "long levels, aweight", True, dict(y=y, x=x, fe=fe, cl=[fe[0]], w=np.exp(g.normal(size=60000)))
    tiny = np.exp(g.normal(size=60000))
    tiny[:5] = 1.0e-300  # products of a residual and the root of its weight below the normal range
    yield "weights of 1e-300", True, dict(y=y, x=x, fe=fe[:2], cl=[fe[0]], w=tiny)

    for seed in range(3):
        n = 12000
        g, fe, a = panel(200 + seed, n, 1000, 80, shuffled=seed == 1)
        z = g.normal(size=(n, 3))
        x = g.normal(size=(n, 2)) + 0.2 * a[:, None]
        v = g.normal(size=n)
        e1 = z @ [0.8, 0.3, 0.1] + 0.5 * x[:, 0] + v + a
        e2 = z @ [-0.2, 0.7, 0.4] + g.normal(size=n)
        u = 0.5 * v + g.normal(size=n)
        aw, fw = np.exp(g.normal(size=n)), g.integers(1, 4, n).astype(float)
        one, both = np.column_stack([x, e1]), np.column_stack([x[:, 0], e1, x[:, 1], e2])
        y1, y2 = one.sum(axis=1) + a + u, both.sum(axis=1) + a + u
        base = dict(fe=fe[:2], cl=[fe[0]])
        yield f"iv {seed} overidentified", True, dict(y=y1, x=one, z=z, end=[2], **base)
        yield f"iv {seed} exactly identified", True, dict(y=y1, x=one, z=z[:, :1], end=[2], **base)
        yield f"iv {seed} two endogenous", True, dict(y=y2, x=both, z=z, end=[1, 3], **base)
        yield f"iv {seed} only endogenous", True, dict(y=y1, x=e1[:, None], z=z, end=[0], **base)
        yield f"iv {seed} aweight", True, dict(y=y1, x=one, z=z, end=[2], w=aw, **base)
        yield f"iv {seed} fweight", True, dict(y=y2, x=both, z=z, end=[1, 3], w=fw, freq=True, **base)
        yield f"iv {seed} robust, three effects", True, dict(y=y1, x=one, z=z, end=[2], fe=fe, se="robust")
        yield f"iv {seed} two-way clusters", True, dict(y=y1, x=one, z=z, end=[2], fe=fe[:2], cl=[fe[0], fe[2]])
        yield f"iv {seed} saved effects", True, dict(y=y1, x=one, z=z, end=[2], sfe=True, **base)
        yield f"iv {seed} groups", True, dict(y=y1, x=one, z=z, end=[2], gv=True, **base)
        yield f"iv {seed} no effects", True, dict(y=y1, x=one, z=z, end=[2], fe=[], cl=[fe[0]])
        yield f"iv {seed} omitted column", True, dict(y=y1, x=np.column_stack([x[:, 0], x, e1]), z=z, end=[3], **base)
        yield f"iv {seed} singletons", True, dict(y=y1, x=one, z=z, end=[2], cl=[fe[1]], fe=[np.where(np.arange(n) < 40, 5000 + np.arange(n), fe[0]).astype(np.int32), fe[1]])
        weak = np.column_stack([x, 1.0e-6 * z[:, 0] + v])
        yield f"iv {seed} weak", True, dict(y=weak.sum(axis=1) + a + u, x=weak, z=z[:, :1], end=[2], weak=True, **base)
        yield f"iv {seed} proportional instruments", True, dict(y=y1, x=one, z=np.column_stack([z, 2.0 * z[:, 0]]), end=[2], **base)
        near = np.column_stack([z[:, 0], z[:, 0] + 1.0e-5 * z[:, 1], z[:, 2]])
        yield f"iv {seed} nearly collinear instruments", True, dict(y=y1, x=one, z=near, end=[2], weak=True, **base)
        yield f"iv {seed} redundant instrument", True, dict(y=y1, x=one, z=np.column_stack([z, z[:, 0] + z[:, 1]]), end=[2], weak=True, **base)
        yield f"iv {seed} instrument among the regressors", True, dict(y=y1, x=one, z=x[:, :1], end=[2], **base)
        yield f"iv {seed} absorbed instrument", True, dict(y=y1, x=one, z=fe[0][:, None].astype(float), end=[2], **base)
        yield f"iv {seed} underidentified", True, dict(y=y2, x=both, z=z[:, :1], end=[1, 3], **base)


def worker(module, threads, output):
    m = load(module)
    arrays, facts = {}, {}
    for name, rounding, c in cases():
        h = m.HdfeRegressor(se_type=c.get("se", "cluster"), num_threads=threads, tolerance_mode="reghdfe-comparable",
                            retain_fes=c.get("sfe", False), groupvar=True if c.get("gv") else None)
        kw = {}
        if "cl" in c:
            kw["clusters"] = c["cl"]
        if "z" in c:
            kw.update(instruments=np.asfortranarray(c["z"]), endogenous_idx=c["end"])
        if c.get("freq"):
            kw["fweights"] = True
        fact = dict(rounding=rounding, weak=c.get("weak", False))
        try:
            h.fit(c["y"], np.asfortranarray(c["x"]), fes=c["fe"], weights=c.get("w"), **kw)
        except Exception as error:  # noqa: BLE001 - the message is compared
            facts[name] = dict(fact, error=str(error))
            continue
        facts[name] = dict(fact, iterations=int(h.num_iterations_), nobs=int(h.nobs_), df=float(h.df_resid_),
                           tier=int(h.reduced_pcg_status_), method=str(h.absorption_method_used))
        arrays[f"{name}|b"] = np.asarray(h.coef_).copy()
        arrays[f"{name}|V"] = np.asarray(h.covariance_).copy()
        arrays[f"{name}|e"] = np.asarray(h.residuals_).copy()
        if c.get("gv"):
            arrays[f"{name}|g"] = np.asarray(h.groupvar_).copy()
        for j, values in enumerate((getattr(h, "fe_effects_", None) or []) if c.get("sfe") else []):
            arrays[f"{name}|a{j}"] = np.asarray(values).copy()
    np.savez(output, **arrays)
    Path(output).with_suffix(".json").write_text(json.dumps(facts))


def run(module, threads, fused, folder):
    output = Path(folder) / f"fused{fused}_{threads}.npz"
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update(XHDFE_FUSED_PASSES=str(fused), XHDFE_ABSORPTION_CACHE_MODE="off", OMP_NUM_THREADS=str(threads))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--module", str(module), "--worker", str(output),
                    "--threads", str(threads)], check=True, env=env)
    with np.load(output) as data:
        return json.loads(output.with_suffix(".json").read_text()), {k: data[k] for k in data.files}


def scale_of(name, kind, arrays):
    if kind == "b":
        return np.maximum(1.0, np.abs(arrays[f"{name}|b"]))
    if kind == "V":
        d = np.sqrt(np.maximum(np.diag(arrays[f"{name}|V"]), 0.0))
        return np.maximum(np.outer(d, d), np.finfo(float).tiny)
    return max(1.0, float(np.max(np.abs(arrays[f"{name}|{kind}"]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("TEST_THREADS", 3)))
    args = parser.parse_args()
    if args.worker:
        worker(args.module, args.threads, args.worker)
        return 0
    checks, failures = 0, []

    def check(ok, message):
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(message)
            print("FAIL", message)

    with tempfile.TemporaryDirectory() as folder:
        before, old = run(args.module, args.threads, 0, folder)
        after, new = run(args.module, args.threads, 1, folder)
        worst = 0.0
        for name, a in before.items():
            b = after[name]
            check(a.get("error") == b.get("error"), f"{name}: '{a.get('error')}' became '{b.get('error')}'")
            if "error" in a or "error" in b:
                continue
            check(all(a[k] == b[k] for k in ("iterations", "nobs", "df", "tier", "method")), f"{name}: another route")
            for key in (k for k in old if k.split("|")[0] == name):
                kind = key.split("|")[1]
                if old[key].tobytes() == new[key].tobytes():
                    check(True, "")
                    continue
                check(a["rounding"], f"{key}: other bits")
                gap = float(np.max(np.abs(new[key] - old[key]) / scale_of(name, kind, old)))
                worst = max(worst, gap)
                check(gap <= ROUNDING, f"{key}: {gap:.1e} of its scale")
        for threads in sorted({1, 3, 8} - {args.threads}):
            facts, arrays = run(args.module, threads, 1, folder)
            for name in after:
                check(facts[name] == after[name], f"{name}: {threads} threads take another route")
            for key in new:
                check(arrays[key].tobytes() == new[key].tobytes(), f"{key}: {threads} threads change bits")
    refused = sum("error" in f for f in after.values())
    print(f"{len(after)} fits, {refused} refused; largest difference with weights or instruments {worst:.1e}")
    print(f"{checks} checks, {len(failures)} failures")
    print("FAIL" if failures else "PASS: fused passes contract")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

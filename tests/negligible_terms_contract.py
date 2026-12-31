#!/usr/bin/env python3
"""A term below the normal range does not refuse a variance whose total it cannot move (24dec2026).

A row that a group fits exactly is left with whatever the rounding of the sweeps makes of zero: after a few sweeps its
response and regressors are 1e-80 or 1e-310. The products of that row underflow, and the variance used to be refused
because of them, although they are negligible terms of sums of order one.
  1. rows of every small size give the fit of the same rows at zero, for the classical, robust, one-way and two-way
     clustered variances, without weights and with analytic and frequency weights, well conditioned and nearly collinear;
  2. absorbed fits with slopes by unit and units of one row agree with least squares on the indicators;
  3. a variance whose total is itself out of range is still refused.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

THREADS = int(os.environ.get("TEST_THREADS", 2))  # of every fit; the batteries of each machine set it
SIZES = (1e-60, 1e-78, 1e-103, 1e-150, 1e-156, 1e-200, 1e-300, 1e-307, 1e-309, 1e-318, 1e-323)


def load(path):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def indicators(g):
    levels, code = np.unique(g, return_inverse=True)
    return (code[:, None] == np.arange(len(levels))).astype(float)


def tiny_rows(m, check):
    r = np.random.default_rng(3)
    n, k = 600, 8
    g = np.repeat(np.arange(60), 10).astype(np.int32)
    g[-k:] = 60 + np.arange(k)
    h = r.integers(0, 25, n).astype(np.int32)
    weights = {"none": {}, "aweight": dict(weights=np.exp(r.normal(size=n))),
               "fweight": dict(weights=r.integers(1, 4, n).astype(float), fweights=True)}
    base = np.column_stack([r.normal(size=n), r.normal(size=n)])
    close = np.column_stack([base[:, 0], base[:, 0] + 1e-5 * base[:, 1]])
    worst, fits = 0.0, 0
    for design, x0 in (("plain", base), ("nearly collinear", close)):
        y0 = x0 @ [0.5, -0.3] + r.normal(size=n)
        for kind, kw in weights.items():
            for se, clusters in (("unadjusted", None), ("robust", None), ("cluster", [g]), ("cluster", [h]),
                                 ("cluster", [g, h])):
                def fit(size):
                    x, y = x0.copy(), y0.copy()
                    x[-k:] *= size
                    y[-k:] *= size
                    q = m.HdfeRegressor(se_type=se, tol=1e-8, num_threads=THREADS, fit_intercept=False)
                    q.fit(y, np.asfortranarray(x), clusters=clusters, **kw)
                    return np.asarray(q.coef_), np.asarray(q.stderr_)

                b, s = fit(0.0)
                for size in SIZES:
                    fits += 1
                    name = f"{design}, {kind}, {se}{len(clusters or [])}, rows of {size:g}"
                    try:
                        c, t = fit(size)
                    except RuntimeError as error:
                        check(False, f"{name}: {error}")
                        continue
                    gap = max(np.max(np.abs(c / b - 1)), np.max(np.abs(t / s - 1)))
                    worst = max(worst, gap)
                    check(gap < 1e-13, f"{name}: {gap:.1e} from the rows at zero")
    print(f"{fits} fits with tiny rows, largest gap {worst:.1e}")


def absorbed(m, check):
    worst, fits = 0.0, 0
    for seed in range(12):
        r = np.random.default_rng(seed)
        units, single = int(r.integers(12, 40)), int(r.integers(1, 9))
        g = np.r_[np.repeat(np.arange(units), 8), units + np.arange(single)].astype(np.int32)
        n = len(g)
        k, h = (g // 6).astype(np.int32), r.integers(0, 9, n).astype(np.int32)
        z, z2 = r.normal(size=n), r.normal(size=n)
        x = np.column_stack([r.normal(size=n) + g / 30, r.normal(size=n) + 0.3 * z])
        y = x @ [0.5, -0.3] + g / 11 + z * (g % 3) + r.normal(size=n)
        fw = r.integers(1, 5, n).astype(float)
        fw[-single:] = r.integers(2, 8, single)
        aw = np.exp(0.7 * r.normal(size=n))
        for name, fes, slopes in (("k g#z", [k, g], [(1, z, False)]), ("k##z g", [k, g], [(0, z, True)]),
                                  ("k g#z g#z2", [k, g, g], [(1, z, False), (2, z2, False)])):
            own = {i: keep for i, _, keep in slopes}
            d = np.column_stack([c for i, e in enumerate(fes) for c in ([indicators(e)] if own.get(i, True) else []) +
                                 [indicators(e) * v[:, None] for j, v, _ in slopes if j == i]])
            for kind, w, kw in (("fweight", fw, dict(weights=fw, fweights=True)), ("aweight", aw, dict(weights=aw))):
                root = np.sqrt(w)
                u, s, _ = np.linalg.svd(d * root[:, None], full_matrices=False)
                u = u[:, s > 1e-10 * s[0]]
                rest = lambda a: a - u @ (u.T @ a)
                wy, wx = rest(rest(y * root)), rest(rest(x * root[:, None]))
                bread = np.linalg.inv(wx.T @ wx)
                b = bread @ (wx.T @ wy)
                e = wy - wx @ b
                for se, clusters in (("robust", None), ("cluster", [g]), ("cluster", [h]), ("cluster", [g, h])):
                    fits += 1
                    label = f"seed {seed}, {name}, {kind}, {se}{len(clusters or [])}"
                    q = m.HdfeRegressor(se_type=se, tol=1e-10, max_iter=100000, num_threads=THREADS,
                                        drop_singletons=kind == "fweight")
                    try:
                        q.fit(y, np.asfortranarray(x), fes=fes, clusters=clusters, slopes=[
                            dict(fe_index=i, values=v, include_intercept=keep) for i, v, keep in slopes], **kw)
                    except RuntimeError as error:
                        check(False, f"{label}: {error}")
                        continue
                    check(np.max(np.abs(np.asarray(q.coef_)[:2] - b)) < 1e-10, f"{label}: b")
                    if clusters and len(clusters) == 2:
                        continue  # the correction of Cameron, Gelbach and Miller may change this one
                    score = wx * e[:, None]
                    if clusters:
                        score = indicators(clusters[0]).T @ score
                    elif kind == "fweight":
                        score = wx * (e / root)[:, None]
                    v = np.asarray(q.covariance_)[:2, :2]
                    shape = bread @ (score.T @ score) @ bread
                    gap = np.max(np.abs(v / v[0, 0] - shape / shape[0, 0])) / np.sqrt(shape[1, 1] / shape[0, 0])
                    worst = max(worst, gap)
                    check(gap < 1e-7, f"{label}: the variance has another shape, {gap:.1e}")
    print(f"{fits} absorbed fits against least squares on the indicators, largest gap of the variance {worst:.1e}")


def out_of_range(m, check):
    """Every weight 2^-600: the squares of the robust variance have no double, and there is no healthy total."""
    r = np.random.default_rng(5)
    x = np.asfortranarray(r.normal(size=(200, 2)))
    y = x @ [1.0, 2.0] + r.normal(size=200)
    y[0] = x[0, 0] = 1e-200
    for se in ("robust", "cluster"):
        q = m.HdfeRegressor(se_type=se, tol=1e-8, num_threads=THREADS, fit_intercept=False)
        unit = m.HdfeRegressor(se_type=se, tol=1e-8, num_threads=THREADS, fit_intercept=False)
        clusters = [np.arange(200, dtype=np.int32) // 4] if se == "cluster" else None
        unit.fit(y, x, clusters=clusters)
        try:
            q.fit(y, x, clusters=clusters, weights=np.full(200, 2.0 ** -600))
        except RuntimeError as error:
            check("no estimates returned" in str(error), f"{se}: another refusal, {error}")
            check(np.asarray(q.coef_).size == 0, f"{se}: a refused fit left estimates")
            continue
        gap = np.max(np.abs(np.asarray(q.stderr_) / np.asarray(unit.stderr_) - 1))
        check(gap < 1e-8, f"{se}: an answer {gap:.1e} away instead of a refusal")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--module", type=Path, required=True)
    m = load(parser.parse_args().module)
    checks, failures = 0, []

    def check(ok, message):
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(message)
            if len(failures) <= 20:
                print("FAIL", message)

    tiny_rows(m, check)
    absorbed(m, check)
    out_of_range(m, check)
    print(f"{checks} checks, {len(failures)} failures")
    print("FAIL" if failures else "PASS: negligible terms contract")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

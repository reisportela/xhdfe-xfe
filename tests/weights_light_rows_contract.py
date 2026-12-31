#!/usr/bin/env python3
"""Panels whose firms few workers link, with some of the rows lighter than the others by 2^20 to 2^28
(24dec2026, docs/LICOES_AUDITORIA_244_20261224.md).

The reduced tier solves such a fit in several passes, each on the residuals of the one before (Config::weighted_passes in
src/reduced_schur_pcg.hpp). A pass used to go on after its recurrence had nothing left but rounding: x grew to 8e15 along
the directions that the light rows alone tie down, the residuals of the regressors lost their digits there, and b came out
up to 0.05 away with every certificate met. On rings of firms, the attempt with the joint factor was thrown away at its
eighth step, and MLSMR took thousands of iterations or refused the fit.

    python3 -I tests/weights_light_rows_contract.py --module <py_hdfe_v11...so> [--seeds 100] [--jobs 4]

Synthetic data, against elimination with 80 digits on the numbers the fit receives. Parts:
  star   every firm is linked through firm 0 only, half of the rows are light;
  ring   one or two rows of each of 60 firms are in the next one, and a share of the rows, firms or workers is light.
Every fit is within the limits of the contract, 1e-8 in b and 1e-7 in the standard errors. In the star none is refused;
in the ring, at most one in fifty. The tier serves at least nine in ten.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, getcontext
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve()
THREADS = int(os.environ.get("TEST_THREADS", 2))  # of every fit; the batteries of each machine set it
PARTS = ("star", "ring")
POWERS = (20, 22, 24, 26, 28)
getcontext().prec = 80


def panel(part, seed):
    g = np.random.default_rng((seed, PARTS.index(part)))
    firms, per_firm, rows = (20, int(g.choice([4, 8])), int(g.choice([3, 6]))) if part == "star" else (60, 4, 3)
    workers = firms * per_firm
    worker, year = np.repeat(np.arange(workers), rows), np.tile(np.arange(rows), workers)
    firm = np.repeat(np.arange(firms), per_firm)[worker]
    if part == "star":
        firm[g.random(firm.size) < 0.05] = 0
    else:
        for f in range(firms):
            firm[f * per_firm * rows + g.choice(per_firm * rows, int(g.integers(1, 3)), replace=False)] = (f + 1) % firms
    n, k = firm.size, int(g.choice([1, 3, 5]))
    fes = [worker, firm, year, g.integers(0, int(g.choice([3, 12])), n)][: int(g.choice([3, 4]))]
    size = float(g.choice([1.0, 100.0, 10000.0]))
    drift = size * g.normal(size=firms)[firm]
    x = g.normal(size=(n, k)) + drift[:, None] * g.choice([0.0, 1.0], size=k) + g.normal(size=workers)[worker][:, None]
    y = x @ g.normal(size=k) + drift + size * g.normal(size=workers)[worker] + 0.1 * year + g.normal(size=n)
    kind = 0 if part == "star" else int(g.integers(3))
    share = 0.5 if part == "star" else float(g.choice([0.1, 0.3, 0.5]))
    light = [g.random(n) < share, (g.random(firms) < share)[firm], (g.random(workers) < share)[worker]][kind]
    w = 1.0 + g.random(n)
    w[light] /= 2.0 ** POWERS[seed % len(POWERS)]
    return y, np.asfortranarray(x), fes, w


def left_of(columns, fes, w):
    """The cross products of the columns after the effects: the first by segments, the others by pivoted elimination."""
    n, q = w.size, len(columns)
    mass, values = [Decimal(float(v)) for v in w], [[Decimal(float(v)) for v in c] for c in columns]
    first, others, m = np.unique(fes[0], return_inverse=True)[1], [], 0
    for ids in fes[1:]:
        others.append(np.unique(ids, return_inverse=True)[1] + m)
        m = int(others[-1].max()) + 1
    total = m + q
    a = [[Decimal(0)] * (i + 1) for i in range(total)]
    order = np.argsort(first, kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(first[order])) + 1):
        whole, sums = Decimal(0), {}
        for i in rows:
            whole += mass[i]
            terms = [(int(ids[i]), Decimal(1)) for ids in others] + [(m + j, values[j][i]) for j in range(q)]
            for p, u in terms:
                part = mass[i] * u
                sums[p] = sums.get(p, Decimal(0)) + part
                for r, v in terms:
                    if r <= p:
                        a[p][r] += part * v
        for p, u in sums.items():
            for r, v in sums.items():
                if r <= p:
                    a[p][r] -= u * v / whole
    level = [Decimal(0)] * m
    for ids in others:
        for i in range(n):
            level[int(ids[i])] += mass[i]
    left = set(range(m))
    while left:
        j = max(left, key=lambda i: a[i][i] / level[i])
        left.discard(j)
        pivot = a[j][j]
        if pivot <= level[j] * Decimal(10) ** -45:  # what is left of the effects is in the span of the others
            break
        line = {i: a[max(i, j)][min(i, j)] for i in [*left, *range(m, total)]}
        for p, u in line.items():
            if u:
                for r, v in line.items():
                    if r <= p and v:
                        a[p][r] -= u * v / pivot
    return [[a[m + max(i, j)][m + min(i, j)] for j in range(q)] for i in range(q)]


def exact(y, x, fes, w):
    """b, the unadjusted standard errors times the root of their degrees of freedom, and what is left of each regressor."""
    k = x.shape[1]
    gram = left_of([*x.T, y], fes, w)
    lines = [[*gram[i][:k], gram[i][k], *(Decimal(int(i == j)) for j in range(k))] for i in range(k)]
    for i in range(k):
        top = max(range(i, k), key=lambda r: abs(lines[r][i]))
        lines[i], lines[top] = lines[top], lines[i]
        lines[i] = [v / lines[i][i] for v in lines[i]]
        for r in range(k):
            if r != i:
                lines[r] = [v - lines[r][i] * u for v, u in zip(lines[r], lines[i])]
    b = [line[k] for line in lines]
    rss = gram[k][k] - sum(b[i] * gram[i][k] for i in range(k))
    se = [float((lines[i][k + 1 + i] * rss).sqrt()) for i in range(k)]
    own = [float(gram[i][i]) / float(np.sum(w * (x[:, i] - np.average(x[:, i], weights=w)) ** 2)) for i in range(k)]
    return np.array([float(v) for v in b]), np.array(se), min(own)


def child(args):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", args.module)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    records = {}
    for seed in range(args.first, args.last):
        y, x, fes, w = panel(args.child, seed)
        key = f"{args.child} seed {seed}, {y.size} rows, {x.shape[1]} regressors, {len(fes)} effects, 2^{POWERS[seed % len(POWERS)]}"
        b, se, own = exact(y, x, fes, w)
        if own < 1e-9:  # the regressor is in the span of the effects but for the light rows, and may be omitted
            continue
        reg = module.HdfeRegressor(se_type="unadjusted", tol=1e-8, max_iter=20000, num_threads=THREADS, drop_singletons=False)
        try:
            reg.fit(y, x, fes=[np.ascontiguousarray(f, dtype=np.int32) for f in fes], weights=w)
        except RuntimeError as error:
            records[key] = dict(refused=str(error)[:120])
            continue
        got = np.sqrt(np.diag(np.asarray(reg.covariance_)))[: b.size] * np.sqrt(reg.df_resid_)
        records[key] = dict(db=float(np.max(np.abs(np.asarray(reg.coef_)[: b.size] - b) / np.maximum(1.0, np.abs(b)))),
                            ds=float(np.max(np.abs(got / se - 1.0))), tier=int(reg.reduced_pcg_status_) == 1,
                            iterations=int(reg.num_iterations_))
    args.output.write_text(json.dumps(records))


def run(root, args, part, first, last):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_ABSORPTION_CACHE_MODE": "off", "OMP_WAIT_POLICY": "passive"})
    output = Path(root) / f"{part}_{first}.json"
    done = subprocess.run([sys.executable, "-B", "-I", str(HERE), "--module", str(args.module), "--child", part, "--first",
                           str(first), "--last", str(last), "--output", str(output)], env=env, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{part}: child failed: {done.stderr[-1500:]}")
    return json.loads(output.read_text())


def parent(args):
    failures = []
    with tempfile.TemporaryDirectory(prefix="weights_light_rows_") as root, ThreadPoolExecutor(args.jobs) as pool:
        step = max(1, args.seeds // 8)
        jobs = {part: [pool.submit(run, root, args, part, first, min(first + step, args.seeds))
                       for first in range(0, args.seeds, step)] for part in PARTS}
        for part in PARTS:
            records = {key: r for job in jobs[part] for key, r in job.result().items()}
            fits = {key: r for key, r in records.items() if "refused" not in r}
            refused = records.keys() - fits.keys()
            if len(refused) > (0 if part == "star" else len(records) // 50):
                failures += [f"{key}: refused, {records[key]['refused']}" for key in sorted(refused)]
            failures += [f"{key}: b {r['db']:.1e}, SE {r['ds']:.1e}, {r['iterations']} iterations, "
                         f"{'the tier' if r['tier'] else 'another route'}"
                         for key, r in fits.items() if not (r["db"] <= 1e-8 and r["ds"] <= 1e-7)]
            served = sum(r["tier"] for r in fits.values())
            if 10 * served < 9 * len(records):
                failures.append(f"{part}: {served} of {len(records)} fits by the reduced tier")
            print(f"{part}: {len(fits)} fits, {len(refused)} refusals, {served} by the reduced tier, worst b "
                  f"{max(r['db'] for r in fits.values()):.1e} SE {max(r['ds'] for r in fits.values()):.1e}, at most "
                  f"{max(r['iterations'] for r in fits.values())} iterations", flush=True)
    for message in failures:
        print("FAIL", message)
    print(f"WEIGHTS_LIGHT_ROWS_CONTRACT {'FAIL ' + str(len(failures)) if failures else 'PASS'}")
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--child", choices=PARTS)
    parser.add_argument("--first", type=int)
    parser.add_argument("--last", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    return child(args) if args.child else parent(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Four changes of the reduced-system tier (23 and 24dec2026; docs/LICOES_RAPIDO_244_20261223.md and
docs/LICOES_AUDITORIA_244_20261224.md).

XHDFE_REDUCED_PCG_JOINT_NULL, on by default: the verdict of the joint factor reads a column without its component along
the exact null directions of the reduced system. That component is rounding, but the ridge of the factor magnifies it,
and a column whose effects are much larger than its variation within them was refused, and the fit solved again by
MLSMR. XHDFE_REDUCED_PCG_FIXED_LOOPS, on by default in the builds that offer them (Apple arm64): the operator's loops
are compiled for each number of effects and of columns, and the columns go in groups of eight, the last one at its own
width. XHDFE_REDUCED_PCG_JOINT_BLOCKS, on by default: on long panels the joint factor assembles the columns of its short
effects, and factors its dense nodes, by blocks (tests/reduced_pcg_short_unit.cpp, tests/reduced_pcg_border_unit.cpp).
XHDFE_REDUCED_PCG_NARROW, on by default: the memory and the work that the tier may spend on the joint factor no longer
fall with the number of regressors; with one or two, a fit lost the factor on a graph where a wider one built it, and
was solved again by MLSMR. 0 restores each of them.

    python3 -I tests/reduced_pcg_null_loops_contract.py --module <py_hdfe_v11...so> \
        [--base-module <the module before the change>] [--only null,loops,...] [--jobs 3]

Synthetic data only, made in each child process. The exact reference and the comparison of two fits are those of
comparable_full_scope_contract.py, beside this file.

Parts:
  null      weakly connected panels whose regressors and outcome have effects 1 to 2e4 times their variation within
            them: within the limits of the contract against the exact solution, by the reduced tier; with the switch at 0
            at least one is refused (a control: without it the panels would prove nothing);
  loops     2 to 5 effects, 1 to 16 regressors, repeated cells, and one column that needs many more iterations than the
            others: with and without the loops the same bits with 1, 2, 4 or 8 columns, whose group keeps its width, and
            1e-11 with the others;
  blocks    360,000 rows whose fits build the factor, 3 to 5 effects, weights, saved effects, instruments: with and
            without the blocks the same route, at most one iteration apart, and 1e-11 in the results;
  narrow    30,000 rows whose firms share workers only with near ones, 1 to 3 regressors, 2 to 4 effects, weights, saved
            effects, instruments: by the tier in at most 12 iterations, within the limits of the contract against the
            exact solution; with the switch at 0 at least one leaves the tier (a control); without weights, and with up
            to three effects, 7 and 9 regressors keep their bits;
  threads   1, 2, 4, 8 and 10 threads (and TEST_THREADS): the same bits;
  cache     a fit reads its own entry back and never one of a switch at 0 (or of the base module), nor the reverse;
  identity  with --base-module: with the switches at 0 every fit is the base bit for bit, and by default so is what the
            tier does not solve (weights, xhdfe-fast, strict-residual, explicit methods).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

_spec = importlib.util.spec_from_file_location("full", Path(__file__).resolve().with_name("comparable_full_scope_contract.py"))
full = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(full)
C, TIER = full.combination, 8
THREADS = os.environ.get("TEST_THREADS", "4")  # of every fit; the batteries of each machine set it
TEAMS = sorted({"1", "2", "4", "8", "10", THREADS}, key=int)
NULL, LOOPS = {"XHDFE_REDUCED_PCG_JOINT_NULL": "0"}, {"XHDFE_REDUCED_PCG_FIXED_LOOPS": "0"}
BLOCKS, NARROW = {"XHDFE_REDUCED_PCG_JOINT_BLOCKS": "0"}, {"XHDFE_REDUCED_PCG_NARROW": "0"}
# Changes with tests of their own: slow_sweep_retry_contract.py, savefe_tier_effects_contract.py,
# fused_passes_contract.py, reduced_pcg_weights_contract.py and weighted_sweep_finish_contract.py.
SLOW = {"XHDFE_SLOW_SWEEP_RETRY": "0", "XHDFE_SAVEFE_PROJECTION_FIRST": "0", "XHDFE_FUSED_PASSES": "0",
        "XHDFE_REDUCED_PCG_WEIGHTS": "0", "XHDFE_WEIGHTED_SWEEP_FINISH": "0"}
SCALES = (1.0, 1e2, 1e3, 1e4, 2e4)  # beyond, a regressor is omitted as collinear with the effects (1e-9 of its variation)
# firms on a ring in `parts` separate rings, workers per firm, rows per worker, share of the rows in the next firm
WEAK = {"ring": (400, 1, 12, 6, 0.01), "rings": (600, 6, 8, 5, 0.02), "dense": (120, 1, 60, 8, 0.004)}
LONG = {"long": (3000, 1, 20, 6, 0.01)}  # enough cells and firms for the factor by blocks


def weak(name, scale):
    firms, parts, per_firm, rows, share = (WEAK | LONG)[name]
    rng = np.random.default_rng(2301 + firms)
    worker = np.repeat(np.arange(firms * per_firm), rows)
    n, home, block = worker.size, np.repeat(np.arange(firms), per_firm)[worker], firms // parts
    firm = np.where(rng.random(n) < share, home // block * block + (home % block + 1) % block, home)
    year = (np.tile(np.arange(rows), firms * per_firm) + rng.integers(0, 4, firms * per_firm)[worker]) % 10
    around = np.sin(2 * np.pi * (firm % block) / block + 1.0) + 0.3 * rng.normal(size=firms)[firm]
    x = np.column_stack([rng.normal(size=n) + scale * around, rng.normal(size=n) + scale * rng.normal(size=firms)[firm],
                         rng.normal(size=n) + scale * rng.normal(size=worker.max() + 1)[worker], rng.normal(size=n)])
    y = x @ [0.5, -0.25, 0.1, 1.0] + scale * around + rng.normal(size=10)[year] + rng.normal(size=n)
    return dict(y=y, x=x, endogenous=x[:, 0], z=x[:, 1:3], fes=[worker, firm, year], aw=np.exp(0.8 * rng.normal(size=n)),
                fw=rng.integers(1, 5, n).astype(float))


def crossed(repeated):
    """Five effects; with `repeated`, many rows share all of their levels and the geometry merges them into one cell."""
    rng = np.random.default_rng(77)
    n = 60_000
    rows = rng.integers(0, 12_000, n) if repeated else np.arange(n)
    levels = [(4_000, rows % 4_000), (300, None), (40, None), (12, None), (5, None)]
    fes = [codes if codes is not None else rng.integers(0, size, rows.max() + 1)[rows] for size, codes in levels]
    fes = [np.unique(f, return_inverse=True)[1] for f in fes]
    x = rng.normal(size=(n, 16)) + sum(rng.normal(size=f.max() + 1)[f] for f in fes)[:, None]
    y = x @ np.linspace(-1.0, 1.0, 16) + sum(rng.normal(size=f.max() + 1)[f] for f in fes) + rng.normal(size=n)
    return dict(y=y, x=x, fes=fes, endogenous=x[:, 0], z=x[:, 1:3], aw=np.exp(0.8 * rng.normal(size=n)),
                fw=rng.integers(1, 5, n).astype(float))


def slow():
    """One regressor varies slowly around the ring and needs many more iterations than the sixteen others."""
    data = weak("ring", 1.0)
    rng = np.random.default_rng(78)
    n = data["y"].size
    firms = data["fes"][1].max() + 1
    x = rng.normal(size=(n, 17))
    x[:, 0] = 0.01 * x[:, 0] + np.sin(2 * np.pi * data["fes"][1] / firms)
    return dict(data, x=x, y=x @ np.linspace(-1.0, 1.0, 17) + rng.normal(size=n), endogenous=x[:, 0], z=x[:, 1:3])


def long():
    """The weak ring with two more short effects and instruments of its own."""
    data = weak("long", 1.0)
    rng = np.random.default_rng(79)
    n = data["y"].size
    region, month, z = data["fes"][1] % 23, rng.integers(0, 12, n), rng.normal(size=(n, 2))
    return dict(data, y=data["y"] + 0.1 * region + rng.normal(size=12)[month], z=z,
                endogenous=z @ [0.7, 0.4] + data["y"] + rng.normal(size=n), fes=[*data["fes"], month, region * 2 + month % 2])


def neighbours():
    """2,000 firms, 3 workers for each, 5 rows per worker, a fifth of them in a firm up to ten places away."""
    rng = np.random.default_rng(14046)
    firms, workers, rows = 2000, 6000, 5
    worker, home = np.repeat(np.arange(workers), rows), np.repeat(rng.integers(0, firms, workers), rows)
    n = worker.size
    firm = np.where(rng.random(n) < 0.2, (home + rng.integers(-10, 11, n)) % firms, home)
    firm, year = np.unique(firm, return_inverse=True)[1], np.tile(np.arange(rows), workers)
    effect = rng.normal(size=workers)[worker] + rng.normal(size=firms)[firm] + 0.1 * year
    x, z = rng.normal(size=(n, 9)) + 0.3 * effect[:, None], rng.normal(size=(n, 2))
    return dict(y=x @ np.linspace(0.5, 1.0, 9) + effect + rng.normal(size=n), x=x, z=z,
                endogenous=z @ [0.7, 0.4] + effect + rng.normal(size=n), fes=[worker, firm, year, rng.integers(0, 12, n)],
                aw=np.exp(0.8 * rng.normal(size=n)), fw=rng.integers(1, 5, n).astype(float))


PANELS = {f"{name} {scale:g}": (lambda name=name, scale=scale: weak(name, scale)) for name in WEAK for scale in SCALES}
PANELS.update({"long": long, "crossed": lambda: crossed(False), "repeated": lambda: crossed(True), "slow": slow,
               "neighbours": neighbours})
WIDTHS = (1, 2, 3, 6, 7, 8, 9, 13, 15, 16)
GRID = {f"k{k} p{p}": C(k, columns=p) for k in (2, 3, 4, 5) for p in WIDTHS}
OUTSIDE = {"aw": C(3, "aw", columns=3), "fw": C(3, "fw", columns=3), "fast": C(3, columns=3, tolerance_mode="xhdfe-fast"),
           "strict": C(3, columns=3, tolerance_mode="strict-residual"), "gs": C(3, columns=3, absorption_method="gauss-seidel"),
           "mlsmr": C(3, columns=3, absorption_method="mlsmr"), "fast saved": C(3, saved=True, columns=3, tolerance_mode="xhdfe-fast")}
INSIDE = {"plain": C(3, columns=3), "saved": C(3, saved=True, columns=3), "iv": C(3, instruments=2, columns=3),
          "gv": C(3, groupvar=True, columns=3), "1e-9": C(3, tol=1e-9, columns=3)}
CASES = {"one": {"k3": C(3, columns=4)}, "grid": GRID, "wide": {f"k3 p{p}": C(3, columns=p) for p in (3, 7, 8, 9, 11, 12, 13, 16, 17)},
         "some": {k: GRID[k] for k in ("k2 p1", "k3 p2", "k3 p9", "k4 p8", "k5 p13")},
         "all": {**INSIDE, **OUTSIDE},
         "blocks": {**{f"k{k}": C(k, columns=3) for k in (3, 4, 5)}, **{k: v for k, v in INSIDE.items() if k != "plain"},
                    "aw": OUTSIDE["aw"], "k4 aw": C(4, "aw", columns=3)},
         "narrow": {f"k{k} p1 {w or 'plain'}": C(k, w, columns=1) for k in (2, 3, 4) for w in ("", "aw")},
         "narrow more": {**{f"k{k} p{p} {w or 'plain'}": C(k, w, columns=p) for k in (2, 3, 4) for p in (2, 3) for w in ("", "aw", "fw")},
                         "saved": C(3, saved=True, columns=1), "gv": C(3, groupvar=True, columns=1),
                         "iv": C(3, instruments=1, columns=1), "aw iv": C(2, "aw", 2, columns=1)},
         "wider": {f"k{k} p{p}": C(k, columns=p) for k in (2, 3) for p in (7, 9)}}


def child(args):
    module, records, arrays = full.load(args.module), {}, {}
    for where in args.panel.split(","):
        data = PANELS[where]()
        for name, spec in CASES[args.child].items():
            spec = dict(spec, more=dict(spec["more"]))
            part = dict(data, x=data["x"][:, :spec["more"].pop("columns")])
            for team in map(int, args.threads.split(",")):
                key = f"{where}/{name} t{team}"
                print(f"FIT {key}", file=sys.stderr, flush=True)
                try:
                    reg = full.fit(module, part, spec, threads=team)
                except RuntimeError as error:  # to be compared with the other arm's
                    records[key] = dict(error=str(error)[:200])
                    continue
                records[key], found = full.record(reg)
                if args.reference:
                    x, z, weights = full.design(part, spec)
                    db, ds = full.deviation(reg, part["y"], x, z, part["fes"][:spec["effects"]], weights)
                    records[key].update(db=db, ds=ds)
                arrays.update({f"{key}|{k}": v for k, v in found.items()})
    Path(args.output).write_text(json.dumps(records))
    np.savez(args.arrays, **arrays)


def run(root, label, module, panel, cases, env=None, threads=THREADS, reference=False):
    output, arrays = root / f"{label}.json", root / f"{label}.npz"
    environment = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    environment.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_ABSORPTION_CACHE_MODE": "off", "XHDFE_FE_STRUCTURE_MODE": "off",
                        "XHDFE_MOBILITY_MODE": "off", "OMP_WAIT_POLICY": "passive", "OPENBLAS_NUM_THREADS": "1",
                        "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1", "XHDFE_REDUCED_PCG_TRACE": "1", **(env or {})})
    command = [sys.executable, "-B", "-I", str(Path(__file__).resolve()), "--child", cases, "--module", str(module),
               "--panel", panel, "--threads", threads, "--output", str(output), "--arrays", str(arrays)]
    done = subprocess.run(command + (["--reference"] if reference else []), env=environment, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{label}: child failed ({done.returncode}): {done.stderr[-1500:]}")
    records = json.loads(output.read_text())
    for block in done.stderr.split("FIT ")[1:]:  # the trace of each fit
        r = records[block.split("\n", 1)[0]]
        r["factor"] = "event=joint_factor" in block
        r["null_columns"] = sum(int(v) for v in re.findall(r"event=joint_null columns=(\d+)", block))
    with np.load(arrays) as stored:
        return records, {k: stored[k].copy() for k in stored.files}


TRACE = ("factor", "null_columns")
LOOP_PANELS = (("crossed", "grid"), ("repeated", "grid"), ("slow", "wide"))


def gap(a, b, name):
    """The largest relative difference of b and of the standard errors of the regressors of two fits."""
    x, y = a[1][f"{name}|coef_"], b[1][f"{name}|coef_"]
    u, v = (np.sqrt(np.diag(np.atleast_2d(s[1][f"{name}|covariance_"]))) for s in (a, b))
    keep = v > 0
    return max(np.abs((x - y) / np.maximum(1.0, np.abs(y))).max(), np.abs(u[keep] / v[keep] - 1.0).max())


def parent(args):
    failures, wanted = [], args.only.split(",") if args.only else ("null", "loops", "blocks", "narrow", "threads", "cache", "identity")

    def check(good, message):
        if not good:
            failures.append(message)
            print("FAIL", message, flush=True)

    with tempfile.TemporaryDirectory(prefix="null_loops_") as tmp, ThreadPoolExecutor(args.jobs) as pool:
        root, jobs = Path(tmp), {}

        def start(key, *a, **k):
            jobs[key] = pool.submit(run, root, "_".join(key), *a, **k)

        if "null" in wanted:
            for name in WEAK:
                panel = ",".join(f"{name} {scale:g}" for scale in SCALES)
                start(("null", name, "on"), args.module, panel, "one", reference=True)
                start(("null", name, "off"), args.module, panel, "one", NULL)
        if "loops" in wanted:
            for panel, cases in LOOP_PANELS:
                start(("loops", panel, "on"), args.module, panel, cases)
                start(("loops", panel, "off"), args.module, panel, cases, LOOPS)
        if "blocks" in wanted:
            start(("blocks", "on"), args.module, "long", "blocks")
            start(("blocks", "off"), args.module, "long", "blocks", BLOCKS)
        if "narrow" in wanted:
            for cases in ("narrow", "narrow more", "wider"):
                start((cases, "on"), args.module, "neighbours", cases, reference=cases == "narrow")
                start((cases, "off"), args.module, "neighbours", cases, NARROW)
        if "threads" in wanted:
            for panel, cases in (("crossed", "some"), ("repeated", "some"), ("slow", "wide"), ("long", "blocks"),
                                 ("ring 10000,rings 1000,dense 10000", "one"), ("neighbours", "narrow")):
                start(("threads", panel), args.module, panel, cases, threads=",".join(TEAMS))
        if "identity" in wanted and args.base_module:
            for panel, cases in (("ring 1,ring 10000", "all"), ("crossed", "all"), ("repeated", "some")):
                start(("identity", panel, "base"), args.base_module, panel, cases)
                start(("identity", panel, "off"), args.module, panel, cases, {**NULL, **LOOPS, **BLOCKS, **NARROW, **SLOW})
                start(("identity", panel, "on"), args.module, panel, cases, SLOW)

        if "null" in wanted:
            repaired, worst = [], [0.0, 0.0]
            for name in WEAK:
                on, off = (jobs["null", name, arm].result()[0] for arm in ("on", "off"))
                for case, r in on.items():
                    c = off[case]
                    worst = [max(a, b) for a, b in zip(worst, (r["db"], r["ds"]))]
                    check(r["db"] <= full.B_LIMIT and r["ds"] <= full.SE_LIMIT and r["precision_certified_"],
                          f"null {case}: b {r['db']:.1e}, SE {r['ds']:.1e}")
                    if r["null_columns"]:
                        repaired.append(case)
                        check(r["reduced_pcg_status_"] == 1 and r["auto_routing_retry_status_"] in (0, -1) and
                              r["abs_residual_rel_"] <= 1e-11,
                              f"null {case}: tier {r['reduced_pcg_status_']} {r['reduced_pcg_reason_']}, {r['method']}, "
                              f"certificate {r['abs_residual_rel_']:.1e}")
                    check(not c["null_columns"], f"null {case}: the switch at 0 reads null directions")
                    if not r["null_columns"] and c["method"] == r["method"]:
                        check(c["num_iterations_"] == r["num_iterations_"], f"null {case}: changed without need")
            refused = [case for case in repaired if off_factor(jobs, case)]
            check(refused, f"null: no panel is refused with the switch at 0 (repaired: {repaired})")
            print(f"null: repaired {repaired}; refused with the switch at 0 {refused}; worst b {worst[0]:.1e} SE {worst[1]:.1e}",
                  flush=True)
        if "loops" in wanted:
            worst, offered, count = 0.0, False, 0
            for panel, _ in LOOP_PANELS:
                on, off = (jobs["loops", panel, arm].result() for arm in ("on", "off"))
                for case, r in on[0].items():
                    c, count = off[0][case], count + 1
                    apart, changed = gap(on, off, case), full.differences(on, off, case, ignore=TRACE)
                    worst, offered = max(worst, apart), offered or bool(changed)
                    check(apart <= 1e-11 and r["reduced_pcg_status_"] == c["reduced_pcg_status_"] and
                          abs(r["num_iterations_"] - c["num_iterations_"]) <= 1 and r["precision_certified_"],
                          f"loops {case}: {apart:.1e} apart, {r['num_iterations_']} and {c['num_iterations_']} iterations")
                    columns = int(re.search(r" p(\d+) t", case)[1]) + 1
                    check(columns not in (1, 2, 4, 8) or not changed, f"loops {case}: {columns} columns, and other bits: {changed}")
            print(f"loops: {count} fits, {'worst gap ' + format(worst, '.1e') if offered else 'not offered in this build'}",
                  flush=True)
        if "blocks" in wanted:
            on, off = (jobs["blocks", arm].result() for arm in ("on", "off"))
            worst, factors, changed = 0.0, 0, 0
            for case, r in on[0].items():
                c, apart = off[0][case], gap(on, off, case)
                worst, factors = max(worst, apart), factors + r["factor"]
                changed += bool(full.differences(on, off, case, ignore=TRACE))
                check(apart <= 1e-11 and r["factor"] == c["factor"] and r["reduced_pcg_status_"] == c["reduced_pcg_status_"] == 1 and
                      abs(r["num_iterations_"] - c["num_iterations_"]) <= 1 and r["precision_certified_"],
                      f"blocks {case}: {apart:.1e} apart, {r['num_iterations_']} and {c['num_iterations_']} iterations, "
                      f"factor {r['factor']} and {c['factor']}")
            check(factors and changed, f"blocks: {factors} fits build the factor and the switch changes {changed}")
            print(f"blocks: {len(on[0])} fits, {factors} with the factor, worst gap {worst:.1e}", flush=True)
        if "narrow" in wanted:
            worst, apart, left = [0.0, 0.0], 0.0, []
            for cases in ("narrow", "narrow more"):
                on, off = (jobs[cases, arm].result() for arm in ("on", "off"))
                for case, r in on[0].items():
                    apart = max(apart, gap(on, off, case))
                    check(r["reduced_pcg_status_"] == 1 and r["num_iterations_"] <= 12 and r["precision_certified_"],
                          f"narrow {case}: tier {r['reduced_pcg_status_']}, {r['method']}, {r['num_iterations_']} iterations")
                    if off[0][case]["method"] != r["method"]:
                        left.append(case)
                    if cases == "narrow":
                        worst = [max(a, b) for a, b in zip(worst, (r["db"], r["ds"]))]
                        check(r["db"] <= full.B_LIMIT and r["ds"] <= full.SE_LIMIT,
                              f"narrow {case}: b {r['db']:.1e}, SE {r['ds']:.1e}")
            check(left, "narrow: no fit leaves the tier with the switch at 0")
            check(apart <= full.B_LIMIT, f"narrow: the switch moves a result by {apart:.1e}")
            on, off = (jobs["wider", arm].result() for arm in ("on", "off"))
            for case in on[0]:
                wrong = full.differences(on, off, case, ignore=TRACE)
                check(not wrong, f"narrow {case}: changed without need: {wrong}")
            print(f"narrow: {len(left)} fits leave the tier with the switch at 0; worst b {worst[0]:.1e} SE {worst[1]:.1e}; "
                  f"{apart:.1e} between the two rules", flush=True)
        if "threads" in wanted:
            count = 0
            for key in [k for k in jobs if k[0] == "threads"]:
                got = jobs[key].result()
                for case in sorted({k.rsplit(" t", 1)[0] for k in got[0]}):
                    count += 1
                    for team in TEAMS[1:]:
                        same = all(got[1][f"{case} t1|{k}"].tobytes() == got[1][f"{case} t{team}|{k}"].tobytes()
                                   for k in ("coef_", "covariance_", "residuals_"))
                        check(same, f"threads {case}: {team} threads change the bits")
            print(f"threads: {count} fits", flush=True)
        if "cache" in wanted:
            writers = [("on", args.module, {}), ("no_null", args.module, NULL), ("no_loops", args.module, LOOPS),
                       ("no_blocks", args.module, BLOCKS), ("no_narrow", args.module, NARROW)]
            if args.base_module:
                writers.append(("base", args.base_module, {}))

            def cached(panel):
                def go(label, module, env, **more):
                    return run(root, f"cache_{panel}_{label}", module, panel, "one", {**env, **more})

                case, out = f"{panel}/k3 t{THREADS}", []
                fresh = {arm: go(f"fresh_{arm}", module, env) for arm, module, env in writers}
                for arm, module, env in writers:
                    path = str(root / f"{panel}_{arm}.cache")
                    go(f"write_{arm}", module, env, XHDFE_ABSORPTION_CACHE=path, XHDFE_ABSORPTION_CACHE_MODE="write")
                    if not Path(path).exists():
                        out.append(f"cache {panel}: {arm} wrote nothing")
                        continue
                    for reader, reader_module, reader_env in writers:
                        got = go(f"{arm}_by_{reader}", reader_module, reader_env, XHDFE_ABSORPTION_CACHE=path,
                                 XHDFE_ABSORPTION_CACHE_MODE="read")
                        r = got[0][case]
                        hit = bool(r["reduced_pcg_cache_hit_"]) or r["reduced_pcg_reason_"] == "cache"
                        wrong = full.differences(got, fresh[reader], case, ignore=(
                            "reduced_pcg_cache_hit_", "reduced_pcg_status_", "reduced_pcg_reason_") + TRACE)
                        # where the build does not offer the loops, their switch changes nothing and shares the entries
                        shared = {arm, reader} <= {"on", "no_loops"} and not full.differences(
                            fresh["on"], fresh["no_loops"], case, ignore=TRACE)
                        if (hit != (reader == arm) and not shared) or wrong:
                            out.append(f"cache {panel}: {arm}'s entry read by {reader}: hit {hit}, {wrong}")
                return out

            for messages in pool.map(cached, ("ring 1", "crossed")):
                for message in messages:
                    check(False, message)
            print(f"cache: 2 fits, writers {[w[0] for w in writers]}", flush=True)
        if "identity" in wanted:
            if not args.base_module:
                print("NOT_RUN identity: no --base-module", flush=True)
            else:
                count = 0
                for panel in ("ring 1,ring 10000", "crossed", "repeated"):
                    base, off, on = (jobs["identity", panel, arm].result() for arm in ("base", "off", "on"))
                    for case in base[0]:
                        count += 1
                        wrong = full.differences(base, off, case, ignore=TRACE)
                        check(not wrong, f"identity {case}: the switches at 0 are not the base: {wrong}")
                        if case.split("/")[1].rsplit(" t", 1)[0] in OUTSIDE:
                            wrong = full.differences(base, on, case, ignore=TRACE)
                            check(not wrong, f"identity {case}: changed: {wrong}")
                print(f"identity: {count} fits", flush=True)
    print("REDUCED_PCG_NULL_LOOPS_PASS" if not failures else f"REDUCED_PCG_NULL_LOOPS_FAIL {len(failures)}", flush=True)
    return 1 if failures else 0


def off_factor(jobs, case):
    """With the switch at 0, the attempt with the joint factor was refused: another method, or more iterations."""
    name = case.split(" ")[0]
    on, off = (jobs["null", name, arm].result()[0][case] for arm in ("on", "off"))
    return off["reduced_pcg_status_"] != on["reduced_pcg_status_"] or off["num_iterations_"] > on["num_iterations_"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--base-module", type=Path)
    parser.add_argument("--only")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--child")
    parser.add_argument("--panel")
    parser.add_argument("--threads", default="4")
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

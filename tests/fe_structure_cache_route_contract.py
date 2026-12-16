#!/usr/bin/env python3
"""Package D (D1, 14dec2026): a warm FE-structure cache gives the fit of a cold one, bit for bit (offline;
synthetic data).

A hit of the FE-structure cache used to hand the fit the codes the record stores (numbered by first occurrence)
instead of the identifiers the cold fit uses; the absorber numbers identifiers its own way (ascending, gaps kept)
and its CPU gate reads them raw, so the same fit could take another route or another order of sums. Since package D
a hit hands the fit the original identifiers of the retained rows (the singleton filter still comes from the
record). For each design and each tolerance mode (reghdfe-comparable, strict-residual, xhdfe-fast), fits in fresh
processes, the structure cache off, cold (absent file: computed and written) and warm (a hit), must agree in the
declared method, the iterations, convergence, certification, the sample, the degrees of freedom, the mobility-group
labels and the bytes of b, V and the residuals:

  ring_gaps    the first counterexample of review round 06: a 32-group ring with codes shifted past 16 (gaps);
               the stored codes made the near-saturated reference route apply (1 iteration instead of 63);
  random_tier  the second: random effects of 128 and 49 levels (and 11), the reduced tier publishing (method 8)
               in both, the order of its sums changed by the stored codes;
  ring_shift   proof 7 of package C: the ring with identifiers shifted by 1024 and the CPU gate's Jacobi-PCG
               forced open, where the stored codes made the gate's probe eligible;
  pruned       sparse identifiers with singletons, so that the hit takes its filter from the record;
  labels       (package E) dense consecutive identifiers presented out of their numeric order, three mobility
               components, the labels requested (groupvar). The labels of the original identifiers (numbered in
               ascending order) differ from those the first-occurrence codes would give: the parent confirms it in
               Python for the retained rows, or fails, and each fit's labels must be the former;
  disconnected three disconnected worker-firm components (the degrees of freedom's mobility count);
  nested       the worker nested in a cluster of workers (clustered errors): the nested credit;
  cascade      (volta 2) a chain of rows that the singleton scan removes wave by wave;
  nodrop       (volta 2) singletons present and drop_singletons off: the record keeps every row;
  freq         (volta 2) frequency weights 1 and 2: one-row workers of frequency two are kept, of frequency one pruned
  (and *_unpruned, the same without singletons).

Package E (volta 2, 15dec2026): the record is v3 (the filter only) and the v2 record of the releases before it is
still read. With --base-module (a module that writes v2: main's build/) every design also runs base_cold (the base
module writes a v2 record) and warm_v2 (the module under test reads it): warm_v2 must give the fit of the others and
leave the file v2. The hit is proved by its own receipt, the profile line "cpu_profile label=fe_cache_hit format=N"
(XHDFE_PROFILE_CPU=1): 3 in warm, 2 in warm_v2, absent in off and cold (the absence of the singleton scan proves
nothing when pruning is off, and partial_out() under frequency weights prints no scan line). The cold fit must find
no file, write a v3 record and (with pruning on) scan for singletons; the warm fits must find the file, not scan,
and leave it as it was. Every fit must be converged and
certified. Then, on pruned, cascade and freq in reghdfe-comparable mode and from each format, a change of one effect
(and, under frequency weights, of one frequency) is a miss: no receipt, the fit of the changed data without the
cache, and the file rewritten as v3; a change of y and X only is a hit: the receipt of the file's format, the fit of
the changed data without the cache, and the file left as it was. With --partial-fixture
(tests/fe_structure_cache_partial_fixture.cpp built against the library under test) every design and every change
also runs through partial_out(), compared in the method, the iterations, convergence, certification, the retained
rows, y~, X~, the sample and the degrees of freedom; --base-partial-fixture (the same source built against the base
library) writes its v2 records. Each run takes a new folder under the working folder, so that a reused --workdir
cannot make a cold fit warm. --negative-control points every warm fit at a file that does not exist (a warm arm
without a hit): the contract must then fail.

Package E (volta 3, Astra's round 18): every row a singleton (allpruned: twelve rows, three effects of distinct
identifiers). With --partial-fixture: partial_out() off, cold and warm alike, in read and in auto mode, the record
saying nobs = 0 and keep_count = 0, in both formats (the v2 written by --base-partial-fixture); package G (G0): off and
warm at one thread and at two, the record written at one (an explicit team of two or more crashed partial_out() when
every row was pruned; tests/empty_sample_team_contract.py has the teams of 2, 8 and 24); fit() refuses (no
observations remain), off and on the record partial_out() wrote, in read and auto mode, as its cold path does; and the
other way, on data that keep rows (pruned), a record fit() wrote read by partial_out() and one partial_out() wrote
read by fit(), each its own fit without the cache. With --foreign-v3-partial-fixture (the partial_out() fixture of an
earlier candidate whose v3 writer stored a total pruning as none, package E's volta 2), that record must be a miss
(its digest's domain word changed in volta 3), the fit without the cache. The volta 2 binaries as --module and
--partial-fixture are the negative control: their record of a total pruning says nobs = 12, and the warm
partial_out() uses the twelve rows.

    python3 -B tests/fe_structure_cache_route_contract.py --module CPU.so [--base-module BASE.so] [--workdir DIR]
        [--negative-control] [--partial-fixture FIXTURE [--base-partial-fixture BASE_FIXTURE]]

Exit 0 PASS, 1 FAIL. --workdir keeps the files; without it a temporary folder is used.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

GATE_PCG = {"XHDFE_AUTO_MLSMR_DEFAULT_MAX_FES": "1", "XHDFE_SCHWARZ_NMIN": "1", "XHDFE_SCHWARZ_MSWITCH": "0",
            "XHDFE_GATE_KRYLOV": "1"}
# design: (environment, model options, fit options)
DESIGNS = {"ring_gaps": ({}, {"reduced_pcg": False}, {}), "random_tier": ({}, {}, {}),
           "ring_shift": (GATE_PCG, {"reduced_pcg": False}, {}), "pruned": ({}, {}, {}),
           # Package E (E2).
           "labels": ({}, {"groupvar": True}, {}), "labels_unpruned": ({}, {"groupvar": True}, {}),
           "disconnected": ({}, {}, {}), "disconnected_unpruned": ({}, {}, {}),
           "nested": ({}, {"se_type": "cluster"}, {}), "nested_unpruned": ({}, {"se_type": "cluster"}, {}),
           # Package E (volta 2).
           "cascade": ({}, {}, {}), "nodrop": ({}, {"drop_singletons": False}, {}),
           "freq": ({}, {}, {"fweights": True})}
# Package E (volta 3): looked up as DESIGNS, run only by total_pruning().
EXTRA_DESIGNS = {"allpruned": ({}, {}, {})}
ALL_DESIGNS = {**DESIGNS, **EXTRA_DESIGNS}
MODES = ("reghdfe-comparable", "strict-residual", "xhdfe-fast")
FIELDS = ("method", "iterations", "converged", "certified", "nobs", "b", "V", "resid", "sample",
          "df_a", "df_resid", "fe_levels", "fe_redundant", "df_a_nested", "groupvar")
PARTIAL_FIELDS = ("method", "iterations", "converged", "certified", "nobs", "y", "X", "sample", "df_a", "fe_levels",
                  "fe_redundant", "df_a_nested")
CHANGES = {"pruned": ("fe", "yx"), "cascade": ("fe", "yx"), "freq": ("fe", "freq", "yx")}
MAGIC = {3: b"xhdfe_fe_structure_cache_v3".ljust(32, b"\0"), 2: b"xhdfe_fe_structure_cache_v2".ljust(32, b"\0")}
HIT = re.compile(r"cpu_profile label=fe_cache_hit format=(\d+)")


def components(prune, seed, dense=False):
    """Package E (E2): three worker-firm components (firms 0-19, 20-39, 40-59), workers with three to six rows in
    their component; with `prune`, forty one-row workers (singletons). Raw identifiers: spread and reversed, or
    (dense, volta 2) consecutive from 0 in a shuffled order, the singletons' last, so that the retained identifiers
    stay consecutive. Returns the worker and firm identifiers and a cluster of whole workers."""
    import numpy as np
    rng = np.random.default_rng(seed)
    worker, firm = [], []
    for w in range(600):
        comp = w % 3
        for _ in range(int(rng.integers(3, 7))):
            worker.append(w)
            firm.append(20 * comp + int(rng.integers(0, 20)))
    if prune:
        for w in range(600, 640):
            worker.append(w)
            firm.append(int(rng.integers(0, 60)))
    worker, firm = np.array(worker), np.array(firm)
    order = rng.permutation(worker.size)
    worker, firm = worker[order], firm[order]
    if dense:
        perm_w = np.concatenate([rng.permutation(600), np.arange(600, 640)])
        perm_f = rng.permutation(60)
        worker_raw, firm_raw = perm_w[worker].astype(np.int32), perm_f[firm].astype(np.int32)
    else:
        worker_raw = ((700 - worker) * 37 + 11).astype(np.int32)
        firm_raw = ((90 - firm) * 1013 + 5).astype(np.int32)
    cluster = (worker // 10).astype(np.int32)  # whole workers: the worker is nested in it
    return worker, firm, worker_raw, firm_raw, cluster


def data(design, variant=""):
    """A dict: y, x, fes, and cluster or weights where the design has them; `variant` changes one effect ("fe"),
    one frequency ("freq") or y and X ("yx")."""
    import numpy as np
    rng = np.random.default_rng(20261214)
    out = {}
    if design == "ring_gaps":
        g = np.repeat(np.arange(32), 2)
        j = np.tile(np.arange(2), 32)
        f1 = g.copy()
        f2 = np.where(j == 0, g, (g + 1) % 32)
        f1, f2 = np.concatenate([f1, f1[:2]]), np.concatenate([f2, f2[:2]])
        f1, f2 = np.where(f1 >= 16, f1 + 3, f1), np.where(f2 >= 16, f2 + 3, f2)
        x = rng.normal(size=(f1.size, 1))
        y = x[:, 0] + rng.normal(size=35)[f1] + rng.normal(size=35)[f2] + rng.normal(size=f1.size)
        out = dict(y=y, x=x, fes=[f1.astype(np.int32), f2.astype(np.int32)])
    elif design == "random_tier":
        n = 4096
        fes = [rng.integers(0, k, n).astype(np.int32) for k in (128, 49, 11)]
        x = rng.normal(size=(n, 3))
        y = x.sum(axis=1) + rng.normal(size=n)
        out = dict(y=y, x=x, fes=fes)
    elif design == "ring_shift":
        g = np.repeat(np.arange(32), 8)
        j = np.tile(np.arange(8), 32)
        f1 = g.astype(np.int32)
        f2 = np.where(j % 2 == 0, g, (g + 1) % 32).astype(np.int32)
        x = rng.normal(size=(g.size, 2))
        y = x.sum(axis=1) + rng.normal(size=32)[f1] + rng.normal(size=32)[f2] + rng.normal(size=g.size)
        out = dict(y=y, x=x, fes=[f1 + 1024, f2 + 1024])
    elif design in ("pruned", "nodrop"):
        n = 6000
        worker = rng.integers(0, 900, n)
        firm = rng.integers(0, 60, n)
        worker[:40] = 5000 + np.arange(40)  # forty singleton workers, pruned by the scan (kept by nodrop)
        fes = [(worker * 7 + 3).astype(np.int32), (firm * 1009 + 17).astype(np.int32)]
        x = rng.normal(size=(n, 2))
        y = x.sum(axis=1) + rng.normal(size=6000)[worker % 6000] + rng.normal(size=60)[firm] + rng.normal(size=n)
        out = dict(y=y, x=x, fes=fes)
    elif design == "cascade":
        # A connected panel and a chain (5000+k, 7000+k), (5000+k+1, 7000+k), k = 0..23: its two end workers are
        # singletons, and each wave of the scan leaves the next firm, then the next worker, with one row.
        n = 3000
        worker = list(rng.integers(0, 300, n))
        firm = list(rng.integers(0, 40, n))
        for k in range(24):
            worker += [5000 + k, 5001 + k]
            firm += [7000 + k, 7000 + k]
        worker, firm = np.array(worker, dtype=np.int32), np.array(firm, dtype=np.int32)
        x = rng.normal(size=(worker.size, 2))
        y = x.sum(axis=1) + rng.normal(size=worker.size)
        out = dict(y=y, x=x, fes=[worker, firm])
    elif design == "allpruned":
        # Package E (volta 3): every row a singleton in each effect (distinct identifiers): all pruned at once.
        n = 12
        i = np.arange(n)
        fes = [(100 + i).astype(np.int32), (500 + 3 * i).astype(np.int32), (900 + 7 * i).astype(np.int32)]
        x = rng.normal(size=(n, 2))
        y = x.sum(axis=1) + rng.normal(size=n)
        out = dict(y=y, x=x, fes=fes)
    elif design == "freq":
        n = 4000
        worker = rng.integers(0, 500, n)
        firm = rng.integers(0, 50, n)
        worker[:60] = 6000 + np.arange(60)  # sixty one-row workers: the first thirty of frequency two (kept)
        w = np.ones(n)
        w[:30] = 2.0
        w[1000:1400] = 2.0
        x = rng.normal(size=(n, 2))
        y = x.sum(axis=1) + rng.normal(size=7000)[worker] + rng.normal(size=50)[firm] + rng.normal(size=n)
        out = dict(y=y, x=x, fes=[worker.astype(np.int32), firm.astype(np.int32)], weights=w)
    else:
        # Package E (E2): the designs of the degrees of freedom and the labels.
        prune = not design.endswith("_unpruned")
        worker, firm, worker_raw, firm_raw, cluster = components(prune, 20261215 + len(design),
                                                                 dense=design.startswith("labels"))
        n = worker.size
        x = rng.normal(size=(n, 2))
        y = x.sum(axis=1) + rng.normal(size=700)[worker] + rng.normal(size=60)[firm] + rng.normal(size=n)
        out = dict(y=y, x=x, fes=[worker_raw, firm_raw], cluster=cluster)
    if variant == "fe":
        last = out["fes"][-1].copy()
        i = int(np.flatnonzero(last[200:] != last[100])[0]) + 200  # two bulk rows with different identifiers
        last[[100, i]] = last[[i, 100]]
        out["fes"] = out["fes"][:-1] + [last]
    elif variant == "freq":
        w = out["weights"].copy()
        w[2000] = 3.0
        out["weights"] = w
    elif variant == "yx":
        out["y"] = out["y"] + 0.25 * np.sin(np.arange(out["y"].size))
        x = out["x"].copy()
        x[:, 0] = 1.5 * x[:, 0] + 0.1
        out["x"] = x
    return out


def sha(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()[:16]


def retained(fes, weights=None):
    """The rows the singleton scan keeps (a row of frequency two is never a singleton)."""
    import numpy as np
    keep = np.ones(fes[0].size, bool)
    while True:
        drop = np.zeros_like(keep)
        idx = np.flatnonzero(keep)
        for fe in fes:
            _, inv, cnt = np.unique(fe[keep], return_inverse=True, return_counts=True)
            single = cnt[inv] == 1
            if weights is not None:
                single &= weights[keep] == 1.0
            drop[idx[single]] = True
        if not drop.any():
            return keep
        keep &= ~drop


def component_labels(w, f, order):
    """The mobility-group labels xhdfe gives the rows (worker w, firm f): the worker-firm components numbered from 1
    in the order of their first node, the workers' nodes first, numbered by the identifiers in ascending order
    (order="ids", the absorber's dense lookup) or by first occurrence (order="codes")."""
    import numpy as np
    def nodes(v):
        if order == "ids":
            return v - v.min(), int(v.max() - v.min() + 1)
        _, first = np.unique(v, return_index=True)
        rank = {val: r for r, val in enumerate(v[np.sort(first)])}
        return np.array([rank[val] for val in v]), len(rank)
    wn, nw = nodes(w)
    fn, nf = nodes(f)
    parent = list(range(nw + nf))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in zip(wn, fn):
        ra, rb = find(int(a)), find(nw + int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    comp = {}
    for node in range(nw + nf):
        comp.setdefault(find(node), len(comp))
    return np.array([comp[find(int(a))] + 1 for a in wn])


def child(spec):
    import numpy as np
    c = json.loads(spec)
    loader = importlib.util.spec_from_file_location("py_hdfe_v11", c["module"])
    core = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(core)
    d = data(c["design"], c.get("variant", ""))
    kwargs = dict(ALL_DESIGNS[c["design"]][1])
    fit_kwargs = {}
    if kwargs.get("se_type") == "cluster":
        fit_kwargs["clusters"] = d["cluster"]
    if ALL_DESIGNS[c["design"]][2].get("fweights"):
        fit_kwargs.update(weights=d["weights"], fweights=True)
    model = core.HdfeRegressor(num_threads=2, tolerance_mode=c["mode"], **kwargs)
    try:
        model.fit(d["y"], d["x"], d["fes"], **fit_kwargs)
    except Exception as exc:  # noqa: BLE001
        print("RESULT " + json.dumps(dict(error=str(exc)[:300])), flush=True)
        return
    groupvar = getattr(model, "groupvar_", None) if kwargs.get("groupvar") else None
    labels = {}
    if groupvar is not None:
        # Package E (volta 2): the fit's labels against the two numberings, on its retained rows.
        rows = np.asarray(model.sample_index_)
        w, f = d["fes"][0][rows], d["fes"][1][rows]
        g = np.asarray(groupvar)
        labels = dict(labels_are_ids=bool(np.array_equal(g, component_labels(w, f, "ids"))),
                      labels_are_codes=bool(np.array_equal(g, component_labels(w, f, "codes"))))
    print("RESULT " + json.dumps(dict(
        method=int(model.absorption_method_used), iterations=int(model.num_iterations_),
        converged=bool(model.converged_), certified=bool(model.precision_certified_), nobs=int(model.nobs_),
        b=sha(model.coef_), V=sha(model.covariance_), resid=sha(model.residuals_),
        sample=sha(model.sample_index_), df_a=float(model.df_a_), df_resid=float(model.df_resid_),
        fe_levels=[int(v) for v in model.fe_num_levels_], fe_redundant=[int(v) for v in model.fe_redundant_],
        df_a_nested=float(model.df_a_nested_),
        groupvar=None if groupvar is None else sha(groupvar), **labels)), flush=True)


def write_partial_data(design, path, variant=""):
    """The data of a design for the partial_out() fixture (its format in the fixture's header)."""
    import struct
    import numpy as np
    d = data(design, variant)
    has_cluster = ALL_DESIGNS[design][1].get("se_type") == "cluster"
    has_weights = bool(ALL_DESIGNS[design][2].get("fweights"))
    drop = ALL_DESIGNS[design][1].get("drop_singletons", True)
    with open(path, "wb") as out:
        out.write(struct.pack("<6i", d["y"].size, d["x"].shape[1], len(d["fes"]), int(has_cluster),
                              int(has_weights), int(drop)))
        out.write(np.ascontiguousarray(d["y"], dtype="<f8").tobytes())
        out.write(np.asfortranarray(d["x"], dtype="<f8").tobytes(order="F"))
        for fe in d["fes"]:
            out.write(np.ascontiguousarray(fe, dtype="<i4").tobytes())
        if has_cluster:
            out.write(np.ascontiguousarray(d["cluster"], dtype="<i4").tobytes())
        if has_weights:
            out.write(np.ascontiguousarray(d["weights"], dtype="<f8").tobytes())


def file_format(path):
    head = path.read_bytes()[:32] if path.exists() else b""
    return next((k for k, magic in MAGIC.items() if head == magic), None)


def run(module, design, mode, arm, path, fixture=None, data_path=None, variant="", cache_mode="auto", threads=None):
    """One fit (or partial_out()) in a fresh process; arm "off" runs without the cache, every other arm in
    `cache_mode` (auto unless given) on `path`; `threads` (the fixture only) overrides its team of two."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_MOBILITY_MODE="off", XHDFE_ABSORPTION_CACHE_MODE="off",
               XHDFE_AUTO_TEAM_COORDINATION="0", XHDFE_DEBUG_SOLVER="1", XHDFE_PROFILE_CPU="1",
               OMP_WAIT_POLICY="passive")
    env.update(ALL_DESIGNS[design][0])
    if arm == "off":
        env["XHDFE_FE_STRUCTURE_MODE"] = "off"
    else:
        env.update(XHDFE_FE_STRUCTURE_CACHE=str(path), XHDFE_FE_STRUCTURE_MODE=cache_mode)
    before = path.read_bytes() if arm != "off" and path.exists() else None
    if fixture is not None:
        done = subprocess.run([str(fixture), str(data_path), mode] + ([str(threads)] if threads else []), env=env,
                              capture_output=True, text=True, timeout=600)
    else:
        done = subprocess.run([sys.executable, "-B", "-I", __file__, "--child",
                               json.dumps(dict(module=module, design=design, mode=mode, variant=variant))],
                              env=env, capture_output=True, text=True, timeout=600)
    rows = [json.loads(l[7:]) for l in done.stdout.splitlines() if l.startswith("RESULT ")]
    row = rows[0] if rows else dict(crash=done.stderr[-600:])
    row["file_before"] = before is not None
    row["format_before"] = file_format(path) if before is not None else None
    row["file_after"] = arm != "off" and path.exists()
    row["format_after"] = file_format(path) if row["file_after"] else None
    row["file_unchanged"] = before is not None and path.exists() and path.read_bytes() == before
    # The singleton scan runs in every fit that has no structure-cache hit and prunes (XHDFE_PROFILE_CPU=1); its
    # own phases (singleton_waves) mark it in partial_out(), whose caller prints no singleton_scan line.
    row["scan"] = ("cpu_profile label=singleton_scan " in done.stderr or
                   "cpu_profile label=singleton_waves " in done.stderr)
    found = HIT.search(done.stderr)
    row["receipt"] = int(found.group(1)) if found else None
    return row


def campaign(module, base, work, label, negative_control=False, fixture=None, base_fixture=None):
    rows = {}
    for design in DESIGNS:
        data_path = None
        if fixture is not None:
            data_path = work / f"{label}_{design}.bin"
            write_partial_data(design, data_path)
        for mode in MODES:
            path = work / f"{label}_{design}_{mode}{'_partial' if fixture else ''}.fes"
            path_v2 = path.with_name(path.stem + "_v2.fes")
            for arm in ("off", "cold", "warm"):
                use = path.with_name(path.stem + "_absent.fes") if negative_control and arm == "warm" else path
                rows[design, mode, arm] = run(module, design, mode, arm, use, fixture, data_path)
            if (base if fixture is None else base_fixture) is not None:
                rows[design, mode, "base_cold"] = run(base, design, mode, "base_cold", path_v2, base_fixture,
                                                      data_path)
                use = path_v2.with_name(path_v2.stem + "_absent.fes") if negative_control else path_v2
                rows[design, mode, "warm_v2"] = run(module, design, mode, "warm_v2", use, fixture, data_path)
    return rows


def judge(rows, fields, label, failures):
    for design in DESIGNS:
        drop = DESIGNS[design][1].get("drop_singletons", True)
        # partial_out()'s scan under frequency weights prints no profile line of its own: there the receipt and the
        # file prove the hit, and the scan is not judged.
        marked = not (label == "partial" and DESIGNS[design][2].get("fweights"))
        for mode in MODES:
            arms = ["off", "cold", "warm"] + (["warm_v2"] if (design, mode, "warm_v2") in rows else [])
            r = {arm: rows[design, mode, arm] for arm in arms}
            for name in arms:
                if "crash" in r[name] or "error" in r[name]:
                    failures.append(f"{label} {design}/{mode}/{name}: {r[name]}")
                elif not (r[name].get("converged") and r[name].get("certified")):
                    failures.append(f"{label} {design}/{mode}/{name}: not converged and certified: {r[name]}")
            off, cold, warm = r["off"], r["cold"], r["warm"]
            if off.get("receipt") is not None or (marked and off.get("scan") != drop):
                failures.append(f"{label} {design}/{mode}: the fit without the cache: receipt {off.get('receipt')}, "
                                f"scan {off.get('scan')} (expected none, {drop})")
            if (cold.get("file_before") or cold.get("format_after") != 3 or cold.get("receipt") is not None or
                    (marked and cold.get("scan") != drop)):
                failures.append(f"{label} {design}/{mode}: the cold fit must find no file, scan as the design prunes "
                                f"and write a v3 record: {cold}")
            if (not warm.get("file_before") or warm.get("receipt") != 3 or warm.get("scan") or
                    not warm.get("file_unchanged")):
                failures.append(f"{label} {design}/{mode}: the warm fit must find the v3 record, hit (format=3), not "
                                f"scan and leave the file: {warm}")
            if "warm_v2" in r:
                base_cold, warm_v2 = rows[design, mode, "base_cold"], r["warm_v2"]
                if base_cold.get("format_after") != 2:
                    failures.append(f"{label} {design}/{mode}: the base did not write a v2 record: {base_cold}")
                if (warm_v2.get("format_before") != 2 or warm_v2.get("receipt") != 2 or warm_v2.get("scan") or
                        not warm_v2.get("file_unchanged")):
                    failures.append(f"{label} {design}/{mode}: the warm fit on the v2 record must hit (format=2), not "
                                    f"scan and leave the file v2: {warm_v2}")
            if label == "fit" and design.startswith("labels"):
                wrong = [a for a in arms if not (r[a].get("labels_are_ids") and not r[a].get("labels_are_codes"))]
                if wrong:
                    failures.append(f"{label} {design}/{mode}: the labels are not those of the identifiers in {wrong}")
            differ = [f for f in fields if len({json.dumps(r[a].get(f)) for a in arms}) != 1]
            print(f"{label:7s} {design:21s} {mode:19s} method "
                  f"{'/'.join(str(r[a].get('method')) for a in arms)} iterations "
                  f"{'/'.join(str(r[a].get('iterations')) for a in arms)} df_a {off.get('df_a')}/{warm.get('df_a')} "
                  f"receipt {'/'.join(str(r[a].get('receipt')) for a in arms)} "
                  f"scan {'/'.join(str(int(bool(r[a].get('scan')))) for a in arms)} "
                  f"{'SAME' if not differ else 'DIFFER ' + ','.join(differ)}", flush=True)
            if differ:
                failures.append(f"{label} {design}/{mode}: {'/'.join(arms)} differ in {differ}")


def changes(module, work, label, failures, fields, fixture=None, base=None, base_fixture=None):
    """A change of one effect or of one frequency: a miss; of y and X only: a hit. From a v3 record (written by
    the module) and from a v2 record (written by the base), reghdfe-comparable mode."""
    mode = "reghdfe-comparable"
    report = {}
    for design, variants in CHANGES.items():
        origin = data_path = None
        if fixture is not None:
            origin = work / f"{label}_change_{design}.bin"
            write_partial_data(design, origin)
        formats = [3] + ([2] if (base if fixture is None else base_fixture) is not None else [])
        for fmt in formats:
            source = work / f"{label}_change_{design}_v{fmt}.fes"
            writer = run(module if fmt == 3 else base, design, mode, "cold", source,
                         fixture if fmt == 3 else base_fixture, origin)
            if writer.get("format_after") != fmt:
                failures.append(f"{label} change {design}: the v{fmt} record was not written: {writer}")
                continue
            for variant in variants:
                if fixture is not None:
                    data_path = work / f"{label}_change_{design}_{variant}.bin"
                    write_partial_data(design, data_path, variant)
                ref = run(module, design, mode, "off", source, fixture, data_path, variant)
                path = work / f"{label}_change_{design}_v{fmt}_{variant}.fes"
                path.write_bytes(source.read_bytes())
                got = run(module, design, mode, "changed", path, fixture, data_path, variant)
                hit = variant == "yx"
                ok = ("crash" not in got and "error" not in got and
                      all(got.get(f) == ref.get(f) for f in fields) and
                      (got.get("receipt") == fmt and got.get("file_unchanged") if hit else
                       got.get("receipt") is None and got.get("format_after") == 3))
                report[f"{design}|v{fmt}|{variant}"] = dict(receipt=got.get("receipt"),
                                                            format_after=got.get("format_after"),
                                                            unchanged=got.get("file_unchanged"), ok=ok)
                print(f"{label:7s} change {design:8s} from v{fmt} {variant:4s}: receipt {got.get('receipt')} "
                      f"format after {got.get('format_after')} unchanged {int(bool(got.get('file_unchanged')))} "
                      f"same as the fit without the cache {int(all(got.get(f) == ref.get(f) for f in fields))} "
                      f"{'PASS' if ok else 'FAIL'}", flush=True)
                if not ok:
                    failures.append(f"{label} change {design} from v{fmt}, {variant}: expected a "
                                    f"{'hit' if hit else 'miss'}: {got} against {ref}")
    return report


def header(path):
    """The record's nobs_full, nobs and keep_count (int32 at bytes 64, 68 and 80 in v2 and v3), or None."""
    import struct
    if not path.exists() or path.stat().st_size < 84:
        return None
    raw = path.read_bytes()
    return dict(nobs_full=struct.unpack_from("<i", raw, 64)[0], nobs=struct.unpack_from("<i", raw, 68)[0],
                keep_count=struct.unpack_from("<i", raw, 80)[0])


def total_pruning(module, base, fixture, base_fixture, foreign_fixture, work, failures):
    """Package E (volta 3): every row pruned, and the reads across the two consumers (the module's docstring)."""
    import shutil
    mode = "reghdfe-comparable"
    report = {}
    data_path = work / "total_allpruned.bin"
    write_partial_data("allpruned", data_path)
    # partial_out() at one thread and at two (package G, G0: an explicit team of two or more crashed it when every
    # row was pruned, build_lookup_compact_team reading the first identifier of an empty effect; the two must agree).
    p_off = run(None, "allpruned", mode, "off", work / "unused.fes", fixture, data_path, threads=1)
    p_off2 = run(None, "allpruned", mode, "off", work / "unused.fes", fixture, data_path, threads=2)
    f_off = run(module, "allpruned", mode, "off", work / "unused.fes")
    if "error" not in f_off:
        failures.append(f"total pruning: fit() without the cache did not refuse: {f_off}")
    if "crash" in p_off or "error" in p_off or p_off.get("nobs") != 0:
        failures.append(f"total pruning: partial_out() without the cache: {p_off}")
    differ2 = [f for f in PARTIAL_FIELDS if p_off2.get(f) != p_off.get(f)]
    print(f"total   allpruned partial_out() without the cache at two threads: "
          f"{'crash' if 'crash' in p_off2 else 'SAME' if not differ2 else 'DIFFER ' + ','.join(differ2)} "
          f"{'PASS' if 'crash' not in p_off2 and not differ2 else 'FAIL'}", flush=True)
    if "crash" in p_off2 or differ2:
        failures.append(f"total pruning: partial_out() without the cache at two threads: {p_off2} against {p_off}")
    writers = [(3, fixture)] + ([(2, base_fixture)] if base_fixture is not None else [])
    for fmt, writer in writers:
        source = work / f"total_allpruned_v{fmt}.fes"
        cold = run(None, "allpruned", mode, "cold", source, writer, data_path, threads=1)
        head = header(source)
        ok_cold = cold.get("format_after") == fmt and head is not None and head["nobs"] == 0 and \
            head["keep_count"] == 0 and head["nobs_full"] == 12
        if fmt == 3:
            ok_cold = ok_cold and all(cold.get(f) == p_off.get(f) for f in PARTIAL_FIELDS)
        report[f"cold_v{fmt}"] = dict(header=head, format=cold.get("format_after"), ok=ok_cold)
        print(f"total   allpruned cold partial_out() writes v{fmt}: header {head} format {cold.get('format_after')} "
              f"{'PASS' if ok_cold else 'FAIL'}", flush=True)
        if not ok_cold:
            failures.append(f"total pruning: the cold partial_out() record v{fmt}: header {head}, {cold}")
            if cold.get("format_after") != fmt:
                continue  # no record of that format to read; a wrong header is still read below (what it does)
        for cache_mode in ("read", "auto"):
            # Package G (G0): the record written at one thread is read at one thread and at two.
            for threads in (1, 2):
                path = work / f"total_allpruned_v{fmt}_partial_{cache_mode}_t{threads}.fes"
                shutil.copyfile(source, path)
                warm = run(None, "allpruned", mode, "warm", path, fixture, data_path, cache_mode=cache_mode,
                           threads=threads)
                differ = [f for f in PARTIAL_FIELDS if warm.get(f) != p_off.get(f)]
                ok = (warm.get("receipt") == fmt and not differ and warm.get("file_unchanged") and
                      "error" not in warm and "crash" not in warm)
                report[f"partial_v{fmt}_{cache_mode}_t{threads}"] = dict(receipt=warm.get("receipt"), differ=differ,
                                                                         ok=ok)
                print(f"total   allpruned partial_out() at {threads} thread(s) reads v{fmt} ({cache_mode}): receipt "
                      f"{warm.get('receipt')} nobs {warm.get('nobs')} unchanged {int(bool(warm.get('file_unchanged')))} "
                      f"{'crash' if 'crash' in warm else 'SAME' if not differ else 'DIFFER ' + ','.join(differ)} "
                      f"{'PASS' if ok else 'FAIL'}", flush=True)
                if not ok:
                    failures.append(f"total pruning: partial_out() at {threads} thread(s) reading v{fmt} "
                                    f"({cache_mode}): {warm} against {p_off}")
            path = work / f"total_allpruned_v{fmt}_fit_{cache_mode}.fes"
            shutil.copyfile(source, path)
            fit = run(module, "allpruned", mode, "warm", path, cache_mode=cache_mode)
            ok = (fit.get("receipt") == fmt and fit.get("error") is not None and
                  fit.get("error") == f_off.get("error") and fit.get("file_unchanged"))
            report[f"fit_v{fmt}_{cache_mode}"] = dict(receipt=fit.get("receipt"), error=fit.get("error"), ok=ok)
            print(f"total   allpruned fit() reads the v{fmt} record of partial_out() ({cache_mode}): receipt "
                  f"{fit.get('receipt')} refused as without the cache {int(fit.get('error') == f_off.get('error'))} "
                  f"{'PASS' if ok else 'FAIL'}", flush=True)
            if not ok:
                failures.append(f"total pruning: fit() reading the v{fmt} record ({cache_mode}): {fit} against "
                                f"{f_off}")
    if foreign_fixture is not None:
        # The volta 2 writer's record of a total pruning (nobs = nobs_full): a miss now (new digest domain).
        path = work / "total_allpruned_foreign_v3.fes"
        run(None, "allpruned", mode, "cold", path, foreign_fixture, data_path, threads=1)
        head = header(path)
        warm = run(None, "allpruned", mode, "warm", path, fixture, data_path, cache_mode="read", threads=1)
        differ = [f for f in PARTIAL_FIELDS if warm.get(f) != p_off.get(f)]
        ok = warm.get("receipt") is None and not differ and warm.get("file_unchanged")
        report["foreign_v3"] = dict(header=head, receipt=warm.get("receipt"), differ=differ, ok=ok)
        print(f"total   allpruned the earlier writer's v3 record (header {head}) read: receipt {warm.get('receipt')} "
              f"{'SAME' if not differ else 'DIFFER ' + ','.join(differ)} {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            failures.append(f"total pruning: the earlier writer's v3 record was not a miss: {warm}")
    # The other way, on data that keep rows: each consumer reads the other's record (v3, and v2 from the base).
    d_path = work / "total_pruned.bin"
    write_partial_data("pruned", d_path)
    p_ref = run(None, "pruned", mode, "off", work / "unused.fes", fixture, d_path)
    f_ref = run(module, "pruned", mode, "off", work / "unused.fes")
    sources = [(3, module, fixture)] + ([(2, base, base_fixture)] if base is not None and base_fixture is not None
                                        else [])
    for fmt, m_writer, p_writer in sources:
        by_fit = work / f"total_pruned_v{fmt}_by_fit.fes"
        run(m_writer, "pruned", mode, "cold", by_fit)
        by_partial = work / f"total_pruned_v{fmt}_by_partial.fes"
        run(None, "pruned", mode, "cold", by_partial, p_writer, d_path)
        got_p = run(None, "pruned", mode, "warm", by_fit, fixture, d_path, cache_mode="read")
        got_f = run(module, "pruned", mode, "warm", by_partial, cache_mode="read")
        ok_p = got_p.get("receipt") == fmt and all(got_p.get(f) == p_ref.get(f) for f in PARTIAL_FIELDS)
        ok_f = got_f.get("receipt") == fmt and all(got_f.get(f) == f_ref.get(f) for f in FIELDS)
        report[f"cross_v{fmt}"] = dict(partial_reads_fit=ok_p, fit_reads_partial=ok_f)
        print(f"total   pruned v{fmt}: partial_out() reads fit()'s record {'PASS' if ok_p else 'FAIL'} (receipt "
              f"{got_p.get('receipt')}); fit() reads partial_out()'s {'PASS' if ok_f else 'FAIL'} (receipt "
              f"{got_f.get('receipt')})", flush=True)
        if not ok_p:
            failures.append(f"cross reads v{fmt}: partial_out() reading fit()'s record: {got_p} against {p_ref}")
        if not ok_f:
            failures.append(f"cross reads v{fmt}: fit() reading partial_out()'s record: {got_f} against {f_ref}")
    return report


def check_labels_design(failures):
    """Package E (volta 2): the labels designs discriminate: on their retained rows, the labels of the identifiers
    and those of first-occurrence codes differ, and the retained identifiers are consecutive (the absorber's dense
    lookup numbers them in ascending order)."""
    import numpy as np
    for design in ("labels", "labels_unpruned"):
        d = data(design)
        keep = retained(d["fes"])
        w, f = d["fes"][0][keep], d["fes"][1][keep]
        dense = all(v.min() == 0 and v.max() + 1 == np.unique(v).size for v in (w, f))
        by_ids, by_codes = component_labels(w, f, "ids"), component_labels(w, f, "codes")
        differ = not np.array_equal(by_ids, by_codes)
        print(f"labels design {design}: retained {int(keep.sum())} rows, consecutive identifiers {int(dense)}, "
              f"components {np.unique(by_ids).size}, labels of the identifiers and of the codes differ {int(differ)}")
        if not (dense and differ):
            failures.append(f"the {design} design does not discriminate the labels of the identifiers from those "
                            f"of the codes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module")
    ap.add_argument("--base-module")
    ap.add_argument("--workdir")
    ap.add_argument("--negative-control", action="store_true")
    ap.add_argument("--partial-fixture")
    ap.add_argument("--base-partial-fixture")
    ap.add_argument("--foreign-v3-partial-fixture")
    ap.add_argument("--child")
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return 0
    failures = []
    check_labels_design(failures)
    with tempfile.TemporaryDirectory(prefix="xhdfe_fes_route_") as tmp:
        root = Path(a.workdir or tmp)
        root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="run_", dir=root))  # new for every run: no file of an earlier run
        module = str(Path(a.module).resolve())
        base = str(Path(a.base_module).resolve()) if a.base_module else None
        rows = campaign(module, base, work, "module", a.negative_control)
        report = {"module": {"|".join(k): v for k, v in rows.items()}, "negative_control": a.negative_control}
        judge(rows, FIELDS, "fit", failures)
        if not a.negative_control:
            report["changes"] = changes(module, work, "fit", failures, FIELDS, base=base)
        # Package E (E2): every design through partial_out() as well.
        if a.partial_fixture:
            fixture = Path(a.partial_fixture).resolve()
            base_fixture = Path(a.base_partial_fixture).resolve() if a.base_partial_fixture else None
            partial = campaign(None, base_fixture, work, "partial", a.negative_control, fixture, base_fixture)
            report["partial"] = {"|".join(k): v for k, v in partial.items()}
            judge(partial, PARTIAL_FIELDS, "partial", failures)
            if not a.negative_control:
                report["partial_changes"] = changes(None, work, "partial", failures, PARTIAL_FIELDS, fixture,
                                                    base_fixture=base_fixture)
                # Package E (volta 3): every row pruned, and the reads across the consumers.
                foreign = Path(a.foreign_v3_partial_fixture).resolve() if a.foreign_v3_partial_fixture else None
                report["total_pruning"] = total_pruning(module, base, fixture, base_fixture, foreign, work, failures)
        (work / "fe_structure_cache_route.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    for f in failures:
        print("FAIL " + f)
    print("FE_STRUCTURE_CACHE_ROUTE_CONTRACT " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

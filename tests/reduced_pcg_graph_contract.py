#!/usr/bin/env python3
"""The automatic SSOR sweeps of the reduced tier with weights, more than three effects and saved effects
(24dec2026, build_graph in src/reduced_schur_ssor.hpp, docs/LICOES_AUDITORIA_244_20261224.md).

Until then they served unweighted fits of three effects alone. The other fits on a panel with few movers took several times
the iterations, or left the tier.

    python3 -I tests/reduced_pcg_graph_contract.py --module <py_hdfe_v11...so> [--jobs 4]

Synthetic data only: matched panels with 5000 firms, 25 % of movers and three to six effects, without weights, with analytic
and with frequency weights; ordinary least squares, instruments and saved effects.

  accuracy   every fit is served by the sweeps (the trace says so), within the limits of the contract of MLSMR at 1e-13 (1e-8
             in b, 1e-7 in the standard errors), and y = xb + effects + residuals;
  rows       the residuals sum to zero, weighted, over each level of each effect;
  threads    1, 2, 4 and 8 threads (and TEST_THREADS): the same bits, effects included;
  declined   the sweeps made to fail in the build, in the solution and in the certificate: the fit of the tier without them,
             bit for bit;
  ring       where the movers go to a neighbouring firm the sweeps converge slowly: they give way within 50 iterations to the
             tier without them (kSsorMost), bit for bit;
  far        weights more than 2^16 apart take the ordinary recurrence.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve()
THREADS = int(os.environ.get("TEST_THREADS", 4))  # of every fit; the batteries of each machine set it
ORDINARY = {"XHDFE_REDUCED_PCG_JOINT": "1"}  # its default, but a setting of the tier made by name keeps the sweeps out


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


slow = load(HERE.with_name("slow_sweep_retry_contract.py"), "slow_sweep_retry_contract")


def cases():
    out = []
    for k in (3, 4, 6):
        for weights in ("", "aw", "fw"):
            for kind in ("ols", "iv", "saved"):
                if (k, weights, kind) != (3, "", "ols"):
                    out.append((k, weights, kind))
    return out


def panel(k, weights, kind, ring=False):
    """Workers of 4 to 9 years; 25 % of them change firm once, to any firm or, in a ring, to one of the next 40. The other
    effects: year, occupation, region, cohort."""
    rng = np.random.default_rng((k, len(weights), len(kind), 24122026))
    workers, firms = 30000, 5000
    years = rng.integers(4, 10, workers)
    worker = np.repeat(np.arange(workers), years)
    year = np.concatenate([np.arange(t) for t in years]) + np.repeat(rng.integers(0, 6, workers), years)
    first = rng.integers(0, firms, workers)
    second = np.where(rng.random(workers) < 0.25, (first + rng.integers(1, 41 if ring else firms, workers)) % firms, first)
    move = np.repeat(rng.integers(1, 4, workers), years)
    firm = np.where(np.concatenate([np.arange(t) for t in years]) < move, first[worker], second[worker])
    n = worker.size
    others = [year, rng.integers(0, 25, n), rng.integers(0, 7, firms)[firm] * 3 + rng.integers(0, 3, n), rng.integers(0, 12, n)]
    fes = [worker, firm, *others][:k]
    keep = np.ones(n, bool)  # no singletons, so that every row is in the sample
    while True:
        alone = keep & np.any([np.bincount(f[keep], minlength=int(f.max()) + 1)[f] == 1 for f in fes], axis=0)
        if not alone.any():
            break
        keep &= ~alone
    fes, firm, n = [f[keep] for f in fes], firm[keep], int(keep.sum())
    effects = sum(rng.normal(size=int(f.max()) + 1)[f] for f in fes)
    x = np.column_stack([effects * 0.3 + rng.normal(size=n), rng.normal(size=n) + 0.2 * rng.normal(size=firms)[firm], rng.normal(size=n)])
    y = x @ [0.5, -0.2, 0.1] + effects + rng.normal(size=n) + 9
    z = None
    if kind == "iv":
        z = rng.normal(size=(n, 2))
        x[:, 2] += 0.6 * z[:, 0] + 0.3 * z[:, 1]
        z = np.asfortranarray(z)
    w = np.exp(0.8 * rng.normal(size=n)) if weights == "aw" else rng.integers(1, 6, n) * 1.0 if weights == "fw" else None
    return dict(y=y, x=np.asfortranarray(x), fes=[np.unique(f, return_inverse=True)[1].astype(np.int32) for f in fes], w=w,
                weights=weights, z=z, options=dict(tol=1e-8, max_iter=20000, num_threads=THREADS, se_type="cluster",
                                                  tolerance_mode="reghdfe-comparable", retain_fes=kind == "saved"))


def child(args):
    module, job, out = load(args.module, "py_hdfe_v11"), json.loads(args.child), {}
    for k, weights, kind in job["cases"]:
        name = f"k={k} {weights or 'unweighted'} {kind}"
        c = panel(k, weights, kind, job.get("ring", False))
        c["options"].update(job.get("options", {}))
        if job.get("far"):
            c["w"] = c["w"] * np.where(np.arange(c["y"].size) == 7, 2.0 ** 18, 1.0)
        print(f"@@ {name}", file=sys.stderr, flush=True)
        reg = slow.fit(module, c)
        print("@@", file=sys.stderr, flush=True)
        entry = dict(bits=slow.bits([reg.coef_, reg.covariance_, reg.residuals_, *(getattr(reg, "fe_effects_", None) or [])]),
                     iterations=int(reg.num_iterations_), method=str(reg.absorption_method_used).split(".")[-1])
        if job.get("reference"):
            r = np.asarray(reg.residuals_)
            w = np.ones(r.size) if c["w"] is None else c["w"]
            entry["distance"] = slow.distance(reg, slow.exact(module, c))
            entry["identity"] = slow.identity(reg, c)
            entry["rows"] = max(float(np.max(np.abs(np.bincount(f, w * r)) / np.maximum(np.bincount(f, w), 1e-300))) for f in c["fes"]) / float(np.std(r))
        out[name] = entry
    Path(args.out).write_text(json.dumps(out))


def run(root, label, module, job, env=None):
    path = Path(root) / f"{label}.json"
    clean = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    clean.update({"OMP_WAIT_POLICY": "passive", "XHDFE_ABSORPTION_CACHE_MODE": "off", "XHDFE_REDUCED_PCG_TRACE": "1", **(env or {})})
    done = subprocess.run([sys.executable, "-B", "-I", str(HERE), "--module", str(module), "--child", json.dumps(job),
                           "--out", str(path)], capture_output=True, text=True, env=clean)
    if done.returncode:
        raise RuntimeError(f"{label}: {done.stderr[-1500:]}")
    fits = json.loads(path.read_text())
    for name, text in re.findall(r"^@@ (.+?)\n(.*?)^@@$", done.stderr, re.M | re.S):
        found = re.findall(r"event=ssor action=(\S+) reason=(\S+).*? iterations=(\d+)", text)
        fits[name]["sweeps"] = [f"{a}/{r}" for a, r, _ in found]
        fits[name]["steps"] = max((int(i) for *_, i in found), default=0)
    return fits


def parent(args):
    checks, failures = 0, []

    def check(ok, text):
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(text)

    everything = cases()
    some = [c for c in everything if c in ((3, "aw", "ols"), (3, "", "saved"), (4, "", "iv"), (6, "fw", "saved"), (4, "aw", "saved"))]
    with tempfile.TemporaryDirectory() as root, ThreadPoolExecutor(args.jobs) as pool:
        def go(label, job, env=None):
            return pool.submit(run, root, label, args.module, job, env)
        parts = [everything[i::4] for i in range(4)]
        accuracy = [go(f"accuracy{i}", dict(cases=p, reference=True)) for i, p in enumerate(parts)]
        threads = {t: go(f"threads{t}", dict(cases=some, options=dict(num_threads=t))) for t in sorted({1, 2, 4, 8} - {THREADS})}
        ordinary = go("ordinary", dict(cases=some), ORDINARY)
        failed = {how: go(how, dict(cases=some), {"XHDFE_TEST_REDUCED_PCG_SSOR_AUTO": how}) for how in ("build", "solve", "certificate")}
        ring = go("ring", dict(cases=some, ring=True)), go("ring_ordinary", dict(cases=some, ring=True), ORDINARY)
        weighted = [c for c in some if c[1]]
        far = go("far", dict(cases=weighted, far=True))

        base = {}
        for part in accuracy:
            base.update(part.result())
        worst = {"distance": 0.0, "identity": 0.0, "rows": 0.0}
        for name, r in base.items():
            check(r["method"] == "reduced_pcg" and r["sweeps"] and all(s == "accepted/none" for s in r["sweeps"]),
                  f"accuracy {name}: {r['method']} {r['sweeps']}")
            check(r["distance"] is not None and r["distance"] <= 1, f"accuracy {name}: {r['distance']} of the limits")
            check(r["identity"] is None or r["identity"] <= 1e-11, f"accuracy {name}: identity {r['identity']}")
            check(r["rows"] <= 1e-7, f"rows {name}: {r['rows']:.1e} of a standard deviation")
            for key in worst:
                worst[key] = max(worst[key], r[key] or 0.0)
        print(f"accuracy: {len(base)} fits, worst {worst['distance']:.1e} of the limits, identity {worst['identity']:.1e}, "
              f"level sums {worst['rows']:.1e} sd", flush=True)
        for t, job in threads.items():
            for name, r in job.result().items():
                check(r["bits"] == base[name]["bits"], f"threads {t} {name}: other bits")
        plain = ordinary.result()
        for name, r in plain.items():
            check(not r["sweeps"], f"declined {name}: the sweeps ran with a setting made by name")
            check(r["iterations"] != base[name]["iterations"], f"declined {name}: the control does not tell the two recurrences apart")
        for how, job in failed.items():
            for name, r in job.result().items():
                check(r["bits"] == plain[name]["bits"], f"declined {how} {name}: not the fit without the sweeps ({r['sweeps']})")
                check(not any(s.startswith("accepted") for s in r["sweeps"]), f"declined {how} {name}: {r['sweeps']}")
        usual = ring[1].result()
        for name, r in ring[0].result().items():
            check(r["sweeps"] and all(s == "fallback/stall" for s in r["sweeps"]) and r["steps"] <= 50, f"ring {name}: {r['sweeps']} {r['steps']}")
            check(r["bits"] == usual[name]["bits"], f"ring {name}: not the fit without the sweeps")
        for name, r in far.result().items():
            check(not any(s.startswith("accepted") for s in r["sweeps"]), f"far {name}: {r['sweeps']}")
    for text in failures:
        print("FAIL", text)
    print(f"reduced_pcg_graph_contract: {checks - len(failures)}/{checks} checks", "PASS" if not failures else "FAIL")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--child")
    parser.add_argument("--out")
    args = parser.parse_args()
    args.module = args.module.resolve()
    if args.child:
        child(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())

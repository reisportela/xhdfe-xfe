#!/usr/bin/env python3
"""Weights of several scales inside the same levels (24dec2026, docs/LICOES_AUDITORIA_244_20261224.md).

The light rows alone then determine some directions of the solution, and the solvers used to stop before those were solved,
in the published 2.43.0 too. Every part runs three times: as the program does it, where the reduced tier serves nearly all
of these fits (Config::weighted_passes and moment_stop in src/reduced_schur_pcg.hpp); without that tier
(XHDFE_REDUCED_PCG_WEIGHTS=0), where HdfeOptions::weight_spread and weighted_rows are the correction; and, as a control,
also without this correction (XHDFE_WEIGHTED_SWEEP_FINISH=0).

    python3 -I tests/weights_far_apart_contract.py --module <py_hdfe_v11...so> [--only auto,effects,...] [--jobs 4]

Synthetic panels of 120 to 260 rows, against the solution in rational arithmetic (weighted_sweep_finish_contract.py, beside
this file). Every fit is within the limits of the contract, 1e-8 in b and 1e-7 in the standard errors, or refused.

Parts:
  auto       the automatic method, weights up to 2^28 apart: one row, half of the units with a regressor that varies in the
             light ones only, one row in each level of both effects, and two heavy blocks that light rows alone connect.
             Further apart than 2^16 no sweep answers;
  effects    effects a thousand times larger than what varies within them;
  loose      tolerance() above the default, where the comparable mode still solves to 1e-9;
  saved      saved effects: y = xb + effects + residuals too, to 1e-11 of the range of y (1e-9 without the tier);
  named      a method asked by name: Gauss-Seidel, symmetric Gauss-Seidel, Jacobi, MLSMR and LSMR.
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

import numpy as np

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("sweep_finish", HERE.with_name("weighted_sweep_finish_contract.py"))
finish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finish)

TIER, SWITCH = "XHDFE_REDUCED_PCG_WEIGHTS", "XHDFE_WEIGHTED_SWEEP_FINISH"
ARMS = {"default": {}, "tier off": {TIER: "0"}, "control": {TIER: "0", SWITCH: "0"}}
SPREAD = 65536.0  # detail::kPlainWeightSpread
SWEEPS = ("gauss_seidel", "symmetric_gauss_seidel", "jacobi")
SEEDS = 24
THREADS = int(os.environ.get("TEST_THREADS", 1))  # of every fit; the batteries of each machine set it
# part: (kind and power of the weights, options of the fit, effects times 1024)
PARTS = {
    "auto": [((kind, power), {}, False) for kind, powers in (("row", (12, 20)), ("half", (14, 20, 24, 28)),
                                                             ("each", (14, 20, 24, 28)), ("blocks", (24, 28)))
             for power in powers],
    "effects": [(("row", power), {}, True) for power in (12, 16, 20)] + [(("blocks", 24), {}, True)],
    "loose": [(("row", power), dict(tol=tol), False) for power in (12, 20) for tol in (1e-7, 1e-4)],
    "saved": [(weights, dict(retain_fes=True), False) for weights in (("row", 12), ("row", 24), ("half", 24), ("each", 24))],
    "named": [((kind, power), dict(absorption_method=method), False)
              for kind, powers, methods in (("row", (4, 12, 20), ("gauss-seidel", "symmetric-gauss-seidel", "jacobi")),
                                            ("half", (24,), ("mlsmr", "lsmr")), ("each", (24,), ("mlsmr", "lsmr")))
              for power in powers for method in methods],
}


def weights_of(rng, kind, power, first, second):
    w, heavy = np.ones(first.size), 2.0 ** power
    if kind == "row":
        w[rng.integers(w.size)] = heavy
    elif kind == "half":
        units = rng.permutation(first.max() + 1)[: (first.max() + 1) // 2]
        w[np.isin(first, units)] = heavy
    elif kind == "each":
        for ids in (first, second):
            for level in range(ids.max() + 1):
                w[rng.choice(np.flatnonzero(ids == level))] = heavy
    else:  # the units with every row in the same half of the second effect
        side = second < (second.max() + 1) // 2
        for unit in range(0, first.max() + 1, 2):
            rows = first == unit
            if side[rows].all() or not side[rows].any():
                w[rows] = heavy
    return w


def child(args):
    module, records = finish.full.load(args.module), {}
    for seed in range(1, SEEDS + 1):
        for number, ((kind, power), options, large) in enumerate(PARTS[args.child]):
            rng, y, x, first, second = finish.tiny(seed)
            if large:
                effect = (np.round(np.random.default_rng((seed, 77)).normal(size=second.max() + 1) * 1024) / 256)[second]
                x, y = x + 1024 * effect[:, None], y + 1024 * effect
            w = weights_of(np.random.default_rng((seed, power, len(kind))), kind, power, first, second)
            fes = [first.astype(np.int32), second.astype(np.int32)]

            def fitted(design, weights, **more):
                reg = module.HdfeRegressor(**{**dict(se_type="cluster", tol=1e-8, max_iter=100000, num_threads=THREADS), **more})
                reg.fit(y, np.asfortranarray(design), fes=fes, weights=weights, clusters=fes[:1])
                return reg, np.sqrt(np.diag(np.asarray(reg.covariance_)))[:2]

            try:
                factor = fitted(x, None)[1] / finish.exact(y, x, first, second, np.ones(y.size))[1]
                if kind == "half":
                    x[w > 1, 1] = 0.0
                b, se = finish.exact(y, x, first, second, w)
            except ZeroDivisionError:  # a regressor that the effects absorb
                continue
            key = f"{kind} 2^{power} {' '.join(map(str, options.values()))} seed {seed} #{number}"
            try:
                reg, got = fitted(x, w, **options)
            except RuntimeError as error:
                records[key] = dict(refused=str(error)[:160])
                continue
            coef, kept = np.asarray(reg.coef_), np.asarray(reg.sample_index_).ravel()  # without the singletons
            records[key] = dict(db=float(np.max(np.abs(coef[:2] - b) / np.maximum(1.0, np.abs(b)))),
                                ds=float(np.max(np.abs(got / (se * factor) - 1.0))),
                                spread=float(w[kept].max() / w[kept].min()),
                                method=str(reg.absorption_method_used).split(".")[-1])
            if options.get("retain_fes"):
                left = (y - x @ coef[:2])[kept] - (coef[2] if coef.size > 2 else 0.0) - sum(map(np.asarray, reg.fe_effects_))
                records[key]["gap"] = float(np.abs(left - np.asarray(reg.residuals_)).max() / np.ptp(y))
    Path(args.output).write_text(json.dumps(records))


def run(root, args, part, arm):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_ABSORPTION_CACHE_MODE": "off", "OMP_WAIT_POLICY": "passive",
                "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", **ARMS[arm]})
    output = Path(root) / f"{part}_{arm.replace(' ', '_')}.json"
    done = subprocess.run([sys.executable, "-B", "-I", str(HERE), "--module", str(args.module), "--child", part, "--output",
                           str(output)], env=env, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{part}: child failed: {done.stderr[-1500:]}")
    return json.loads(output.read_text())


def parent(args):
    import tempfile
    failures = []
    parts = args.only.split(",") if args.only else list(PARTS)

    def outside(r, gap=1e-9):
        return "refused" not in r and (r["db"] > 1e-8 or r["ds"] > 1e-7 or r.get("gap", 0.0) > gap)

    with tempfile.TemporaryDirectory(prefix="weights_far_apart_") as root, ThreadPoolExecutor(args.jobs) as pool:
        jobs = {(part, arm): pool.submit(run, root, args, part, arm) for part in parts for arm in ARMS
                if part != "named" or arm != "tier off"}  # the tier takes no method asked by name
        for part in parts:
            control = jobs[part, "control"].result()
            for arm in [arm for arm in ("default", "tier off") if (part, arm) in jobs]:
                records = jobs[part, arm].result()
                fits = {key: r for key, r in records.items() if "refused" not in r}
                for key in records.keys() - fits.keys():
                    # Sweeps asked by name may be refused, where the control does not have the right answer either.
                    if part != "named" or not ("refused" in control[key] or outside(control[key])):
                        failures.append(f"{part}, {arm}, {key}: refused, {records[key]['refused']}")
                for key, r in fits.items():
                    if outside(r, 1e-11 if arm == "default" else 1e-9):
                        failures.append(f"{part}, {arm}, {key}: b {r['db']:.1e}, SE {r['ds']:.1e}, y left by "
                                        f"{r.get('gap', 0.0):.1e} ({r['method']})")
                    elif part != "named" and r["spread"] > SPREAD and r["method"] in SWEEPS:
                        failures.append(f"{part}, {arm}, {key}: answered by {r['method']}")
                methods = [r["method"] for r in fits.values()]
                served = methods.count("reduced_pcg")
                if part != "named" and (6 * served < 5 * len(fits) if arm == "default" else served):
                    failures.append(f"{part}, {arm}: {served} of {len(fits)} fits by the reduced tier")
                print(f"{part}, {arm}: {len(fits)} fits and {len(records) - len(fits)} refusals, worst b "
                      f"{max(r['db'] for r in fits.values()):.1e} SE {max(r['ds'] for r in fits.values()):.1e} y left by "
                      f"{max(r.get('gap', 0.0) for r in fits.values()):.1e}, by "
                      f"{ {m: methods.count(m) for m in sorted(set(methods))} }", flush=True)
            wrong = sum(map(outside, control.values()))
            if not wrong:
                failures.append(f"{part}: no fit of the control leaves the limits")
            print(f"{part}, control: {wrong} outside and {sum('refused' in r for r in control.values())} refusals", flush=True)
    for message in failures:
        print("FAIL", message)
    print(f"WEIGHTS_FAR_APART_CONTRACT {'FAIL ' + str(len(failures)) if failures else 'PASS'}")
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--only")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--child")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    return child(args) if args.child else parent(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Saved effects of the fits the reduced tier serves (23dec2026, docs/LICOES_RAPIDO_244_20261223.md).

A reghdfe-comparable fit with saved effects ran a sweep that captured them and, when its certificate was above 1e-11,
the reduced tier after it; on a large weakly connected panel the sweep took nearly all the time and its projection was
then discarded. The tier now goes first and hands over the effects that formed its residuals.
XHDFE_SAVEFE_PROJECTION_FIRST, on by default; 0 restores the sweep first.
Since 25dec2026 (docs/LICOES_ATHENA_244_20261225.md) so does the tier's CUDA variant: the effects of a device sweep
could be 1e-4 of the outcome away from those that its residuals ask for.

    python3 -I tests/savefe_tier_effects_contract.py --module <py_hdfe_v11...so> [--base-module <the module before>] \
        [--only same,split,...] [--jobs 3] [--cuda]

Synthetic data only: the random designs of slow_sweep_retry_contract.py without weights, some with 12 or 21 columns, and
a panel in separate components. The parts same and scale repeat them with frequency weights of 1 to 4.

Parts:
  same      with and without saved effects: the same b, V and residuals, bit for bit, wherever the tier serves the fit,
            and y = xb + effects + residuals to rounding unless a recovery completed them to fe_tolerance;
  split     separate components, a region that contains whole firms and a type that contains whole workers: what the
            effects share divides among them as in the sweeps, by the tier and by the MLSMR that finishes the effects
            when the tier fails;
  declined  a tier that fails (three ways): the limits of the contract against the fit without saved effects, and its
            status; no fit refused that the switch at 0 finishes;
  scale     y in units 1e10 times larger, with and without weights: no fit refused that the original units do not refuse,
            the same coefficients in their units, and y = xb + effects + residuals to 1e-9 of the range of y;
  retreat   a recovery that fails leaves the fit of XHDFE_COMPARABLE_FULL_SCOPE=0, bit for bit;
  threads   1, 2, 4 and 8 threads (and TEST_THREADS): the same bits, effects included;
  cache     a fit reads its own entry back, effects included, and never one of the switch at 0 (nor the reverse);
  --cuda    same, split, declined and retreat on the card, with the designs that its variant takes (two to five effects, no
            instruments or groupvar). With weights the sweeps run first, so the iterations of two fits can differ, and the
            tier serves what they leave. There retreat compares within the limits of the contract, because the sweeps
            and LSMR of the card do not repeat their last digits, and both leave out the designs with more than 8 columns:
            the device keeps no effects for them, and the sweeps that recover them do not always converge on these graphs;
  identity  with --base-module: the switches of this round at 0 are the base bit for bit, and so are by default the fits
            without saved effects, xhdfe-fast and explicit methods. The fits whose effects MLSMR finishes are only close:
            it starts now from where the sweeps stopped, and leaves the shared part where they do.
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
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SWITCH = "XHDFE_SAVEFE_PROJECTION_FIRST"
OFF = {SWITCH: "0"}
# The changes of the same round, and of the next one, with a switch and a test of their own.
APART = {"XHDFE_SLOW_SWEEP_RETRY": "0", "XHDFE_REDUCED_PCG_JOINT_NULL": "0", "XHDFE_REDUCED_PCG_FIXED_LOOPS": "0",
         "XHDFE_REDUCED_PCG_JOINT_BLOCKS": "0", "XHDFE_REDUCED_PCG_NARROW": "0", "XHDFE_FUSED_PASSES": "0"}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


slow = load(HERE / "slow_sweep_retry_contract.py", "slow_sweep_retry_contract")


def nested(effects):
    """One connected panel of workers and firms, with the region of each firm, the type of each worker, both and years."""
    rng = np.random.default_rng(700 + effects)
    n = 6000
    w, firm = rng.integers(0, 900, n), rng.integers(0, 90, n)
    fes = [w, firm, firm // 9, w % 3, 10 * (w % 3) + firm // 9, rng.integers(0, 7, n)][:effects]
    x = rng.normal(size=(n, 3)) + (firm // 9)[:, None]
    y = x @ [.5, -.25, .1] + firm // 9 - 2.0 * (w % 3) + rng.normal(size=900)[w] + rng.normal(size=90)[firm] + rng.normal(size=n)
    return dict(seed=-10 - effects, kind="nested", y=y, x=np.asfortranarray(x), fes=[f.astype(np.int32) for f in fes], w=None, weights="",
                z=None, options=dict(tol=1e-8, max_iter=20000, num_threads=slow.THREADS or 2, retain_fes=True, se_type="cluster"))


def islands(effects):
    """A well connected panel in four separate components, with 2 to 6 effects."""
    rng = np.random.default_rng(900 + effects)
    n = 6000
    block = rng.integers(0, 4, n)
    w, firm = block * 200 + rng.integers(0, 200, n), block * 30 + rng.integers(0, 30, n)
    fes = [w, firm, rng.integers(0, 9, n), rng.integers(0, 5, n), firm // 3, rng.integers(0, 4, n)][:effects]
    x = rng.normal(size=(n, 3)) + block[:, None]
    y = x @ [.5, -.25, .1] + 3 * block + rng.normal(size=800)[w] + rng.normal(size=120)[firm] + rng.normal(size=n)
    return dict(seed=-effects, kind="islands", y=y, x=np.asfortranarray(x), fes=[f.astype(np.int32) for f in fes], w=None, weights="",
                z=None, options=dict(tol=1e-8, max_iter=20000, num_threads=slow.THREADS or 2, retain_fes=True, se_type="cluster"))


def design(seed):
    if seed < 0:
        return islands(-seed) if seed > -10 else nested(-10 - seed)
    c = slow.case(seed)
    if seed % 5 == 0 and c["z"] is None:
        rng = np.random.default_rng(seed)
        more = rng.normal(size=(c["y"].size, 9 if seed % 10 else 18)) * float(np.std(c["x"]))
        c["x"] = np.asfortranarray(np.column_stack([c["x"][:, :1], more]))
    c["w"], c["weights"] = None, ""
    c["options"].update(retain_fes=True, max_iter=20000)
    return c


def card_takes(seed):
    c = design(seed)
    return c["z"] is None and len(c["fes"]) <= 5 and not c["options"].get("groupvar")


def method(reg):
    return str(reg.absorption_method_used).split(".")[-1]


def child(args):
    module, job, out = load(args.module, "py_hdfe_v11"), json.loads(args.child), {}
    for seed in job["seeds"]:
        c, changes = design(seed), job.get("changes", {})
        if job.get("weights"):
            c["w"], c["weights"] = np.random.default_rng(abs(seed)).integers(1, 5, c["y"].size) * 1.0, "fw"
        if job.get("weights") == 2:  # 2^18 apart
            c["w"], c["weights"] = np.exp2(6 * c["w"]) + c["w"], "aw"
        c["y"] = c["y"] * job.get("scale", 1.0)
        try:
            reg = slow.fit(module, c, **changes)
        except RuntimeError as error:
            out[seed] = dict(bits=str(error)[:60], refusal=str(error)[:160])
            continue
        r = dict(bits=slow.bits([reg.coef_, reg.covariance_, reg.residuals_, *(getattr(reg, "fe_effects_", None) or [])]),
                 b=np.asarray(reg.coef_).tolist(), se=np.asarray(reg.stderr_).tolist(), method=method(reg),
                 iterations=int(reg.num_iterations_), status=int(reg.reduced_pcg_status_), recovery=int(reg.fe_recovery_iterations_),
                 cache_hit=bool(reg.reduced_pcg_cache_hit_) or reg.reduced_pcg_reason_ == "cache",
                 what=f"{c['kind']} n={c['y'].size} k={len(c['fes'])} p={c['x'].shape[1]}{' iv' if c['z'] is not None else ''}")
        if job["kind"] == "pair":  # the same fit without saved effects
            c["options"]["retain_fes"] = False
            try:
                plain = slow.fit(module, c, **changes)
            except RuntimeError as error:
                out[seed] = {**r, "plain": dict(refusal=str(error)[:160])}
                continue
            c["options"]["retain_fes"] = True
            same = all(np.array_equal(np.asarray(getattr(reg, v)), np.asarray(getattr(plain, v)), equal_nan=True)
                       for v in ("coef_", "covariance_", "residuals_"))
            s = np.asarray(plain.stderr_)
            r.update(plain=dict(method=method(plain), iterations=int(plain.num_iterations_), status=int(plain.reduced_pcg_status_)),
                     same=same, identity=slow.identity(reg, c), distance=slow.distance(reg, plain),
                     fe_tolerance=c["options"].get("fe_tolerance", 1e-6) / float(np.ptp(c["y"])),
                     perfect=bool(np.all(s <= 1e-9 * np.maximum(1e-300, np.abs(np.asarray(plain.coef_))))))
        elif job["kind"] == "scale":
            r["identity"] = slow.identity(reg, c)
        elif job["kind"] == "effects":
            r["effects"] = [np.asarray(v).tolist() for v in reg.fe_effects_]
        out[seed] = r
    Path(args.out).write_text(json.dumps(out))


def run(root, label, module, job, env=None):
    path = Path(root) / f"{label}.json"
    clean = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    clean.update(OMP_WAIT_POLICY="passive", **(env or {}))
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

    parts = args.only.split(",") if args.only else ["same", "split", "declined", "retreat"] if args.cuda else [
        "same", "split", "declined", "scale", "retreat", "threads", "cache", "identity"]
    few = [s for s in [*range(args.first, args.first + 24), -2, -4]
           if not args.cuda or card_takes(s) and design(s)["x"].shape[1] <= 8]
    card = {"XHDFE_GPU_BACKEND": "cuda"} if args.cuda else {}
    sweep = {**OFF, **APART, **({"XHDFE_CUDA_FINISH": "0"} if args.cuda else {})}  # the capturing sweep, published
    with tempfile.TemporaryDirectory(prefix="savefe_tier_") as root, ThreadPoolExecutor(args.jobs) as pool:
        def go(label, job, env=None, module=None):
            return pool.submit(run, root, label, module or args.module, job, {**card, **(env or {})})
        if "same" in parts:
            blocks = [list(range(args.first + 40 * i, args.first + 40 * (i + 1))) for i in range(6)] + [[-2, -3, -4, -5, -6]]
            if args.cuda:
                blocks = [[s for s in b if card_takes(s)] for b in blocks]
            jobs = [go(f"s{i}", dict(kind="pair", seeds=b)) for i, b in enumerate(blocks)]
            weighted = [go(f"sw{i}", dict(kind="pair", seeds=b, weights=1)) for i, b in enumerate(blocks[-4:])]
            weighted += [go("apart", dict(kind="pair", seeds=blocks[-2], weights=2))] if args.cuda else []
            served, completed, worst, on_top = 0, 0, 0.0, 0
            for seed, r, swept in ((s, r, args.cuda and job in weighted) for job in jobs + weighted for s, r in job.result().items()):
                plain = r.get("plain", {})
                if "refusal" in r or "refusal" in plain:
                    check("refusal" in r and "refusal" not in plain or "refusal" in plain, f"same {seed}: {r}")
                    continue
                if plain["method"] == "reduced_pcg":
                    served += 1
                    on_top += swept
                    check(r["same"] and r["method"] == "reduced_pcg" and (swept or r["iterations"] == plain["iterations"]),
                          f"same {seed} {r['what']}: {r['method']} {r['iterations']} it against {plain}")
                    if r["identity"] is not None:
                        completed += r["recovery"] > 0
                        worst = max(worst, r["identity"] if not r["recovery"] else 0.0)
                        limit = 1e-10 if not r["recovery"] else max(1e-10, 20 * r["fe_tolerance"])
                        check(r["identity"] <= limit, f"same {seed} {r['what']}: identity {r['identity']:.1e} above {limit:.1e}")
            check(served - on_top >= (50 if args.cuda else 150), f"same: only {served - on_top} fits served by the tier")
            check(not args.cuda or on_top >= 10, f"same: only {on_top} weighted fits served by the tier")
            print(f"same: {served} fits served by the tier; {completed} completed by a recovery; "
                  f"identity of the others to {worst:.1e} of the range of y", flush=True)
        if "split" in parts:
            seeds = [s for s in [*(-k for k in range(2, 7)), *(-10 - k for k in range(3, 7))] if not args.cuda or card_takes(s)]
            job = dict(kind="effects", seeds=seeds, changes=dict(fe_tolerance=1e-10, tol=1e-10))
            sweeps, worst = go("e_off", job, sweep), 0.0
            for label, env in (("tier", {}), ("declined", {"XHDFE_TEST_REDUCED_PCG_DECLINE": "iterate"})):
                for seed, r in go(f"e_{label}", job, env).result().items():
                    check(label != "tier" or r["method"] == "reduced_pcg", f"split {seed}: {r['method']}")
                    gap = max(float(np.max(np.abs(np.subtract(u, v)))) for u, v in zip(r["effects"], sweeps.result()[seed]["effects"]))
                    worst = max(worst, gap)
                    check(gap <= 1e-7, f"split {label} {seed}: the effects differ by {gap:.1e} from those of the sweeps")
            print(f"split: effects within {worst:.1e} of those of the sweeps", flush=True)
        if "declined" in parts:
            for stage in ("iterate", "certificate", "bad_alloc"):
                env = {"XHDFE_TEST_REDUCED_PCG_DECLINE": stage}
                got = go(f"d_{stage}", dict(kind="pair", seeds=few), env)
                want = go(f"o_{stage}", dict(kind="plain", seeds=few), {**env, **OFF})
                for seed, r in got.result().items():
                    if "refusal" in r or "refusal" in r["plain"]:
                        check("refusal" in want.result()[seed], f"declined {stage} {seed}: {r}")
                        continue
                    check(r["status"] == r["plain"]["status"], f"declined {stage} {seed}: status {r['status']} against {r['plain']}")
                    check(r["perfect"] or r["distance"] is None or r["distance"] <= 1,
                          f"declined {stage} {seed} {r['what']}: {r['distance']} of the limits")
            print("declined: done", flush=True)
        if "scale" in parts:
            seeds, many, worst = [s for s in few if s > 0] + [-2, -3, -4, -5, -12, -13, -14], 0, 0.0
            for weights in (0, 1):
                one, big = (go(f"u_{weights}_{k}", dict(kind="scale", seeds=seeds, weights=weights, scale=k)) for k in (1.0, 1e10))
                for seed, a in one.result().items():
                    b = big.result()[seed]
                    if "refusal" in a:
                        continue
                    check("refusal" not in b, f"scale {weights} {seed}: {b}")
                    if "refusal" in b or not np.all(np.asarray(a["se"]) > 1e-9 * np.abs(a["b"])):
                        continue
                    gap_b = np.abs(np.asarray(b["b"]) / 1e10 - a["b"]) / np.maximum(1, np.abs(a["b"]))
                    gap_se = np.abs(np.asarray(b["se"]) / 1e10 / a["se"] - 1)
                    many, worst = many + 1, max(worst, b["identity"] or 0.0)
                    check(gap_b.max() <= 1e-8 and gap_se.max() <= 1e-7 and (b["identity"] or 0.0) <= 1e-9,
                          f"scale {weights} {seed} {b['what']}: b {gap_b.max():.1e}, SE {gap_se.max():.1e}, identity {b['identity']}")
            print(f"scale: {many} fits in units 1e10 times larger; identity to {worst:.1e} of the range of y", flush=True)
        if "retreat" in parts:
            job = dict(kind="plain", seeds=few)
            a = go("r_fail", job, {"XHDFE_TEST_FULL_SCOPE_RECOVERY_FAIL": "1"})
            b = go("r_want", job, {"XHDFE_CUDA_FINISH" if args.cuda else "XHDFE_COMPARABLE_FULL_SCOPE": "0"})
            for seed, r in a.result().items():
                want = b.result()[seed]
                close = args.cuda and "b" in r and "b" in want and np.allclose(r["b"], want["b"], rtol=0, atol=1e-8)
                check(r["bits"] == want["bits"] or close, f"retreat {seed}: {r} against {want}")
            print("retreat: done", flush=True)
        if "threads" in parts:
            jobs = {t: go(f"t{t}", dict(kind="plain", seeds=few, changes=dict(num_threads=t))) for t in slow.TEAMS}
            for seed, one in jobs[1].result().items():
                for t in slow.TEAMS[1:]:
                    r = jobs[t].result()[seed]
                    check(one.get("method") != "reduced_pcg" or r["bits"] == one["bits"], f"threads {t} {seed}: {r} against {one}")
            print("threads: done", flush=True)
        if "cache" in parts:
            seeds = [s for s in few if s % 4 == 0]
            job = dict(kind="plain", seeds=seeds)
            fresh = {"on": go("c_on", job, {"XHDFE_ABSORPTION_CACHE_MODE": "off"}).result(),
                     "off": go("c_off", job, {**OFF, "XHDFE_ABSORPTION_CACHE_MODE": "off"}).result()}

            def cached(seed):
                out = []
                for writer, env in (("on", {}), ("off", OFF)):
                    path = Path(root) / f"{seed}_{writer}.cache"
                    one, where = dict(kind="plain", seeds=[seed]), {"XHDFE_ABSORPTION_CACHE": str(path)}
                    first = run(root, f"c_{seed}_{writer}", args.module, one, {**env, **where, "XHDFE_ABSORPTION_CACHE_MODE": "write"})[seed]
                    if not path.exists():
                        out += [] if "refusal" in first else [f"cache {seed}: {writer} wrote nothing"]
                        continue
                    for reader, other in (("on", {}), ("off", OFF)):
                        got = run(root, f"c_{seed}_{writer}_{reader}", args.module, one,
                                  {**other, **where, "XHDFE_ABSORPTION_CACHE_MODE": "read"})[seed]
                        if reader == writer and (got["bits"] != first["bits"] or not got["cache_hit"]):
                            out.append(f"cache {seed}: {writer} did not read its entry back: {got} against {first}")
                        if reader != writer and got["cache_hit"]:
                            out.append(f"cache {seed}: {writer}'s entry read by {reader}")
                    # A configured cache keeps the runs product out, as in a fit without saved effects: b still agrees.
                    if fresh[writer][seed].get("method") != first.get("method"):
                        out.append(f"cache {seed}: {writer} {first.get('method')} against {fresh[writer][seed].get('method')}")
                return out

            for messages in pool.map(cached, seeds):
                check(not messages, "; ".join(messages))
            print("cache: done", flush=True)
        if "identity" in parts and args.base_module:
            seeds, close = list(range(args.first + 1000, args.first + 1060)) + [-2, -3, -5], 0
            for label, job, env, base in (
                    ("switches at 0", {}, {**OFF, **APART}, {}),
                    ("without saved effects", dict(changes=dict(retain_fes=False)), {}, {}),
                    ("fast", dict(changes=dict(tolerance_mode="xhdfe-fast")), {}, {}),
                    ("gauss-seidel", dict(changes=dict(absorption_method="gauss-seidel")), {}, {}),
                    ("weights, switches at 0", dict(weights=1),
                     {**OFF, **APART, "XHDFE_WEIGHTED_SWEEP_FINISH": "0", "XHDFE_REDUCED_PCG_WEIGHTS": "0"},
                     {"XHDFE_WEIGHTED_SWEEP_FINISH": "0"})):
                job = dict(kind="plain", seeds=seeds, **job)
                # the later switches off on both sides: a base without one of them ignores it
                a = go(f"i_{label[:7]}", job, {**APART, **env})
                b = go(f"b_{label[:7]}", job, {**APART, **base}, args.base_module)
                for seed in seeds:
                    x, y = a.result()[seed], b.result()[seed]
                    if x["bits"] == y["bits"] or not np.all(np.asarray(y.get("se", 1.0)) > 1e-9 * np.abs(y.get("b", 0.0))):
                        continue  # the same, or a fit without noise, whose standard errors are rounding
                    gap_b, gap_se = (np.abs(np.subtract(x.get(v, 9.0), y.get(v, 0.0))) /
                                     np.maximum(1e-300 if v == "se" else 1, np.abs(y.get(v, 1.0))) for v in ("b", "se"))
                    finished = env and min(x.get("recovery", 0), y.get("recovery", 0)) > 0 and x["iterations"] == y["iterations"]
                    close += bool(finished)
                    check(finished and gap_b.max() <= 1e-9 and gap_se.max() <= 1e-9, f"identity {label} {seed}: {x} against {y}")
            print(f"identity: {len(seeds)} fits by five routes, {close} of them with effects that MLSMR finished", flush=True)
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
    p.add_argument("--first", type=int, default=30000)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--child")
    p.add_argument("--out")
    args = p.parse_args()
    if args.child:
        child(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())

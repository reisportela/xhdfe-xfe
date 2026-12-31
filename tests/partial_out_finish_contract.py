#!/usr/bin/env python3
"""partial_out() takes the route of the automatic fit (25dec2026, docs/LICOES_ATHENA_244_20261225.md).

xfepout and R's xhdfe_demean() published every certified sweep of partial_out(). On weakly connected data the regression on
their columns was up to 4e-7 from the right coefficient and 5e-7, in relative terms, from the right standard error, and some
panels that xhdfe solves in a few iterations were refused. A call that names no method now goes to the reduced system first,
as xhdfe does, and sweeps that still run end by the rule of xhdfe's retry. XHDFE_PARTIAL_OUT_FINISH=0 restores the sweeps.

    python3 -B tests/partial_out_finish_contract.py --fixture BIN [--base-fixture BIN] [--cuda] [--panels 160] [--jobs 6]

BIN is tests/partial_out_finish_fixture.cpp built against the library under test; the base fixture, against the library
before the change. Synthetic data only: the random panels of slow_sweep_retry_contract.py. The reference is MLSMR on the CPU
at 1e-13, which that contract holds to a dense solution. Parts:
  accuracy   by default, as xfepout and as R call it: b within 1e-8 and clustered standard errors within 1e-7, and no refusal
             of a panel that MLSMR solves (a few, with weights 1e8 apart, no method does). With the reduced system off the
             sweeps end by the retry's rule, which lets a short sweep below 1e-11 stand: at most two panels outside, as in
             xhdfe. With the switch at 0 more are outside or refused (a control);
  fallback   a retry that fails or throws leaves the sweep that the switch at 0 publishes: bit for bit on the CPU; on the card, no
             refusal that the switch at 0 never makes. The card's sweeps are not repeatable (on one panel the same call, with the
             switch at 0 or not, stops after 485 iterations or goes past 1000), so such a panel is run three times more;
  identity   (CPU, with --base-fixture) the switch at 0, and explicit methods by default, are the base bit for bit;
  cache      (CPU) an entry is read back with its digest, and never by the other setting of the switch, nor between a call that
             names no method and absorptionmethod(auto): their sweeps differ.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_sweep_retry_contract as retry  # noqa: E402

THREADS = int(os.environ.get("TEST_THREADS", 2))
OFF, SWEEPS = {"XHDFE_PARTIAL_OUT_FINISH": "0"}, {"XHDFE_REDUCED_PCG": "0"}
failures = []


def check(ok, text):
    print(("ok    " if ok else "FAIL  ") + text, flush=True)
    if not ok:
        failures.append(text)


def panels(count):
    """The columns, weights and effects of the random fits; xfepout has rows of positive weight only."""
    out = []
    for seed in [*retry.FOUND, *range(count)]:
        c = retry.case(seed)
        if len(c["fes"]) < 2 or c["options"]["tol"] > 1e-8:
            continue
        use = np.ones(c["y"].size, bool) if c["w"] is None else c["w"] > 0
        fes = [np.unique(f[use], return_inverse=True)[1].astype("<i4") for f in c["fes"]]
        out.append(dict(seed=seed, y=c["y"][use], x=c["x"][use], fes=fes, w=None if c["w"] is None else c["w"][use],
                        fw=c["weights"] == "fw", tol=c["options"]["tol"]))
    return out


def write(path, cases):
    with open(path, "wb") as f:
        for c in cases:
            np.array([c["y"].size, c["x"].shape[1], len(c["fes"]), c["w"] is not None, c["fw"]], "<i4").tofile(f)
            np.array([c["tol"]]).tofile(f)
            c["y"].tofile(f)
            f.write(c["x"].tobytes("F"))
            if c["w"] is not None:
                c["w"].astype("<f8").tofile(f)
            for e in c["fes"]:
                e.tofile(f)


def run(fixture, folder, cases, call="xfepout", device="cpu", tol=None, threads=THREADS, max_iter=20000, **settings):
    """One process for all the panels: the fields of each line and the columns of each accepted call."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_"))}
    env.update(XHDFE_GPU_BACKEND=device, XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_FE_STRUCTURE_MODE="off", XHDFE_MOBILITY_MODE="off",
               OMP_WAIT_POLICY="passive")
    env.update(settings)
    folder = Path(tempfile.mkdtemp(dir=folder))
    data, columns = folder / "panels.bin", folder / "columns.bin"
    write(data, cases)
    done = subprocess.run([str(fixture), str(data), str(columns), str(threads), call, str(max_iter), *([] if tol is None else [repr(tol)])],
                          env=env, capture_output=True, text=True, timeout=1800, cwd=folder)
    lines = [l for l in done.stdout.splitlines() if l.startswith("PANEL ")]
    if done.returncode or len(lines) != len(cases):
        raise SystemExit(f"FAIL: the fixture ended with {done.returncode} after {len(lines)} panels\n{done.stderr[-2000:]}")
    out = []
    with open(columns, "rb") as f:
        for line, c in zip(lines, cases):
            r = {"refused": line.split(" refused=")[1]} if " refused=" in line else dict(re.findall(r" (\w+)=(\S+)", line))
            if "refused" not in r:
                n, k = c["x"].shape
                r["columns"] = np.fromfile(f, "<f8", n * (k + 1)).reshape(k + 1, n)
            out.append(r)
    return out


def distance(r, exact, c):
    """The larger deviation of b and of its clustered standard errors from the reference, each over its limit."""
    w = np.ones(c["y"].size) if c["w"] is None else c["w"]
    keep = []
    for j in range(1, exact.shape[0]):  # the regressors that the effects and those before leave something of
        v = exact[j] * np.sqrt(w)
        if keep:
            q = (exact[keep] * np.sqrt(w)).T
            v = v - q @ np.linalg.lstsq(q, v, rcond=None)[0]
        if np.linalg.norm(v) > 1e-6 * np.linalg.norm(c["x"][:, j - 1] * np.sqrt(w)):
            keep.append(j)
    if not keep:
        return None

    def fit(m):
        x, y = m[keep].T, m[0]
        bread = np.linalg.inv((x * w[:, None]).T @ x)
        b = bread @ (x.T @ (w * y))
        score = x * (w * (y - x @ b))[:, None]
        sums = np.column_stack([np.bincount(c["fes"][0], s) for s in score.T])
        return b, np.sqrt(np.diag(bread @ (sums.T @ sums) @ bread)), np.linalg.norm(np.sqrt(w) * (y - x @ b)) / np.linalg.norm(np.sqrt(w) * c["y"])
    (b, se, _), (b0, se0, left) = fit(r["columns"]), fit(exact)
    if left < 1e-7:
        return None  # a perfect fit: its standard errors are rounding
    return max(np.max(np.abs(b - b0) / np.maximum(1, np.abs(b0))) / retry.LIMIT_B, np.max(np.abs(se / se0 - 1)) / retry.LIMIT_SE)


def refused_every_time(got, off, again, runs=3):
    """The panels that `got` refuses and `off` does not, here and in each of `runs` more: again(panels) gives both once more."""
    own = [i for i, (r, o) in enumerate(zip(got, off)) if "refused" in r and "refused" not in o]
    for _ in range(runs):
        if own:
            own = [i for i, r, o in zip(own, *again(own)) if "refused" in r and "refused" not in o]
    return own


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", required=True, type=Path)
    p.add_argument("--base-fixture", type=Path)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--panels", type=int, default=160)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    a.fixture = a.fixture.resolve()
    cases = panels(a.panels)
    few = cases[:40]  # for the card, where an iteration takes about as long on any small panel, and for the base
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(a.jobs) as pool:
        tmp = Path(tmp)

        def arm(call="xfepout", device="cpu", fixture=a.fixture, some=cases, max_iter=20000, **more):
            return pool.submit(run, fixture, tmp, some, call, device, max_iter=max_iter, **more)
        reference = arm("mlsmr", tol=1e-13)
        short = dict(max_iter=1000)  # the sweeps of the switch at 0 can go on for tens of thousands
        plan = {}
        for device in ("cpu", "cuda") if a.cuda else ("cpu",):
            where = dict(device=device, some=cases if device == "cpu" else few)
            plan[device] = dict(
                off=arm(**where, **short, **OFF),
                routes=[(call, settings, allowed, arm(call, **where, **settings)) for call, settings, allowed in
                        (("xfepout", {}, 0), ("auto", {}, 0), ("xfepout", SWEEPS, 2))],
                failed=[(name, arm(**where, **short, **SWEEPS, **{name: "1"})) for name in (retry.FAIL, retry.THROW)])
        # absorptionmethod(auto) picks Jacobi on the card with three effects or more and two threads for each.
        jacobi = arm("auto", "cuda", some=few, threads=12, **SWEEPS) if a.cuda else None
        same = [(call, settings, arm(call, some=few, **short, **settings), arm(call, fixture=a.base_fixture.resolve(), some=few, **short))
                for call, settings in (("xfepout", OFF), ("auto", OFF), ("symmetric", {}), ("mlsmr", {}))] if a.base_fixture else []
        exact = reference.result()

        def outside(got):
            far = [distance(r, e["columns"], c) for r, e, c in zip(got, exact, cases) if "refused" not in r and "refused" not in e]
            return (sum(d is not None and not d <= 1 for d in far), max(d for d in far if d is not None),
                    sum("refused" in r and "refused" not in e for r, e in zip(got, exact)))
        for device, arms in plan.items():
            off = arms["off"].result()
            n, _, refused = outside(off)
            check(n >= 3, f"{device}, the switch at 0: {n} of {len(off)} panels outside the limits, {refused} refused within 1000 iterations")
            for call, settings, allowed, got in arms["routes"]:
                got, name = got.result(), f"{device}, {call}{', the reduced system off' if settings else ''}"
                n, worst, refused = outside(got)
                check(n <= allowed and refused == 0, f"{name}: {n} outside the limits, {refused} refused, the worst at {worst:.2g} of a limit")
                check(all(r["gpu"] == str(int(device == "cuda")) for r in got if "refused" not in r), f"{name}: every panel on the {device}")
                check(all((r["mlsmr"] == "1") == (r["method"] in "56") for r in got if "refused" not in r), f"{name}: the mark of LSMR and MLSMR is theirs")
            for failure, got in arms["failed"]:
                got = got.result()
                if device == "cpu":
                    check(all(r.get("digest") == o.get("digest") for r, o in zip(got, off) if o.get("method") != "6"),
                          f"cpu, {failure}: the sweeps of the switch at 0, bit for bit")
                else:
                    def again(which):
                        both = [arm(device=device, some=[few[i] for i in which], **short, **settings)
                                for settings in ({**SWEEPS, failure: "1"}, OFF)]
                        return [f.result() for f in both]
                    own = refused_every_time(got, off, again)
                    check(not own, f"cuda, {failure}: no refusal of its own")
        if jacobi:
            got = jacobi.result()
            n, worst, refused = outside(got)
            left = sum(r.get("primary") == "3" and r["status"] == "4" for r in got)
            check(n <= 2 and refused == 0 and left, f"cuda, Jacobi: {n} outside the limits, {refused} refused, the worst at {worst:.2g} of a limit, {left} left early")
        for call, settings, new, old in same:
            check(all(r.get("digest") == o.get("digest") for r, o in zip(new.result(), old.result())),
                  f"cpu, {call}{', the switch at 0' if settings else ''}: the base, bit for bit")
        for name, settings, c in (("by default", {}, cases[2]), ("the reduced system off", SWEEPS, cases[5])):
            entry = dict(XHDFE_ABSORPTION_CACHE=str(tmp / f"{len(settings)}.cache"), XHDFE_ABSORPTION_CACHE_MODE="auto")
            first, again, other, back = (arm(some=[c], **entry, **more).result()[0] for more in (settings, settings, OFF, settings))
            check(first["hit"] == "0" and again["hit"] == "1" and all(again[k] == first[k] for k in ("digest", "method", "iterations")),
                  f"cache, {name}: read back by the same setting")
            check(other["hit"] == "0" and back["digest"] == first["digest"], f"cache, {name}: not read by the other")
            by_name, again = (arm(call, some=[c], **entry, **settings).result()[0] for call in ("auto", "xfepout"))
            check(by_name["hit"] == again["hit"] == "0", f"cache, {name}: absorptionmethod(auto) by name has an entry of its own")
    print("PARTIAL_OUT_FINISH_CONTRACT " + ("PASS" if not failures else f"FAIL ({len(failures)})"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

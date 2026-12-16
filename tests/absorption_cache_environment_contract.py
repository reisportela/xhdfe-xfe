#!/usr/bin/env python3
"""Package C (14dec2026): the XHDFE_ environment in the absorption-cache key (offline; synthetic data).

A fit without RuntimeControls (Python, R, xfepout) reads its switches from the process environment. The key of
its absorption cache mixes in the XHDFE_ variables it finds, except the paths and modes of the caches and of the
mobility profile, trace, debug and diagnostic switches, test switches and the switches the key already represents;
with none of the others set the key is the key of before. One fresh process per fit:

  1. a record written with the default environment is read back with the default environment (a hit), and with an
     excluded variable set (XHDFE_SCHWARZ_DIAG=1, a trace switch): a hit; package E (volta 2) adds, one at a time,
     the three switches of package E excluded from the key, each set to its off value (XHDFE_FE_CACHE_CONTIGUOUS_READ,
     XHDFE_FE_CACHE_FILTER_TEAM, XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL): a hit each;
  2. with XHDFE_GATE_KRYLOV=0 set (a switch of the automatic gate) the same record is not read: a miss, and the fit
     runs and writes under its own key; the miss and the hit give the same coefficients here (the gate is closed
     on these data), so only the key decides.

Every case above sets XHDFE_AUTO_TEAM_COORDINATION=0, so its summary is never empty. Package D (round 07): with
--base-module (a module without the summary), the empty summary is shown too: with only excluded variables set
(the default team registry is then in use, as in any plain fit), the module under test and the base module write
the same key words (bytes 32-63), and each reads the other's record (a hit).

    python3 -B tests/absorption_cache_environment_contract.py --module CPU.so [--base-module BASE.so] [--workdir DIR]

Exit 0 PASS, 1 FAIL. --workdir keeps the files; without it a temporary folder is used.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def child(spec):
    import numpy as np
    c = json.loads(spec)
    loader = importlib.util.spec_from_file_location("py_hdfe_v11", c["module"])
    core = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(core)
    rng = np.random.default_rng(20261214)
    n = 4000
    worker = rng.integers(0, 400, n).astype(np.int32)
    firm = rng.integers(0, 50, n).astype(np.int32)
    x = rng.normal(size=(n, 2)) + rng.normal(size=400)[worker, None]
    y = x.sum(axis=1) + rng.normal(size=400)[worker] + rng.normal(size=50)[firm] + rng.normal(size=n)
    model = core.HdfeRegressor(num_threads=2)
    model.fit(y, x, [worker, firm])
    print("RESULT " + json.dumps(dict(b=[float.hex(float(v)) for v in np.asarray(model.coef_)],
                                      method=int(model.absorption_method_used))), flush=True)


def run(module, cache, mode, extra, coordination=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_MOBILITY_MODE="off", XHDFE_FE_STRUCTURE_MODE="off",
               XHDFE_DEBUG_SOLVER="1", OMP_WAIT_POLICY="passive",
               XHDFE_ABSORPTION_CACHE=str(cache), XHDFE_ABSORPTION_CACHE_MODE=mode)
    if coordination:
        env["XHDFE_AUTO_TEAM_COORDINATION"] = "0"
    env.update(extra)
    done = subprocess.run([sys.executable, "-B", "-I", __file__, "--child", json.dumps(dict(module=module))],
                          env=env, capture_output=True, text=True, timeout=600)
    rows = [json.loads(l[7:]) for l in done.stdout.splitlines() if l.startswith("RESULT ")]
    if not rows:
        return dict(crash=done.stderr[-600:])
    row = rows[0]
    row["hits"] = sum(1 for l in done.stderr.splitlines() if l.startswith("xhdfe solver:") and "cache_hit=1" in l)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module")
    ap.add_argument("--base-module")
    ap.add_argument("--workdir")
    ap.add_argument("--child")
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return 0
    failures = []
    with tempfile.TemporaryDirectory(prefix="xhdfe_env_key_") as tmp:
        work = Path(a.workdir or tmp)
        work.mkdir(parents=True, exist_ok=True)
        cache = work / "environment_key.cache"
        module = str(Path(a.module).resolve())
        cases = [("write", "write", {}, 0), ("default", "read", {}, 1),
                 ("excluded_trace", "read", {"XHDFE_SCHWARZ_DIAG": "1"}, 1)]
        # Package E (volta 2): its switches excluded from the key (kExcluded), one per fit.
        cases += [(f"excluded_{name.lower()}", "read", {name: "0"}, 1)
                  for name in ("XHDFE_FE_CACHE_CONTIGUOUS_READ", "XHDFE_FE_CACHE_FILTER_TEAM",
                               "XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL")]
        cases += [("gate_switch", "read", {"XHDFE_GATE_KRYLOV": "0"}, 0)]
        rows = {}
        for name, mode, extra, hits in cases:
            rows[name] = r = run(module, cache, mode, extra)
            print(f"{name}: hits {r.get('hits')} method {r.get('method')}", flush=True)
            if "crash" in r or r.get("hits") != hits:
                failures.append(f"{name}: want {hits} hit(s), got {r}")
        if a.base_module:
            # Package D (round 07): the empty summary. Only excluded variables are set (the cache path and mode,
            # the backend, the profile and structure modes, the solver trace): both modules write the same key
            # words, and each hits the other's record.
            base = str(Path(a.base_module).resolve())
            files = {who: work / f"empty_summary_{who}.cache" for who in ("module", "base")}
            for who, path in (("module", module), ("base", base)):
                rows[f"empty_{who}_write"] = r = run(path, files[who], "write", {}, coordination=False)
                if "crash" in r or r.get("hits") != 0:
                    failures.append(f"empty summary, {who} write: want 0 hits, got {r}")
            for who, path, other in (("module", module, "base"), ("base", base, "module")):
                rows[f"empty_{who}_reads_{other}"] = r = run(path, files[other], "read", {}, coordination=False)
                print(f"empty summary: {who} reads the {other}'s record: hits {r.get('hits')}", flush=True)
                if "crash" in r or r.get("hits") != 1:
                    failures.append(f"empty summary, {who} reading the {other}'s record: want 1 hit, got {r}")
            words = {who: p.read_bytes()[32:64] if p.exists() else None for who, p in files.items()}
            if words["module"] is None or words["module"] != words["base"]:
                failures.append("empty summary: the key words of the two modules differ")
        if any(rows[name].get("b") != rows["write"].get("b") for name in rows):
            failures.append("the coefficients differ between the fits")
    for f in failures:
        print("FAIL " + f)
    print("ABSORPTION_CACHE_ENVIRONMENT_CONTRACT " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

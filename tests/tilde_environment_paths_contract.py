#!/usr/bin/env python3
"""Package C (14dec2026): ~ in the paths a fit reads from the environment (offline; synthetic data).

Python, R and xfepout (since 15dec2026 with compatibility(environment) only) read XHDFE_ABSORPTION_CACHE,
XHDFE_FE_STRUCTURE_CACHE, XHDFE_MOBILITY_PROFILE and XHDFE_AUTO_TEAM_REGISTRY_DIR from the process environment. A leading "~" or "~/" is the HOME folder, as in a shell;
"~other" and any other value are used as given. One fresh process, HOME set to a temporary folder whose name has
a space; every file must appear under HOME (the cache, the structure cache and the profile under a subfolder whose
name has a space, the team registry in its folder), and nothing in the working folder.

    python3 -B tests/tilde_environment_paths_contract.py --module CPU.so [--workdir DIR]

Exit 0 PASS, 1 FAIL. POSIX only (the team registry is POSIX).
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

FOLDER = "a folder"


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
    x = rng.normal(size=(n, 2))
    y = x.sum(axis=1) + rng.normal(size=400)[worker] + rng.normal(size=50)[firm] + rng.normal(size=n)
    # A team of two: a one-thread team is never recorded in the team registry; a requested one always is.
    model = core.HdfeRegressor(num_threads=2)
    model.fit(y, x, [worker, firm])
    print("RESULT " + json.dumps(dict(converged=bool(model.converged_))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module")
    ap.add_argument("--workdir")
    ap.add_argument("--child")
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return 0
    if os.name != "posix":
        print("TILDE_ENVIRONMENT_PATHS_CONTRACT SKIP (POSIX only)")
        return 0
    failures = []
    with tempfile.TemporaryDirectory(prefix="xhdfe tilde env ") as tmp:
        root = Path(a.workdir or tmp)
        home, work = root / "home dir", root / "work"
        (home / FOLDER).mkdir(parents=True)
        (home / "registry").mkdir()
        work.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
        env.update(HOME=str(home), XHDFE_GPU_BACKEND="cpu", OMP_WAIT_POLICY="passive",
                   XHDFE_ABSORPTION_CACHE=f"~/{FOLDER}/absorption.cache", XHDFE_ABSORPTION_CACHE_MODE="write",
                   XHDFE_FE_STRUCTURE_CACHE=f"~/{FOLDER}/structure.cache", XHDFE_FE_STRUCTURE_MODE="write",
                   XHDFE_MOBILITY_PROFILE=f"~/{FOLDER}/mobility.profile", XHDFE_MOBILITY_MODE="write",
                   XHDFE_AUTO_TEAM_REGISTRY_DIR="~/registry")
        done = subprocess.run([sys.executable, "-B", "-I", str(Path(__file__).resolve()), "--child",
                               json.dumps(dict(module=str(Path(a.module).resolve())))],
                              env=env, cwd=work, capture_output=True, text=True, timeout=600)
        rows = [json.loads(l[7:]) for l in done.stdout.splitlines() if l.startswith("RESULT ")]
        if not rows or not rows[0].get("converged"):
            failures.append(f"the fit failed: {done.stderr[-600:]}")
        for name in ("absorption.cache", "structure.cache", "mobility.profile"):
            path = home / FOLDER / name
            print(f"{name}: {'present' if path.is_file() else 'missing'} under HOME")
            if not path.is_file():
                failures.append(f"{name} is not under HOME/{FOLDER}")
        registry = sorted(p.name for p in (home / "registry").iterdir())
        print(f"team registry under HOME: {registry}")
        if not any(name.startswith("xhdfe-teams-") for name in registry):
            failures.append("the team registry is not under HOME/registry")
        stray = sorted(str(p.relative_to(work)) for p in work.rglob("*"))
        if stray:
            failures.append(f"files in the working folder: {stray}")
    for f in failures:
        print("FAIL " + f)
    print("TILDE_ENVIRONMENT_PATHS_CONTRACT " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

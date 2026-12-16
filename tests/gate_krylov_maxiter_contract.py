#!/usr/bin/env python3
"""Package C (14dec2026): the automatic gate's Jacobi-PCG within max_iter (offline; synthetic data).

The adaptive Schwarz gate first tries a matrix-free Jacobi-PCG, capped at its probe (32 iterations for y, eight times
that for each column of X). Owner decision of 14dec2026: the cap never exceeds max_iter; a solve that runs out
leaves the gate's existing path for a probe that does not converge. On a 32-group ring with the gate forced open on
small data (one fresh process per fit, Jacobi-PCG left on):

  1. max_iter=2: the PCG does not run past two iterations, no route certifies within the budget, and the fit is an
     error with no estimates (before: 64 iterations, certified);
  2. max_iter=40 and the default budget: the PCG publishes as before (the gate prints JACOBI-PCG), with the same
     coefficients in both;
  3. (package D, round 07) the cap of the columns of X: on an 80-group ring (eight rows per group, y alternating
     +1, +1, -1, -1), whose y-solve converges within the probe and whose X-solves need more than 40 iterations,
     max_iter=40 gives a certified fit within the budget, not published by the Jacobi-PCG (before the cap: 82
     iterations, published by it). Cases 1 and 2 pass without that cap.

    python3 -B tests/gate_krylov_maxiter_contract.py --module CPU.so

Exit 0 PASS, 1 FAIL.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

GATE = {"XHDFE_AUTO_MLSMR_DEFAULT_MAX_FES": "1", "XHDFE_SCHWARZ_NMIN": "1", "XHDFE_SCHWARZ_MSWITCH": "0",
        "XHDFE_GATE_KRYLOV": "1", "XHDFE_SCHWARZ_DIAG": "1"}


def child(spec):
    import numpy as np
    c = json.loads(spec)
    loader = importlib.util.spec_from_file_location("py_hdfe_v11", c["module"])
    core = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(core)
    rng = np.random.default_rng(20261214)
    groups = c.get("groups", 32)
    g = np.repeat(np.arange(groups), 8)
    j = np.tile(np.arange(8), groups)
    f1 = g.astype(np.int32)
    f2 = np.where(j % 2 == 0, g, (g + 1) % groups).astype(np.int32)
    x = rng.normal(size=(g.size, 2))
    if groups == 32:
        y = x.sum(axis=1) + rng.normal(size=32)[f1] + rng.normal(size=32)[f2] + rng.normal(size=g.size)
    else:
        y = np.tile([1.0, 1.0, -1.0, -1.0], g.size // 4)
    options = dict(num_threads=2, reduced_pcg=False)
    if c.get("max_iter") is not None:
        options["max_iter"] = c["max_iter"]
    model = core.HdfeRegressor(**options)
    try:
        model.fit(y, x, [f1, f2])
    except Exception as exc:  # noqa: BLE001
        print("RESULT " + json.dumps(dict(refused=True, error=str(exc),
                                          estimates=int(np.asarray(model.coef_).size))), flush=True)
        return
    print("RESULT " + json.dumps(dict(refused=False, certified=bool(model.precision_certified_),
                                      iterations=int(model.num_iterations_),
                                      b=[float.hex(float(v)) for v in np.asarray(model.coef_)])), flush=True)


def run(module, max_iter, groups=32):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_MOBILITY_MODE="off", XHDFE_ABSORPTION_CACHE_MODE="off",
               XHDFE_FE_STRUCTURE_MODE="off", XHDFE_AUTO_TEAM_COORDINATION="0", OMP_WAIT_POLICY="passive")
    env.update(GATE)
    done = subprocess.run([sys.executable, "-B", "-I", __file__, "--child",
                           json.dumps(dict(module=module, max_iter=max_iter, groups=groups))],
                          env=env, capture_output=True, text=True, timeout=600)
    rows = [json.loads(l[7:]) for l in done.stdout.splitlines() if l.startswith("RESULT ")]
    row = rows[0] if rows else dict(crash=done.stderr[-600:])
    row["pcg"] = [l.split("->", 1)[1].strip() for l in done.stderr.splitlines()
                  if l.startswith("[schwarz-gate]") and "JACOBI-PCG" in l]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module")
    ap.add_argument("--child")
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return 0
    module = str(Path(a.module).resolve())
    failures = []
    two, forty, default = run(module, 2), run(module, 40), run(module, None)
    print(f"max_iter=2: {json.dumps(two)[:300]}")
    print(f"max_iter=40: iterations {forty.get('iterations')} pcg {forty.get('pcg')}")
    print(f"default: iterations {default.get('iterations')} pcg {default.get('pcg')}")
    if not two.get("refused") or two.get("estimates") or "did not converge" not in two.get("error", "") or two.get("pcg"):
        failures.append(f"max_iter=2: want a refusal without a published Jacobi-PCG, got {two}")
    for name, r in (("max_iter=40", forty), ("default", default)):
        if r.get("refused") or not r.get("certified") or not r.get("pcg"):
            failures.append(f"{name}: want a certified fit published by the Jacobi-PCG, got {r}")
    if forty.get("b") != default.get("b"):
        failures.append("max_iter=40 and the default budget give different coefficients")
    ring80 = run(module, 40, groups=80)
    print(f"ring80, max_iter=40: iterations {ring80.get('iterations')} pcg {ring80.get('pcg')}")
    if ring80.get("refused") or not ring80.get("certified") or ring80.get("pcg") or \
            not 0 < (ring80.get("iterations") or 0) <= 40:
        failures.append(f"ring80, max_iter=40: want a certified fit within 40 iterations not published by the "
                        f"Jacobi-PCG (the cap of the columns of X), got {ring80}")
    for f in failures:
        print("FAIL " + f)
    print("GATE_KRYLOV_MAXITER_CONTRACT " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

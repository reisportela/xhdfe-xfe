#!/usr/bin/env python3
"""Contract of S1c (perf/cpu-overheads-20261130): the singleton scan folds runs of one group into one atomic update.

    python3 -I -B tests/singleton_runs_contract.py --module <candidate .so> --base-module <2.37.1 .so>

The counts and XORs of integers do not depend on the order, so every output must be the base module's bit for bit.
Each fit runs in a fresh child process with XHDFE_OLS_FUSED_CLUSTER=0 (C1 isolated). Synthetic data, two shapes:
"atomic", two effects with more than 65,536 groups whose team counters outnumber the rows (200,000 and 120,000 groups
x 8 threads > 600,000 rows: the atomic updates, folded by runs) and many singletons; "private", two effects with more
than 65,536 groups whose team counters do not (70,000 and 66,000 groups x 8 <= 600,000: the private counters the S1c
rule keeps, 1dec2026); each with one small effect; rows sorted by the first effect or shuffled; unweighted and with
frequency weights; reghdfe-comparable and xhdfe-fast; 8 explicit threads. XHDFE_WEIGHTED_SWEEP_FINISH=0 ends the
weighted sweeps as in the modules before 23dec2026 (weighted_sweep_finish_contract.py).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from later_switches import LATER  # noqa: E402


def data(sorted_rows, weighted, shape="atomic", seed=20261130):
    import numpy as np
    rng = np.random.default_rng(seed + (3 if sorted_rows else 0) + (5 if weighted else 0) + (7 if shape == "private" else 0))
    n = 600_000
    ga, gb = (200_000, 120_000) if shape == "atomic" else (70_000, 66_000)
    a = rng.integers(0, ga, n)          # many singletons in the atomic shape
    b = rng.integers(0, gb, n)
    c = rng.integers(0, 12, n)
    order = np.argsort(a, kind="stable") if sorted_rows else rng.permutation(n)
    a, b, c = a[order], b[order], c[order]
    X = np.asfortranarray(rng.normal(size=(n, 3)))
    y = X @ np.array([0.3, -0.7, 1.1]) + rng.normal(size=ga)[a] + rng.normal(size=gb)[b] + rng.normal(size=n)
    w = rng.integers(1, 4, n).astype(np.float64) if weighted else None
    return y, X, [a.astype(np.int32), b.astype(np.int32), c.astype(np.int32)], w


def child(module, case):
    import numpy as np
    from importlib.machinery import ExtensionFileLoader
    from importlib.util import module_from_spec, spec_from_file_location
    path = Path(module).resolve(strict=True)  # exactly this file (Astra round 04)
    loader = ExtensionFileLoader("py_hdfe_v11", str(path))
    mod = module_from_spec(spec_from_file_location("py_hdfe_v11", path, loader=loader))
    loader.exec_module(mod)
    y, X, fes, w = data(case["sorted"], case["weighted"], case.get("shape", "atomic"))
    m = mod.HdfeRegressor(se_type="cluster", num_threads=8, tol=1e-8, max_iter=100000,
                          tolerance_mode=case["mode"], absorption_method="auto")
    if w is None:
        m.fit(y, X, fes=fes, clusters=fes[0])
    else:
        m.fit(y, X, fes=fes, weights=w, clusters=fes[0], fweights=True)
    print("RESULT " + json.dumps(dict(
        coef=[float(v).hex() for v in np.asarray(m.coef_, dtype=np.float64)],
        cov=[float(v).hex() for v in np.asarray(m.covariance_, dtype=np.float64).ravel()],
        nobs=int(m.nobs_), singletons=int(m.num_singletons_))))


def fit(module, case):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_OLS_FUSED_CLUSTER": "0", "PYTHONDONTWRITEBYTECODE": "1",
                **LATER})
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), json.dumps(case)],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"child failed: {done.stderr[-1500:]}")
    return json.loads([l for l in done.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--base-module", required=True)
    args = ap.parse_args()
    failures = 0
    for shape in ("atomic", "private"):
        for mode in ("reghdfe-comparable", "xhdfe-fast"):
            for sorted_rows in (True, False):
                for weighted in (False, True):
                    case = dict(mode=mode, sorted=sorted_rows, weighted=weighted, shape=shape)
                    cand, base = fit(args.module, case), fit(args.base_module, case)
                    ok = cand == base
                    failures += 0 if ok else 1
                    print(f"{'PASS' if ok else 'FAIL'} {shape} {mode} {'sorted' if sorted_rows else 'shuffled'} "
                          f"{'fweights' if weighted else 'unweighted'}: bits of the base module "
                          f"(N {cand['nobs']}, singletons {cand['singletons']})", flush=True)
    print("SINGLETON_RUNS_CONTRACT PASS" if failures == 0 else f"SINGLETON_RUNS_CONTRACT FAIL {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], json.loads(sys.argv[3]))
    else:
        sys.exit(main())

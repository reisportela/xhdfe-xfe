#!/usr/bin/env python3
"""Contract of F1 (perf/cpu-overheads-20261130): the fit statistics' long double sums by fixed row blocks,
reghdfe-comparable fits only. Off by default since 1dec2026 (owner's decision after Astra round 07: with a response
of two consecutive doubles the block association moved R2 by up to 0.5 against 2.37.1); XHDFE_FIT_STATS_CHUNKED=1
turns it on (diagnostic).

    python3 -I -B tests/fit_stats_chunked_contract.py --module <candidate .so> --base-module <2.37.1 .so>

Every fit runs in a fresh child process (the switches are read once per process), with XHDFE_OLS_FUSED_CLUSTER=0 so
that C1 does not mix in. Synthetic data, clustered, unweighted and with analytic weights, with an intercept:
  1. comparable, F1 (XHDFE_FIT_STATS_CHUNKED=1) against the default serial sums: b and V bit for bit, the same N;
     TSS, within TSS and R2 within 1e-15 relative (only the association of two long double sums changes);
  2. comparable, F1: the same bits at 1, 8 and 24 threads;
  3. xhdfe-fast: the candidate gives the bits of the base module, statistics included;
  4. comparable by default: the candidate gives the bits of the base module, statistics included;
  5. Astra's round 07 design (8,192 rows, 8 absorbed levels, 512 clusters, y = 2^30 + 2^-22 d with d = 1 on the
     last 6,144 or 4,093 rows): by default the candidate gives the base module's bits, statistics included (F1 on
     is printed, not graded: there the statistics are ill-conditioned in both).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from later_switches import LATER  # noqa: E402


def data(weighted, seed=20261130):
    import numpy as np
    rng = np.random.default_rng(seed + (11 if weighted else 0))
    n = 300_000
    a = np.sort(rng.integers(0, 40_000, n))
    b = rng.integers(0, 3_000, n)
    c = rng.integers(0, 9, n)
    X = np.asfortranarray(rng.normal(size=(n, 3)) + 1e3)
    y = X @ np.array([0.2, -0.4, 0.9]) + 5e2 + rng.normal(size=40_000)[a] + rng.normal(size=3_000)[b] + rng.normal(size=n)
    w = rng.uniform(0.5, 2.0, n) if weighted else None
    return y, X, [a.astype(np.int32), b.astype(np.int32), c.astype(np.int32)], w


def consecutive(k):
    """Astra round 07 (1dec2026): a response of two consecutive doubles, 2^30 and 2^30 + 2^-22."""
    import numpy as np
    i = np.arange(8192)
    x = np.asfortranarray((2.0 * ((i // 8) % 2) - 1.0).reshape(-1, 1))
    y = 2.0 ** 30 + (i >= 8192 - k) * 2.0 ** -22
    return y, x, [(i % 8).astype(np.int32), (i // 16).astype(np.int32)], None


def child(module, case):
    import numpy as np
    sys.path.insert(0, str(Path(module).resolve().parent))
    import py_hdfe_v11 as mod
    if "consecutive" in case:
        y, X, fes, w = consecutive(case["consecutive"])
        fes, clusters = fes[:1], fes[1]
    else:
        y, X, fes, w = data(case["weighted"])
        clusters = fes[0]
    m = mod.HdfeRegressor(se_type="cluster", num_threads=case["threads"], tol=1e-8, max_iter=100000,
                          tolerance_mode=case["mode"], absorption_method="auto")
    if w is None:
        m.fit(y, X, fes=fes, clusters=clusters)
    else:
        m.fit(y, X, fes=fes, weights=w, clusters=clusters)
    h = lambda v: float(v).hex()
    print("RESULT " + json.dumps(dict(
        coef=[h(v) for v in np.asarray(m.coef_, dtype=np.float64)],
        cov=[h(v) for v in np.asarray(m.covariance_, dtype=np.float64).ravel()],
        nobs=int(m.nobs_), tss=h(m.tss_), tss_within=h(m.tss_within_), r2=h(m.r2_), r2_within=h(m.r2_within_))))


def fit(module, case, env_extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_OLS_FUSED_CLUSTER": "0", "PYTHONDONTWRITEBYTECODE": "1", **LATER})
    env.update(env_extra or {})
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), json.dumps(case)],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"child failed: {done.stderr[-1500:]}")
    return json.loads([l for l in done.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])


def rel(a, b):
    x, y = float.fromhex(a), float.fromhex(b)
    return abs(x - y) / max(abs(y), 1e-300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--base-module", required=True)
    args = ap.parse_args()
    failures = 0

    def check(ok, what):
        nonlocal failures
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        failures += 0 if ok else 1

    on = {"XHDFE_FIT_STATS_CHUNKED": "1"}
    for weighted in (False, True):
        tag = "aweights" if weighted else "unweighted"
        comp = dict(weighted=weighted, mode="reghdfe-comparable", threads=8)
        f1, serial = fit(args.module, comp, on), fit(args.module, comp)
        worst = max(rel(f1[k], serial[k]) for k in ("tss", "tss_within", "r2", "r2_within"))
        check(f1["coef"] == serial["coef"] and f1["cov"] == serial["cov"] and f1["nobs"] == serial["nobs"]
              and worst <= 1e-15, f"1 {tag}: F1 against the serial sums (b, V equal; statistics rel {worst:.1e})")
        check(all(fit(args.module, dict(comp, threads=t), on) == f1 for t in (1, 24)),
              f"2 {tag}: F1 bits equal at 1, 8 and 24 threads")
        fast = dict(comp, mode="xhdfe-fast")
        check(fit(args.module, fast) == fit(args.base_module, fast), f"3 {tag}: xhdfe-fast bits of the base module")
        check(serial == fit(args.base_module, comp), f"4 {tag}: the default serial sums give the bits of the base module")
    for k in (6144, 4093):
        case = dict(consecutive=k, mode="reghdfe-comparable", threads=2)
        cand, base, chunked = fit(args.module, case), fit(args.base_module, case), fit(args.module, case, on)
        check(cand == base, f"5 consecutive doubles k={k}: by default the bits of the base module "
              f"(R2 {float.fromhex(cand['r2']):.9g}, base {float.fromhex(base['r2']):.9g}; "
              f"F1 on, not graded: {float.fromhex(chunked['r2']):.9g})")
    print("FIT_STATS_CHUNKED_CONTRACT PASS" if failures == 0 else f"FIT_STATS_CHUNKED_CONTRACT FAIL {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], json.loads(sys.argv[3]))
    else:
        sys.exit(main())

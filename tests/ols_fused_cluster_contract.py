#!/usr/bin/env python3
"""Contract of C1 (perf/cpu-overheads-20261130): the fused cluster meat of the OLS, reghdfe-comparable fits only.
Since 1dec2026 C1 is exact: its scores are formed on the team and its sums stay serial in cluster order, so check 1
requires the former passes' bits (the earlier block association moved V by up to 1.1e-7 relative in the nearly
collinear design of Astra's round 06, which check 6 now carries).

    python3 -I -B tests/ols_fused_cluster_contract.py --module <candidate .so> --base-module <2.37.1 .so>

Every fit runs in a fresh child process (XHDFE_OLS_FUSED_CLUSTER is read once per process). Synthetic data only.
Checks, on sorted (contiguous) clusters with 1, 4 and 8 regressors, unweighted and with analytic weights:
  1. comparable, fused against the former passes (XHDFE_OLS_FUSED_CLUSTER=0) of the same binary: b, V and the number
     of clusters bit for bit (V's distance is also printed);
  2. comparable, fused: the same bits at 1, 8 and 24 threads (request-independent blocks);
  3. xhdfe-fast: the candidate gives the bits of the base module (the fast mode never opens the scope);
  4. comparable with XHDFE_OLS_FUSED_CLUSTER=0: the candidate gives the bits of the base module;
  5. unsorted clusters (the fused path does not apply): the candidate gives the bits of the base module;
  6. the nearly collinear design of Astra's round 06 (257 clusters of 8 rows, the cluster absorbed, regressors a and
     a + 2^-k z for k = 8, 11, 12, 13 and 16, 2 and 8 threads): fused against the former passes and against the base
     module, bit for bit;
  7. Astra's round 07 weighted cancellation (180 designs of six rows in three clusters whose weighted residuals
     cancel, analytic and frequency weights, no constant): fused, former passes and base module bit for bit, and
     xhdfe-fast against the base module (the two paths once compiled u_g's weighted sum differently);
  8. clusters not absorbed, unweighted, with the constant reported, so that u_g'u_g and sum u_g score_g enter its
     variance: fused, former passes and base module bit for bit, and xhdfe-fast against the base module.
The former passes and C1 share the out-of-line cluster_run_sums and combine_cluster_runs (src/ols.cpp). Results are
compared as the hexadecimal strings of b and V, so +0.0 and -0.0 differ, and check 7 requires an estimate for every
design in every arm (Astra round 08, 1dec2026: identical refusals in the three arms, or a sign swap of a zero, passed).
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from later_switches import LATER  # noqa: E402


def data(p, weighted, sort_clusters, seed=20261130):
    import numpy as np
    rng = np.random.default_rng(seed + 31 * p + (7 if weighted else 0))
    n = 240_000
    clusters = np.sort(rng.integers(0, 30_000, n)) if sort_clusters else rng.integers(0, 30_000, n)
    firm = rng.integers(0, 2_000, n)
    year = rng.integers(0, 10, n)
    X = np.asfortranarray(rng.normal(size=(n, p)) + 0.3 * rng.normal(size=2_000)[firm][:, None])
    beta = np.linspace(0.5, -0.5, p)
    y = X @ beta + rng.normal(size=30_000)[clusters] + rng.normal(size=2_000)[firm] + 0.05 * year + rng.normal(size=n)
    w = rng.uniform(0.5, 2.0, n) if weighted else None
    fes = [clusters.astype(np.int32), firm.astype(np.int32), year.astype(np.int32)]
    return y, X, fes, w, clusters.astype(np.int32)


def collinear(k):
    """Astra round 06 (1dec2026): 257 clusters of 8 rows, the cluster absorbed; a = +-1 by row, z = +-1 by pairs of
    rows, the regressors a and a + 2^-k z (nearly collinear for large k)."""
    import numpy as np
    G = 257
    n = G * 8
    g = np.repeat(np.arange(G, dtype=np.int32), 8)
    i = np.arange(n)
    a = np.where(i % 2 == 0, -1.0, 1.0)
    z = np.where((i // 2) % 2 == 0, -1.0, 1.0)
    rng = np.random.default_rng(20261201)
    u = rng.normal(size=G)
    v = rng.normal(size=G)
    u -= u.mean()
    v -= v.mean()
    noise = u[g] * a + v[g] * z + np.where((i // 4) % 2 == 0, -0.25, 0.25)
    X = np.asfortranarray(np.column_stack((a, a + 2.0 ** -k * z)))
    y = X @ np.array([1.0, 0.5]) + noise + (g % 7)
    return y, X, [g], None, g


def cancellation(mod, case):
    """Astra round 07 (1dec2026): six rows in three clusters whose weighted residuals cancel within each cluster, no
    absorbed effect and no constant, analytic or frequency weights; 180 designs, one process. With their own inlined
    copies, the former passes contracted u_g's weighted sum into an FMA and C1 did not, so u_g'u_g was positive in
    one and zero in the other, and the wide inference that a zero sends to moved V by one unit in the last place."""
    import numpy as np
    rows = {}
    for weight in (2.0, 3.0, 5.0, 6.0, 7.0):
        sw = np.sqrt(weight)
        for signal in (1.0, 0.625, 1.3):
            first = float(float(signal * sw) * sw)
            for c in (1.0, 1.1, 1.31, 13.0 / 16.0, 3.0, 0.35):
                y = np.array([first, -signal, 1.0, -1.0, 1.0, -1.0])
                X = np.asfortranarray(np.array([0.0, 0.0, c, -c, -c, c]).reshape(-1, 1))
                cl = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
                w = np.array([1.0, weight, 1.0, 1.0, 1.0, 1.0])
                for freq in (False, True):
                    m = mod.HdfeRegressor(se_type="cluster", num_threads=case["threads"], fit_intercept=False,
                                          tolerance_mode=case["mode"])
                    key = f"{weight:g} {signal:g} {c:g} {int(freq)}"
                    try:
                        m.fit(y, X, fes=[], weights=w, clusters=cl, fweights=freq)
                        rows[key] = [float(m.coef_[0]).hex(), float(np.asarray(m.covariance_)[0, 0]).hex(),
                                     int(m.nobs_), int(m.num_clusters_)]
                    except RuntimeError as err:
                        rows[key] = str(err)
    return rows


def child(module, case):
    import numpy as np
    sys.path.insert(0, str(Path(module).resolve().parent))
    import py_hdfe_v11 as mod
    if "cancel" in case:
        print("RESULT " + json.dumps(cancellation(mod, case)))
        return
    if "collinear" in case:
        y, X, fes, w, clusters = collinear(case["collinear"])
    else:
        y, X, fes, w, clusters = data(case["p"], case["weighted"], case["sorted"])
        if not case.get("nested", True):
            fes = fes[1:]
    m = mod.HdfeRegressor(se_type="cluster", num_threads=case["threads"], tol=1e-8, max_iter=100000,
                          tolerance_mode=case["mode"], absorption_method="auto")
    if w is None:
        m.fit(y, X, fes=fes, clusters=clusters)
    else:
        m.fit(y, X, fes=fes, weights=w, clusters=clusters)
    print("RESULT " + json.dumps(dict(
        coef=[float(v).hex() for v in np.asarray(m.coef_, dtype=np.float64)],
        cov=[float(v).hex() for v in np.asarray(m.covariance_, dtype=np.float64).ravel()],
        clusters=int(getattr(m, "num_clusters_", -1)))))


def fit(module, case, env_extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "PYTHONDONTWRITEBYTECODE": "1", **LATER})
    env.update(env_extra or {})
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), json.dumps(case)],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"child failed: {done.stderr[-1500:]}")
    r = json.loads([l for l in done.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
    if "cancel" in case:
        return r
    return dict(coef=[float.fromhex(v) for v in r["coef"]], cov=[float.fromhex(v) for v in r["cov"]],
                clusters=r["clusters"], bits=(tuple(r["coef"]), tuple(r["cov"])))


def v_rel(a, b, k):
    """The largest |dV_jk| / (s_j s_k) with s_j = sqrt(V_ref,jj). Where the scale is zero (a structurally zero row,
    an omitted regressor) the entries must be equal, and every entry finite (Astra round 03, 1dec2026: a covariance
    of a zero-variance component moved from 0 to 0.25 used to pass with error zero)."""
    worst = 0.0
    for i in range(k):
        for j in range(k):
            x, y = a["cov"][i * k + j], b["cov"][i * k + j]
            if not (math.isfinite(x) and math.isfinite(y)):
                if not (x == y or (math.isnan(x) and math.isnan(y))):
                    return math.inf
                continue
            scale = math.sqrt(abs(b["cov"][i * k + i] * b["cov"][j * k + j]))
            if scale > 0.0:
                worst = max(worst, abs(x - y) / scale)
            elif x != y:
                return math.inf
    return worst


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

    off = {"XHDFE_OLS_FUSED_CLUSTER": "0"}
    for p in (1, 4, 8):
        for weighted in (False, True):
            tag = f"p={p} {'aweights' if weighted else 'unweighted'}"
            comp = dict(p=p, weighted=weighted, sorted=True, mode="reghdfe-comparable", threads=8)
            fused = fit(args.module, comp)
            legacy = fit(args.module, comp, off)
            k = int(round(math.sqrt(len(fused["cov"]))))
            rel = v_rel(fused, legacy, k)
            check(fused == legacy, f"1 {tag}: fused against the former passes, bit for bit (V rel {rel:.2e})")
            same = all(fit(args.module, dict(comp, threads=t)) == fused for t in (1, 24))
            check(same, f"2 {tag}: fused bits equal at 1, 8 and 24 threads")
            fast = dict(comp, mode="xhdfe-fast")
            check(fit(args.module, fast) == fit(args.base_module, fast), f"3 {tag}: xhdfe-fast bits of the base module")
            check(legacy == fit(args.base_module, comp), f"4 {tag}: former passes give the bits of the base module")
            unsorted = dict(comp, sorted=False)
            check(fit(args.module, unsorted) == fit(args.base_module, unsorted),
                  f"5 {tag}: unsorted clusters give the bits of the base module")
    for kk in (8, 11, 12, 13, 16):
        for threads in (2, 8):
            case = dict(collinear=kk, mode="reghdfe-comparable", threads=threads)
            fused, legacy, base = fit(args.module, case), fit(args.module, case, off), fit(args.base_module, case)
            rel = v_rel(fused, base, 2)
            check(fused == legacy and fused == base,
                  f"6 nearly collinear k={kk} threads={threads}: fused, former passes and base module bit for bit "
                  f"(V rel to the base {rel:.2e})")
    for mode in ("reghdfe-comparable", "xhdfe-fast"):
        case = dict(cancel=True, mode=mode, threads=2)
        cand, base = fit(args.module, case), fit(args.base_module, case)
        arms = [cand, base]
        if mode == "reghdfe-comparable":
            legacy = fit(args.module, case, off)
            arms.append(legacy)
            differing = sum(cand[k] != legacy.get(k) or cand[k] != base.get(k) for k in cand)
            same = cand == legacy and cand == base
            what = "fused, former passes and base module bit for bit"
        else:
            differing = sum(cand[k] != base.get(k) for k in cand)
            same = cand == base
            what = "xhdfe-fast, the bits of the base module"
        estimates = min(sum(isinstance(v, list) for v in arm.values()) for arm in arms)
        check(same and estimates == 180 and all(len(arm) == 180 for arm in arms),
              f"7 weighted cancellation: {what} ({differing} differing; at least {estimates} of 180 estimates per arm)")
    for p in (1, 4, 8):
        case = dict(p=p, weighted=False, sorted=True, nested=False, mode="reghdfe-comparable", threads=8)
        fused, legacy, base = fit(args.module, case), fit(args.module, case, off), fit(args.base_module, case)
        k = int(round(math.sqrt(len(fused["cov"]))))
        check(fused == legacy and fused == base, f"8 p={p} clusters not absorbed, the constant reported ({k}x{k} V): "
              f"fused, former passes and base module bit for bit (V rel to the base {v_rel(fused, base, k):.2e})")
        fast = dict(case, mode="xhdfe-fast")
        check(fit(args.module, fast) == fit(args.base_module, fast),
              f"8 p={p} clusters not absorbed, xhdfe-fast: the bits of the base module")
    print("OLS_FUSED_CLUSTER_CONTRACT PASS" if failures == 0 else f"OLS_FUSED_CLUSTER_CONTRACT FAIL {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], json.loads(sys.argv[3]))
    else:
        sys.exit(main())

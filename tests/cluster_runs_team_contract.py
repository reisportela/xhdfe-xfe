#!/usr/bin/env python3
"""Contract of the clustered scores on the team above eight regressors (perf/fora-iteracoes-20261206, candidate 4):
with the cluster identifiers nondecreasing (every cluster one run of rows), compute_covariance sums each cluster's
run on the fit's team, whole and in observation order, from 9 to 64 regressors in reghdfe-comparable fits, and the
meat combines the clusters serially in cluster order as before.

    python3 -I -B tests/cluster_runs_team_contract.py --module <module> [--base-module <main module>]

Every fit runs in a fresh child process; every public attribute of the fitted regressor (except the clock
auto_routing_retry_elapsed_seconds_), or the error a fit raises, must be equal bit for bit:
  always, the module against itself with XHDFE_OLS_FUSED_CLUSTER=0 (the switch of C1, which restores the serial
    loop): the CTest registration;
  with --base-module, the module against that module (the frozen main before the change), on the attributes they
    share; an attribute of the base module that the candidate lacks fails, an attribute new in the candidate is
    listed and does not fail.
Designs (one-way cluster, two absorbed effects, 24 threads unless stated):
  9, 10, 16 and 64 regressors; 33 with an exact combination and a near copy (31 kept); 65 (above the bound: the
  serial loop); analytic, frequency and probability weights; tiny weights (the scale-loss flag); clusters of two rows;
  five clusters over many blocks of rows; unsorted identifiers (the serial loop); automatic threads; the fast mode
  (the serial loop); a near copy (s = 1e-5) and a near-threshold one (s = 1e-6).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from later_switches import LATER  # noqa: E402

DESIGNS = {
    "p9": dict(p=9), "p10": dict(p=10), "p16": dict(p=16), "p64": dict(p=64),
    "p33_coll": dict(p=33, collinear=True), "p65": dict(p=65),
    "p10_aw": dict(p=10, weights="aw"), "p16_fw": dict(p=16, weights="fw"), "p10_pw": dict(p=10, weights="pw"),
    "p10_tiny_aw": dict(p=10, weights="tiny"),
    "p10_pairs": dict(p=10, clusters="pairs"), "p10_five": dict(p=10, clusters="five"),
    "p10_unsorted": dict(p=10, clusters="unsorted"),
    "p10_auto": dict(p=10, threads=0), "p10_fast": dict(p=10, mode="xhdfe-fast"),
    "p10_near": dict(p=10, nearcopy=1e-5), "p10_lim": dict(p=10, nearcopy=1e-6),
}
EXCLUDED = {"auto_routing_retry_elapsed_seconds_"}


def data(name, spec):
    import numpy as np
    rng = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
    n, p = 200_000, spec["p"]
    a = np.sort(rng.integers(0, 30_000, n))
    b = rng.integers(0, 2_000, n)
    X = rng.normal(size=(n, p))
    if spec.get("collinear"):
        X[:, 1] = 2.0 * X[:, 0] - 0.5 * X[:, 2]
        X[:, p - 1] = X[:, p - 2] * (1.0 + 1e-9 * rng.normal(size=n))
    if spec.get("nearcopy"):
        X[:, p - 1] = X[:, p - 2] + spec["nearcopy"] * rng.normal(size=n)
    y = X @ np.linspace(1.0, -1.0, p) + rng.normal(size=30_000)[a] + rng.normal(size=2_000)[b] + rng.normal(size=n)
    kind = spec.get("clusters")
    if kind == "pairs":  # clusters of two rows (runs: the run-fast test passes), seven clusters per level of the effect
        fe_a, cluster = np.arange(n) // 14, np.arange(n) // 2
    elif kind == "five":
        fe_a, cluster = a, np.sort(rng.integers(0, 5, n))
    elif kind == "unsorted":
        fe_a, cluster = a, b
    else:
        fe_a, cluster = a, a
    out = dict(y=y, X=np.asfortranarray(X), fes=[fe_a.astype(np.int32), b.astype(np.int32)],
               cluster=cluster.astype(np.int32))
    weights = spec.get("weights")
    if weights == "fw":
        out["w"] = rng.integers(1, 4, n).astype(np.float64)
    elif weights == "tiny":
        out["w"] = rng.uniform(0.2, 3.0, n) * 1e-160
    elif weights:
        out["w"] = rng.uniform(0.2, 3.0, n)
    return out


def child(module, name):
    import numpy as np
    spec = DESIGNS[name]
    d = data(name, spec)
    sys.path.insert(0, str(Path(module).resolve().parent))
    import py_hdfe_v11 as mod
    reg = mod.HdfeRegressor(se_type="cluster", num_threads=spec.get("threads", 24), tol=1e-8, max_iter=100000,
                            tolerance_mode=spec.get("mode", "reghdfe-comparable"), absorption_method="auto")
    kw = dict(fes=d["fes"], clusters=d["cluster"])
    if "w" in d:
        kw.update(weights=d["w"], fweights=spec.get("weights") == "fw", pweights=spec.get("weights") == "pw")
    try:
        reg.fit(d["y"], d["X"], **kw)
    except Exception as error:  # the same refusal is part of the contract, not the sum that notices it first
        print("RESULT " + json.dumps({"error": f"{type(error).__name__}: {str(error).split(': ')[0]}"}))
        return

    def enc(v):
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return float(v).hex()
        if isinstance(v, np.ndarray):
            flat = v.ravel()
            return ([float(x).hex() for x in flat] if v.dtype.kind == "f" else [str(x) for x in flat]) + [
                list(v.shape)]
        if isinstance(v, (list, tuple)):
            return [enc(x) for x in v]
        if isinstance(v, dict):
            return {str(k): enc(x) for k, x in v.items()}
        return repr(type(v))
    out = {}
    for attr in sorted(dir(reg)):
        if attr.endswith("_") and not attr.startswith("_") and attr not in EXCLUDED:
            try:
                value = getattr(reg, attr)
            except Exception as error:
                out[attr] = f"<{type(error).__name__}>"
                continue
            if not callable(value):
                out[attr] = enc(value)
    print("RESULT " + json.dumps(out, sort_keys=True))


def fit(module, name, env_extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_") and k != "OMP_THREAD_LIMIT"}
    # p10_auto takes the automatic team, which other fits on the machine must not change.
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_AUTO_TEAM_COORDINATION="0",
               PYTHONDONTWRITEBYTECODE="1", **LATER)
    env.update(env_extra or {})
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), name], env=env,
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"child failed ({name}): {done.stderr[-1500:]}")
    return json.loads([line for line in done.stdout.splitlines() if line.startswith("RESULT ")][-1][7:])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--base-module")
    args = ap.parse_args()
    failures = 0

    def compare(name, what, cand, other, base=False):
        # The same module: every attribute. The base module: the shared attributes, and none of its own missing.
        nonlocal failures
        keys = set(cand) & set(other) if base else set(cand) | set(other)
        diff = sorted(k for k in keys if cand.get(k) != other.get(k))
        missing = sorted(set(other) - set(cand)) if base else []
        new = sorted(set(cand) - set(other)) if base else []
        bad = bool(diff or missing)
        print(("PASS " if not bad else "FAIL ") + f"{name} ({what}): {len(cand)} attributes" +
              (f", differing {diff[:6]}" if diff else "") +
              (f", missing in the candidate {missing[:6]}" if missing else "") +
              (f", new in the candidate {new}" if new else ""), flush=True)
        failures += bad

    for name in DESIGNS:
        cand = fit(args.module, name)
        compare(name, "XHDFE_OLS_FUSED_CLUSTER=0", cand, fit(args.module, name, {"XHDFE_OLS_FUSED_CLUSTER": "0"}))
        if args.base_module:
            compare(name, "base module", cand, fit(args.base_module, name), base=True)
    print("CLUSTER_RUNS_TEAM_CONTRACT PASS" if not failures else f"CLUSTER_RUNS_TEAM_CONTRACT FAIL {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

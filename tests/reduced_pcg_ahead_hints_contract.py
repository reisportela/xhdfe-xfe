#!/usr/bin/env python3
"""Contract of the exact (class i) changes to the reduced tier (perf/cpu-overheads-20261130, 30nov2026):

  * the code vectors of every effect sized at once on the team, and the flags, ranks and remap of compact_codes()
    formed in fixed ranges of ids on the team (serial before);
  * AheadHints: the rows of the reduced vector that the right-hand-side scatter (rhs_segment) and the residual pass
    (residual_rows) touch, requested Config::prefetch_cells items ahead, inside those RPCG_EXACT_FP functions only
    (a request ahead in the recovery of a1 changed bits under -ffast-math and was withdrawn, lesson 5 of
    docs/LICOES_SOBRECUSTOS_CPU_20261130.md);
  * build_geometry on the team where it ran in series: the widest segment, the merge decision (integer counts per
    fixed range of sampled segments), the operator segments and the prefix of their cells, the segment inverses, the
    transposes' counters (zeroed by each block), level pointers and items; the entry arrays first touched in order
    before the integer-only transpose scatter, whose destinations are requested ahead (the request beside the
    floating-point sum of the large effects' diagonal was withdrawn in candidate 8).

None adds a term to a sum or changes an order, so every output must be the base module's bit for bit.

    python3 -I -B tests/reduced_pcg_ahead_hints_contract.py --module <candidate .so> --base-module <2.37.1 .so>

Each fit runs in a fresh child process, with the comparable-only class (ii) levers of the same branch switched off
(XHDFE_OLS_FUSED_CLUSTER=0, XHDFE_FIT_STATS_CHUNKED=0, XHDFE_COLLINEARITY_FIXED=0), so the whole fit is compared.
Synthetic data: an eliminated effect with 400,000 levels, a remaining one with 150,000 (its rows of the reduced vector
exceed the 2 MiB of kPrefetchMinBytes at every lane width) and a small one; or, in the two-large shape, a second
large remaining effect of 140,000 levels. Rows sorted by the eliminated effect or shuffled (the perm path); each tuple
once or repeated three times (the merged geometry, where only the cell hints apply); one, two or four regressors (2, 4
and 8 lanes); dense ids, ids with holes inside 2n (the dense remap with absent ids) or sparse ids (the bitmap ranks,
checked against the sort with XHDFE_SPARSE_RANK_VERIFY=1); 8 explicit threads, and 1 and 24 on two shapes. Every
reghdfe-comparable fit must be accepted by the tier in both modules (XHDFE_REDUCED_PCG_TRACE=1), and the geometry
flags are reported. One xhdfe-fast fit (no tier) closes it.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from later_switches import LATER  # noqa: E402


def data(sorted_rows, repeated, regressors, shape="one_large", ids="dense", seed=20261130):
    import numpy as np
    rng = np.random.default_rng(seed + (3 if sorted_rows else 0) + (5 if repeated else 0) + regressors
                                + (7 if shape == "two_large" else 0))
    base = 700_000
    levels = [400_000, 150_000] + ([140_000] if shape == "two_large" else []) + [20]
    codes = [rng.integers(0, m, base) for m in levels]   # the first, with the most levels, is eliminated
    if repeated:                                          # each tuple three times: cells repeat inside a segment
        codes = [np.repeat(c, 3) for c in codes]
    n = codes[0].size
    order = np.argsort(codes[0], kind="stable") if sorted_rows else rng.permutation(n)
    codes = [c[order] for c in codes]
    X = np.asfortranarray(rng.normal(size=(n, regressors)))
    beta = np.linspace(-0.8, 1.1, regressors)
    y = X @ beta + sum(rng.normal(size=m)[c] for m, c in zip(levels, codes)) + rng.normal(size=n)
    # Holes inside 2n, or a range beyond 2n for the effects with many levels (400,000 x 1,009 stays below 2^31; a
    # factor of 10,007 wrapped to negative ids in int32, which the estimator rightly refuses: harness error, 30nov2026).
    scale = {"dense": 1, "gappy": 2, "sparse": 1_009}[ids]
    return y, X, [(c * scale).astype(np.int32) for c in codes]


def child(module, case):
    import numpy as np
    sys.path.insert(0, str(Path(module).resolve().parent))
    import py_hdfe_v11 as mod
    y, X, fes = data(case["sorted"], case["repeated"], case["regressors"], case.get("shape", "one_large"),
                     case.get("ids", "dense"))
    m = mod.HdfeRegressor(se_type="cluster", num_threads=case.get("threads", 8), tol=1e-8, max_iter=100000,
                          tolerance_mode=case["mode"], absorption_method="auto")
    m.fit(y, X, fes=fes, clusters=fes[0])
    h = lambda v: float(v).hex()
    print("RESULT " + json.dumps(dict(
        coef=[h(v) for v in np.asarray(m.coef_, dtype=np.float64)],
        cov=[h(v) for v in np.asarray(m.covariance_, dtype=np.float64).ravel()],
        nobs=int(m.nobs_), clusters=int(m.num_clusters_), df_a=h(m.df_a_), r2=h(m.r2_), tss=h(m.tss_),
        tss_within=h(m.tss_within_), iterations=int(m.num_iterations_))))


def fit(module, case):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_OLS_FUSED_CLUSTER": "0", "XHDFE_FIT_STATS_CHUNKED": "0",
                "XHDFE_COLLINEARITY_FIXED": "0", "XHDFE_REDUCED_PCG_TRACE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                **LATER})
    if case.get("ids") == "sparse":
        env["XHDFE_SPARSE_RANK_VERIFY"] = "1"
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), json.dumps(case)],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"child failed: {done.stderr[-1500:]}")
    result = json.loads([l for l in done.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
    plan = re.search(r"event=plan .*?sorted=(\d) merged=(\d) large=(\d+)", done.stderr)
    final = re.search(r"event=final status=(\w+)", done.stderr)
    trace = dict(sorted=plan[1] if plan else "-", merged=plan[2] if plan else "-", large=plan[3] if plan else "-",
                 status=final[1] if final else "none")
    return result, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--base-module", required=True)
    args = ap.parse_args()
    cases = [dict(mode="reghdfe-comparable", sorted=s, repeated=r, regressors=k)
             for s in (True, False) for r in (False, True) for k in (1, 2, 4)]
    cases += [dict(mode="reghdfe-comparable", sorted=True, repeated=False, regressors=4, shape="two_large"),
              dict(mode="reghdfe-comparable", sorted=False, repeated=True, regressors=2, shape="two_large"),
              dict(mode="reghdfe-comparable", sorted=False, repeated=False, regressors=4, ids="gappy"),
              dict(mode="reghdfe-comparable", sorted=True, repeated=True, regressors=2, ids="gappy"),
              dict(mode="reghdfe-comparable", sorted=False, repeated=False, regressors=4, ids="sparse"),
              dict(mode="reghdfe-comparable", sorted=True, repeated=False, regressors=1, ids="sparse")]
    cases += [dict(mode="reghdfe-comparable", sorted=s, repeated=r, regressors=k, threads=t)
              for t in (1, 24) for (s, r, k) in ((True, False, 4), (False, True, 2))]
    cases.append(dict(mode="xhdfe-fast", sorted=True, repeated=False, regressors=4))
    failures = 0
    for case in cases:
        (cand, tc), (base, tb) = fit(args.module, case), fit(args.base_module, case)
        same = cand == base
        tier = case["mode"] != "reghdfe-comparable" or (tc["status"] == "accepted" and tb["status"] == "accepted")
        ok = same and tier
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'} {case['mode']} {'sorted' if case['sorted'] else 'shuffled'} "
              f"{'repeated' if case['repeated'] else 'single'} p={case['regressors']} "
              f"{case.get('shape', 'one_large')} ids={case.get('ids', 'dense')} threads={case.get('threads', 8)}: "
              f"{'bits of the base module' if same else 'BITS DIFFER'}; tier {tc['status']}/{tb['status']} "
              f"sorted={tc['sorted']} merged={tc['merged']} large={tc['large']} N={cand['nobs']} "
              f"iterations={cand['iterations']}", flush=True)
    print("REDUCED_PCG_AHEAD_HINTS_CONTRACT PASS" if failures == 0 else
          f"REDUCED_PCG_AHEAD_HINTS_CONTRACT FAIL {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], json.loads(sys.argv[3]))
    else:
        sys.exit(main())

#!/usr/bin/env python3
"""Contract of the components team pass for one pair (perf/fora-iteracoes-20261206, candidate 3): with two absorbed
effects, both Dense and no weights, compute_fe_dof_reghdfe() counts the components of the pair on the fit's team
(count_pairs_on_team) where today's function would union the marked pairs of levels, or the rows, one by one; where
today's function first tries its connected-prefix proof (more than 2^28 cells, a short effect of at most 64 levels)
it keeps that proof, and weights and the other lookups keep today's function.

    python3 -I -B tests/dof_single_pair_team_contract.py --module <module>

Synthetic designs, made in each child process from fixed seeds. Two effects A and B whose levels lie in K disjoint
worlds; inside each world the rows (a_t, b_(t mod q)) and (a_t, b_(t+1 mod q)) join every level of the world, so the
pair has exactly K components, every level has at least two rows (no singleton), and the rows are shuffled:
  marking   A Dense, 600 000 levels; B Dense, 48; K = 3 (2.9e7 cells: today's bitmap marking; the pass);
  rows      A coded over a range of 9n (a Rows lookup); B with holes (a DenseMap lookup), 48; K = 2 (today's);
  wide      A Dense, 700 000 levels; B Dense, 1 000; K = 4 (7e8 cells and a short effect above 64 levels: today's
            loop over the rows);
  weighted  marking with analytic weights (today's);
  prefix    A Dense, 4 300 000 levels; B Dense, 64; K = 1, the joining rows first (today's connected-prefix proof).
y = x + a(A) + b(B) + e, one regressor, unclustered, reghdfe-comparable. Every design is fitted at 1 thread (today's
function: the pass needs two) and at 2, 8 and 24 threads (prefix: 1 and 24), plainly; at 24 threads with
XHDFE_PROFILE_CPU=1 and with XHDFE_SPARSE_RANK_VERIFY=1. Every fit must publish B's redundancy K, the levels as built
and df_a = levels(A) + levels(B) - K, and the same b and V, bit for bit, as the fit at 1 thread. Under the profile the
fit at 24 threads prints one "site=components path=team" line for marking and wide, none for rows and weighted, and
for prefix none and a "path=connected_prefix" line; under the verify mode no "ok=0" line. Prints DOF_SINGLE_PAIR_CONTRACT_PASS, or DOF_SINGLE_PAIR_CONTRACT_FAIL with the
failed checks.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

DESIGNS = {
    "marking": dict(la=600_000, lb=48, k=3, coding="dense", seed=1),
    "rows": dict(la=600_000, lb=48, k=2, coding="rows", seed=2),
    "wide": dict(la=700_000, lb=1_000, k=4, coding="dense", seed=3),
    "weighted": dict(la=600_000, lb=48, k=3, coding="dense", seed=4, weighted=True),
    "prefix": dict(la=4_300_000, lb=64, k=1, coding="dense", seed=5, ordered=True),
}
THREADS = {"prefix": (1, 24)}
TEAM_LINES = {"marking": 1, "rows": 0, "wide": 1, "weighted": 0, "prefix": 0}
TEAM = "site=components path=team "
PREFIX = "site=components path=connected_prefix "


def data(spec):
    import numpy as np
    rng = np.random.default_rng(20261207 + spec["seed"])
    la, lb, k = spec["la"], spec["lb"], spec["k"]
    a_world, b_world = np.arange(la) % k, np.arange(lb) % k
    rows_a, rows_b = [], []
    for w in range(k):
        a_levels, b_levels = np.flatnonzero(a_world == w), np.flatnonzero(b_world == w)
        t = np.arange(a_levels.size)
        rows_a += [a_levels, a_levels]
        rows_b += [b_levels[t % b_levels.size], b_levels[(t + 1) % b_levels.size]]
    a, b = np.concatenate(rows_a), np.concatenate(rows_b)
    if spec.get("ordered"):
        # The joining rows of the short effect first: (a_t, b_t) and (a_t, b_(t+1)) for t < q.
        first = np.zeros(a.size, dtype=bool)
        half = a.size // 2
        first[:lb] = True
        first[half:half + lb] = True
        order = np.concatenate([np.flatnonzero(first), rng.permutation(np.flatnonzero(~first))])
    else:
        order = rng.permutation(a.size)
    a, b = a[order], b[order]
    n = a.size
    if spec["coding"] == "rows":
        values = np.sort(rng.choice(9 * n, size=la, replace=False))
        a_raw = values[rng.permutation(la)][a].astype(np.int32)
        b_raw = (2 * b + 1).astype(np.int32)
    else:
        a_raw, b_raw = a.astype(np.int32), b.astype(np.int32)
    x = rng.normal(size=n)
    y = x + rng.normal(size=la)[a] + rng.normal(size=lb)[b] + rng.normal(size=n)
    w = rng.uniform(0.2, 3.0, n) if spec.get("weighted") else None
    return y, np.asfortranarray(x.reshape(-1, 1)), a_raw, b_raw, w


def child(module, name, threads):
    import numpy as np
    sys.path.insert(0, str(Path(module).resolve().parent))
    import py_hdfe_v11 as mod
    spec = DESIGNS[name]
    y, X, a, b, w = data(spec)
    reg = mod.HdfeRegressor(se_type="unadjusted", num_threads=threads, tol=1e-8, max_iter=100000,
                            tolerance_mode="reghdfe-comparable", absorption_method="auto")
    kw = dict(fes=[a, b])
    if w is not None:
        kw["weights"] = w
    reg.fit(y, X, **kw)
    print("RESULT " + json.dumps(dict(
        coef=[float(v).hex() for v in np.asarray(reg.coef_).ravel()],
        cov=[float(v).hex() for v in np.asarray(reg.covariance_).ravel()],
        df_a=int(reg.df_a_), redundant=[int(v) for v in np.asarray(reg.fe_redundant_).ravel()],
        levels=[int(v) for v in np.asarray(reg.fe_num_levels_).ravel()],
        nobs=int(reg.nobs_))))


def fit(module, name, threads, extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_THREAD_LIMIT"))}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_ABSORPTION_CACHE_MODE="off", PYTHONDONTWRITEBYTECODE="1")
    env.update(extra or {})
    done = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(module), name, str(threads)],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"child failed ({name}, {threads}): {done.stderr[-1500:]}")
    result = json.loads([l for l in done.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
    return result, done.stderr


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    args = ap.parse_args()
    failures = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failures.append(what)

    for name, spec in DESIGNS.items():
        expected_df = spec["la"] + spec["lb"] - spec["k"]
        reference, _ = fit(args.module, name, 1)
        check(reference["redundant"][1:] == [spec["k"]] and reference["levels"] == [spec["la"], spec["lb"]] and
              reference["df_a"] == expected_df and reference["nobs"] == 2 * spec["la"],
              f"{name}, 1 thread: redundancy {reference['redundant']}, levels {reference['levels']}, "
              f"df_a {reference['df_a']} (expected {spec['k']}, {expected_df})")
        for threads in THREADS.get(name, (2, 8, 24)):
            if threads == 1:
                continue
            result, _ = fit(args.module, name, threads)
            check(result == reference, f"{name}, {threads} threads: the fit at 1 thread, bit for bit")
        _, stderr = fit(args.module, name, 24, {"XHDFE_PROFILE_CPU": "1"})
        team = sum(1 for l in stderr.splitlines() if TEAM in l)
        prefix = sum(1 for l in stderr.splitlines() if PREFIX in l)
        if name == "prefix":
            check(team == 0 and prefix == 1, f"{name}, 24 threads, profile: {team} team lines, {prefix} prefix lines")
        else:
            check(team == TEAM_LINES[name], f"{name}, 24 threads, profile: {team} team lines "
                                            f"(expected {TEAM_LINES[name]})")
        _, stderr = fit(args.module, name, 1, {"XHDFE_PROFILE_CPU": "1"})
        check(sum(1 for l in stderr.splitlines() if TEAM in l) == 0, f"{name}, 1 thread, profile: no team line")
        result, stderr = fit(args.module, name, 24, {"XHDFE_SPARSE_RANK_VERIFY": "1"})
        check(result == reference and "ok=0" not in stderr, f"{name}, 24 threads, verify: no disagreement")
    print("DOF_SINGLE_PAIR_CONTRACT_PASS" if not failures else
          "DOF_SINGLE_PAIR_CONTRACT_FAIL " + "; ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Synthetic, bit-for-bit CPU contract for the passes after absorption.

Run on the optimised Linux x86-64 GCC 11.5 OpenMP build with the matching
2.44 starting module. Supply --no-fma only for a pair built without FMA.

    python3 -I -B tests/fit_passes_245_contract.py --module build/py_hdfe_v11*.so \
        --base-module build/partida/py_hdfe_v11*.so --threads 24

The nine processes run in sequence. A process owns one switch configuration
and sends only counts and field signatures back to the controller. Native
profiles stay in memory, delimited by fit, including a refit on the same object.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


AUTO = 1 << 22
COPY = 1 << 20
BLOCK = 1 << 18
SWITCHES = ("fit_stats_beside", "gram_reuse_narrow", "cluster_fixed_sum", "residuals_move")
FIELDS = """
    coef_ stderr_ covariance_ tvalues_ pvalues_ conf_int_ omitted_ omitted_reason_
    nobs_ nobs_rows_ nobs_full_ nobs_full_rows_ num_singletons_ num_singletons_rows_
    nobs_effective_ nobs_full_effective_ num_singletons_effective_ groupvar_
    df_m_ df_a_ df_a_levels_ df_a_exact_ df_a_nested_ df_resid_ df_resid_unadj_
    num_clusters_ cluster_counts_ cluster_combo_counts_ cluster_scale_ model_has_constant_
    fe_num_levels_ fe_base_levels_ fe_base_redundant_ fe_redundant_ fe_num_coefs_ fe_inexact_
    fe_recovery_converged_ fe_recovery_iterations_ fe_recovery_max_delta_
    rss_ tss_ tss_within_ r2_ r2_within_ saturated_ num_iterations_ converged_
    precision_certified_ abs_residual_ abs_residual_rel_ reduced_pcg_status_
    reduced_pcg_discarded_iterations_ auto_routing_retry_fired_ auto_routing_retry_iterations_
    openmp_enabled_ threads_requested_ threads_used_ threads_effective_ thread_limit_code_
    gpu_attempted_ gpu_used_ gpu_status_code_
""".split()


@dataclass(frozen=True)
class Case:
    name: str
    p: int
    n: int = 65536
    se: str = "cluster"
    fe: bool = True
    intercept: bool = True
    weighted: bool = False
    automatic: bool = False
    sparse: bool = False
    omit_fe: int = 0
    duplicate: bool = False

    @property
    def kept(self):
        return self.n - (self.name == "below")

    @property
    def width(self):
        return self.p - self.omit_fe - self.duplicate + (self.intercept and not self.fe)


def grid(arm, threads):
    # The 9 -> 8 cluster cases distinguish omission by FE from omission by
    # rank. Without clusters the final width after the rank test decides.
    cases = [
        *(Case(f"p{p}", p, 262144 if p == 4 else 65536, sparse=p in (2, 7)) for p in range(1, 9)),
        Case("refit_empty", 2, omit_fe=2),
        Case("absorbed", 9, omit_fe=1),
        Case("rank", 9, duplicate=True),
        Case("both", 9, omit_fe=1, duplicate=True),
        Case("wide", 65, 8192, duplicate=True),
        Case("unsorted", 4),
        Case("multi", 4),
        Case("saved", 4),
        Case("iv", 4, se="robust"),
        Case("fast", 4),
        Case("weighted", 5, weighted=True),
        Case("no_fe", 3, 262144, se="robust", fe=False),
        Case("no_constant", 4, fe=False, intercept=False),
        Case("no_constant_aw", 4, fe=False, intercept=False, weighted=True),
        Case("consecutive", 1, 8192, se="unadjusted"),
        Case("serial_copy", 1, COPY - 1, se="unadjusted"),
        Case("partial_copy", 1, COPY + 7, se="unadjusted"),
        Case("full_copy", 1, (threads - 1) * BLOCK + 16, se="unadjusted"),
        Case("below", 1, AUTO, automatic=True),
        Case("at", 1, AUTO, automatic=True),
        Case("auto_eight", 9, AUTO, "unadjusted", automatic=True, duplicate=True),
        Case("auto_nine", 10, AUTO, "unadjusted", automatic=True, duplicate=True),
    ]
    # Repeat the expensive boundaries only in the arm isolating their switch.
    if arm in ("base", "default", "off"):
        return cases
    if arm in ("base_chunked", "chunked"):
        selection = {"p4", "weighted", "consecutive"}
    else:
        selection = {
            "fit_stats_beside": {"p4", "no_fe", "refit_empty", "consecutive", "weighted"},
            "gram_reuse_narrow": {"p4", "absorbed", "both", "at", "auto_nine"},
            "cluster_fixed_sum": {f"p{p}" for p in range(1, 9)},
            "residuals_move": {"p4", "serial_copy", "partial_copy", "full_copy"},
        }[arm]
    return [case for case in cases if case.name in selection]


class ContractFailure(Exception):
    """Only our own aggregate checks can supply text to the report."""


def require(condition, reason):
    if not condition:
        raise ContractFailure(reason)


def design(c):
    import numpy as np

    rng = np.random.default_rng(20261226 + c.p)
    row = np.arange(c.n, dtype=np.int32)
    worker = row // 16
    if c.name == "below":
        worker[-1] += 1  # Same input size as "at", one singleton removed.
    x = rng.standard_normal((c.p, c.n)).T
    y = rng.standard_normal(c.n) + x[:, 0] + (worker % 7)
    kwargs = {}
    if c.fe:
        # Alternate between clusters absorbed and clusters crossing FE levels.
        level = row % 64 if c.name in ("p2", "p5", "p8") else worker
        kwargs["fes"] = [level]
        for j in range(c.omit_fe):
            x[:, j] = level % (17 + j)
    if c.duplicate:
        x[:, -1] = x[:, -2]
    if c.se == "cluster":
        cl = worker * 1009 if c.sparse else worker
        if c.name == "unsorted":
            cl = np.roll(cl, 16)
        kwargs["clusters"] = [cl, row % 127] if c.name == "multi" else cl
    if c.weighted:
        kwargs["weights"] = rng.uniform(.5, 2., c.n)
    if c.name == "iv":
        z = rng.standard_normal((2, c.n)).T
        x[:, -1] += z[:, 0] + .5 * z[:, 1]
        kwargs.update(instruments=z, endogenous_idx=[c.p - 1])
    if c.name == "consecutive":
        # The two adjacent doubles of tests/fit_stats_chunked_contract.py.
        x[:, 0] = 2. * ((row // 8) % 2) - 1.
        y = 2. ** 30 + (row >= c.n - 4093) * 2. ** -22
        kwargs["fes"] = [row % 8]
    return y, x, kwargs


def signature(value):
    import numpy as np

    a = np.asarray(value)
    require(not a.dtype.hasobject, "non-numeric result")
    return a.dtype.str, a.shape, hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def record(m, c, requested):
    import numpy as np

    require(m.converged_ and m.precision_certified_, "convergence or certificate")
    require(m.openmp_enabled_ and not m.gpu_attempted_ and not m.gpu_used_, "CPU backend")
    require(m.threads_requested_ == requested and m.threads_used_ == m.threads_effective_, "team")
    require(not requested or m.threads_used_ == requested, "explicit team")
    require(1 < m.parallel_workers_active_ <= m.threads_used_, "active workers")
    if c.name == "full_copy":
        require(m.parallel_workers_active_ == requested, "full copy team")
    require(m.nobs_rows_ == c.kept and m.nobs_full_rows_ == c.n and
            m.num_singletons_rows_ == c.n - c.kept, "retained rows")
    require(m.model_has_constant_ == c.intercept, "constant")
    omitted = list(m.omitted_reason_)
    require(omitted.count(1) == c.omit_fe and omitted.count(2) == int(c.duplicate), "omissions")
    require(m.coef_.size == c.p + c.intercept and m.covariance_.shape == (m.coef_.size,) * 2, "shape")
    sample = m.sample_index_
    require(np.array_equal(sample, np.arange(c.kept, dtype=np.int32)), "sample")
    residuals = m.residuals_
    require(residuals.size == c.kept and np.isfinite(residuals).all(), "residuals")
    if not c.fe:
        require(signature(m.tss_) == signature(m.tss_within_), "TSS without fixed effects")
    fields = {key: signature(getattr(m, key)) for key in FIELDS}
    fields["absorption_method_used"] = signature(int(m.absorption_method_used))
    fields["sample_index_"] = signature(sample)
    fields["residuals_"] = signature(residuals)
    if c.name == "saved":
        effects = m.fe_effects_
        require(m.fe_recovery_converged_ and len(effects) == 1 and effects[0].size == c.kept, "saved effects")
        fields["fe_effects_"] = signature(effects[0])
    return dict(bits=fields, team=m.threads_used_, active=m.parallel_workers_active_,
                capacity=m.thread_capacity_, groups=m.num_clusters_)


def worker(module, arm, threads):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", module)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    require(Path(core.__file__).resolve() == module, "loaded module")
    first = None
    for c in grid(arm, threads):
        print("BEGIN", c.name, file=sys.stderr, flush=True)
        requested = 0 if c.automatic else threads
        if c.name == "refit_empty":
            m = first
        else:
            m = core.HdfeRegressor(se_type=c.se, num_threads=requested, fit_intercept=c.intercept,
                                   retain_fes=c.name == "saved", tol=1e-8, max_iter=100000,
                                   tolerance_mode="xhdfe-fast" if c.name == "fast" else "reghdfe-comparable")
        if c.name == "p4":
            first = m
        y, x, kwargs = design(c)
        m.fit(y, x, **kwargs)
        del y, x, kwargs
        print("END", c.name, file=sys.stderr, flush=True)
        print(json.dumps([c.name, record(m, c, requested)]), flush=True)


def profiles(stderr, cases):
    """Keep attempts from different fits separate, even when the object is reused."""
    traces = {}
    current = None
    for line in stderr.splitlines():
        if line.startswith("BEGIN "):
            name = line[6:]
            require(current is None and name not in traces, "profile start")
            current = name
            traces[name] = {}
        elif line.startswith("END "):
            require(current == line[4:], "profile end")
            current = None
        elif current and line.startswith("cpu_profile label="):
            data = dict(item.split("=", 1) for item in line.split() if "=" in item)
            traces[current].setdefault(data["label"], []).append(data)
    require(current is None and list(traces) == [c.name for c in cases], "profile coverage")
    return traces


def routes(c, arm, fma, r, trace, counts):
    def check(label, expected, **fields):
        hits = trace.get(label, ())
        require(len(hits) == int(expected), f"{c.name} {label} count={len(hits)} expected={int(expected)}")
        if expected:
            for key, value in fields.items():
                require(hits[0].get(key) == str(value), f"{c.name} {label} {key}")
            counts[label] += 1
            return hits[0]

    check("fit_total", True)
    check("fit_stats", True)  # A discarded attempt cannot certify the published route.
    if arm in ("base", "base_chunked"):
        for key in (*SWITCHES, "intercept_means"):
            check(key, False)
        return

    def enabled(key):
        return arm not in ("off", key) and c.name != "fast"

    team = r["team"]
    chunks = min(c.kept, max(48, r["capacity"]))
    one = c.se == "cluster" and c.name != "multi"
    region = "rank" if c.se == "cluster" else "selected"
    beside = enabled("fit_stats_beside") and arm != "chunked" and c.name not in ("iv", "refit_empty")
    stats = check("fit_stats_beside", beside, region=region, sums=1 + c.fe, chunks=chunks,
                  team=team, schedule="dynamic")
    if stats:
        used = stats.get("used")
        require((used, stats.get("reason")) in (("1", "none"), ("0", "no_overlap")),
                f"{c.name} overlap status")
        counts["overlap_" + region] += int(used)

    # The producer may offer both products without OLS consuming them.
    # Use the consumer's event and the independently specified widths.
    by_rank = one and 0 < c.p - c.omit_fe <= (64 if c.automatic else 8)
    by_final = c.automatic and c.se != "cluster" and 9 <= c.width <= 64
    reuse = (enabled("gram_reuse_narrow") and not c.weighted and (by_rank or by_final)
             and (not c.automatic or c.kept >= AUTO))
    check("gram_reuse_narrow", reuse, used=1, columns=c.width, rows=c.kept,
          cluster=int(one), explicit=int(not c.automatic))

    # Disabling the fixed sum must still leave the same fused score pass.
    fused = (c.name not in ("fast", "unsorted") and one and 1 <= c.width <= 8
             and (not c.sparse or fma))
    check("ols_cluster_combine", fused)
    check("ols_cluster_sparse_fused", fused and c.sparse, used=1, rows=c.kept, columns=c.width)
    fixed = enabled("cluster_fixed_sum") and fma and fused and not c.weighted
    check("cluster_fixed_sum", fixed, used=1, columns=c.width, groups=r["groups"], sparse=int(c.sparse))

    # Replacing a parallel copy must preserve the identity of the next team.
    blocks = (c.kept + BLOCK - 1) // BLOCK
    move = (enabled("residuals_move") and c.fe and not c.weighted and c.name not in ("saved", "iv")
            and (c.kept < COPY or blocks >= team))
    check("residuals_move", move, rows=c.kept)
    columns = c.p + 1
    check("intercept_means", c.fe and c.intercept and c.name != "fast", columns=columns,
          groups=(columns + c.weighted + 5) // 6, chunks=chunks, weighted=int(c.weighted))


def run(module, arm, threads, fma):
    cases = grid(arm, threads)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_PROFILE_CPU="1", OPENBLAS_NUM_THREADS="1",
               XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_FE_STRUCTURE_MODE="off",
               XHDFE_MOBILITY_MODE="off", XHDFE_AUTO_TEAM_COORDINATION="0")
    if arm in ("base_chunked", "chunked"):
        env["XHDFE_FIT_STATS_CHUNKED"] = "1"
    if arm == "off" or arm in SWITCHES:
        for name in SWITCHES:
            env["XHDFE_" + name.upper()] = "0" if arm in ("off", name) else "1"
    child = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                            "--worker", str(module), arm, str(threads)],
                           env=env, capture_output=True, text=True)
    if child.returncode:
        # Never echo the native trace, Python traceback or estimator output.
        started = [s[6:] for s in child.stderr.splitlines() if s.startswith("BEGIN ")]
        cause = [s[6:] for s in child.stderr.splitlines() if s.startswith("CHECK ")]
        raise ContractFailure(f"{arm} exit={child.returncode} case={started[-1:] or 'load'} check={cause[-1:]}")
    records = [json.loads(line) for line in child.stdout.splitlines()]
    require([name for name, result in records] == [c.name for c in cases], f"{arm} fit coverage")
    traces = profiles(child.stderr, cases)
    counts = Counter()
    for c, (name, result) in zip(cases, records):
        routes(c, arm, fma, result, traces[name], counts)
    if arm == "default":
        require(counts["overlap_rank"] and counts["overlap_selected"], "missing observed overlap")
    return dict(records), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--base-module", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--no-fma", action="store_true", help="expect the general cluster sum in a non-FMA build")
    args = parser.parse_args()
    # COPY + 7 takes five blocks. To observe a partial team we need more workers.
    require(args.threads > 5, "partial copy requires more than five threads")
    base, module = args.base_module.resolve(strict=True), args.module.resolve(strict=True)
    require(not base.samefile(module), "same module path")
    fingerprints = {}
    for path in (base, module):
        data = path.read_bytes()
        fingerprints[path] = hashlib.sha256(data).hexdigest()
        print(path, fingerprints[path], flush=True)
        if path == module:
            require((b"XHDFE_CLUSTER_FIXED_SUM" in data) == (not args.no_fma), "FMA build expectation")
        del data
    require(fingerprints[base] != fingerprints[module], "identical modules")
    totals = Counter()
    for arm in ("base", "default", "off", *SWITCHES, "base_chunked", "chunked"):
        start = time.monotonic()
        reference = arm in ("base", "base_chunked")
        results, counts = run(base if reference else module, arm, args.threads, not args.no_fma)
        if reference:
            previous = results
        else:
            for name, result in results.items():
                a, b = previous[name]["bits"], result["bits"]
                changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
                totals["fields"] += len(a)
                totals["differences"] += len(changed)
                if changed:
                    print("FAIL", arm, name, "changed", *changed, flush=True)
        totals["fits"] += len(results)
        totals["processes"] += 1
        teams = sorted({(x["team"], x["active"]) for x in results.values()})
        print(arm, f"fits={len(results)} seconds={time.monotonic() - start:.2f}", "teams/active", teams,
              "events", dict(counts), flush=True)
    for path, digest in fingerprints.items():
        require(digest == hashlib.sha256(path.read_bytes()).hexdigest(), "module changed during the contract")
    print("FIT_PASSES_245", "FAIL" if totals["differences"] else "PASS", dict(totals))
    return int(totals["differences"] != 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        try:
            worker(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
        except ContractFailure as error:
            print("CHECK", error, file=sys.stderr)
            raise SystemExit(1)
        except Exception as error:
            print("CHECK", type(error).__name__, file=sys.stderr)
            raise SystemExit(1)
    else:
        try:
            sys.exit(main())
        except ContractFailure as error:
            print("FIT_PASSES_245 FAIL", error)
            sys.exit(1)

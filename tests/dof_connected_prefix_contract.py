#!/usr/bin/env python3
"""Exercise the real DoF dispatch against two already built Python extensions.

Each fit uses just over the bitmap threshold, where the connectivity proof may
run. Use fresh processes and synthetic data, with caches disabled. This is a
functional test for the CPU and may use several hundred MiB per process.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


CASES = (
    "connected", "reversed_firstpair", "late_bridge", "disconnected",
    "gapped_long", "gapped_short", "frequency_weights", "requested_labels",
    "weighted_disconnected_labels",
)
PROVED = {"connected", "reversed_firstpair"}
PROPERTIES = (
    "coef_", "stderr_", "covariance_", "sample_index_", "omitted_reason_",
    "groupvar_", "fe_num_levels_", "fe_redundant_", "fe_num_coefs_",
    "fe_inexact_", "df_a_", "df_a_exact_", "df_a_levels_", "df_resid_",
    "df_resid_unadj_", "nobs_", "nobs_rows_", "num_singletons_rows_", "rss_",
    "tss_", "r2_", "r2_within_", "num_iterations_", "converged_",
)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(value):
    array = np.asarray(value)
    checksum = hashlib.sha256(np.ascontiguousarray(array)).hexdigest()
    return array.dtype.str, array.shape, checksum


def fit_case(module, case, threads):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", module)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)

    short_levels = 64
    long_levels = (1 << 28) // short_levels + 1
    disconnected = case in {"disconnected", "weighted_disconnected_labels"}
    groupvar = case in {"requested_labels", "weighted_disconnected_labels"}
    weighted = case in {"frequency_weights", "weighted_disconnected_labels"}
    swapped = case == "reversed_firstpair"

    # Each long level has a leaf row in its own year. The extra rows make a
    # spanning star of years, or two stars (even/odd) in the disconnected case.
    # Within each edge the extra x and y values sum to zero, so the fit does
    # not rely on slow convergence in the deliberately unbalanced panel.
    extra_year = np.repeat(np.arange(short_levels, dtype=np.int32), 4)
    extra_worker = extra_year % 2 if disconnected else np.zeros_like(extra_year)
    workers = np.arange(long_levels, dtype=np.int32)
    years = workers % short_levels
    rows = long_levels + extra_year.size
    x = np.zeros(rows)
    y = np.zeros(rows)
    if case == "late_bridge":
        worker = np.concatenate((workers, extra_worker))
        year = np.concatenate((years, extra_year))
        extra = slice(long_levels, None)
    else:
        worker = np.concatenate((extra_worker, workers))
        year = np.concatenate((extra_year, years))
        extra = slice(0, extra_year.size)
    x[extra] = np.tile([-1.0, 1.0, -1.0, 1.0], short_levels)
    y[extra] = 2.0 * x[extra] + np.tile([1.0, 1.0, -1.0, -1.0], short_levels)

    # Nonzero offsets and gaps test lookup semantics, including phantom long
    # nodes that would be counted if an identifier span were treated as dense.
    worker *= 2 if case == "gapped_long" else 1
    worker += 101
    year *= 2 if case == "gapped_short" else 1
    year += 1994
    fes = [year, worker] if swapped else [worker, year]
    levels = [short_levels, long_levels] if swapped else [long_levels, short_levels]
    components = 2 if disconnected else 1

    reg = core.HdfeRegressor(
        se_type="unadjusted", drop_singletons=False, num_threads=threads,
        tolerance_mode="reghdfe-comparable", reduced_pcg=False,
        dofadjustments="firstpair" if swapped else "all", groupvar=groupvar,
    )
    weights = np.full(rows, 2.0) if weighted else None
    reg.fit(y, x.reshape(-1, 1), fes=fes, weights=weights, fweights=weighted)

    require(reg.converged_, f"{case}: convergence")
    require(list(reg.fe_num_levels_) == levels, f"{case}: observed levels")
    require(list(reg.fe_redundant_) == [0, components], f"{case}: component count")
    require(reg.df_a_ == sum(levels) - components, f"{case}: absorbed DoF")
    require(reg.nobs_rows_ == rows and reg.nobs_ == rows * (2 if weighted else 1),
            f"{case}: row and frequency counts")
    require(np.array_equal(reg.sample_index_, np.arange(rows, dtype=np.intc)),
            f"{case}: estimation sample")
    np.testing.assert_allclose(reg.coef_[0], 2.0, rtol=0.0, atol=1e-12)
    labels = np.asarray(reg.groupvar_)
    if groupvar:
        expected_labels = (year - 1994) % 2 + 1 if disconnected else np.ones_like(year)
        require(labels.dtype == np.dtype(np.intc), f"{case}: label type {labels.dtype}")
        require(np.array_equal(labels, expected_labels), f"{case}: component labels")
    else:
        require(labels.size == 0, f"{case}: unexpected component labels")
    print(json.dumps({name: digest(getattr(reg, name)) for name in PROPERTIES}))


def arm(module, case, threads, candidate):
    env = {key: value for key, value in os.environ.items() if not key.startswith("XHDFE_")}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_PROFILE_CPU="1",
               XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_FE_STRUCTURE_MODE="off")
    done = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()),
         "--child", str(module), "--case", case, "--threads", str(threads)],
        env=env, capture_output=True, text=True,
    )
    require(done.returncode == 0, f"{module} {case}: {done.stderr}")
    records = [line for line in done.stderr.splitlines() if "site=components path=" in line]
    require(len(records) == 1, f"{module} {case}: expected one counting trace, got {records}")
    fields = dict(token.split("=", 1) for token in records[0].split()[1:])
    want = "connected_prefix" if candidate and case in PROVED else "serial"
    require(fields["path"] == want, f"{module} {case}: {records[0]}")
    if want == "connected_prefix":
        require(1 <= int(fields["proof_rows"]) <= 32768, f"{case}: witness prefix length")
    if case.startswith("gapped_"):
        side = "base" if case == "gapped_long" else "other"
        require(fields[side] == "densemap", f"{module} {case}: gap not recognised")
    return json.loads(done.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        fit_case(args.child, args.case[0], args.threads)
        return
    if not args.reference or not args.candidate:
        parser.error("pass --reference and --candidate for the built extensions")
    cases = args.case or CASES
    for case in cases:
        reference = arm(args.reference.resolve(), case, args.threads, candidate=False)
        candidate = arm(args.candidate.resolve(), case, args.threads, candidate=True)
        changed = [name for name in PROPERTIES if reference[name] != candidate[name]]
        require(not changed, f"{case}: candidate differs from reference in {changed}")
        print(f"PASS {case}", flush=True)
    print(f"DOF_CONNECTED_PREFIX_CONTRACT_PASS {len(cases)} cases")


if __name__ == "__main__":
    main()

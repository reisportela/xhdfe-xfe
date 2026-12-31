#!/usr/bin/env python3
"""Synthetic CPU fits against the starting module, with the RHS profile checked per fit.

Use matching Linux x86-64 GCC OpenMP builds. The native pair on this host
has AVX-512. Supply --generic for a pair built without AVX-512.

    python3 -I -B tests/reduced_rhs_groups_contract.py --module build/py_hdfe_v11*.so \
        --base-module build/partida/py_hdfe_v11*.so --threads 24

All arrays stay in the child. Only field signatures and aggregate checks
reach the controller. No timings enter this contract.
"""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


@dataclass(frozen=True)
class Case:
    name: str
    effects: str
    columns: int  # response included
    route: str
    shuffle: bool = False


LEVELS = dict(w=8192, f=2048, y=8, r=16)
CASES = (
    Case("runs", "wyf", 5, "runs"),
    Case("nine", "fwy", 9, "joint", True),
    Case("eleven", "ywrf", 11, "joint"),
    Case("merged", "wf", 5, "jacobi", True),
    Case("single", "wf", 2, "joint"),
    Case("weighted", "wyf", 5, ""),
    Case("saved", "wyf", 5, ""),
    Case("runs_off", "wyf", 5, ""),
)
FIELDS = """
    coef_ stderr_ covariance_ residuals_ sample_index_ omitted_ rss_ tss_ tss_within_
    df_m_ df_a_ df_resid_ abs_residual_ abs_residual_rel_ num_iterations_ converged_
    precision_certified_ reduced_pcg_status_ reduced_pcg_discarded_iterations_
    nobs_rows_ nobs_full_rows_ num_singletons_rows_ fe_num_levels_
    threads_requested_ threads_used_ threads_effective_ gpu_attempted_ gpu_used_
""".split()
EVENT = "xhdfe reduced_pcg event=rhs_groups "


class Failure(Exception):
    pass


def require(ok, label):
    if not ok:
        raise Failure(label)


def signature(value):
    import numpy as np
    a = np.asarray(value)
    require(a.dtype.kind in "biuf" and np.isfinite(a).all(), "invalid result")
    return a.dtype.str, a.shape, hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def fit(core, c, threads):
    import numpy as np

    rng = np.random.default_rng(20261226)
    n = LEVELS["w"] * LEVELS["y"]
    row = np.arange(n, dtype=np.int32)
    # Equal counts for every level. Repeating each firm twice forces the
    # merged geometry in the Jacobi case. Year makes every three-way cell distinct.
    repeat = 2 if c.name == "merged" else 1
    firm = np.repeat(rng.permutation(n // repeat) % LEVELS["f"], repeat)
    codes = dict(w=row // LEVELS["y"], f=firm, y=row % LEVELS["y"], r=rng.permutation(n) % LEVELS["r"])
    order = rng.permutation(n) if c.shuffle else row
    fes = [np.ascontiguousarray(codes[key][order], dtype=np.int32) for key in c.effects]
    x = rng.standard_normal((c.columns - 1, n)).T
    y = rng.standard_normal(n) + .5 * x[:, 0] + codes["w"][order] % 7
    model = core.HdfeRegressor(num_threads=threads, se_type="unadjusted", max_iter=100000,
                               absorption_method="auto", tolerance_mode="reghdfe-comparable",
                               reduced_pcg_joint=False if c.route == "jacobi" else None,
                               reduced_pcg_runs=False if c.name == "runs_off" else None,
                               retain_fes=c.name == "saved")
    kwargs = dict(weights=rng.uniform(.5, 2., n)) if c.name == "weighted" else {}
    model.fit(y, x, fes=fes, **kwargs)
    require(model.converged_ and model.precision_certified_ and model.abs_residual_rel_ <= 1e-11, "certificate")
    require(int(model.absorption_method_used) == 8 and model.reduced_pcg_status_ == 1
            and model.reduced_pcg_reason_ == "none" and model.reduced_pcg_discarded_iterations_ == 0, "accepted tier")
    require(model.openmp_enabled_ and not model.gpu_attempted_ and not model.gpu_used_, "CPU")
    require(model.threads_requested_ == model.threads_used_ == model.threads_effective_ == threads
            and 1 < model.parallel_workers_active_ <= threads, "team")
    require(model.nobs_rows_ == model.nobs_full_rows_ == n and np.array_equal(model.sample_index_, row), "sample")
    require(model.coef_.size == c.columns and model.covariance_.shape == (c.columns, c.columns)
            and model.residuals_.size == n and not np.any(model.omitted_), "dimensions")
    bits = {field: signature(getattr(model, field)) for field in FIELDS}
    if c.name == "saved":
        effects = model.fe_effects_
        require(model.fe_recovery_converged_ and len(effects) == len(fes), "recovery")
        for j, effect in enumerate(effects):
            require(effect.size == n, "effect size")
            bits[f"effect{j}"] = signature(effect)
        for field in ("fe_recovery_iterations_", "fe_recovery_max_delta_"):
            bits[field] = signature(getattr(model, field))
    return bits


def worker(module, cases, threads):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", module)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    require(Path(core.__file__).resolve() == module, "module path")
    for c in cases:
        print("BEGIN", c.name, file=sys.stderr, flush=True)
        bits = fit(core, c, threads)
        print("END", c.name, file=sys.stderr, flush=True)
        print(json.dumps([c.name, bits]), flush=True)


def expected(c, threads, generic):
    if not c.route:
        return []
    parts = 4 + LEVELS["w"] // sum(LEVELS[k] for k in c.effects if k != "w")
    # GCC uses the same physical width for both blocks, even the tail of four.
    blocks = {9: ((0, 5), (5, 4)), 11: ((0, 6), (6, 5))}.get(c.columns, ((0, c.columns),))
    records = []
    for first, width in blocks:
        groups = max(1, min((width + 1) // 2, threads // parts))
        active = groups > 1 or not generic
        records.append(dict(route=c.route, col0=first, width=width, lanes=2 if c.columns == 2 else 8,
                            remaining=len(c.effects) - 1, sorted=int(not c.shuffle), merged=int(c.name == "merged"),
                            requested_threads=threads, parts=parts, groups=groups if active else 0,
                            used=int(active), reason="none" if active else "scope"))
    return records


def run(module, arm, args):
    cases = CASES[:1] if arm == "environment" else CASES
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_PROFILE_CPU="1", OPENBLAS_NUM_THREADS="1",
               XHDFE_MOBILITY_MODE="off", XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_FE_STRUCTURE_MODE="off",
               XHDFE_AUTO_TEAM_COORDINATION="0")
    if arm == "environment":
        # A conflicting process setting must leave the default active.
        env["XHDFE_REDUCED_PCG_RHS_GROUPS"] = "0"
    digest = hashlib.sha256(module.read_bytes()).hexdigest()
    child = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                            "--worker", arm, "--module", str(module), "--threads", str(args.threads)],
                           env=env, capture_output=True, text=True, timeout=420)
    require(hashlib.sha256(module.read_bytes()).hexdigest() == digest, "module changed")
    if child.returncode:
        # Never forward a native error, traceback or the fit's standard output.
        marks = [line[6:] for line in child.stderr.splitlines() if line.startswith("BEGIN ")]
        checks = [line[6:] for line in child.stderr.splitlines() if line.startswith("CHECK ")]
        raise Failure(f"{arm} exit={child.returncode} case={marks[-1:] or 'load'} check={checks[-1:]}")
    output = [json.loads(line) for line in child.stdout.splitlines()]
    require([name for name, _ in output] == [c.name for c in cases], "result coverage")
    current = None
    finished = used = 0
    for line in child.stderr.splitlines():
        if line.startswith("BEGIN "):
            require(current is None and finished < len(cases), "profile start")
            current = cases[finished]
            require(line == "BEGIN " + current.name, "profile order")
            events, totals = [], 0
        elif line.startswith("cpu_profile label=fit_total "):
            require(current is not None, "profile outside fit")
            totals += 1
        elif line.startswith(EVENT):
            require(current is not None, "RHS outside fit")
            tokens = [s.split("=", 1) for s in line[len(EVENT):].split()]
            fields = dict(tokens)
            require(len(fields) == len(tokens), "duplicate RHS field")
            events.append(fields)
        elif line.startswith("END "):
            require(current and line == "END " + current.name and totals == 1, "profile end")
            want = [] if arm == "base" else expected(current, args.threads, args.generic)
            require(len(events) == len(want), f"{arm} {current.name} RHS count={len(events)} expected={len(want)}")
            for actual, record in zip(events, want):
                for key, value in record.items():
                    require(actual.get(key) == str(value), f"{arm} {current.name} {key} expected={value}")
                used += record["used"]
            finished += 1
            current = None
    require(current is None and finished == len(cases), "profile coverage")
    print(f"{arm} module={module} sha256={digest} fits={finished} active_blocks={used}")
    return dict(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--base-module", type=Path)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--generic", action="store_true", help="GCC pair built without AVX-512")
    parser.add_argument("--worker", choices=("base", "candidate", "environment"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    module = args.module.resolve(strict=True)
    if args.worker:
        worker(module, CASES[:1] if args.worker == "environment" else CASES, args.threads)
        return
    if not args.base_module or args.threads < 16:
        parser.error("supply --base-module and at least 16 threads for the multi-group cases")
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise SystemExit("NOT_RUN requires Linux x86-64 GCC OpenMP")
    base = args.base_module.resolve(strict=True)
    require(not module.samefile(base), "same module")
    reference = run(base, "base", args)
    for arm in ("candidate", "environment"):
        records = run(module, arm, args)
        for name, bits in records.items():
            differences = [k for k in reference[name].keys() | bits.keys() if reference[name].get(k) != bits.get(k)]
            require(not differences, f"{arm} {name} differing fields={sorted(differences)}")
    print("RHS_GROUPS_CONTRACT_PASS differences=0")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("CHECK", str(error) if isinstance(error, Failure) else type(error).__name__, file=sys.stderr)
        sys.exit(1)

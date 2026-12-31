#!/usr/bin/env python3
"""Cross-process checks of the saved-effects cache on deterministic synthetic panels."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from later_switches import LATER
from reduced_pcg_fine_cache_contract import load, lowmob_design, run_child
from reduced_pcg_trace_final_contract import design as trace_design


NUMBERS = ("coef_", "covariance_", "stderr_", "residuals_", "sample_index_",
           "omitted_reason_", "num_iterations_", "abs_residual_rel_")
DIAGNOSTICS = ("reduced_pcg_status_", "reduced_pcg_reason_",
               "reduced_pcg_discarded_iterations_", "reduced_pcg_fine_used_",
               "reduced_pcg_fine_parts_", "reduced_pcg_hinted_applies",
               "fe_recovery_iterations_", "fe_recovery_max_delta_", "fe_recovery_converged_")


def digest(a):
    a = np.ascontiguousarray(a)
    return [a.dtype.str, list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]


def v6_saved_effects_digest(data):
    """Independent digest reconstruction for adversarial Linux records."""
    pos = 32
    words = [0x5848444645414253]

    def read(fmt):
        nonlocal pos
        values = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return values

    def blob(size):
        nonlocal pos
        value = data[pos:pos + size]
        pos += size
        return value

    def vector():
        size, = read("i")
        values = read(f"{size}i")
        words.extend((size, *values))
        return values

    def values(size):
        words.extend((size, blob(8 * size)))

    def to_word(value):
        if isinstance(value, float):
            value, = struct.unpack("<Q", struct.pack("<d", value))
        return struct.pack("<Q", value % 2**64)

    words.extend(read("4Q"))
    meta = read("6i4d3?3idi2d")
    nobs, cols = meta[:2]
    words.extend(meta)
    levels = vector()
    vector()
    size, = read("q")
    assert size == nobs
    values(size)
    size, = read("Q")
    assert size == nobs * cols
    words.extend((nobs, cols))
    values(size)
    words.extend((0x5848444645563600, 1))
    words.extend(read("did10iq2d"))
    reason_size, = read("i")
    words.extend((reason_size, blob(reason_size), blob(32)))
    vector()
    beta_size, = read("i")
    values(beta_size)
    values(nobs)
    words.append(len(levels))
    for count in levels:
        indices = vector()
        assert len(indices) in (0, count)
        values(count if indices else nobs)
    assert pos == len(data) - 32

    out = hashlib.sha256(b"xhdfe-cache-sha256-blocks-v1")
    out.update(to_word(0x58484446454f5554) + to_word(len(words)))
    megabyte = 1 << 20
    for node in words:
        if isinstance(node, (bytes, bytearray)):
            leaves = [node[i:i + megabyte] for i in range(0, len(node), megabyte)] or [b""]
            out.update(b"\1" + to_word(len(node)) + to_word(len(leaves)))
            for block in leaves:
                out.update(hashlib.sha256(b"C" + to_word(len(block)) + block).digest())
        else:
            out.update(b"\0" + to_word(node))
    return out.digest()


def fixture(case):
    if case in ("primary", "certify"):
        panel = trace_design("w")
        return panel["y"], panel["X"], panel["fes"], None
    y, x, fes = lowmob_design()
    weights = None
    if case == "weighted":
        rng = np.random.default_rng(864)
        fes.append(rng.integers(0, 45, len(y), dtype=np.int32))
        weights = 1.0 + 0.125 * (np.arange(len(y)) % 8)
    return y, x, fes, weights


def fit(args):
    mod = load(str(args.module.resolve(strict=True)))
    y, x, fes, weights = fixture(args.case)
    clusters = fes[1] if args.vce == "cluster_firm" else fes[0] if args.vce == "cluster_worker" else None
    model = mod.HdfeRegressor(
        num_threads=4, retain_fes=not args.ordinary, fit_intercept=args.case != "no_constant",
        tolerance_mode="reghdfe-comparable", tol=1e-8, max_iter=100000,
        reduced_pcg=args.case != "outside_tier", reduced_pcg_apply_fine=8,
        se_type="cluster" if clusters is not None else "unadjusted",
    )
    model.fit(y, x, fes=fes, weights=weights, clusters=clusters)
    sample = model.sample_index_.astype(np.int64)
    bits = {name: digest(getattr(model, name)) for name in NUMBERS}
    bits["effects"] = [digest(values) for values in model.fe_effects_]
    diag = {name: digest(getattr(model, name)) for name in DIAGNOSTICS if hasattr(model, name)}
    print(json.dumps(dict(bits=bits, diagnostics=diag, method=int(model.absorption_method_used),
                          hit=bool(model.reduced_pcg_cache_hit_), gpu_used=bool(model.gpu_used_),
                          converged=bool(model.converged_), certified=bool(model.precision_certified_),
                          n=int(model.nobs_), levels=[len(np.unique(fe[sample])) for fe in fes])))


def test(args):
    out = args.out.resolve()
    out.mkdir()
    module = args.module.resolve(strict=True)
    baseline = args.baseline.resolve(strict=True)
    script = Path(__file__).resolve()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("XHDFE_", "OMP_", "KMP_", "GOMP_"))
           and k not in ("LD_LIBRARY_PATH", "LD_PRELOAD")}
    env.update(XHDFE_GPU_BACKEND=args.backend, XHDFE_MOBILITY_MODE="off", XHDFE_FE_STRUCTURE_MODE="off",
               OMP_WAIT_POLICY="passive", OPENBLAS_NUM_THREADS="1", TMPDIR=str(out),
               CUDA_CACHE_PATH=str(out / "cuda-cache"), XHDFE_PROFILE_SAVEFE="1",
               XHDFE_AUTO_ROUTING_RETRY_DIAG="1", XHDFE_REDUCED_PCG_TRACE="1")
    rows = {}
    errors = []

    def check(ok, label):
        if not ok:
            errors.append(label)
            print("FAIL", label, flush=True)

    def run(label, case, mode, path, *, lib=module, vce="unadjusted", extra=None, ordinary=False):
        child = [sys.executable, "-B", "-I", str(script), "--module", str(lib), "--case", case, "--vce", vce]
        if ordinary:
            child.append("--ordinary")
        effective = dict(env, XHDFE_ABSORPTION_CACHE_MODE=mode, XHDFE_ABSORPTION_CACHE=str(path))
        if case == "certify":
            effective["XHDFE_CERTIFY"] = "1"
        if case == "no_constant":
            effective["XHDFE_FE_NORMALIZE"] = "reghdfe"
        effective.update(extra or {})
        result = run_child(child, env=effective, cwd=out, text=True, capture_output=True, timeout=420)
        (out / (label + ".log")).write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(f"{label}: exit {result.returncode}, see log")
        record = json.loads(result.stdout)
        record["profile"] = {name: float(ms) for name, ms in
                             re.findall(r"savefe_profile label=(savefe_cache_\w+) ms=(\S+)", result.stderr)}
        record["recovered_in_reader"] = "label=savefe_partial" in result.stderr
        record["projection"] = "savefe_accurate_projection published=1" in result.stderr
        record["abandoned"] = "published=0 skipped=0" in result.stderr
        rows[label] = record
        check(record["converged"] and record["certified"] and record["gpu_used"] == (args.backend == "cuda"), label)
        return record

    cases = args.only.split(",")
    for case in cases:
        cache = out / f"{case}.cache"
        fresh = run(f"{case}_fresh", case, "off", cache)
        writer = run(f"{case}_writer", case, "write", cache)
        reader = run(f"{case}_reader", case, "read", cache)
        old = run(f"{case}_old", case, "off", cache, lib=baseline)
        # With the later changes off, and for the four weighted effects also the retry above 1e-11 that serves them since
        # 23dec2026 (tests/comparable_full_scope_contract.py), the fit is the baseline's.
        former = run(f"{case}_former_scope", case, "off", cache,
                     extra={**LATER, **({"XHDFE_COMPARABLE_FULL_SCOPE": "0"} if case == "weighted" else {})})
        rows[f"{case}_writer"]["cache_bytes"] = cache.stat().st_size
        if args.backend == "cuda":
            check(not reader["hit"], f"{case}: the CUDA reader preserves its bypass")
            continue
        check(writer["bits"] == fresh["bits"] and former["bits"] == old["bits"],
              f"{case}: identity of the fresh fit")
        check(writer["diagnostics"] == fresh["diagnostics"] and former["diagnostics"] == old["diagnostics"],
              f"{case}: fresh diagnostics")
        check(reader["hit"] and not reader["recovered_in_reader"], f"{case}: hit without recovery")
        check(writer["bits"] == reader["bits"] and writer["diagnostics"] == reader["diagnostics"],
              f"{case}: the writer's published bytes and diagnostics")
        if case in ("lowmob", "outside_tier"):
            check(writer["projection"], f"{case}: E1 actually published")
            check((writer["method"] == 8) == (case == "lowmob"), f"{case}: projection method scope")

    if "lowmob" in cases and args.backend == "cpu":
        cache = out / "lowmob.cache"
        original = cache.read_bytes()
        expected = rows["lowmob_fresh"]
        marker = out / "invalid_flags.cache"
        invalid = bytearray(original)
        assert struct.unpack_from("<i", invalid, 84)[0] == 3, "the lowmob writer published the E1 convention"
        assert v6_saved_effects_digest(original) == original[-32:]
        struct.pack_into("<i", invalid, 84, 7)
        invalid[-32:] = v6_saved_effects_digest(invalid)
        marker.write_bytes(invalid)
        broken = out / "truncated.cache"
        broken.write_bytes(original[:-100])
        for label, path in (("bad_flags", marker), ("truncated", broken)):
            read = run(label, "lowmob", "read", path)
            check(not read["hit"] and read["bits"] == expected["bits"], f"{label}: complete fresh fallback")
        read = run("expand_failure", "lowmob", "read", cache, extra={"XHDFE_TEST_SAVEFE_CACHE_FAILURE": "expand"})
        check(not read["hit"] and read["bits"] == expected["bits"], "failed expansion: fresh result")
        for fault in ("compact", "commit"):
            attempt = run(f"{fault}_failure", "lowmob", "write", cache,
                          extra={"XHDFE_TEST_SAVEFE_CACHE_FAILURE": fault})
            check(attempt["bits"] == expected["bits"] and cache.read_bytes() == original, f"{fault}: old entry preserved")
        check(not list(out.glob(".xhdfe-cache-*.tmp")), "no abandoned temporary cache file")
        # Unadjusted -> clustered can share only when both inputs to the stored
        # publication match. In either case the reader must deliver its own VCE.
        cluster = run("cluster_fresh", "lowmob", "off", cache, vce="cluster_firm")
        shifted = run("cluster_read", "lowmob", "read", cache, vce="cluster_firm")
        check(shifted["bits"] == cluster["bits"] and cluster["bits"]["covariance_"] != expected["bits"]["covariance_"],
              "clustered reader's VCE and residuals")
        cluster_cache = out / "cluster.cache"
        cluster_written = run("cluster_writer", "lowmob", "write", cluster_cache, vce="cluster_firm")
        cluster_hit = run("cluster_hit", "lowmob", "read", cluster_cache, vce="cluster_firm")
        check(cluster_hit["hit"] and cluster_hit["bits"] == cluster_written["bits"] == cluster["bits"],
              "cluster-to-cluster hit")
        worker = run("worker_fresh", "lowmob", "off", cluster_cache, vce="cluster_worker")
        changed = run("worker_read", "lowmob", "read", cluster_cache, vce="cluster_worker")
        check(changed["bits"] == worker["bits"], "reader that clusters by the other dimension")

    for case in ("lowmob", "weighted"):
        if case not in cases or args.backend != "cpu":
            continue
        previous = out / f"{case}.cache"
        before = previous.read_bytes()
        # The sweeps of the weighted fit reach the floor and leave no projection to abandon
        # (weighted_sweep_finish_contract.py, 23dec2026) unless that switch is at 0.
        whole = {"XHDFE_WEIGHTED_SWEEP_FINISH": "0"} if case == "weighted" else {}
        fresh = run(f"{case}_e1_off", case, "off", previous,
                    extra={"XHDFE_SAVEFE_ACCURATE_PROJECTION": "0", **whole})
        for suffix, cache in (("new", out / f"{case}_abandoned.cache"), ("old", previous)):
            failed = run(f"{case}_{suffix}_abandoned", case, "write", cache,
                         extra={"XHDFE_TEST_SAVEFE_PROJECTION_ABANDON": "1", **whole})
            check(failed["abandoned"] and failed["bits"] == fresh["bits"], f"{case}: effective abandonment ({suffix})")
        check(not (out / f"{case}_abandoned.cache").exists() and previous.read_bytes() == before,
              f"{case}: a failed E1 attempt never publishes")

    (out / "summary.json").write_text(json.dumps(dict(rows=rows, errors=errors), indent=2, allow_nan=False) + "\n")
    print(f"SAVEFE_CACHE_{'FAIL' if errors else 'PASS'} {len(rows)} fits, {len(errors)} failures")
    return int(bool(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--module", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--only", default="lowmob,outside_tier,weighted,primary,no_constant,certify")
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--case")
    p.add_argument("--vce", default="unadjusted")
    p.add_argument("--ordinary", action="store_true")
    args = p.parse_args()
    if args.case:
        fit(args)
        return 0
    if not args.out or not args.baseline:
        p.error("--out and --baseline are required")
    return test(args)


if __name__ == "__main__":
    raise SystemExit(main())

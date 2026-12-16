#!/usr/bin/env python3
"""FE cache must preserve the input design despite corruption or stale files.

Package E (volta 2, 15dec2026): the module writes the v3 record (xhdfe_fe_structure_cache_v3: the signature of the
inputs, the dimensions, the singleton flag, the filter and a digest of all of them; 116 + 4 keep_count bytes, no
code built) and still reads the v2 record of the releases before it. The negatives of v2 run on a genuine v2 file
written by --base-module (a module that writes v2: main's build/); those of v3 on the module's own file, plain
corruption first (truncated, one bit of the digest, trailing bytes, the magic's padding, an earlier magic, another
input's record, header fields and entries), then, with --forge (tests/fe_structure_cache_record_forge.cpp built
against the module's library), structural damage with the digest recomputed: an entry out of range, negative, out
of order or repeated; dimensions that do not cohere; the singleton flag; a filter in a record without singleton
pruning; a frequency-two row excluded under frequency weights. The forge's identity rewrite must give back the
writer's bytes and be read (a hit), so that each forged record is refused for its structure, not for its digest.
Every damaged record is a miss: the fit is the cold one (the independent QR, or the fit without the cache), the file
in read mode is left as it was, and the hit's receipt (XHDFE_PROFILE_CPU: cpu_profile label=fe_cache_hit format=N)
is absent; every genuine record is a hit with its format's receipt. A v2 hit in auto mode leaves the file v2; write
mode replaces it with v3. The base module before a v3 record (migration the other way): a miss in read mode (its
singleton scan runs, its hit's filter does not; the file left as it was) and in auto mode (the file rewritten as v2),
with the fit of the base without the cache, bit for bit; its own v2 record, the positive control, a hit. A write that
cannot open its file (a folder that does not exist) and a publication interrupted before the rename
(XHDFE_TEST_FE_CACHE_WRITE_FAILURE=write|commit) leave the previous entry byte for byte, no temporary file, and the
results of the cold fit (no code is built by the v3 writer at all).

    python3 tests/analytic_precision/fe_structure_cache_contract.py --module CAND.so --scratch NEW_DIR
        [--base-module MAIN.so] [--forge FORGE]
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
from scipy.linalg import qr

MAGIC_V2 = b"xhdfe_fe_structure_cache_v2".ljust(32, b"\0")
MAGIC_V3 = b"xhdfe_fe_structure_cache_v3".ljust(32, b"\0")
HIT = re.compile(r"cpu_profile label=fe_cache_hit format=(\d+)")


def load(module):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", module)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def data():
    rng = np.random.default_rng(11)
    n = 3000
    f1 = rng.integers(0, 60, n).astype(np.int32)
    f2 = rng.integers(0, 45, n).astype(np.int32)
    f3 = rng.integers(0, 45, n).astype(np.int32)
    x = rng.normal(size=(n, 1)) + .7*rng.normal(size=45)[f2, None]
    y = x[:, 0] + rng.normal(size=60)[f1] + 3*rng.normal(size=45)[f2] + rng.normal(size=n)
    f1[-1] = f2[-1] = f3[-1] = 80  # one independently known singleton
    return n, f1, f2, f3, x, y


def frequency_data():
    """Frequency weights 1 and 2: sixty one-row workers, the first thirty of frequency two (kept), the others of
    frequency one (pruned); frequency two on a block of ordinary rows too."""
    rng = np.random.default_rng(1215)
    n = 2000
    worker = rng.integers(0, 250, n).astype(np.int32)
    firm = rng.integers(0, 30, n).astype(np.int32)
    worker[:60] = (900 + np.arange(60)).astype(np.int32)
    w = np.ones(n)
    w[:30] = 2.0
    w[500:700] = 2.0
    x = rng.normal(size=(n, 2))
    y = x.sum(axis=1) + rng.normal(size=1000)[worker] + rng.normal(size=30)[firm] + rng.normal(size=n)
    return n, worker, firm, x, y, w


def child_write(module, path, which):
    """Writes a record with `module` (a separate process: two modules cannot share one)."""
    core = load(module)
    n, f1, f2, f3, x, y = data()
    m = core.HdfeRegressor(num_threads=2)
    m.fit(y, x, [f1, f2 if which == "f2" else f3])
    print("CHILD_WRITE ok", path, flush=True)


def child_fit(module):
    """A fit of the first data with `module` (the cache's path and mode in the environment): b and V in hex and the
    sample, one JSON line."""
    core = load(module)
    n, f1, f2, f3, x, y = data()
    m = core.HdfeRegressor(num_threads=2)
    m.fit(y, x, [f1, f2])
    print("CHILD_FIT " + json.dumps(dict(b=[float.hex(float(v)) for v in np.ravel(m.coef_)],
                                         V=[float.hex(float(v)) for v in np.ravel(m.covariance_)],
                                         sample=[int(v) for v in m.sample_index_])), flush=True)


def captured(fn):
    """Runs fn with the process's stderr (fd 2, where the library writes its profile) in a temporary file."""
    with tempfile.TemporaryFile() as tmp:
        sys.stderr.flush()
        saved = os.dup(2)
        os.dup2(tmp.fileno(), 2)
        try:
            fn()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        tmp.seek(0)
        return tmp.read().decode(errors="replace")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--module", type=Path)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--base-module", type=Path)
    p.add_argument("--forge", type=Path)
    p.add_argument("--child-write", nargs=3, metavar=("MODULE", "PATH", "FE"))
    p.add_argument("--child-fit", metavar="MODULE")
    a = p.parse_args()
    if a.child_write:
        child_write(*a.child_write)
        return 0
    if a.child_fit:
        child_fit(a.child_fit)
        return 0
    a.scratch.mkdir(parents=True, exist_ok=False)
    # The receipt of a hit and the profile are read once per process: set before the module's first fit.
    os.environ.update(XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_MOBILITY_MODE="off", XHDFE_PROFILE_CPU="1")
    os.environ.pop("XHDFE_TEST_FE_CACHE_WRITE_FAILURE", None)
    core = load(a.module)
    n, f1, f2, f3, x, y = data()
    design = np.column_stack((np.eye(60)[f1[:-1]], np.eye(45)[f2[:-1]]))
    q, r, _ = qr(design, mode="economic", pivoting=True)
    rank = int(np.sum(abs(np.diag(r)) > 1e-10))
    q = q[:, :rank]
    xt = x[:-1, 0] - q @ (q.T @ x[:-1, 0])
    yt = y[:-1] - q @ (q.T @ y[:-1])
    b = xt @ yt / (xt @ xt)
    u = yt - xt*b
    v = (u @ u)/(n-1-rank-1)/(xt @ xt)
    rows = []

    def fit(name, mode, fe=f2, check=True, threads=2, hit=None):
        """A fit of the first data with the record `name` in `mode`; `hit`: the expected receipt (None: no hit)."""
        path = a.scratch/name
        os.environ.update(XHDFE_FE_STRUCTURE_CACHE=str(path), XHDFE_FE_STRUCTURE_MODE=mode)
        previous = path.read_bytes() if path.exists() else None
        m = core.HdfeRegressor(num_threads=threads)
        err = captured(lambda: m.fit(y, x, [f1, fe]))
        found = HIT.search(err)
        receipt = int(found.group(1)) if found else None
        assert receipt == hit, f"{name} ({mode}): hit receipt {receipt}, expected {hit}"
        if check:
            assert abs(m.coef_[0]-b) <= 1e-9, f"{name}: b"
            assert abs(m.covariance_[0, 0]-v) <= 1e-8*v, f"{name}: V"
            assert np.array_equal(m.sample_index_, np.arange(n-1)), f"{name}: sample"
        if mode == "read":
            assert path.read_bytes() == previous, f"{name}: the file changed in read mode"
        rows.append(dict(case=name, mode=mode, b=float(m.coef_[0]), hit=receipt, status="PASS"))
        return path.read_bytes() if path.exists() else None

    def damage(base_bytes, prefix, cases):
        out = {}
        for name, position, value in cases:
            payload = bytearray(base_bytes)
            struct.pack_into("<i", payload, position, value)
            out[f"{prefix}{name}.bin"] = bytes(payload)
        return out

    # v3, the module's own record.
    original = fit("A3.bin", "write")
    assert original[:32] == MAGIC_V3, "the record is not v3"
    assert len(original) == 116 + 4*(n-1), f"v3 size {len(original)}, expected {116 + 4*(n-1)}"
    fit("A3.bin", "read", threads=1, hit=3)
    fit("A3.bin", "auto", hit=3)
    other = fit("B3.bin", "write", f3, False)
    assert other[:32] == MAGIC_V3
    digest_bit = bytearray(original)
    digest_bit[-1] ^= 1
    padding = bytearray(original)
    padding[31] = 1
    damaged = {
        "v3_truncated_1.bin": original[:-1],
        "v3_truncated_40.bin": original[:-40],
        "v3_trailing.bin": original+b"x",
        "v3_digest_bit.bin": bytes(digest_bit),
        "v3_padding.bin": bytes(padding),
        "v3_legacy.bin": original.replace(b"cache_v3", b"cache_v1", 1),
        "v3_torn.bin": original[:84] + other[84:],
        "v3_wrong_input.bin": other,
    }
    damaged.update(damage(original, "v3_", [
        ("nobs", 68, n+1), ("nobs_full", 64, n+1), ("nfe", 72, 3), ("drop", 76, 0),
        ("keep_count", 80, 2**31-1), ("kept_negative", 84, -1), ("kept_range", 84, n), ("kept_order", 88, 0)]))
    for name, payload in damaged.items():
        (a.scratch/name).write_bytes(payload)
        fit(name, "read")

    # v3 with the digest recomputed (the forge): only the structural checks can refuse these.
    forged = {}
    if a.forge:
        def forge(src, dst, *args):
            done = subprocess.run([str(a.forge), str(src), str(dst), *map(str, args)], capture_output=True,
                                  text=True, timeout=120)
            assert done.returncode == 0 and "FORGE ok=1" in done.stdout, f"forge {args}: {done.stdout} {done.stderr}"
            forged[Path(dst).name] = " ".join(map(str, args))
        src = a.scratch/"A3.bin"
        forge(src, a.scratch/"F_identity.bin", "identity")
        assert (a.scratch/"F_identity.bin").read_bytes() == original, "the forge's identity is not the writer's bytes"
        fit("F_identity.bin", "read", hit=3)
        for name, args in [("F_range", ("entry", n-2, n)), ("F_negative", ("entry", 0, -1)),
                           ("F_order", ("entry", 0, 5)), ("F_repeated", ("entry", 1, 0)),
                           ("F_nobs_short", ("header", "nobs", n-2)), ("F_nobs_full_keep", ("header", "nobs", n)),
                           ("F_keep_short", ("header", "keep_count", n-2)),
                           ("F_nobs_full", ("header", "nobs_full", n+1)), ("F_nfe", ("header", "nfe", 3)),
                           ("F_flag", ("header", "drop", 0))]:
            forge(src, a.scratch/f"{name}.bin", *args)
            fit(f"{name}.bin", "read")

    # v3 without singleton pruning: a record that keeps every row cannot carry a filter (the forged one would pass
    # v2's rules, then go unused); the fit keeps the singleton.
    os.environ.update(XHDFE_FE_STRUCTURE_CACHE=str(a.scratch/"off_nodrop.bin"), XHDFE_FE_STRUCTURE_MODE="off")
    ref_nodrop = core.HdfeRegressor(num_threads=2, drop_singletons=False)
    captured(lambda: ref_nodrop.fit(y, x, [f1, f2]))

    def fit_nodrop(name, mode, hit=None):
        path = a.scratch/name
        os.environ.update(XHDFE_FE_STRUCTURE_CACHE=str(path), XHDFE_FE_STRUCTURE_MODE=mode)
        previous = path.read_bytes() if path.exists() else None
        m = core.HdfeRegressor(num_threads=2, drop_singletons=False)
        err = captured(lambda: m.fit(y, x, [f1, f2]))
        found = HIT.search(err)
        receipt = int(found.group(1)) if found else None
        assert receipt == hit, f"{name} ({mode}): hit receipt {receipt}, expected {hit}"
        assert m.coef_.tobytes() == ref_nodrop.coef_.tobytes() and \
            m.covariance_.tobytes() == ref_nodrop.covariance_.tobytes(), f"{name}: not the fit without the cache"
        assert np.array_equal(m.sample_index_, np.arange(n)), f"{name}: sample"
        if mode == "read":
            assert path.read_bytes() == previous, f"{name}: the file changed in read mode"
        rows.append(dict(case=name, mode=mode, b=float(m.coef_[0]), hit=receipt, status="PASS"))
        return path.read_bytes()

    nodrop = fit_nodrop("N3.bin", "write")
    assert nodrop[:32] == MAGIC_V3 and len(nodrop) == 116, f"no-pruning record of {len(nodrop)} bytes"
    fit_nodrop("N3.bin", "read", hit=3)
    if a.forge:
        forge(a.scratch/"N3.bin", a.scratch/"F_nodrop_identity.bin", "identity")
        fit_nodrop("F_nodrop_identity.bin", "read", hit=3)
        forge(a.scratch/"N3.bin", a.scratch/"F_nodrop_filter.bin", "prefix", n-1)
        fit_nodrop("F_nodrop_filter.bin", "read")

    # Frequency weights 1 and 2: a forged filter that excludes a row of frequency two (in place of a pruned row of
    # frequency one, so that every count still coheres) is a miss; the fit is the one without the cache.
    fn, worker, firm, fx, fy, fw = frequency_data()
    os.environ.update(XHDFE_FE_STRUCTURE_MODE="off")
    ref_freq = core.HdfeRegressor(num_threads=2)
    captured(lambda: ref_freq.fit(fy, fx, [worker, firm], weights=fw, fweights=True))

    def fit_freq(name, mode, hit=None, same=True):
        path = a.scratch/name
        os.environ.update(XHDFE_FE_STRUCTURE_CACHE=str(path), XHDFE_FE_STRUCTURE_MODE=mode)
        previous = path.read_bytes() if path.exists() else None
        m = core.HdfeRegressor(num_threads=2)
        err = captured(lambda: m.fit(fy, fx, [worker, firm], weights=fw, fweights=True))
        found = HIT.search(err)
        receipt = int(found.group(1)) if found else None
        assert receipt == hit, f"{name} ({mode}): hit receipt {receipt}, expected {hit}"
        equal = (m.coef_.tobytes() == ref_freq.coef_.tobytes() and
                 m.covariance_.tobytes() == ref_freq.covariance_.tobytes() and
                 np.array_equal(m.sample_index_, ref_freq.sample_index_))
        if same:
            assert equal, f"{name}: not the fit without the cache"
        if mode == "read":
            assert path.read_bytes() == previous, f"{name}: the file changed in read mode"
        rows.append(dict(case=name, mode=mode, b=float(m.coef_[0]), hit=receipt, same_as_cold=equal, status="PASS"))
        return path.read_bytes(), m

    pruned = np.setdiff1d(np.arange(fn), ref_freq.sample_index_)
    assert pruned.size == 30 and np.all(fw[pruned] == 1.0), "the frequency data's pruned rows"
    freq, _ = fit_freq("W3.bin", "write")
    fit_freq("W3.bin", "read", hit=3)
    if a.forge:
        kept_two = int(np.flatnonzero(fw == 2.0)[-1])  # an ordinary row of frequency two, retained
        forge(a.scratch/"W3.bin", a.scratch/"F_frequency.bin", "replace", kept_two, int(pruned[0]))
        fit_freq("F_frequency.bin", "read")
        # The record is trusted input (the help says so): a filter that swaps two rows of frequency one passes every
        # check, as a dataset edited by hand would; reported, not judged.
        kept_one = int(np.flatnonzero(fw == 1.0)[-1])
        forge(a.scratch/"W3.bin", a.scratch/"F_frequency_consistent.bin", "replace", kept_one, int(pruned[0]))
        _, m = fit_freq("F_frequency_consistent.bin", "read", hit=3, same=False)
        print(f"INFO a consistent forged filter is read (hit) and changes the sample: "
              f"{not np.array_equal(m.sample_index_, ref_freq.sample_index_)}")

    # v2, a genuine record of the base module.
    if a.base_module:
        def base_write(name, which):
            path = a.scratch/name
            env = {k: val for k, val in os.environ.items() if not k.startswith("XHDFE_")}
            env.update(XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_MOBILITY_MODE="off",
                       XHDFE_FE_STRUCTURE_CACHE=str(path), XHDFE_FE_STRUCTURE_MODE="write")
            done = subprocess.run([sys.executable, "-B", "-I", __file__, "--child-write", str(a.base_module),
                                   str(path), which], env=env, capture_output=True, text=True, timeout=600)
            assert done.returncode == 0 and path.exists(), f"base write {name}: {done.stderr[-400:]}"
            return path.read_bytes()
        original2 = base_write("A2.bin", "f2")
        assert original2[:32] == MAGIC_V2, "the base module did not write v2"
        other2 = base_write("B2.bin", "f3")
        fit("A2.bin", "read", hit=2)
        (a.scratch/"A2_auto.bin").write_bytes(original2)
        assert fit("A2_auto.bin", "auto", hit=2) == original2, "a v2 hit in auto mode rewrote the file"
        (a.scratch/"A2_write.bin").write_bytes(original2)
        rewritten = fit("A2_write.bin", "write")
        assert rewritten == original, "write mode did not replace the v2 record by the v3 record"
        # magic(32), signature(32), dimensions(16), keep count(4), kept indices, then per effect the codes.
        first_dim = 84 + 4*(n-1)
        second_dim = first_dim + 8 + 4*(n-1)
        padding2 = bytearray(original2)
        padding2[31] = 1
        damaged2 = {
            "v2_torn.bin": original2[:second_dim] + other2[second_dim:],
            "v2_truncated.bin": original2[:-40],
            "v2_trailing.bin": original2+b"unexpected",
            "v2_legacy.bin": original2.replace(b"cache_v2", b"cache_v1", 1),
            "v2_padding.bin": bytes(padding2),
            "v2_wrong_input.bin": other2,
        }
        damaged2.update(damage(original2, "v2_", [
            ("nobs", 68, n+1), ("keep_count", 80, 2**31-1),
            ("kept_negative", 84, -1), ("kept_range", 84, n),
            ("kept_order", 88, 0), ("groups", first_dim, n+10),
            ("id_negative", first_dim+8, -1), ("id_range", first_dim+8, 2**31-1),
            ("id_changed", first_dim+8, 1)]))
        for name, payload in damaged2.items():
            (a.scratch/name).write_bytes(payload)
            fit(name, "read")

        # The base module before a v3 record: a miss (its scan runs, its hit's filter does not), the fit of the base
        # without the cache; read leaves the file, auto rewrites it as v2. Its own v2 record: a hit.
        def base_fit(name, mode):
            path = a.scratch/name
            env = {k: val for k, val in os.environ.items() if not k.startswith("XHDFE_")}
            env.update(XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_MOBILITY_MODE="off", XHDFE_PROFILE_CPU="1",
                       XHDFE_FE_STRUCTURE_CACHE=str(path), XHDFE_FE_STRUCTURE_MODE=mode)
            before = path.read_bytes() if path.exists() else None
            done = subprocess.run([sys.executable, "-B", "-I", __file__, "--child-fit", str(a.base_module)],
                                  env=env, capture_output=True, text=True, timeout=600)
            lines = [l[10:] for l in done.stdout.splitlines() if l.startswith("CHILD_FIT ")]
            assert done.returncode == 0 and lines, f"base fit {name}: {done.stderr[-400:]}"
            out = json.loads(lines[0])
            out.update(scan="cpu_profile label=singleton_scan " in done.stderr,
                       filter_cache="cpu_profile label=singleton_filter_cache " in done.stderr,
                       unchanged=before is not None and path.exists() and path.read_bytes() == before,
                       magic=path.read_bytes()[:32] if path.exists() else None)
            return out
        base_off = base_fit("base_off.bin", "off")
        for name, mode in (("M_v3_read.bin", "read"), ("M_v3_auto.bin", "auto")):
            (a.scratch/name).write_bytes(original)
            r = base_fit(name, mode)
            same = r["b"] == base_off["b"] and r["V"] == base_off["V"] and r["sample"] == base_off["sample"]
            assert r["scan"] and not r["filter_cache"], f"{name}: the base module did not miss the v3 record"
            assert same, f"{name}: the base module's fit is not its fit without the cache"
            if mode == "read":
                assert r["unchanged"], f"{name}: the base module changed the v3 record in read mode"
            else:
                assert r["magic"] == MAGIC_V2, f"{name}: the base module in auto mode did not rewrite the record as v2"
            rows.append(dict(case=name, mode=mode, module="base", hit=None, same_as_off=same, status="PASS"))
        (a.scratch/"M_v2_read.bin").write_bytes(original2)
        r = base_fit("M_v2_read.bin", "read")
        assert r["filter_cache"] and not r["scan"] and r["unchanged"], "the base module did not hit its own v2 record"
        rows.append(dict(case="M_v2_read.bin", mode="read", module="base", hit=2, status="PASS"))

    # A write that cannot open its file, and a publication interrupted before the rename: the previous entry stays
    # byte for byte, no temporary file is left, and the fit is the cold one.
    def temporaries():
        return sorted(str(t) for t in a.scratch.rglob(".xhdfe-cache-*.tmp"))
    missing = a.scratch/"no_such_folder"/"X.bin"
    fit("no_such_folder/X.bin", "write")
    assert not missing.parent.exists(), "the impossible write created its folder"
    previous_entries = [("C_other.bin", other)]
    if a.base_module:
        previous_entries.append(("C_v2.bin", original2))
    for stage in ("write", "commit"):
        os.environ["XHDFE_TEST_FE_CACHE_WRITE_FAILURE"] = stage
        try:
            for name, payload in previous_entries:
                (a.scratch/name).write_bytes(payload)
                after = fit(name, "write")
                assert after == payload, f"{name}: an interrupted publication ({stage}) changed the entry"
                assert not temporaries(), f"temporary files left: {temporaries()}"
        finally:
            os.environ.pop("XHDFE_TEST_FE_CACHE_WRITE_FAILURE", None)
    assert not temporaries(), f"temporary files left: {temporaries()}"

    summary = dict(rows=rows, forged=forged, v3_size=len(original), v2_size=len(original2) if a.base_module else None)
    (a.scratch/"results.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(f"PASS: FE cache identity, payload, range, legacy and sample checks; independent QR; v3 {len(damaged)} "
          f"plain and {sum(1 for f in forged if 'identity' not in f and 'consistent' not in f)} forged negatives "
          f"(and {sum(1 for f in forged if 'identity' in f)} forged identities read, "
          f"{sum(1 for f in forged if 'consistent' in f)} consistent forged filter read), v2 "
          f"{len(damaged2) if a.base_module else 'not run'} negatives; {len(rows)} fits")
    return 0


if __name__ == "__main__":
    sys.exit(main())

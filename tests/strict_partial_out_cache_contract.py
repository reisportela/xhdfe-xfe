#!/usr/bin/env python3
"""Package D (D4, 14dec2026): strict-residual and the absorption cache (offline; synthetic data).

Before package D, a partial_out() in strict-residual refused by the absolute check (the largest absolute group mean
above the tolerance) still wrote its transform to the absorption cache, and the next call read it back without that
check and returned estimates: shown on the ring of tests/schwarz_request_contract.py with the response scaled by
2^26, explicit MLSMR and tol=1e-8 (first call refused at 9.778887e-08, second accepted from the cache). Since then
a hit restores the identification the check reads (the internal code, else the record's LSMR or MLSMR state) and
must pass it, partial_out() writes only an accepted transform, and the key of a strict-residual fit carries a word
of its own, so that no record of an earlier version is read. Calls in fresh processes on one cache file, absent
before the first:

  scaled ring (x 2^26), partial_out() and fit(): both calls refused by the absolute check, no record left;
  the ring unscaled, partial_out() and fit(): the first call writes, the second hits and gives the same digest, and
  (round 10) partial_out()'s hit reports the strict maximum the first call measured, not -1 (not computed).

Round 10: the refusal of an invalid hit is exercised on the read side too, with records whose key and digest are
valid (tests/strict_cache_record_forge.cpp rewrites a record the call itself wrote, with the regressor's own reader
and writer): on the ring scaled by 2^20, where MLSMR passes the absolute check and writes, the stored identification
is set to code 6 (MLSMR), code 5 (LSMR), code 2 with the MLSMR state 128 or code 1 with the LSMR state 64, for
partial_out() and fit() with explicit MLSMR, and to a refined v5 record (code 6 with the CPU-refinement flag) for the
automatic strict fit, whose records are v5; then 5e-8 is added to the stored y~ on the eight rows of the first level
of the first effect (absolute group mean above 1e-8, relative change near 1e-15). Each forged record is read twice:
without the offset it must be a hit with the writer's digest (the record is valid), with it a miss and the writer's
digest (the absolute check refused the hit, and the call estimated afresh).

    python3 -B tests/strict_partial_out_cache_contract.py --fixture BIN --forge FORGE [--workdir DIR]

BIN is tests/strict_partial_out_cache_fixture.cpp and FORGE tests/strict_cache_record_forge.cpp, both built against
the library under test (see those files). Exit 0 PASS, 1 FAIL. --workdir keeps the files; without it a temporary
folder is used.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

OFFSET = 5e-8
VARIANTS = (("code6", 6, 0, 0), ("code5", 5, 0, 0), ("state128", 2, 128, 0), ("state64", 1, 64, 0))


def write_ring(path, scale):
    rng = np.random.default_rng(20261214)
    g = np.repeat(np.arange(32), 8)
    j = np.tile(np.arange(8), 32)
    f1 = g.astype(np.int32)
    f2 = np.where(j % 2 == 0, g, (g + 1) % 32).astype(np.int32)
    x = rng.normal(size=(g.size, 2))
    y = (x.sum(axis=1) + rng.normal(size=32)[f1] + rng.normal(size=32)[f2] + rng.normal(size=g.size)) * scale
    with path.open("xb") as handle:
        np.array([g.size, x.shape[1]], dtype="<i4").tofile(handle)
        y.astype("<f8").tofile(handle)
        np.asfortranarray(x).T.astype("<f8").tofile(handle)
        f1.astype("<i4").tofile(handle)
        f2.astype("<i4").tofile(handle)


def call(fixture, data, cache, kind, method="mlsmr"):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_MOBILITY_MODE="off", XHDFE_FE_STRUCTURE_MODE="off",
               XHDFE_AUTO_TEAM_COORDINATION="0", OMP_WAIT_POLICY="passive",
               XHDFE_ABSORPTION_CACHE=str(cache), XHDFE_ABSORPTION_CACHE_MODE="auto")
    done = subprocess.run([str(fixture), str(data), kind, method, "100000"], env=env, capture_output=True,
                          text=True, timeout=600)
    line = next((l for l in done.stdout.splitlines() if l.startswith("D4_STRICT ")), "")
    fields = dict(re.findall(r"(\w+)=(\"[^\"]*\"|\S+)", line))
    fields["record_after"] = cache.exists()
    return fields


def forge(tool, source, target, code, state, refined, offset):
    done = subprocess.run([str(tool), str(source), str(target), "2", str(code), str(state), str(refined), "0", "8",
                           repr(offset)], capture_output=True, text=True, timeout=120)
    line = next((l for l in done.stdout.splitlines() if l.startswith("FORGE ")), done.stderr.strip()[-300:])
    return dict(re.findall(r"(\w+)=(\S+)", line)) if line.startswith("FORGE ") else {"error": line}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--forge", required=True)
    ap.add_argument("--workdir")
    a = ap.parse_args()
    fixture, tool = Path(a.fixture).resolve(), Path(a.forge).resolve()
    failures = []
    with tempfile.TemporaryDirectory(prefix="xhdfe_strict_cache_") as tmp:
        root = Path(a.workdir or tmp)
        root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="run_", dir=root))  # new for every run: no cache of an earlier run
        data = {"scaled": work / "ring_scaled.bin", "plain": work / "ring_plain.bin", "mid": work / "ring_mid.bin"}
        write_ring(data["scaled"], 2.0 ** 26)
        write_ring(data["plain"], 1.0)
        write_ring(data["mid"], 2.0 ** 20)
        for design in ("scaled", "plain"):
            for kind in ("partial", "fit"):
                cache = work / f"{design}_{kind}.cache"
                first, second = (call(fixture, data[design], cache, kind) for _ in range(2))
                print(f"{design} {kind}: first {first}\n{design} {kind}: second {second}", flush=True)
                if design == "scaled":
                    for name, r in (("first", first), ("second", second)):
                        if r.get("outcome") != "refused" or r.get("hit") != "0" or r.get("record_after") or \
                                "strict-residual max absolute group mean" not in r.get("error", ""):
                            failures.append(f"scaled {kind}, {name} call: want a refusal by the absolute check, "
                                            f"no hit and no record, got {r}")
                else:
                    if first.get("outcome") != "estimates" or first.get("hit") != "0" or not first.get("record_after"):
                        failures.append(f"plain {kind}, first call: want estimates and a record, got {first}")
                    if second.get("outcome") != "estimates" or second.get("hit") != "1" or \
                            second.get("digest") != first.get("digest"):
                        failures.append(f"plain {kind}, second call: want a hit with the first digest, got {second}")
                    if kind == "partial":
                        measured = float(first.get("strict_max", "nan"))
                        if not (0.0 <= measured <= 1e-8) or second.get("strict_max") != first.get("strict_max"):
                            failures.append(f"plain partial: the hit must report the strict maximum of the first "
                                            f"call ({first.get('strict_max')}), got {second.get('strict_max')}")
        # Forged records (round 10).
        cases = [(kind, "mlsmr", name, code, state, refined) for kind in ("partial", "fit")
                 for name, code, state, refined in VARIANTS]
        cases.append(("fit", "auto", "refined_v5", 6, 0, 1))
        writers = {}
        for kind, method, name, code, state, refined in cases:
            if (kind, method) not in writers:
                source = work / f"mid_{kind}_{method}.cache"
                writer = call(fixture, data["mid"], source, kind, method)
                print(f"mid {kind} {method}: writer {writer}", flush=True)
                if writer.get("outcome") != "estimates" or writer.get("hit") != "0" or not writer.get("record_after"):
                    failures.append(f"mid {kind} {method}: want estimates and a record, got {writer}")
                writers[kind, method] = (source, writer)
            source, writer = writers[kind, method]
            if not source.exists():
                continue
            for offset in (0.0, OFFSET):
                target = work / f"forged_{kind}_{method}_{name}_{'offset' if offset else 'exact'}.cache"
                made = forge(tool, source, target, code, state, refined, offset)
                read = call(fixture, data["mid"], target, kind, method) if made.get("ok") == "1" else {}
                print(f"forged {kind} {method} {name} offset={offset}: forge {made} read {read}", flush=True)
                want_v5 = "1" if (kind, method) == ("fit", "auto") else "0"
                if made.get("ok") != "1" or made.get("v5") != want_v5:
                    failures.append(f"forged {kind} {method} {name}: the forge failed or the record's generation is "
                                    f"not the expected one (v5={want_v5}): {made}")
                    continue
                want_hit = "0" if offset else "1"
                if read.get("outcome") != "estimates" or read.get("hit") != want_hit or \
                        read.get("digest") != writer.get("digest"):
                    failures.append(f"forged {kind} {method} {name} offset={offset}: want "
                                    f"{'a refused hit (miss)' if offset else 'a hit'} with the writer's digest "
                                    f"{writer.get('digest')}, got {read}")
        if not a.workdir:
            shutil.rmtree(work, ignore_errors=True)
    for f in failures:
        print("FAIL " + f)
    print("STRICT_PARTIAL_OUT_CACHE_CONTRACT " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

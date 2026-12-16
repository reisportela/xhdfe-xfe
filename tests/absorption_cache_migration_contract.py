#!/usr/bin/env python3
"""Exercise both absorption-cache generations through fit, partial_out and mobility.

Package E (E4, 15dec2026): the fixture's generator computed 0.81*x + cos(...) with a fused multiply-add in the
current executables and with a separate product and sum in the legacy one, so the two generations generated
different y (up to 1.78e-15 in about a thousand rows) and their records no longer met (68 failures, an error of the
instrument, round 11 of the review). The generator now rounds the product as the legacy did, prints a fingerprint
of its inputs, and every current run must print the fingerprint of the legacy inputs (INPUTS, below) before a read
is classified. A miss is compared with a fresh estimation of the reader, never with the writer of the other
generation; a hit returns the writer's transform.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess


SAFE = {"weighted4": "ordinary", "weighted3_iv": "ordinary", "strict": "ordinary",
        "partial_weighted": "partial"}
# The fingerprints of the legacy fixture's inputs per family (tests/absorption_cache_migration_fixture.cpp, which
# prints them): established on 15dec2026 by the cross-generation hits of the safe families, which require the keys,
# and so the inputs, to be equal.
INPUTS = {"weighted4": "bf5dbd058c5423e8", "weighted3_iv": "a855a8343a03128d", "strict": "38b93472ff1594de",
          "partial_weighted": "700298527ae8dd0b", "shared": "38b93472ff1594de"}


def contract(args):
    out = args.out.resolve()
    out.mkdir()
    binary = {"v5": args.legacy.resolve(strict=True), "G": args.current.resolve(strict=True)}
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))
           and k not in ("LD_PRELOAD", "LD_LIBRARY_PATH")}
    env.update(XHDFE_GPU_BACKEND="cpu", OMP_WAIT_POLICY="passive", TMPDIR=str(out))
    rows = []
    failures = []

    def check(good, message):
        if not good:
            failures.append(message)
            print("FAIL", message, flush=True)

    def run(folder, label, arm, family, op, mode, path, e1, warm, indirect=False):
        local = dict(env, XHDFE_SAVEFE_ACCURATE_PROJECTION=str(e1))
        if warm:
            local.update(XHDFE_FE_STRUCTURE_MODE="auto", XHDFE_FE_STRUCTURE_CACHE=str(folder / "structure"))
        else:
            local["XHDFE_FE_STRUCTURE_MODE"] = "off"
        if indirect:
            profile = str(path).removesuffix(".absorption_cache")
            assert profile != str(path)
            local.update(XHDFE_MOBILITY_MODE="read", XHDFE_MOBILITY_PROFILE=profile)
        else:
            local.update(XHDFE_MOBILITY_MODE="off", XHDFE_ABSORPTION_CACHE_MODE=mode,
                         XHDFE_ABSORPTION_CACHE=str(path))
        with args.lock.open("rb") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            proc = subprocess.run([str(binary[arm]), family, op], cwd=folder, env=local,
                                  capture_output=True, text=True, timeout=420)
        if proc.returncode:
            raise RuntimeError(f"{folder.name}/{label} exit {proc.returncode}: {proc.stderr}")
        words = proc.stdout.strip().split()
        assert words[0] == "CACHE_MIGRATION" and words[1] == "ok=1", proc.stdout
        record = dict(word.split("=", 1) for word in words[2:])
        rows.append(dict(cell=folder.name, label=label, module=arm, call=op, mode=mode,
                         implicit=indirect, **record))
        if arm == "G":
            # The legacy inputs first: a read between different inputs classifies nothing.
            check(record.get("inputs") == INPUTS.get(family),
                  f"{folder.name}/{label}: inputs {record.get('inputs')} are not the legacy inputs {INPUTS.get(family)}")
        return record

    def same(a, b):
        return (a["hash"], a["iterations"]) == (b["hash"], b["iterations"])

    def partial_capture(family, dimensions, alpha_blocks):
        folder = out / f"partial_capture_{family}"
        folder.mkdir()
        path = folder / "capture.cache"
        args = (family, "partial_capture")
        w = run(folder, "old_writer", "v5", *args, "write", path, 1, False)
        r = run(folder, "old_reader", "v5", *args, "read", path, 1, False)
        g = run(folder, "current_reader", "G", *args, "read", path, 1, False)
        check(w["alpha_y"] == w["alpha_X"] == alpha_blocks and w["ids"] == w["masses"] == dimensions,
              f"{family}: native partial capture emits the expected buffers")
        check(r["hit"] == "1" and r["alpha_y"] == r["alpha_X"] == r["ids"] == r["masses"] == "0",
              f"{family}: the legacy hit demonstrably loses the native capture buffers")
        matches = all(g[k] == w[k] for k in ("alpha_y", "alpha_X", "ids", "masses"))
        # Package E (E4): a miss is the reader's own estimation, compared with a fresh one of the reader.
        fresh = run(folder, "current_fresh", "G", *args, "off", path, 1, False)
        check(g["hit"] == "0" and same(g, fresh) and matches,
              f"{family}: the current reader recomputes the complete native capture")
        absent = folder / "unwritten.cache"
        w_new = run(folder, "current_writer", "G", *args, "write", absent, 1, False)
        check(same(w_new, fresh) and not absent.exists(), "a capture-only partial transform writes no incomplete file")

    partial_capture("shared", "3", "3")
    partial_capture("partial_weighted", "2", "0")
    configurations = () if args.only_partial_capture else (0, 1)
    for e1 in configurations:
        for warm in (False, True):
            for family, verb in SAFE.items():
                folder = out / f"{family}_{e1}_{int(warm)}"
                folder.mkdir()
                for writer, reader in (("v5", "G"), ("G", "v5")):
                    path = folder / f"{writer}.profile.absorption_cache"
                    w = run(folder, f"{writer}_write", writer, family, verb, "write", path, e1, warm)
                    magic = path.read_bytes()[:32].rstrip(b"\0")
                    check(magic == b"xhdfe_absorption_cache_v5", f"{folder.name} {writer} kept safe v5")
                    if family == "strict":
                        # Package D (D4, 14dec2026): the key of a strict-residual fit with its absolute
                        # check carries a word of its own, so a record of another generation is a miss (it
                        # is rebuilt once) and the fit is the writer's; each generation hits its own record.
                        own = run(folder, f"{writer}_read_own", writer, family, verb, "read", path, e1, warm)
                        check(own["hit"] == "1" and same(own, w), f"{folder.name} {writer} reads its own")
                    # Package E (E4): a miss (strict) is compared with a fresh estimation of the reader.
                    expected = w
                    if family == "strict":
                        expected = run(folder, f"{reader}_fresh", reader, family, verb, "off", path, e1, warm)
                    for indirect in (False, True):
                        r = run(folder, f"{reader}_read_{writer}", reader, family, verb, "read",
                                path, e1, warm, indirect)
                        check(r["hit"] == ("0" if family == "strict" else "1") and same(r, expected),
                              f"{folder.name} {writer} to {reader}, implicit={indirect}")
                if warm:
                    check((folder / "structure").is_file(), f"{folder.name}: structure cache written")

            folder = out / f"general_{e1}_{int(warm)}"
            folder.mkdir()
            # Explicit GS, canonical labels, no constant and both retry
            # options disabled allow exact comparison of fit and partial keys.
            family = "shared"
            for writer, other in (("v5", "G"), ("G", "v5")):
                for verb in ("capture", "ordinary", "partial"):
                    path = folder / f"{writer}_{verb}.profile.absorption_cache"
                    w = run(folder, f"{writer}_{verb}_write", writer, family, verb, "write", path, e1, warm)
                    header = path.read_bytes()[:64]
                    check(header.rstrip(b"\0").startswith(f"xhdfe_absorption_cache_v{5 if writer == 'v5' else 6}".encode()),
                          f"{folder.name} {writer} {verb} format")
                    own = run(folder, f"{writer}_{verb}_read", writer, family, verb, "read", path, e1, warm)
                    # Reproducing the original reader's saved-effect mismatch
                    # is not the positive control for the G reader.
                    check(own["hit"] == "1" and (writer == "v5" and verb == "capture" or same(own, w)),
                          f"{folder.name} {writer} {verb}: same-signature positive control")
                    for target in ("capture", "ordinary", "partial"):
                        for indirect in (False, True):
                            read = run(folder, f"{other}_{target}_read_{writer}_{verb}",
                                       other, family, target, "read", path, e1, warm, indirect)
                            fresh = run(folder, f"{other}_{target}_fresh",
                                        other, family, target, "off", path, e1, warm)
                            check(read["hit"] == "0" and same(read, fresh),
                                  f"{folder.name} {writer}/{verb} to {other}/{target}, implicit={indirect}")
            for indirect in (False, True):
                path = folder / "G_capture.profile.absorption_cache"
                for target in ("ordinary", "partial", "partial_capture"):
                    r = run(folder, f"G_{target}_with_capture", "G", family, target, "read",
                            path, e1, warm, indirect)
                    check(r["hit"] == "0", f"{folder.name} {target}: reject a capture entry")
            for direction in ("v5", "G"):
                files = {verb: (folder / f"{direction}_{verb}.profile.absorption_cache").read_bytes()[32:64]
                         for verb in ("capture", "ordinary", "partial")}
                if direction == "v5":
                    check(files["capture"] == files["ordinary"],
                          f"{folder.name}: constructive v5 capture alias")
                else:
                    check(files["capture"] != files["ordinary"] and files["capture"] != files["partial"],
                          f"{folder.name}: v6 separates both non-capture readers")
    (out / "summary.json").write_text(json.dumps(dict(rows=rows, failures=failures), indent=2) + "\n")
    print(f"CACHE_MIGRATION_{'FAIL' if failures else 'PASS'} {len(rows)} fits, {len(failures)} failures")
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "current", "out", "lock"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--only-partial-capture", action="store_true")
    raise SystemExit(contract(parser.parse_args()))

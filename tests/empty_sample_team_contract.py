#!/usr/bin/env python3
"""Package G (G0, 15dec2026): every row pruned by the singleton scan, at explicit teams of 2, 8 and 24 threads
(offline; synthetic data).

partial_out() crashed (SIGSEGV) when the singleton scan pruned every row and the explicit team had two or more
threads: the absorbed degrees of freedom built each effect's lookup on the team (build_lookup_compact_team), which
read the first identifier of an empty effect; xfepout, which calls partial_out(), ended the Stata session. Since
package G an empty effect takes the serial branch, as at one thread. fit() refused the empty sample before that step
("no observations remain for estimation") and still does.

The fixture (tests/empty_sample_team_fixture.cpp, built against the library under test) makes one call in a fresh
process. For each design (one, allpruned, cascade: the fixture's header), each consumer (fit(), partial_out()) and
each configuration (the seven absorption methods; analytic and frequency weights; a cluster; the fast and strict
tolerance modes; a heterogeneous slope with and without its effect's intercept; the certificate's team switched off,
XHDFE_CERTIFICATE_TEAM=0), the calls at 2, 8 and 24 threads must end as the call at one thread does, field by field:
partial_out() with estimates on zero rows (nobs 0, converged), fit() refused with the same message; partial_out()
with an explicit Schwarz refuses at one thread already (one effect: an unsupported combination; two or three: "did
not converge" on zero rows, recorded as it is) and must refuse the same way on the teams. The automatic
method's declared choice is not compared: with three effects it is Jacobi from a team of six threads, for any sample
(choose_method_used), and the explicit methods are compared as any other field. Then the
structure cache: partial_out() at one thread writes the record of the total pruning (header nobs 0, keep_count 0);
partial_out() and fit() at 2, 8 and 24 threads read it, in read and in auto mode: the hit's receipt
(cpu_profile label=fe_cache_hit format=3), the outcome of the same call without the cache, the file unchanged.

The slopes and the certificate's switch take the certificate's general path, whose sums over no row read the first
chunk of an empty vector: partial_out() crashed there at any team, one thread included (package G, G0, the second
site of the family; R's xhdfe_demean with fe[x] reached it).

--negative-control: the fixture is built against a library before package G (main's). The contract must then fail,
and only through crashes of partial_out(): every call at two or more threads whose one-thread call gives estimates
(the explicit Schwarz with one effect is refused before the degrees of freedom, and does not reach the fault), and
every call of the slope and certificate configurations, one thread included; the run exits 0 when that holds.

    python3 -B tests/empty_sample_team_contract.py --fixture FIXTURE [--workdir DIR] [--negative-control]
        [--threads 2,8,24]

Exit 0 PASS, 1 FAIL. --workdir keeps the files; without it a temporary folder is used.
"""
import argparse
import json
import os
import re
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

DESIGNS = {"one": 12, "allpruned": 12, "cascade": 40}  # rows before the scan
METHODS = ("auto", "gs", "sgs", "jacobi", "schwarz", "lsmr", "mlsmr")
# (method, weights, cluster, tolerance mode, slope 0|1|2, environment): the last three reach the certificate's
# general path (GENERAL_PATH)
CONFIGS = ([(m, "none", 0, "reghdfe-comparable", 0, "") for m in METHODS] +
           [("auto", "aw", 0, "reghdfe-comparable", 0, ""), ("auto", "fw", 0, "reghdfe-comparable", 0, ""),
            ("auto", "none", 1, "reghdfe-comparable", 0, ""), ("auto", "none", 0, "xhdfe-fast", 0, ""),
            ("auto", "none", 0, "strict-residual", 0, ""),
            ("auto", "none", 0, "reghdfe-comparable", 1, ""), ("auto", "none", 0, "reghdfe-comparable", 2, ""),
            ("auto", "none", 0, "reghdfe-comparable", 0, "XHDFE_CERTIFICATE_TEAM=0")])
GENERAL_PATH = {c for c in CONFIGS if c[4] or c[5]}
HIT = re.compile(r"cpu_profile label=fe_cache_hit format=(\d+)")
MAGIC = b"xhdfe_fe_structure_cache_v3".ljust(32, b"\0")
REFUSAL = "no observations remain for estimation"


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # the base's crashes leave no core file


def run(fixture, consumer, threads, config, design, cache=None):
    method, weights, cluster, tol, slope, extra = config
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_"))}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_MOBILITY_MODE="off", XHDFE_ABSORPTION_CACHE_MODE="off",
               XHDFE_AUTO_TEAM_COORDINATION="0", XHDFE_PROFILE_CPU="1", OMP_WAIT_POLICY="passive")
    if extra:
        env.update([extra.split("=", 1)])
    if cache is None:
        env["XHDFE_FE_STRUCTURE_MODE"] = "off"
    else:
        env.update(XHDFE_FE_STRUCTURE_CACHE=str(cache[0]), XHDFE_FE_STRUCTURE_MODE=cache[1])
    done = subprocess.run([str(fixture), consumer, str(threads), method, weights, str(cluster), tol, design,
                           str(slope)],
                          env=env, capture_output=True, text=True, timeout=600, preexec_fn=no_core)
    rows = [json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    if not rows:
        return dict(crash=done.returncode, stderr=done.stderr[-300:])
    row = rows[0]
    found = HIT.search(done.stderr)
    row["receipt"] = int(found.group(1)) if found else None
    return row


def header(path):
    data = path.read_bytes() if path.exists() else b""
    if len(data) < 84 or data[:32] != MAGIC:
        return None
    nobs_full, nobs, nfe, drop, keep_count = struct.unpack("<5i", data[64:84])
    return dict(nobs_full=nobs_full, nobs=nobs, nfe=nfe, drop=drop, keep_count=keep_count, size=len(data))


def outcome(row, automatic=False):
    """The fields compared; without the declared method when the choice is automatic (it depends on the team)."""
    return {k: v for k, v in row.items() if k != "receipt" and not (automatic and k == "method")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--workdir")
    ap.add_argument("--negative-control", action="store_true")
    ap.add_argument("--threads", default="2,8,24")
    a = ap.parse_args()
    fixture = Path(a.fixture).resolve()
    teams = [int(t) for t in a.threads.split(",")]
    failures, crashes, partial_team_runs, crashed_estimates = [], [], 0, 0
    general_runs, general_crashes = 0, 0  # negative control: the general path's calls, one thread included
    with tempfile.TemporaryDirectory(prefix="xhdfe_empty_team_") as tmp:
        root = Path(a.workdir or tmp)
        root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="run_", dir=root))  # new for every run
        report = {}

        def check(label, got, ref, consumer, threads, automatic, general=False):
            nonlocal partial_team_runs, crashed_estimates
            counted = consumer == "partial" and threads > 1 and ref.get("status") == "estimates"
            partial_team_runs += int(counted)
            if "crash" in got:
                crashed_estimates += int(counted)
                crashes.append((label, consumer, threads, general))
                failures.append(f"{label}: crash (exit {got['crash']}): {got.get('stderr', '')[-160:]}")
                return False
            if outcome(got, automatic) != outcome(ref, automatic):
                failures.append(f"{label}: {outcome(got)} against one thread {outcome(ref)}")
                return False
            return True

        for design in DESIGNS:
            for consumer in ("partial", "fit"):
                for config in CONFIGS:
                    tag = f"{design}/{consumer}/{'/'.join(map(str, config))}"
                    ref = run(fixture, consumer, 1, config, design)
                    if consumer == "partial" and config in GENERAL_PATH:
                        general_runs += 1 + len(teams)
                    if "crash" in ref:
                        crashes.append((f"{tag} at one thread", consumer, 1, config in GENERAL_PATH))
                        general_crashes += int(consumer == "partial" and config in GENERAL_PATH)
                    ok_ref = "crash" not in ref and (
                        (consumer == "partial" and ref.get("status") == "estimates" and ref.get("nobs") == 0 and
                         ref.get("converged") is True) or
                        (consumer == "partial" and config[0] == "schwarz" and ref.get("status") == "refused") or
                        (consumer == "fit" and ref.get("status") == "refused" and REFUSAL in ref.get("error", "")))
                    if not ok_ref:
                        failures.append(f"{tag} at one thread: {ref}")
                    same = []
                    for t in teams:
                        got = run(fixture, consumer, t, config, design)
                        general_crashes += int("crash" in got and consumer == "partial" and config in GENERAL_PATH)
                        same.append(check(f"{tag} at {t} threads", got, ref, consumer, t, config[0] == "auto",
                                          config in GENERAL_PATH))
                    report[tag] = dict(one_thread=ref, teams_same=same)
                    print(f"{tag}: one thread {ref.get('status', 'crash')} nobs {ref.get('nobs')}; "
                          f"teams {','.join(map(str, teams))} same {''.join('1' if s else '0' for s in same)}",
                          flush=True)
            # The structure cache: the record of the total pruning, written at one thread, read on the teams.
            config = CONFIGS[0]
            source = work / f"{design}.fes"
            cold = run(fixture, "partial", 1, config, design, (source, "auto"))
            head = header(source)
            ok_cold = ("crash" not in cold and cold.get("status") == "estimates" and cold.get("nobs") == 0 and
                       head is not None and head["nobs"] == 0 and head["keep_count"] == 0 and
                       head["nobs_full"] == DESIGNS[design] and cold.get("receipt") is None)
            report[f"{design}/cache/cold"] = dict(row=cold, header=head, ok=ok_cold)
            print(f"{design}/cache: the cold partial_out() at one thread writes {head}: {'PASS' if ok_cold else 'FAIL'}",
                  flush=True)
            if not ok_cold:
                failures.append(f"{design}/cache cold: {cold}, header {head}")
                continue
            for consumer in ("partial", "fit"):
                ref = run(fixture, consumer, 1, config, design)
                for t in teams:
                    for mode in ("read", "auto"):
                        path = work / f"{design}_{consumer}_{t}_{mode}.fes"
                        shutil.copyfile(source, path)
                        before = path.read_bytes()
                        got = run(fixture, consumer, t, config, design, (path, mode))
                        label = f"{design}/cache/{consumer} at {t} threads ({mode})"
                        ok = check(label, got, ref, consumer, t, config[0] == "auto")
                        if ok and (got.get("receipt") != 3 or path.read_bytes() != before):
                            failures.append(f"{label}: receipt {got.get('receipt')}, file unchanged "
                                            f"{path.read_bytes() == before}")
                            ok = False
                        report[label] = dict(row=got, ok=ok)
                        print(f"{label}: receipt {got.get('receipt')} {'PASS' if ok else 'FAIL'}", flush=True)
        (work / "empty_sample_team_contract.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    for f in failures:
        print("FAIL " + f)
    if a.negative_control:
        # every crash is partial_out()'s, at two or more threads, or at one thread on the general path
        only_partial_teams = all(c == "partial" and (t > 1 or g) for _, c, t, g in crashes)
        holds = bool(failures) and len(crashes) == len(failures) and only_partial_teams and \
            crashed_estimates == partial_team_runs and general_crashes == general_runs
        print(f"negative control: {len(failures)} failures, {len(crashes)} crashes, all of partial_out() at two or "
              f"more threads or on the general path {int(only_partial_teams)}; of the {partial_team_runs} team calls "
              f"whose one-thread call gives estimates, {crashed_estimates} crashed; of the {general_runs} calls on "
              f"the general path, {general_crashes} crashed")
        print("EMPTY_SAMPLE_TEAM_CONTRACT NEGATIVE_CONTROL " + ("PASS" if holds else "FAIL"))
        return 0 if holds else 1
    print("EMPTY_SAMPLE_TEAM_CONTRACT " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

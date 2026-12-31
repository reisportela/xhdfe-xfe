"""Stata/MP CPU input contract. Supply --output /absolute/checkout/build/NEW.

The caller controls scheduling. Run once in a new directory. No timeout,
thread overrides, external data or observation-level results.
"""

import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "stata"
DO = Path(__file__).with_suffix(".do")
FILES = ("xhdfe.ado", "_xhdfe_optsettings.ado", "xhdfe_estat.ado", "xhdfegpu.ado", "xhdfe.plugin")
# Selected rows, singletons, FE columns, borrowed dimension (zero-based).
CASES = {
    "ssor": (262144, 0, 3, 0), "external": (262144, 0, 3, None),
    "iv": (270336, 8192, 3, 1),
    "four": (114688, 7168, 4, 2), "savefe": (114688, 7168, 2, 1),
    "slope": (114688, 7168, 2, 0), "zero": (114688, 7168, 1, 0),
    "double": (114688, 57344, 2, None),
    "group": (24000, 0, 1, None), "individual": (24000, 0, 2, None),
    "shuffle": (786432, 0, 1, 0), "windows": (6291456, 2097153, 1, 0),
}
# The three counts are direct subtractions, rank tables and declined columns.
CODES = {"ssor": (3, 0, 0), "external": (3, 0, 0), "iv": (1, 1, 1),
         "four": (3, 1, 0), "savefe": (1, 1, 0), "double": (2, 0, 0)}
MARKERS = set("""
    select_observations_mode input_digest read_parallel_mode read_fused_threads wide_id_read
    fe_read_facts fe_read_facts_indexers fe_read_facts_verify
    cluster_view cluster_view_filter cluster_view_ols cluster_view_final cluster_view_recourse
    cluster_view_dof cluster_view_nested cluster_view_constant
    singleton_count_route singleton_waves_team singleton_wave singleton_wave_team singleton_wave_summary
    retained_fe_codes filter_runs writeback_work writeback_gaps ssor final
""".split())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hashes():
    return {path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (DO, Path(__file__), *(PACKAGE / name for name in FILES))}


def parse(stderr, receipt):
    calls = []
    for line in stderr.splitlines():
        if line.startswith("plugin_profile label=select_observations "):
            calls.append(defaultdict(list))
            print(f"call={len(calls)}", file=receipt)
        if not line.startswith(("plugin_profile label=", "cpu_profile label=", "xhdfe reduced_pcg event=")):
            continue
        fields = dict(re.findall(r"\b(\w+)=([^\s]+)", line))
        name = fields.get("event", fields.get("label"))
        if name not in MARKERS:
            continue
        require(calls, f"{name} before the first selection")
        calls[-1][name].append(fields)
        # Compare the aggregate input digest in memory only. Retain counts,
        # routing decisions and team diagnostics, excluding variable positions.
        summary = [f"{k}={v}" for k, v in fields.items()
                   if k not in ("var", "value", "label", "event") and
                   (v.isdigit() or k in ("path", "what", "status", "reason", "fallback", "route", "mode", "action"))]
        print(name, *summary, file=receipt)
    return calls


def check_call(call, tag, arm, stage):
    label = f"{tag}/{arm}/{stage}"
    enabled = arm != "off"
    team = 48 if tag == "shuffle" else 24
    rows, dropped, dims, view = CASES[tag]
    if stage != "main":
        rows, dropped = rows - dropped, 0

    def expect(name, **fields):
        require(len(call[name]) == 1, f"{label} expected one {name}, saw {len(call[name])}")
        row = call[name][0]
        for key, value in fields.items():
            require(row.get(key) == str(value), f"{label} {name} {key} expected {value}, got {row.get(key)}")
        return row

    def absent(*names):
        for name in names:
            require(not call[name], f"{label} unexpected {name}")

    absent("writeback_gaps")
    selection = expect("select_observations_mode", n=rows)
    digest = expect("input_digest")["value"]
    # The restricted IV stage has just seven input columns.
    parallel = tag in ("ssor", "external", "shuffle", "windows") or (
        tag == "iv" and stage not in ("restricted", "replay_restricted"))
    if parallel:
        blocks = (rows + 16383) // 16384
        readers = min(team, blocks)
        dynamic = int(enabled and tag == "windows")
        expect("read_parallel_mode", read=1, fallback=0, requested=team, final_reason="parallel_completed")
        expect("read_fused_threads", team=readers, workers=readers, blocks=blocks, status="ok",
               dynamic=dynamic, chunk=dynamic, twice=0)
        if tag in ("ssor", "external", "shuffle"):
            ordered = tag != "shuffle"
            expect("wide_id_read", what="clusters" if tag == "external" else "fes",
                   path="team", reason="done", team=readers, workers=readers, rows=rows,
                   order_team=readers, rank_team=readers, rank_workers=readers,
                   distinct={"ssor": 32768, "external": 8192, "shuffle": 98304}[tag],
                   coded=int(enabled and ordered), ascending=int(ordered))
        else:
            absent("wide_id_read")
    else:
        absent("read_fused_threads", "wide_id_read")
    if enabled and parallel:
        verified = 0 if tag == "ssor" else dims
        expect("fe_read_facts", validations_avoided=dims, verified=verified)
        expect("fe_read_facts_indexers", scans_avoided=dims-int(tag == "iv"))
        checks = [int(row["dimension"]) for row in call["fe_read_facts_verify"] if row["verified"] == "1"]
        require(checks == list(range(verified)), f"{label} verified FE dimensions")
    else:
        absent("fe_read_facts", "fe_read_facts_verify", "fe_read_facts_indexers")

    if enabled and view is not None:
        expect("cluster_view", used=1, same=1, dimension=view, rows=rows)
        if dropped:
            expect("cluster_view_filter", same=1, dimension=view, cache=0, rows=rows-dropped)
        else:
            absent("cluster_view_filter")
        for name in ("cluster_view_ols", "cluster_view_dof", "cluster_view_nested", "cluster_view_constant"):
            require(all(r["same"] == "1" for r in call[name]), f"{label} incorrect {name}")
        if tag == "slope" and call["cluster_view_recourse"]:
            expect("cluster_view_recourse", reason="legacy_consumer", rows=rows-dropped)
        else:
            absent("cluster_view_recourse")
            expect("cluster_view_final", same=1)
        if tag == "ssor":
            expect("cluster_view_ols", same=1, rows=rows)
            expect("cluster_view_constant", same=1, updated=1)
        if tag == "iv" and stage == "main":
            expect("cluster_view_ols", same=1, iv=1, rows=rows-dropped)
    else:
        absent(*(name for name in MARKERS if name.startswith("cluster_view")))
    if tag in ("group", "individual"):
        absent("singleton_waves_team", "singleton_wave_team", "filter_runs", "retained_fe_codes")
        return digest

    counts = call["singleton_count_route"]
    require([int(r["dimension"]) for r in counts] == list(range(dims)), f"{label} count dimensions")
    require(all(int(r["fused"]) == enabled and int(r["team"]) == team for r in counts), f"{label} counts")
    if tag == "ssor":
        require(counts[0]["route"] == "sorted" and counts[1]["route"] == "private" and
                int(counts[1]["intervals"]) == (team if enabled else 1), f"{label} sorted or private counts")
        ssor = expect("ssor", mode="auto", action="accepted")
        require(int(ssor["products"]) > 0, f"{label} automatic SSOR did no work")
    if tag == "shuffle":
        require(counts[0]["route"] == "atomic", f"{label} unordered wide codes")
    queue = expect("singleton_waves_team", selected=int(enabled), used=int(enabled), requested_threads=team)
    if enabled:
        require(int(queue["entries"]) == dropped and int(queue["mask"]) == bool(dropped) and
                int(queue["queue_team"]) == team and int(queue["queue_workers"]) > 1, f"{label} initial queue")
    expect("singleton_wave_summary", waves=int(bool(dropped)), dropped=dropped)
    if dropped:
        expect("singleton_wave", wave=1, dropped=dropped)
        width = team if enabled else 1
        expect("singleton_wave_team", wave=1, selected=int(enabled), used=int(enabled),
               team=width, workers=width, writers=width, rebuilt=0)
        copied = enabled and tag != "double"
        reason = "off" if not enabled else "none" if copied else "short"
        run = expect("filter_runs", selected=int(enabled), used=int(copied), fallback=reason)
        if enabled:
            require(int(run["runs"]) > 0 and int(run["index_workers"]) > 1 and
                    int(run["count_team"]) == int(run["index_team"]) == team, f"{label} run indices")
        if copied:
            require(int(run["team"]) == team and int(run["workers"]) > 1, f"{label} run copies")
    else:
        absent("singleton_wave", "singleton_wave_team", "filter_runs")
    if tag in CODES:
        expect("final", status="accepted", reason="none")
    if enabled and tag in CODES:
        direct, tables, declined = CODES[tag]
        expect("retained_fe_codes", attempt=1, retry=0, direct=direct, tables=tables, declined=declined,
               verified=0 if tag == "ssor" else direct+tables, failed=0, accepted=1)
    else:
        absent("retained_fe_codes")
    if tag == "windows":
        require(selection["contiguous"] == "0", f"{label} sample restriction did not run")
        expect("writeback_work", team=team, workers=team)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    require(args.output.is_absolute() and ROOT in out.parents, "output must be absolute and inside this checkout")
    before = hashes()
    out.mkdir(exist_ok=False)
    temp = out / "tmp"
    temp.mkdir()
    result = subprocess.run(["/usr/local/stata/stata-mp", "-q", "-b", "do", str(DO), str(PACKAGE)],
                            cwd=out, env=dict(os.environ, STATATMP=str(temp), TMPDIR=str(temp)),
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    with (out / "profile.txt").open("x") as receipt:
        for path, digest in before.items():
            print(f"{path} sha256={digest}", file=receipt)
        calls = parse(result.stderr, receipt)
    require(result.returncode == 0, f"Stata exited {result.returncode}")
    require(not any(temp.iterdir()), f"temporary files remain in {temp}")
    require(hashes() == before, "contract, ado or plugin changed during the run")
    # Stata can derive the batch log name from the last do-file argument.
    logs = list(out.glob("*.log"))
    require(len(logs) == 1, f"expected one Stata log, found {len(logs)}")
    log = logs[0].read_text(errors="replace")
    errors = re.findall(r"(?m)^\s*r\(\d+\);", "\n".join((log, result.stdout, result.stderr)))
    require(not errors, f"Stata errors {errors}")
    require(log.splitlines().count("ENTRY PARSER PASS") == 1 and
            re.search(r"(?m)^ENTRY PASS\s*(?:\.\s*)?end of do-file\s*\Z", log), "incomplete Stata log")
    for name in FILES:
        require(log.splitlines().count(f"ENTRY FILE {PACKAGE / name}") == 1, f"unexpected path for {name}")
    require(log.splitlines().count(f"ENTRY PLUGIN {PACKAGE / 'xhdfe.plugin'}") == 1, "wrong bound plugin")
    fits = [(tag, arm) for tag in CASES for arm in
            (("off", "on", "default", "session") if tag == "ssor" else ("off", "on"))]
    require(re.findall(r"(?m)^ENTRY FIT (\w+) (\w+)$", log) == fits and
            re.findall(r"(?m)^ENTRY OK (\w+) (\w+) differences=0$", log) == fits, "unexpected fit or comparison list")
    references = {}
    index = 0
    for tag, arm in fits:
        stages = ["main"]
        if tag == "iv":
            stages += ["unrestricted", "restricted", "replay_unrestricted", "replay_restricted"]
        for stage in stages:
            require(index < len(calls), f"{tag}/{arm}/{stage} missing call")
            digest = check_call(calls[index], tag, arm, stage)
            key = tag, stage.removeprefix("replay_")
            require(references.setdefault(key, digest) == digest, f"{tag}/{arm}/{stage} different inputs")
            index += 1
    require(index == len(calls), f"extra plugin calls {len(calls)-index}")
    print(f"ENTRY PASS fits={len(fits)} calls={len(calls)} input_differences=0 receipt={out / 'profile.txt'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"ENTRY FAIL {error}")

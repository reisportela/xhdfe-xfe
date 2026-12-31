"""Native Stata integration of the three wave 5 switches.

Run from the checkout with python3 -B tests/stata/route_settings_wave5.py
--output build/NEW_DIRECTORY. Add --cuda for the two device controls.
The Stata process keeps observations and estimates in memory. Only the
contract log and selected aggregate route records are retained.
"""

import argparse
import hashlib
from pathlib import Path
import platform
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "stata"
PLUGIN = PACKAGE / "xhdfe.plugin"
DO = Path(__file__).with_suffix(".do")
DIAGONAL = ("ssor", "partial", "groupvar", "iv", "collapsed")
CERTIFICATE = ("compact", "shape", "nosaving")
CHAIN = ("bitmap", "sparseoff", "slopes", "weights", "frequency", "savefe",
         "fast", "cache", "mobility", "keep")
NEGATIVE = ("slopes", "weights", "frequency", "savefe", "fast", "cache", "mobility", "device", "redirect")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def check_instructions():
    # The Linux build strips local symbols. The compiled route's guard and
    # actual execution identify the qualified build. Check the same binary
    # for scalar FMA, and the representative itself when symbols survive.
    result = subprocess.run(["objdump", "-d", "-C", "--no-show-raw-insn", str(PLUGIN)],
                            check=True, stdout=subprocess.PIPE, text=True)
    pattern = r"\bvfmadd(?:132|213|231)sd\b"
    count = len(re.findall(pattern, result.stdout))
    require(count > 0, "plugin has no scalar double FMA instruction")
    symbols = re.split(r"(?m)^[0-9a-f]+ <([^\n]+)>:\s*$", result.stdout)
    bodies = [symbols[i + 1] for i in range(1, len(symbols), 2)
              if "full_diagonal::representative(" in symbols[i]]
    if bodies:
        require(any("vdivsd" in body and re.search(pattern, body) for body in bodies),
                "representative lacks scalar division and FMA")
    return f"scalar_fma_instructions={count} representative={'checked' if bodies else 'stripped'}"


def expected_fits(cuda):
    tags = DIAGONAL + CERTIFICATE + CHAIN
    if cuda:
        tags += ("device", "redirect")
    tags += ("radix", "ordered", "budget", "prefix")
    fits = []
    for tag in tags:
        arms = ["off", "on"]
        if tag == "ssor":
            arms[1:1] = ["diagonal", "rhs"]
        if tag in ("ssor", "iv", "compact", "bitmap"):
            arms += ["default", "session"]
        fits.extend((tag, arm) for arm in arms)
    return fits


def check_log(log, cuda):
    require(log.count("WAVE5 PARSER PASS\n") == 1, "import or snapshot test incomplete")
    require(log.count("WAVE5 PASS\n") == 1, "Stata completion marker missing")
    require(f"WAVE5 PLUGIN {PLUGIN}\n" in log, "unexpected plugin path")
    errors = re.findall(r"(?m)^r\([0-9]+\);", log)
    require(not errors, f"Stata errors {errors}")
    fits = re.findall(r"(?m)^WAVE5 FIT (\w+) (\w+)$", log)
    passed = re.findall(r"(?m)^WAVE5 OK (\w+) (\w+) differences=0$", log)
    expected = expected_fits(cuda)
    require(fits == expected and passed == expected, "missing or repeated fit or bit comparison")
    return fits


def profiles(stderr, receipt):
    # Selection precedes all route markers, including those of the two
    # silent first stages. Ignore earlier setup timings and retain only
    # technical counters, even on failure.
    calls = []
    markers = ("full_diagonal", "rhs_groups", "certificate_compact", "singleton_rank",
               "singleton_wave", "singleton_wave_summary", "final", "ssor", "interval2")
    for line in stderr.splitlines():
        if line.startswith("plugin_profile label=select_observations "):
            calls.append([])
            receipt.write(f"call={len(calls)}\n")
        if not line.startswith(("cpu_profile label=", "xhdfe reduced_pcg event=")):
            continue
        fields = dict(re.findall(r"\b(\w+)=([^\s]+)", line))
        marker = fields.get("event", fields.get("label"))
        if marker not in markers and fields.get("site") != "singleton_lite":
            continue
        require(calls, "route marker before the first call")
        calls[-1].append((marker, fields))
        values = [f"{key}={value}" for key, value in fields.items()
                  if key not in ("label", "event", "rel") and
                  (value.isdigit() or key in ("reason", "path", "site", "status", "action", "mode", "route"))]
        receipt.write(f"{marker} {' '.join(values)}\n")
    return calls


def events(call, name):
    return [fields for marker, fields in call if marker == name]


def one(call, name, label):
    rows = events(call, name)
    require(len(rows) == 1, f"{label} expected one {name}, saw {len(rows)}")
    return rows[0]


def check_diagonal(call, tag, arm, label):
    row = one(call, "full_diagonal", label)
    requested = arm not in ("off", "rhs")
    parts = int(row["nonempty_parts"])
    total = 262144 - (tag == "partial")
    require(parts > 1 and row["effects"] == "1" and row["merged"] == "0",
            f"{label} invalid geometry")
    require(int(row["requested"]) == int(row["used"]) == requested, f"{label} diagonal selection")
    require(int(row["eligible_pairs"]) == parts and int(row["eligible_cells"]) == total,
            f"{label} eligible pairs or cells")
    used_pairs = int(row["used_pairs"])
    used_cells = int(row["used_cells"])
    refused = int(row["refused_cells"])
    require(used_pairs + int(row["refused_pairs"]) == parts and used_cells + refused == total,
            f"{label} inconsistent coverage totals")
    if not requested:
        require(used_pairs == used_cells == 0, f"{label} diagonal ran despite off")
    elif tag == "partial":
        require(used_pairs == parts - 1 and 0 < refused < total and refused % 8 == 7,
                f"{label} incomplete final segment must exclude its whole part")
    else:
        require(used_pairs == parts and used_cells == total, f"{label} incomplete coverage")
    if tag == "ssor":
        ssor = one(call, "ssor", label)
        require(ssor["mode"] == "auto" and ssor["action"] == "accepted" and int(ssor["products"]) > 0,
                f"{label} automatic SSOR did not run")
        rhs = one(call, "rhs_groups", label)
        grouped = arm not in ("off", "diagonal")
        require(rhs["route"] == "ssor" and int(rhs["requested_threads"]) == 24 and
                int(rhs["used"]) == grouped and int(rhs["groups"]) == 2 * grouped,
                f"{label} grouped RHS mismatch")


def check_certificate(call, tag, arm, label):
    require(not events(call, "interval2") and not events(call, "full_diagonal"),
            f"{label} unexpected interval or full diagonal route")
    rows = events(call, "certificate_compact")
    require(len(rows) == 2 and [row["dim"] for row in rows] == ["0", "1"],
            f"{label} certificate dimensions")
    for dim, row in enumerate(rows):
        levels = 32768 if dim == 0 else {"compact": 8192, "shape": 4096, "nosaving": 5500}[tag]
        reason = "ordered" if dim == 0 else {"compact": "none", "shape": "shape", "nosaving": "no_saving"}[tag]
        if arm == "off":
            reason = "disabled"
        require(row["reason"] == reason and int(row["used"]) == (reason == "none"),
                f"{label} dimension {dim} expected {reason}")
        n, chunks, cols = (int(row[key]) for key in ("rows", "chunks", "columns"))
        require((n, chunks, cols, int(row["team"]), int(row["groups"])) == (262144, 48, 5, 24, levels),
                f"{label} unexpected certificate layout")
        if reason in ("none", "no_saving"):
            dense = 8 * chunks * levels * cols
            compact = 2 * chunks * levels + 8 * (n + chunks) * cols
            require(int(row["dense_bytes"]) == dense and int(row["scratch_bytes"]) == compact,
                    f"{label} incorrect scratch accounting")
            require((compact < dense) == (reason == "none") and compact <= 256 * 1024**2,
                    f"{label} invalid saving or budget")


def check_rank(call, tag, arm, label):
    private = [row for row in events(call, "sparse_rank")
               if row.get("site") == "singleton_lite" and row["reason"] in ("private_rank", "bitmap_budget")]
    recourse = events(call, "singleton_rank")
    rank_cases = ("iv", "bitmap", "slopes", "weights", "savefe", "radix", "ordered")
    active = tag in rank_cases and arm != "off"
    require(len(private) == active, f"{label} private ranks expected={active}, observed={len(private)}")
    if active:
        row = private[0]
        path = tag if tag in ("radix", "ordered") else "bitmap"
        reason = "private_rank" if path == "bitmap" else "bitmap_budget"
        require(row["path"] == path and row["reason"] == reason and
                row["team"] == row["workers"] == "24", f"{label} wrong rank path or active workers")
        n, words = int(row["n"]), int(row["words"])
        require(words == (int(row["range"]) + 63) // 64 and int(row["range"]) > 2*n,
                f"{label} wrong sparse range")
        budget = min(8*n, 256 * 1024**2)
        if path == "bitmap":
            require(12 * words + 8 * 49 <= budget, f"{label} bitmap exceeds budget")
        else:
            require(12 * words > budget, f"{label} bitmap would have fitted")
            if path == "radix":
                require(4*n + 1024*48 <= budget, f"{label} radix exceeds budget")
    declined = tag in ("budget", "prefix") and arm == "on"
    require(len(recourse) == declined, f"{label} unexpected rank refusal count")
    if declined:
        row = recourse[0]
        reason = "prefix_budget" if tag == "prefix" else "budget"
        require(row["used"] == "0" and row["reason"] == reason, f"{label} expected {reason}")
    if tag in ("bitmap", "budget", "prefix", "sparseoff", "radix", "ordered") and not active:
        rows = [row for row in events(call, "sparse_rank") if row.get("site") == "singleton_lite"]
        require(len(rows) == 1, f"{label} missing historical scan")
        row = rows[0]
        expected = ("bitmap", "index") if tag in ("bitmap", "prefix") else ("serial", "budget")
        if tag == "sparseoff":
            expected = ("serial", "off")
        require((row["path"], row["reason"]) == expected, f"{label} wrong historical path")
    if tag in ("bitmap", "sparseoff", "radix", "ordered", "budget", "prefix"):
        components = {"budget": 128, "prefix": 250}.get(tag, 1024)
        counts = [int(row["dropped"]) for row in events(call, "singleton_wave")]
        require(counts == [components * k for k in (3, 2, 2, 1)], f"{label} wrong pruning waves")
        summary = one(call, "singleton_wave_summary", label)
        require(int(summary["dropped"]) == components * 8 and summary["waves"] == "4",
                f"{label} wrong total singleton count")


def verify_profiles(fits, calls):
    index = 0
    for tag, arm in fits:
        stages = ("iv", "unrestricted", "restricted", "replay_unrestricted", "replay_restricted") if tag == "iv" else ("fit",)
        for stage in stages:
            label = f"{tag}/{arm}/{stage}"
            require(index < len(calls), f"{label} missing plugin call")
            call = calls[index]
            index += 1
            if tag in DIAGONAL + CERTIFICATE:
                end = one(call, "final", label)
                require(end["status"] == "accepted" and end["reason"] == "none",
                        f"{label} tier was not accepted")
                if tag in DIAGONAL:
                    check_diagonal(call, tag, arm, label)
                else:
                    check_certificate(call, tag, arm, label)
            elif tag in NEGATIVE:
                require(not events(call, "full_diagonal") and not events(call, "certificate_compact"),
                        f"{label} excluded solver settings reached their routes")
            check_rank(call, tag, arm, label)
    require(index == len(calls), f"unexpected extra plugin calls: {len(calls)-index}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new directory inside this checkout")
    parser.add_argument("--stata", default="/usr/local/stata/stata-mp")
    parser.add_argument("--cuda", action="store_true", help="require real CUDA and weighted CPU redirection")
    args = parser.parse_args()
    require(platform.system() == "Linux" and platform.machine() == "x86_64", "requires Linux x86-64")
    out = args.output.resolve()
    require(ROOT in out.parents, "output must be inside this checkout")
    out.mkdir(parents=True, exist_ok=False)
    before = digest(PLUGIN)
    instructions = check_instructions()
    command = [args.stata, "-q", "-b", "do", str(DO), str(PACKAGE), "cuda" if args.cuda else "cpu"]
    result = subprocess.run(command, cwd=out, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    with (out / "profile.txt").open("x") as receipt:
        print(f"plugin={PLUGIN} sha256={before} {instructions}", file=receipt)
        calls = profiles(result.stderr, receipt)
    require(result.returncode == 0, f"Stata exited {result.returncode}")
    require(digest(PLUGIN) == before, "plugin changed during the contract")
    logs = list(out.glob("*.log"))
    require(len(logs) == 1, f"expected one Stata log, found {len(logs)}")
    log = logs[0].read_text(errors="replace")
    fits = check_log(log, args.cuda)
    verify_profiles(fits, calls)
    print(f"WAVE5 PASS fits={len(fits)} calls={len(calls)} cuda={'PASS' if args.cuda else 'NOT_RUN'}")
    print(f"plugin={PLUGIN} sha256={before} {instructions}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"WAVE5 FAIL {error}")

"""Cluster fusion range refusal. Run from the checkout root with --output build/NEW.

proof compares the literal catch with the proposed change on the real FitLog.
unit checks the integrated catch. stata compares each synthetic fit to 5C.
Use --package build/vaga5C/stata to run just the negative control.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import os
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[2]
DO = Path(__file__).with_suffix(".do")
OLS = ROOT / "src/ols.cpp"
FROZEN = ROOT / "build/vaga5C/stata"
FLAGS = ("-std=c++17 -O3 -march=native -fopenmp -DHDFE_USE_OPENMP -DNDEBUG "
         "-ffast-math -fno-finite-math-only -funroll-loops -fPIC -pthread "
         "-Isrc -Iinclude -Ithird_party/eigen-3.4.0").split()


def require(ok, message):
    if not ok:
        raise SystemExit("FAIL " + message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(tmp):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_")) and k != "LD_LIBRARY_PATH"}
    env.update(TMPDIR=str(tmp), STATATMP=str(tmp), CUDA_CACHE_PATH=str(tmp))
    return env


def block(source, marker, end):
    first = source.index(marker)
    return source[first:source.index(end, first) + len(end)]


# The only injected event is the range error inside a started attempt.
# The outer handler counts rethrows that would reach run_ols_wide.
DRIVER = r"""
namespace opt = optimisation;
using F = opt::Feature;
int cases = 0, checks = 0, refits = 0, omissions = 0;
void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "case=%d %s\n", cases, message);
        std::exit(1);
    }
    ++checks;
}

void exercise(bool corrected, bool sparse_runs, bool fixed_sum, bool prior, int mode) {
    ++cases;
    const int p = 1;
    opt::FitLog log;
    opt::Scope scope(&log);
    opt::start(F::Stats);
    opt::accept(F::Stats, 1);
    if (prior) {
        opt::start(F::Cluster);
        opt::accept(F::Cluster, 2);
    }
    bool rethrown = false;
    try {
        if (mode == 0) opt::off(F::Cluster);
        else try {
            optimisation::start(optimisation::Feature::Cluster);
            if (mode == 2) throw OlsInferenceRangeError("cluster meat");
            optimisation::accept(optimisation::Feature::Cluster, 1);
        } @CATCH@
    } catch (const OlsInferenceRangeError& error) {
        check(std::string_view(error.what()) ==
              "OLS inference numerical range could not be preserved: cluster meat; no estimates returned",
              "changed exception");
        rethrown = true;
        ++refits;
    }
    const bool refused = mode == 2 && (corrected || sparse_runs);
    const auto& row = log[F::Cluster];
    check(rethrown == (mode == 2), "missing or spurious rethrow");
    check(row.attempts == prior + (mode != 0) && row.rejected == refused, "attempt or refusal count");
    check(row.accepted == prior + (mode == 1) && row.used == (prior || mode == 1), "prior use");
    check(mode == 1 ? row.effective == 1 : prior ? row.effective == 2 : !row.effective, "effective value");
    if (refused) {
        check(row.reason == opt::Declined && row.fallback == opt::Refit &&
              std::string_view(row.detail) == "inference_range_wide_refit", "reason or fallback");
    } else if (mode != 0) {
        check(row.fallback == opt::NoAlternative && row.reason == (prior || mode == 1 ? opt::None : opt::NotTriggered),
              "unaffected row");
    }
    check(log[F::Stats].accepted == 1 && log[F::Stats].used == 1 && !log[F::Stats].rejected, "other row");
    if (mode == 2 && !row.rejected) ++omissions;
    std::printf("case=%d corrected=%d sparse=%d fixed=%d prior=%d mode=%d attempts=%d rejected=%d "
                "used=%d reason=%d fallback=%d rethrow=%d\n", cases, corrected, sparse_runs, fixed_sum,
                prior, mode, row.attempts, row.rejected, row.used, row.reason, row.fallback, rethrown);
}
}

int main(int argc, char** argv) {
    using namespace hdfe::detail;
    if (argc != 2) return 1;
    const bool corrected = argv[1][0] == '1';
    for (bool sparse : {false,true}) for (bool fixed : {false,true})
        for (bool prior : {false,true}) for (int mode : {0,1,2})
            exercise(corrected, sparse, fixed, prior, mode);
    std::printf("PASS cases=%d checks=%d refits=%d omissions=%d\n", cases, checks, refits, omissions);
}
"""


def unit(out, proof):
    paths = (OLS, ROOT / "src/fit_optimisation_log.hpp", ROOT / "include/hdfe/audit_environment.hpp")
    before = {path: sha(path) for path in paths}
    for path, digest in before.items():
        print(path.relative_to(ROOT), digest)
    source = OLS.read_text()
    if proof:
        require(before[OLS] == "0495e8cc215645824271d102b90493de90a083ede010742430acbe1cf0379dcc",
                "expected 49_N17 OLS source")
    region = source[source.index("if ((dense_ok || sparse_runs) && ols_fused_cluster_active()) try {"):]
    handler = block(region, "catch (const OlsInferenceRangeError&) {", "\n        }")
    require(region.index("optimisation::start(optimisation::Feature::Cluster);") < region.index(handler)
            and handler.count("optimisation::reject(") == 1 and "throw;" in handler, "fused attempt")
    guard = "            if (sparse_runs)\n                optimisation::reject("
    if proof:
        require(handler.count(guard) == 1, "expected the original guard")
        proposed = handler.replace(guard, "            optimisation::reject(", 1)
        versions = {"literal": handler, "proposed": proposed}
    else:
        require("if (sparse_runs)" not in handler, "old guard still present")
        versions = {"integrated": handler}
    prefix = ('#include "fit_optimisation_log.hpp"\n#include <cstdio>\nnamespace hdfe::detail {\n'
              + block(source, "bool ols_profile_enabled() {", "\n}") + "\n"
              + block(source, "struct OlsInferenceRangeError:", "\n};") + "\n")
    tmp = out / "tmp"
    tmp.mkdir()
    env = dict(environment(tmp), XHDFE_PROFILE_CPU="1")
    for label, catch in versions.items():
        code = prefix + DRIVER.replace("@CATCH@", catch)
        unit_path = out / (label + ".cpp")
        with unit_path.open("x") as f:
            f.write(code)
        exe = out / label
        subprocess.run(["g++", *FLAGS, '-DXHDFE_STATA_BUILD_CPU="native"', str(unit_path), "-o", str(exe)],
                       env=env, check=True)
        result = subprocess.run([exe, "0" if label == "literal" else "1"], capture_output=True, text=True, env=env)
        require(result.returncode == 0 and result.stdout.endswith(f"refits=8 omissions={4 if label == 'literal' else 0}\n"),
                label + " " + result.stderr.strip())
        profile = "cpu_profile label=cluster_fixed_sum used=0 reason=inference_range_wide_refit columns=1 sparse="
        require(result.stderr.splitlines() == [profile + bit for bit in ("0", "0", "1", "1")], label + " profile")
        print(label, sha(unit_path), sha(exe), result.stdout.splitlines()[-1])
        with (out / (label + ".txt")).open("x") as f:
            f.write(result.stdout + result.stderr)
    require(all(sha(path) == digest for path, digest in before.items()) and not any(tmp.iterdir()),
            "changed source or compiler temporaries")


def session(package, folder):
    folder.mkdir()
    tmp = folder / "tmp"
    tmp.mkdir()
    env = dict(environment(tmp), HOME=str(folder))
    cmd = ["/usr/local/stata/stata-mp", "-q", "-b", "do", DO, package]
    with (folder / "stdout.txt").open("xb") as stdout, (folder / "stderr.txt").open("xb") as stderr:
        result = subprocess.run(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
    logs = list(folder.glob("*.log"))
    require(result.returncode == 0 and len(logs) == 1 and not any(tmp.iterdir()), "Stata exit or files")
    log = logs[0].read_text(errors="replace")
    require(log.splitlines().count("CLUSTER PASS") == 1 and not re.search(r"(?m)^\s*r\(\d+\);", log),
            "incomplete run")
    trace = (folder / "stderr.txt").read_text(errors="replace")
    calls = re.split(r"(?m)^plugin_profile label=select_observations ", trace)[1:]
    require(len(calls) == 12, "profile boundaries")
    signatures = {}
    for scale in ("small", "unit"):
        for arm in ("fused", "nosum", "off"):
            for sparse, column in enumerate(("g", "h")):
                tag = f"{scale}_{arm}_{column}"
                call = calls[len(signatures)]
                active = arm != "off"
                small = scale == "small"
                missed = package == FROZEN and not sparse and small and active
                refused = active and small and not missed
                row = re.findall(rf"(?m)^CLUSTER {tag} (.*)$", log)
                require(len(row) == 1, tag + " missing journal")
                fields = tuple(map(int, row[0].split()))
                if active:
                    expected = (1, int(refused), int(not small), 5 if refused else 4 if missed else 0,
                                10 if refused else 0, int(refused), int(refused))
                    require(fields == expected, tag + " journal")
                else:
                    require(fields[:3] == (0, 0, 0) and fields[5:] == (0, 0), tag + " disabled")
                require(call.count("cpu_profile label=ols_cluster_fused ") == int(active), tag + " fusion")
                lines = [line for line in call.splitlines() if line.startswith("cpu_profile label=cluster_fixed_sum ")]
                detail = "used=0 reason=inference_range_wide_refit columns=1" if small else "used=1 columns=1 groups=4"
                expected = [f"cpu_profile label=cluster_fixed_sum {detail} sparse={sparse}"] if arm == "fused" else []
                require(lines == expected, tag + " fixed sum")
                words = re.findall(rf"(?m)^WORDS {tag} (.*)$", log)
                require(len(words) == 1 and len(words[0].split()) == 6, tag + " aggregate words")
                signatures[tag] = words[0]
                print(folder.name, tag, fields, hashlib.sha256(words[0].encode()).hexdigest())
    return signatures


def stata(out, package):
    require(ROOT in package.parents, "package outside checkout")
    names = ("xhdfe.ado", "_xhdfe_optsettings.ado", "xhdfe.plugin")
    files = {path / name for path in (FROZEN, package) for name in names}
    require(all(p.is_file() and p.resolve().parent == p.parent for p in files), "package files")
    before = {p: sha(p) for p in files | {DO}}
    manifest = FROZEN.parent / "SHA256SUMS"
    require(sha(manifest) == "4adae5af46574c5e0dd7210e480d3575d79f0707a829e7def95395a891fa230e", "5C manifest")
    frozen = {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}
    require(all(before[FROZEN / name] == frozen["stata/" + name] for name in names), "5C files")
    for path, digest in sorted(before.items()):
        print(path.relative_to(ROOT), digest)
    baseline = session(FROZEN, out / "5C")
    if package != FROZEN:
        require(session(package, out / "current") == baseline, "aggregate words differ from 5C")
    require(all(sha(path) == digest for path, digest in before.items()), "changed package")
    print("5C OMISSION DETECTED" if package == FROZEN else "STATA PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("proof", "unit", "stata"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--package", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    require(Path.cwd() == ROOT and ROOT / "build" in out.parents and out.parent.is_dir(), "checkout and output")
    require(args.mode == "stata" or not args.package, "package only for Stata")
    out.mkdir(mode=0o700, exist_ok=False)
    if args.mode == "stata":
        print("contract", sha(Path(__file__)))
        stata(out, (args.package or ROOT / "stata").resolve())
    else:
        with (out / "receipt.txt").open("x") as receipt, redirect_stdout(receipt):
            print("contract", sha(Path(__file__)))
            unit(out, args.mode == "proof")
        print("PASS", out / "receipt.txt")

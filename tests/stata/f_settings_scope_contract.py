"""Scope of F1, F2, F3 and F5 on Linux x86-64.

Run from the checkout root with a fresh output directory under build/.
  proof    Compile the pinned readers and a proposed change in isolation.
  readers  Test the readers as they stand, without applying any change.
  stata    Run the auxiliary Gelbach case in fresh sessions. With --check-5c,
           also require the frozen plugin to exhibit the specific old failure.

The Gelbach fit is unweighted and homoskedastic internally. Only F1 and F5
have positive execution controls there. The reader test covers all four keys.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import os
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[2]
DO = Path(__file__).with_name("aux_environment_contract.do")
FROZEN = ROOT / "build/vaga5C/stata"
MANIFEST = "4adae5af46574c5e0dd7210e480d3575d79f0707a829e7def95395a891fa230e"
PINNED = {
    "hdfe_regressor_v11.cpp": "c2914d080ce1ecbee1d5fa5a8911d124a2cf696035900f497fb5caacce40cb3f",
    "ols.cpp": "acfa874e51109b72335c121b6735d3fd7079575483e949968b45402ea9f322ab",
}
KEYS = ("FIT_STATS_BESIDE", "GRAM_REUSE_NARROW", "CLUSTER_FIXED_SUM", "RESIDUALS_MOVE")
FLAGS = ("-std=c++17 -O3 -march=native -fopenmp -DHDFE_USE_OPENMP -DNDEBUG "
         "-ffast-math -fno-finite-math-only -funroll-loops -fPIC -pthread "
         "-Isrc -Iinclude -Ithird_party/eigen-3.4.0").split()


def require(ok, message):
    if not ok:
        raise SystemExit("FAIL " + message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def child_env(tmp):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_")) and k != "LD_LIBRARY_PATH"}
    env.update(TMPDIR=str(tmp), STATATMP=str(tmp), CUDA_CACHE_PATH=str(tmp))
    return env


def reader(source, name, constant=None):
    # Keep the actual reader, including its setting name and cache policy.
    start = "bool " + name + "("
    require(source.count(start) == 1, name + " definition")
    pos = source.index(start)
    if constant:
        decl = "constexpr char " + constant + "[]"
        require(source.count(decl) == 1, constant + " definition")
        pos = source.index(decl)
    end = source.index("\n}\n", pos) + 3
    return source[pos:end]


def extract(sources):
    core = sources["hdfe_regressor_v11.cpp"]
    ols = sources["ols.cpp"]
    return (
        '#include "fit_optimisation_log.hpp"\n'
        'namespace hdfe::v11 {\n'
        + reader(core, "cpu_profile_enabled")
        + reader(core, "gram_reuse_narrow_enabled")
        + reader(core, "residuals_move_enabled", "kResidualsMove")
        + reader(core, "fit_stats_beside_enabled", "kFitStatsBeside")
        + '}\nnamespace hdfe::detail {\n'
        + reader(ols, "ols_profile_enabled")
        + reader(ols, "cluster_fixed_sum_enabled", "kClusterFixedSum")
        + '}\n'
    )


def proposed(literal):
    # Only for the pre-integration proof. Never apply this to the live sources.
    pattern = r"(?m)^    return (?:detail::)?runtime_cached\(\[\] \{ return (?:opt|optimisation)::exact_switch\(.*$"
    text, count = re.subn(pattern, r"#if defined(XHDFE_STATA_BUILD_CPU)\n    return true;\n#else\n\g<0>\n#endif", literal)
    require(count == 4, "expected four cached fallbacks")
    return text


DRIVER = r"""
#include <cstdio>

namespace d = hdfe::detail;
namespace v = hdfe::v11;
namespace opt = hdfe::detail::optimisation;

const char* const names[] = {"XHDFE_FIT_STATS_BESIDE", "XHDFE_GRAM_REUSE_NARROW",
                             "XHDFE_CLUSTER_FIXED_SUM", "XHDFE_RESIDUALS_MOVE"};
int reads[4] = {}, profile_reads = 0, checks = 0;

// Count actual process queries, even if they return a null pointer.
extern "C" char* __real_getenv(const char*);
extern "C" char* __wrap_getenv(const char* key) {
    for (int i = 0; i < 4; ++i) if (!std::strcmp(key, names[i])) ++reads[i];
    if (!std::strcmp(key, "XHDFE_PROFILE_CPU")) ++profile_reads;
    return __real_getenv(key);
}

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL check=%d %s\n", checks, what);
        std::exit(1);
    }
    ++checks;
}

void call(const char* values, unsigned requested, bool profile) {
    opt::FitLog log;
    opt::Scope scope(&log);
    const auto* controls = d::active_runtime_controls();
    bool beside = false, move = false;
    const bool got[] = {v::fit_stats_beside_enabled(controls, beside),
                        v::gram_reuse_narrow_enabled(controls),
                        d::cluster_fixed_sum_enabled(),
                        v::residuals_move_enabled(controls, move)};
    check(beside == bool(requested & 1), "beside requested");
    check(move == bool(requested & 8), "move requested");
    for (int i = 0; i < 4; ++i) {
        check(got[i] == (values[i] != '0'), names[i]);
        const auto* setting = controls ? controls->find(names[i]) : nullptr;
        const bool observed = requested & (1u << i);
        check(!observed || setting, "missing explicit setting");
        const auto item = log.setting_outcomes.find(setting);
        check((item != log.setting_outcomes.end()) == observed, "observation");
        if (observed) check(!std::strcmp(item->second, "consulted"), "consulted");
    }
    check(v::cpu_profile_enabled() == profile, "legacy core profile");
    check(d::ols_profile_enabled() == profile, "legacy OLS profile");
}

int main(int argc, char** argv) {
    check(argc == 4, "arguments");
    const bool blocked = argv[1][0] == '1';
    const char* process = argv[2];
    const bool profile = argv[3][0] == '1';
    const char* fallback = blocked ? "1111" : process;
    check(!d::active_runtime_controls(), "initial controls");
    call(fallback, 0, profile);
    {
        d::ScopedAuditEnvironment snapshot;
        check(!d::active_runtime_controls(), "snapshot without controls");
        call(fallback, 0, profile);
    }
    for (bool legacy : {false, true}) {
        const d::RuntimeControls empty({}, legacy);
        d::ScopedAuditEnvironment empty_scope(empty);
        call("1111", 0, legacy && profile);
        for (auto origin : {d::RuntimeOrigin::Option, d::RuntimeOrigin::StataGlobal,
                            d::RuntimeOrigin::Environment}) {
            for (const char* value : {"0000", "1111", "0101", "1010"}) {
                d::RuntimeControls::Values settings;
                for (int i = 0; i < 4; ++i) settings.emplace(names[i], d::RuntimeSetting{{value[i]}, origin});
                const d::RuntimeControls controls(std::move(settings), legacy);
                d::ScopedAuditEnvironment scope(controls);
                const bool explicit_choice = origin != d::RuntimeOrigin::Environment;
                call(explicit_choice ? value : "1111", explicit_choice ? 15 : 0, legacy && profile);
            }
        }
        // A missing key must take its built-in value even beside a session
        // choice, a command choice and an environmental record.
        const d::RuntimeControls mixed({
            {names[0], {"0", d::RuntimeOrigin::Option}},
            {names[1], {"0", d::RuntimeOrigin::StataGlobal}},
            {names[2], {"0", d::RuntimeOrigin::Environment}}
        }, legacy);
        d::ScopedAuditEnvironment mixed_scope(mixed);
        call("0011", 3, legacy && profile);
    }
    check(!d::active_runtime_controls(), "restored controls");
    call(fallback, 0, profile);
    for (int i = 0; i < 4; ++i) check(reads[i] == (blocked ? 0 : 1), names[i]);
    // Two cached legacy readers plus fourteen calls with legacy controls.
    check(profile_reads == 30, "legacy process reads");
    std::printf("PASS checks=%d reads=%d,%d,%d,%d profile=%d\n",
                checks, reads[0], reads[1], reads[2], reads[3], profile_reads);
}
"""


def run_readers(out, proof):
    files = [ROOT / "src" / name for name in PINNED]
    files += [ROOT / "include/hdfe/audit_environment.hpp", ROOT / "src/fit_optimisation_log.hpp"]
    before = {p: sha(p) for p in files}
    for path, digest in before.items():
        print(path.relative_to(ROOT), digest)
    if proof:
        require(all(before[p] == PINNED[p.name] for p in files[:2]), "wrong proof sources")
    literal = extract({p.name: p.read_text() for p in files[:2]})
    versions = {"literal": literal, "proposed": proposed(literal)} if proof else {"integrated": literal}
    tmp = out / "tmp"
    tmp.mkdir()
    env = child_env(tmp)
    for label, code in versions.items():
        unit = out / (label + ".cpp")
        with unit.open("x") as f:
            f.write(code + DRIVER)
        print(unit.name, sha(unit))
        for target in ("standalone", "native", "portable"):
            exe = out / (label + "_" + target)
            macro = [] if target == "standalone" else [f'-DXHDFE_STATA_BUILD_CPU="{target}"']
            cmd = ["g++", *FLAGS, *macro, str(unit), "-Wl,--wrap=getenv", "-o", str(exe)]
            subprocess.run(cmd, check=True, env=env)
            print(exe.name, sha(exe))
            blocked = target != "standalone" and label != "literal"
            for values in ("----", "0000", "1111", "0101", "1010", "xxxx"):
                for profile in ("0", "1"):
                    child = dict(env, XHDFE_PROFILE_CPU=profile)
                    for key, value in zip(KEYS, values):
                        if value != "-":
                            child["XHDFE_" + key] = value
                    result = subprocess.run([exe, str(int(blocked)), values, profile], env=child,
                                            capture_output=True, text=True)
                    require(result.returncode == 0 and result.stdout.startswith("PASS "),
                            f"{exe.name} {values} {profile} {result.stderr.strip()}")
                    print(exe.name, values, profile, result.stdout.strip())
    require(all(sha(p) == digest for p, digest in before.items()), "sources changed")
    require(not any(tmp.iterdir()), "compiler left temporary files")
    print("READERS PASS")


def package_hashes(package):
    names = ("xhdfe.ado", "xhdfe.plugin", "xhdfeakm.ado", "xhdfeconnected.ado",
             "xhdfegelbach.ado", "xhdfegelbachbootstrap.ado")
    files = [package / name for name in names]
    require(all(p.is_file() and p.resolve().parent == package for p in files), "package files")
    hashes = {p: sha(p) for p in files}
    if package == FROZEN:
        manifest = FROZEN.parent / "SHA256SUMS"
        require(sha(manifest) == MANIFEST, "5C manifest")
        expected = {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}
        require(all(hashes[p] == expected["stata/" + p.name] for p in files), "5C files")
    return hashes


def gelbach(package, out, arm):
    folder = out / arm
    folder.mkdir()
    tmp = folder / "tmp"
    tmp.mkdir()
    home = folder / "home"
    home.mkdir()
    env = child_env(tmp)
    env.update(HOME=str(home), XHDFE_PROFILE_CPU="1", XHDFE_AKM_PROFILE="1")
    if arm in ("0", "1", "default"):
        env.update({"XHDFE_" + key: "0" if arm == "default" else arm for key in KEYS})
    leg = "gelmtdefault" if arm == "default" else "gelmtcompat"
    cmd = ["/usr/local/stata/stata-mp", "-q", "-b", "do", DO, package, leg]
    with (folder / "stdout.txt").open("xb") as stdout, (folder / "stderr.txt").open("xb") as stderr:
        result = subprocess.run(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
    logs = list(folder.glob("*.log"))
    require(result.returncode == 0 and len(logs) == 1 and not any(tmp.iterdir()), arm + " Stata exit or files")
    log = logs[0].read_text(errors="replace")
    trace = (folder / "stderr.txt").read_text(errors="replace")
    require(log.splitlines().count("XAE_CASE gelmt") == 1 and log.splitlines().count("XAE_PASS " + leg) == 1
            and not re.search(r"(?m)^\s*r\(\d+\);", log), arm + " incomplete Stata run")
    signature = (folder / "sig_gelmt.txt").read_bytes()
    require(signature and b"matrix " in signature, arm + " empty signature")
    if arm == "default":
        require("cpu_profile " not in trace and "[akm-profile]" not in trace, "default leaked legacy settings")
    else:
        require("[akm-profile] gel_full_fit " in trace and "site=components " in trace,
                arm + " legacy positive controls")
    stats = re.findall(r"cpu_profile label=fit_stats_beside used=(\d) .*? team=(\d+)", trace)
    moves = re.findall(r"cpu_profile label=residuals_move rows=(\d+)", trace)
    require(len(stats) == trace.count("cpu_profile label=fit_stats_beside ") and
            all(used == "1" and team == "4" for used, team in stats), arm + " missing actual overlap")
    require(len(moves) == trace.count("cpu_profile label=residuals_move "), arm + " invalid transfer profile")
    require(all(rows == "600" for rows in moves), arm + " residual transfer size")
    print(arm, "signature", len(signature), hashlib.sha256(signature).hexdigest(),
          "overlap", len(stats), "moves", len(moves))
    return signature, (len(stats), len(moves))


def run_stata(package, out, negative):
    before = package_hashes(package)
    before[DO] = sha(DO)
    for path, digest in before.items():
        print(path.relative_to(ROOT), digest)
    legs = {arm: gelbach(package, out, arm) for arm in ("clean", "0", "1", "default")}
    reference = legs["clean"][0]
    require(all(sig == reference for sig, _ in legs.values()), "Gelbach signatures differ")
    require(legs["default"][1] == (0, 0), "default profile")
    for arm in ("clean", "1"):
        require(legs[arm][1] == (2, 1), arm + " positive controls")
    require(legs["0"][1] == ((0, 0) if negative else (2, 1)), "0 settings scope")
    require(all(sha(path) == digest for path, digest in before.items()), "package or script changed")
    print("5C LEAK DETECTED" if negative else "STATA PASS")
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("proof", "readers", "stata"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--check-5c", action="store_true")
    args = parser.parse_args()
    require(Path.cwd() == ROOT, "run from the checkout root")
    out = args.output.resolve()
    require((ROOT / "build") in out.parents and out.parent.is_dir(), "output outside build or missing parent")
    require(args.mode == "stata" or not (args.package or args.check_5c), "Stata options in reader test")
    out.mkdir(mode=0o700, exist_ok=False)
    if args.mode != "stata":
        with (out / "receipt.txt").open("x") as receipt, redirect_stdout(receipt):
            print("contract", sha(Path(__file__)))
            run_readers(out, args.mode == "proof")
        print("READERS PASS", out / "receipt.txt")
        return
    print("contract", sha(Path(__file__)))
    package = (args.package or ROOT / "stata").resolve()
    require(ROOT in package.parents, "package outside checkout")
    if args.check_5c:
        frozen = out / "5C"
        frozen.mkdir()
        reference = run_stata(FROZEN, frozen, True)
        if package == FROZEN:
            return
    current = out / "current"
    current.mkdir()
    actual = run_stata(package, current, False)
    if args.check_5c:
        require(actual == reference, "different signatures across plugins")
        print("5C and candidate signatures identical")


if __name__ == "__main__":
    main()

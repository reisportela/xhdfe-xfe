"""Discard of a savefe projection that used the retained FE codes.

Run from the checkout root with --output build/NEW. The proof mode builds a
small test against the actual headers and the proposed helper. The unit mode
uses the integrated helper. The stata mode compares fresh sessions, with the
abandonment hook off and on, against the frozen 5C package. Use --package
build/vaga5C/stata for the negative control alone. No individual row is saved.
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
FROZEN = ROOT / "build/vaga5C/stata"
CORE = ROOT / "src/hdfe_regressor_v11.cpp"
PCG = ROOT / "src/reduced_schur_pcg.cpp"
HEADERS = ("src/retained_fe_codes.hpp", "src/fit_optimisation_log.hpp",
           "include/hdfe/audit_environment.hpp", "src/reduced_schur_pcg_entry.hpp")
ARMS = ("off", "command", "session", "default")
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


# The pre-integration proposal. The unit mode reads the helper from the core.
PROPOSAL = """class RetainedProjectionUse {
    detail::optimisation::FitLog* const log_ = detail::optimisation::current;
    const detail::RuntimeControls* const controls_ = detail::active_runtime_controls();
    const bool already_used_ = used_outcome() != nullptr;

    const char** used_outcome() const noexcept {
        if (!log_ || !controls_ || log_ != detail::optimisation::current ||
            controls_ != detail::active_runtime_controls()) return nullptr;
        const auto* setting = controls_->find(detail::retained_fe::key);
        if (!setting) return nullptr;
        auto& outcomes = log_->setting_outcomes;
        const auto it = outcomes.find(setting);
        if (it == outcomes.end() || std::string_view(it->second) != "used") return nullptr;
        return &it->second;
    }

public:
    void discard() const noexcept {
        if (already_used_) return;
        if (auto* outcome = used_outcome()) *outcome = "consulted";
    }
};
"""

DRIVER = r"""
namespace d = hdfe::detail;
namespace opt = hdfe::detail::optimisation;
namespace rf = hdfe::detail::retained_fe;
using hdfe::v11::RetainedProjectionUse;
using F = opt::Feature;

int allocations = 0, checks = 0, cases = 0, changed = 0;
void* operator new(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "case=%d check=%d %s\n", cases, checks, message);
        std::exit(1);
    }
    ++checks;
}

std::string_view state(const opt::FitLog& log, const d::RuntimeSetting* setting) {
    const auto item = log.setting_outcomes.find(setting);
    return item == log.setting_outcomes.end() ? "not_read" : item->second;
}

// Exercise the real offer, delivery and attempt constructor. Only the result
// of the completed work is supplied here, without running the estimator.
void attempt(bool requested) {
    rf::Columns columns(2, Eigen::VectorXi::Zero(2));
    hdfe::HdfeOptions options;
    options.auto_intent = options.comparable_intent = true;
    d::ReducedPcgOutcome outcome;
    auto packet = std::make_unique<rf::Packet>();
    packet->owner = &columns;
    packet->n = 2;
    packet->fields.resize(2);
    packet->requested = requested;
    packet->profile = true;
    check(packet->bind(columns, columns, 2), "bind");
    rf::Delivery delivery(packet, &options);
    {
        d::RetainedAttempt retained(columns, 2, options, &outcome, true);
        check(retained.offer && retained.attempt == 1 && !delivery.pending, "first delivery");
        retained.direct = retained.tables = 1;
        publish_local_use(retained);
    }
    d::RetainedAttempt retry(columns, 2, options, &outcome, true);
    check(retry.attempt == 2 && !retry.offer && !retry.requested, "single delivery");
}

void run(bool corrected, const char* value, d::RuntimeOrigin origin, bool prior,
         bool abandon, bool read, bool accepted) {
    ++cases;
    d::RuntimeControls::Values choices{{"XHDFE_PROFILE_CPU", {"1", d::RuntimeOrigin::Option}}};
    if (value) choices.emplace(rf::key, d::RuntimeSetting{value, origin});
    const d::RuntimeControls controls(std::move(choices), false, opt::observe_setting);
    d::ScopedAuditEnvironment env(controls);
    opt::FitLog log;
    opt::Scope scope(&log);
    const auto* key = controls.find(rf::key);
    const auto* other = controls.find("XHDFE_PROFILE_CPU");
    if (prior) {
        opt::setting_used(rf::key);
        opt::start(F::Reduced);
        opt::accept(F::Reduced, 7);
    } else if (read && key) opt::observe_setting(key);
    const int before = allocations;
    const RetainedProjectionUse use;
    check(allocations == before, "capture allocation");
    const opt::Contributions contribution;
    opt::start(F::SavefeProjection);
    opt::start(F::Reduced);
    const bool requested = key && read && key->value != "off" && origin != d::RuntimeOrigin::Environment;
    if (accepted) {
        if (!key || key->value != "off") attempt(requested);
        opt::accept(F::Reduced);
    } else opt::reject(F::Reduced, "declined");
    opt::setting_used("XHDFE_PROFILE_CPU");
    const auto size = log.setting_outcomes.size();
    const auto expected = prior || (accepted && requested && !(corrected && abandon)) ? "used"
                        : key && read ? "consulted" : "not_read";
    if (abandon) {
        const int start = allocations;
        contribution.discard("projection_discarded");
        if (corrected) use.discard();
        opt::reject(F::SavefeProjection, "exception", opt::Map);
        check(allocations == start, "discard allocation");
    } else opt::accept(F::SavefeProjection);
    check(state(log, key) == expected, "setting outcome");
    check(log.setting_outcomes.size() == size && state(log, other) == "used" && !log.tuning_failed,
          "other settings or insertion");
    const auto& row = log[F::Reduced];
    check(row.attempts == 1 + prior && row.rejected == (abandon || !accepted) &&
          row.accepted == prior + (accepted && !abandon) && row.used == (prior || (accepted && !abandon)),
          "tier journal");
    check(!abandon || !prior || row.effective == 7, "earlier effective value");
    const auto& projection = log[F::SavefeProjection];
    check(projection.attempts == 1 && projection.rejected == abandon && projection.used == !abandon,
          "projection journal");
    if (corrected && abandon && accepted && requested && !prior) ++changed;
    if (key && requested) {
        opt::setting_used(rf::key);
        check(state(log, key) == "used", "later use");
    }
}

void scope_checks() {
    const d::RuntimeControls controls({{rf::key, {"verify", d::RuntimeOrigin::Option}}}, false);
    const d::RuntimeControls other({{rf::key, {"verify", d::RuntimeOrigin::StataGlobal}}}, false);
    opt::FitLog log, nested;
    opt::Scope scope(&log);
    const RetainedProjectionUse no_controls;
    d::ScopedAuditEnvironment env(controls);
    const RetainedProjectionUse use;
    opt::setting_used(rf::key);
    no_controls.discard();
    check(state(log, controls.find(rf::key)) == "used", "no controls at capture");
    {
        opt::Scope inner(&nested);
        opt::setting_used(rf::key);
        use.discard();
        check(state(nested, controls.find(rf::key)) == "used", "other fit");
    }
    {
        d::ScopedAuditEnvironment inner(other);
        opt::setting_used(rf::key);
        use.discard();
        check(state(log, other.find(rf::key)) == "used", "other controls");
    }
    check(state(log, controls.find(rf::key)) == "used", "original fit before discard");
    log.setting_outcomes.erase(controls.find(rf::key));
    const int start = allocations;
    use.discard();
    check(allocations == start && state(log, controls.find(rf::key)) == "not_read", "erased entry");
    opt::Scope no_log(nullptr);
    const RetainedProjectionUse absent;
    absent.discard();
}

int main() {
    for (bool corrected : {false, true}) {
        for (auto origin : {d::RuntimeOrigin::Option, d::RuntimeOrigin::StataGlobal}) {
            for (const char* value : {"on", "verify"}) {
                for (bool prior : {false, true}) {
                    for (bool abandon : {false, true}) run(corrected, value, origin, prior, abandon, true, true);
                }
            }
            run(corrected, "off", origin, false, true, true, true);
            run(corrected, "verify", origin, false, true, false, true);
            run(corrected, "verify", origin, false, true, true, false);
        }
        run(corrected, nullptr, d::RuntimeOrigin::Option, false, true, false, true);
        run(corrected, "verify", d::RuntimeOrigin::Environment, false, true, false, true);
    }
    scope_checks();
    check(changed == 4, "four locally accepted, discarded uses");
    std::printf("PASS cases=%d checks=%d changed=%d discard_allocations=0\n", cases, checks, changed);
}
"""


def unit(out, proof):
    files = (CORE, PCG, *(ROOT / name for name in HEADERS))
    before = {path: sha(path) for path in files}
    for path, digest in before.items():
        print(path.relative_to(ROOT), digest)
    core = CORE.read_text()
    if proof:
        require(before[CORE] == "d0314e32bc501709a6142f924a24d1587ce17909b4278a366f3e1aa7e7ddea14",
                "expected 48_N16 core")
        helper = PROPOSAL
    else:
        first = core.index("class RetainedProjectionUse {")
        helper = core[first:core.index("\n};", first) + 3]
        start = core.index("const opt::Contributions projection_contributions;")
        discard = core.index('projection_contributions.discard("projection_discarded");', start)
        end = core.index("opt::reject(F::SavefeProjection", discard)
        require("const RetainedProjectionUse retained_projection_use;" in core[start:discard]
                and "retained_projection_use.discard();" in core[discard:end], "projection scope")
    pcg = PCG.read_text()
    constructor = pcg[pcg.index("struct RetainedAttempt {"):pcg.index("    bool inconsistent() const")]
    use = pcg[pcg.index("        retained.accepted = true;"):]
    use = use[:use.index("#endif")]
    code = ('#include "retained_fe_codes.hpp"\n#include "reduced_schur_pcg_entry.hpp"\n'
            '#include <cstdio>\n#include <cstdlib>\n#include <new>\n'
            'namespace hdfe::v11 {\n' + helper + '\n}\n'
            'namespace hdfe::detail {\n' + constructor + '};\n'
            'void publish_local_use(RetainedAttempt& retained) {\n' + use + '}\n}\n' + DRIVER)
    source = out / "projection.cpp"
    with source.open("x") as f:
        f.write(code)
    tmp = out / "tmp"
    tmp.mkdir()
    env = environment(tmp)
    exe = out / "projection"
    subprocess.run(["g++", *FLAGS, '-DXHDFE_STATA_BUILD_CPU="native"', str(source), "-o", str(exe)],
                   env=env, check=True)
    print(source.name, sha(source), exe.name, sha(exe))
    result = subprocess.run([exe], capture_output=True, text=True, env=env)
    require(result.returncode == 0 and result.stdout.startswith("PASS "), result.stderr.strip())
    profiles = result.stderr.splitlines()
    require(len(profiles) % 2 == 0 and profiles, "missing attempts")
    for first, retry in zip(profiles[::2], profiles[1::2]):
        require("attempt=1 retry=0 direct=1 tables=1 declined=0" in first and "accepted=1" in first
                and "attempt=2 retry=1 direct=0 tables=0 declined=2" in retry, "offer repeated")
    require(all(sha(path) == digest for path, digest in before.items()), "sources changed")
    require(not any(tmp.iterdir()), "compiler temporaries")
    print(result.stdout.strip(), "offers", len(profiles)//2, "repeat_offers=0")


def session(package, folder, abandon):
    folder.mkdir()
    tmp = folder / "tmp"
    tmp.mkdir()
    env = environment(tmp)
    env.update(HOME=str(folder), XHDFE_TEST_SAVEFE_PROJECTION_ABANDON=str(abandon))
    cmd = ["/usr/local/stata/stata-mp", "-q", "-b", "do", DO, package]
    with (folder / "stdout.txt").open("xb") as stdout, (folder / "stderr.txt").open("xb") as stderr:
        result = subprocess.run(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
    logs = list(folder.glob("*.log"))
    require(result.returncode == 0 and len(logs) == 1 and not any(tmp.iterdir()), "Stata exit or files")
    log = logs[0].read_text(errors="replace")
    require(log.splitlines().count("PROJ PASS") == 1 and not re.search(r"(?m)^\s*r\(\d+\);", log),
            "incomplete Stata run")
    trace = (folder / "stderr.txt").read_text(errors="replace")
    calls = re.split(r"(?m)^plugin_profile label=select_observations ", trace)[1:]
    require(len(calls) == len(ARMS), "profile boundaries")
    signatures = {}
    for arm, call in zip(ARMS, calls):
        require(log.splitlines().count(f"PROJ {arm} PASS") == 1, arm + " missing marker")
        profiles = [line for line in call.splitlines() if line.startswith("cpu_profile label=retained_fe_codes ")]
        if arm == "off":
            require(not profiles, "disabled offer")
        else:
            verified = 0 if arm == "default" else 2
            expected = ("cpu_profile label=retained_fe_codes attempt=1 retry=0 direct=1 tables=1 "
                        f"declined=0 verified={verified} failed=0 accepted=1")
            require(profiles == [expected], arm + " first attempt")
        for name in ("reduced_pcg", "savefe_projection"):
            pattern = rf"(?m)^PROJ {arm} {name} attempts=\s*(\d+) rejected=\s*(\d+) used=\s*(\d+)$"
            require(re.findall(pattern, log) == [("1", str(abandon), str(1-abandon))], arm + " " + name)
        settings = re.findall(rf"(?m)^PROJ {arm} settings (.*)$", log)
        require(len(settings) == 1, arm + " settings")
        values = dict(item.split("=") for item in settings[0].split())
        actual = values.pop("retained_fe_codes", None)
        target = None if arm == "default" else "consulted" if arm == "off" else "used"
        if abandon and package != FROZEN and arm in ("command", "session"):
            target = "consulted"
        require(actual == target, f"{arm} expected {target}, got {actual}")
        words = (folder / f"words_{arm}.txt").read_bytes()
        require(len(words.splitlines()) == 4 and all(words.splitlines()), arm + " incomplete aggregate")
        signatures[arm] = (words, values)
        print(folder.name, arm, "abandon", abandon, "outcome", actual, "sha256", hashlib.sha256(words).hexdigest())
    return signatures


def stata(out, package):
    packages = [FROZEN] if package == FROZEN else [FROZEN, package]
    before = {DO: sha(DO)}
    for path in packages:
        require(ROOT in path.parents, "package outside checkout")
        for file in ("xhdfe.ado", "_xhdfe_optsettings.ado", "xhdfe.plugin"):
            p = path / file
            require(p.is_file() and p.resolve().parent == path, "package file")
            before[p] = sha(p)
    manifest = FROZEN.parent / "SHA256SUMS"
    require(sha(manifest) == "4adae5af46574c5e0dd7210e480d3575d79f0707a829e7def95395a891fa230e",
            "frozen 5C manifest")
    expected = {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}
    require(all(before[p] == expected["stata/" + p.name] for p in before if p.parent == FROZEN),
            "frozen 5C files")
    for path, digest in before.items():
        print(path.relative_to(ROOT), digest)
    for arm in (0, 1):
        baseline = session(FROZEN, out / f"5C_{arm}", arm)
        if package != FROZEN:
            current = session(package, out / f"current_{arm}", arm)
            require(current == baseline, f"abandon={arm} aggregate or unrelated diagnostics changed")
    require(all(sha(path) == digest for path, digest in before.items()), "package changed")
    print("5C LEAK DETECTED" if package == FROZEN else "STATA PASS")


def main():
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


if __name__ == "__main__":
    main()

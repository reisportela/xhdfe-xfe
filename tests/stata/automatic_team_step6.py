"""Synthetic Linux Stata/MP contract for automatic teams and both GNU sorts.

Run python3 -B tests/stata/automatic_team_step6.py with at least 24 CPUs and
a 16-processor MP licence. Inherits the selected OpenMP library. Each session
checks the plugin's ICV guard, a real fit error and the following fit. It
does not independently inspect the runtime's internal control variables.
"""

from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "stata"
STATA = Path("/usr/local/stata/stata-mp")
FILES = ("xhdfe.ado", "_xhdfe_optsettings.ado", "xhdfe.plugin")
# Fit team, not the largest team over all phases of the command.
TEAMS = {"base": 16, "small": 8, "wide": 16, "column": 16, "explicit": 24,
         "small24": 24, "wide24": 24, "column24": 24, "serial": 1, "two": 2}
SORTS = {"wide": "team", "wide24": "team", "two": "team",
         "column": "column_reader", "column24": "column_reader", "serial": "column_reader"}

SCRIPT = r"""
version 16
clear all
set more off
set linesize 255
set processors 16
local package : environment STEP6_ADO
local omp : environment OMP_NUM_THREADS
local expected : environment STEP6_OMP
assert "`omp'" == "`expected'" & c(processors_mach) >= 24
adopath ++ "`package'"
foreach f in xhdfe.ado _xhdfe_optsettings.ado xhdfe.plugin {
    quietly findfile `f'
    assert "`r(fn)'" == "`package'/`f'"
}
assert "$XHDFE_OPTSETTINGS" == "" & "$XHDFE_PLUGIN_PATH_INTERNAL" == ""

program define step6
    args name team
    local id worker
    if inlist("`name'", "wide", "wide24", "two", "column", "column24", "serial") local id wide
    local column = inlist("`name'", "column", "column24", "serial")
    if `column' local read parallel_read(off)
    if `team' == 24 local options numthreads(24)
    if `team' == 1 local options maxthreads(1)
    if `team' == 2 local options defaultthreads(2)
    local small = inlist("`name'", "small", "small24")
    if `small' local subset in 1/216000
    quietly xhdfe y x1 x2 `subset', absorb(`id' firm year) vce(cluster `id') `options' ///
        gpubackend(cpu) optsettings(profile_cpu(on) reduced_pcg_trace(1) `read') notable noheader nofootnote
    assert "`e(cmd)'" == "xhdfe" & e(converged) == 1 & e(precision_certified) == 1
    assert e(openmp_enabled) == 1 & e(gpu_used) == 0 & "`e(gpu_backend)'" == "cpu"
    assert "`e(opt_diagnostic_scope)'" == "conventional"
    assert e(threads_requested) == cond(`team'==24,24,0) & e(threads_effective) == `team'
    assert e(thread_capacity) == c(processors_mach)
    local peak = cond(`team'==8,16,`team')
    assert e(threads_used) == `peak' & inrange(e(parallel_workers_active),min(2,`peak'),`peak')
    if `column' assert e(read_parallel) == 0
    tempname m h
    matrix `m' = e(opt_tuning)
    foreach k in fit_team_resolved fit_team_observed fit_workers_observed ///
        fused_read_team_observed read_workers_observed selection_team_observed ///
        selection_workers_observed wide_reader_team_observed wide_reader_workers_observed {
        local row = rownumb(`m', "`k'")
        assert !missing(`row')
        local `k' = `m'[`row',1]
    }
    assert `fit_team_resolved' == `team' & `fit_team_observed' == `team'
    assert inrange(`fit_workers_observed',min(2,`team'),`team')
    if `small' {
        assert `selection_team_observed' == `peak' & inrange(`selection_workers_observed',2,`peak')
    }
    else if !`column' {
        assert `fused_read_team_observed' == `team' & inrange(`read_workers_observed',2,`team')
    }
    if "`id'" == "wide" & !`column' {
        assert `wide_reader_team_observed' == `team' & inrange(`wide_reader_workers_observed',2,`team')
    }
    local rows = cond(`small',216000,1440000)
    assert e(N) == `rows'
    assert e(sample) == (_n <= `rows')
    file open `h' using "`name'.txt", write text
    local scalars : e(scalars)
    foreach s of local scalars {
        file write `h' "`s' " %21x (e(`s')) _n
    }
    local matrices : e(matrices)
    foreach a of local matrices {
        matrix `m' = e(`a')
        local rn : rowfullnames `m'
        local cn : colfullnames `m'
        file write `h' "rows_`a' `rn'" _n "cols_`a' `cn'" _n
        forvalues i = 1/`=rowsof(`m')' {
            forvalues j = 1/`=colsof(`m')' {
                file write `h' "`a'[`i',`j'] " %21x (`m'[`i',`j']) _n
            }
        }
    }
    tempvar pos
    quietly generate double `pos' = _n if e(sample)
    quietly summarize `pos', meanonly
    file write `h' "sample_n " %21x (r(N)) _n "sample_sum " %21x (r(sum)) _n
    foreach p in 67108859 66999997 {
        quietly replace `pos' = mod(_n^2,`p') if e(sample)
        quietly summarize `pos', meanonly
        file write `h' "sample_`p' " %21x (r(sum)) _n
    }
    file write `h' "complete" _n
    file close `h'
    display "STEP6_FIT `name' " e(threads_effective) " " e(threads_used)
end

set seed 20261225
quietly set obs 1440000
quietly generate long worker = ceil(_n/12)
quietly generate int year = mod(_n-1,12) + 1
quietly generate int firm = mod(worker-1,12000) + 1
quietly replace firm = mod(firm + mod(worker,97),12000) + 1 if mod(worker,5)==0 & year>6
quietly generate double wide = 3e9 + 7919 * mod(137*worker,120000)
assert wide > 2147483647
quietly count if wide < wide[_n-1] & _n>1
assert r(N)>0
quietly generate double x1 = rnormal()
quietly generate double x2 = rnormal()
quietly generate double y = x1 - .5*x2 + rnormal()/3 + mod(firm,97)/97 + rnormal()
quietly generate long pair = ceil(_n/2)
quietly generate int period = mod(pair,12) + 1
quietly generate int member = mod(pair*137 + mod(_n,2)*257 + floor(pair/19),4001) + 1
quietly generate double invalid = mod(_n,2)
@FITS@

* A deliberate failure in the core after reading the inputs.
capture noisily xhdfe invalid worker in 1/200000, absorb(period member) group(pair) individual(member) ///
    aggregation(mean) absorptionmethod(lsmr) numthreads(24) gpubackend(cpu) optsettings(profile_cpu(on))
local rc = _rc
assert `rc' == 198 & "`e(cmd)'" == ""
display "STEP6_ERROR " `rc'
step6 again 16

assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "`package'/xhdfe.plugin"
tempname maps
file open `maps' using "/proc/self/maps", read text
file read `maps' line
local loaded 0
while !r(eof) {
    if strpos(`"`line'"', " `package'/xhdfe.plugin") local loaded 1
    if regexm(`"`line'"', "(/[^ ]*/lib(gomp|nvomp|omp|iomp5)[.]so[.0-9]*)$") {
        local lib = regexs(1)
        assert "`runtime'" == "" | "`runtime'" == "`lib'"
        local runtime "`lib'"
    }
    file read `maps' line
}
file close `maps'
assert `loaded' & "`runtime'" != ""
display "STEP6_RUNTIME `runtime'"
display "STEP6_PASS"
"""


def require(ok, message):
    if not ok:
        raise SystemExit(f"FAIL {message}")


def results(path):
    lines = path.read_text().splitlines()
    require(lines[-1:] == ["complete"], f"incomplete results in {path}")
    values = dict(line.split(" ", 1) for line in lines[:-1])
    keys = {"b[1,1]", "V[1,1]", "N", "iterations", "precision_certified", "converged",
            "threads_effective", "threads_used", "sample_n", "sample_sum",
            "sample_67108859", "sample_66999997"}
    require(keys <= values.keys() and len(values) == len(lines) - 1, f"invalid results in {path}")
    # Elapsed time is not a fitted quantity.
    values.pop("auto_retry_elapsed_seconds", None)
    return values


def compare(left, right, case):
    changes = sum(left.get(k) != right.get(k) for k in left.keys() | right.keys())
    require(not changes, f"{case} changed {changes} fields")
    print(case, "fields", len(left), "differences", changes)


def check_sort(trace, name, team):
    path = SORTS[name]
    def fields(label):
        prefix = f"plugin_profile label={label} what=fes "
        rows = [line for line in trace.splitlines() if line.startswith(prefix)]
        require(len(rows) == 1, f"{name} expected one {label} trace")
        return dict(re.findall(r"(\w+)=(\S+)", rows[0]))

    read = fields("wide_id_read")
    require(read["path"] == path, f"{name} unexpected wide reader")
    if path == "team":
        require("label=code_fes_dense_team ms=" in trace and
                int(read["team"]) == int(read["rank_team"]) == team, f"{name} parallel ranking")
        sort = read
    else:
        require("label=code_fes_dense ms=" in trace, f"{name} column ranking")
        sort = fields("wide_id_sort")
    workers = int(sort["sort_workers"])
    require(sort["path"] == path and int(sort["sort_team"]) == team and min(2, team) <= workers <= team,
            f"{name} incorrect sort team or active workers")
    print(name, "path", path, "sort team", team, "active", workers)


def run(output, omp):
    child = output / ("num4" if omp else "clean")
    child.mkdir()
    tmp = child / "tmp"
    tmp.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))}
    if omp:
        env["OMP_NUM_THREADS"] = omp
    env.update(STEP6_ADO=str(PACKAGE), STEP6_OMP=omp, TMPDIR=str(tmp), STATATMP=str(tmp))
    with (child / "stdout").open("xb") as out, (child / "stderr").open("xb") as err:
        proc = subprocess.run([STATA, "-q", "-b", "do", output / "step6.do"], cwd=child, env=env,
                              stdin=subprocess.DEVNULL, stdout=out, stderr=err)
    require(proc.returncode == 0 and not any(tmp.iterdir()), f"{child.name} exit or temporary files")
    log = (child / "step6.log").read_text(errors="replace")
    profile = (child / "stderr").read_text(errors="replace")
    combined = log + "\n" + profile + "\n" + (child / "stdout").read_text(errors="replace")
    require(not re.search(r"(?m)^\s*r\(\d+\);", combined) and
            "OpenMP thread controls were not restored" not in combined and
            re.search(r"(?m)^STEP6_PASS\s*(?:\.\s*)?end of do-file\s*\Z", log),
            f"{child.name} Stata failure or missing completion marker")
    require(log.splitlines().count("STEP6_ERROR 198") == 1 and
            "y is not constant within group_ids" in combined, f"{child.name} missing deliberate error")
    runtime = re.findall(r"(?m)^STEP6_RUNTIME (.+)$", log)
    require(len(runtime) == 1 and Path(runtime[0]).is_file(), "OpenMP runtime not identified")
    print(child.name, "runtime", runtime[0], sha256(Path(runtime[0]).read_bytes()).hexdigest())
    teams = {**TEAMS, "again": 16}
    fits = re.findall(r"(?m)^STEP6_FIT (\w+)\s+(\d+)\s+(\d+)$", log)
    require(fits == [(k, str(v), str(16 if v == 8 else v)) for k, v in teams.items()],
            f"{child.name} unexpected observed teams")
    traces = profile.split("plugin_profile label=plugin_total ms=")
    require(len(traces) == len(teams) + 1, f"{child.name} unexpected completed fits")
    values = {}
    for (name, team), trace in zip(teams.items(), traces):
        # The controlled group error also reaches read_total, just before the final fit.
        require(trace.count("label=read_total ms=") == (2 if name == "again" else 1), f"{name} input reads")
        if name in SORTS:
            check_sort(trace, name, team)
        values[name] = results(child / f"{name}.txt")
    compare(values["base"], values["again"], f"{child.name} after error")
    return runtime[0], values


def main():
    build = ROOT / "build"
    require(build.is_dir() and build.resolve() == build, "need a local build directory")
    output = Path(tempfile.mkdtemp(prefix="automatic_team_step6_", dir=build))
    print("Receipts", output, flush=True)
    files = [PACKAGE / name for name in FILES]
    require(all(p.is_file() and p.resolve() == p for p in files), "require local Stata package files")
    hashes = {p: sha256(p.read_bytes()).hexdigest() for p in files}
    for path, digest in hashes.items():
        print(path, digest)
    calls = "\n".join(f"step6 {name} {team}" for name, team in TEAMS.items())
    with (output / "step6.do").open("x") as script:
        script.write(SCRIPT.replace("@FITS@", calls))
    library, clean = run(output, "")
    other, num4 = run(output, "4")
    require(other == library and hashes == {p: sha256(p.read_bytes()).hexdigest() for p in files},
            "runtime or package changed")
    for name in clean:
        compare(clean[name], num4[name], name)
    print("AUTOMATIC_TEAM_STEP6_PASS")


if __name__ == "__main__":
    main()

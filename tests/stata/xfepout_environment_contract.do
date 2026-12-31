* Pre-release corrections (package H, 15dec2026): the XHDFE_* variables of the process act on xfepout only with
* compatibility(environment); with compatibility(stata), the default, the call takes its settings from its options
* alone (RuntimeControls in the plugin, as xhdfe's optsettings()), and the environment is left as it was. Synthetic
* data; run by xfepout_environment_contract.sh, one fresh session per leg. Legs:
*   mixed   XHDFE_ABSORPTION_CACHE=env.bin (a file variable), XHDFE_GPU_BACKEND=cuda (a route variable) and
*           XHDFE_PROFILE_CPU=1 (the ado's profile lines) are set. In one session, alternating: a plain call writes
*           no file, never requests the GPU (e(gpu_status_code) 0) and prints no profile line; a call with
*           compatibility(environment) writes the file (gpubackend(cpu)) or requests the GPU (no gpubackend():
*           e(gpu_status_code) not 0, and e(gpu_attempted) 1 when a CUDA device is visible); the file is erased
*           between the stages. Then the six dedicated options (the absorption cache, the FE-structure cache and the
*           mobility profile, each with its mode) in each mode: the three files written, env.bin not. The variables
*           are unchanged at the end, and the plain calls give the bits of the clean leg.
*   clean   no such variable: the two modes in one session, with the same bits; compat(stata) spelled short;
*           compatibility(other) refused with r(198).
*   stale   a package folder with this ado and an xfepout.plugin without the capability: r(498), no estimates and
*           no new variable.
* The key of the absorption cache (package H, A1, 16dec2026): by default it is the key of version 1.14.10 (and of
* compatibility(environment)) when no XHDFE_ variable enters it. The two legs name the method: since 2.44.0 a call that
* names none, or auto, takes another route and has a key of its own. The fourth argument names a file.
*   vwrite  a plain CPU call writes the entry <stem>.bin (abscachemode(write)); its partialled variables go to
*           <stem>.dta.
*   vread   in another session, with the other package, the same call reads <stem>.bin with abscachemode(auto) and
*           must give the bits of <stem>.dta (the runner checks that the entry was not rewritten).
*   cachefile  tests/stata/part1/xfepout-cache.do (its path), whose compatibility leg runs only without such
*           variables: XFEPOUT_CACHE_COMPATIBILITY_PASS.
* Markers: XEC_STAGE <n> <mode> before each stage (the runner reads the profile lines between them),
* XEC_SIGNATURE <leg> <signature of the partialled variables of a plain CPU call>, XEC_PASS <leg> at the end.
*   do xfepout_environment_contract.do <package stata dir> <leg> <cuda 0|1> [<stem or path>]
* The package comes as an argument: a variable XHDFE_STATA_ADOPATH would itself be one of those variables.
args package leg cuda extra
version 16
clear all
set more off
set linesize 255
set processors 4
adopath ++ "`package'"
quietly findfile xfepout.ado
assert "`r(fn)'" == "`package'/xfepout.ado"
set seed 20261215
set obs 4000
generate int a = 1 + mod(_n, 50)
generate int b = 1 + floor(40*runiform())
generate double x1 = rnormal() + a/50
generate double x2 = rnormal() + b/40
generate double y = x1 - .5*x2 + sin(a) + cos(b) + rnormal()
* The route variable needs a call without gpubackend(); gpubackend(cpu) pins the CPU elsewhere.
local call xfepout y x1 x2, absorb(a b) numthreads(2)
local cache : environment XHDFE_ABSORPTION_CACHE
local route : environment XHDFE_GPU_BACKEND
local profile : environment XHDFE_PROFILE_CPU

capture program drop xec_signature
program define xec_signature
    args stub
    quietly _datasignature `stub'y `stub'x1 `stub'x2, nonames
    c_local signature `r(datasignature)'
end
* A plain call: neither variable acts.
capture program drop xec_plain
program define xec_plain
    args cache
    assert e(gpu_status_code) == 0 & e(gpu_attempted) == 0 & e(gpu_used) == 0
    capture confirm file "`cache'"
    assert _rc == 601
end

if "`leg'" == "mixed" {
    assert "`cache'" == "env.bin" & "`route'" == "cuda" & "`profile'" == "1"
    display "XEC_STAGE 1 stata"
    `call' generate(p_)
    xec_plain "`cache'"
    xec_signature p_
    display "XEC_SIGNATURE `leg' `signature'"
    display "XEC_STAGE 2 environment"
    `call' generate(q_) gpubackend(cpu) compatibility(environment)
    confirm file "`cache'"
    erase "`cache'"
    display "XEC_STAGE 3 environment"
    `call' generate(r_) compatibility(environment)
    display "XEC_ROUTE gpu_status_code=" e(gpu_status_code) " gpu_attempted=" e(gpu_attempted) " gpu_used=" e(gpu_used)
    assert e(gpu_status_code) != 0
    if `cuda' assert e(gpu_attempted) == 1
    capture erase "`cache'"
    display "XEC_STAGE 4 stata"
    `call' generate(s_) compatibility(stata)
    xec_plain "`cache'"
    foreach v in y x1 x2 {
        assert s_`v' == p_`v'
    }
    display "XEC_STAGE 5 environment"
    `call' generate(t_) gpubackend(cpu) compatibility(environment)
    confirm file "`cache'"
    erase "`cache'"
    display "XEC_STAGE 6 stata"
    `call' generate(u_)
    xec_plain "`cache'"
    display "XEC_STAGE 7 options"
    foreach mode in stata environment {
        `call' gpubackend(cpu) generate(o_`mode'_) compatibility(`mode') ///
            absorptioncache("opt_abs_`mode'.bin") abscachemode(write) ///
            fescache("opt_fe_`mode'.bin") fecachemode(write) ///
            mobfile("opt_mob_`mode'.txt") mobilityprofile
        foreach f in opt_abs_`mode'.bin opt_fe_`mode'.bin opt_mob_`mode'.txt {
            confirm file "`f'"
        }
        capture confirm file "`cache'"
        assert _rc == 601
    }
    display "XEC_STAGE 8 end"
    foreach name in XHDFE_ABSORPTION_CACHE XHDFE_GPU_BACKEND XHDFE_PROFILE_CPU {
        local now : environment `name'
        display "XEC_ENVIRONMENT `name'=`now'"
    }
    local now : environment XHDFE_ABSORPTION_CACHE
    assert "`now'" == "`cache'"
    local now : environment XHDFE_GPU_BACKEND
    assert "`now'" == "`route'"
    local now : environment XHDFE_PROFILE_CPU
    assert "`now'" == "`profile'"
}
else if "`leg'" == "clean" {
    assert "`cache'" == "" & "`route'" == "" & "`profile'" == ""
    `call' generate(p_)
    `call' generate(q_) compatibility(environment)
    `call' generate(r_) compat(stata)
    foreach v in y x1 x2 {
        assert q_`v' == p_`v' & r_`v' == p_`v'
    }
    xec_signature p_
    display "XEC_SIGNATURE `leg' `signature'"
    capture noisily `call' generate(s_) compatibility(other)
    assert _rc == 198
    capture confirm variable s_y
    assert _rc == 111
}
else if "`leg'" == "stale" {
    capture noisily `call' generate(p_)
    assert _rc == 498 & "`e(cmd)'" == ""
    capture confirm variable p_y
    assert _rc == 111
}
else if "`leg'" == "vwrite" {
    `call' generate(v_) gpubackend(cpu) absorptionmethod(symmetric-gauss-seidel) ///
        absorptioncache("`extra'.bin") abscachemode(write)
    confirm file "`extra'.bin"
    keep v_y v_x1 v_x2
    save "`extra'.dta"
}
else if "`leg'" == "vread" {
    `call' generate(v_) gpubackend(cpu) absorptionmethod(symmetric-gauss-seidel) ///
        absorptioncache("`extra'.bin") abscachemode(auto)
    cf v_y v_x1 v_x2 using "`extra'.dta"
}
else if "`leg'" == "cachefile" {
    do "`extra'"
}
else exit 198
display "XEC_PASS `leg'"

* group() with individual() and aggregation(sum), without regressors, when the individual effects do not contain the constant
* (28dec2026). No parameter is left: the fit has only the absorbed effects, as absorb(id#c.z) without regressors and as the
* same command with noconstant. It stopped with r(504), because a missing constant was posted. The reference is regress on the
* membership columns, without the constant.
*   exact     thirty teams with the answers 30, 28, 2, 15 and 75
*   fits      a larger design with weights, variances and options, against regress
*   form      no e(b), e(V) or _cons: every result is the one of the call with noconstant
*   after     replay, predict and estat
* Arguments: cpu (default) or cuda. XHDFE_STATA_ADOPATH names the folder of the package and TEST_THREADS the threads.
version 16
args backend
clear all
set more off
set linesize 200
if ("`backend'" == "") local backend cpu
local adopath : environment XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xhdfe
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global NR_OPTS group(team) individual(worker) aggregation(sum) numthreads(`threads') gpubackend(`backend')
global NR_GPU = "`backend'" == "cuda"
global XHDFE_OPTSETTINGS

* nr_near <x> <reference> <limit> <what>: relative beyond one, absolute below
program define nr_near
    args got reference limit what
    if (`got' >= . | abs(`got' - `reference') > `limit' * max(1, abs(`reference'))) {
        display as error "`what': " %21.15g `got' " against " %21.15g `reference'
        exit 9
    }
end

* ---------------------------------------------------------------- exact
* Teams {1}, {2} and {1, 2}, with y = 1, 2, 1, 2, ...
quietly set obs 30
generate int team = _n
generate byte both = mod(_n, 3) == 0
generate double y = 1 + mod(_n, 2)
generate double z = cos(_n)
quietly expand 1 + both
quietly bysort team: generate byte worker = cond(both, _n, mod(team, 3))
quietly xhdfe y, absorb(worker) $NR_OPTS
assert e(gpu_used) == $NR_GPU & e(N) == 30 & e(df_r) == 28 & e(df_a) == 2 & e(df_m) == 0 & e(report_constant) == 0
nr_near `=e(rss)' 15 1e-12 "exact: rss"
nr_near `=e(tss)' 75 1e-12 "exact: tss"
nr_near `=e(r2)' .8 1e-12 "exact: r2"
nr_near `=e(r2_a)' `=1 - (15 / 28) / (75 / 30)' 1e-12 "exact: r2_a"
display "EXACT"

* ---------------------------------------------------------------- after
* The forms of estat that need e(b) have nothing to read, as after absorb(id#c.z) without regressors.
foreach model in teams slopes {
    capture drop r
    if ("`model'" == "teams") quietly xhdfe y, absorb(worker) residuals(r) $NR_OPTS
    else quietly xhdfe y, absorb(worker#c.z) residuals(r)
    foreach matrix in b V omit_reason {
        capture confirm matrix e(`matrix')
        assert _rc
    }
    quietly xhdfe
    foreach v in xb d residuals {
        capture drop p_`v'
        quietly predict double p_`v' if e(sample), `v'
    }
    // With group(), e(sample) marks one row per team.
    assert p_xb == 0 & p_residuals == r & abs(y - p_d - r) < 1e-12 if e(sample)
    quietly estat ic
    quietly estat summarize y
    capture estat summarize
    assert _rc == 321
}
display "AFTER"

* ---------------------------------------------------------------- fits, form
clear
set seed 2812
quietly set obs 300
generate int team = _n
generate double y = 3 + rnormal()
generate byte n = 1 + mod(_n, 3)
generate double w = 1 + mod(_n, 5) / 2
generate byte cl = 1 + mod(_n, 23)
quietly expand 1 + mod(_n, 4)
quietly bysort team: generate byte worker = 1 + mod(floor(5 * team / 3) + 3 * _n, 12)
forvalues j = 1/12 {
    quietly egen byte m`j' = max(worker == `j'), by(team)
    quietly replace y = y + m`j' * sin(`j')
}
quietly bysort team (worker): generate byte first = _n == 1
foreach call in "|" "|vce(robust)" "|vce(cluster cl)" "[aw=w]|" "[fw=n]|" "[pw=w]|" "[iw=n]|" "|tolerance(1e-12)" "|statstyle(legacy)" ///
    "|dofadjustments(exact)" "|reghdfecompat" "|keepsingletons nowarn" {
    gettoken weights options : call, parse("|")
    if ("`weights'" == "|") local weights
    local options : subinstr local options "|" ""
    capture drop r
    capture drop u
    quietly xhdfe y `weights', absorb(worker) residuals(r) $NR_OPTS `options'
    assert e(gpu_used) == $NR_GPU & e(converged) == 1 & e(report_constant) == 0
    local scalars : e(scalars)
    local matrices : e(matrices)
    foreach s in N rss tss r2 r2_a df_r_unadj df_a {
        scalar x_`s' = e(`s')
    }
    local i 0
    foreach s of local scalars {
        scalar s`++i' = e(`s')
    }
    quietly regress y m1-m12 if first `weights', noconstant
    assert x_N == e(N) & x_df_r_unadj == e(df_r) & x_df_a == 12
    nr_near `=x_rss' `=e(rss)' 1e-9 "`call': rss"
    nr_near `=x_tss' `=e(mss)+e(rss)' 1e-9 "`call': tss"
    nr_near `=x_r2' `=e(r2)' 1e-9 "`call': r2"
    nr_near `=x_r2_a' `=e(r2_a)' 1e-9 "`call': r2_a"
    quietly predict double u, residuals
    quietly replace u = abs(u - r)
    quietly summarize u, meanonly
    nr_near `=r(max)' 0 1e-8 "`call': residuals"

    quietly xhdfe y `weights', absorb(worker) $NR_OPTS `options' noconstant
    assert "`scalars'" == "`: e(scalars)'" & "`matrices'" == "`: e(matrices)'"
    local i 0
    foreach s of local scalars {
        assert s`++i' == e(`s')
    }
}
display "GROUP_SUM_NO_REGRESSORS_CONTRACT PASS"

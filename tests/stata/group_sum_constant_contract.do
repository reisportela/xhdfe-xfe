* The total sum of squares of group() with individual() and aggregation(sum) (28dec2026). The individual effects enter a team as
* a sum and may not contain the constant: the fit has no intercept, and the total is about zero. When the regressors do contain
* it, as a column of ones or every indicator of a factor (ibn.h), the total is about the mean, as in regress and reghdfe. The
* fit with ibn.h took it about zero, and the adjusted R-squared of the fit with ones counted N, not N - 1, degrees of freedom.
* The reference is regress on the membership columns, with the constant when the model contains it and without it otherwise.
*   inside    the regressors contain the constant: e(tss), e(mss), e(r2) and e(r2_a), with weights and variances
*   one       ibn.h and a column of ones with h3 are the same model: the other statistics agree as well
*   leaving   a level of the factor leaves with a team that is dropped as a singleton: the others still contain the constant
*   outside   nothing contains the constant, or only the effects do: as before
*   flat      a y without variation about its mean has no R-squared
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
global GC_OPTS numthreads(`threads') gpubackend(`backend')
global GC_GPU = "`backend'" == "cuda"
global XHDFE_OPTSETTINGS

* gc_near <x> <reference> <limit> <what>: relative beyond one, absolute below
program define gc_near
    args got reference limit what
    if (`got' >= . | abs(`got' - `reference') > `limit' * max(1, abs(`reference'))) {
        display as error "`what': " %21.15g `got' " against " %21.15g `reference'
        exit 9
    }
end

* Ninety teams of up to four of twelve workers, one row per member. h has levels 2 and 3, and k 5, 6 and 7. With `lone', worker
* 13 is alone in a team and nowhere else, and that team alone has level `lone' of l, which is 2*h in the others.
program define gc_data
    args teams lone
    clear
    set seed 2812
    quietly set obs 90
    generate int team = _n
    generate byte size = cond("`teams'" == "pairs", 2, cond("`teams'" == "types", 1 + (mod(_n, 3) == 0), 1 + mod(_n, 4)))
    generate byte h = 2 + mod(floor((_n - 1) / 3), 2)
    generate byte k = 5 + mod(floor((_n - 1) / 7), 3)
    generate byte h2 = h == 2
    generate byte h3 = h == 3
    generate byte ones = 1
    generate double z = rnormal()
    generate double e = rnormal()
    generate byte cl = 1 + mod(_n, 11)
    generate byte n = 1 + mod(_n, 3)
    generate double w = 1 + mod(_n, 5) / 2
    quietly expand size
    quietly bysort team: generate byte worker = 1 + mod(floor(5 * team / 3) + 3 * _n, 12)
    // Workers 1 and 2 alone, and 3 and 4 together: the ones are the sum of 1, 1, .5 and .5 times their columns.
    if ("`teams'" == "types") quietly by team: replace worker = cond(size == 2, 2 + _n, 1 + (mod(team, 3) == 1))
    generate byte l = 2 * h
    if ("`lone'" != "") {
        quietly replace worker = 13 if team == 88
        quietly replace l = `lone' if team == 88
    }
    generate double y = 4 + .7 * h3 + .5 * z + e
    forvalues j = 1/13 {
        quietly egen byte m`j' = max(worker == `j'), by(team)
        quietly replace y = y + m`j' * sin(`j')
    }
    forvalues j = 1/13 {
        quietly generate double a`j' = m`j' / size
    }
end

* gc_check "<regressors>" "<weights>" "<options>" <inside | outside | effects>: one fit against regress
program define gc_check
    args regressors weights options where
    local what `"`regressors' `weights' `options'"'
    local columns = cond(strpos("`options'", "mean"), "a1-a13", "m1-m13")
    if (!strpos("`options'", "aggregation")) local options aggregation(sum) `options'
    foreach v in r r0 used {
        capture drop `v'
    }
    quietly xhdfe y `regressors' `weights', absorb(worker) group(team) individual(worker) residuals(r) $GC_OPTS `options'
    assert e(gpu_used) == $GC_GPU
    // The published vector has an intercept only when the effects contain it.
    assert e(report_constant) == ("`where'" == "effects")
    foreach s in N rss tss mss r2 r2_a df_r_unadj {
        scalar x_`s' = e(`s')
    }
    quietly predict double r0 if e(sample), residuals
    // e(sample) marks one row per team.
    quietly generate byte used = e(sample)
    assert r0 == r if used
    quietly regress y `regressors' `columns' if used `weights', `=cond("`where'" == "outside", "noconstant", "")'
    assert x_N == e(N)
    gc_near `=x_rss' `=e(rss)' 1e-9 "`what': rss"
    gc_near `=x_tss' `=e(mss)+e(rss)' 1e-9 "`what': tss"
    gc_near `=x_mss' `=e(mss)' 1e-9 "`what': mss"
    gc_near `=x_r2' `=e(r2)' 1e-9 "`what': r2"
    // The rank of the memberships is approximate when the effects contain the constant (dofadjustments(exact) computes it).
    local r2_a = 1 - (e(rss) / x_df_r_unadj) / ((e(mss) + e(rss)) / (e(N) - ("`where'" != "outside")))
    if ("`where'" == "inside") local r2_a = e(r2_a)
    gc_near `=x_r2_a' `r2_a' 1e-9 "`what': r2_a"
end

* ---------------------------------------------------------------- inside
gc_data mixed
foreach regressors in "ibn.h" "ibn.h z" "z ibn.h" "ibn.h ibn.k" "i.k ibn.h" "ib1.h z" "ibn.h##c.z" "i(2 3)bn.h" "ones h3" "ones h3 z" "ibn.ones h3" "ones ibn.h z" "ibn.h z ones" {
    gc_check "`regressors'" "" "" inside
}
foreach regressors in "ibn.h z" "ones h3 z" {
    foreach weights in "[aw=w]" "[fw=n]" "[pw=w]" "[iw=n]" {
        gc_check "`regressors'" "`weights'" "" inside
    }
    foreach options in "vce(robust)" "vce(cluster cl)" "noconstant" "statstyle(legacy)" "tolerance(1e-12)" {
        gc_check "`regressors'" "" "`options'" inside
    }
}
display "INSIDE"

* ---------------------------------------------------------------- one
foreach regressors in "ibn.h z" "ones h3 z" {
    quietly xhdfe y `regressors', absorb(worker) group(team) individual(worker) aggregation(sum) $GC_OPTS
    local j = 1 + (strpos("`regressors'", "ones") > 0)
    foreach s in rss tss mss r2 r2_a r2_within r2_a_within tss_within F p ll ll_0 rmse df_r df_a df_m rank N {
        scalar `s'_`j' = e(`s')
    }
}
foreach s in rss tss mss r2 r2_a r2_within r2_a_within tss_within F p ll ll_0 rmse df_r df_a df_m rank N {
    gc_near `=`s'_1' `=`s'_2' 1e-9 "one model: `s'"
}
display "ONE"

* ---------------------------------------------------------------- leaving
foreach lone in 1 5 9 {
    gc_data mixed `lone'
    foreach regressors in "ibn.l" "ibn.l z" "i.k ibn.l" {
        gc_check "`regressors'" "" "" inside
        gc_check "`regressors'" "" "keepsingletons nowarn" inside
    }
    gc_check "i.l z" "" "" outside
}
display "LEAVING"

* ---------------------------------------------------------------- outside
foreach regressors in "h3" "h3 z" "h2 h3" "i.h" "i.h z" "io2.h z" "ibn.h#c.z" "ibn.h#ibn.k" "z" {
    gc_check "`regressors'" "" "" outside
}
gc_check "h3 z" "[aw=w]" "" outside
gc_check "h3 z" "[fw=n]" "" outside
gc_check "ibn.h z" "" "aggregation(mean)" effects
gc_check "h3 z" "" "aggregation(mean)" effects
foreach teams in pairs types {
    gc_data `teams'
    foreach regressors in "ibn.h z" "ones h3 z" "h3 z" "i.h" {
        gc_check "`regressors'" "" "" effects
        gc_check "`regressors'" "[aw=w]" "" effects
    }
}
display "OUTSIDE"

* ---------------------------------------------------------------- flat
gc_data mixed
quietly replace y = 5
quietly xhdfe y ibn.h, absorb(worker) group(team) individual(worker) aggregation(sum) $GC_OPTS
assert e(tss) == 0 & e(rss) < 1e-20 & missing(e(r2)) & missing(e(r2_a))
display "GROUP_SUM_CONSTANT_CONTRACT PASS"

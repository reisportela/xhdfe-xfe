* A regressor that is also the slope variable of an absorbed term, absorb(g##c.z) (28dec2026). The command omitted it by its name
* after the fit. The fit can leave the slope of z out of a level in which z varies, and there its coefficient is identified: the
* residuals were those of the fit with the coefficient, and the published vector had 0 in its place. Now the fit alone decides.
* The one rule of this test: the call with z and the call with a copy of z give the same in everything, bit for bit on the CPU:
* coefficients, constant, covariance, omissions, every scalar of e() but the times, residuals and saved effects. A fit that is
* refused is refused with the same code for both.
*   kept      the slope stays: the fit omits z, also with a level in which z is constant. b and se of q are those of reghdfe
*   dropped   the rank rule drops the slope of every level: it does so when z varies by less than 1e-6 of its size
*   part      the slope is dropped in four groups and stays in the other six: the coefficient of z is the slope of the four
*   forms     other effects and slopes beside, repeated terms, and slopes shared by two effects
*   options   variances, weights, instruments, degrees of freedom, group() and saved effects
*   apart     dropped and part with the effect and its slope as separate terms, absorb(g g#c.z), in both orders, and with the
*             sweeps joined and one term at a time
*   other     z is a multiple of a and a small part of its own: in g##c.(a z) the slope of a leaves that of z out
*   weights   the same, with weights that reach the part of z that is left
*   constant  g#c.(a z), without an intercept: z is constant in each level, and a - z varies
* Arguments: cpu (default) or cuda, and the folder of reghdfe, or else the one in the ado-path. Without reghdfe the comparison
* with it is not made, and the log says so. XHDFE_STATA_ADOPATH names the folder of the package and TEST_THREADS the threads.
version 16
args backend reference
clear all
set more off
set linesize 200
if ("`backend'" == "") local backend cpu
if (`"`reference'"' != "") {
    confirm file `"`reference'/reghdfe.ado"'
    adopath ++ `"`reference'"'
}
local adopath : environment XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xhdfe
capture noisily which reghdfe
global PS_REGHDFE = !_rc
if (!$PS_REGHDFE) display "SKIPPED: the comparison of q with reghdfe, which is not installed"
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global PS_OPTS numthreads(`threads') gpubackend(`backend')
global PS_GPU = "`backend'" == "cuda"
* On the card two runs of one call with slopes differ in the last bits of the numbers, and in the iterations of the sweeps and
* their residuals. For that reason alone the numbers have a limit of 1e-9 there. Names, omissions and degrees of freedom are
* compared exactly on both.
global PS_LIMIT = cond($PS_GPU, 1e-9, 0)
global PS_SWEEPS "^(abs_residual|auto_retry_|fe_recovery_|gpu_absorption_|ic$|iterations$|krylov_|performance_|slope_)"
global XHDFE_OPTSETTINGS

* ps_near <x> <reference> <limit> <what>: relative beyond one, absolute below
program define ps_near
    args got reference limit what
    if (`got' >= . | abs(`got' - `reference') > `limit' * max(1, abs(`reference'))) {
        display as error "`what': " %21.15g `got' " against " %21.15g `reference'
        exit 9
    }
end

* Ten groups of sixteen rows. t and u are orthogonal contrasts of plus and minus one, and z is a centre plus a multiple of t.
* z - centre goes to zc where the rule drops the slope, with one coefficient, and to zk elsewhere, with one per group.
program define ps_data
    args design
    clear
    set seed 2812
    quietly set obs 160
    generate byte g = ceil(_n / 16)
    generate byte h = 1 + mod(floor((_n - 1) / 4), 7)
    generate double t = 2 * mod(_n - 1, 2) - 1
    generate double u = 2 * mod(floor((_n - 1) / 2), 2) - 1
    generate double q = rnormal()
    generate byte big = "`design'" == "dropped" | ("`design'" == "part" & g <= 4)
    generate double wide = cond(big, 1, 8 + g)
    if ("`design'" == "constant") quietly replace wide = 0 if g == 3
    generate double centre = cond("`design'" == "part" | "`design'" == "dropped", 2^22, 40)
    generate double z = centre + wide * t
    generate double zc = cond(big, z - centre, 0)
    generate double zk = cond(big, 0, z - centre)
    generate double copy = z
    generate byte n = 1 + mod(_n, 3)
    generate double w = 1 + mod(_n, 5) / 2
    generate double inst = q + rnormal()
    generate byte cl = 1 + mod(_n, 23)
    generate double y = 5 + 2 * zc + .3 * g * zk + u + .5 * q + .2 * g + rnormal() / 4
end

* Ten groups of sixteen rows again, with orthogonal contrasts of plus and minus one only, so that the sums of the fits are exact.
* z is 2^34 plus zc, whose slope is left out and that has one coefficient, plus zk, whose slope stays, with one per group. With the
* terms apart a fit is refused unless zc is as small as this beside z.
program define ps_exact
    args design
    clear
    quietly set obs 160
    generate byte g = ceil(_n / 16)
    generate byte h = 1 + mod(floor((_n - 1) / 3), 5)
    local half 1
    foreach v in a u v q {
        generate double `v' = 2 * mod(floor((_n - 1) / `half'), 2) - 1
        local half = 2 * `half'
    }
    generate byte left = "`design'" != "part" | g <= 4
    generate double zc = cond(left, 64 * u, 0)
    generate double zk = cond("`design'" == "other", 2^15 * a, cond(left, 0, 2^15 * u))
    generate double z = 2^34 + zc + zk
    generate double copy = z
    generate byte n = 2 + v
    generate double w = n / 2
    generate double inst = q + a * u
    generate byte cl = 1 + mod(_n, 23)
    generate double y = 5 + 3 * a + 7 * zc / 64 + g * zk / 2^15 + v + q / 2
end

* ps_same "<absorb>" "<weights>" "<options>" "<regressors with VAR>": the call with z and the call with copy give the same
program define ps_same
    args absorb weights options regressors
    if ("`regressors'" == "") local regressors VAR q
    local what "`absorb' `weights' `options'"
    // savefe leaves a variable for each effect and each slope of the terms, a repeated term once.
    local terms = subinstr("`absorb'", ", savefe", "", 1)
    local saved 0
    if ("`terms'" != "`absorb'") {
        local terms : list uniq terms
        local saved = wordcount("`terms'") + (length("`terms'") - length(subinstr("`terms'", "##", "", .))) / 2
    }
    foreach name in z copy {
        capture drop r_`name'
        capture drop __hdfe*
        capture drop fe_`name'_*
        local x : subinstr local regressors "VAR" "`name'", all
        quietly xhdfe y `x' `weights', absorb(`absorb') residuals(r_`name') $PS_OPTS `options'
        assert e(gpu_used) == $PS_GPU
        if ($PS_GPU) assert "`e(gpu_backend)'" == "cuda" & "`e(gpu_status)'" == "used"
        matrix b_`name' = e(b)
        matrix V_`name' = e(V)
        matrix o_`name' = e(omit_reason)
        local names_`name' : colfullnames b_`name'
        local names_`name' : subinstr local names_`name' "`name'" "VAR", all
        scalar rss_`name' = e(rss)
        scalar df_r_`name' = e(df_r)
        local scalars : e(scalars)
        local scalars : list sort scalars
        local scalars_`name'
        local k 0
        foreach s of local scalars {
            if (regexm("`s'", "time|elapsed|seconds")) continue
            local scalars_`name' `scalars_`name'' `s'
            scalar ps_`name'_`++k' = e(`s')
        }
        * Saved effects: y is the sum of its parts.
        local effects_`name' 0
        capture unab effects : __hdfe*
        if (!_rc) {
            tempvar parts
            quietly predict double `parts', xb
            quietly replace `parts' = y - `parts' - r_`name'
            foreach effect of local effects {
                local slope : variable label `effect'
                local slope = cond(strpos("`effect'", "Slope"), substr("`slope'", strpos("`slope'", "#c.") + 3, .), "1")
                quietly replace `parts' = `parts' - `effect' * `slope'
                local ++effects_`name'
                quietly generate double fe_`name'_`effects_`name'' = `effect'
            }
            quietly replace `parts' = abs(`parts')
            quietly summarize `parts', meanonly
            ps_near `=r(max)' 0 1e-5 "`what' `name': parts of y"
        }
        if (`effects_`name'' != `saved') {
            display as error "`what' `name': `effects_`name'' saved variables, and not `saved'"
            exit 9
        }
    }
    assert "`names_z'" == "`names_copy'" & "`scalars_z'" == "`scalars_copy'"
    assert mreldif(o_z, o_copy) == 0 & mreldif(b_z, b_copy) <= $PS_LIMIT & mreldif(V_z, V_copy) <= $PS_LIMIT
    local k 0
    foreach s of local scalars_z {
        local ++k
        if (scalar(ps_z_`k') == scalar(ps_copy_`k')) continue
        if ($PS_GPU & !inlist("`s'", "N", "df_a", "df_m", "df_r", "rank")) {
            if (!regexm("`s'", "$PS_SWEEPS")) ps_near `=ps_z_`k'' `=ps_copy_`k'' $PS_LIMIT "`what': e(`s')"
            continue
        }
        display as error "`what': e(`s') " %21x scalar(ps_z_`k') " and " %21x scalar(ps_copy_`k')
        exit 9
    }
    local pairs r_z r_copy
    forvalues k = 1/`saved' {
        local pairs `pairs' fe_z_`k' fe_copy_`k'
    }
    while ("`pairs'" != "") {
        gettoken first pairs : pairs
        gettoken second pairs : pairs
        assert missing(`first') == missing(`second')
        tempvar gap
        quietly generate double `gap' = abs(`first' - `second')
        quietly summarize `gap', meanonly
        ps_near `=r(max)' 0 $PS_LIMIT "`what': `first' and `second'"
    }
end

* ps_refused "<absorb>" "<weights>" "<options>": with either name the call is refused with r(498) and leaves no estimates. The
* limit of iterations only shortens the refusal.
program define ps_refused
    args absorb weights options
    foreach name in z copy {
        capture drop r_`name'
        capture xhdfe y `name' q `weights', absorb(`absorb') residuals(r_`name') $PS_OPTS maxiter(2000) `options'
        local rc = _rc
        if (`rc' != 498 | "`e(cmd)'" != "") {
            display as error "`absorb' `weights' `options' `name': r(`rc'), and not r(498)"
            exit 9
        }
    }
end

* ps_is <z | o.z> [<coefficient> <rss> <df_r>]: the name of the first column of the last fit, its coefficient and the statistics
program define ps_is
    args name value rss df_r
    assert "`: word 1 of `: colfullnames b_z''" == "`name'" & (o_z[1,1] == 0) == ("`name'" == "z")
    if ("`name'" == "o.z") assert b_z[1,1] == 0 & V_z[1,1] == 0
    if ("`value'" != "") ps_near `=b_z[1,1]' `value' 1e-8 "coefficient of z"
    if ("`rss'" != "") ps_near `=rss_z' `rss' 1e-12 "rss"
    if ("`df_r'" != "") assert df_r_z == `df_r'
end

* ps_regress "<other effects>" "<weights>" "<options>" "<what>" <counted>: the last fit of z against regress. Terms apart count
* the slopes that the fit left out, `counted' of them, in the degrees of freedom, with either name.
program define ps_regress
    args effects weights options what counted
    if ("`counted'" == "") local counted 0
    quietly regress y zc q i.g i.g#c.zk `effects' `weights', `options'
    ps_near `=b_z[1,1]' `=_b[zc]' 1e-8 "`what': b"
    ps_near `=sqrt(V_z[1,1] * df_r_z / e(df_r)) / _se[zc]' 1 1e-7 "`what': se"
    ps_near `=rss_z' `=e(rss)' 1e-9 "`what': rss"
    assert df_r_z == e(df_r) - `counted'
end

* ps_reghdfe "<absorb>" "<weights>": q in the last fit of z against reghdfe. The standard error is compared as it is: both count
* the same degrees of freedom.
program define ps_reghdfe
    args absorb weights
    if (!$PS_REGHDFE) exit
    quietly reghdfe y z q `weights', absorb(`absorb') tolerance(1e-12)
    ps_near `=b_z[1,2]' `=_b[q]' 1e-8 "`absorb' `weights': q"
    ps_near `=sqrt(V_z[2,2]) / _se[q]' 1 1e-7 "`absorb' `weights': se of q"
    assert df_r_z == e(df_r)
end

* ---------------------------------------------------------------- kept
foreach design in kept constant {
    ps_data `design'
    foreach absorb in "g##c.z" "g##c.z h" "g##c.z, savefe" "g g#c.z" "g#c.z g" {
        * The card takes separate terms one at a time, and refuses these two fits.
        if ($PS_GPU & inlist("`absorb'", "g g#c.z", "g#c.z g")) {
            ps_refused "`absorb'"
            continue
        }
        ps_same "`absorb'"
        ps_is o.z
        if (!strpos("`absorb'", "savefe")) ps_reghdfe "`absorb'"
    }
    ps_same "g##c.z" "[aw=w]"
    ps_is o.z
    ps_reghdfe "g##c.z" "[aw=w]"
}
display "KEPT"

* ---------------------------------------------------------------- dropped, part
foreach design in dropped part {
    ps_data `design'
    foreach savefe in "" ", savefe" {
        ps_same "g##c.z`savefe'"
        ps_is z
        ps_regress "" "" "" "`design' g##c.z`savefe'"
        ps_same "g##c.z h`savefe'"
        ps_regress "i.h" "" "" "`design' g##c.z h`savefe'"
        ps_same "g##c.z g##c.z`savefe'"
        ps_regress "" "" "" "`design' g##c.z twice`savefe'"
    }
    // Slopes of z in both effects need thousands of iterations when some of them stay.
    local shared = cond("`design'" == "dropped", `""g##c.z h##c.z""', "")
    foreach absorb in "g##c.(z u)" "h##c.u g##c.z" `shared' {
        ps_same "`absorb'"
    }
    display "FORMS `design'"

    ps_same "g##c.z" "" "vce(cluster cl)"
    ps_regress "" "" "vce(cluster cl)" "`design' cluster"
    foreach weight in "[aw=w]" "[fw=n]" {
        ps_same "g##c.z" "`weight'"
        ps_regress "" "`weight'" "" "`design' `weight'"
    }
    ps_same "g##c.z" "[pw=w]"
    ps_regress "" "[pw=w]" "" "`design' [pw=w]"
    ps_same "g##c.z" "" "dofadjustments(none)"
    ps_same "g##c.z h" "" "" "q VAR i.cl"
    ps_same "g##c.z" "" "endogenous(q) instruments(inst)"
    generate int row = _n
    quietly expand 2
    ps_same "g##c.z h" "" "group(row)"
    display "OPTIONS `design'"
}

* ---------------------------------------------------------------- apart
foreach design in dropped part {
    ps_exact `design'
    ps_same "g##c.z"
    ps_regress "" "" "" "`design' exact g##c.z"
    * The card takes the slopes one at a time: when z keeps its slope in some levels, it refuses all of these.
    local run = cond($PS_GPU & "`design'" == "part", "ps_refused", "ps_same")
    local counted = cond("`design'" == "dropped", 10, 4)
    `run' "g##c.(a z)"
    if ("`run'" == "ps_same") ps_regress "i.g#c.a" "" "" "`design' g##c.(a z)"
    foreach absorb in "g g#c.z" "g g#c.z, savefe" "g g#c.(a z)" {
        `run' "`absorb'"
        if ("`run'" == "ps_refused") continue
        ps_is z
        ps_regress "`=cond(strpos("`absorb'", "(a z)"), "i.g#c.a", "")'" "" "" "`design' `absorb'" `counted'
    }
    foreach weight in "[aw=w]" "[fw=n]" {
        `run' "g g#c.z" "`weight'"
        if ("`run'" == "ps_same") ps_regress "" "`weight'" "" "`design' g g#c.z `weight'" `counted'
    }
    foreach options in "absorptionmethod(gs)" "vce(cluster cl)" "endogenous(q) instruments(inst)" {
        `run' "g g#c.z" "" "`options'"
        if ("`run'" == "ps_same") ps_is z
    }
    * In this order the first sweep of the card absorbs z.
    `run' "g#c.z g"
    * One term at a time the CPU refuses what the card does.
    foreach absorb in "g g#c.z" "g#c.z g" {
        foreach method in "" "absorptionmethod(gs)" {
            `=cond("`design'" == "part", "ps_refused", "ps_same")' "`absorb'" "" "optsettings(mixed_fuse_slopes(off)) `method'"
        }
    }
    display "APART `design'"
}

* ---------------------------------------------------------------- other
ps_exact other
foreach absorb in "g##c.(a z)" "g g#c.(a z)" "g##c.a g#c.z" "g##c.(a z), savefe" {
    ps_same "`absorb'"
    ps_is z
    ps_regress "" "" "" "other `absorb'" 10
}
* Where the slope of z comes first it stays, and z is omitted. The card refuses this fit.
if ($PS_GPU) ps_refused "g##c.(z a)"
else {
    ps_same "g##c.(z a)"
    ps_is o.z
}
display "OTHER"

* ---------------------------------------------------------------- weights
* The part of z that g##c.(a z) leaves is in the rows with v < 0. q is the disturbance of y, not a regressor.
program define ps_reach
    args scale sign
    clear
    quietly set obs 64
    generate byte g = ceil(_n / 16)
    local half 1
    foreach name in a u v q {
        generate double `name' = 2 * mod(floor((_n - 1) / `half'), 2) - 1
        local half = 2 * `half'
    }
    generate byte n = 4 `sign' 3 * v
    generate double z = 2^34 + 2^15 * a + `scale' * u * (v < 0)
    generate double copy = z
    generate double y = 2 * `scale' * u * (v < 0) + q
end
foreach method in "" "absorptionmethod(gs)" {
    * With few of the weight on those rows the coefficient is 2, although regress omits z.
    ps_reach 2 +
    ps_same "g##c.(a z)" "[fw=n]" "`method'" VAR
    ps_is z 2 256 243
    ps_same "g##c.(a z)" "[aw=n]" "`method'" VAR
    ps_is z 2 64 51
    ps_same "g##c.(a z)" "" "`method'" VAR
    ps_is z 2
    * With most of it there the fit omits z.
    ps_reach 1.25 -
    ps_same "g##c.(a z)" "[fw=n]" "`method'" VAR
    ps_is o.z
    ps_same "g##c.(a z)" "[aw=n]" "`method'" VAR
    ps_is o.z
}
display "WEIGHTS"

* ---------------------------------------------------------------- constant
quietly replace z = 2^34 + g
quietly replace copy = z
quietly replace a = z + u
quietly replace y = -2 * u + q
foreach method in "" "absorptionmethod(gs)" {
    ps_same "g#c.(a z)" "" "`method'" VAR
    ps_is z 2 64 55
}
display "CONSTANT"
display "PARTIAL_SLOPE_REGRESSOR_CONTRACT PASS"

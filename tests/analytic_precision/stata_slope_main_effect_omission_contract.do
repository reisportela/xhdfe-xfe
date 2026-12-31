* P0.1: only regressors actually spanned by the absorbed design may be omitted.
* Usage: do stata_slope_main_effect_omission_contract.do <package> <reghdfe and ftools directory>
version 18
clear all
set more off
set linesize 255
global TEST_THREADS : environment TEST_THREADS
if "$TEST_THREADS" == "" global TEST_THREADS 8
local processors 8
if $TEST_THREADS != 8 local processors = min($TEST_THREADS, c(processors_lic))
set processors `processors'
args package reference
if `"`package'"' == "" | `"`reference'"' == "" {
    display as error "Specify the xhdfe runtime and the reference reghdfe runtime"
    exit 198
}
global S_ADO `"`package';`reference';BASE"'
foreach file in xhdfe.ado xhdfe.plugin {
    quietly findfile `file'
    assert `"`r(fn)'"' == `"`package'/`file'"'
}
foreach file in reghdfe.ado ftools.ado {
    quietly findfile `file'
    assert `"`r(fn)'"' == `"`reference'/`file'"'
}
which xhdfe
which reghdfe
which ftools
assert c(MP) & c(processors) == `processors'

set seed 20261222
quietly set obs 2400
generate int g = 1 + mod(_n,6)
generate int h = 1 + mod(floor((_n-1)/6),4)
generate int d = 1 + mod(floor((_n-1)/24),4)
generate double z = rnormal() - .25
generate double x = rnormal() + .05*g
generate double y = 1 + .7*x + .3*g + .1*g*z + .2*(d==3) + .35*(h==2) + rnormal()
clonevar gcopy = g
generate byte keep = mod(_n,19) != 0
quietly replace y = . in 14
quietly replace x = .a in 15
quietly replace g = . in 16
quietly replace z = .z in 17
quietly replace h = . in 18
quietly replace d = .a in 20
* Construct the absorbed design in arithmetic rather than via FV expansion.
* regress, nocons can expand i.g to every group when g also appears in the
* explicit slope design. Use exactly the estimator's nonbase indicators.
forvalues j = 1/6 {
    quietly generate byte gd`j' = (g == `j') if !missing(g)
    quietly generate double gz`j' = (g == `j')*z if !missing(g,z)
    quietly generate double gs`j' = (g == `j')*d if !missing(g,d)
    forvalues k = 1/4 {
        quietly generate byte gh`j'`k' = (g == `j' & h == `k') if !missing(g,h)
    }
}
forvalues j = 2/4 {
    quietly generate byte dd`j' = (d == `j') if !missing(d)
}

program define check_slope_fit
    args package label rhs absorbed refabs explicit_fe identified omitted extra ols_identified
    tempname ob ov rb rv xb xv b_error v_error
    tempvar os rs
    if "`ols_identified'" == "" local ols_identified "`identified'"
    * FE columns come first so OLS has the whole absorbed design. Its numeric
    * coefficients on non-redundant regressors are the independent reference.
    quietly regress y `explicit_fe' `ols_identified' if keep in 13/2365, nocons
    matrix `ob' = e(b)
    matrix `ov' = e(V)
    quietly generate byte `os' = e(sample)
    quietly reghdfe y `rhs' if keep in 13/2365, absorb(`refabs') tolerance(1e-12)
    matrix `rb' = e(b)
    matrix `rv' = e(V)
    quietly generate byte `rs' = e(sample)
    assert `os' == `rs'
    local n = e(N)
    local df = e(df_r)
    quietly xhdfe y `rhs' if keep in 13/2365, absorb(`absorbed') `extra' ///
        numthreads($TEST_THREADS) gpubackend(cpu) tolerancemode(reghdfe-comparable) ///
        tolerance(1e-8) absorptioncachemode(off)
    assert `"$XHDFE_PLUGIN_PATH_INTERNAL"' == `"`package'/xhdfe.plugin"'
    assert e(converged) == 1 & e(gpu_used) == 0
    assert e(sample) == `os'
    assert e(N) == `n' & e(df_r) == `df'
    local identified_count : word count `identified'
    assert e(df_m) == `identified_count'
    matrix `xb' = e(b)
    matrix `xv' = e(V)
    local xc : colnames `xb'
    local rc : colnames `rb'
    local oc : colnames `ob'
    scalar `b_error' = 0
    scalar `v_error' = 0
    local index 0
    foreach variable of local identified {
        local ++index
        local ols_variable : word `index' of `ols_identified'
        local j : list posof "`variable'" in xc
        local r : list posof "`variable'" in rc
        local o : list posof "`ols_variable'" in oc
        assert `j' > 0 & `r' > 0 & `o' > 0
        assert `xv'[`j',`j'] > 0 & `rv'[`r',`r'] > 0 & `ov'[`o',`o'] > 0
        scalar `b_error' = max(scalar(`b_error'), abs(`xb'[1,`j']-`ob'[1,`o'])/max(1,abs(`ob'[1,`o'])))
        assert abs(`xb'[1,`j']-`rb'[1,`r']) <= 1e-8*max(1,abs(`rb'[1,`r']))
        assert abs(_se[`variable']/sqrt(`rv'[`r',`r']) - 1) <= 1e-7
        local other_index 0
        foreach other of local identified {
            local ++other_index
            local ols_other : word `other_index' of `ols_identified'
            local k : list posof "`other'" in xc
            local s : list posof "`other'" in rc
            local p : list posof "`ols_other'" in oc
            assert `k' > 0 & `s' > 0 & `p' > 0
            scalar `v_error' = max(scalar(`v_error'), abs(`xv'[`j',`k']-`ov'[`o',`p']) / ///
                sqrt(`ov'[`o',`o']*`ov'[`p',`p']))
            assert abs(`xv'[`j',`k']-`rv'[`r',`s']) <= 1e-8*sqrt(`rv'[`r',`r']*`rv'[`s',`s'])
        }
    }
    assert scalar(`b_error') <= 1e-9
    assert scalar(`v_error') <= 1e-8
    foreach variable of local omitted {
        local j : list posof "`variable'" in xc
        assert `j' > 0
        assert `xb'[1,`j'] == 0
        forvalues k = 1/`=colsof(`xb')' {
            assert `xv'[`j',`k'] == 0 & `xv'[`k',`j'] == 0
        }
    }
    display "SLOPE_MAIN_EFFECT `label' N=" e(N) " rank=" e(df_m) " b_error=" %12.5e scalar(`b_error') ///
        " V_error=" %12.5e scalar(`v_error') " colnames=`xc'"
end

check_slope_fit "`package'" slope_numeric "x g z" "g#c.z" "g#c.z" "gz1 gz2 gz3 gz4 gz5 gz6" "x g" "o.z" ""
check_slope_fit "`package'" slope_factor_group "x i.g z" "g#c.z" "g#c.z" "gz*" ///
    "x 2.g 3.g 4.g 5.g 6.g" "1b.g o.z" "" "x gd2 gd3 gd4 gd5 gd6"
check_slope_fit "`package'" slope_discrete "x g i.d" "g#c.d" "g#c.d" "gs*" ///
    "x g 2.d 3.d 4.d" "1b.d" "" "x g dd2 dd3 dd4"
check_slope_fit "`package'" slope_alias "x gcopy z" "saved_slope=c.z#g" "g#c.z" "gz*" ///
    "x gcopy" "o.z" "residuals(resid_alias)"
assert e(fe_recovery_converged) == 1
assert !missing(saved_slopeSlope1) if e(sample)
assert missing(saved_slopeSlope1) if !e(sample)
assert abs(y - _b[x]*x - _b[gcopy]*gcopy - z*saved_slopeSlope1 - resid_alias) <= 1e-8*max(1,abs(y)) if e(sample)
check_slope_fit "`package'" intercept_slope "x g z" "g##c.z" "g##c.z" "gd* gz*" "x" "o.g o.z" ""
check_slope_fit "`package'" separate_intercept "x g z" "g#c.z g" "g#c.z g" "gd* gz*" ///
    "x" "o.g o.z" ""
check_slope_fit "`package'" categorical "x g z" "i.g" "i.g" "gd*" "x z" "o.g" ""
check_slope_fit "`package'" categorical_cross "x g z h" "g#h" "g#h" "gh*" "x z" "o.g o.h" ""
check_slope_fit "`package'" slope_bundle "x g z d" "g#c.(z d)" "g#c.(z d)" "gz* gs*" ///
    "x g" "o.z o.d" ""
display "STATA_SLOPE_MAIN_EFFECT_OMISSION_CONTRACT_PASS"

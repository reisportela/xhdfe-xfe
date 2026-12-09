* Regression contract for literal group frequencies and the posted frequency total.
* Run in a fresh Stata session, passing the absolute directory containing xhdfe.ado.
version 18
clear all
set more off
set linesize 255
args package
if `"`package'"'=="" local package "`c(pwd)'/stata"
adopath ++ "`package'"
quietly findfile xhdfe.ado
assert "`r(fn)'"=="`package'/xhdfe.ado"

set obs 384
generate int pos=_n
generate int g=mod(pos-1,96)+1
generate int f=mod(g,8)
generate double x=mod(13*g,17)/8
generate double y=.74*x+.21*f+cos(g*.23)
generate double w=1
local options "absorb(f) keepsingletons numthreads(4) gpubackend(cpu)"
local failures 0

* Swapping the two integer frequencies must give the same constancy error.
foreach row in 97 1 {
    quietly replace w=cond(g==1,1000000000000,1)
    quietly replace w=w+1 in `row'
    assert w[1]!=w[97] & abs(w[1]-w[97])==1
    quietly regress y x
    capture noisily xhdfe y x [fw=w], group(g) `options'
    local rc=_rc
    local scalars : e(scalars)
    local macros : e(macros)
    local matrices : e(matrices)
    display "GROUP_FREQ_CONSTANCY row=`row' rc=`rc' cmd=[`e(cmd)'] N=" %24.0f e(N)
    if `rc'!=198 | "`scalars'`macros'`matrices'"!="" local ++failures
}

* Compare weighted totals with native OLS on the first row of each group.
quietly replace w=cond(g==1,2^40,1)
quietly regress y x i.f if pos<=96 [fw=w]
scalar reference_N=e(N)
assert reference_N==2^40+95 & e(sample)==(pos<=96)
foreach estimator in ordinary grouped {
    local restriction "if pos<=96"
    local groups
    if "`estimator'"=="grouped" {
        local restriction
        local groups "group(g)"
    }
    quietly xhdfe y x [fw=w] `restriction', `groups' `options'
    assert "$XHDFE_PLUGIN_PATH_INTERNAL"=="`package'/xhdfe.plugin"
    assert e(converged)==1 & e(sample)==(pos<=96)
    display "GROUP_FREQ_TOTAL fit=`estimator' native=" %24.0f reference_N ///
        " N=" %24.0f e(N) " N_full=" %24.0f e(N_full) " sumweights=" %24.0f e(sumweights)
    if e(N)!=reference_N | e(N_full)!=reference_N | e(sumweights)!=reference_N local ++failures
}
display "GROUP_FREQ_FAILURES " `failures'
assert `failures'==0
display "STATA_GROUP_FREQUENCY_CONTRACT_PASS"

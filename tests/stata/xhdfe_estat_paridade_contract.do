* E1-E4. First stages use the structural sample and the original variables.
version 16.0
clear
set more off
set processors 2
set varabbrev on
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"
which xhdfe
which xhdfe_estat
display "threads(`nt')"

range x 1 120 120
generate double z = x/20 + sin(x)
generate double y = x + 2*z + cos(2*x)
generate int firm0 = ceil(x/4)
generate byte period0 = mod(x-1,4)+1
generate double d = firm0+z+cos(3*x)
generate double weight0 = 1+mod(x,4)
generate double trend0 = cos(x)
generate double extra0 = sin(x*2)
generate double control = sin(5*x)
generate byte flag = x<=60

* Public calls must refuse sample() even if a cached summary is available.
foreach opt in "" ffirst {
    quietly xhdfe y d, absorb(firm0) endogenous(d) instruments(z) `opt' numthreads(`nt')
    matrix B = e(b)
    matrix V = e(V)
    generate byte selected = e(sample)
    quietly estat firststage
    matrix baseline = r(first)
    foreach first in "" first {
        foreach command in "estat" "xhdfe_estat" {
            capture noisily `command' firststage, `first' sample(flag)
            local rc = _rc
            display "E1/E2 `command' `opt' `first' rc=" `rc'
            assert `rc'==198
            assert mreldif(B,e(b))==0 & mreldif(V,e(V))==0 & e(sample)==selected
        }
    }
    quietly estat firststage
    assert mreldif(baseline,r(first))==0
    drop selected
}

* Only the fit in progress can supply a sample when nosample is requested.
foreach opt in first ffirst {
    quietly xhdfe y d if x>60, absorb(firm0) endogenous(d) instruments(z) ///
        nosample `opt' numthreads(`nt')
    matrix cached = e(first)
    local macros : e(macros)
    assert !strpos(" `macros' ", " _firststage_sample ") & "`e(_firststage_sample)'"==""
    assert e(N)==60 & !e(sample)
    quietly estat firststage
    assert mreldif(cached,r(first))==0
    capture noisily estat firststage, first sample(flag)
    assert _rc==198
    capture noisily estat firststage, first
    assert _rc==498
    quietly xhdfe, ffirst
    assert mreldif(cached,e(first))==0
}
quietly xhdfe y d if x>60, absorb(firm0) endogenous(d) instruments(z) numthreads(`nt')
quietly estat firststage
assert mreldif(cached,r(first))==0

* Independent restricted and unrestricted first stages, on the same IV sample.
forvalues i=1/3 {
    preserve
    local aw
    local wt
    local exog
    local cond
    if `i'!=1 {
        local aw [aw=weight0]
        local wt [aw=wei]
    }
    if `i'==3 {
        local exog control
        local cond if x>20
    }
    quietly regress d `exog' i.firm0 `cond' `aw'
    scalar restricted = e(rss)
    quietly regress d z `exog' i.firm0 `cond' `aw'
    scalar partial = 1-e(rss)/scalar(restricted)
    quietly test z
    matrix truth = (scalar(partial) \ r(F) \ r(df) \ r(df_r) \ r(p))
    quietly xhdfe y `exog' d `cond' `wt', absorb(fir) endogenous(d) instruments(z) ///
        ffirst numthreads(`nt')
    matrix baseline = e(first)
    matrix B = e(b)
    matrix V = e(V)
    generate byte selected = e(sample)
    local original_wexp "`e(wexp)'"
    if `i'!=1 {
        assert "`e(firststage_wvar)'"=="weight0"
        assert strpos("`original_wexp'","wei")>0 & strpos("`original_wexp'","weight0")==0
    }
    generate byte fir=mod(x,3)
    generate double wei=1
    quietly estat firststage, first
    matrix replay = r(first)
    display "E3/E4 oracle `i' initial=" mreldif(baseline,truth) ///
        " replay=" mreldif(replay,truth) " change=" mreldif(replay,baseline)
    assert mreldif(replay,truth)<1e-10 & mreldif(replay,baseline)==0
    assert mreldif(B,e(b))==0 & mreldif(V,e(V))==0 & e(sample)==selected
    assert "`e(wexp)'"=="`original_wexp'"
    restore
}

* Reparse full names, grouping slopes from the same term and omitting aliases.
foreach term in "firm*" "firm0 per" "fir#per" "fir##c.tre" "fir##c.(tre ext)" ///
    "firm0#c.tre" "effect=fir" "fir##i(2 3).per" "fir#cL.tre" {
    preserve
    if "`term'"=="fir#per" replace period0 = ceil(x/30)
    if "`term'"=="fir#cL.tre" xtset firm0 period0
    quietly xhdfe y d [aw=weight0], absorb(`term') endogenous(d) instruments(z) ///
        ffirst numthreads(`nt')
    matrix baseline = e(first)
    matrix B = e(b)
    matrix V = e(V)
    generate byte selected = e(sample)
    assert !strpos("`e(firststage_options)'","effect=")
    assert !strpos("`e(firststage_inputs)'","__")
    generate byte firmnew=mod(x,3)
    generate byte fir=mod(x,3)
    generate byte per=mod(x,3)
    generate double tre=sin(x)
    generate double ext=cos(x/2)
    quietly estat firststage, first
    matrix replay = r(first)
    display "E3 `term' change=" mreldif(replay,baseline)
    assert mreldif(replay,baseline)==0
    assert mreldif(B,e(b))==0 & mreldif(V,e(V))==0 & e(sample)==selected
    restore
}

* A missing input must never be treated as an abbreviation of a longer name.
foreach input in firm0 weight0 trend0 period0 {
    preserve
    local term "firm0 period0"
    if "`input'"=="trend0" local term "firm0##c.trend0"
    quietly xhdfe y d [aw=weight0], absorb(`term') endogenous(d) instruments(z) ///
        ffirst numthreads(`nt')
    matrix baseline = e(first)
    matrix B = e(b)
    matrix V = e(V)
    generate byte selected = e(sample)
    rename `input' `input'long
    capture noisily estat firststage, first
    local rc = _rc
    display "E3/E4 missing `input' rc=" `rc'
    assert `rc'==111
    assert mreldif(B,e(b))==0 & mreldif(V,e(V))==0 & e(sample)==selected
    quietly estat firststage
    assert mreldif(baseline,r(first))==0
    restore
}
* E-N1. Swapping the two middle periods preserves the lag sample.
generate byte time0 = 2*period0
generate byte time2 = cond(inlist(period0,2,3),10-time0,time0)
generate int panel2 = firm0+60
foreach model in lag dkraay control {
    quietly xtset firm0 time0, delta(2)
    local options "absorb(firm0#cL.trend0)"
    if "`model'"=="dkraay" local options "absorb(firm0) vce(dkraay 2)"
    if "`model'"=="control" local options "absorb(firm0)"
    quietly xhdfe y d, `options' endogenous(d) instruments(z) ffirst numthreads(`nt')
    matrix baseline=e(first)
    matrix B=e(b)
    matrix V=e(V)
    generate byte selected=e(sample)
    assert ("`e(firststage_ts)'"=="")==("`model'"=="control")
    foreach change in time panel delta clear same {
        if "`change'"=="time" quietly xtset firm0 time2, delta(2)
        if "`change'"=="panel" quietly xtset panel2 time0, delta(2)
        if "`change'"=="delta" quietly xtset firm0 time0, delta(1)
        if "`change'"=="clear" quietly xtset, clear
        if "`change'"=="same" quietly xtset firm0 time0, delta(2)
        local panel : char _dta[_TSpanel]
        local time : char _dta[_TStvar]
        local delta : char _dta[_TSdelta]
        local reject = ("`model'"=="lag" & "`change'"!="same") | ///
            ("`model'"=="dkraay" & inlist("`change'","time","clear"))
        quietly estat firststage
        assert mreldif(baseline,r(first))==0
        capture noisily estat firststage, first
        local rc = _rc
        display "E-N1 `model' `change' rc=" `rc'
        assert `rc'==459*`reject'
        if !`reject' assert mreldif(baseline,r(first))<1e-10
        assert mreldif(B,e(b))==0 & mreldif(V,e(V))==0 & e(sample)==selected
        assert "`panel'"=="`_dta[_TSpanel]'" & "`time'"=="`_dta[_TStvar]'" & "`delta'"=="`_dta[_TSdelta]'"
    }
    drop selected
}
quietly xhdfe y d, absorb(firm0#cL.trend0) endogenous(d) instruments(z) numthreads(`nt')
quietly estat firststage
matrix baseline=r(first)
quietly xtset firm0 time2, delta(2)
capture noisily estat firststage
assert _rc==459
quietly xtset firm0 time0, delta(2)
quietly xhdfe y d, absorb(firm0#cL.trend0) endogenous(d) instruments(z) ///
    ffirst nosample numthreads(`nt')
assert mreldif(baseline,e(first))==0 & "`e(_firststage_sample)'"==""
quietly xtset firm0 time2, delta(2)
quietly estat firststage
assert mreldif(baseline,r(first))==0
capture noisily estat firststage, first
assert _rc==498
display "XHDFE_ESTAT_PARIDADE_PASS"

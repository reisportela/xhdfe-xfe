* PR1-PR4. Synthetic controls for postestimation after xhdfe.
version 16.0
clear
set more off
set processors 2
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"
which xhdfe
which xhdfe_p
display "threads(`nt')"

range x 1 120 120
generate double z = x/20 + sin(x)
generate double y = x + 2*z + cos(2*x)
generate byte f = 1 + mod(x-1,4)
quietly regress y x i.f
predict double oracle, residuals
set seed 42
local rng = c(rngstate)
quietly xhdfe y x, absorb(f) residuals(u) numthreads(`nt')
assert "`rng'" == c(rngstate)
assert abs(oracle-u)<1e-10
local fit "`e(resid_id)'"
local mark : char u[xhdfe_resid_id]
assert "`fit'" == "`mark'"

* PR2/PR3. The random condition must consume exactly the same draws as gen.
* The mean precedes all internal calls, including _score_spec and fvrevar.
_predict double control_xb, xb
_predict double control_stdp, stdp
generate double control_d = y - control_xb - u
generate double control_xbd = y - u
generate double control_dresiduals = y - control_xb
generate double control_residuals = u
generate double control_score = u
set seed 42
generate byte selected = runiform()<.5
local expected = c(rngstate)
local label_d "d[f]"
local label_dresiduals ""
local label_xbd "Xb + d[f]"
local label_score "Residuals"
local label_residuals "Residuals"
local label_xb "Linear prediction"
local label_stdp "S.E. of the prediction"
local sequence
foreach s in d dresiduals xbd score residuals xb stdp {
    set seed 42
    predict float random_`s' if runiform()<.5, `s'
    local same_rng = ("`expected'" == c(rngstate))
    count if selected != !missing(random_`s')
    display "PR2 `s' mismatches=" r(N) " same_rng=" `same_rng'
    assert `same_rng' & r(N)==0
    confirm double variable random_`s'
    assert random_`s'==control_`s' if selected
    quietly summarize x
    predict float mean_`s' if x<=r(mean) in 11/100, `s'
    count if inrange(x,11,60) != !missing(mean_`s')
    display "PR3 `s' mismatches=" r(N)
    assert r(N)==0
    assert mean_`s'==control_`s' if inrange(x,11,60)
    foreach name in random_`s' mean_`s' {
        local sequence "`sequence' `name'"
        local type : type `name'
        local format : format `name'
        local label : variable label `name'
        assert "`type'"=="double" & "`format'"=="%10.0g" & "`label'"=="`label_`s''"
    }
}
unab actual : random_* mean_*
unab allvars : _all
local actual : list allvars & actual
assert "`actual'"==strtrim("`sequence'")
quietly summarize x
predict stub* if x<=r(mean), score
assert stub1==cond(x<=60,u,.)
predict double fitted
assert fitted==control_xb

* PR4. The documented requirement applies even to y - xb.
quietly xhdfe y x, absorb(f) numthreads(`nt')
capture noisily predict absent, dresiduals
assert _rc==9
confirm new variable absent
predict float no_resid, xb
assert no_resid==control_xb

* PR1. Match the restored estimates to their own residuals on the same data.
quietly xhdfe y x, absorb(f) residuals numthreads(`nt')
local first "`e(resid_id)'"
estimates store old
estimates restore old
predict float original, residuals
assert original==u
quietly xhdfe y z, absorb(f) residuals numthreads(`nt')
local second "`e(resid_id)'"
estimates store newer
estimates restore old
assert "`e(resid_id)'" == "`first'"
count if abs(_reghdfe_resid-oracle)>1e-10
assert r(N)==120
predict double safe_xb, xb
predict double safe_stdp, stdp
assert safe_xb==control_xb & safe_stdp==control_stdp

if "`first'" == "" {
    * Legacy estimates and variables lack identifiers on both sides.
    assert "`second'" == ""
    predict double legacy, residuals
    assert legacy==_reghdfe_resid
    char _reghdfe_resid[xhdfe_resid_id] "marked"
    capture noisily predict unpaired, residuals
    assert _rc==459
    confirm new variable unpaired
    display "PR1_NOT_RUN xhdfe.ado has no e(resid_id)"
    exit
}
else {
    assert "`first'" != "`second'"
    foreach s in residuals score d xbd {
        capture noisily predict stale_`s', `s'
        local rc = _rc
        display "PR1 `s' rc=" `rc'
        assert `rc'==459
        confirm new variable stale_`s'
    }
    predict double restored_dr, dresiduals
    assert restored_dr==y-safe_xb
    estimates restore newer
    predict double current, residuals
    assert current==_reghdfe_resid
    char _reghdfe_resid[xhdfe_resid_id] ""
    capture noisily predict unpaired, residuals
    assert _rc==459
    confirm new variable unpaired

    * The identical model has the same signature, independently of the session clock.
    quietly xhdfe y x, absorb(f) residuals numthreads(`nt')
    local identical "`e(resid_id)'"
    local command "`e(cmdline)'"
    quietly xhdfe y x, absorb(f) residuals numthreads(`nt')
    assert "`identical'" == "`e(resid_id)'"
    assert "`command'" == "`e(cmdline)'"
    assert _reghdfe_resid==u
    estimates restore old
    predict double same_fit, residuals
    assert same_fit==u
    gsort -x
    predict double sorted_fit, residuals
    assert sorted_fit==u & sorted_fit==same_fit
    sort x

    * Disjoint samples, then separate destinations. Outside e(sample) only
    * residual-dependent predictions are necessarily missing.
    quietly xhdfe y x if x<=60, absorb(f) residuals numthreads(`nt')
    estimates store half
    quietly xhdfe y x if x>60, absorb(f) residuals numthreads(`nt')
    estimates restore half
    capture noisily predict stale_half, residuals
    assert _rc==459
    confirm new variable stale_half
    quietly xhdfe y x if x<=60, absorb(f) residuals(left) numthreads(`nt')
    estimates store named
    quietly xhdfe y z if x>60, absorb(f) residuals(right) numthreads(`nt')
    estimates restore named
    predict float pred_u, residuals
    predict float pred_d, d
    predict float pred_xbd, xbd
    predict float pred_xb, xb
    predict float pred_dr, dresiduals
    assert pred_u==left & pred_d==y-pred_xb-left & pred_xbd==y-left
    assert !missing(pred_xb,pred_dr) & pred_dr==y-pred_xb
    assert missing(pred_u)==(x>60)
    predict double within_only if e(sample), dresiduals
    assert within_only==cond(x<=60,pred_dr,.)
    drop left
    generate double left_backup=0
    capture noisily predict lost, residuals
    assert _rc==111
    confirm new variable lost
    capture noisily predict lost_dr, dresiduals
    assert _rc==111
    confirm new variable lost_dr

    * Same command, N, RSS and native signature. Every residual changes sign.
    generate double pattern = cond(inlist(f,1,4),1,-1)
    generate double outcome = 2*f + pattern
    generate byte group = ceil(x/4)
    quietly xhdfe outcome f, absorb(group) residuals numthreads(`nt')
    local first_id "`e(resid_id)'"
    local first_cmd "`e(cmdline)'"
    scalar first_n = e(N)
    scalar first_rss = e(rss)
    generate double before = _reghdfe_resid
    quietly _datasignature before, nonames
    local first_sig "`r(datasignature)'"
    estimates store signed
    replace outcome = 2*f - pattern
    quietly xhdfe outcome f, absorb(group) residuals numthreads(`nt')
    assert "`first_cmd'"=="`e(cmdline)'" & first_n==e(N) & first_rss==e(rss)
    assert _reghdfe_resid == -before & _reghdfe_resid != before
    quietly _datasignature _reghdfe_resid, nonames
    assert "`first_sig'"=="`r(datasignature)'"
    assert "`first_id'"!="`e(resid_id)'"
    estimates restore signed
    capture noisily predict stale_sign, residuals
    assert _rc==459
    confirm new variable stale_sign

    * Identical residuals can hide a change in the fitted part.
    replace outcome = 3*f + pattern
    quietly xhdfe outcome f, absorb(group) residuals numthreads(`nt')
    assert _b[f]==3 & _reghdfe_resid==before
    assert "`first_cmd'"=="`e(cmdline)'" & first_n==e(N) & first_rss==e(rss)
    assert "`first_id'"!="`e(resid_id)'"
    estimates restore signed
    capture noisily predict stale_coef, d
    assert _rc==459
    confirm new variable stale_coef

    * A pure change in the fixed effects can leave even the coefficients equal.
    generate double effect = cond(mod(group,2),1,-1)
    replace outcome = 2*f + pattern + effect
    quietly xhdfe outcome f, absorb(group) residuals numthreads(`nt')
    estimates store opposite
    local effect_id "`e(resid_id)'"
    matrix effect_b=e(b)
    replace outcome = 2*f + pattern - effect
    quietly xhdfe outcome f, absorb(group) residuals numthreads(`nt')
    assert mreldif(effect_b,e(b))==0 & _reghdfe_resid==before
    assert "`first_cmd'"=="`e(cmdline)'" & first_n==e(N) & first_rss==e(rss)
    assert "`effect_id'"!="`e(resid_id)'"
    estimates restore opposite
    capture noisily predict stale_effect, d
    assert _rc==459
    confirm new variable stale_effect

    * The response outside the fit cannot affect the signature.
    quietly xhdfe outcome f if x<=60, absorb(group) residuals numthreads(`nt')
    local inside "`e(resid_id)'"
    replace outcome=999 if x>60
    quietly xhdfe outcome f if x<=60, absorb(group) residuals numthreads(`nt')
    assert "`inside'"=="`e(resid_id)'"
    quietly xhdfe outcome, absorb(group) noconstant residuals numthreads(`nt')
    capture confirm matrix e(b)
    assert _rc==111
    predict double no_b, residuals
    assert no_b==_reghdfe_resid
    display "PR1_PASS"
}
display "XHDFE_P_PARIDADE_PASS"

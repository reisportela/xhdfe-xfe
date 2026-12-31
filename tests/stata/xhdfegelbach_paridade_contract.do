version 14.0
clear all
set more off
set processors 2
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"
findfile xhdfegelbach.ado
assert `"`r(fn)'"' == `"`ado'/xhdfegelbach.ado"'
which xhdfegelbach

range x 1 120 120
generate double z = x/20 + sin(x)
generate double y = x + 2*z + cos(2*x)
generate int w = ceil(x/4)
generate byte f = 1 + mod(x-1,4)
generate double q = cos(x) + x/40
local failures 0

* G-N1. A temporary name can disappear when the inner program returns.
* Only count success if the requested flag survives under its exact name.
foreach weighted in 0 1 {
    local wt
    if `weighted' local wt [aw=1+x/120]
    forvalues i=0/12 {
        local target = "__" + string(`i',"%06.0f")
        capture quietly xhdfegelbach y `wt', x1(x) x2groups(A=z) generate(`target') threads(`nt')
        local rc = _rc
        local output "`r(sample_variable)'"
        local matrices : r(matrices)
        capture confirm variable `target', exact
        local found = _rc
        display "G-N1 weighted=`weighted' `target' rc=`rc' exact=`found'"
        if `rc' {
            assert inlist(`rc',110,198) & `found'==111
            assert "`output'"=="" & "`matrices'"=="" & missing(r(n_obs))
        }
        else {
            assert `found'==0 & "`output'"=="`target'"
            assert `target'==1
            drop `target'
        }
    }
}
preserve
scalar __xgel_n_obs = "user string"
tempvar sample
quietly xhdfegelbach y [aw=1+x/120], x1(x) x2groups(A=z) gen(`sample') threads(`nt')
assert `sample'==1 & "`r(sample_variable)'"=="`sample'"
assert scalar(__xgel_n_obs)=="user string"
unab before : _all
quietly xhdfegelbach y if x<=60, x1(x) x2groups(A=z) gen(__000111) threads(`nt')
assert "`r(sample_variable)'"=="__000111"
assert __000111==1 if x<=60
assert missing(__000111) if x>60
unab all : _all
assert "`all'"=="`before' __000111"
unab interval : `sample'-__000111
assert "`interval'"=="`sample' __000111"
local type : type __000111
local fmt : format __000111
local label : variable label __000111
assert "`type'"=="byte" & "`fmt'"=="%8.0g" & "`label'"==""
capture quietly xhdfegelbach y, x1(x) x2groups(A=z) gen(__000111) threads(`nt')
assert _rc==110
assert __000111==1 if x<=60
assert missing(__000111) if x>60
restore

* G-N2. Wildcards in x1() retain only the caller's control.
preserve
generate double _reg = cos(3*x)
quietly xhdfegelbach y, x1(_reg) x2groups(A=z) threads(`nt')
matrix wildcard_ref = r(delta)
quietly xhdfegelbach y, x1(_*) x2groups(A=z) threads(`nt')
assert "`r(x1_names)'"=="_reg" & mreldif(wildcard_ref,r(delta))==0
restore

* G1. The intercept is unavailable with common FEs. Check the slope separately.
quietly xhdfegelbach y, x1(z) commonfes(w) fes(f) threads(`nt')
assert r(converged) == 1 & r(gpu_used) == 0
assert r(intercept_inference_available) == 0
assert missing(r(delta)[2,1]) & missing(r(se)[2,1]) & missing(r(cov)[2,2])
matrix fe = r(fe_total)
assert missing(fe[2,1])
assert fe[1,2] == sqrt(r(cov)[1,1]) & fe[1,2] > 0 & fe[1,2] < .
quietly regress y z i.w
scalar base = _b[z]
quietly regress y z i.w i.f
assert abs(fe[1,1] - (base - _b[z])) < 1e-10
display "G1 slope=" %21.16g fe[1,1] " control=" %21.16g (base - _b[z])
display "G1 intercept SE=" fe[2,2]
capture assert missing(fe[2,2])
local failures = `failures' + (_rc != 0)

* G2. Rescaling leaves the ratios unchanged but can overflow the delta variance.
generate double big = 1e80*y
generate double xl = 1e-78*x
generate double yl = 1e78*y
tempname b a variance
foreach mode in base movement {
    quietly xhdfegelbach y, x1(x) x2groups(A=z:B=q) shares(`mode') threads(`nt')
    matrix reference = r(share)
    matrix standard = r(share_se)
    assert standard[1,1] > 0 & standard[1,1] < .
    assert standard[1,2] > 0 & standard[1,2] < .
    if "`mode'" == "base" {
        scalar `b' = r(b_base)[1,1]
        scalar `a' = reference[1,1]
        scalar `variance' = r(cov)[1,1] - 2*`a'*r(cov_delta_bbase)[1,1] + ///
            `a'^2*r(base_cov)[1,1]
        assert abs(standard[1,1] - sqrt(`variance')/abs(`b')) < 1e-12
        quietly xhdfegelbach big, x1(x) x2groups(A=z:B=q) shares(base) threads(`nt')
        assert missing(r(b_base)[1,1]^4)
    }
    else {
        scalar `a' = reference[1,1]
        scalar `variance' = (1-`a')^2*r(cov)[1,1] - 2*`a'*(1-`a')*r(cov)[1,3] + ///
            `a'^2*r(cov)[3,3]
        assert abs(standard[1,1] - sqrt(`variance')/abs(r(total)[1,1])) < 1e-12
        quietly xhdfegelbach yl, x1(xl) x2groups(A=z:B=q) shares(movement) threads(`nt')
        assert missing(r(total)[1,1]^2)
    }
    assert r(share_defined)[1,1] == 1 & r(share_interval_status_code)[1,1] == 1
    assert !missing(r(cov)[1,1], r(cov)[3,3], r(share_denominator_t)[1,1])
    matrix observed = r(share_se)
    matrix lower = r(share_ci_low)
    matrix upper = r(share_ci_high)
    forvalues g = 1/2 {
        assert abs(r(share)[1,`g'] - reference[1,`g']) < 1e-10
        display "G2 `mode' block `g' control=" %21.16g standard[1,`g'] ///
            " SE=" observed[1,`g'] " CI=" lower[1,`g'] " " upper[1,`g']
        capture assert missing(observed[1,`g']) & missing(lower[1,`g']) & missing(upper[1,`g'])
        local failures = `failures' + (_rc != 0)
    }
}

* A missing denominator variance must not imply a finite t or a valid interval.
generate double xs = x*10^(-78.2)
generate double ys = y*10^(78.2)
foreach mode in base base_fixed movement {
    quietly xhdfegelbach ys, x1(xs) x2groups(A=z) shares(`mode') threads(`nt')
    assert r(share_defined)[1,1] == 1 & !missing(r(share)[1,1])
    assert missing(r(base_cov)[1,1]) & missing(r(total_cov)[1,1])
    matrix denominator = r(share_denominator_t)
    matrix status = r(share_interval_status_code)
    display "G2 `mode' denominator t=" denominator[1,1] " valid=" status[1,1]
    capture assert missing(denominator[1,1]) & status[1,1] == 0
    local failures = `failures' + (_rc != 0)
}

display "$XHDFE_PLUGIN_PATH_INTERNAL"
display "G1 G2 failures=" `failures'

* G3–G5. Empty blocks, a duplicate focal name and an invalid X2 type.
local fit xhdfegelbach y, x1(x) x2groups(A=z) threads(`nt')
foreach blocks in "A=z:" ":A=z" ":" "A=z::B=q" "A=z:  :B=q" {
    capture quietly xhdfegelbach y, x1(x) x2groups("`blocks'") fes(f) threads(`nt')
    local failures = `failures' + (_rc != 198)
}
quietly xhdfegelbach y, x1(x) x2groups("A=z : B=q") fes(f) threads(`nt')
assert colsof(r(delta)) == 3
capture quietly `fit' focal(x x)
assert _rc == 198
generate str2 txt = "aa"
capture quietly xhdfegelbach y, x1(x) x2groups(A=txt) threads(`nt')
local failures = `failures' + (_rc != 7)

* G6. Exact recoding is the control for all three identifier types.
generate int negative = w-2
egen long exact = group(negative)
foreach spec in "x1(z) fes" "x1(z) x2groups(A=q) commonfes" ///
    "x1(x) x2groups(A=z) vce(cluster) cluster" {
    quietly xhdfegelbach y, `spec'(exact) threads(`nt')
    matrix control = r(delta)
    matrix variance = r(cov)
    capture quietly xhdfegelbach y, `spec'(negative) threads(`nt')
    local rc = _rc
    display "G6 `spec' rc=" `rc'
    local failures = `failures' + (`rc' != 0)
    if !`rc' {
        assert mreldif(control, r(delta)) < 1e-12
        assert mreldif(variance, r(cov)) < 1e-12
    }
}

* G7. Compare a materialised weight with a single evaluation of its expression.
set seed 42
generate double pw = 1+runiform()
local state = c(rngstate)
quietly xhdfegelbach y [aw=pw], x1(x) x2groups(A=z) threads(`nt')
matrix control = r(delta)
set seed 42
quietly xhdfegelbach y [aw=1+runiform()], x1(x) x2groups(A=z) threads(`nt')
display "G7 AW delta=" mreldif(control,r(delta)) " rng=" ("`state'" == c(rngstate))
capture assert mreldif(control,r(delta)) == 0 & "`state'" == c(rngstate)
local failures = `failures' + (_rc != 0)

set seed 42
generate byte selected = runiform()>.25
generate double fw = 1+floor(3*runiform()) if selected
local state = c(rngstate)
quietly xhdfegelbach y if selected [fw=fw], x1(x) x2groups(A=z) ///
    threads(`nt') generate(reference_sample)
matrix control = r(delta)
scalar reference_n = r(n_obs_effective)
local reference_hash "`r(sample_hash)'"
set seed 42
quietly xhdfegelbach y if runiform()>.25 [fw=1+floor(3*runiform())], ///
    x1(x) x2groups(A=z) threads(`nt') generate(dynamic_sample)
display "G7 FW delta=" mreldif(control,r(delta)) " rng=" ("`state'" == c(rngstate)) ///
    " N=" r(n_obs_effective) " reference=" reference_n
capture assert mreldif(control,r(delta)) == 0 & "`state'" == c(rngstate) & ///
    r(n_obs_effective) == reference_n & "`r(sample_hash)'" == "`reference_hash'"
local failures = `failures' + (_rc != 0)
capture assert dynamic_sample == reference_sample
local failures = `failures' + (_rc != 0)
quietly count if x==1
quietly xhdfegelbach y if x<=60 [fw=1+(r(N)==1)], x1(x) x2groups(A=z) threads(`nt')
assert r(n_obs_effective) == 120
capture quietly xhdfegelbach y [fw=-1], x1(x) x2groups(A=z) threads(`nt')
assert _rc == 402
capture quietly xhdfegelbach y [fw=1.5], x1(x) x2groups(A=z) threads(`nt')
assert _rc == 401

* B6. The sortpreserve index is private, even when it matches the wildcard.
generate double _z = z
generate double __q = q
generate double reg = cos(3*x)
generate double response = reg + 1.5*_z + 2*__q + .01*x + sin(5*x)
quietly regress response reg
scalar base = _b[reg]
quietly regress response reg _z __q
scalar direct = scalar(base)-_b[reg]
quietly xhdfegelbach response, x1(reg) x2groups(A=_z __q) threads(`nt')
assert abs(r(delta)[1,1]-scalar(direct)) < 1e-12
matrix control = r(delta)
matrix variance = r(cov)
quietly xhdfegelbach response, x1(reg) x2groups(A=_*) threads(`nt')
display "B6 control=" scalar(direct) " wildcard=" r(delta)[1,1]
capture assert mreldif(control, r(delta)) < 1e-12 & mreldif(variance, r(cov)) < 1e-12
local failures = `failures' + (_rc != 0)
assert x == _n

* G8–G9. Keep the sample private until success and preserve scalar names.
generate byte __xgel_n_obs = 9
scalar __xgel_n_obs = "user string"
scalar __xgel_n_obs_input = -123
scalar __xgel_gpu_used = 42
scalar __xgel_n_obs_extra = 77
quietly `fit' generate(published)
assert r(n_obs) == 120 & r(gpu_used) == 0 & "`r(sample_variable)'" == "published"
assert published == 1 & __xgel_n_obs == 9
capture assert scalar(__xgel_n_obs) == "user string" & ///
    scalar(__xgel_n_obs_input) == -123 & scalar(__xgel_gpu_used) == 42
local failures = `failures' + (_rc != 0)
assert scalar(__xgel_n_obs_extra) == 77
capture confirm scalar __xgel_identity_gap
assert _rc == 111
capture quietly xhdfegelbach y, x1(x) x2groups(A=x) generate(rejected) threads(`nt')
assert _rc == 198
capture confirm variable rejected, exact
assert _rc == 111

display "GELBACH failures=" `failures'
assert `failures' == 0
display "XHDFEGELBACH_PARIDADE_PASS"

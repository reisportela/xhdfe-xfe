version 14.0
clear all
set more off
set processors 2
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"
findfile xhdfegelbachbootstrap.ado
assert `"`r(fn)'"' == `"`ado'/xhdfegelbachbootstrap.ado"'
which xhdfegelbachbootstrap

range x 1 120 120
generate double z = x/20 + sin(x)
generate double y = x + 2*z + cos(2*x)
generate int w = ceil(x/4)
generate byte f = 1 + mod(x-1,4)
local failures 0

* B5. Omission selects the default. Explicit zero is outside the domain.
local three x1(x) x2groups(A=z) method(pairs) reps(3) seed(42) threads(`nt')
foreach option in "minvalid()" "minvalid( )" "minv()" "MINVALID()" "minvalid ()" {
    capture quietly xhdfegelbachbootstrap y, `three' `option'
    assert _rc==198 & missing(r(min_valid_reps))
}
preserve
generate str10 note = "minvalid()"
label variable f "minvalid()"
quietly count if x==1
quietly xhdfegelbachbootstrap y if note=="minvalid()" & x<=60 in 1/100 [aw=1+(r(N)==1)], `three'
assert r(min_valid_reps)==3
matrix explicit_point = r(delta)
matrix explicit_draws = r(bootstrap_delta_draws)
quietly xhdfegelbachbootstrap y if x<=60 [aw=2], `three'
assert mreldif(explicit_point,r(delta))==0 & mreldif(explicit_draws,r(bootstrap_delta_draws))==0
restore
quietly xhdfegelbachbootstrap y, `three'
assert r(min_valid_reps)==3
foreach value in 0 1 4 1.5 "1 2" {
    capture quietly xhdfegelbachbootstrap y, `three' minvalid(`value')
    local rc = _rc
    display "B5 minvalid(`value') rc=`rc'"
    assert `rc'==198 & missing(r(min_valid_reps))
}
foreach value in 2 2.0 2e0 {
    quietly xhdfegelbachbootstrap y, `three' minvalid(`value')
    assert r(min_valid_reps)==2
}
preserve
generate byte caller = 1
quietly xhdfegelbachbootstrap y, `three'
assert caller==1 & x==_n
restore
confirm new variable caller

* G-N2. Wildcards in x1() retain only the caller's control.
preserve
generate double _reg = cos(3*x)
quietly xhdfegelbachbootstrap y, x1(_reg) x2groups(A=z) method(pairs) reps(3) seed(42) threads(`nt')
matrix wildcard_ref = r(delta)
quietly xhdfegelbachbootstrap y, x1(_*) x2groups(A=z) method(pairs) reps(3) seed(42) threads(`nt')
assert "`r(x1_names)'"=="_reg" & mreldif(wildcard_ref,r(delta))==0
restore
local pair x1(x) x2groups(A=z) method(pairs) reps(2) minvalid(2) seed(42) threads(`nt')
set seed 89071
local state = c(rngstate)
quietly xhdfegelbachbootstrap y, `pair'
assert r(reps_valid) == 2 & "`state'" == c(rngstate)
matrix draws = r(bootstrap_base_draws)
matrix point = r(b_base)
matrix movements = r(bootstrap_total_draws)
matrix total = r(total)

* B4. A single usable ratio cannot support an interval or a standard error.
generate double yy = y - draws[1,1]*x
local base_cut = min(abs(point[1,1]-draws[1,1]),abs(draws[2,1]-draws[1,1]))/2
local lower = min(abs(movements[1,1]),abs(movements[2,1]))
local upper = min(abs(total[1,1]),max(abs(movements[1,1]),abs(movements[2,1])))
local movement_cut = (`lower'+`upper')/2
assert `upper' > `lower'
foreach method in percentile basic {
    quietly xhdfegelbachbootstrap yy, `pair' sharetol(`base_cut') bootci(`method')
    assert r(reps_valid) == 2 & abs(r(b_base)[1,1]) > `base_cut'
    assert !missing(r(delta)[1,1]/r(b_base)[1,1])
    foreach name in share_base total_share_base full_share_base {
        matrix ci = r(bootstrap_`name'_ci)
        assert ci[4,1] == 1
        display "B4 `method' `name' count=" ci[4,1] " limits=" ci[1,1] " " ci[2,1]
        capture assert missing(ci[1,1]) & missing(ci[2,1]) & missing(ci[3,1])
        local failures = `failures' + (_rc != 0)
    }
    quietly xhdfegelbachbootstrap y, `pair' sharetol(`movement_cut') bootci(`method')
    matrix ci = r(bootstrap_share_movement_ci)
    assert ci[4,1] == 1 & abs(r(total)[1,1]) > `movement_cut'
    assert r(bootstrap_share_base_ci)[4,1] == 2 & !missing(r(bootstrap_share_base_ci)[3,1])
    display "B4 `method' share_movement count=" ci[4,1] " limits=" ci[1,1] " " ci[2,1]
    capture assert missing(ci[1,1]) & missing(ci[2,1]) & missing(ci[3,1])
    local failures = `failures' + (_rc != 0)
}

* B6. Wildcards refer to input columns, including legitimate underscore names.
generate double _z = z
generate double __q = cos(x)+x/40
generate double reg = cos(3*x)
generate double response = reg + 1.5*_z + 2*__q + .01*x + sin(5*x)
local options x1(reg) method(pairs) reps(6) seed(42) threads(`nt')
quietly xhdfegelbachbootstrap response, `options' x2groups(A=_z __q)
matrix ref = r(delta)
matrix rep = r(bootstrap_delta_draws)
capture quietly xhdfegelbachbootstrap response, `options' x2groups(A=_*)
local rc = _rc
display "B6 wildcard rc=" `rc'
local failures = `failures' + (`rc' != 0)
if !`rc' {
    assert mreldif(ref,r(delta)) < 1e-12
    assert mreldif(rep,r(bootstrap_delta_draws)) < 1e-12
}
capture quietly xhdfegelbachbootstrap response, `options' x2groups(A=_z:)
local failures = `failures' + (_rc != 198)
assert x == _n

* B7. Compare a random condition and analytic weight with one materialisation.
set seed 793
generate byte selected = runiform()>.1
generate double pw = 1+runiform() if selected
local state = c(rngstate)
local weighted x1(x) x2groups(A=z) method(pairs) reps(6) seed(42) threads(`nt')
quietly xhdfegelbachbootstrap y if selected [aw=pw], `weighted'
matrix ref = r(delta)
matrix rep = r(bootstrap_delta_draws)
set seed 793
quietly xhdfegelbachbootstrap y if runiform()>.1 [aw=1+runiform()], `weighted'
display "B7 delta=" mreldif(ref,r(delta)) " draws=" mreldif(rep,r(bootstrap_delta_draws)) ///
    " rng=" ("`state'" == c(rngstate))
capture assert mreldif(ref,r(delta)) == 0 & mreldif(rep,r(bootstrap_delta_draws)) == 0 ///
    & "`state'" == c(rngstate)
local failures = `failures' + (_rc != 0)

* B8. Both the point fit and the refits must preserve caller scalars.
scalar __xgel_n_obs = "user string"
scalar __xgel_gpu_used = 42
quietly xhdfegelbachbootstrap y, `pair'
capture assert scalar(__xgel_n_obs) == "user string" & scalar(__xgel_gpu_used) == 42
local failures = `failures' + (_rc != 0)

* B1–B3. Inject deterministic draw errors in this disposable Stata session.
capture program drop bsample
program define bsample
    global F_CALLS = $F_CALLS + 1
    if $F_CALLS == 1 {
        local advance = runiform()
        exit $F_ERROR
    }
end
local triplet x1(x) x2groups(A=z) method(pairs) reps(3) minvalid(2) seed(42) threads(`nt')
quietly datasignature
local source "`r(datasignature)'"
foreach code in 1 603 {
    global F_CALLS 0
    global F_ERROR `code'
    set seed 89071
    local state = c(rngstate)
    capture quietly xhdfegelbachbootstrap y, `triplet'
    local rc = _rc
    display "B3 injected=" `code' " rc=" `rc' " calls=" $F_CALLS " rng=" ("`state'"==c(rngstate))
    assert "`state'" == c(rngstate)
    if `code' == 1 {
        capture assert `rc' == 1 & $F_CALLS == 1 & missing(r(reps_valid))
        local failures = `failures' + (_rc != 0)
        capture confirm matrix r(bootstrap_ledger)
        local failures = `failures' + (_rc != 111)
    }
    else {
        assert `rc' == 0 & $F_CALLS == 3 & r(reps_valid) == 2
        assert r(bootstrap_ledger)[1,1] == 0 & r(bootstrap_ledger)[1,2] == 603
    }
    quietly datasignature
    assert "`source'" == "`r(datasignature)'"
}
display "$XHDFE_PLUGIN_PATH_INTERNAL"
display "BOOTSTRAP failures=" `failures'
assert `failures' == 0
display "XHDFEGELBACHBOOTSTRAP_PARIDADE_PASS"

* checkedread(auto): the plugin checks the values it reads instead of Stata marking the sample first. With weights,
* instruments, saved effects, residuals and groupvar() the fit must be the one of checkedread(off), bit for bit:
* coefficients, covariance, counts, sample and stored variables. Also with a missing value in each role, with weights
* that mark excludes or refuses, and with the constant of IV fits, which the ado no longer recomputes.
version 16
clear all
set more off
set linesize 160
args backend
if ("`backend'" == "") local backend cpu
local adopath : env XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xhdfe
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global CR_OPTS numthreads(`threads') gpubackend(`backend') tolerance(1e-8)
global CR_SCALARS N df_r df_m df_a rss tss r2 r2_a F ll N_clust rank sumweights num_singletons N_hdfe

* One command with checkedread(off) and with the default. expect: 1 when the read must serve, 0 when it must retry,
* . when it is not in scope.
program define cr_same
    args expect command stored
    foreach v of local stored {
        capture drop `v'
    }
    tempname b V
    capture `command' checkedread(off) $CR_OPTS
    local rc_off = _rc
    if (!`rc_off') {
        matrix `b' = e(b)
        matrix `V' = e(V)
        foreach s of global CR_SCALARS {
            tempname o_`s'
            scalar `o_`s'' = e(`s')
        }
        tempvar sample_off
        quietly generate byte `sample_off' = e(sample)
        local i 0
        foreach v of local stored {
            local ++i
            tempvar off_`i'
            quietly generate double `off_`i'' = `v'
            drop `v'
        }
    }
    capture `command' $CR_OPTS
    local rc = _rc
    if (`rc' != `rc_off') {
        display as error "return codes `rc' and `rc_off': `command'"
        exit 9
    }
    if (`rc') {
        display "SAME rc=`rc'  `command'"
        exit
    }
    assert mreldif(`b', e(b)) == 0 & mreldif(`V', e(V)) == 0
    assert "`: colfullnames `b''" == "`: colfullnames e(b)'"
    foreach s of global CR_SCALARS {
        assert e(`s') == `o_`s'' | (missing(e(`s')) & missing(`o_`s''))
    }
    quietly count if e(sample) != `sample_off'
    assert r(N) == 0
    local i 0
    foreach v of local stored {
        local ++i
        quietly count if `v' != `off_`i''
        assert r(N) == 0
    }
    if ($CR_SERVES & "`expect'" != ".") {
        assert e(checked_read) == `expect'
        assert e(read_sample_retry) == 1 - `expect'
    }
    if ("`expect'" == ".") assert e(checked_read) == 0
    display "SAME checked=" e(checked_read) " reason=" e(checked_read_scope_reason) " " e(read_sample_retry_reason) "  `command'"
end

set seed 20261224
set obs 300000
generate long worker = 1 + mod(_n * 7919, 60000)
generate int firm = 1 + mod(floor(worker / 3) + 41 * (runiform() < .3), 1500)
generate byte year = 1 + mod(_n, 11)
generate int cl = 1 + mod(firm, 300)
generate double z1 = rnormal()
generate double z2 = rnormal()
generate double x1 = rnormal() + firm / 1500
generate double x2 = rnormal() + .1 * year
generate double u = rnormal()
generate double e1 = .6 * z1 + .3 * z2 + .5 * u + rnormal()
generate double y = .4 * x1 - .2 * x2 + .7 * e1 + worker / 60000 + firm / 700 + u
generate double w = exp(.7 * rnormal())
generate byte f = 1 + mod(_n, 4)

quietly xhdfe y x1 x2 e1, absorb(worker firm year) vce(cluster cl) $CR_OPTS
global CR_SERVES = e(checked_read) == 1
display "CHECKED_READ serves=$CR_SERVES (parallel read: `e(read_parallel_reason)')"

local ab absorb(worker firm year) vce(cluster cl)
local iv endogenous(e1) instruments(z1 z2)
program define cr_all
    args expect weighted instrumented
    local ab absorb(worker firm year) vce(cluster cl)
    local iv endogenous(e1) instruments(z1 z2)
    local X y x1 x2 e1
    if ("`weighted'`instrumented'" == "") {
        cr_same `expect' "xhdfe `X', `ab'"
        cr_same `expect' "xhdfe `X', `ab' residuals(r_)" "r_"
        cr_same `expect' "xhdfe `X', `ab' groupvar(g_)" "g_"
        cr_same `expect' "xhdfe `X', absorb(worker firm year, savefe) vce(cluster cl)" "__hdfe1__ __hdfe2__ __hdfe3__"
        cr_same `expect' "xhdfe `X', absorb(a_=worker b_=firm year) vce(cluster cl)" "a_ b_"
    }
    if ("`instrumented'" != "") {
        cr_same `expect' "xhdfe `X', `ab' `iv'"
        cr_same `expect' "xhdfe `X', `ab' `iv' residuals(r_) groupvar(g_)" "r_ g_"
    }
    if ("`weighted'" != "") {
        foreach w in "[aw=w]" "[pw=w]" "[fw=f]" {
            cr_same `expect' "xhdfe `X' `w', `ab'"
        }
        cr_same `expect' "xhdfe `X' [aw=w], `ab' `iv'"
        cr_same `expect' "xhdfe `X' [aw=w], absorb(worker firm year, savefe) vce(cluster cl) residuals(r_)" "r_ __hdfe1__ __hdfe2__ __hdfe3__"
    }
end

* 1. Clean data.
cr_all 1
cr_all 1 "" iv
cr_all 1 weights

* 2. A missing value in each role, near the end of the data.
foreach v in y x1 e1 worker firm year cl {
    quietly generate double keep_ = `v'
    quietly replace `v' = . in 299990
    quietly replace `v' = .b in 17
    display "MISSING `v'"
    cr_all 0
    cr_all 0 "" iv
    cr_all 0 weights
    quietly replace `v' = keep_
    drop keep_
}
quietly replace z1 = . in 299990
display "MISSING z1"
cr_all 0 "" iv
cr_same 1 "xhdfe y x1 x2 e1, `ab'"
quietly replace z1 = 0 in 299990

* 3. Weights that mark excludes: missing and zero.
quietly replace w = . in 299990
quietly replace f = . in 299990
display "MISSING weight"
cr_all 0 weights
quietly replace w = 0 in 299990
quietly replace f = 0 in 299990
display "ZERO weight"
cr_all 0 weights

* 4. Weights that mark refuses, with its return codes.
quietly replace w = -1 in 299990
quietly recast double f
quietly replace f = 1.5 in 299990
foreach w in "[aw=w]" "[pw=w]" "[fw=f]" {
    capture xhdfe y x1 x2 e1 `w', `ab' $CR_OPTS
    assert _rc == cond("`w'" == "[fw=f]", 401, 402)
    cr_same 0 "xhdfe y x1 x2 e1 `w', `ab'"
}

* A refused weight comes before any output is touched, as with checkedread(off): the residuals and the effects that an
* earlier fit saved stay as they were, and the error is that of the weight, also when another option is wrong. An
* expression in place of the weight variable is refused too.
foreach v in a_ b_ __hdfe1__ __hdfe2__ __hdfe3__ _reghdfe_resid {
    capture drop `v'
}
quietly xhdfe y x1 x2 e1, absorb(a_=worker b_=firm year) $CR_OPTS
quietly xhdfe y x1 x2 e1, absorb(worker firm year, savefe) residuals $CR_OPTS
foreach v in a_ b_ __hdfe1__ __hdfe2__ __hdfe3__ _reghdfe_resid {
    quietly generate double kept_`v' = `v'
}
foreach w in "[aw=w]" "[pw=w]" "[fw=f]" "[aw=1/w]" "[aw=w*2]" {
    foreach o in "absorb(worker firm year, savefe) residuals" "absorb(a_=worker b_=firm year, replace)" ///
        "absorb(worker firm year) statstyle(nonsense)" "absorb(worker firm year) residuals(x1)" {
        capture xhdfe y x1 x2 e1 `w', `o' checkedread(off) $CR_OPTS
        local rc_off = _rc
        capture xhdfe y x1 x2 e1 `w', `o' $CR_OPTS
        display "REFUSED `w' rc=" _rc " (`rc_off')  `o'"
        assert _rc == `rc_off' & _rc != 0
        if ("`w'" == "[aw=w]" | "`w'" == "[pw=w]") assert _rc == 402
        if ("`w'" == "[fw=f]") assert _rc == 401
        foreach v in a_ b_ __hdfe1__ __hdfe2__ __hdfe3__ _reghdfe_resid {
            capture confirm variable `v', exact
            if (_rc) {
                display as error "`v' was lost"
                exit 9
            }
            quietly count if `v' != kept_`v'
            assert r(N) == 0
        }
    }
}
drop kept_* a_ b_ __hdfe* _reghdfe_resid

* 5. A native restriction, with checkedread(on): the bad weights are outside it.
capture program drop cr_restricted
foreach w in "" "[aw=w]" "[fw=f]" {
    quietly xhdfe y x1 x2 e1 `w' in 1/299000, `ab' checkedread(off) $CR_OPTS
    matrix b_off = e(b)
    matrix V_off = e(V)
    local n_off = e(N)
    quietly xhdfe y x1 x2 e1 `w' in 1/299000, `ab' checkedread(on) $CR_OPTS
    assert mreldif(b_off, e(b)) == 0 & mreldif(V_off, e(V)) == 0 & e(N) == `n_off'
    if ($CR_SERVES) assert e(checked_read) == 2
    display "RESTRICTED `w' checked=" e(checked_read)
}
quietly replace w = 1 in 299990
quietly replace f = 1 in 299990

* 6. Out of scope: importance weights.
cr_same . "xhdfe y x1 x2 e1 [iw=w], `ab'"

* 7. The constant with instruments is the mean of y less the means of the original columns at e(b).
foreach w in "" "[aw=w]" "[fw=f]" {
    quietly xhdfe y x1 x2 e1 `w', `ab' `iv' $CR_OPTS
    matrix constant_b = e(b)
    local mw "`w'"
    quietly summarize y `mw' if e(sample)
    scalar constant = r(mean)
    foreach v in x1 x2 e1 {
        quietly summarize `v' `mw' if e(sample)
        scalar constant = constant - r(mean) * constant_b[1, colnumb(constant_b, "`v'")]
    }
    display "CONSTANT `w' " %21.16g _b[_cons] " " %21.16g constant
    assert reldif(_b[_cons], constant) < 1e-12
}

display "SERVES $CR_SERVES"
display "CHECKED_READ_CONTRACT_PASS `backend'"

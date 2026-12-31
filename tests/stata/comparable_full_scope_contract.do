* The certified fits that the retry above 1e-11 left out until 23dec2026, through Stata: instruments, groupvar(),
* saved effects with instruments, weights and four or more effects, six or more effects, tolerances below 1e-8.
* The module-level contract, with an independent reference, is tests/comparable_full_scope_contract.py; here the
* reference is the same model with absorptionmethod(mlsmr) tolerance(1e-12). Synthetic data only, CPU.
*
*   XHDFE_STATA_ADOPATH=<package dir> stata-mp -q -b do tests/stata/comparable_full_scope_contract.do
*
* Each fit: b within 1e-8 max(1,|b|) and standard errors within 1e-7 (relative) of its reference, the same sample
* and degrees of freedom, certified (e(converged) 1). With instruments and saved effects, y less xb, the effects and
* the residuals is one constant to 1e-10 of the range of y; with more than eight columns no effect is captured.
* Control: absorptionmethod(gauss-seidel) keeps the certified sweep that these fits published before; with weights it
* takes weighted_sweep_finish(off) too, since the sweep goes on to its floor from 23dec2026. The fits marked as
* reproducers must fall outside a limit with it, or be refused; without them the data would prove nothing. Which of
* the two happens changes with the compiler: the sweep of aw_iv stops certified and wrong with clang and is refused
* with gcc. (The explicit sweep of the other fits is refused here, or happens to be within the limits.)
version 16
clear all
set more off
set linesize 200
local adopath : env XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") {
    adopath ++ `"`adopath'"'
    quietly findfile xhdfe.ado
    assert `"`r(fn)'"' == `"`adopath'/xhdfe.ado"'
}
which xhdfe
global FS_FAILURES 0

* Firms on a ring, eight rows for each of ten workers per firm, a few movers between neighbours; effects and
* regressors that drift along the ring (a random walk closed on it).
program define fs_panel
    args firms movers size seed
    clear
    set seed `seed'
    quietly set obs `firms'
    generate long home = _n
    foreach v in d1 d2 d3 d4 d5 {
        generate double `v' = sum(rnormal())
        quietly replace `v' = `v' - `v'[1] - (`v'[_N] - `v'[1]) * (_n - 1) / (_N - 1)
        quietly summarize `v'
        quietly replace `v' = `size' * (`v' - r(mean)) / r(sd)
    }
    tempfile drifts
    rename home firm
    quietly save `drifts'
    clear
    quietly set obs `=`firms' * 80'
    generate long worker = 1 + floor((_n - 1) / 8)
    generate long home = 1 + floor((_n - 1) / 80)
    generate double u = runiform()
    sort home u, stable
    by home: generate long firm = cond(_n <= `movers', 1 + mod(home, `firms'), home)
    sort worker u, stable
    by worker: generate double a = rnormal() if _n == 1
    by worker: replace a = a[1]
    quietly merge m:1 firm using `drifts', assert(match) nogenerate
    sort worker u, stable
    forvalues j = 1/4 {
        generate int e`j' = 1 + floor(10 * runiform())
    }
    generate double x1 = rnormal() + d1
    generate double x2 = rnormal() + d2 + a
    generate double z1 = rnormal()
    generate double z2 = rnormal()
    generate double w1 = .7 * z1 + .4 * z2 + rnormal() + d3
    quietly replace z1 = z1 + d4
    generate double aw = exp(.8 * rnormal())
    generate int fw = 1 + floor(4 * runiform())
    generate double y = .5 * x1 - .25 * x2 + .3 * w1 + d5 + a + .1 * (e1 + e2 + e3 + e4) + rnormal()
    forvalues j = 1/9 {
        generate double c`j' = rnormal()
    }
    drop home u d1-d5
end

* One model: the reference, the default fit and, for a reproducer, the sweep. tol() is the tolerance of the last two.
program define fs_case
    syntax, TAG(string) MODEL(string asis) ABSorb(string) [OPTions(string) TOL(real 1e-8) REPRoducer]
    local saved = strpos(`"`absorb'"', "savefe") > 0
    local group = strpos(`"`options'"', "groupvar(") > 0
    local iv = strpos(`"`options'"', "endogenous(") > 0
    * The reference cannot save effects with an explicit method: the same model without them.
    local plain = subinstr(`"`absorb'"', ", savefe", "", .)
    local clean = subinstr(`"`options'"', "groupvar(gv)", "", .)
    tempname b V b0 V0
    tempvar s
    quietly xhdfe `model', absorb(`plain') `clean' absorptionmethod(mlsmr) tolerance(1e-12)
    assert e(converged) == 1
    matrix `b0' = e(b)
    matrix `V0' = e(V)
    quietly generate byte `s' = e(sample)
    local df0 = e(df_r)
    local n0 = e(N)
    foreach arm in default sweep {
        if ("`arm'" == "sweep" & "`reproducer'" == "") continue
        local extra
        if ("`arm'" == "sweep") local extra "absorptionmethod(gauss-seidel) optsettings(weighted_sweep_finish(off))"
        capture drop __hdfe*
        capture drop gv
        capture drop resid
        if (`saved') local extra "`extra' residuals(resid)"
        capture quietly xhdfe `model', absorb(`absorb') `options' tolerance(`tol') `extra'
        if ("`arm'" == "sweep" & _rc == 498) {
            display as text "FS `tag' sweep: refused"
            continue
        }
        assert _rc == 0
        assert e(converged) == 1 & e(N) == `n0' & e(df_r) == `df0'
        quietly count if e(sample) != `s'
        assert r(N) == 0
        matrix `b' = e(b)
        matrix `V' = e(V)
        local db 0
        local ds 0
        forvalues j = 1/`=colsof(`b0')' {
            * The constant is not compared: with instruments its standard error depends on rounding.
            local name : word `j' of `: colnames `b0''
            if (`V0'[`j', `j'] > 0 & "`name'" != "_cons") {
                local db = max(`db', abs(`b'[1, `j'] - `b0'[1, `j']) / max(1, abs(`b0'[1, `j'])))
                local ds = max(`ds', abs(sqrt(`V'[`j', `j'] / `V0'[`j', `j']) - 1))
            }
        }
        local out = `db' > 1e-8 | `ds' > 1e-7
        display as text "FS `tag' `arm': b " %8.1e `db' " SE " %8.1e `ds' " method " e(absorption_method_used) ///
            " tier " e(reduced_pcg_status) " `e(reduced_pcg_reason)' retry " e(auto_retry_status_code) ///
            " iterations " e(iterations) cond(`out', " OUTSIDE", "")
        if ("`arm'" == "default" & `out') {
            display as error "FAIL `tag': outside the limits"
            global FS_FAILURES = $FS_FAILURES + 1
        }
        if ("`arm'" == "sweep" & !`out') {
            display as error "FAIL `tag': the sweep is within the limits, so the control proves nothing"
            global FS_FAILURES = $FS_FAILURES + 1
        }
        if ("`arm'" == "default" & `saved') {
            quietly ds __hdfe*
            local effects `r(varlist)'
            assert `: word count `effects'' == `: word count `plain''
            if (`iv') {
                tempvar xb left
                matrix score double `xb' = `b' if e(sample)
                quietly generate double `left' = y - `xb' - resid if e(sample)
                foreach v of local effects {
                    quietly replace `left' = `left' - `v'
                }
                quietly summarize y if e(sample)
                local range = r(max) - r(min)
                quietly summarize `left'
                local gap = (r(max) - r(min)) / `range'
                display as text "FS `tag': y left by " %8.1e `gap'
                if (`gap' > 1e-10) {
                    display as error "FAIL `tag': the effects and the residuals do not add up to y"
                    global FS_FAILURES = $FS_FAILURES + 1
                }
            }
        }
        if ("`arm'" == "default" & `group') {
            * On the ring every firm and worker is in one component.
            quietly count if missing(gv) & e(sample)
            assert r(N) == 0
            quietly summarize gv if e(sample)
            assert r(min) == r(max)
        }
    }
    capture drop __hdfe*
    capture drop gv
    capture drop resid
end

fs_panel 300 2 100 104
local iv endogenous(w1) instruments(z1 z2)
fs_case, tag(plain) model(y x1 x2) absorb(worker firm) options(vce(cluster worker)) reproducer
fs_case, tag(groupvar) model(y x1 x2) absorb(worker firm) options(vce(cluster worker) groupvar(gv)) reproducer
fs_case, tag(iv) model(y w1) absorb(worker firm) options(`iv' vce(cluster worker))
fs_case, tag(iv_exogenous) model(y x1 x2 w1) absorb(worker firm) options(`iv')
fs_case, tag(iv_groupvar) model(y w1) absorb(worker firm) options(`iv' groupvar(gv))
fs_case, tag(iv_tol) model(y w1) absorb(worker firm) options(`iv') tol(1e-9)
fs_case, tag(iv_savefe) model(y w1) absorb(worker firm, savefe) options(`iv')
fs_case, tag(iv_savefe_wide) model(y c1-c9 x1 x2 w1) absorb(worker firm, savefe) options(`iv')
fs_case, tag(six) model(y x1 x2) absorb(worker firm e1 e2 e3 e4) options(vce(robust))
fs_case, tag(aw_groupvar) model(y x1 x2 [aw=aw]) absorb(worker firm) options(groupvar(gv))
fs_case, tag(aw_four) model(y x1 x2 [aw=aw]) absorb(worker firm e1 e2) options(vce(cluster worker)) reproducer
fs_case, tag(fw_groupvar) model(y x1 x2 [fw=fw]) absorb(worker firm) options(groupvar(gv))
fs_case, tag(aw_iv) model(y x1 x2 w1 [aw=aw]) absorb(worker firm) options(`iv') reproducer
fs_case, tag(aw_iv_four) model(y w1 [aw=aw]) absorb(worker firm e1 e2) options(`iv')
fs_case, tag(aw_iv_savefe) model(y x1 x2 w1 [aw=aw]) absorb(worker firm, savefe) options(`iv')
fs_case, tag(aw_four_savefe_wide) model(y c1-c9 x1 x2 [aw=aw]) absorb(worker firm e1 e2, savefe)

if ($FS_FAILURES) {
    display as error "COMPARABLE_FULL_SCOPE_STATA_FAIL $FS_FAILURES"
    exit 9
}
display as result "COMPARABLE_FULL_SCOPE_STATA_PASS"

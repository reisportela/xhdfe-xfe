* xhdfeakm, controls() with factors that have levels only in rows the decomposition does not use. r(b) lists the columns that
* Stata lists for controls() on the rows used, marks as omitted the ones that the control step left out, and keeps the
* coefficients with which the effects and the variance components were computed: y - xb - alpha - psi has mean zero, and the
* differences between levels are those of regress.
*   outside   the rows are outside the connected or leave-out set, with the lowest, the middle or the highest level, and weights
*   earlier   the rows leave before: a control is missing in them, or it is the lag of the first year
*   bases     the base asked for by number, by position or by frequency
*   flat      an estimated coefficient of zero is not an omitted one
*   same      a level that leaves only takes its column away
version 16
clear all
set more off
set linesize 200
local adopath : environment XHDFE_STATA_ADOPATH
if ("`adopath'" != "") adopath ++ "`adopath'"
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global AKM_OPTS worker(w) firm(f) seed(3) draws(5) threads(`threads')
which xhdfeakm

program define make_data
    * 200 workers of six years in 18 firms, with levels 2, 4 and 6 of h, and 15 workers in an isolated firm, all in `left'.
    args left
    clear
    set seed 2812
    quietly set obs 1290
    generate byte apart = _n > 1200
    generate int w = ceil(_n/6)
    quietly bysort w: generate byte t = _n
    generate int f = cond(apart, 900, 1 + floor(18*runiform()))
    generate byte h = cond(apart, `left', 2*(1 + floor(3*runiform())))
    generate byte g = 1 + (runiform() < .5)
    generate byte s = mod(w,2)
    generate byte n = 1 + mod(_n,3)
    generate double x = rnormal()
    generate double z = 3 + rnormal()
    generate double y = x - .3*z + (h==4) + 3*(h==6) - .7*(g==2) + .4*(h==6)*x + mod(w,7)/5 + mod(f,5)/5 + rnormal()/5
    quietly xtset w t
end

* check_controls "<controls>" "<weights>" "<controls whose expansion on the rows used gives the columns>"
program define check_controls
    args controls weights listed
    if ("`listed'" == "") local listed "`controls'"
    foreach name in a_alpha a_psi a_keep xb1 xb0 u {
        capture drop `name'
    }
    quietly regress y x
    local results "`e(cmdline)' `e(N)'"
    quietly xhdfeakm y `weights', $AKM_OPTS controls(`controls') generate(a)
    assert "`e(cmdline)' `e(N)'" == "`results'"
    matrix b1 = r(b)
    local names : colfullnames b1
    local notes "`r(notes)'"
    quietly count if a_keep == 1
    assert r(N) < _N

    * The columns of the expansion on the rows used, whatever their marks. syntax writes ib1.h##c.x as ib1.h x ib1.h#c.x, as
    * it does for the command.
    local 0 ", listed(`listed')"
    syntax, LISTED(varlist numeric fv ts)
    quietly fvexpand `listed' if a_keep == 1
    local expected = ustrregexra(ustrregexra("`r(varlist)'", "(^|[ #])([0-9]+)[bno]+", "$1$2"), "(^|[ #])(c?)o([LFDS0-9]*[.])", "$1$2$3")
    local columns = ustrregexra(ustrregexra("`names'", "(^|[ #])([0-9]+)[bno]+", "$1$2"), "(^|[ #])(c?)o([LFDS0-9]*[.])", "$1$2$3")
    assert "`columns'" == "`expected'"

    * The note counts the columns with a mark, and their number is the redundancy of the regressors beside the effects.
    local omitted
    forvalues j = 1/`=colsof(b1)' {
        _ms_parse_parts `: word `j' of `names''
        if (!r(omit)) continue
        assert b1[1,`j'] == 0
        local omitted = "`omitted'" + cond("`omitted'" == "", "", ",") + "`j'"
    }
    assert strpos("`notes'", "control column(s) `omitted' omitted") > 0 | ("`omitted'" == "" & !strpos("`notes'", "control column"))
    local marked = cond("`omitted'" == "", 0, 1 + strlen("`omitted'") - strlen(subinstr("`omitted'", ",", "", .)))
    quietly regress y i.w i.f if a_keep == 1
    local effects = e(rank)
    quietly regress y i.w i.f `listed' `weights' if a_keep == 1
    assert colsof(b1) - `marked' == e(rank) - `effects'

    * The vector belongs to the saved effects.
    quietly matrix score double xb1 = b1 if a_keep == 1
    quietly generate double u = y - xb1 - a_alpha - a_psi if a_keep == 1
    if ("`weights'" == "") quietly summarize u
    else quietly summarize u [fw=n]
    assert abs(r(mean)) < 1e-10

    * The same regression as regress on the rows used, up to what the effects absorb.
    quietly predict double xb0 if a_keep == 1, xb
    quietly regress xb0 i.w i.f if a_keep == 1
    quietly predict double r0 if a_keep == 1, residuals
    quietly regress xb1 i.w i.f if a_keep == 1
    quietly predict double r1 if a_keep == 1, residuals
    quietly replace r1 = abs(r1 - r0)
    quietly summarize r1, meanonly
    assert r(max) < 1e-8
    drop r0 r1
end

* ---------------------------------------------------------------- outside
foreach left in 1 3 7 {
    make_data `left'
    foreach controls in "i.h x" "x i.h" "x i.h i.g" "i.h##c.x z" "i.h#c.x z" "i.h##i.g x" "i.h#i.g x" "i.s i.h x" "L.i.h x" "z x" {
        check_controls "`controls'" ""
        check_controls "`controls'" "[fw=n]"
    }
}
display "OUTSIDE"

* ---------------------------------------------------------------- earlier
make_data 2
quietly drop if apart
quietly replace h = 1 if mod(_n, 40) == 0
quietly replace x = . if h == 1
check_controls "i.h x" ""
assert "`: colfullnames b1'" == "2bn.h 4.h 6o.h x"
check_controls "i.h#c.z x" ""
make_data 2
quietly drop if apart
quietly replace h = 1 if t == 1
check_controls "i.h L.x" ""
assert "`: colfullnames b1'" == "2bn.h 4.h 6o.h L.x"
display "EARLIER"

* ---------------------------------------------------------------- bases
* By number, the base stays without rows. By position or frequency it is the level that it was among all the rows.
make_data 1
foreach base in "ib1.h x>1b.h 2.h 4.h 6o.h x" "ib(first).h x>2bn.h 4.h 6o.h x" "ib(#1).h x>2bn.h 4.h 6o.h x" "ib(#4).h x>2.h 4.h 6b.h x" ///
    "ib(#3).h x>2.h 4b.h 6.h x" "ib(last).h x>2.h 4.h 6b.h x" "ib4.h x>2.h 4b.h 6.h x" "ibn.h x>2bn.h 4.h 6o.h x" ///
    "ib1.h##c.x>1b.h 2.h 4.h 6o.h x 1b.h#co.x 2.h#c.x 4.h#c.x 6o.h#co.x" "ib1L.h x>1bL.h 2L.h 4L.h 6oL.h x" {
    gettoken controls names : base, parse(">")
    local names = substr("`names'", 2, .)
    check_controls "`controls'" "" "`=ustrregexra("`controls'", "b\(#[0-9]+\)", "b(first)")'"
    assert "`: colfullnames b1'" == "`names'"
}
quietly replace h = 4 if h == 2 & runiform() < .8
check_controls "ib(freq).h x" ""
assert "`: colfullnames b1'" == "2.h 4b.h 6.h x"
display "BASES"

* ---------------------------------------------------------------- flat
make_data 1
generate byte five = 5
quietly xhdfeakm five, $AKM_OPTS controls(i.h x)
matrix b1 = r(b)
matrix zero = J(1, 4, 0)
assert "`: colfullnames b1'" == "2bn.h 4.h 6o.h x" & mreldif(b1, zero) < 1e-12
display "FLAT"

* ---------------------------------------------------------------- same
make_data 3
quietly xhdfeakm y, $AKM_OPTS controls(x i.h) generate(a)
matrix b1 = r(b)
local kss = r(kss_var_psi)
quietly replace h = 2 if apart
quietly xhdfeakm y, $AKM_OPTS controls(x i.h)
assert mreldif(b1, r(b)) == 0 & r(kss_var_psi) == `kss'
assert "`: colfullnames b1'" == "x 2b.h 4.h 6.h"
display "AKM_CONTROL_LEVELS_CONTRACT PASS"

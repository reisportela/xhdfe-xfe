* A regressor written as omitted, o.x, beside another term whose name differs only in the marks: the coefficient belongs to
* the term that was estimated, in either order, as regress gives it. The variables coLx and cLx differ only in a letter that
* also marks an omission. The second of two equal terms, x x, is the omitted one, and its name is o.x.
version 16
clear all
set more off
set linesize 200
local adopath : environment XHDFE_STATA_ADOPATH
if ("`adopath'" != "") adopath ++ "`adopath'"
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
which xhdfe

set seed 2812
set obs 480
generate int id = ceil(_n/8)
quietly bysort id: generate byte t = _n
quietly xtset id t
generate byte h = 1 + mod(floor(7*runiform()),3)
* Level 0 of h only in ids of one row: it leaves with them, and the base of i.h changes after the first count.
quietly expand 2 in 1/6, generate(alone)
quietly replace id = 1000 + _n if alone
quietly replace t = 1 if alone
quietly replace h = 0 if alone
quietly xtset id t
foreach name in x z coLx cLx {
    generate double `name' = rnormal()
}
generate double y = 2*x - z + .5*coLx - 1.5*cLx + .4*(h==2) + .1*mod(id,7) + rnormal()

* The runner executes this file in a separate Stata process.
foreach form in "o.x x" "x o.x" "co.x c.x" "o.x z x" "o.x x i.h" "i.h o.x z x" "o.x i.h##c.z x" "o.coLx cLx" "cLx o.coLx" ///
    "o.coLx cLx coLx" "o.cLx coLx i.h" "oL.x L.x" "L.x oL.x" "o.x L.x x" "oD.x D.x" "D.x z oD.x" "o.x ibn.h x" "o.x ib2.h x" ///
    "ib3.h o.z x z" "x x i.h" "o.x x x z" "z x x x 2.h z" "L.x L.x i.h" "i.h##c.x x" {
    foreach options in "absorb(id)" "absorb(id) vce(cluster id)" "noabsorb" {
        local effects = cond("`options'" == "noabsorb", "", "i.id")
        local vce = cond(strpos("`options'", "vce("), "vce(cluster id)", "")
        * regress on the rows that xhdfe keeps: with an effect, the ids of one row leave.
        quietly regress y `effects' `form' if `=cond("`options'" == "noabsorb", "1", "!alone")', `vce'
        matrix b0 = e(b)
        matrix V0 = e(V)
        local all : colfullnames b0
        quietly fvexpand `form' if e(sample)
        local width : word count `r(varlist)'
        local before = colsof(b0) - 1 - `width'

        foreach name in u xb d low high {
            capture drop `name'
        }
        quietly xhdfe y `form', `options' residuals(u) numthreads(`threads')
        local names : colfullnames e(b)
        matrix b1 = e(b)
        matrix V1 = e(V)
        matrix reason = e(omit_reason)
        assert colsof(b1) == `width' + 1
        local estimated 0
        forvalues j = 1/`width' {
            local name : word `j' of `names'
            local k = `before' + `j'
            * Of ibn.h, the command leaves out the first level and regress the last one.
            if (strpos("`form'", "ibn.") & regexm("`name'", "^[0-9]")) {
                local estimated = `estimated' + (reason[`j',1] == 0)
                continue
            }
            local reference : word `k' of `all'
            assert "`name'" == "`reference'"
            assert abs(b1[1,`j'] - b0[1,`k']) <= 1e-8*max(1, abs(b0[1,`k']))
            _ms_parse_parts `reference'
            if (r(omit)) assert b1[1,`j'] == 0 & V1[`j',`j'] == 0 & reason[`j',1] > 0
            else {
                local ++estimated
                assert reason[`j',1] == 0
                * regress and reghdfe count the clusters apart.
                if ("`vce'" == "") assert abs(sqrt(V1[`j',`j']/V0[`k',`k']) - 1) <= 1e-7
                * The covariances with the terms before it, which that count does not change once they are correlations.
                forvalues i = 1/`=`j'-1' {
                    if (V1[`i',`i'] == 0 | strpos("`form'", "ibn.")) continue
                    local l = `before' + `i'
                    assert abs(V1[`i',`j']/sqrt(V1[`i',`i']*V1[`j',`j']) - V0[`l',`k']/sqrt(V0[`l',`l']*V0[`k',`k'])) <= 1e-7
                }
            }
        }
        assert e(df_m) == `estimated'
        quietly predict double xb if e(sample), xb
        if ("`options'" == "noabsorb") assert abs(y - xb - u) < 1e-9 if e(sample)
        else {
            * The absorbed part is constant within id only when xb uses every estimated coefficient.
            quietly predict double d if e(sample), d
            quietly by id: egen double low = min(d)
            quietly by id: egen double high = max(d)
            assert high - low < 1e-7 & abs(y - xb - d - u) < 1e-9 if e(sample)
        }
    }
    display "HAND_OMITTED_TERM [`form']: `names'"
}
display "HAND_OMITTED_TERM_CONTRACT PASS"

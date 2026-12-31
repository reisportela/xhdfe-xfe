* An effect and the slopes on the same identifiers, written as separate terms of absorb(), and terms with many slopes (27dec2026).
* absorb(firm firm#c.year) is the model of absorb(firm##c.year). The sweeps took the two terms apart, and with calendar years they
* ran out of iterations: r(498). So did eight slopes or more in one term. Synthetic data; no other package is needed.
*   forms     every way of writing the model against regress on centred years, on an unbalanced panel, with other effects beside
*   weights   each kind of weight, clusters, instruments and group(): the numbers of the single term
*   saved     the names and the values of the saved effects, and residuals that do not depend on them
*   many      6, 7, 8, 9 and 16 slopes in one term, beside levels of one, two and k rows
*   sizes     rows around the blocks in which variables are read and written
*   control   with optsettings(mixed_fuse_slopes(off)) the sweeps take the terms apart again, and the fit is refused
* XHDFE_STATA_ADOPATH names the folder of the package and TEST_THREADS the threads (default 4).
version 16
clear all
set more off
set linesize 200
local adopath : env XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xhdfe
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global JE_OPTS numthreads(`threads')
global XHDFE_OPTSETTINGS

* je_near <x> <reference> <limit> <what>: relative beyond one, absolute below
program define je_near
    args got reference limit what
    if (`got' >= . | abs(`got' - `reference') > `limit' * max(1, abs(`reference'))) {
        display as error "`what': " %21.15g `got' " against " %21.15g `reference'
        exit 9
    }
end

program define je_panel
    args firms years
    clear
    set seed 2912
    quietly set obs `= `firms' * `years''
    generate int firm = ceil(_n / `years')
    generate int year = 2005 + mod(_n - 1, `years')
    quietly drop if runiform() < .15 & firm > 2
    generate double yc = year - 2011
    generate double v = 300 + rnormal()
    generate double vc = v - 300
    generate byte h = 1 + floor(5 * runiform())
    generate int cl = 1 + mod(firm, 11)
    generate double w = runiform(.5, 2)
    generate byte f = 1 + (runiform() < .3)
    generate double z = rnormal()
    generate double e = rnormal()
    generate double x = z + .5 * rnormal() + .3 * e
    generate double y = 1 + x + .02 * firm + .01 * firm * yc + .1 * mod(firm, 3) * vc + .2 * h + e
end

* ---------------------------------------------------------------- forms
je_panel 40 14
local i 0
foreach form in "firm firm#c.year" "firm#c.year firm" "firm##c.year firm" "firm firm#c.year year" "year firm#c.year firm" ///
    "firm firm#c.year h year" "firm firm#c.(year v)" "firm#c.year firm firm#c.v h" {
    local r i.firm i.firm#c.yc
    if (strpos("`form'", "v")) local r `r' i.firm#c.vc
    if (strpos(" `form' ", " year ")) local r `r' i.year
    if (strpos(" `form' ", " h ")) local r `r' i.h
    quietly regress y x `r'
    local b = _b[x]
    local rss = e(rss)
    capture drop u
    capture drop _r
    quietly predict double u, resid
    quietly xhdfe y x, absorb(`form') residuals(_r) $JE_OPTS
    je_near `=_b[x]' `b' 1e-9 "`form': b"
    je_near `=e(rss)' `rss' 1e-9 "`form': rss"
    quietly replace u = abs(u - _r)
    quietly summarize u, meanonly
    je_near `=r(max)' 0 1e-6 "`form': residuals"
    assert e(converged) == 1 & e(iterations) <= 100 & e(N) == _N
    local ++i
}
display "FORMS `i'"

* ---------------------------------------------------------------- weights
* <weight> | <options>
generate long row = _n
foreach beside in "" "h" {
    foreach call in "| vce(robust)" "| vce(cluster cl)" "[aw=w] |" "[fw=f] | vce(cluster cl)" "[pw=w] | vce(cluster cl)" "[iw=w] |" ///
        "| endogenous(x) instruments(z)" "[aw=w] | endogenous(x) instruments(z) vce(cluster cl)" "| group(row) vce(cluster cl)" {
        local cut = strpos("`call'", "|")
        local weight = strtrim(substr("`call'", 1, `cut' - 1))
        local options = strtrim(substr("`call'", `cut' + 1, .))
        quietly xhdfe y x `weight', absorb(firm##c.year `beside') `options' $JE_OPTS
        matrix B = e(b)
        matrix V = e(V)
        foreach s in N df_r df_a rss r2 r2_within {
            local `s' = e(`s')
        }
        foreach form in "firm firm#c.year" "firm#c.year firm" {
            quietly xhdfe y x `weight', absorb(`form' `beside') `options' $JE_OPTS
            assert mreldif(e(b), B) < 1e-9 & mreldif(e(V), V) < 1e-9
            assert e(N) == `N' & e(df_r) == `df_r' & e(df_a) == `df_a'
            foreach s in rss r2 r2_within {
                assert reldif(e(`s'), ``s'') < 1e-9
            }
        }
    }
}
display "WEIGHTS"

* ---------------------------------------------------------------- saved
foreach form in "firm firm#c.year h" "firm#c.year h firm" "firm firm#c.(year v)" {
    capture drop _r
    capture drop _s
    capture drop __hdfe*
    capture drop total
    quietly xhdfe y x, absorb(`form') residuals(_r) $JE_OPTS
    local extended "`e(extended_absvars)'"
    quietly xhdfe y x, absorb(`form', savefe) residuals(_s) $JE_OPTS
    assert _r == _s
    assert "`e(extended_absvars)'" == "`extended'"
    generate double total = _b[_cons] + _b[x] * x
    * The columns come in the order of the terms: an effect, or one slope per variable.
    if ("`form'" == "firm firm#c.year h") quietly replace total = total + __hdfe1__ + __hdfe2__Slope1 * year + __hdfe3__
    if ("`form'" == "firm#c.year h firm") quietly replace total = total + __hdfe1__Slope1 * year + __hdfe2__ + __hdfe3__
    if ("`form'" == "firm firm#c.(year v)") quietly replace total = total + __hdfe1__ + __hdfe2__Slope1 * year + __hdfe2__Slope2 * v
    quietly replace total = abs(y - total - _s)
    quietly summarize total, meanonly
    je_near `=r(max)' 0 2e-5 "`form': reconstruction"
}
display "SAVED"

* ---------------------------------------------------------------- many
foreach k in 6 7 8 9 16 {
    clear
    set seed 5
    quietly set obs 600
    generate byte g = 1 + mod(_n, 6)
    quietly replace g = 7 in 1
    quietly replace g = 8 in 2/3
    quietly replace g = 9 in 4/`= 3 + `k''
    generate double x = rnormal()
    generate double y = x + g + rnormal()
    local a ""
    local c ""
    forvalues j = 1/`k' {
        generate double a`j' = 40 + rnormal()
        generate double c`j' = a`j' - 40
        quietly replace y = y + .1 * g * c`j'
        local a `a' a`j'
        local c `c' i.g#c.c`j'
    }
    quietly regress y x i.g `c'
    local b = _b[x]
    local rss = e(rss)
    foreach form in "g##c.(`a')" "g g#c.(`a')" {
        quietly xhdfe y x, absorb(`form') keepsingletons $JE_OPTS
        je_near `=_b[x]' `b' 1e-9 "`k' slopes: b"
        je_near `=e(rss)' `rss' 1e-9 "`k' slopes: rss"
        assert e(iterations) <= 4
    }
}
display "MANY"

* ---------------------------------------------------------------- sizes
foreach n in 8191 8192 8193 16385 {
    clear
    set seed 6
    quietly set obs `n'
    generate int g = 1 + mod(_n, 97)
    generate double a = 2010 + rnormal()
    generate double x = rnormal()
    generate double y = x + .01 * g * (a - 2010) + g + rnormal()
    foreach form in "g##c.a" "g g#c.a" {
        quietly xhdfe y x, absorb(`form', savefe) residuals(_r) $JE_OPTS
        if ("`form'" == "g##c.a") {
            local b = _b[x]
            rename _r u
        }
        else {
            je_near `=_b[x]' `b' 1e-12 "`n' rows"
            quietly replace u = abs(u - _r)
            quietly summarize u, meanonly
            assert r(N) == `n' & r(max) < 1e-8
        }
        drop __hdfe*
    }
}
display "SIZES"

* ---------------------------------------------------------------- control
je_panel 40 14
capture quietly xhdfe y x, absorb(firm firm#c.year) optsettings(mixed_fuse_slopes(off)) maxiter(5000) $JE_OPTS
assert _rc == 498
display "CONTROL"

display "JOINT_EFFECT_SLOPE_CONTRACT PASS"

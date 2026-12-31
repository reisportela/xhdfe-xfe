* Slopes absorbed without the effect of their own identifier, with a slope variable that has a large mean (2.45.2).
*   lag       only slopes, absorb(g#c.z), and a regressor that is z of another period. The model has no constant. What z leaves
*             of the lag is as large as the variation of z, but 1e-5 of its size, and the lag was omitted: the coefficient of the
*             other regressor was then 2.01 instead of .85. A regressor that z does span is still omitted
*   beside    the same slope beside another effect, absorb(g#c.x h). With x at the scale of a year every fit was refused, and
*             with a mean of 40 it took 43,000 iterations. b, se and residuals are those of regress; with weights too
*   effects   savefe in the same fit: the slopes are those of regress and the parts add up to y
*   large     240,000 rows, against xhdfe with the effect as indicators. With a mean of 100,000 the coefficient was 5e-6 off
* Arguments: cpu (default) or cuda. The card takes the terms one at a time, and runs only the first section.
* XHDFE_STATA_ADOPATH names the folder of the package and TEST_THREADS the threads (default 4).
version 16
args backend
clear all
set more off
set linesize 200
if ("`backend'" == "") local backend cpu
local adopath : environment XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xhdfe
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global SW_OPTS numthreads(`threads') gpubackend(`backend')
global XHDFE_OPTSETTINGS

* sw_near <x> <reference> <limit> <what>: relative beyond one, absolute below
program define sw_near
    args got reference limit what
    if (`got' >= . | abs(`got' - `reference') > `limit' * max(1, abs(`reference'))) {
        display as error "`what': " %21.15g `got' " against " %21.15g `reference'
        exit 9
    }
end

* sw_regress <regressor> "<what>": b and se of <regressor> and rss, df_r and residuals (variable u) of the last xhdfe, stored in
* the scalars b, se, rss and df, against the last regress
program define sw_regress
    args name what
    sw_near `=b' `=_b[`name']' 1e-8 "`what': b"
    sw_near `=se / _se[`name']' 1 1e-7 "`what': se"
    sw_near `=rss / e(rss)' 1 1e-9 "`what': rss"
    assert df == e(df_r)
    tempvar u0
    quietly predict double `u0' if e(sample), residuals
    quietly replace `u0' = abs(`u0' - u)
    quietly summarize `u0', meanonly
    sw_near `=r(max)' 0 1e-6 "`what': residuals"
    capture drop u
end
program define sw_keep
    args name
    assert e(converged) == 1
    scalar b = _b[`name']
    scalar se = _se[`name']
    scalar rss = e(rss)
    scalar df = e(df_r)
end

* ---------------------------------------------------------------- lag
set seed 7117
quietly set obs 280
generate int t = _n
quietly tsset t
generate int g = 1 + mod(t, 7)
generate double z = 100000 + rnormal()
generate double q = rnormal() + .37 * (L.z - z)
generate double dz = L.z - z
generate double y = 1 + .8 * q + 2 * dz + rnormal()
generate double w = 1 + mod(t, 5) / 2
foreach weight in "" "[aw=w]" {
    * L.z - z spans the same model as L.z, and the slopes of the groups are orthogonal: regress has no large column to drop.
    quietly xhdfe y q L.z `weight', absorb(g#c.z) residuals(u) $SW_OPTS
    assert e(gpu_used) == ("`backend'" == "cuda")
    if ("`backend'" == "cuda") assert "`e(gpu_backend)'" == "cuda" & "`e(gpu_status)'" == "used"
    assert el(e(omit_reason), 2, 1) == 0
    scalar lag = _b[L.z]
    scalar lag_se = _se[L.z]
    sw_keep q
    quietly regress y q dz ibn.g#c.z `weight', noconstant
    sw_near `=lag' `=_b[dz]' 1e-8 "lag `weight': b of L.z"
    sw_near `=lag_se / _se[dz]' 1 1e-7 "lag `weight': se of L.z"
    sw_regress q "lag `weight'"
}
* The slope variable, and what a group makes of it, are spanned.
generate double gz = g * z
foreach x in z gz {
    quietly xhdfe y q `x', absorb(g#c.z) $SW_OPTS
    assert el(e(omit_reason), 2, 1) == 1 & el(e(b), 1, 2) == 0
}
* A calendar year and its lag: the lag is the year less one, and brings the constant that the model does not have.
clear
quietly set obs 60
generate int id = _n
quietly expand 14
bysort id: generate int year = 2004 + _n
quietly xtset id year
generate int g = 1 + mod(id, 6)
generate double lx = L.year
generate double q = rnormal() + .2 * g + .1 * (year - 2011)
generate double y = 1 + .96 * q + .05 * g * (year - 2011) + rnormal()
quietly xhdfe y q lx, absorb(g#c.year) residuals(u) $SW_OPTS
assert el(e(omit_reason), 2, 1) == 0
sw_keep q
quietly regress y q ibn.g#c.year if e(sample)
sw_regress q "year"
display "LAG"
if ("`backend'" == "cuda") {
    display "SLOPE_WITHOUT_EFFECT_CONTRACT PASS"
    exit
}

* ---------------------------------------------------------------- beside, effects
foreach mean in 0 40 2020 {
    forvalues seed = 1/8 {
        clear
        set seed `=720 + `seed''
        quietly set obs 60
        generate byte g = mod(_n, 6) + 1
        generate byte h = mod(floor(_n / 5), 4) + 1
        generate double x = `mean' + rnormal()
        generate double z = `mean' / 2 + runiform()
        generate double q = rnormal()
        generate double w = .5 + runiform()
        generate byte n = 1 + mod(_n, 3)
        generate double y = 1 + q + .2 * g + rnormal()
        foreach weight in "" "[aw=w]" "[fw=n]" {
            quietly xhdfe y q `weight', absorb(g#c.x h) residuals(u) $SW_OPTS
            assert e(ic) <= 100
            sw_keep q
            quietly regress y q i.g#c.x i.h `weight'
            sw_regress q "beside, mean `mean' `weight'"
        }
        foreach terms in "h g#c.x" "g#c.(x z) h" {
            quietly xhdfe y q, absorb(`terms') residuals(u) $SW_OPTS
            assert e(ic) <= 100
            sw_keep q
            quietly regress y q i.g#c.x i.h `=cond(strpos("`terms'", "z"), "i.g#c.z", "")'
            sw_regress q "beside, mean `mean', `terms'"
        }
        foreach slopes in "x" "x z" {
            quietly xhdfe y q, absorb(g#c.(`slopes') h, savefe) residuals(u) fetolerance(1e-9) $SW_OPTS
            assert e(fe_recovery_iterations) <= 100
            generate double parts = y - _b[q] * q - _b[_cons] - __hdfe2__ - u
            local columns
            forvalues j = 1/`: word count `slopes'' {
                local name : word `j' of `slopes'
                quietly replace parts = parts - __hdfe1__Slope`j' * `name'
                local columns `columns' ibn.g#c.`name'
            }
            quietly replace parts = abs(parts)
            quietly summarize parts, meanonly
            sw_near `=r(max)' 0 1e-7 "effects of `slopes', mean `mean': parts of y"
            quietly regress y q `columns' i.h
            forvalues level = 1/6 {
                quietly summarize __hdfe1__Slope1 if g == `level', meanonly
                assert r(min) == r(max)
                sw_near `=r(min)' `=_b[`level'.g#c.x]' 1e-6 "effects of `slopes', mean `mean': slope of `level'"
            }
            drop __hdfe* u parts
        }
    }
}
display "BESIDE"

* ---------------------------------------------------------------- large
foreach mean in 2020 100000 {
    clear
    set seed 77
    quietly set obs 240000
    generate int g = 1 + mod(_n, 2000)
    generate byte h = 1 + int(8 * runiform())
    generate double x = `mean' + rnormal()
    generate double q = rnormal()
    generate double y = 1 + q + .001 * g * rnormal() + .1 * h + rnormal()
    quietly xhdfe y q, absorb(g#c.x h) $SW_OPTS
    assert e(ic) <= 100
    sw_keep q
    quietly xhdfe y q ibn.h, absorb(g#c.x) $SW_OPTS
    sw_near `=b' `=_b[q]' 1e-8 "large, mean `mean': b"
    sw_near `=se / _se[q]' 1 1e-7 "large, mean `mean': se"
}
display "LARGE"
display "SLOPE_WITHOUT_EFFECT_CONTRACT PASS"

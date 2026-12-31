* The recovery of the saved effects of several slopes in a term, and maxiter() (28dec2026). It takes the slopes together, and
* beside slopes that nearly share a constant it can need more iterations than maxiter(): it then goes on from where it is,
* with the same rule, for as many again. What it saves does not depend on the limit, and beyond twice the limit it is refused.
*   slow      a design that converges slowly, in 38,701 iterations with fetolerance(1e-12), under maxiter(35000). Until 2.45.1
*             it was absorb(g#c.(a b) h k), in 118,016 iterations and with the default limit: since 2.45.2 that one takes 21
*   exact     b = a + u/1024 and d = u + 2^-40 w, so that d is left out and the slopes of u are -1024, 1024 and 0, in 25
*             iterations. Another split of the same fit, such as -.001, .001 and .999999, is not this one
*   refused   the design with more rows, which needs 64 iterations: refused with one iteration fewer than twice the limit allows,
*             and also with a tolerance below the rounding of the effects. It leaves no estimates and no variable
*   checked   the change of the effects is small enough and they do not add up to the fit: r(498), as for the others, not r(198).
*             Standard errors outside the range of a double are r(498) as well, and an error of the call stays r(198)
* XHDFE_STATA_ADOPATH names the folder of the package and TEST_THREADS the threads (default 4).
version 16
clear all
set more off
set linesize 200
local adopath : environment XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xhdfe
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global XHDFE_OPTSETTINGS

* ---------------------------------------------------------------- slow
* Variables of mean 40 and standard deviation 1; in level 1 of g the slope variable a does not vary.
set seed 271206
quietly set obs 120
generate byte g = 1 + mod(_n - 1, 5)
generate byte h = 1 + mod(floor((_n - 1) / 5), 3)
generate byte k = 1 + mod(floor((_n - 1) / 7), 4)
foreach v in x a b c l4 l5 l6 l7 l8 l9 {
    generate double `v' = rnormal()
    quietly summarize `v'
    quietly replace `v' = 40 + (`v' - r(mean)) / r(sd)
}
generate double q = .09 * g + .03 * h + rnormal()
generate double z = rnormal()
generate double noise = rnormal()
generate double d = .75 * z + .2 * q + .3 * noise + rnormal()
generate double y = 1 + .8 * q + .33 * d + .09 * h + .03 * g * (a - 40) - .05 * g * (b - 40) + .1 * (x - 40) + noise
quietly replace a = 41 if g == 1

quietly xhdfe y q, absorb(g#c.(a b) h#c.(x c)) residuals(r0) numthreads(`threads') fetolerance(1e-12)
matrix b0 = e(b)
matrix V0 = e(V)
foreach limit in 35000 400000 {
    quietly xhdfe y q, absorb(g#c.(a b) h#c.(x c), savefe) residuals(r`limit') numthreads(`threads') fetolerance(1e-12) maxiter(`limit')
    assert e(converged) == 1 & e(fe_recovery_converged) == 1 & e(fe_recovery_max_delta) <= 1e-12
    // All the iterations, those beyond maxiter() included. The last few depend on the rounding of the compiler.
    assert inrange(e(fe_recovery_iterations), 38000, 39500)
    assert _b[q] == b0[1,1] & mreldif(e(V), V0) == 0 & r0 == r`limit'
    local iterations`limit' = e(fe_recovery_iterations)
    generate double parts = abs(y - _b[q] * q - (__hdfe1__Slope1 * a + __hdfe1__Slope2 * b + __hdfe2__Slope1 * x + __hdfe2__Slope2 * c) - r`limit')
    quietly summarize parts, meanonly
    assert r(max) < 1e-8
    drop parts
    foreach v in 1__Slope1 1__Slope2 2__Slope1 2__Slope2 {
        rename __hdfe`v' s`limit'_`v'
    }
}
assert `iterations35000' == `iterations400000'
foreach v in 1__Slope1 1__Slope2 2__Slope1 2__Slope2 {
    assert s35000_`v' == s400000_`v'
}
* Each saved slope is the coefficient of regress, to the default tolerance of the fit.
quietly regress y q ibn.g#c.a ibn.g#c.b ibn.h#c.x ibn.h#c.c, noconstant
scalar ref_b = _b[q]
scalar ref_se = _se[q]
forvalues level = 1/5 {
    assert abs(s35000_1__Slope1 - _b[`level'.g#c.a]) < 1e-6 & abs(s35000_1__Slope2 - _b[`level'.g#c.b]) < 1e-6 if g == `level'
}
quietly xhdfe y q, absorb(g#c.(a b) h#c.(x c)) numthreads(`threads')
assert abs(_b[q] - ref_b) < 1e-8 & abs(_se[q] / ref_se - 1) < 1e-7
display "SLOW `iterations35000'"

* ---------------------------------------------------------------- exact
clear
quietly set obs 128
generate long i = _n - 1
generate byte g = 1 + mod(i, 2)
generate byte t = 2 * mod(floor(i / 2), 2) - 1
generate byte u = 2 * mod(floor(i / 4), 2) - 1
generate byte v = 2 * mod(floor(i / 8), 2) - 1
generate byte w = 2 * mod(floor(i / 16), 2) - 1
generate byte j = 1 + mod(floor(i / 32), 4)
generate double H = u * (1 - 2 * (j == 1))
generate byte h = H + 2
generate double a = t
generate double b = t + 2^-10 * u
generate double d = u + 2^-40 * w
generate double y = u + H + v
global JR_OPTS absorptionmethod(gs) numthreads(`threads')
foreach limit in 21 100 100000 {
    capture drop __hdfe*
    quietly xhdfe y, absorb(g##c.(a b d) h, savefe) maxiter(`limit') fetolerance(1e-11) $JR_OPTS
    assert e(fe_recovery_converged) == 1 & abs(e(rss) - 128) < 1e-8
    if (`limit' == 21) assert e(fe_recovery_iterations) > 21
    assert abs(__hdfe1__Slope1 + 1024) < 1e-6 & abs(__hdfe1__Slope2 - 1024) < 1e-6 & __hdfe1__Slope3 == 0
    assert abs(__hdfe1__ + __hdfe2__ - H) < 1e-8
    foreach name in 1__ 1__Slope1 1__Slope2 1__Slope3 2__ {
        if (`limit' == 21) generate double first_`name' = __hdfe`name'
        assert __hdfe`name' == first_`name'
    }
    if (`limit' == 21) local iterations = e(fe_recovery_iterations)
    assert e(fe_recovery_iterations) == `iterations'
}
display "EXACT `iterations'"

* ---------------------------------------------------------------- refused
* jr_refused "<options>": the call is refused with r(498), and the data and e() hold nothing of it
program define jr_refused
    args options
    quietly regress y a
    quietly datasignature
    local before `r(datasignature)'
    capture xhdfe y, absorb(g##c.(a b d) h, savefe) residuals(res) $JR_OPTS `options'
    assert _rc == 498
    assert "`e(cmd)'" == "" & "`: e(scalars)'`: e(macros)'`: e(matrices)'" == ""
    quietly datasignature
    assert "`r(datasignature)'" == "`before'"
end
* H differs from u in one eighth of the rows: the absorption takes 30 iterations and the recovery 64.
quietly expand 2
quietly replace i = _n - 1
quietly replace g = 1 + mod(i, 2)
local half 2
foreach name in t u v w {
    quietly replace `name' = 2 * mod(floor(i / `half'), 2) - 1
    local half = 2 * `half'
}
quietly replace j = 1 + floor(i / 32)
quietly replace H = u * (1 - 2 * (j == 1))
quietly replace h = H + 2
quietly replace a = t
quietly replace b = t + 2^-10 * u
quietly replace d = u + 2^-40 * w
quietly replace y = u + H + v
drop first_*
capture drop __hdfe*
quietly xhdfe y, absorb(g##c.(a b d) h, savefe) residuals(res) fetolerance(1e-13) $JR_OPTS
local needed = e(fe_recovery_iterations)
local enough = ceil(`needed' / 2)
assert e(ic) < `enough'
rename (__hdfe1__ __hdfe1__Slope1 __hdfe1__Slope2 __hdfe1__Slope3 __hdfe2__ res) (all_1 all_2 all_3 all_4 all_5 all_6)
assert abs(all_2 + 1024) < 1e-6 & abs(all_3 - 1024) < 1e-6 & all_4 == 0
quietly xhdfe y, absorb(g##c.(a b d) h, savefe) residuals(res) fetolerance(1e-13) maxiter(`enough') $JR_OPTS
assert e(fe_recovery_iterations) == `needed' & `needed' > `enough'
assert __hdfe1__ == all_1 & __hdfe1__Slope1 == all_2 & __hdfe1__Slope2 == all_3 & __hdfe1__Slope3 == all_4 & __hdfe2__ == all_5 & res == all_6
drop __hdfe* res
local short = `enough' - 1
// The fit itself converges within the limit: it is the recovery that does not.
quietly xhdfe y, absorb(g##c.(a b d) h) maxiter(`short') $JR_OPTS
assert e(converged) == 1
jr_refused "fetolerance(1e-13) maxiter(`short')"
foreach limit in `enough' 1000 {
    jr_refused "fetolerance(1e-16) maxiter(`limit')"
}
display "REFUSED `needed'"

* ---------------------------------------------------------------- checked
clear
quietly set obs 64
generate byte g = ceil(_n / 16)
local half 1
foreach name in a u v q {
    generate double `name' = 2 * mod(floor((_n - 1) / `half'), 2) - 1
    local half = 2 * `half'
}
generate double b = 1000000 + (4 - 2^-19) * a + u
generate double y = u + q
quietly datasignature
local before `r(datasignature)'
foreach limit in 100 1000 {
    quietly regress y a
    capture xhdfe y, absorb(g##c.(a b), savefe) residuals(res) maxiter(`limit') fetolerance(1e-11) $JR_OPTS
    assert _rc == 498
    assert "`e(cmd)'" == ""
    quietly datasignature
    assert "`r(datasignature)'" == "`before'"
}
generate double large = 1e120 * (y + rnormal())
generate double small = 1e-120 * (a + rnormal())
foreach call in "noabsorb" "noabsorb vce(robust)" "absorb(g)" "absorb(g) vce(cluster g u)" {
    capture xhdfe large small, `call' $JR_OPTS
    assert _rc == 498 & "`e(cmd)'" == ""
}
capture xhdfe large small, absorb(g) group(u) aggregation(median) $JR_OPTS
assert _rc == 198
display "JOINT_RECOVERY_CONTRACT PASS"

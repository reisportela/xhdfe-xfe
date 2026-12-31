* Regressors with a large mean, and the covariance of the constant with several ways of clustering (corrections of 27dec2026).
* Synthetic data; no other package is needed.
*   exact     x = 2^m + t and y = 5 + 2t + u, on 40 rows, without absorbed effects: x is never omitted, and b, V and rss are the
*             rational values, for m from 0 to 50 and each variance
*   omitted   a true constant and one of two proportional regressors are still omitted
*   literal   so is a literal constant in a long sample, wherever it stands; the rest is the fit without it
*   dkraay    the variance of Driscoll-Kraay with means that are not powers of two, against the fit on x minus its mean
*   constant  with several ways of clustering, noabsorb gives the matrix of a constant effect, semidefinite, and says that it
*             corrected it, and the F of the regressors comes from that matrix; a definite matrix is not corrected. Every kind of
*             weight, instruments and group()
*   nested    two ways of clustering, one nested in the other, give the covariance of the wider one, though its slope block is
*             singular
*   null      a slope whose covariance is zero in exact arithmetic leaves the constant with the variance of the mean residual
*   beside    with absorbed effects, an omitted regressor leaves the others and the constant as they are without it
*   tdf       ssc(t.df=#) with importance weights and the classical variance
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
global LM_OPTS numthreads(`threads')
global XHDFE_OPTSETTINGS

* ---------------------------------------------------------------- tools
mata:
real scalar lm_far(real scalar got, real scalar reference)
{
    if (missing(got)) return(1)
    return(abs(got - reference) > 1e-12 + 1e-9 * abs(reference))
}
// e(V) of (x, _cons) against the covariance (a, b \ b, c) of (x - M, 1)
void lm_exact(real scalar M, real scalar a, real scalar b, real scalar c)
{
    real matrix V
    V = st_matrix("e(V)")
    if (lm_far(V[1, 1], a) | lm_far(V[1, 2], b - M*a) | lm_far(V[2, 1], b - M*a) | lm_far(V[2, 2], c - 2*M*b + M^2*a)) {
        printf("{err}covariance: %21.13e %21.13e %21.13e\n", V[1, 1], V[1, 2], V[2, 2])
        printf("{err}reference:  %21.13e %21.13e %21.13e\n", a, b - M*a, c - 2*M*b + M^2*a)
        exit(9)
    }
}
// two covariances, relative to the standard errors of the second; the columns are matched by name
void lm_same(string scalar mine, string scalar reference, real scalar limit)
{
    real matrix A, B
    real colvector s
    real rowvector at
    string colvector n, m
    real scalar i, far
    n = st_matrixcolstripe(reference)[., 2]
    m = st_matrixcolstripe(mine)[., 2]
    at = J(1, rows(n), .)
    for (i = 1; i <= rows(n); i++) at[i] = selectindex(m :== n[i])
    A = st_matrix(mine)[at, at]
    B = st_matrix(reference)
    s = sqrt(diagonal(B))
    s = s + (s :== 0)
    far = max(abs(A - B) :/ (s * s'))
    if (far >= . | far > limit) {
        printf("{err}the covariances differ by %9.2e\n", far)
        exit(9)
    }
}
void lm_semidefinite(string scalar name)
{
    real matrix V
    real colvector s
    V = st_matrix(name)
    s = sqrt(abs(diagonal(V)))
    s = s + (s :== 0)
    V = V :/ (s * s')
    if (hasmissing(V) | min(diagonal(V)) < 0 | min(symeigenvalues((V + V') / 2)) < -1e-12 * rows(V)) {
        printf("{err}the covariance is not semidefinite\n")
        exit(9)
    }
}
end

* lm_row <m> <psd flag, or . for either> <weighted 0|1|2> <a> <b> <c> : <options>. Weighted: 1 for aweights and pweights, 2 for
* fweights.
program define lm_row
    _on_colon_parse `0'
    args m flag weighted a b c
    local rest `"`s(after)'"'
    tokenize `"`s(before)'"'
    local M = 2^`1'
    quietly xhdfe y x `rest' $LM_OPTS
    assert _b[x] != 0
    if (`3') mata: assert(!lm_far(st_matrix("e(b)")[1], 3199/1599) & !lm_far(st_matrix("e(b)")[2], (8035 - 3199*2^`1')/1599))
    else mata: assert(!lm_far(st_matrix("e(b)")[1], 2) & !lm_far(st_matrix("e(b)")[2], 5 - 2*2^`1'))
    assert reldif(e(rss), cond(`3' == 2, 127840/1599, cond(`3' == 1, 63920/1599, 40))) < 1e-9
    assert e(vcv_psd_fixed) == `2' | `2' == .
    mata: lm_exact(2^`1', `4', `5', `6')
    display `"EXACT m=`1' `rest'"'
end

* ---------------------------------------------------------------- exact
set obs 40
generate byte t = cond(mod(_n, 2), 1, -1)
generate byte u = cond(mod(ceil(_n/2), 2), 1, -1)
generate int g = ceil(_n/4)
generate int h = 1 + mod(_n*3, 7)
generate int tt = 1 + mod(_n - 1, 4)
generate int pair = ceil(_n/2)
generate double w = 1 + mod(_n, 3)
generate int f = 1 + mod(_n, 3)
generate double y = 5 + 2*t + u
xtset g tt
foreach m in 0 10 20 24 25 26 27 30 40 50 {
    capture drop x
    generate double x = 2^`m' + t
    lm_row `m' 0 0 1/38 0 1/38                   : , noabsorb
    lm_row `m' 0 0 1/38 0 1/38                   : , noabsorb vce(robust)
    lm_row `m' 0 0 0 0 0                         : , noabsorb vce(cluster g)
    lm_row `m' 0 0 637/60800 0 91/12160          : , noabsorb vce(cluster h)
    lm_row `m' 0 0 39/152 0 65/152               : , noabsorb vce(dkraay 2)
    * With a large mean these two are singular as represented, and rounding can ask for the correction.
    local definite = cond(`m' <= 20, 0, .)
    lm_row `m' `definite' 0 91/304 0 2249/7600   : , noabsorb vce(cluster h tt)
    lm_row `m' `definite' 0 403/1520 0 1989/7600 : , noabsorb vce(cluster g h tt)
    lm_row `m' 1 0 0 0 0                         : , noabsorb vce(cluster g h)
    lm_row `m' 1 0 0 0 0                         : , noabsorb vce(cluster g h pair)
    lm_row `m' 0 1 1278400/48579219 31960/48579219 1278400/48579219 : [aw=w], noabsorb
    lm_row `m' 0 2 2842101207113/169968015193626 65815272880/84984007596813 2307642866879/169968015193626 : [fw=f], noabsorb vce(cluster h)
    lm_row `m' 0 1 3793046737840/124207395718419 28060316800/124207395718419 3793046737840/124207395718419 : [pw=w], noabsorb
}

* ---------------------------------------------------------------- omitted
generate double cte = 2^30
generate double twice = 2*x
foreach vce in "" "vce(cluster h)" "vce(cluster h tt)" "vce(dkraay 2)" {
    quietly xhdfe y t cte, noabsorb `vce' $LM_OPTS
    assert _b[cte] == 0 & reldif(_b[t], 2) < 1e-9
    quietly xhdfe y x twice, noabsorb `vce' $LM_OPTS
    assert _b[twice] == 0 & reldif(_b[x], 2) < 1e-9
}
display "OMITTED"

* ---------------------------------------------------------------- literal
* The rounding that centring leaves on the diagonal of a constant grows with the rows. From some tens of thousands on, a literal
* constant could pass for a regressor, and the fit was refused with r(198).
clear
set seed 1
set obs 100000
generate double x1 = rnormal()
generate double x2 = rnormal()
generate double z1 = x1 + rnormal()
generate double y = x1 + 2*x2 + rnormal()
generate int g = 1 + mod(_n, 20)
generate long row = _n
generate double w = runiform(.5, 2)
generate int f = 1 + (runiform() < .3)
generate double cte = .
generate double nearly = .
foreach options in "" "vce(robust)" "vce(cluster g)" "group(row)" "endogenous(x1) instruments(z1)" "endogenous(x1) instruments(z1) vce(cluster g)" {
    foreach weight in "" "[aw=w]" "[fw=f]" {
        if (strpos("`options'", "group") & "`weight'" != "") continue
        quietly xhdfe y x1 x2 `weight', noabsorb `options' $LM_OPTS
        matrix B = e(b)
        matrix R = e(V)
        foreach value in .1 .001 1/3 {
            quietly replace cte = `value'
            foreach x in "cte x1 x2" "x1 cte x2" "x1 x2 cte" {
                quietly xhdfe y `x' `weight', noabsorb `options' $LM_OPTS
                assert _b[cte] == 0 & reldif(_b[x1], B[1, 1]) < 1e-12 & reldif(_b[x2], B[1, 2]) < 1e-12 & reldif(_b[_cons], B[1, 3]) < 1e-12
                matrix V = e(V)
                mata: lm_same("V", "R", 1e-12)
            }
            quietly replace nearly = cond(_n == 7, 1, cte)
            quietly xhdfe y x1 nearly x2 `weight', noabsorb `options' $LM_OPTS
            assert _b[nearly] != 0
        }
    }
}
* Equal within blocks of 160 rows, but not from one block to the next: a regressor. Constant but for rows of zero weight: a constant.
clear
set obs 7680
generate double t = 1 - 2*mod(_n, 2)
generate double r = 1 - 2*mod(floor((_n - 1)/2), 2)
generate double y = 5 + 2*t + r
generate double blocks = 2^30 + 1 - 2*mod(ceil(_n/160), 2)
generate double yb = 5 + 2*(blocks - 2^30) + r
generate double most = cond(_n <= 160, 123, .1)
generate double w = _n > 160
generate int g = mod(_n, 5)
foreach vce in "" "vce(cluster g)" {
    quietly xhdfe yb blocks, noabsorb `vce' $LM_OPTS
    assert reldif(_b[blocks], 2) < 1e-9
    quietly xhdfe y t most [aw=w], noabsorb `vce' $LM_OPTS
    assert _b[most] == 0 & reldif(_b[t], 2) < 1e-9 & e(N) == 7520
}
display "LITERAL"

* ---------------------------------------------------------------- dkraay
* Four rows, x = 2^27 + t: the covariance of (t, 1) is (0, 0 \ 0, 3/2) with one lag term.
clear
set obs 4
generate byte t = cond(mod(_n, 2), 1, -1)
generate byte u = cond(mod(ceil(_n/2), 2), 1, -1)
generate double y = 5 + 2*t + u
generate byte id = cond(mod(_n, 2), 1, 2)
generate byte period = ceil(_n/2)
generate double x = 2^27 + t
sort id period
xtset id period
quietly xhdfe y x, noabsorb vce(dkraay 1) $LM_OPTS
mata: lm_exact(2^27, 0, 0, 3/2)
* Continuous data. In double, the centred sum of squares of x1 is then sometimes positive by rounding alone.
clear
set seed 12270
set obs 240
generate int id = 1 + mod(_n - 1, 12)
generate int tt = 1 + floor((_n - 1)/12)
generate double w = exp(.5*rnormal())
generate double e = rnormal() + cos(tt)
generate double x0 = .
xtset id tt
foreach M in 98765432.1 300000007 1234567890.1 27000000000 1798365600000 60000000000123 {
    forvalues r = 1/3 {
        capture drop x1 d y
        quietly replace x0 = rnormal()
        generate double x1 = `M' + x0
        generate double d = x1 - `M'
        generate double y = 1 + .5*d + e
        foreach vce in "cluster id" "dkraay 1" "dkraay 4" {
            foreach weight in "" "[aw=w]" {
                quietly xhdfe y d `weight', noabsorb vce(`vce') $LM_OPTS
                matrix D = e(V)
                quietly xhdfe y x1 `weight', noabsorb vce(`vce') $LM_OPTS
                assert _b[x1] != 0
                mata: lm_exact(`M', st_matrix("D")[1, 1], st_matrix("D")[1, 2], st_matrix("D")[2, 2])
            }
        }
    }
}
display "DKRAAY"

* ---------------------------------------------------------------- constant
* Clusters of three and four groups. The closed form of the rule for one regressor (tests/centred_rank_iweight_contract.cpp).
clear
set obs 60
generate double x = mod(_n, 5) - 2
generate double y = 2 + x + (mod(_n, 3) - 1)*(x + cond(mod(_n, 2), 1, -1)*(1 - x))
generate int a = 1 + mod(_n, 3)
generate int b = 1 + mod(_n, 4)
generate int c = 1 + mod(_n, 5)
generate int f = 1 + (x == 0)
generate double w = 1 + mod(_n, 7)/4
generate double x2 = mod(_n^2, 11) + 1000
generate double twice = 2*x
generate byte one = 1
quietly xhdfe y x, noabsorb vce(cluster a b) $LM_OPTS
assert e(vcv_psd_fixed) == 1
mata: assert(!lm_far(st_matrix("e(V)")[1, 1], 59/348) & !lm_far(st_matrix("e(V)")[1, 2], .064744675486351926971) & !lm_far(st_matrix("e(V)")[2, 2], .024724945853116796706))
quietly lincom x - _cons
assert r(se) < .
quietly xhdfe y x [fw=f], noabsorb vce(cluster a b) $LM_OPTS
assert e(vcv_psd_fixed) == 1
mata: assert(!lm_far(st_matrix("e(V)")[1, 1], 71/420) & !lm_far(st_matrix("e(V)")[1, 2], .062010228563325242433) & !lm_far(st_matrix("e(V)")[2, 2], .022746658415772561398))
* The same model with a constant effect, also with an omitted regressor, which changes nothing for the others.
local fits 0
foreach weight in "" "[aw=w]" "[fw=f]" "[pw=w]" "[iw=w]" {
    local corrected 0
    foreach x in "x" "x x2" "x2" "x twice x2" "" {
        foreach ways in "a b" "a b c" "b c" {
            quietly xhdfe y `x' `weight', absorb(one) vce(cluster `ways') $LM_OPTS
            matrix R = e(V)
            local F = e(F)
            quietly xhdfe y `x' `weight', noabsorb vce(cluster `ways') $LM_OPTS
            matrix V = e(V)
            mata: lm_same("V", "R", 1e-9)
            mata: lm_semidefinite("V")
            assert reldif(e(F), `F') < 1e-9 | (e(F) >= . & `F' >= .)
            if (e(vcv_psd_fixed) == 1) local corrected = `corrected' + 1
            local fits = `fits' + 1
        }
    }
    assert `corrected' > 0
}
quietly xhdfe y x x2 [aw=w], noabsorb vce(cluster a b) $LM_OPTS
assert e(vcv_psd_fixed) == 1
local F = e(F)
quietly test x x2
assert reldif(r(F), `F') < 1e-9
* With instruments, on 90 rows. In the first fit the variance of the constant was negative, and its standard error missing.
clear
set seed 99
set obs 90
generate int a = 1 + mod(_n, 3)
generate int b = 1 + mod(_n, 4)
generate int c = 1 + mod(_n, 5)
generate double x1 = rnormal()
generate double x2 = rnormal() + .3*a
generate double y = 2 + x1 + rnormal() + .5*a
generate double z1 = rnormal()
generate double z2 = x1 + rnormal()
generate double w = 1 + mod(_n, 7)/4
generate byte one = 1
foreach weight in "" "[aw=w]" {
    foreach instruments in "z1" "z1 z2" {
        foreach ways in "a b" "a b c" {
            local fit x2 x1 `weight', endogenous(x1) instruments(`instruments') vce(cluster `ways') $LM_OPTS
            quietly xhdfe y `fit' absorb(one)
            matrix R = e(V)
            quietly xhdfe y `fit' noabsorb
            matrix V = e(V)
            assert e(vcv_psd_fixed) == 1 & _se[_cons] < .
            mata: lm_same("V", "R", 1e-9)
            mata: lm_semidefinite("V")
            local fits = `fits' + 1
        }
    }
}
* Residuals that cancel within each cell of the clusters: the terms of the covariance are up to 2^54 times larger than the
* covariance, and the decision to correct it is still that of a constant effect.
clear
set obs 16
generate byte a = mod(floor((_n - 1)/8), 2)
generate byte b = mod(floor((_n - 1)/4), 2)
generate double x = 1 - 2*mod(floor((_n - 1)/2), 2)
generate double z = 2*x
generate byte one = 1
generate double y = .
foreach pattern in "2*(2*a-1)*(1+x) + (2*a-1)*(2*b-1)*(x-1)" "(2*a-1)*(1+x) + 2*(2*a-1)*(2*b-1)" {
    foreach power in 0 24 27 30 {
        quietly replace y = 5 + 2*x + 2^`power'*(1 - 2*mod(_n - 1, 2)) + `pattern'
        foreach iv in "" "endogenous(x) instruments(z)" {
            quietly xhdfe y x, absorb(one) `iv' vce(cluster a b) $LM_OPTS
            matrix R = e(V)
            quietly lincom x - _cons
            local se = r(se)
            quietly xhdfe y x, noabsorb `iv' vce(cluster a b) $LM_OPTS
            matrix V = e(V)
            assert e(vcv_psd_fixed) == 1 & _se[_cons] < .
            mata: lm_same("V", "R", 1e-9)
            mata: lm_semidefinite("V")
            quietly lincom x - _cons
            assert reldif(r(se), `se') < 1e-8
            local fits = `fits' + 1
        }
    }
}
* The last of these rows through group(), with one of them repeated.
quietly xhdfe y x, noabsorb vce(cluster a b) $LM_OPTS
matrix R = e(V)
generate int row = _n
expand 2 in 1
quietly xhdfe y x, noabsorb group(row) vce(cluster a b) $LM_OPTS
matrix V = e(V)
assert e(N) == 16 & e(vcv_psd_fixed) == 1 & _se[_cons] < .
mata: lm_same("V", "R", 1e-12)
display "CONSTANT `fits' fits"
* Definite matrices are left alone.
clear
set seed 20261227
set obs 400
generate int a = 1 + floor(8*runiform())
generate int b = 1 + floor(9*runiform())
generate double x1 = rnormal() + .3*a
generate double x2 = rnormal() - .2*b + 1000
generate double y = 1 + .5*x1 - .25*x2 + .4*(a - 4) - .3*(b - 5) + rnormal()
foreach x in "x1" "x1 x2" {
    quietly xhdfe y `x', noabsorb vce(cluster a b) $LM_OPTS
    assert e(vcv_psd_fixed) == 0
}

* ---------------------------------------------------------------- nested
* With b nested in a, the covariance of vce(cluster a b) is that of vce(cluster a). Two groups and four regressors make the slope
* block singular: its zeros come out of the decomposition as rounding of either sign, and the repair divided by the positive ones.
* These samples gave the constant a standard error up to thirty times too large with means of zero, and any with large ones.
foreach mean in 0 100000 {
    foreach seed in 8 18 25 43 49 71 98 111 126 130 180 196 218 223 {
        quietly {
            clear
            set seed `seed'
            set obs 60
            generate byte a = 1 + (runiform() < .5)
            generate byte b = 2*a + (runiform() < .5)
            generate byte one = 1
            generate byte id = 1 + mod(_n, 6)
            forvalues j = 1/4 {
                generate double x`j' = `mean' + rnormal()
            }
            generate double y = x1 - x2 + x3 + rnormal()
        }
        foreach effects in "noabsorb" "absorb(one)" "absorb(id)" {
            quietly xhdfe y x1-x4, `effects' vce(cluster a) $LM_OPTS
            matrix R = e(V)
            quietly xhdfe y x1-x4, `effects' vce(cluster a b) $LM_OPTS
            matrix V = e(V)
            mata: lm_same("V", "R", 1e-6)
        }
    }
}
display "NESTED"

* ---------------------------------------------------------------- null
* Regressors balanced in each cell of the clusters and residuals constant in it: V[x,x] = 0 and V[_cons,_cons] = 11/20. What is computed
* for the slope is rounding, and the repair multiplied the variance of the constant by a quotient of two roundings.
clear
set obs 12
generate byte a = mod(floor((_n - 1)/6), 2)
generate byte b = mod(floor((_n - 1)/3), 2)
generate double t = mod(_n - 1, 3) - 1
generate byte one = 1
generate double y = 5 + 2*t + 2*a - 1
generate double x = .
foreach mean in 1.5 6.25 27 31.5 61 72 74 1000.3 {
    quietly replace x = `mean' + t
    foreach effects in "noabsorb" "absorb(one)" {
        quietly xhdfe y x, `effects' vce(cluster a b) $LM_OPTS
        mata: assert(abs(st_matrix("e(V)")[2, 2] - .55) < 1e-8 & abs(st_matrix("e(V)")[1, 1]) < 1e-12)
    }
}
* Here the matrix of noabsorb is semidefinite in exact arithmetic, four entries of 11/20, and came out indefinite.
quietly replace x = 43 + t
quietly replace y = 5 + 2*t + (2*a - 1)*(x + 1)
quietly xhdfe y x, noabsorb vce(cluster a b) $LM_OPTS
mata: assert(max(abs(st_matrix("e(V)") :- .55)) < 1e-9)
display "NULL"

* ---------------------------------------------------------------- beside
* With the omitted regressor in the second place, its row of zeros gave the constant a standard error up to a thousand times too large
* in one data set in fifty, by rounding; hence the number of data sets.
local corrected 0
set seed 615
forvalues r = 1/120 {
    quietly {
        clear
        set obs 120
        generate int a = 1 + floor(6*runiform())
        generate int b = 1 + floor(8*runiform())
        generate int id = 1 + mod(_n, 12)
        generate double x1 = rnormal() + .3*a
        generate double twice = 2*x1
        generate double x2 = rnormal() - .2*b + 50
        generate double x3 = rnormal() + 500
        generate double z1 = x2 + rnormal()
        generate double z2 = x2 + rnormal()
        generate double w = exp(.5*rnormal())
        generate double y = x1 - .5*x2 + .2*x3 + .5*rnormal() + .1*a
        foreach options in "" "endogenous(x2) instruments(z1 z2)" {
            foreach weight in "" "[aw=w]" {
                xhdfe y x1 x2 x3 `weight', absorb(id) vce(cluster a b) `options' $LM_OPTS
                if (e(vcv_psd_fixed) == 0) continue
                matrix R = e(V)
                xhdfe y x1 twice x2 x3 `weight', absorb(id) vce(cluster a b) `options' $LM_OPTS
                assert _b[twice] == 0 & e(vcv_psd_fixed) == 1
                matrix V = e(V)
                noisily mata: lm_same("V", "R", 1e-9)
                noisily mata: lm_semidefinite("R")
                local corrected = `corrected' + 1
            }
        }
    }
}
assert `corrected' > 300
display "BESIDE `corrected' corrected fits"

* ---------------------------------------------------------------- tdf
generate double unit = 1
quietly xhdfe y x1 x2 [iw=unit], absorb(id) $LM_OPTS
matrix V = e(V)
local own = e(df_r)
quietly xhdfe y x1 x2 [iw=unit], absorb(id) ssc(t.df=12) $LM_OPTS
matrix T = r(table)
assert e(df_r) == 12 & e(df_r_unadj) == `own' & mreldif(e(V), V) == 0
quietly xhdfe y x1 x2 [aw=unit], absorb(id) ssc(t.df=12) $LM_OPTS
assert mreldif(r(table), T) == 0
quietly xhdfe y x1 x2 [iw=w], absorb(id) ssc(t.df=12) $LM_OPTS
assert e(df_r) == 12
display "TDF"

display "LARGE_MEAN_PSD_CONTRACT PASS"

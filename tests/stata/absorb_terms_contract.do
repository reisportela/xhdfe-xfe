* absorb() terms: interactions of any order with slopes, indicator slopes such as
* i.id##1.g, wildcards, names and abbreviations, against the same model written by
* hand, regress with indicators and, where it accepts the term, reghdfe. Also the
* corrections of 24dec2026 (docs/LICOES_AUDITORIA_244_20261224.md):
*   constant   the constant and predict, xb do not depend on savefe
*   rank       the degrees of freedom of g##c.(z w) do not depend on the order of z and w
*   names      an omitted level of i.g#c.z leaves no repeated name in e(b); margins runs
*   threshold  a loose tolerance() does not omit regressors as collinear
*   marker     an omitted continuous regressor keeps its o. in e(b)
*   cmdline    e(cmdline) starts with the name of the command
*   output     a slope adds no line of the parser to the output (in a do-file under version 17 or earlier)
version 16
clear all
set more off
set linesize 160
args backend
if ("`backend'" == "") local backend cpu
local adopath : env XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xhdfe
which reghdfe
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 2
global ZZ_OPTS numthreads(`threads') gpubackend(`backend')
global ZZ_COUNTS N df_a df_r df_m rss df_a_initial N_hdfe N_hdfe_extended

program define zz_same
    args term byhand
    quietly xhdfe y x1 x2, absorb(`term') $ZZ_OPTS
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    foreach k of global ZZ_COUNTS {
        tempname s_`k'
        scalar `s_`k'' = e(`k')
    }
    quietly xhdfe y x1 x2, absorb(`byhand') $ZZ_OPTS
    display "SAME absorb(`term') = absorb(`byhand') b=" mreldif(`b', e(b)) " V=" mreldif(`V', e(V))
    assert mreldif(`b', e(b)) < 1e-12
    assert mreldif(`V', e(V)) < 1e-12
    foreach k of global ZZ_COUNTS {
        assert reldif(`s_`k'', e(`k')) < 1e-12
    }
end

program define zz_reference
    args term
    tempname b V
    quietly xhdfe y x1 x2, absorb(`term') $ZZ_OPTS
    matrix `b' = e(b)
    matrix `V' = e(V)
    foreach k in N df_a df_r df_m {
        tempname s_`k'
        scalar `s_`k'' = e(`k')
    }
    quietly reghdfe y x1 x2, absorb(`term') tolerance(1e-12)
    display "REFERENCE absorb(`term') b=" mreldif(`b', e(b)) " V=" mreldif(`V', e(V))
    assert mreldif(`b', e(b)) < 1e-8
    assert mreldif(`V', e(V)) < 1e-7
    foreach k in N df_a df_r df_m {
        assert `s_`k'' == e(`k')
    }
end

program define zz_refused
    args rc term
    capture xhdfe y x1 x2, absorb(`term') $ZZ_OPTS
    display "REFUSED absorb(`term') r(" _rc ")"
    assert _rc == `rc'
end

set seed 5
set obs 3000
generate long id1 = ceil(runiform()*60)
generate long id2 = ceil(runiform()*4)
generate byte id3 = ceil(runiform()*5)
generate str4 s = "f" + string(id3)
generate double z = rnormal()
generate double w = rnormal() + z
generate double x1 = rnormal() + id1/30 + (id2==1)*z
generate double x2 = rnormal() + z*id3/5
generate double y = x1 - x2 + id1/20 + (id2==1)*mod(id1,7)/5 + z*mod(id1,5)/9 + rnormal()
generate t = _n
tsset t
egen long c23 = group(id2 id3)
forvalues j = 1/3 {
    generate byte d`j' = id2 == `j'
}

* Interactions of several identifiers with slopes.
zz_same "id2#id3##c.z" "c23##c.z"
zz_same "i.id2#i.id3#c.z" "c23#c.z"
zz_same "id2##id3##c.z" "c23##c.z"
zz_same "c.z#id2#id3" "c23#c.z"
zz_same "c.z##id2#id3" "c23##c.z"
zz_same "id2#c.z#id3" "c23#c.z"
zz_same "id2#id3##c.(z w)" "c23##c.(z w)"
zz_same "id2#id3##(c.z c.w)" "c23##c.(z w)"
zz_same "id1##(c.z c.w)" "id1##c.(z w)"
zz_same "id1#(c.z c.w)" "id1#c.(z w)"
zz_same "id2#id3 id2#id3#c.z" "c23 c23#c.z"
zz_same "s#id2##c.z" "c23##c.z"
* One level of a factor as the slope: the slope of its indicator.
zz_same "i.id1##1.id2" "id1##c.d1"
zz_same "i.id1#1.id2" "id1#c.d1"
zz_same "id1##i1.id2" "id1##c.d1"
zz_same "1.id2##i.id1" "id1##c.d1"
zz_same "id1##i(1 2 3).id2" "id1##c.(d1 d2 d3)"
zz_same "id1##i(1/3).id2" "id1##c.(d1 d2 d3)"
zz_same "id1##(1.id2 c.z)" "id1##c.(d1 z)"
zz_same "id2#id3##1.id2" "c23##c.d1"
zz_same "s##1.id2" "id3##c.d1"
* Repetitions, wildcards, bases, abbreviations and time-series operators.
zz_same "id1##c.(z z)" "id1##c.z"
zz_same "id?" "id1 id2 id3"
zz_same "ib(last).id1 I.id2" "id1 id2"
zz_same "ib(last).id1##c.z" "id1##c.z"
zz_same "id1##cL.z" "id1##c.L.z"
zz_same "id1##c.(L.z w)" "id1##c.L.z id1#c.w"

* The indicator slopes against regress with every indicator.
tempname b1 se1
quietly xhdfe y x1 x2, absorb(i.id1##1.id2) $ZZ_OPTS
foreach v in x1 x2 {
    scalar `b1'_`v' = _b[`v']
    scalar `se1'_`v' = _se[`v']
}
local dfr = e(df_r)
quietly regress y x1 x2 ibn.id1 ibn.id1#c.d1, noconstant
assert e(df_r) == `dfr'
foreach v in x1 x2 {
    assert abs(_b[`v'] - `b1'_`v') < 1e-9
    assert reldif(_se[`v'], `se1'_`v') < 1e-8
}

* reghdfe, where it takes the same term.
foreach term in "id2#id3##c.z" "id2#id3#c.z" "id1##c.(z w)" "id1 id2#id3#c.z" "id1##c.z id2#id3" {
    zz_reference "`term'"
}

* Names of saved effects.
zz_same "fe = id1" "id1"
capture drop fe
zz_same "id1 fe=id2##c.(z w)" "id1 id2##c.(z w)"
confirm variable fe feSlope1 feSlope2
drop fe*
quietly xhdfe y x1 x2, absorb(fe=id1##1.id2) $ZZ_OPTS
confirm variable fe feSlope1
capture xhdfe y x1 x2, absorb(fe=id1##1.id2) $ZZ_OPTS
assert _rc == 110
quietly xhdfe y x1 x2, absorb(fe=id1##1.id2, replace) $ZZ_OPTS
drop fe*

* What stays refused, with no estimates left.
zz_refused 198 "id2##id3#c.z"
zz_refused 198 "id2#c.z#c.w"
zz_refused 198 "c.z"
zz_refused 198 "1.id2"
zz_refused 198 "id1##c.z##c.w"
zz_refused 198 "id1#(id2 id3)"
zz_refused 198 "i.(id1 id2)"
zz_refused 111 "id1##c.nada"

* constant
foreach term in "id2 id1#c.z" "id1 id1#c.z" "id1##c.(z w)" "id1##c.z id2" {
    quietly xhdfe y x1 x2, absorb(`term') $ZZ_OPTS
    scalar `b1'_c = _b[_cons]
    quietly predict double xb0, xb
    quietly xhdfe y x1 x2, absorb(`term', savefe) $ZZ_OPTS
    display "CONSTANT absorb(`term') " reldif(_b[_cons], `b1'_c)
    assert reldif(_b[_cons], `b1'_c) < 1e-9
    quietly predict double xb1, xb
    assert reldif(xb0, xb1) < 1e-8
    drop xb0 xb1 __hdfe*
}

* rank: w is constant and not zero in five of the thirty groups.
preserve
clear
set seed 2
set obs 300
generate id = 1 + mod(_n, 30)
generate double x = rnormal()
generate double z = rnormal()
generate double w = cond(id <= 5, 3, rnormal())
generate double y = x + id/10 + 0.5*z + 0.2*w + rnormal()
quietly regress y x ibn.id ibn.id#c.z ibn.id#c.w
scalar `se1'_r = _se[x]
local dfa = e(rank) - 1
local dfr = e(df_r)
foreach term in "id##c.(z w)" "id##c.(w z)" {
    quietly xhdfe y x, absorb(`term') $ZZ_OPTS
    display "RANK absorb(`term') df_a=" e(df_a) " df_r=" e(df_r) " se=" reldif(_se[x], `se1'_r)
    assert e(df_a) == `dfa' & e(df_r) == `dfr'
    assert reldif(_se[x], `se1'_r) < 1e-8
}
restore

* names, threshold, marker, cmdline
preserve
clear
set seed 3
set obs 300
generate id = 1 + mod(_n, 30)
generate f = 1 + mod(_n, 7)
generate byte g = 1 + (runiform() < .5)
generate double z = rnormal()
generate double x = rnormal()
generate double y = x + id/10 + 0.5*z + 0.3*z*(g == 2) + rnormal()
quietly xhdfe y x i.g#c.z, absorb(id##c.z) $ZZ_OPTS
local names : colfullnames e(b)
local unique : list uniq names
assert "`names'" == "`unique'"
quietly margins, dydx(z)
quietly xhdfe y x z, absorb(id##c.z) $ZZ_OPTS
local names : colfullnames e(b)
display "MARKER `names'"
assert "`names'" == "x o.z _cons"
assert substr(`"`e(cmdline)'"', 1, 6) == "xhdfe "
foreach tol in 0.1 0.05 0.0001 {
    quietly xhdfe y x, absorb(id f) tolerance(`tol') $ZZ_OPTS
    display "THRESHOLD tolerance(`tol') df_m=" e(df_m) " b=" _b[x]
    assert e(df_m) == 1 & abs(_b[x] - 1) < 0.5
}

* output: from one message to the next the log holds the results only
tempfile shown
foreach term in "id##c.z" "id#c.z" "id##c.(z x)" "id##cL.z" "id##1.g" "id##(1.g c.z)" {
    capture tsset, clear
    if ("`term'" == "id##cL.z") {
        bysort id: generate t = _n
        quietly tsset id t
    }
    quietly log using `"`shown'"', text replace name(zz_shown)
    capture noisily xhdfe y f, absorb(`term') $ZZ_OPTS
    local rc = _rc
    quietly log close zz_shown
    assert `rc' == 0
    file open zz_h using `"`shown'"', read text
    file read zz_h line
    while (r(eof) == 0) {
        assert !strpos(`"`macval(line)'"', "invalid number") & !strpos(`"`macval(line)'"', "outside of allowed range")
        file read zz_h line
    }
    file close zz_h
}
restore

* exact: a unit with one row, kept because its frequency weight is above one, that its own slope fits exactly. What the
* sweeps leave in that row is far below the normal range of a double, and the variance must not refuse the fit for it.
clear
set seed 1003
set obs 800
generate int id1 = 1 + mod(_n * 7, 40)
generate int id3 = 1 + floor((id1 - 1) / 8)
generate double z = rnormal()
generate double x1 = rnormal() + id1 / 40
generate double x2 = rnormal() + .2 * z
replace z = 0 if id1 <= 8
bysort id1 (x1): drop if id1 >= 33 & _n > 1
generate double y = .5 * x1 - .3 * x2 + id1 / 13 + z * mod(id1, 3) + rnormal()
generate byte fw = 1 + mod(_n, 3)
quietly count if id1 >= 33 & fw > 1
assert r(N) > 0
foreach v in unadjusted robust "cluster id1" {
    foreach term in "id3 id1#c.z" "id3##c.z id1" {
        local indicators = cond("`term'" == "id3 id1#c.z", "i.id3 i.id1#c.z", "i.id3 i.id3#c.z i.id1")
        local by_hand = cond("`v'" == "unadjusted", "ols", "`v'")
        quietly regress y x1 x2 `indicators' [fw=fw], vce(`by_hand')
        scalar zz_b = _b[x1]
        scalar zz_se = _se[x1]
        scalar zz_df = e(df_r)
        scalar zz_n = e(N)
        * xhdfe leaves out the units of one row with weight one: other counts, the same estimates
        quietly count if id1 >= 33 & fw == 1
        scalar zz_kept = zz_n - r(N)
        quietly xhdfe y x1 x2 [fw=fw], absorb(`term') vce(`v') tolerance(1e-10) $ZZ_OPTS
        display "EXACT absorb(`term') vce(`v') b=" reldif(_b[x1], zz_b) " N=" e(N) " df_r=" e(df_r) " " zz_df
        assert e(N) == zz_kept
        assert reldif(_b[x1], zz_b) < 1e-10
        * the same variance up to the counts each command uses
        if ("`v'" == "unadjusted") assert reldif(_se[x1] * sqrt(e(df_r)), zz_se * sqrt(zz_df)) < 1e-8
        if ("`v'" == "robust") assert reldif(_se[x1] * sqrt(e(df_r) / e(N)), zz_se * sqrt(zz_df / zz_n)) < 1e-8
    }
}

display "ABSORB_TERMS_CONTRACT_PASS `backend'"

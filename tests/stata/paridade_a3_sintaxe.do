* A3, part 1. Synthetic data, CPU only. Compare the coefficient table with
* Stata's own table on the very same estimates, including missing limits.
version 16
clear all
set more off
set linesize 200
args ado threads
adopath ++ "`ado'"
which xhdfe
set seed 20261227
set obs 600
generate int id = 1 + mod(_n, 40)
generate int f = 1 + floor(12*runiform())
generate byte cat = 1 + mod(_n, 3)
generate double x1 = rnormal() + sin(id)
generate double x2 = rnormal() + cos(f)
generate double z = x1 + rnormal()
generate double y = 1 + .5*x1 - .25*x2 + sin(id) + cos(f) + rnormal()
local opts "absorb(id f) gpubackend(cpu) numthreads(`threads')"
local model "y x1 x2, `opts'"
local factors "y x1 i.cat, `opts'"

* The positive programming forms and the default stopping controls are inert.
quietly xhdfe `model'
matrix b0 = e(b)
matrix V0 = e(V)
matrix T0 = r(table)
foreach op in warn reg regr regre regres regress partial partialo partialou partialout ///
    "abort(1)" "miniter(0)" "min_ok(1)" "warn reg partial abort(1) miniter(0) min_ok(1)" ///
    "dofadjustments( )" "dof( )" "accel_start(6)" "accel_freq(3)" "accel_start(0) accel_freq(1)" {
    quietly xhdfe `model' `op'
    matrix T = r(table)
    mata: st_local("same", strofreal(all(st_matrix("T") :== st_matrix("T0"))))
    assert `same' & mreldif(e(b), b0) == 0 & mreldif(e(V), V0) == 0
    assert "`e(dofmethod)'" == "pairwise clusters continuous"
    assert "`e(opt_compat_ignored)'" == cond(strpos("`op'", "accel_"), "`op'", "")
}
xhdfe `model' technique(map) accel_start(6) accel_freq(3)
assert "`e(opt_compat_ignored)'" == "technique(map) accel_start(6) accel_freq(3)"
quietly xhdfe `model' nowarn accel_freq(2)
assert "`e(nowarn)'" == "nowarn" & strtrim("`e(opt_compat_ignored)'") == "accel_freq(2)"
quietly xhdfe `model' par(2) partial comp vers(5) compare
assert "`e(opt_compat_ignored)'" == "compact version(5) parallel(2)"
quietly xhdfe `model' versus
assert "`e(opt_compat_ignored)'" == ""

* Fit, replay and the native coefficient table must return identical results.
* Stata's visible table takes the default abbreviation but rejects explicit abbrev.
foreach op in abbrev noabbrev citype(normal) citype(logit) markdown ///
    cnsreport cnsr nocnsreport nocnsr fullcnsreport fullcnsr coding versus compare ///
    "noabbrev fullcnsreport" "abbrev nocnsreport" "coding versus" nobaselevels noallbaselevels {
    quietly xhdfe `factors' `op'
    matrix fit = r(table)
    local citype "`r(citype)'"
    local level = r(level)
    quietly xhdfe, `op'
    matrix replay = r(table)
    assert "`r(citype)'" == "`citype'" & r(level) == `level'
    local native = cond("`op'" == "abbrev", "", "`op'")
    quietly _coef_table, `native'
    matrix reference = r(table)
    assert "`r(citype)'" == "`citype'" & r(level) == `level'
    mata: st_local("same", strofreal(all(st_matrix("fit") :== st_matrix("reference")) & all(st_matrix("replay") :== st_matrix("reference"))))
    assert `same'
    if ("`op'" == "citype(logit)") assert "`citype'" == "logit"
    if ("`op'" != "coding versus") {
        xhdfe `factors' `op' noheader nofootnote
        matrix visible = r(table)
        xhdfe, `op' noheader nofootnote
        matrix shown = r(table)
        mata: st_local("same", strofreal(all(st_matrix("visible") :== st_matrix("reference")) & all(st_matrix("shown") :== st_matrix("reference"))))
        assert `same'
    }
}

* The c. prefix on a single clustering variable does not change the partition.
quietly xhdfe `model' vce(cluster x1)
matrix T0 = r(table)
matrix b0 = e(b)
matrix V0 = e(V)
quietly xhdfe `model' vce(cluster c.x1)
matrix T = r(table)
assert "`e(clustvar)'" == "x1" & "`e(clustvar1)'" == "x1"
assert mreldif(e(b), b0) == 0 & mreldif(e(V), V0) == 0 & mreldif(T, T0) == 0

* The two new spellings must use the requested tolerance, including in IV.
local iv "y x1 x2, `opts' endogenous(x1) instruments(z) first"
foreach plain in .01 1e-10 {
    local form = cond("`plain'" == ".01", "1/100", char(34) + "`plain'" + char(34))
    quietly xhdfe `iv' tolerance(`plain')
    matrix T0 = r(table)
    matrix b0 = e(b)
    matrix V0 = e(V)
    matrix first0 = e(first)
    quietly xhdfe `iv' tolerance(`form')
    matrix T = r(table)
    assert mreldif(T, T0) == 0 & mreldif(e(b), b0) == 0 & mreldif(e(V), V0) == 0
    assert mreldif(e(first), first0) == 0
}
foreach expression in 1/1000000007 1e-8/7 1e-12*7/13 2^-33 1d-6 1D-6 1.5d-7/3 {
    quietly xhdfe `iv' tol(`expression')
    local settings `"`e(firststage_options)'"'
    gettoken requested rest : settings, bind
    local number = substr("`requested'", 11, strlen("`requested'") - 11)
    assert real("`number'") == (`expression')
}

* Both resident parsers reach their two-cluster rejection before device access.
foreach form in 1/100 1/1000000007 1e-8/7 1e-12*7/13 2^-33 1d-6 1D-6 `""1e-10""' {
    local rgpu_fallback
    xhdfe_rgpu :xhdfeupload: y x1 x2, absorb(id f) tolerance(`form') vce(cluster id f)
    assert "`rgpu_fallback'" == "cluster-specification"
    capture noisily xhdfe y x1 x2, rgpu absorb(id f) tolerance(`form') vce(cluster id f)
    assert _rc == 198 & "`e(cmd)'" == ""
}

* Invalid replay preserves the estimates, whereas an invalid fit clears them.
foreach op in "abbrev noabbrev" "cnsreport fullcnsreport" "nocnsr fullcnsr" "cnsreport nocnsreport" ///
    "allbaselevels noallbaselevels" "allbaselevels nobaselevels" "baselevels nobaselevels" ///
    "coding compare" "versus compare" "noci nopvalues" "coeflegend selegend" "citype(bad)" {
    quietly xhdfe `model'
    capture quietly xhdfe, `op'
    assert _rc == 198 & "`e(cmd)'" == "xhdfe"
    capture quietly xhdfe `model' `op'
    assert _rc == 198 & "`e(cmd)'" == ""
}
foreach op in noreg noregress nopartial nopartialout keepmata varlist_is_touse re partia ///
    "reg noreg" "partial nopartialout" "nowarn warn" "abort(0)" "miniter(2)" "min_ok(2)" ///
    "accel_start(1.5)" "accel_start(.)" "accel_freq(0)" "accel_freq(-1)" "accel_freq(1.5)" ///
    "accel_freq()" "accel_freq(3) accel_freq(5)" "iterate(500.5)" "tolerance()" "tol( )" ///
    "tolerance(1/0)" "tolerance(0-1)" "tolerance(1-1)" "tolerance(foo)" "tol(1/7) tol(1/8)" ///
    `"level("90")"' "vce(cluster c.x1#f)" {
    capture noisily xhdfe `model' `op'
    assert _rc == 198 & "`e(cmd)'" == ""
}
* Only top-level option names are eligible. The negative forms must not be
* consumed twice by syntax. Repeated noabbrev is accepted by reghdfe.
quietly xhdfe `model' noabbrev noabbrev
quietly xhdfe, noabbrev noabbrev
foreach op in nonoreg nonoregress nonopartial nonopartialout nonocnsreport nonowarn ///
    "nowarn nowarn" "nocnsreport nocnsreport" "nocnsr nocnsreport" "nowarn nowarn warn" {
    capture noisily xhdfe `model' `op'
    assert _rc == 198 & "`e(cmd)'" == ""
}
quietly xhdfe `model'
foreach op in nonocnsreport "nocnsreport nocnsreport" "nocnsr nocnsreport" {
    capture noisily xhdfe, `op'
    assert _rc == 198 & "`e(cmd)'" == "xhdfe"
}
foreach op in nonowarn "nowarn nowarn" nonocnsreport "nocnsreport nocnsreport" {
    capture noisily xhdfe_rgpu :xhdfeupload: y x1 x2, absorb(id f) `op' vce(cluster id f)
    assert _rc == 198
}
foreach op in nonocnsreport "nocnsreport nocnsreport" {
    capture noisily xhdfe y x1 x2, rgpu absorb(id f) `op' vce(cluster id f)
    assert _rc == 198 & "`e(cmd)'" == ""
}

* Keep the old conversion of bare numbers. The same arithmetic inside
* quotes must produce the same solver inputs, including the first stage.
quietly xhdfe `iv' tolerance(.01)
matrix b0 = e(b)
matrix V0 = e(V)
matrix first0 = e(first)
local plain_options "`e(firststage_options)'"
gettoken bare plain_rest : plain_options, bind
quietly xhdfe `iv' tolerance(1/100)
local fs "`e(firststage_options)'"
gettoken arithmetic arithmetic_rest : fs, bind
assert real(substr("`arithmetic'", 11, strlen("`arithmetic'")-11)) == .01
assert "`plain_rest'" == "`arithmetic_rest'"
foreach value in "1 / 100" `""1/100""' `""1 / 100""' `"`"1/100"'"' {
    quietly xhdfe `iv' tolerance(`value')
    assert mreldif(e(b), b0) == 0 & mreldif(e(V), V0) == 0 & mreldif(e(first), first0) == 0
    assert "`e(firststage_options)'" == "`fs'"
    local rgpu_fallback
    xhdfe_rgpu :xhdfeupload: y x1 x2, absorb(id f) tolerance(`value') vce(cluster id f)
    assert "`rgpu_fallback'" == "cluster-specification"
    capture noisily xhdfe y x1 x2, rgpu absorb(id f) tolerance(`value') vce(cluster id f)
    assert _rc == 198 & "`e(cmd)'" == ""
}
local state `"`c(rngstate)'"'
foreach value in "1 2" "1  2" "1 .2" "1. 2" "1e-8 2" "1 2e-8" "1/100 2" ///
    "1e -8" "1 e-8" "1e- 8" "1d -8" "1 d-8" "1d- 8" `""1 2""' `""1" "2""' "abs(x1)" "runiform()" `""runiform()""' {
    capture noisily xhdfe `model' tol(`value')
    assert _rc == 198 & "`e(cmd)'" == ""
    capture noisily xhdfe_rgpu :xhdfeupload: y x1 x2, absorb(id f) tol(`value') vce(cluster id f)
    assert _rc == 198
    capture noisily xhdfe y x1 x2, rgpu absorb(id f) tol(`value') vce(cluster id f)
    assert _rc == 198 & "`e(cmd)'" == ""
}
local after `"`c(rngstate)'"'
mata: st_local("same", strofreal(st_local("state") == st_local("after")))
assert `same'

* An alias may be separated from its opening parenthesis. The command
* record and text nested inside another option keep their original bytes.
local cpu gpubackend(cpu) numthreads(`threads')
local spaced "xhdfe y x1 x2, a (id f) cl (id) l (91) fvwrapon (word) iterate( . ) `cpu'"
quietly xhdfe y x1 x2, absorb(id f) cluster(id) level(91) fvwrapon(word) maxiter(1000000000) `cpu'
matrix T0 = r(table)
matrix b0 = e(b)
matrix V0 = e(V)
quietly `spaced'
matrix T = r(table)
assert r(level) == 91 & "`e(cmdline)'" == "`spaced'"
assert mreldif(e(b), b0) == 0 & mreldif(e(V), V0) == 0 & mreldif(T, T0) == 0
quietly xhdfe, fvwrapon (word) level(91)
matrix replay = r(table)
assert r(level) == 91 & mreldif(replay, T0) == 0
quietly xhdfe `iv' iterate( . )
assert strpos("`e(firststage_options)'", "maxiter(1000000000)") > 0
local arg `"1, tmp_path("P  a (id)   cl(f) nowarn nowarn nonoreg iterate( . )")"'
foreach flag in "" nowarn {
    local command `"xhdfe y x1 x2, a (id f) par (  `arg'   ) `flag' `cpu'"'
    quietly `command'
    mata: st_local("same", strofreal(st_global("e(cmdline)") == st_local("command")))
    mata: st_local("literal", strofreal(st_global("e(opt_compat_ignored)") == "parallel(" + st_local("arg") + ")"))
    assert `same' & `literal'
}
quietly xhdfe `model' parallel(2, inner(nonoreg nowarn nowarn a (id) iterate( . )))
assert "`e(opt_compat_ignored)'" == "parallel(2, inner(nonoreg nowarn nowarn a (id) iterate( . )))"

which xfepout
quietly xfepout y x1 x2, absorb(id f) clustervars(id) maxiter(1000000000) generate(xp0_) `cpu'
local command "xfepout y x1 x2, a (id f) cl (id) iterate( . ) generate(xp1_) `cpu'"
quietly `command'
assert "`e(cmdline)'" == "`command'"
foreach v in y x1 x2 {
    assert xp0_`v' == xp1_`v'
}
display "A3_READER_PASS `threads'"
display "PARIDADE_A3_SINTAXE_OK `threads'"

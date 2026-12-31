* A3, part 3. Only a successful savefe can retire earlier automatic columns.
version 16
clear all
set more off
set linesize 200
args ado threads
adopath ++ "`ado'"
which xhdfe
set seed 271299
set obs 1000
generate int id = mod(_n, 25)
generate int f = mod(_n, 13)
generate int h = mod(_n, 17)
generate double x = rnormal()
generate double z = rnormal()
generate double w = rnormal()
generate double y = .5*x + sin(id) + cos(f) + .1*h + rnormal()
generate long seq = _n
local cpu gpubackend(cpu) numthreads(`threads')

* A name cannot replace the very identifier it labels, even with replace.
clonevar original = id
foreach option in "savefe" "savefe replace" {
    capture noisily xhdfe y x, absorb(id=id f, `option') residuals(r) `cpu'
    assert _rc == 110 & "`e(cmd)'" == ""
    assert id == original
    foreach column in __hdfe1__ __hdfe2__ r {
        capture confirm variable `column', exact
        assert _rc == 111
    }
}

* A new name on the first effect leaves the second automatic number unchanged.
quietly xhdfe y x, absorb(id##c.(z w) f h, savefe) `cpu'
local old __hdfe1__ __hdfe1__Slope1 __hdfe1__Slope2 __hdfe2__ __hdfe3__
foreach column of local old {
    assert "`: char `column'[xhdfe_auto_fe]'" == "1"
    assert "`: char `column'[xhdfe_auto_fe_name]'" == "`column'"
}
clonevar __hdfe7__ = __hdfe1__
clonevar copied = __hdfe1__
clonevar __hdfe8__Slope1 = __hdfe1__Slope1
clonevar copied_slope = __hdfe1__Slope1
clonevar __hdfe9__ = __hdfe3__
rename __hdfe9__ __hdfe10__
clonevar renamed = __hdfe10__
generate double __hdfe11__ = 11
generate double __hdfe2__Keep = 19
generate double __hdfe12__ = 12
char __hdfe12__[xhdfe_auto_fe] "1"
generate double __hdfe13__ = 13
char __hdfe13__[xhdfe_auto_fe_name] "__hdfe13__"
quietly xhdfe y x, absorb(efe=id f, savefe) `cpu'
matrix T = r(table)
assert e(converged) == 1 & e(gpu_used) == 0
assert !missing(efe, __hdfe2__)
assert __hdfe7__ == copied & __hdfe8__Slope1 == copied_slope & __hdfe10__ == renamed
assert __hdfe11__ == 11 & __hdfe2__Keep == 19 & __hdfe12__ == 12 & __hdfe13__ == 13
foreach column in __hdfe1__ __hdfe1__Slope1 __hdfe1__Slope2 __hdfe3__ {
    capture confirm variable `column', exact
    assert _rc == 111
}
quietly xhdfe
assert mreldif(T, r(table)) == 0

* A copied column is also protected when it occupies a requested destination.
preserve
rename __hdfe10__ __hdfe1__
capture noisily xhdfe y x, absorb(id f, savefe) `cpu'
assert _rc == 110 & "`e(cmd)'" == ""
assert __hdfe1__ == renamed
restore

* A legacy mark permits reuse at the requested destination. A legacy column
* at any other name is ambiguous and survives, as do user variables.
preserve
char __hdfe2__[xhdfe_auto_fe_name]
clonevar legacy = __hdfe2__
quietly xhdfe y x, absorb(id f, savefe) `cpu'
assert "`: char __hdfe2__[xhdfe_auto_fe_name]'" == "__hdfe2__"
assert __hdfe2__ == legacy
assert __hdfe12__ == 12
restore

* Only savefe retires earlier columns. savefes() uses its prefix even with labels.
quietly xhdfe y x, absorb(id f h, savefe) `cpu'
clonevar saved = __hdfe3__
quietly xhdfe y x, absorb(named=id f) `cpu'
assert __hdfe3__ == saved
quietly xhdfe y x, absorb(prefix_label=id f) savefes(out) `cpu'
confirm variable out_prefix_label out_f, exact
capture confirm variable prefix_label, exact
assert _rc == 111
assert __hdfe3__ == saved
quietly xhdfe y x, noabsorb `cpu'
assert __hdfe3__ == saved

* The third effect is otherwise obsolete. Protect it when the current fit
* uses it, including as an abbreviated weight or an abbreviated if expression.
foreach role in regressor qualifier short_qualifier weight short_weight cluster absorb sorted panel {
    preserve
    local lhs "y x"
    local rhs "absorb(id f, savefe)"
    if "`role'" == "regressor" local lhs "y x __hdfe3__"
    if "`role'" == "qualifier" local lhs "y x if __hdfe3__ < 1"
    if "`role'" == "short_qualifier" local lhs "y x if __hdfe3 < 1"
    if inlist("`role'", "weight", "short_weight") {
        quietly replace __hdfe3__ = abs(saved) + 1
        quietly replace saved = __hdfe3__
        if "`role'" == "weight" local lhs "y x [aw=__hdfe3__]"
        else local lhs "y x [aw=__hdfe3]"
    }
    if "`role'" == "cluster" local rhs "`rhs' vce(cluster __hdfe3__)"
    if "`role'" == "absorb" local rhs "absorb(id __hdfe3__, savefe)"
    if "`role'" == "sorted" sort __hdfe3__ seq
    if "`role'" == "panel" {
        quietly replace __hdfe3__ = h
        quietly replace saved = __hdfe3__
        quietly xtset __hdfe3__ seq
        sort seq
    }
    quietly xhdfe `lhs', `rhs' `cpu'
    assert __hdfe3__ == saved
    if "`role'" == "sorted" assert "`: sortedby'" == "__hdfe3__ seq"
    restore
}

* A bad interval type is refused before preparing outputs. A stale column is
* neither a new output nor a failure-cleanup target.
capture noisily xhdfe y x, absorb(id f, savefe) citype(bad) `cpu'
assert _rc == 198 & "`e(cmd)'" == ""
assert __hdfe3__ == saved
quietly xhdfe y x, absorb(id f, savefe) `cpu'
capture confirm variable __hdfe3__, exact
assert _rc == 111
assert __hdfe7__ == copied & __hdfe10__ == renamed & __hdfe12__ == 12

* The earlier residuals can select the sample before the same name is reused.
quietly xhdfe y x, absorb(id f, savefe) residuals `cpu'
generate byte positive = _reghdfe_resid > 0
quietly xhdfe y x if _reghdfe_resid > 0, absorb(id f, savefe) residuals `cpu'
assert e(sample) == positive
display "PARIDADE_A3_SAVEFE_OK `threads'"

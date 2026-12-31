* A3, revised 27dec2026. A refusal before preparing outputs preserves the old
* columns. A failure after that point removes the outputs created or emptied.
version 16
clear all
set more off
set linesize 200
args ado threads
adopath ++ "`ado'"
which xhdfe
local cpu gpubackend(cpu) numthreads(`threads')
set obs 24
generate byte id = mod(_n, 3)
generate byte f = mod(_n, 4)
generate double x = _n
generate double y = id + f + sin(x)
generate double w = 2
generate double z = cos(x)
generate long rowid = _n

* Preserve values, order, labels and both sets of marks on a text error.
quietly xhdfe y x, absorb(id f, savefe) residuals `cpu'
local stamp "`: char __hdfe1__[xhdfe_auto_fe_name]'"
local rid "`: char _reghdfe_resid[xhdfe_resid_id]'"
local label : variable label __hdfe1__
assert "`stamp'" != "" & "`rid'" != ""
sort __hdfe1__ rowid
clonevar before1 = __hdfe1__
clonevar before2 = __hdfe2__
clonevar before_r = _reghdfe_resid
unab before : _all
foreach opt in "level(200)" "level(95.123)" "citype(bad)" "noci nopvalues" "notable noci nopvalues" ///
    "notable coeflegend selegend" "abbrev noabbrev" "nocnsreport fullcnsreport" ///
    "cnsreport fullcnsreport" "allbaselevels nobaselevels" "coding compare" "versus compare" {
    capture noisily xhdfe y x, absorb(id, savefe) residuals `cpu' `opt'
    assert _rc == 198 & "`e(cmd)'" == ""
    unab after : _all
    assert "`before'" == "`after'" & "`: sortedby'" == "__hdfe1__ rowid"
    assert __hdfe1__ == before1 & __hdfe2__ == before2 & _reghdfe_resid == before_r
    assert "`: variable label __hdfe1__'" == "`label'"
    assert "`: char __hdfe1__[xhdfe_auto_fe_name]'" == "`stamp'"
    assert "`: char _reghdfe_resid[xhdfe_resid_id]'" == "`rid'"
}
capture noisily xhdfe y x, absorb(id, savefe) residuals `cpu' coding versus
assert _rc == 198 & "`e(cmd)'" == ""
assert __hdfe1__ == before1 & __hdfe2__ == before2 & _reghdfe_resid == before_r

* The native display validates the confidence interval type only for a table.
foreach opt in "citype(wald)" "citype(norm)" "citype(logit)" "citype(logit, unadjusted)" ///
    "citype(exact) notable" "citype(bad) notable" "coding versus" {
    quietly xhdfe y x, absorb(id f, savefe) `cpu' `opt'
    assert e(N) == 24
}
quietly xhdfe y x, absorb(id f, savefe) residuals `cpu'
local stamp "`: char __hdfe1__[xhdfe_auto_fe_name]'"
quietly xhdfe y x if e(sample), absorb(id f, savefe) residuals `cpu' citype(logit)
matrix fitted = r(table)
assert e(N) == 24 & "`r(citype)'" == "logit"
quietly xhdfe, citype(logit)
matrix replay = r(table)
mata: st_local("same", strofreal(all(st_matrix("fitted") :== st_matrix("replay"))))
assert `same'
if c(stata_version) >= 17 {
    collect clear
    quietly collect: xhdfe y x if e(sample), absorb(id f, savefe) residuals `cpu' citype(logit)
    matrix collected = r(table)
    assert e(N) == 24 & "`r(citype)'" == "logit"
    mata: st_local("same", strofreal(all(st_matrix("fitted") :== st_matrix("collected"))))
    assert `same'
}

* An explicit replacement is also protected by early validation.
quietly replace before_r = _reghdfe_resid
quietly replace before2 = __hdfe2__
generate double named = 123
capture noisily xhdfe y x, absorb(named=id f, savefe replace) residuals `cpu' level(200)
assert _rc == 198 & "`e(cmd)'" == ""
assert named == 123 & "`: char __hdfe1__[xhdfe_auto_fe_name]'" == "`stamp'"
assert _reghdfe_resid == before_r
capture noisily xhdfe y x in 1 [iw=w], absorb(id, savefe) residuals keepsingletons `cpu'
assert _rc == 2001 & "`e(cmd)'" == ""
assert "`: char __hdfe1__[xhdfe_auto_fe_name]'" == "`stamp'"
assert _reghdfe_resid == before_r

* A new savefe retires every automatic output that it does not write, also
* after a sort. The mark says whose the column is.
preserve
sort rowid
quietly xhdfe y x, absorb(efe=id f, savefe) `cpu'
matrix T = r(table)
capture confirm variable __hdfe1__, exact
assert _rc == 111
assert !missing(efe, __hdfe2__)
quietly xhdfe
assert mreldif(T, r(table)) == 0
restore

* The values are not compared: an edited column goes as well, and its copy
* under another name stays.
preserve
quietly replace __hdfe2__ = 123 in 1/6
clonevar edited = __hdfe2__
quietly xhdfe y x, absorb(id, savefe) `cpu'
capture confirm variable __hdfe2__, exact
assert _rc == 111
assert edited == 123 in 1/6
assert edited == before2 in 7/L
restore

* A copy with the marks, put back under the original name, is the command's
* again. The renamed original is not.
preserve
rename __hdfe2__ previous
clonevar __hdfe2__ = previous
quietly replace __hdfe2__ = 123
quietly xhdfe y x, absorb(id, savefe) `cpu'
capture confirm variable __hdfe2__, exact
assert _rc == 111
assert previous == before2
restore

* A variable of the user under an automatic name has no mark. It is neither
* retired nor overwritten.
preserve
rename __hdfe2__ previous
generate double __hdfe2__ = 123
quietly xhdfe y x, absorb(id, savefe) `cpu'
assert __hdfe2__ == 123 & previous == before2
capture noisily xhdfe y x, absorb(id f, savefe) `cpu'
assert _rc == 110 & "`e(cmd)'" == ""
assert __hdfe2__ == 123 & previous == before2
restore

* Earlier versions marked the ownership only. Such a column is kept, and
* gets both marks when a fit writes to it.
preserve
char __hdfe2__[xhdfe_auto_fe_name]
quietly xhdfe y x, absorb(id, savefe) `cpu'
assert __hdfe2__ == before2
quietly xhdfe y x, absorb(id f, savefe) `cpu'
assert "`: char __hdfe2__[xhdfe_auto_fe_name]'" == "__hdfe2__"
restore

* The qualifier reads the old values before the destination is reused.
preserve
quietly xhdfe y x if !missing(__hdfe1__), absorb(f, savefe) `cpu'
assert e(N) == 24
restore
preserve
quietly replace __hdfe1__ = . in 1/6
quietly xhdfe y x if !missing(__hdfe1__), absorb(f, savefe) `cpu'
assert e(N) == 18 & e(sample) == (_n > 6)
assert missing(__hdfe1__) == (_n <= 6)
restore

* With no early count, a single surviving observation is a late failure.
preserve
capture noisily xhdfe y x in 1, absorb(id, savefe) keepsingletons residuals `cpu'
assert _rc == 2001 & "`e(cmd)'" == ""
foreach v in __hdfe1__ _reghdfe_resid {
    capture confirm variable `v', exact
    assert _rc == 111
}
assert __hdfe2__ == before2
restore

* The sample has one eligible row, even with frequency two. A solver refusal
* would otherwise precede the usual count, after the outputs had been emptied.
preserve
generate double yy = 1
generate double xx = 2
generate byte slope = 3 if rowid == 5
generate double small = .02
foreach weight in "" "[fw=w]" "[aw=small]" "[pw=small]" "[iw=small]" {
    foreach keep in "" "keepsingletons" {
        capture quietly xhdfe yy xx `weight', absorb(id#c.slope) `keep' residuals `cpu' tolerance(1e-12)
        assert _rc == 2001 & "`e(cmd)'" == ""
        assert _reghdfe_resid == before_r
    }
}
quietly replace slope = 3
capture quietly xhdfe yy xx in 1, absorb(id#c.slope) keepsingletons nosample `cpu' tolerance(1e-12)
assert _rc == 2001 & "`e(cmd)'" == ""
capture quietly xhdfe yy xx in 1, absorb(id#c.slope) keepsingletons absorptionmethod(lsmr) `cpu'
assert _rc == 198 & "`e(cmd)'" == ""
capture quietly xhdfe yy xx in 1, absorb(id#c.slope) keepsingletons maxiter(0) `cpu'
assert _rc == 498 & "`e(cmd)'" == ""
capture quietly xhdfe yy xx if rowid < 0, absorb(id#c.slope) `cpu'
assert _rc == 2000 & "`e(cmd)'" == ""
quietly xhdfe y x if inlist(rowid, 1, 4), absorb(id##c.slope) keepsingletons `cpu'
assert e(N) == 2 & e(sample) == inlist(rowid, 1, 4)
restore
display "A3_SLOPE_ROWS_OK"

* Both cluster options must give the same sample, dimensions and estimates
* as the corresponding plain list, including xhdfe's two main terms for ##.
preserve
clear
set seed 411
set obs 660
generate int id = 1 + mod(_n, 20)
generate int f = 1 + floor(13*runiform())
generate byte t = 1 + floor(7*runiform())
generate double x = rnormal()
generate double y = .5*x + sin(t) + cos(f) + rnormal() + sin(id)
quietly replace f = . in 1
generate byte marked = 0
foreach plain in "id" "id f" "id f t" "id#f" "id##f" {
    local forms
    if "`plain'" == "id" local forms "c.id i.id c.c.id C.id c.(id)"
    if "`plain'" == "id f" local forms `"c.id-f "c.(id f)" "C.( id f )" "c.(id i.f)" "i.(c.id f)" "c.(i.id f)" "c.(c.id f)""'
    if "`plain'" == "id f t" local forms `""c.(id f) t" "c.(id c.(f t))" "c.(id f) c.t""'
    if "`plain'" == "id#f" local forms "c.(id#f)"
    if "`plain'" == "id##f" local forms "c.(id##f) id##f"
    quietly xhdfe y x, absorb(t) vce(cluster `plain') `cpu'
    matrix B = e(b)
    matrix V = e(V)
    local names "`e(clustvar)'"
    local groups = e(N_clust)
    local ways = e(N_clustervars)
    quietly replace marked = e(sample)
    foreach form of local forms {
        foreach option in "vce(cluster `form')" "cluster(`form')" {
            quietly xhdfe y x, absorb(t) `option' `cpu'
            assert "`e(clustvar)'" == "`names'" & e(N_clust) == `groups' & e(N_clustervars) == `ways'
            assert e(sample) == marked & mreldif(e(b), B) == 0 & mreldif(e(V), V) == 0
        }
    }
}
* The prefixed term can come after a plain one, also with the regular
* expressions of Stata 17 and earlier, which version 16, user brings back.
quietly xhdfe y x, absorb(t) vce(cluster id f) `cpu'
matrix V = e(V)
foreach engine in 16 `c(stata_version)' {
    version `engine', user
    foreach form in "id c.f" "id c.(f)" "id i.(f)" "id C.f" "id c.(f) i.id" {
        foreach option in "vce(cluster `form')" "cluster(`form')" {
            quietly xhdfe y x, absorb(t) `option' `cpu'
            assert "`e(clustvar)'" == "id f" & mreldif(e(V), V) == 0
        }
    }
}
version 16
foreach form in "c.i.id" "c.ib2.id" "c.bn.id" "i.c.id" "c.i.(id f)" "c.id#f" "c.id##f" "c.(id f)#t" {
    foreach option in "vce(cluster `form')" "cluster(`form')" {
        capture quietly xhdfe y x, absorb(t) `option' `cpu'
        assert _rc == 198 & "`e(cmd)'" == ""
    }
}
restore
display "A3_CLUSTER_OK"

* The last observation can be retained, pruned as a singleton or excluded.
* Include a complete final block without eligible rows.
foreach rows in 8191 8192 8193 8194 16384 16385 24577 {
    local tails retained singleton excluded first
    if `rows' >= 16384 local tails `tails' empty_block
    foreach tail of local tails {
        preserve
        clear
        set seed 24501
        quietly set obs `rows'
        generate long id = 1 + mod(_n,41)
        generate double x = rnormal()
        generate double y = .42*x + cos(id) + rnormal()
        local restriction
        if "`tail'" == "singleton" quietly replace id = 42 in L
        if "`tail'" == "excluded" local restriction if _n < `rows'
        if "`tail'" == "first" local restriction if _n > 1
        if "`tail'" == "empty_block" local restriction if _n <= 8192
        generate byte selected = 1
        if "`tail'" == "first" quietly replace selected = 0 in 1
        if inlist("`tail'", "singleton", "excluded") quietly replace selected = 0 in L
        if "`tail'" == "empty_block" quietly replace selected = 0 if _n > 8192
        quietly count if selected
        local n = r(N)
        local command xhdfe y x `restriction', absorb(id) `cpu' residuals(u)
        quietly `command'
        assert e(N) == `n' & e(num_singletons) == ("`tail'" == "singleton")
        assert e(sample) == selected & missing(u) == !selected & e(converged) == 1
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix T0 = r(table)
        local stamp "`e(resid_id)'"
        assert "`stamp'" != "" & "`stamp'" == "`: char u[xhdfe_resid_id]'"
        clonevar previous = u
        drop u
        quietly `command'
        matrix T = r(table)
        assert "`e(resid_id)'" == "`stamp'" & "`: char u[xhdfe_resid_id]'" == "`stamp'"
        assert previous == u & e(sample) == selected
        assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(T0, T) == 0
        quietly areg y x if selected, absorb(id)
        quietly predict double reference if e(sample), residuals
        assert abs(b0[1,1] - _b[x]) < 1e-8 & abs(sqrt(V0[1,1])/_se[x] - 1) < 1e-7
        assert abs(u - reference) < 1e-8 if selected
        display "F9_TAIL_OK `rows' `tail' N=`n' [`stamp']"
        restore
    }
}

* Every residual changes sign and all the results in e() stay equal. Only the
* observations of the sample tell the two fits apart: fewer than 16, a block
* in a large file, one group in fifty of a large file.
foreach case in "120:x <= 12" "200000:inrange(x, 120001, 120400)" "200000:mod(group, 50) == 0" {
    preserve
    gettoken rows condition : case, parse(":")
    local condition = substr("`condition'", 2, .)
    clear
    quietly set obs `rows'
    generate long x = _n
    generate byte f = 1 + mod(x-1, 4)
    generate long group = ceil(x/4)
    generate double pattern = cond(inlist(f, 1, 4), 1, -1)
    generate double outcome = 2*f + pattern
    quietly xhdfe outcome f if `condition', absorb(group) residuals `cpu'
    matrix b0 = e(b)
    scalar rss0 = e(rss)
    scalar tss0 = e(tss)
    local first "`e(resid_id)'"
    generate double before = _reghdfe_resid
    estimates store first
    quietly replace outcome = 2*f - pattern
    quietly xhdfe outcome f if `condition', absorb(group) residuals `cpu'
    assert mreldif(b0, e(b)) == 0 & e(rss) == rss0 & e(tss) == tss0
    assert _reghdfe_resid == -before & "`e(resid_id)'" != "`first'"
    estimates restore first
    capture noisily predict double stale, residuals
    assert _rc == 459
    confirm new variable stale
    quietly replace outcome = 2*f + pattern
    quietly xhdfe outcome f if `condition', absorb(group) residuals `cpu'
    assert "`e(resid_id)'" == "`first'"
    estimates restore first
    predict double again, residuals
    assert again == before
    estimates drop first
    display "F9_SAMPLE_OK `case'"
    restore
}

* The reader uses the stored mark. Extending the data must leave both the
* existing predictions and the missing value on the new row intact.
foreach size in 1 2 3 8191 8192 8193 8194 16383 16384 16385 16386 24577 {
    foreach mask in complete last first block middle {
        preserve
        clear
        set seed 3013
        quietly set obs `=max(`size', 4)'
        if `size' < 4 quietly keep in 1/`size'
        generate double x = rnormal()
        generate double y = x + rnormal()
        if "`mask'" == "last" quietly replace y = . in L
        if "`mask'" == "first" quietly replace y = . in 1
        if "`mask'" == "block" & `size' > 8192 {
            quietly replace y = . if _n > 8192*floor((`size'-1)/8192)
        }
        if "`mask'" == "middle" & `size' > 20 quietly replace y = . in 10/14
        quietly count if !missing(x, y)
        local eligible = r(N)
        capture quietly xhdfe y x, noabsorb residuals(u) `cpu'
        local rc = _rc
        if `eligible' < 2 {
            assert `rc' == 2000 + `eligible' & "`e(cmd)'" == ""
            confirm new variable u
        }
        else {
            assert `rc' == 0 & e(N) == `eligible'
            assert e(sample) == !missing(x, y) & missing(u) == !e(sample)
            local stamp "`e(resid_id)'"
            assert "`stamp'" != "" & "`stamp'" == "`: char u[xhdfe_resid_id]'"
            quietly predict double before_add, residuals
            assert before_add == u
            quietly set obs `=`size'+1'
            quietly predict double after_add, residuals
            assert after_add == u & before_add == u
            assert missing(u) & missing(after_add) in L
            assert "`e(resid_id)'" == "`stamp'" & "`: char u[xhdfe_resid_id]'" == "`stamp'"
        }
        display "F9_E30B_OK `size' `mask' eligible=`eligible' rc=`rc'"
        restore
    }
}

* Simulate Break in the first-stage command after the fit has prepared and
* written its outputs. The production estimator has no test hook.
program define xhdfe_estat, rclass
    confirm variable __hdfe1__ __hdfe2__ _reghdfe_resid mobility, exact
    assert "`e(cmd)'" == "xhdfe"
    display "BREAK_AFTER_OUTPUTS"
    exit 1
end
capture noisily xhdfe y x, absorb(id f, savefe) residuals groupvar(mobility) ///
    endogenous(x) instruments(z) first `cpu'
assert _rc == 1 & "`e(cmd)'" == ""
foreach v in __hdfe1__ __hdfe2__ _reghdfe_resid mobility {
    capture confirm variable `v', exact
    assert _rc == 111
}
assert named == 123
display "PARIDADE_A3_CUSTODIA_OK `threads'"

* A3, part 2. Synthetic data. Set XHDFE_TEST_A3_RESIDENT=1 for the two CUDA routes.
version 16
clear all
set more off
set linesize 200
args ado threads
adopath ++ "`ado'"
which xhdfe
local cpu gpubackend(cpu) numthreads(`threads')
set seed 194912
set obs 480
generate int id = 1 + mod(_n, 20)
generate int f = 1 + floor(13*runiform())
generate double z = rnormal()
generate double w = rnormal()
generate double x = rnormal()
generate double xe = z + .2*w + rnormal()
generate double y = .4*x - .08*xe + sin(id) + cos(f) + rnormal()
generate byte one = 1
generate byte two = 2
generate double small = .02

* Match the explicit level in estimation, replay and the first-stage display.
local iv y x xe, absorb(id f) endogenous(xe) instruments(z w) first `cpu'
foreach session in 95 90 99.9 {
    set level `session'
    foreach option in "" "level(95)" {
        local expected = cond("`option'" == "", `session', 95)
        quietly xhdfe `iv' level(`expected')
        matrix reference = r(table)
        quietly xhdfe `iv' `option'
        matrix fitted = r(table)
        assert r(level) == `expected' & mreldif(fitted, reference) == 0
        quietly xhdfe, first `option'
        matrix replay = r(table)
        assert r(level) == `expected' & mreldif(replay, reference) == 0
        if c(stata_version) >= 17 {
            collect clear
            // Stata 19.5 returns 198 for set level 99.9 with an explicit 95.
            capture quietly collect: regress y x, `option'
            local native_rc = _rc
            assert `native_rc' == 0 | (`session' == 99.9 & "`option'" != "" & `native_rc' == 198)
            collect clear
            capture quietly collect: xhdfe `iv' `option'
            assert _rc == `native_rc'
            if !`native_rc' {
                matrix collected = r(table)
                assert r(level) == `expected' & mreldif(collected, reference) == 0
            }
        }
        quietly xhdfe y x, absorb(id f) `cpu' `option'
        matrix fast = r(table)
        assert r(level) == `expected'
        quietly xhdfe y x, absorb(id f) `cpu' quietdisplay(off) level(`expected')
        matrix native = r(table)
        assert r(level) == `expected' & mreldif(fast, native) == 0
    }
}
set level 95
display "A3_LEVEL_PASS"

* Count rows after selection, even with frequency or small importance weights.
foreach weight in "" "[fw=two]" "[aw=small]" "[iw=small]" "[pw=small]" {
    foreach extra in "" "nosample" "keepsingletons" {
        quietly xhdfe y x in 1/2 `weight', noabsorb `cpu' `extra'
        assert "`e(cmd)'" == "xhdfe"
        capture quietly xhdfe y x in 1/1 `weight', noabsorb `cpu' `extra'
        assert _rc == 2001 & "`e(cmd)'" == ""
    }
}
quietly xhdfe y x if id == 2 & _n <= 22, absorb(id) keepsingletons `cpu'
assert e(N) == 2
capture quietly xhdfe y x if e(sample) & _n == 1, absorb(id) keepsingletons `cpu' residuals(res)
assert _rc == 2001 & "`e(cmd)'" == ""
confirm new variable res
capture quietly xhdfe y x in 1/1, absorb(id) `cpu'
assert _rc == 2001
* Of two singleton rows, only the one with frequency two survives.
generate byte freq = 1 + (_n == 1)
capture quietly xhdfe y x in 1/2 [fw=freq], absorb(id) `cpu'
assert _rc == 2001 & "`e(cmd)'" == ""
display "A3_ROWS_PASS"

* A pure slope contributes no intercept. A term with two slopes can share one.
foreach fe in "id" "id##c.(z w)" "id#c.z f" "id#c.(z w)" {
    xhdfe y x, absorb(`fe') groupvar(mg) `cpu' noheader notable nofootnote
    confirm new variable mg
}
foreach fe in "id f" "id##c.z f" "id##c.(z w) f" {
    quietly xhdfe y x, absorb(`fe') groupvar(mg) `cpu'
    assert !missing(mg) if e(sample)
    drop mg
}
display "A3_MOBILITY_PASS"

* Keep the package query and the shorter abbreviation of verbose().
quietly xhdfe y x, absorb(id f) `cpu'
matrix b0 = e(b)
matrix V0 = e(V)
local package "`e(version)'"
foreach v in 3 5 {
    xhdfe y x, absorb(id f) version(`v') `cpu' noheader notable nofootnote
    assert "`e(opt_compat_ignored)'" == "version(`v')"
    assert mreldif(e(b), b0) == 0 & mreldif(e(V), V0) == 0
}
foreach bad in version(0) vers(0) version(-3) version(4) version(6) version(7) version(3.5) version(.) version() {
    capture quietly xhdfe y x, absorb(id f) `bad' `cpu'
    assert _rc == 198 & "`e(cmd)'" == ""
}
quietly xhdfe y x, absorb(id f) ver(0) `cpu'
assert "`e(opt_compat_ignored)'" == "verbose(0)"
quietly xhdfe, version
assert "`e(version)'" == "`package'"
display "A3_VERSION_PASS"

* One cluster without saturation. Zero and negative numbers make no request.
local clustered y x, absorb(id) vce(cluster one) `cpu'
quietly xhdfe `clustered'
assert e(saturated) == 0 & e(N_clust) == 1
local df = e(df_r)
foreach choice in min conventional 0 -3 9 {
    quietly xhdfe `clustered' ssc(t.df=`choice')
    if "`choice'" == "min" assert e(df_r) == 0
    if "`choice'" == "conventional" assert e(df_r) == e(df_r_unadj)
    if inlist("`choice'", "0", "-3") assert e(df_r) == `df'
    if "`choice'" == "9" assert e(df_r) == 9
}

* Design 3 of saturados.do. Both named choices must keep the original df.
clear
set obs 12
set seed 103
generate int id = ceil(_n/2)
foreach j of numlist 1/7 {
    generate double x`j' = rnormal()
}
generate int g = 1 + mod(_n, 5)
generate double y = rnormal()
foreach style in reghdfe legacy {
    local fit y x1-x7, absorb(id) vce(cluster g) statstyle(`style') `cpu'
    quietly xhdfe `fit'
    matrix T0 = r(table)
    matrix V0 = e(V)
    assert e(saturated) == 1 & e(df_r) <= 0 & e(N_clust) == 5
    local df = e(df_r)
    foreach choice in min conventional 0 -3 9 inf {
        quietly xhdfe `fit' ssc(t.df=`choice')
        matrix T = r(table)
        assert e(saturated) == 1 & e(df_r) == `df' & missing(e(F)) & missing(e(p))
        mata: st_local("same", strofreal(all(st_matrix("T") :== st_matrix("T0")) & all(st_matrix("e(V)") :== st_matrix("V0"))))
        assert `same'
    }
}
display "A3_SATURATION_PASS"

* Three long rows per group, with and without the individual effect.
clear
set obs 12
generate byte pat = ceil(_n/3)
generate byte inv = mod(_n, 3) + 1
generate double x = sin(pat)
generate double y = cos(pat)
generate byte fw = 2
foreach individual in "" "individual(inv) absorb(inv)" {
    foreach weight in "" "[fw=fw]" {
        quietly xhdfe y x if pat <= 2 `weight', group(pat) `individual' keepsingletons `cpu'
        assert e(N) == cond("`weight'" == "", 2, 4)
        quietly count if e(sample)
        assert r(N) == 2
        capture quietly xhdfe y x if pat == 1 `weight', group(pat) `individual' keepsingletons `cpu' nosample
        assert _rc == 2001 & "`e(cmd)'" == ""
    }
}
quietly xhdfe y x, group(pat) individual(inv) absorb(inv) groupvar(mg) keepsingletons `cpu'
confirm new variable mg
display "A3_GROUP_PASS"

local resident : environment XHDFE_TEST_A3_RESIDENT
if "`resident'" == "1" {
    quietly xhdfeupload y x
    assert r(active) == 1 & r(gpu_ready) == 1
    foreach route in "" "rgpu" {
        foreach session in 90 99.9 {
            set level `session'
            foreach option in "" "level(95)" {
                quietly xhdfe y x, noabsorb `route' `option'
                matrix fitted = r(table)
                assert r(level) == cond("`option'" == "", `session', 95)
                assert e(gpu_used) == 1 & "`e(gpu_backend)'" == "cuda" & "`e(gpu_status)'" == "used"
                if "`route'" == "" assert "`e(upload_route)'" == "resident"
                quietly xhdfe, `option'
                matrix replay = r(table)
                assert mreldif(replay, fitted) == 0
            }
        }
        capture quietly xhdfe y x in 1/1, noabsorb `route' nosample
        assert _rc == 2001 & "`e(cmd)'" == ""
    }
    xhdfeupload, clear
    set level 95
    display "A3_RESIDENT_PASS"
}
else display "A3_RESIDENT_NOT_RUN"
display "PARIDADE_A3_DECISOES_PASS"

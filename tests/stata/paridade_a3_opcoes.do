* A3, part 2. Run in a fresh directory, with the ado path and thread count as arguments.
* All cache files belong to this run. Keep them for inspection.
version 16
clear all
set more off
set linesize 200
args ado threads
if (c(macrolen) < 1000000) set maxvar 32000
adopath ++ "`ado'"
sysuse auto, clear
global XHDFE_OPTSETTINGS
local cpu gpubackend(cpu) numthreads(`threads')
local failures 0

* The first package command is xhdfeupload. On a host with a visible device
* a valid upload would initialise CUDA, so leave that part to the resident tests.
which xhdfeupload
if (!fileexists("/dev/nvidiactl") & !fileexists("/dev/dxg")) {
    quietly xhdfeupload price weight, optsettings(parallel_read(off))
    local status "`r(status)'"
    local reason "`r(reason)'"
    assert "`status'" == "unavailable"
    foreach settings in `""parallel_read(off)""' `"`"parallel_read(off)"'"' ///
        `"`"parallel_read(off) absorption_cache("cache a(1).bin")"'"' {
        capture noisily xhdfeupload price weight, optsettings(`settings')
        local rc = _rc
        if (`rc' | "`r(status)'" != "`status'" | "`r(reason)'" != "`reason'") local ++failures
        display "UPLOAD rc=`rc' status=`r(status)' reason=`r(reason)'"
    }
}
else display "UPLOAD skipped on a host with a visible device"
capture noisily xhdfeupload price weight, optsettings("parallel_read(invalid)")
assert _rc == 198

* xfepout is also usable without xhdfe. Write through ordinary and compound
* quotes, using both the canonical option and the alias for the cache file.
which xfepout
tempname stem
local paths `""p a(1).bin" "á cl(9).bin" "b,g(2).bin" "cmaxiter(.).bin" "t fvwrapon(width) a(2) iter(.).bin" "v (a(1) cl(2)),g(3) maxiter(.).bin""'
local k 0
foreach file of local paths {
    local ++k
    local path "`stem'_xp_`k'_`file'"
    local cache `"absorptioncache("`path'")"'
    if mod(`k', 2) == 0 local cache `"abscachefile(`"`path'"')"'
    local command `"xfepout price weight length, a(rep78 foreign) generate(xp`k'_) `cache' absorptioncachemode(write) `cpu'"'
    quietly `command'
    mata: st_local("same", strofreal(st_global("e(cmdline)") == st_local("command")))
    assert `same'
    local written = fileexists("`path'")
    if !`written' local ++failures
    display "XFEPOUT `k' literal=`written' cmdline=`same' `path'"
}
capture noisily xfepout price, a(rep78) absorb(foreign) generate(duplicate_) `cpu'
assert _rc == 198

* In xhdfe, include a path in optsettings(), an outer pair of compound
* quotes around the whole list and a direct cache option with compound quotes.
which xhdfe
local k 0
foreach file of local paths {
    local ++k
    local path "`stem'_xh_`k'_`file'"
    local cache `"optsettings(absorption_cache("`path'") absorption_cache_mode(write))"'
    if `k' == 5 local cache `"optsettings(`"absorption_cache("`path'") absorption_cache_mode(write)"')"'
    if `k' == 6 local cache `"absorptioncache(`"`path'"') abscachemode(write)"'
    local command `"xhdfe price weight length, a(rep78 foreign) `cache' `cpu'"'
    quietly `command'
    mata: st_local("same", strofreal(st_global("e(cmdline)") == st_local("command")))
    assert `same'
    local written = fileexists("`path'")
    if !`written' local ++failures
    display "XHDFE `k' literal=`written' cmdline=`same' `path'"
    if `written' {
        matrix b_write = e(b)
        matrix V_write = e(V)
        quietly xhdfe price weight length, absorb(rep78 foreign) absorptioncache("`path'") abscachemode(read) `cpu'
        matrix D = e(opt_diagnostics)
        assert D[rownumb(D, "absorption_cache"),6] == 1
        assert mreldif(b_write, e(b)) <= 1e-9 & mreldif(V_write, e(V)) <= 1e-8
    }
}
capture noisily xhdfe price weight, a(rep78) absorb(foreign) `cpu'
assert _rc == 198
capture noisily xhdfe price weight, a(rep78) optsettings(a(1)) `cpu'
assert _rc == 198

* The ignored option records the nested text itself, including unquoted
* options and their arguments. The outer alias still takes effect.
local nested `"parallel(2, inner(a(3),g(2) cl(4) maxiter(.)), tmp_path(`"path a(1) cl(3),g(2) maxiter(.)"'))"'
quietly xhdfe price weight, a(rep78 foreign) `nested' `cpu'
mata: st_local("same", strofreal(strtrim(st_global("e(opt_compat_ignored)")) == st_local("nested")))
if !`same' local ++failures
display "NESTED literal=`same'"
quietly xhdfe, fvwrapon(word)
matrix plain = r(table)
quietly xhdfe, fvwrapon("ignore fvwrapon(inner)")
matrix replay = r(table)
assert mreldif(plain, replay) == 0

* The first stage inherits the solver budget, not the named cache.
local iv price weight length, a(rep78 foreign) endogenous(length) instruments(trunk turn) first `cpu'
quietly xhdfe `iv' maxiter(1000000000)
local first "`e(firststage_options)'"
matrix fs = e(first)
assert strpos("`first'", "maxiter(1000000000)") > 0
foreach budget in maxiter(.) iter(.) iterate(.) iterations(.) {
    quietly xhdfe `iv' `budget' optsettings(absorption_cache("`path'") absorption_cache_mode(read))
    assert "`e(firststage_options)'" == "`first'"
    assert "`e(opt_firststage_settings)'" == "snapshot(stata)"
    assert mreldif(fs, e(first)) == 0
}
display "FIRST_STAGE `first'"

* A real call of over 900,000 bytes. Keep the model, sample, option order,
* quote marks and payload intact. Read the locals in Mata, not on its command line.
mata: st_local("pad", invtokens(J(1,90000,"abcdefghi"), "_"))
local raw `"parallel(2, tmp_path("`pad' a(1) cl(2) x,g(4) maxiter(.)"))"'
quietly regress price weight if rep78 < 5
quietly count if e(sample)
local expected = r(N)
local command `"xhdfe price weight if e(sample), `raw' a(rep78) `cpu' nowarn iter(.)"'
quietly `command'
assert e(N) == `expected'
mata: st_local("size", strofreal(strlen(st_global("e(cmdline)"))))
mata: st_local("same", strofreal(st_global("e(cmdline)") == st_local("command")))
mata: st_local("literal", strofreal(strtrim(st_global("e(opt_compat_ignored)")) == st_local("raw")))
assert `size' >= 900000 & `same'
if !`literal' local ++failures
display "LONG bytes=`size' sample=`expected' cmdline=`same' literal=`literal'"

* A space before l() inside absorb() must not turn it into a level() option.
clear
set seed 5
set obs 48
generate byte id = ceil(_n/12)
generate byte t = mod(_n - 1, 12) + 1
xtset id t
generate byte f = 1 + mod(id, 2)
generate double z = rnormal()
generate double x = rnormal()
generate double y = x + f*z + rnormal()
generate double z0 = z
generate double z1 = L.z
local command "xhdfe y x, absorb(f#c.( l(0/1).z )) `cpu'"
quietly `command'
mata: st_local("same", strofreal(st_global("e(cmdline)") == st_local("command")))
assert `same'
assert e(sample) == (t > 1) & e(N) == 44
matrix b_lags = e(b)
matrix V_lags = e(V)
local df_lags = e(df_r)
foreach term in "f#c.(l(0/1).z)" "f#c.(z0 z1)" {
    quietly xhdfe y x, absorb(`term') `cpu'
    assert e(sample) == (t > 1) & e(df_r) == `df_lags'
    assert mreldif(b_lags, e(b)) == 0 & mreldif(V_lags, e(V)) == 0
}
quietly regress y x ibn.f#c.z0 ibn.f#c.z1, noconstant
assert e(sample) == (t > 1) & e(df_r) == `df_lags'
assert abs(_b[x] - b_lags[1,1]) <= 1e-9 * max(1, abs(_b[x]))
assert reldif(_se[x], sqrt(V_lags[1,1])) <= 1e-7
display "LAGS N=" e(N) " df_r=" e(df_r) " b=" %21x _b[x] " se=" %21x _se[x]

display "FAILURES `failures'"
assert `failures' == 0
display "PARIDADE_A3_OPCOES_OK `threads'"

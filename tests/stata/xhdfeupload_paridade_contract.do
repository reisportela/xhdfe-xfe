* U1/U2. Exercise parsing and the CPU-only availability path.
version 16.0
clear
set more off
set processors 2
local ado : env XHDFE_STATA_ADOPATH
adopath ++ "`ado'"
which xhdfeupload
which _xhdfe_optsettings

set obs 10
generate double x=_n
generate double y=x+sin(x)
quietly regress y x
matrix B=e(b)
matrix V=e(V)
generate byte selected=e(sample)
global XHDFE_OPTSETTINGS "parallel_read(on)"
global XHDFE_UPLOAD_ACTIVE 0

* A per-command setting belongs only to a capture with a variable list.
foreach mode in "" status clear {
    foreach setting in "inexistente(1)" "parallel_read(off)" `""parallel_read(off)""' {
        capture noisily xhdfeupload, `mode' optsettings(`setting')
        local rc = _rc
        display `"U1 `mode' `setting' rc=`rc'"'
        assert `rc'==198
        assert "$XHDFE_OPTSETTINGS"=="parallel_read(on)" & "$XHDFE_UPLOAD_ACTIVE"=="0"
        assert mreldif(B,e(b))==0 & mreldif(V,e(V))==0 & e(sample)==selected
    }
    quietly xhdfeupload, `mode'
    local expected = cond("`mode'"=="clear","cleared","inactive")
    assert "`r(status)'"=="`expected'" & r(active)==0 & r(gpu_ready)==0
    assert "$XHDFE_OPTSETTINGS"=="parallel_read(on)" & "$XHDFE_UPLOAD_ACTIVE"=="0"
}
* A rejected clear cannot release an earlier snapshot.
global XHDFE_UPLOAD_ACTIVE 1
capture noisily xhdfeupload, clear optsettings(parallel_read(off))
assert _rc==198 & "$XHDFE_UPLOAD_ACTIVE"=="1"
global XHDFE_UPLOAD_ACTIVE 0

* The catalogue still validates keys, values and duplicates after unquoting.
foreach invalid in "inexistente(1)" "parallel_read(talvez)" "parallel_read(on) parallel_read(off)" {
    capture noisily xhdfeupload y x, optsettings("`invalid'")
    assert _rc==198
}
if !fileexists("/dev/nvidiactl") & !fileexists("/dev/dxg") {
    foreach setting in "parallel_read(off)" "parallel_read(off) session(ignore)" {
        quietly xhdfeupload y x, optsettings(`setting')
        local status "`r(status)'"
        local reason "`r(reason)'"
        assert "`status'"=="unavailable" & r(gpu_ready)==0 & r(active)==0
        quietly xhdfeupload y x, optsettings("`setting'")
        display "U2 `setting' status=`r(status)' reason=`r(reason)'"
        assert "`r(status)'"=="`status'" & "`r(reason)'"=="`reason'"
        assert r(active)==0 & r(gpu_ready)==0 & r(N)==0 & r(columns)==0
        assert r(host_bytes)==0 & r(gpu_bytes)==0 & r(capture_threads)==0
        assert "`r(upload_reader)'"=="none" & "`r(backend)'"=="cpu"
    }
    quietly xhdfeupload y x, optsettings(fe_structure_cache("path with spaces"))
    assert "`r(status)'"=="unavailable"
    quietly xhdfeupload y x, optsettings(`"fe_structure_cache("path with spaces")"')
    assert "`r(status)'"=="unavailable"
}
else display "U2_CPU_NOT_RUN device visible"
assert mreldif(B,e(b))==0 & mreldif(V,e(V))==0 & e(sample)==selected
assert "$XHDFE_OPTSETTINGS"=="parallel_read(on)" & "$XHDFE_UPLOAD_ACTIVE"=="0"
display "XHDFEUPLOAD_PARIDADE_PASS"

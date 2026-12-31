* RG5. Exercise the display option without uploading any data or using CUDA.
version 16.0
clear
set more off
set processors 2
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"
which xhdfe
which xhdfe_rgpu

range x 1 120 120
generate double y=x+sin(x)
global XHDFE_UPLOAD_ACTIVE 0
quietly xhdfe y x, gpubackend(cpu) numthreads(`nt')
matrix B=e(b)
matrix V=e(V)
generate byte sample=e(sample)
local failures 0
foreach value in -1 0 1 {
    capture quietly regress y x, fvwrap(`value')
    local expected=_rc
    assert `expected'==198*(`value'<0)
    foreach active in 0 1 {
        global XHDFE_UPLOAD_ACTIVE `active'
        capture noisily xhdfe y x, fvwrap(`value') gpubackend(cpu) numthreads(`nt')
        local rc=_rc
        display "RG5 active=`active' value=`value' rc=" `rc'
        local failures = `failures' + (`rc'!=`expected')
        if !`rc' {
            assert e(gpu_used)==0 & mreldif(e(b),B)==0 & mreldif(e(V),V)==0 & sample==e(sample)
        }
        else assert "`e(cmd)'"==""
        quietly xhdfe y x, gpubackend(cpu) numthreads(`nt')
        capture noisily xhdfe, fvwrap(`value')
        local rc=_rc
        display "RG5 replay=`active' value=`value' rc=" `rc'
        local failures = `failures' + (`rc'!=`expected')
        assert mreldif(e(b),B)==0 & mreldif(e(V),V)==0 & sample==e(sample)
    }
    capture noisily xhdfe_rgpu :xhdfeupload: y x, fvwrap(`value') gpubackend(cpu)
    local rc=_rc
    display "RG5 helper value=`value' rc=" `rc'
    local failures = `failures' + (`rc'!=`expected')
    assert "$XHDFE_UPLOAD_ACTIVE"=="1"
    capture noisily xhdfe y x, rgpu fvwrap(`value') gpubackend(cpu)
    assert _rc==198 & "$XHDFE_UPLOAD_ACTIVE"=="1"
}
global XHDFE_UPLOAD_ACTIVE 0
assert `failures'==0
display "XHDFE_RGPU_PARIDADE_PASS"

* T1. The directory can contain the names of both ados.
version 16.0
clear all
set more off
set linesize 200
set processors 2
local source : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
if "`source'" == "" exit 198

* A new directory under the session's temporary files. Copy the package files
* byte for byte and verify that no installed copy is used.
tempfile stage
local folder "`stage' xhdfe.ado-dir xfepout.ado-dir"
mkdir "`folder'"
local files xhdfe.ado xfepout.ado xhdfeakm.ado xhdfeconnected.ado xhdfegelbach.ado ///
    _xhdfe_optsettings.ado xhdfe.plugin xfepout.plugin
foreach name of local files {
    copy "`source'/`name'" "`folder'/`name'"
}
adopath ++ "`folder'"
foreach name of local files {
    quietly findfile `name'
    assert "`r(fn)'" == "`folder'/`name'"
}
display "T1 folder=`folder' threads=`nt'"

range x 1 120 120
generate double z = x/20 + sin(x)
generate double y = x + 2*z + cos(2*x)
generate int w = ceil(x/4)
generate byte f = 1 + mod(x-1,4)
quietly regress y z i.w i.f
scalar reference_b = _b[z]
quietly regress y i.w i.f
predict double reference_y, residuals
quietly regress z i.w i.f
predict double reference_z, residuals

* Check each return code before asserting success, so the negative control
* records both producers and the three already corrected commands.
local failures 0
foreach call in "xhdfe y z, absorb(w f) numthreads(`nt')" ///
    "xfepout y z, absorb(w f) generate(p_) numthreads(`nt')" ///
    "xhdfeakm y, worker(w) firm(f) threads(`nt')" ///
    "xhdfeconnected w f, generate(group_id) threads(`nt')" ///
    "xhdfegelbach y, x1(x) x2groups(A=z) threads(`nt')" {
    gettoken name rest : call
    capture noisily `call'
    local rc = _rc
    display "T1 `name' rc=" `rc'
    if `rc' {
        local ++failures
        continue
    }
    if "`name'"=="xfepout" {
        assert "$XFEPOUT_PLUGIN_PATH_INTERNAL" == "`folder'/xfepout.plugin"
        assert e(N)==120 & e(gpu_used)==0 & e(threads_requested)==`nt'
        assert abs(p_y-reference_y)<1e-8 & abs(p_z-reference_z)<1e-8
    }
    else {
        assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "`folder'/xhdfe.plugin"
        if "`name'"=="xhdfe" {
            assert e(N)==120 & e(gpu_used)==0 & e(threads_requested)==`nt'
            assert abs(_b[z]-scalar(reference_b))<1e-10
        }
        else {
            assert r(n_obs)==120 & r(gpu_used)==0 & r(threads_requested)==`nt'
            if "`name'"!="xhdfegelbach" assert r(n_workers)==30 & r(n_firms)==4
        }
    }
}
assert `failures'==0
display "XHDFE_CAMINHOS_PARIDADE_PASS"

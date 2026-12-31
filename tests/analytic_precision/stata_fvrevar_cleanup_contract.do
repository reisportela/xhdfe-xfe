* P0.4: native factor-variable temporaries are cleaned on success and failure.
* Usage: do stata_fvrevar_cleanup_contract.do <package>
version 18
clear all
set more off
set linesize 255
local threads : environment TEST_THREADS
if "`threads'" == "" local threads 8
local processors 8
if `threads' != 8 local processors = min(`threads', c(processors_lic))
set processors `processors'
args package
if `"`package'"' == "" {
    display as error "Specify the xhdfe runtime"
    exit 198
}
global S_ADO `"`package';BASE"'
foreach file in xhdfe.ado xhdfe.plugin {
    quietly findfile `file'
    assert `"`r(fn)'"' == `"`package'/`file'"'
}
which xhdfe
assert c(MP) & c(processors) == `processors'

set seed 20261222
quietly set obs 800
generate int id = _n
generate byte cat = 1 + mod(_n,3)
generate byte selected = mod(_n,7) != 0
generate double z = rnormal()
generate double x = rnormal()
* Protect both a name in the former stub namespace and a user regressor in it.
generate double __xhdfe_1 = rnormal()
generate double __xhdfe_user = rnormal()
generate double y = x + .2*__xhdfe_1 + .3*__xhdfe_user + .5*cat + .1*cat*z + rnormal()
quietly replace z = . in 11
quietly replace x = .a in 17
local lhs_rhs "y x __xhdfe_1 __xhdfe_user i.cat##c.z"
local restriction "if selected in 9/795"
local opts "numthreads(`threads') gpubackend(cpu) tolerancemode(reghdfe-comparable) tolerance(1e-8) absorptioncachemode(off)"
quietly regress `lhs_rhs' `restriction'
matrix native_b = e(b)
matrix native_V = e(V)
quietly generate byte native_sample = e(sample)
quietly predict double native_xb if e(sample), xb
unab before : _all
quietly datasignature
local before_sig `"`r(datasignature)'"'

quietly xhdfe `lhs_rhs' `restriction', noabsorb `opts'
assert `"$XHDFE_PLUGIN_PATH_INTERNAL"' == `"`package'/xhdfe.plugin"'
assert e(sample) == native_sample & e(converged) == 1 & e(gpu_used) == 0
matrix fit_b = e(b)
matrix fit_V = e(V)
local reference_cols : colnames native_b
local actual_cols : colnames fit_b
local actual_vcols : colnames fit_V
local actual_vrows : rownames fit_V
assert "`actual_cols'" == "`reference_cols'" & "`actual_vcols'" == "`reference_cols'" & "`actual_vrows'" == "`reference_cols'"
local interaction : list posof "2.cat#c.z" in actual_cols
assert `interaction' > 0
forvalues j = 1/`=colsof(fit_b)' {
    assert abs(fit_b[1,`j'] - native_b[1,`j']) <= 1e-9*max(1,abs(native_b[1,`j']))
    forvalues k = 1/`=colsof(fit_b)' {
        assert abs(fit_V[`j',`k'] - native_V[`j',`k']) <= 1e-8*sqrt(native_V[`j',`j']*native_V[`k',`k'])
    }
}
quietly predict double fit_xb if e(sample), xb
assert abs(fit_xb-native_xb) <= 1e-9*max(1,abs(native_xb)) if native_sample
drop fit_xb
unab after : _all
assert "`after'" == "`before'"
quietly datasignature
assert `"`r(datasignature)'"' == `"`before_sig'"'
display "FV_CLEANUP success colnames=`actual_cols'"

* A deterministic error after factor expansion and before calling the plugin:
* exercise the stale-binding guard without replacing or unloading the plugin.
local actual_plugin `"$XHDFE_PLUGIN_PATH_INTERNAL"'
global XHDFE_PLUGIN_PATH_INTERNAL "stale-plugin-path"
capture noisily xhdfe `lhs_rhs' `restriction', noabsorb `opts' residuals(failed_residual)
local rc = _rc
global XHDFE_PLUGIN_PATH_INTERNAL `"`actual_plugin'"'
assert `rc' == 498 & "`e(cmd)'" == ""
unab after : _all
assert "`after'" == "`before'"
quietly datasignature
assert `"`r(datasignature)'"' == `"`before_sig'"'
display "FV_CLEANUP stale_plugin rc=" `rc'

* A plugin error after expansion and before any estimate is published.
capture noisily xhdfe `lhs_rhs' `restriction', absorb(id) `opts' residuals(failed_residual)
local rc = _rc
assert inlist(`rc',2000,2001) & "`e(cmd)'" == ""
unab after : _all
assert "`after'" == "`before'"
quietly datasignature
assert `"`r(datasignature)'"' == `"`before_sig'"'
display "FV_CLEANUP all_singletons rc=" `rc'

* The same model still fits and returns identical estimates after both failures.
quietly xhdfe `lhs_rhs' `restriction', noabsorb `opts'
mata: assert(all(st_matrix("e(b)") :== st_matrix("fit_b")))
mata: assert(all(st_matrix("e(V)") :== st_matrix("fit_V")))
assert e(sample) == native_sample & e(converged) == 1
unab after : _all
assert "`after'" == "`before'"
quietly datasignature
assert `"`r(datasignature)'"' == `"`before_sig'"'
display "STATA_FVREVAR_CLEANUP_CONTRACT_PASS"

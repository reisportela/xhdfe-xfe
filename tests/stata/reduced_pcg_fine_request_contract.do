* One Stata session of tests/stata/reduced_pcg_fine_request_contract.sh (package D, 23nov2026):
* xhdfe fits on the synthetic panel FR_DATA, one per step, in this order, each with its own options
* and Stata globals, and one receipt per fit (the results in hex, then the diagnostics of the finer
* blocks and of the read). Synthetic data only.
* env: FR_XHDFE_ADO (folder with xhdfe.ado and its plugin), FR_DATA (.dta), FR_OUT (receipt folder),
*      FR_TAG (receipt prefix), FR_STEPS: steps separated by ";", each "label!options!fine!pretouch"
*      where options are the extra options of the fit ("~" in place of each space) and fine/pretouch
*      the values of the globals XHDFE_REDUCED_PCG_APPLY_FINE and XHDFE_PARALLEL_READ_PRETOUCH for
*      that fit ("-": none, unset); FR_SETTINGS (package T, 16dec2026), optional: the session list of
*      optsettings() for every fit of the session, such as compatibility(environment) or profile_cpu(on).
version 18.0
clear all
set more off
local XADO : environment FR_XHDFE_ADO
local DATA : environment FR_DATA
local OUT  : environment FR_OUT
local TAG  : environment FR_TAG
local STEPS : environment FR_STEPS
local SETTINGS : environment FR_SETTINGS
global XHDFE_OPTSETTINGS `"`SETTINGS'"'
set processors 16
adopath ++ "`XADO'"
use "`DATA'", clear
local i 0
while (`"`STEPS'"' != "") {
    gettoken step STEPS : STEPS, parse(";")
    if (`"`step'"' == ";") continue
    local ++i
    tokenize `"`step'"', parse("!")
    local label `1'
    local opts `"`3'"'
    local gfine `5'
    local gtouch `7'
    if (`"`opts'"' == "-") local opts ""
    local opts : subinstr local opts "~" " ", all
    macro drop XHDFE_REDUCED_PCG_APPLY_FINE XHDFE_PARALLEL_READ_PRETOUCH
    if ("`gfine'" != "-") global XHDFE_REDUCED_PCG_APPLY_FINE "`gfine'"
    if ("`gtouch'" != "-") global XHDFE_PARALLEL_READ_PRETOUCH "`gtouch'"
    capture noisily xhdfe y x1 x2, a(worker firm year) vce(cluster worker) tolerance(1e-8) ///
        tolerancemode(reghdfe-comparable) abscachemode(off) numthreads(16) `opts'
    local rc = _rc
    macro drop XHDFE_REDUCED_PCG_APPLY_FINE XHDFE_PARALLEL_READ_PRETOUCH
    tempname fh
    file open `fh' using "`OUT'/`TAG'_`i'_`label'.txt", write text replace
    file write `fh' "rc `rc'" _n
    if (`rc' != 0) {
        * Round 09, E.3: what a command that failed left in e(): its command name, whether estimates are
        * there, and their N and first coefficient (missing/none when e() holds no estimates).
        capture confirm matrix e(b)
        local eb = cond(_rc == 0, "present", "none")
        file write `fh' "e_cmd `e(cmd)'" _n "e_b `eb'" _n "e_N " %21x (e(N)) _n
        if ("`eb'" == "present") file write `fh' "e_b1 " %21x (el(e(b), 1, 1)) _n
    }
    if (`rc' == 0) {
        file write `fh' "method " (e(absorption_method_used)) _n "status " (e(reduced_pcg_status)) _n
        file write `fh' "gpu_used " (e(gpu_used)) _n "gpu_backend `e(gpu_backend)'" _n "gpu_status `e(gpu_status)'" _n
        matrix b = e(b)
        matrix V = e(V)
        local k = colsof(b)
        forvalues a = 1/`k' {
            file write `fh' "b`a' " %21x (b[1,`a']) _n
            forvalues c = 1/`k' {
                file write `fh' "V`a'_`c' " %21x (V[`a',`c']) _n
            }
        }
        foreach s in N rss tss r2 df_a df_r iterations abs_residual_rel converged {
            file write `fh' "`s' " %21x (e(`s')) _n
        }
        file write `fh' "== diagnostics" _n
        file write `fh' "fine_request `e(reduced_pcg_fine_request)'" _n "fine_source `e(reduced_pcg_fine_source)'" _n
        foreach s in reduced_pcg_fine_used reduced_pcg_fine_parts reduced_pcg_hinted_applies reduced_pcg_fine_alloc_failed ///
            reduced_pcg_fine_retry reduced_pcg_fine_retry_factor reduced_pcg_cache_hit read_parallel read_fallback read_pretouch {
            file write `fh' "`s' " (e(`s')) _n
        }
        file write `fh' "read_pretouch_source `e(read_pretouch_source)'" _n "read_parallel_reason `e(read_parallel_reason)'" _n
    }
    file close `fh'
}

* cuda_warmup_contract.do <package> <leg> <default|off>: the start of CUDA beside the read of the data, which one thread of the
* team makes in the first ordinary CUDA fit of a session (optsettings(cuda_warmup())), on a synthetic panel. Every leg writes
* the return code and, in hexadecimal, the results of its fits to results.txt, which must not depend on the setting.
* tests/stata/cuda_warmup_contract.sh runs each leg twice, with no setting and with it off, each time in a fresh process,
* compares the two files and reads in standard error which fits started early and why the others did not.
version 16
clear all
set more off
set linesize 200
args ado leg warmup
adopath ++ "`ado'"
global CW_SETTINGS "profile_cuda(on)"
if ("`warmup'" == "off") global CW_SETTINGS "cuda_warmup(off) $CW_SETTINGS"
if ("`leg'" == "quiet") global CW_SETTINGS = cond("`warmup'" == "off", "cuda_warmup(off)", "")
if ("`leg'" == "serial") global CW_SETTINGS "parallel_read(off) $CW_SETTINGS"
if ("`leg'" == "static") global CW_SETTINGS "parallel_read_dynamic(off) $CW_SETTINGS"

* Six years per person: 300,000 rows and at least seven variables, enough for the parallel reader and the checked read.
set seed 20261229
quietly set obs 300000
generate long person = 1 + floor((_n - 1)/6)
generate int year = 1 + mod(_n - 1, 6)
generate int firm = 1 + floor(2000*runiform())
forvalues k = 1/4 {
    generate double x`k' = rnormal() + .1*mod(person, 7)
}
generate double y = x1 + .5*x2 + .2*mod(firm, 5) + .1*year + rnormal()
generate double wt = .5 + runiform()
generate double z = x1 + rnormal()
generate double hole = cond(_n == 1234, ., x1)
generate long alone = _n
quietly bysort person (year): generate double xg = x1[1]
generate double yg = xg + mod(person, 11)
generate int fg = mod(person, 400)

file open cw using "results.txt", write replace text

* cw_fit <bits|codes> <expected return code> <backend> <threads> <command and options>: codes writes only the return code and
* the counts, for the fits whose sums on the device do not repeat to the last bit from one run to the next
program define cw_fit
    gettoken what 0 : 0
    gettoken code 0 : 0
    gettoken backend 0 : 0
    gettoken threads 0 : 0
    if ("$CW_SETTINGS" != "") local 0 "`0' optsettings($CW_SETTINGS)"
    capture noisily xhdfe `0' gpubackend(`backend') numthreads(`threads')
    local rc = _rc
    file write cw "rc `rc'"
    assert `rc' == `code'
    if (`rc' == 0) {
        assert e(gpu_used) == ("`backend'" == "cuda") & "`e(gpu_backend)'" == "`backend'"
        * A fit on the CPU reads neither of the two settings: silence alone would not tell.
        if ("`backend'" == "cpu") {
            foreach setting in profile_cuda cuda_warmup {
                if (strpos(" $CW_SETTINGS", " `setting'(")) assert strpos(" `e(opt_setting_outcomes)' ", " `setting'=not_read ") > 0
            }
        }
        foreach s in N df_r df_m df_a absorption_method_used threads_requested threads_effective threads_used ///
            parallel_workers_active reduced_pcg_status {
            file write cw " `s' " %21x (e(`s'))
        }
        if ("`what'" == "bits") file write cw " iterations " %21x (e(iterations)) " rss " %21x (e(rss))
        local matrices = cond("`what'" == "bits", "b V", "")
        foreach m of local matrices {
            tempname M
            matrix `M' = e(`m')
            forvalues r = 1/`=rowsof(`M')' {
                forvalues c = 1/`=colsof(`M')' {
                    file write cw " `m' " %21x (`M'[`r', `c'])
                }
            }
        }
    }
    file write cw _n
end

local model "y x1-x4, absorb(person firm year) vce(cluster person)"
local ordinary "cw_fit bits 0 cuda 4 `model'"
if (inlist("`leg'", "ordinary", "quiet", "serial", "static")) {
    `ordinary'
    `ordinary'
}
else if ("`leg'" == "missing") {
    * The plugin meets the missing value in the first block, which is the calling thread's: it does not start CUDA beside a
    * read that it will discard, leaves before the fit and is called again with the sample marked. That read starts it.
    cw_fit bits 0 cuda 4 y hole x2-x4, absorb(person firm year)
    `ordinary'
}
else if ("`leg'" == "singletons") {
    cw_fit bits 2001 cuda 4 y x1-x4, absorb(alone year)
    `ordinary'
}
else if ("`leg'" == "refused") {
    * Refused before any CUDA call: the next fit is the first that starts it.
    cw_fit bits 198 cuda 4 y x1-x4, absorb(person firm year) absorptionmethod(mlsmr)
    `ordinary'
}
else if ("`leg'" == "cpu") {
    cw_fit bits 0 cpu 4 `model'
    `ordinary'
}
else if ("`leg'" == "weights") {
    cw_fit codes 0 cuda 4 y x1-x4 [aw=wt], absorb(person firm year)
    `ordinary'
}
else if ("`leg'" == "iv") cw_fit codes 0 cuda 4 y x1-x4, absorb(person firm year) endogenous(x1) instruments(z)
else if ("`leg'" == "slopes") cw_fit codes 0 cuda 4 y x1-x3, absorb(person firm year##c.x4)
else if ("`leg'" == "group") cw_fit codes 0 cuda 4 yg xg, absorb(fg) group(person)
else if ("`leg'" == "one_thread") cw_fit bits 0 cuda 1 `model'
else if ("`leg'" == "cache") cw_fit codes 0 cuda 4 `model' absorptioncache("transform.bin")
else if ("`leg'" == "unavailable") {
    * The shell hides the device.
    cw_fit bits 198 cuda 4 `model'
    cw_fit bits 198 cuda 4 `model'
}
else {
    display as error "unknown leg `leg'"
    exit 111
}
file close cw
display "CUDA_WARMUP_PASS `leg'"

*! Two reads of the data that differ in the parallel Stata read (23dec2026; docs/LICOES_RAPIDO_244_20261223.md).
* On Apple arm64 every block of the parallel read is read twice; elsewhere only with optsettings(parallel_read_twice(on)),
* which the calls below then ask for. When the two reads differ the plugin goes back to the
* serial reader for the rest of the session, and starts the call again if it had already kept part of a parallel pass.
* XHDFE_TEST_PARALLEL_READ_DIFFERENCE=select|fused|wide makes one difference in the selection, the fused pass or an
* identifier beyond the range of long. Run this file once without the variable and once with each value: the three
* commands of a session must return the bits of the session without it, and say why they read serially.
*
*   stata-mp -q -e do tests/stata/parallel_read_restart_contract.do <package folder> <results file> <none|select|fused|wide>
*
* tests/stata/run_parallel_read_restart.sh runs the four sessions and compares them. 4 million rows: the parallel read
* needs 8 million values.
version 17
args runtime out hook
adopath ++ "`runtime'"
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
if ("`c(os)'" != "MacOSX") local twice optsettings(parallel_read_twice(on))
set seed 7
set obs 4000000
generate double wide = 3e9 + ceil(40000 * runiform())
generate long b = ceil(300 * runiform())
generate double x = rnormal() + b / 300
generate double y = x + mod(wide, 17) / 10 + b / 100 + rnormal()
generate byte use = runiform() < .9
file open f using "`out'", write text replace
forvalues v = 1/3 {
    capture noisily xhdfe y x if use, absorb(fa`v'=wide fb`v'=b) vce(cluster wide) residuals(r`v') ///
        numthreads(`threads') `twice'
    local rc = _rc
    file write f "rc=`rc' N=" (e(N)) " b=" %21x (_b[x]) " se=" %21x (_se[x]) " it=" (e(iterations)) _n
    foreach z in fa`v' fb`v' r`v' {
        quietly summarize `z' if e(sample)
        file write f %21x (r(mean)) " " %21x (r(sd)) " " %21x (r(max)) " n=" (r(N)) _n
    }
    local how = cond("`hook'" == "none", "1 parallel_completed", "0 read_difference")
    if `rc' | trim("`e(read_parallel)' `e(read_parallel_final_reason)'") != "`how'" {
        file write f "FAIL command `v': rc=`rc' read=`e(read_parallel)' `e(read_parallel_final_reason)'" _n
    }
}
file close f
exit, clear

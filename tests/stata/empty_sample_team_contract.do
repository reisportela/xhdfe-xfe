* Package G (G0, 15dec2026): one call of xfepout or xhdfe on synthetic data whose every row the singleton scan prunes,
* run by tests/stata/empty_sample_team_contract.sh in a fresh session (a crash ends it). Two modes:
*   vista   the call as the last command, without capture, as a user types it: what it prints and, when it fails,
*           its error (r(#);) follow the marker ES_BEGIN to the end of the log;
*   estado  the call under capture noisily, then one line ESRESULT with the return code and the state of the data
*           afterwards (aggregates only), and ES_DONE.
* Designs: one, twelve rows of one effect whose groups are all singletons; allpruned, twelve rows of three effects of
* distinct identifiers; cascade, a chain (5000+k, 7000+k), (5001+k, 7000+k), k = 0..19, that the scan removes wave by
* wave; rows (package H), a cycle of two effects without a singleton, the control with an estimation sample.
* Variants: plain, fw (frequency weights of one), cluster (a cluster of three rows), maxiter1 (maxiter(1), package H).
* After ESRESULT, one line ESGPU with e(gpu_status), e(gpu_used), e(gpu_attempted) and e(gpu_status_code).
*   do empty_sample_team_contract.do <vista|estado> <xfepout_gen|xfepout_clear|xhdfe> <threads> <cpu|cuda|envcuda>
*      <one|allpruned|cascade|rows> <plain|fw|cluster|maxiter1>
* env: XHDFE_STATA_ADOPATH, the package's stata folder.
args mode consumer threads backend design variant
version 16
clear all
set more off
set linesize 255
set processors 4
local pkg : environment XHDFE_STATA_ADOPATH
adopath ++ "`pkg'"
which xhdfe
which xfepout
if "`design'" == "one" {
    set obs 12
    generate long a = 100 + _n
    local absorb a
}
else if "`design'" == "allpruned" {
    set obs 12
    generate long a = 100 + _n
    generate long b = 500 + 3*_n
    generate long c = 900 + 7*_n
    local absorb a b c
}
else if "`design'" == "rows" {
    * The control with rows (package H, 15dec2026): a cycle of 20 levels of each effect, two rows per level, no
    * singleton; the absorption needs several iterations.
    set obs 40
    generate long k = floor((_n-1)/2)
    generate long a = 100 + k
    generate long b = 500 + cond(mod(_n-1,2) == 0, k, mod(k+1, 20))
    drop k
    local absorb a b
}
else {
    set obs 40
    generate long k = floor((_n-1)/2)
    generate long a = 5000 + k + mod(_n-1, 2)
    generate long b = 7000 + k
    drop k
    local absorb a b
}
generate double x1 = sin(_n)
generate double x2 = 1/(1+_n)
generate double y = .5*_n - .25*mod(_n,3) + x1
local weight
local opts numthreads(`threads') gpubackend(`backend') abscachemode(off)
* Package H, A5 (16dec2026): envcuda asks for the device through XHDFE_GPU_BACKEND (set by the runner) under
* compatibility(environment), without gpubackend().
if "`backend'" == "envcuda" local opts numthreads(`threads') compatibility(environment) abscachemode(off)
if "`variant'" == "fw" {
    generate long f = 1
    local weight [fw=f]
}
if "`variant'" == "cluster" {
    generate long g = floor((_n-1)/3)
    if "`consumer'" == "xhdfe" local opts `opts' vce(cluster g)
    else local opts `opts' clustervars(g)
}
if "`variant'" == "maxiter1" local opts `opts' maxiter(1)
if "`consumer'" == "xfepout_gen" local call xfepout y x1 x2 `weight', absorb(`absorb') generate(r_) sample(s_) `opts'
else if "`consumer'" == "xfepout_clear" local call xfepout y x1 x2 `weight', absorb(`absorb') clear `opts'
else local call xhdfe y x1 x2 `weight', absorb(`absorb') `opts'
local N0 = _N
quietly ds
local before `r(varlist)'
display "ES_BEGIN"
if "`mode'" == "vista" {
`call'
display "ES_VISTA_DONE"
exit
}
capture noisily `call'
local rc = _rc
display "ES_END"
* the variables the call created and a signature of their values (_datasignature: rows, variables and a checksum)
quietly ds
local after `r(varlist)'
local created : list after - before
local signature none
if "`created'" != "" {
    quietly _datasignature `created', nonames
    local signature `r(datasignature)'
}
display "ESVARS created=`created' signature=`signature'"
capture confirm variable r_y
local gen = cond(_rc, -1, 0)
if `gen' == 0 {
    quietly count if !missing(r_y)
    local gen = r(N)
}
capture confirm variable s_
local smp = cond(_rc, -1, 0)
if `smp' == 0 {
    quietly count if s_ == 1
    local smp = r(N)
}
local eN = cond(missing(e(N)), -1, e(N))
display "ESRESULT rc=`rc' N_before=`N0' N_after=" _N " k_after=" c(k) " generated_nonmissing=`gen'" ///
    " sample_ones=`smp' e_N=`eN' e_cmd=`e(cmd)'"
* The GPU fields of the call (package H): an empty sample is not a GPU result that the CPU replaced.
display "ESGPU gpu_status=`e(gpu_status)' gpu_used=" e(gpu_used) " gpu_attempted=" e(gpu_attempted) ///
    " gpu_status_code=" e(gpu_status_code)
display "ES_DONE"

version 18
clear all
set more off
set linesize 255
set processors 16
* In a fresh session pass an absolute ado directory as the first argument.
* For the incompatibility test use the new ado with a pre-SSOR plugin and pass stale.
args directory variant
adopath ++ "`directory'"
which xhdfe
findfile xhdfe.plugin
set obs 524288
generate long worker = floor((_n-1)/8)
generate byte yr = mod(_n-1,8)
generate long firm = mod(floor(worker/2),4096)
generate byte cohort = floor(worker/8192)
replace firm=mod(firm+1+533*(cohort==1)+1361*(cohort==2),4096) if cohort<3 & yr>=2+cohort
generate double x1 = sin(_n*0.117)+mod(worker,7)
generate double x2 = cos(_n*0.033)+mod(firm,5)
generate double x3 = sin(_n*0.051)+yr
generate double x4 = cos(_n*0.021)
generate double y = x1*0.3-x2*0.2+mod(firm,17)*0.25+mod(worker,7)+sin(_n*0.015)
generate double wide = worker + 2^36
generate long cl = mod(worker,4096)
local x y x1 x2 x3 x4
local simple absorb(worker firm yr) vce(cluster worker) gpubackend(cpu) numthreads(24)
local full `simple' reducedpcgssor(on)
if "`variant'"=="stale" {
    capture noisily xhdfe `x', `full'
    local rc=_rc
    display "OLD_RC `rc'"
    assert `rc'==498
    display "STALE_PASS"
    exit
}
foreach bad in checkedread(maybe) reducedpcgssor(maybe) "reducedpcgssor(on) reducedpcgsplit(off)" "reducedpcgssor(on) reducedpcgruns(on)" "reducedpcgssor(on) reducedpcgjoint(on)" "reducedpcgssor(on) reducedpcg(off)" {
    capture xhdfe `x', `simple' `bad'
    local rc=_rc
    assert `rc'==198
}
display "INVALID_PASS"
xhdfe `x', `full' optsettings(reduced_pcg_trace(1))
display "FULL " e(N) " " e(ic) " " e(reduced_pcg_ssor_used) " " e(ssor_checked_read) " " e(ssor_sample_retry)
assert e(reduced_pcg_ssor_requested)==1 & e(reduced_pcg_ssor_used)==1
assert "`e(reduced_pcg_ssor_status)'"=="used"
assert e(reduced_pcg_ssor_products)>0 & e(ssor_checked_read)==1 & e(ssor_sample_retry)==0
assert e(precision_certified)==1 & e(abs_residual_rel)<=1e-11
matrix b1=e(b)
matrix V1=e(V)
quietly generate byte s1=e(sample)
quietly xhdfe `x' if _n<=_N, `full'
assert e(ssor_checked_read)==0
assert mreldif(b1,e(b))==0 & mreldif(V1,e(V))==0
assert s1==e(sample)
foreach switch in none off on off none {
    local opt
    if "`switch'"!="none" local opt reducedpcgssor(`switch')
    quietly xhdfe `x', `simple' reducedpcg(on) reducedpcgjoint(off) reducedpcgsplit(on) reducedpcgruns(off) `opt'
    assert e(reduced_pcg_ssor_requested)==("`switch'"=="on")
    assert e(reduced_pcg_ssor_used)==("`switch'"=="on")
    assert s1==e(sample)
    assert mreldif(b1,e(b))<1e-9 & mreldif(V1,e(V))<1e-8
}
display "TOGGLE_PASS"
* A cache hit reuses the result and executes no new SSOR products.
tempfile absorb_cache
quietly xhdfe `x', `full' absorptioncache("`absorb_cache'") abscachemode(write)
assert e(reduced_pcg_ssor_used)==1 & e(reduced_pcg_cache_hit)==0
quietly xhdfe `x', `full' absorptioncache("`absorb_cache'") abscachemode(read)
assert e(reduced_pcg_cache_hit)==1 & e(reduced_pcg_ssor_used)==0
assert "`e(reduced_pcg_ssor_status)'"=="cache"
assert mreldif(b1,e(b))==0 & mreldif(V1,e(V))==0
quietly xhdfe `x', `simple' reducedpcg(on) reducedpcgjoint(off) reducedpcgsplit(on) ///
    reducedpcgruns(off) reducedpcgssor(off) absorptioncache("`absorb_cache'") abscachemode(read)
assert e(reduced_pcg_cache_hit)==0 & e(reduced_pcg_ssor_used)==0
display "CACHE_PASS"
* In the two-way case the input reader is independent of the solver.
local threads : environment TEST_THREADS
if "`threads'" == "" local threads 10
local pair absorb(worker firm) vce(cluster worker) gpubackend(cpu) numthreads(`threads')
quietly xhdfe `x', `pair' checkedread(off)
assert e(checked_read)==0
matrix check_b=e(b)
matrix check_V=e(V)
quietly generate byte check_s=e(sample)
quietly xhdfe `x', `pair'
assert e(checked_read)==1 & e(reduced_pcg_ssor_used)==0
assert check_s==e(sample)
assert mreldif(check_b,e(b))==0 & mreldif(check_V,e(V))==0
quietly xhdfe `x' if yr!=5, `pair' checkedread(off)
matrix check_b=e(b)
matrix check_V=e(V)
quietly replace check_s=e(sample)
quietly xhdfe `x' if yr!=5, `pair' checkedread(on)
assert e(checked_read)==2 & e(read_sample_retry)==0
assert check_s==e(sample)
assert mreldif(check_b,e(b))==0 & mreldif(check_V,e(V))==0
quietly replace x1=.a if yr==5
quietly xhdfe `x' if yr!=5, `pair' checkedread(on)
assert e(checked_read)==2 & e(read_sample_retry)==0
assert check_s==e(sample)
quietly xhdfe `x' in 1/500000, `pair' checkedread(on)
assert e(checked_read)==0 & e(read_sample_retry)==1
assert !e(sample) if yr==5 | _n>500000
quietly replace x1=sin(_n*0.117)+mod(worker,7) if yr==5
display "CHECKED_READ_PASS"
local all absorb(wide firm yr) vce(cluster cl) numthreads(24) gpubackend(cpu) reducedpcgssor(on)
quietly xhdfe `x', `all'
assert e(ssor_checked_read)==1 & e(ssor_sample_retry)==0
quietly generate byte native=.
foreach v in y x1 x2 x3 x4 wide firm yr cl {
    tempvar original
    quietly clonevar `original'=`v'
    quietly replace `v'=.z if mod(_n,73)==0
    quietly replace `v'=. if mod(_n,271)==0
    quietly xhdfe `x' if _n<=_N, `all'
    matrix b0=e(b)
    matrix V0=e(V)
    quietly replace native=e(sample)
    quietly xhdfe `x', `all'
    assert e(ssor_checked_read)==0 & e(ssor_sample_retry)==1
    assert native==e(sample)
    assert mreldif(b0,e(b))==0 & mreldif(V0,e(V))==0
    quietly replace `v'=`original'
    display "MISSING_PASS `v'"
}
quietly xhdfe `x' in 1/300000, `full'
assert e(ssor_checked_read)==0
assert !e(sample) if _n>300000
quietly xhdfe `x', `full' optsettings(parallel_read(off))
assert e(ssor_checked_read)==0 & e(ssor_sample_retry)==1
assert mreldif(b1,e(b))==0 & mreldif(V1,e(V))==0
assert s1==e(sample)
quietly generate str12 code=string(firm)
quietly replace code="" if mod(_n,181)==0
quietly xhdfe `x', absorb(worker code yr) vce(cluster worker) numthreads(24) gpubackend(cpu) reducedpcgssor(on)
assert e(ssor_checked_read)==0
assert !e(sample) if code==""
quietly xhdfe y x1 x2 c.x3##i.cohort x4, `full'
assert e(ssor_checked_read)==0
quietly replace y=.
capture noisily xhdfe `x', `full'
local rc=_rc
assert `rc'==2000
display "CONTRACT_PASS"

* A mirrored integer design has exactly orthogonal residuals in its original coordinates.
version 18
clear all
set more off
args package python
if "`package'"=="" local package : environment QA_PACKAGE
if "`python'"=="" local python : environment QRGPU_PYTHON
if "`package'"!="" adopath ++ "`package'"
if "`python'"!="" python set exec "`python'"
set obs 10000
generate long pair=mod(_n-1,5000)+1
generate byte side=cond(_n<=5000,1,-1)
generate double x1=16000000+mod(73*pair+17+floor(pair/257),257)-128
generate double x2=16000000+mod(137*pair+31+floor(pair/149),149)-74
generate double noise=side*(mod(661*pair+floor(pair/79),4001)-2000)
generate double y=-778*x1-822*x2+669+noise
generate double u2=noise^2
generate long order=_n
quietly summarize u2, meanonly
scalar exact_rss=r(sum)
foreach ordering in original reverse {
    if "`ordering'"=="reverse" gsort -order
    quietly xhdfe y x1 x2, noabsorb gpubackend(cpu)
    assert abs(_b[_cons]-669)<=669e-9
    matrix V0=e(V)
    quietly xhdfeupload y x1 x2
    assert r(active)==1 & r(gpu_ready)==1
    quietly xhdfe y x1 x2, noabsorb
    assert "`e(upload_route)'"=="resident" & e(gpu_used)==1 & "`e(gpu_status)'"=="used"
    assert abs(_b[x1]+778)<=778e-9 & abs(_b[x2]+822)<=822e-9 & abs(_b[_cons]-669)<=669e-9
    assert abs(e(rss)-exact_rss)<=1e-9*exact_rss
    mata: scale=sqrt(diagonal(st_matrix("V0"))*diagonal(st_matrix("V0"))')
    mata: st_numscalar("full_V_error", max(abs(st_matrix("e(V)")-st_matrix("V0")):/scale))
    assert full_V_error<=1e-8
    quietly replace y=y+2*x1
    quietly xhdfe y x1 x2, noabsorb
    assert "`e(upload_route)'"=="conventional" & abs(_b[x1]+776)<=776e-9
    quietly xhdfe y x1 x2, noabsorb rgpu nosample
    assert abs(_b[x1]+778)<=778e-9 & abs(_b[_cons]-669)<=669e-9 & e(gpu_used)==1
    quietly count if e(sample)
    assert r(N)==0
    quietly replace y=y-2*x1
    quietly xhdfeupload y x1 x2
    assert r(gpu_ready)==1
    xhdfeupload, clear
}
display "XHDFE_RESIDENT_STATA_UPLOAD_PASS"

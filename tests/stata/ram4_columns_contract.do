* Linux x86-64, GCC 11.5 native AVX-512. Run in a fresh Stata/MP session.
* Pass the absolute path to this build's Stata package as the first argument.
version 18
clear all
set more off
set linesize 255
set processors 16
args pkg
adopath ++ "`pkg'"
global XHDFE_OPTSETTINGS ""
foreach file in xhdfe.ado xhdfeupload.ado _xhdfe_optsettings.ado xhdfe.plugin {
    quietly findfile `file'
    assert "`r(fn)'"=="`pkg'/`file'"
}
set seed 30122026
quietly set obs 524288
generate long worker = floor((_n-1)/8)
generate int year = mod(_n-1,8)
generate long firm = floor(16384*runiform())
generate long dispersed = floor(16384*runiform())
forvalues j=1/14 {
    generate double x`j'=rnormal()
}
generate double y = x1*.4 - x2*.3 + x4*.7 + mod(worker,7) + mod(firm,11) + year + (1+abs(x1))*rnormal()

local cols y x1-x14 worker firm year dispersed
local fe absorb(worker firm year)
local cov hc_columns(on) cluster_columns(on)
local ram rcpu numthreads(24) optsettings(rcpu_subsets(on) `cov')
local base gpubackend(cpu) numthreads(24) absorptioncachemode(off)
local prep ram `fe' project(y x1-x14) numthreads(24)
local m1 "y x1-x12, vce(cluster dispersed)"
local m2 "y x2-x13, vce(robust)"
local m3 "x14 x3-x11 y, vce(cluster dispersed)"
local m4 "y x1-x4, vce(cluster dispersed)"
local m5 "y x1-x14, vce(robust)"
local m6 "y x1-x12, vce(cluster worker)"
local m7 "y x1-x12, vce(cluster dispersed)"

* All columns are prepared in one call. There is no regression before the subset.
xhdfeupload `cols', `prep'
assert r(prepared)==1 & r(project_certified)==1 & r(projection_cols)==15
assert "`e(cmd)'"==""
local generation=r(generation)
forvalues i=1/7 {
    quietly xhdfe `m`i'' `fe' `ram'
    local hc = strpos(" `e(opt_setting_outcomes)' "," hc_columns=used ")>0
    local cl = strpos(" `e(opt_setting_outcomes)' "," cluster_columns=used ")>0
    di "COMBINED `i' `e(rcpu_reason)' " e(iterations) " `e(opt_setting_outcomes)'"
    assert e(rcpu_prepared_hit)==1 & e(iterations)==0 & e(rcpu_origin_certified)==1
    assert e(threads_used)==24 & e(gpu_used)==0 & e(converged)==1 & e(precision_certified)==1
    assert `cl'==inlist(`i',1,3,7) & `hc'==inlist(`i',2,5)
    assert e(rcpu_borrowed)==(`i'==5)
    assert e(sample) & e(N)==_N
    mata: resident=strofreal((st_matrix("e(b)"),vec(st_matrix("e(V)"))'),"%21x")
    mata: order`i'=resident
    quietly xhdfe `m`i'' `fe' rcpu numthreads(24) optsettings(rcpu_subsets(on))
    assert e(rcpu_prepared_hit)==1 & e(iterations)==0
    assert !strpos(" `e(opt_setting_outcomes)' "," hc_columns=used ")
    assert !strpos(" `e(opt_setting_outcomes)' "," cluster_columns=used ")
    mata: assert(all(resident:==strofreal((st_matrix("e(b)"),vec(st_matrix("e(V)"))'),"%21x")))
    if `i'==1 mata: first=resident
    if `i'==7 mata: assert(all(first:==resident))
    matrix B=e(b)
    matrix V=e(V)
    quietly xhdfe `m`i'' `fe' `base'
    assert e(converged)==1 & e(precision_certified)==1 & e(sample)
    assert !strpos(" `e(opt_setting_outcomes)' "," hc_columns=used ")
    assert !strpos(" `e(opt_setting_outcomes)' "," cluster_columns=used ")
    mata: se=sqrt(diagonal(st_matrix("e(V)")))
    mata: db=max(abs(st_matrix("B")-st_matrix("e(b)")):/rowmax((abs(st_matrix("e(b)"))',J(cols(st_matrix("B")),1,1)))')
    mata: dv=max(abs(st_matrix("V")-st_matrix("e(V)")):/(se*se'))
    mata: ds=max(abs(sqrt(diagonal(st_matrix("V"))):/se:-1))
    mata: assert(!hasmissing((db,ds,dv)) & db<=1e-9 & ds<=1e-7 & dv<=1e-8)
    mata: printf("REFERENCE %18.12g %18.12g %18.12g\n",db,ds,dv)
}
* A changed sample must be solved afresh without evicting the prepared block.
quietly xhdfe y x1-x12 in 1/300000, `fe' vce(cluster dispersed) `ram'
assert e(rcpu_prepared_hit)==0 & e(iterations)>0
assert e(sample)==(_n<=300000)
quietly xhdfe `m1' `fe' `ram'
assert e(rcpu_prepared_hit)==1 & e(iterations)==0
mata: assert(all(first:==strofreal((st_matrix("e(b)"),vec(st_matrix("e(V)"))'),"%21x")))
quietly xhdfeupload, ram status
assert r(generation)==`generation' & r(prepared)==1
* Neither solver controls nor the ordinary exact-model cache are exempt.
quietly xhdfe `m1' `fe' `ram' maxiter(3500)
assert !e(rcpu_prepared_hit) & e(iterations)>0
quietly xhdfe `m1' `fe' `ram'
assert e(rcpu_prepared_hit)==1 & e(iterations)==0
quietly xhdfeupload `cols', `prep' optsettings(`cov')
* Options present during capture must not leak into a later call.
forvalues i=1/7 {
    foreach setting in off on {
        quietly xhdfe `m`i'' `fe' rcpu numthreads(24) ///
            optsettings(rcpu_subsets(on) hc_columns(`setting') cluster_columns(`setting'))
        assert e(rcpu_prepared_hit)==1 & e(iterations)==0 & e(sample)
        assert (strpos(" `e(opt_setting_outcomes)' "," cluster_columns=used ")>0)==("`setting'"=="on" & inlist(`i',1,3,7))
        assert (strpos(" `e(opt_setting_outcomes)' "," hc_columns=used ")>0)==("`setting'"=="on" & inlist(`i',2,5))
        mata: assert(all(order`i':==strofreal((st_matrix("e(b)"),vec(st_matrix("e(V)"))'),"%21x")))
        di "CROSSED `i' `setting' `e(opt_setting_outcomes)'"
    }
}
quietly xhdfe `m1' `fe' rcpu numthreads(24) optsettings(rcpu_subsets(on) cluster_columns(off))
assert e(rcpu_prepared_hit)==1 & e(iterations)==0
assert !strpos(" `e(opt_setting_outcomes)' "," cluster_columns=used ")
mata: assert(all(first:==strofreal((st_matrix("e(b)"),vec(st_matrix("e(V)"))'),"%21x")))
quietly xhdfeupload `cols', ram
quietly xhdfe `m1' `fe' rcpu numthreads(24) optsettings(rcpu_projection(on) cluster_columns(on))
assert !e(rcpu_projection_hit)
quietly xhdfe `m1' `fe' rcpu numthreads(24) optsettings(rcpu_projection(on) cluster_columns(on))
assert e(rcpu_projection_hit)==1 & e(iterations)==0
quietly xhdfe `m1' `fe' rcpu numthreads(24) optsettings(rcpu_projection(on) cluster_columns(off))
assert !e(rcpu_projection_hit) & e(iterations)>0
quietly xhdfeupload, ram clear
assert r(active)==0
di "RAM4_COLUMNS_PASS"

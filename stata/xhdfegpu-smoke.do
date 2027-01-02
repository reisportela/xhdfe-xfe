* Validation in a fresh session before the installer changes either alias.
version 16.0
set more off
args mode
if "`mode'" == "resident" {
    local interpreter : env XHDFEGPU_PYTHON
    assert "`interpreter'" != ""
    local stage "`c(pwd)'"
    adopath ++ "`stage'"
    python set exec "`interpreter'"
    if c(MP) set processors `=min(4, c(processors_max))'
    set seed 44310
    quietly set obs 65536
    quietly gen long worker = floor((_n-1)/8)
    quietly gen int firm = floor(128*runiform())
    quietly gen byte year = mod(_n,8)
    quietly gen double x = rnormal()
    quietly gen double z = rnormal()
    quietly gen double y = x + z + worker/8192 + firm/16 + year + rnormal()
    quietly replace y = . in 1
    local design absorb(worker firm year) vce(cluster worker)
    quietly xhdfe y x z, `design' gpubackend(cpu) numthreads(2) absorptioncachemode(off)
    assert e(converged)==1 & e(precision_certified)==1 & e(threads_used)==2
    matrix b0 = e(b)
    matrix V0 = e(V)
    quietly gen byte selected = e(sample)
    quietly xhdfeupload y x z worker firm year, vram absorb(worker firm year) project(y x z) ///
        optsettings(parallel_read(on) rgpu_project_once(on))
    assert r(gpu_ready)==1 & r(prepared)==1 & r(project_certified)==1 & "`r(upload_reader)'"=="native"
    local readers = r(capture_threads)
    forvalues i=1/2 {
        quietly xhdfe y x z, `design' rgpu gpubackend(cuda) ///
            optsettings(parallel_read(on) rgpu_project_once(on) rgpu_projection_cache(on))
        assert e(gpu_used)==1 & "`e(gpu_backend)'"=="cuda" & "`e(gpu_status)'"=="used"
        assert e(converged)==1 & e(precision_certified)==1 & e(rgpu_prepared_hit)==1 & e(iterations)==0
        assert "`e(rgpu_sample_binding)'"=="native-fp64-v2" & e(rgpu_sample_compare_readers)==`readers'
        assert e(sample)==selected & mreldif(e(b),b0)<1e-9
        mata: v=st_matrix("V0"); se=sqrt(diagonal(v)); assert(max(abs(st_matrix("e(V)")-v):/(se*se'))<1e-8)
        tempname shift
    }
    quietly xhdfeupload, vram clear
    display "XHDFEGPU_RESIDENT_VALIDATED"
    exit
}
local stage : env XHDFEGPU_STAGE
local target : env XHDFEGPU_CPU
local arch : env XHDFEGPU_SM
local source_version : env XHDFEGPU_VERSION
local threads : env XHDFEGPU_THREADS
local with_xfepout : env XHDFEGPU_XFE
adopath ++ `"`stage'"'

program define _xhdfegpu_smoke_info
    args role target arch source_version
    `role', _xhdfegpu_buildinfo
    assert "`xhdfe_buildinfo_protocol'" == "1" & "`xhdfe_buildinfo_role'" == "`role'"
    assert "`xhdfe_buildinfo_cpu'" == "`target'" & "`xhdfe_buildinfo_sms'" == "`arch'"
    assert "`xhdfe_buildinfo_cuda'" == "1" & "`xhdfe_buildinfo_openmp'" == "1"
    assert "`xhdfe_buildinfo_version'" == "`source_version'"
end

* Full three-way crossing with orthogonal regressor and error contrasts in each cell.
set obs 240000
generate long blockid = floor((_n - 1)/8)
generate long w = floor(blockid/300) + 1
generate int f = mod(floor(blockid/5), 60) + 1
generate byte t = mod(blockid, 5) + 1
generate byte phase = mod(_n - 1, 8)
generate double x1 = 2*mod(phase, 2) - 1 + mod(w, 11)/16 + mod(f, 3)/8
generate double x2 = 2*mod(floor(phase/2), 2) - 1 + t/32 - mod(f, 5)/16
generate double eps = (2*mod(floor(phase/4), 2) - 1)/8
generate double y = 1.5*x1 - .375*x2 + mod(w, 101)/32 + mod(f, 31)/16 - t/4 + eps

tempname b_cpu v_cpu v_discrepancy
foreach backend in cpu cuda {
    local gpu = ("`backend'" == "cuda")
    local reduced_cuda = cond(`gpu', "on", "off")
    quietly xhdfe y x1 x2, absorb(w f t) vce(robust) numthreads(`threads') ///
        gpubackend(`backend') tolerance(1e-8) tolerancemode(reghdfe-comparable) ///
        absorptioncachemode(off) reducedpcg(on) reducedpcgcuda(`reduced_cuda')
    assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "`stage'/xhdfe.plugin"
    assert e(N) == 240000 & e(converged) == 1 & e(precision_certified) == 1
    assert e(threads_used) == `threads'
    assert e(gpu_used) == `gpu' & "`e(gpu_backend)'" == "`backend'"
    if (`gpu') assert "`e(gpu_status)'" == "used"
    assert abs(_b[x1] - 1.5) < 1e-8 & abs(_b[x2] + .375) < 1e-8
    if (!`gpu') {
        matrix `b_cpu' = e(b)
        matrix `v_cpu' = e(V)
        _xhdfegpu_smoke_info xhdfe `target' `arch' `source_version'
    }
    else {
        assert mreldif(e(b), `b_cpu') < 1e-9
        mata: vb = st_matrix("`v_cpu'"); st_numscalar("`v_discrepancy'", max(abs(st_matrix("e(V)")-vb):/sqrt(diagonal(vb)*diagonal(vb)')))
        assert scalar(`v_discrepancy') < 1e-7
    }
    display "xhdfe `backend': Stata fit, `threads' OpenMP worker(s)"

    if (`with_xfepout') {
        quietly xfepout y x1 x2, absorb(w f t) generate(po_) ///
            numthreads(`threads') gpubackend(`backend') tolerance(1e-8)
        assert "$XFEPOUT_PLUGIN_PATH_INTERNAL" == "`stage'/xfepout.plugin"
        assert e(N) == 240000 & e(converged) == 1 & e(threads_used) == `threads'
        assert e(gpu_used) == `gpu' & "`e(gpu_backend)'" == "`backend'"
        if (`gpu') assert "`e(gpu_status)'" == "used"
        if (!`gpu') _xhdfegpu_smoke_info xfepout `target' `arch' `source_version'
        assert abs(po_x1 - (2*mod(phase, 2) - 1)) < 1e-7
        assert abs(po_x2 - (2*mod(floor(phase/2), 2) - 1)) < 1e-7
        assert abs(po_y - (1.5*po_x1 - .375*po_x2 + eps)) < 1e-7
        quietly regress po_y po_x1 po_x2, noconstant
        assert abs(_b[po_x1] - 1.5) < 1e-8 & abs(_b[po_x2] + .375) < 1e-8
        drop po_y po_x1 po_x2
        display "xfepout `backend': Stata partial-out, `threads' OpenMP worker(s)"
    }
}
display "XHDFEGPU_VALIDATED"

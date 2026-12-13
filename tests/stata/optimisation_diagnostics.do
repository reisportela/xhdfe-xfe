* Run in an isolated Stata session on synthetic data. The optional argument
* selects cpu, decline, cuda, resident, split or device. The decline arm uses the existing
* XHDFE_TEST_REDUCED_PCG_DECLINE=certificate fault injection.
version 16
clear all
set more off
args mode expect_device
if ("`mode'" == "") local mode cpu
local adodir : environment XHDFE_STATA_ADOPATH
adopath ++ `"`adodir'"'
local trace : environment XHDFE_REDUCED_PCG_TRACE
assert inlist("`trace'", "", "0")

if (inlist("`mode'", "split", "device")) {
    * The split/device fixture from the existing execution-diagnostics qualification.
    set seed 20261210
    set obs 19200
    generate long worker = floor((_n-1)/12)
    generate byte visit = mod(_n-1,12)
    generate byte year = mod(visit+worker,12)
    generate int firm = mod(worker + (1+floor(worker/96))*(visit>=6),96)
    generate double x1 = rnormal()
    generate double x2 = rnormal()
    generate double x3 = rnormal()
    generate double x4 = rnormal()
    generate double y = x1-.5*x2+.75*x3+.25*x4+sin(worker)+cos(firm)+year/10+rnormal()
    local options absorb(worker firm year) numthreads(1) tolerancemode(reghdfe-comparable) ///
        reducedpcg(on) reducedpcgjoint(off) abscachemode(off)
    if ("`mode'" == "split") {
        quietly xhdfe y x1-x4, `options' gpubackend(cpu) reducedpcgsplit(on)
        matrix D = e(opt_diagnostics)
        assert D[rownumb(D,"reduced_pcg_split"),6] == 1
        assert D[rownumb(D,"reduced_pcg_split"),7] > 0
        matrix b_split = e(b)
        quietly regress y x1-x4 i.worker i.firm i.year
        assert abs(b_split[1,"x1"]-_b[x1]) < 1e-8
    }
    else {
        if ("`expect_device'" == "") local expect_device 1
        quietly xhdfe y x1-x4, `options' gpubackend(cuda) ///
            reducedpcgcuda(on) reducedpcgdevice(on) tilednormal(on)
        assert e(gpu_used) == 1
        matrix D = e(opt_diagnostics)
        assert D[rownumb(D,"reduced_pcg_device"),6] == `expect_device'
        if (!`expect_device') {
            assert D[rownumb(D,"reduced_pcg_device"),4] == 1
            assert D[rownumb(D,"reduced_pcg_device"),5] == 1
            assert D[rownumb(D,"reduced_pcg_device"),9] == 7
        }
        assert D[rownumb(D,"tiled_normal"),6] == 1
        matrix b_device = e(b)
        matrix V_device = e(V)
        quietly xhdfe y x1-x4, `options' gpubackend(cuda) ///
            reducedpcgcuda(on) reducedpcgdevice(off) tilednormal(off)
        assert mreldif(b_device,e(b)) < 1e-8 & mreldif(V_device,e(V)) < 1e-8
    }
    display "OPTIMISATION_DIAGNOSTICS_PASS `mode'"
    exit
}

set seed 20261114
set obs 12000
generate long worker = 1 + floor((_n-1)/6)
generate int year = 2000 + mod(_n-1,6)
generate double u = runiform()
generate long home = 1 + floor(150*runiform())
quietly replace home = home[_n-1] if mod(_n-1,6) != 0
generate long firm = cond(u < .2, 1 + floor(150*runiform()), home)
generate double x1 = rnormal()
generate double x2 = rnormal() + mod(firm,7)/10
generate double z1 = rnormal()
generate double z2 = rnormal()
generate double d1 = .6*z1 + .3*z2 + .2*x1 + firm/150 + rnormal()
generate double y = .5*x1 - .25*x2 + .3*d1 + worker/2000 + firm/150 + (year-2000)/6 + rnormal()
generate double wt = 1 + mod(_n,5)

if ("`mode'" == "decline") {
    quietly xhdfe y x1 x2, absorb(worker firm year) reducedpcg(on) numthreads(1) gpubackend(cpu)
    matrix D = e(opt_diagnostics)
    local row = rownumb(D,"reduced_pcg")
    assert D[`row',3] == 1 & D[`row',4] == 1 & D[`row',5] == 1 & D[`row',6] == 0
    assert D[`row',8] == 5 & D[`row',9] == 1
    assert strpos("`e(opt_diagnostic_detail)'", "reduced_pcg=forced") > 0
    matrix b_recovered = e(b)
    matrix V_recovered = e(V)
    quietly xhdfe y x1 x2, absorb(worker firm year) reducedpcg(off) numthreads(1) gpubackend(cpu)
    assert mreldif(b_recovered,e(b)) == 0 & mreldif(V_recovered,e(V)) == 0
    display "OPTIMISATION_DIAGNOSTICS_PASS decline"
    exit
}

if ("`mode'" == "resident") {
    quietly xhdfeupload y x1 x2 worker
    quietly xhdfe y x1 x2, absorb(worker) rgpu optsettings(mlsmr_ac_seed(23) reduced_pcg_joint_cuda(on))
    assert e(opt_diag_version) == 2 & e(gpu_used) == 1 & e(reduced_pcg_joint_cpu_used) == 0
    assert "`e(opt_diagnostic_scope)'" == "resident"
    assert strpos("`e(opt_setting_outcomes)'", "mlsmr_ac_seed=not_read") > 0
    matrix D = e(opt_diagnostics)
    assert D[rownumb(D,"resident_route"),2] == 1 & D[rownumb(D,"resident_route"),6] == 1
    assert D[rownumb(D,"reduced_pcg_split"),3] == 0
    assert D[93,1] == 1 & D[93,3] == 0 & D[93,4] == 0 & D[93,6] == 0
    assert strpos("`e(opt_setting_outcomes)'", "reduced_pcg_joint_cuda=ineligible/resident_scope") > 0
    assert D[rownumb(D,"resident_geometry_cache"),6] == 0
    matrix b_resident = e(b)
    matrix V_resident = e(V)
    quietly xhdfe y x1 x2, absorb(worker) gpubackend(cuda) optsettings(gpu_backend(cpu))
    matrix D = e(opt_diagnostics)
    assert D[rownumb(D,"resident_route"),2] == 4 & D[rownumb(D,"resident_route"),6] == 1
    assert D[rownumb(D,"resident_geometry_cache"),6] == 1
    assert D[rownumb(D,"gpu_backend"),2] == 1 & D[rownumb(D,"gpu_backend"),6] == 1
    assert strpos("`e(opt_setting_outcomes)'", "gpu_backend=overridden") > 0
    assert mreldif(b_resident,e(b)) < 1e-8 & mreldif(V_resident,e(V)) < 1e-8
    quietly xhdfe y x1 x2, absorb(worker) gpubackend(cpu) numthreads(1)
    matrix D = e(opt_diagnostics)
    assert D[rownumb(D,"resident_route"),3] == 0 & D[rownumb(D,"resident_route"),4] == 0
    assert D[rownumb(D,"resident_route"),9] == 2
    assert mreldif(b_resident,e(b)) < 1e-8 & mreldif(V_resident,e(V)) < 1e-8
    xhdfeupload, clear
    display "OPTIMISATION_DIAGNOSTICS_PASS resident"
    exit
}

if ("`mode'" == "cuda") {
    quietly xhdfe y x1 x2, absorb(worker) gpubackend(cuda) ///
        reducedpcgdevice(on) tilednormal(on) numthreads(1) optsettings(reduced_pcg_joint_cuda(on))
    assert e(opt_diag_version) == 2 & e(gpu_used) == 1 & "`e(gpu_backend)'" == "cuda"
    matrix D = e(opt_diagnostics)
    assert D[rownumb(D,"gpu_backend"),6] == 1
    assert D[rownumb(D,"reduced_pcg_device"),1] == 1 & D[rownumb(D,"reduced_pcg_device"),6] == 0
    assert D[93,1] == 1 & D[93,3] == 0 & D[93,4] == 0 & e(reduced_pcg_joint_cpu_used) == 0
    matrix b_cuda = e(b)
    matrix V_cuda = e(V)
    quietly xhdfe y x1 x2, absorb(worker) gpubackend(cuda) tilednormal(off) numthreads(1)
    assert mreldif(b_cuda,e(b)) < 1e-10 & mreldif(V_cuda,e(V)) < 1e-10
    quietly xhdfe y x1 x2 [aw=wt], absorb(worker firm) gpubackend(cuda) ///
        weightedcpuroute(on) numthreads(1) optsettings(reduced_pcg_joint_cuda(on))
    matrix D = e(opt_diagnostics)
    assert D[rownumb(D,"weighted_cpu_route"),6] == 1 & e(gpu_used) == 0
    assert D[rownumb(D,"gpu_backend"),9] == 3
    assert D[93,3] == 0 & D[93,4] == 0 & e(reduced_pcg_joint_cpu_used) == 0
    matrix b_weighted = e(b)
    quietly regress y x1 x2 i.worker i.firm [aw=wt]
    assert abs(b_weighted[1,"x1"]-_b[x1]) < 1e-8
    display "OPTIMISATION_DIAGNOSTICS_PASS cuda"
    exit
}

quietly xhdfe y x1 x2, absorb(worker firm year) gpubackend(cpu) numthreads(1) ///
    reducedpcg(on) reducedpcgfine(2) reducedpcgjoint(off) ///
    optsettings(reduced_pcg(off) mlsmr_ac_seed(23))
assert e(opt_diag_version) == 2 & e(converged) == 1
matrix D = e(opt_diagnostics)
assert rownumb(D,"reduced_pcg_joint_cuda") == 93
assert D[93,1] == 0 & D[93,8] == 2 & e(reduced_pcg_joint_cpu_used) == 0
local tier = rownumb(D,"reduced_pcg")
local joint = rownumb(D,"reduced_pcg_joint")
assert D[`tier',1] == 1 & D[`tier',2] == 1 & D[`tier',3] == 1 & D[`tier',6] == 1
assert strpos("`e(opt_setting_outcomes)'", "reduced_pcg=overridden") > 0
assert strpos("`e(opt_setting_outcomes)'", "mlsmr_ac_seed=not_read") > 0
assert D[`joint',1] == 0 & D[`joint',4] == 0 & D[`joint',8] == 2
matrix b_cpu = e(b)
matrix V_cpu = e(V)
matrix D_stored = D
local used_stored "`e(opt_used)'"
local outcomes_stored "`e(opt_outcomes)'"
estimates store opt_fit

global XHDFE_REDUCED_PCG 0
global XHDFE_OPTSETTINGS "reduced_pcg_joint_cuda(on)"
quietly xhdfe y x1 x2, absorb(worker firm year) gpubackend(cpu) numt(1)
matrix D = e(opt_diagnostics)
assert D[`tier',1] == 0 & D[`tier',2] == 2 & D[`tier',4] == 0 & D[`tier',8] == 2
assert D[rownumb(D,"threads"),2] == 1
assert D[93,1] == 1 & D[93,2] == 2 & D[93,3] == 0 & e(reduced_pcg_joint_cpu_used) == 0
assert D[93,4] == 0 & D[93,8] == 3
assert strpos("`e(opt_setting_outcomes)'", "reduced_pcg_joint_cuda=ineligible/tier_scope") > 0
assert mreldif(b_cpu,e(b)) < 1e-8 & mreldif(V_cpu,e(V)) < 1e-8
quietly xhdfe y x1 x2, absorb(worker firm year) gpubackend(cpu) numthreads(1) ///
    optsettings(reduced_pcg(on) reduced_pcg_joint_cuda(off))
matrix D = e(opt_diagnostics)
assert D[`tier',2] == 1 & D[`tier',6] == 1
assert D[93,1] == 0 & D[93,2] == 1 & D[93,8] == 2 & e(reduced_pcg_joint_cpu_used) == 0
macro drop XHDFE_OPTSETTINGS
macro drop XHDFE_REDUCED_PCG
quietly xhdfe y x1 x2, noabsorb gpubackend(cpu) numthreads(1)
matrix D = e(opt_diagnostics)
assert D[`tier',1] == 1 & D[`tier',3] == 0 & D[`tier',4] == 0 & D[`tier',6] == 0
assert D[`tier',2] == 0 & "`e(opt_settings_mode)'" == "stata"
quietly xhdfe y x1 x2, noabsorb gpubackend(cpu) nosample optsettings(compatibility(environment)) ///
    technique(map) prec(diagonal) parallel(2) readpretouch(on) numthreads(1)
matrix D = e(opt_diagnostics)
assert D[`tier',1] == 0 & D[`tier',2] == 3 & "`e(opt_settings_mode)'" == "environment"
assert D[rownumb(D,"compatibility"),8] == 9
assert D[rownumb(D,"read_pretouch"),1] == 1 & D[rownumb(D,"read_pretouch"),6] == 0
assert D[rownumb(D,"omit_sample_marker"),6] == 1
quietly estimates restore opt_fit
quietly xhdfe
matrix D = e(opt_diagnostics)
mata: assert(all(st_matrix("D") :== st_matrix("D_stored")))
assert "`e(opt_used)'" == "`used_stored'" & "`e(opt_outcomes)'" == "`outcomes_stored'"
assert strpos("`used_stored'","reduced_pcg") > 0
assert e(sample)
quietly regress y x1 x2 i.worker i.firm i.year
assert abs(b_cpu[1,"x1"]-_b[x1]) < 1e-8 & abs(b_cpu[1,"x2"]-_b[x2]) < 1e-8

tempfile projection
local cache_session : copy global XHDFE_OPTSETTINGS
local cache_ambient : environment XHDFE_REDUCED_PCG
_xhdfe_optsettings "reduced_pcg(on) reduced_pcg_joint_cuda(on)"
local cache_settings : copy local rt_requested
assert "`rt_mode'" == "stata" & strpos("`rt_origins'", "reduced_pcg=1") > 0
quietly xhdfe y x1 x2, absorb(worker firm year) gpubackend(cpu) numthreads(1) ///
    absorptioncache("`projection'") absorptioncachemode(auto) ///
    optsettings(reduced_pcg(on) reduced_pcg_joint_cuda(on))
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"absorption_cache"),7] == 2
assert "`e(opt_settings_mode)'" == "stata" & strpos("`e(opt_setting_origins)'", "reduced_pcg=1") > 0
* The tier is on in this control, so CPU selection is the hybrid gate.
assert D[93,1] == 1 & D[93,2] == 1 & D[93,3] == 0 & D[93,4] == 0 & e(reduced_pcg_joint_cpu_used) == 0
assert strpos("`e(opt_setting_outcomes)'", "reduced_pcg_joint_cuda=ineligible/backend") > 0
matrix cache_b_write = e(b)
matrix cache_V_write = e(V)
quietly xhdfe y x1 x2, absorb(worker firm year) gpubackend(cpu) numthreads(1) ///
    absorptioncache("`projection'") absorptioncachemode(read) ///
    optsettings(reduced_pcg(off) reduced_pcg_joint_cuda(on))
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"absorption_cache"),6] == 0
assert strpos("`e(opt_diagnostic_detail)'", "absorption_cache=signature_mismatch") > 0
global XHDFE_OPTSETTINGS `"`cache_session' reduced_pcg(on) reduced_pcg_joint_cuda(on)"'
_xhdfe_optsettings
local cache_ambient_read : environment XHDFE_REDUCED_PCG
assert "`cache_ambient_read'" == "`cache_ambient'" & "`rt_mode'" == "stata"
assert `"`rt_requested'"' == `"`cache_settings'"' & strpos("`rt_origins'", "reduced_pcg=2") > 0
assert strpos("`rt_origins'", "reduced_pcg_joint_cuda=2") > 0
quietly xhdfe y x1 x2, absorb(worker firm year) gpubackend(cpu) numthreads(1) ///
    absorptioncache("`projection'") absorptioncachemode(read)
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"absorption_cache"),6] == 1
assert D[`tier',6] == -1 & D[`tier',8] == 6
assert D[93,1] == 1 & D[93,2] == 2 & D[93,4] == 0 & e(reduced_pcg_joint_cpu_used) == 0
assert strpos("`e(opt_setting_origins)'", "reduced_pcg=2") > 0
mata: cache_b = st_matrix("cache_b_write")
mata: cache_V = st_matrix("cache_V_write")
mata: st_numscalar("pair_db", max(abs(st_matrix("e(b)") - cache_b) :/ rowmax((J(cols(cache_b),1,1),abs(cache_b')))'))
mata: st_numscalar("pair_dv", max(abs(st_matrix("e(V)") - cache_V) :/ sqrt(diagonal(cache_V)*diagonal(cache_V)')))
assert pair_db <= 1e-9 & pair_dv <= 1e-8
xhdfe, resetoptsettings
quietly xhdfe y x1 x2, absorb(worker firm) gpubackend(cpu) numthreads(1) absorptioncachemode(off)
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"absorption_cache"),6] == 0

quietly xhdfe y x1 x2, absorb(worker firm, savefe) gpubackend(cpu) numthreads(1) ferecoverym(map)
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"fe_recovery"),2] == 1 & D[rownumb(D,"fe_recovery"),6] == 1
assert D[rownumb(D,"fe_recovery"),7] == 0
quietly xhdfe y x1 x2, absorb(worker firm year##c.z1) gpubackend(cpu) numthreads(1) slopesolver(off)
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"slope_solver"),2] == 1 & D[rownumb(D,"slope_solver"),8] == 2
quietly xhdfe y x1 x2, absorb(worker firm year##c.z1) gpubackend(cpu) numthreads(1) slopesolver(auto)
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"slope_solver"),3] == 1
if ("`e(slope_solver_status)'" == "not_triggered") {
    assert D[rownumb(D,"slope_solver"),4] == 0 & D[rownumb(D,"slope_solver"),6] == 0
}

quietly xhdfe y x1 x2 d1, noabsorb endogenous(d1) instruments(z1 z2) ffirst gpubackend(cpu)
matrix first = e(first)
matrix b_iv = e(b)
matrix D_iv = e(opt_diagnostics)
assert e(opt_diag_version) == 2 & e(sample)
quietly estat firststage
assert mreldif(first,r(first)) == 0
mata: assert(all(st_matrix("D_iv") :== st_matrix("e(opt_diagnostics)")))
quietly ivregress 2sls y x1 x2 (d1 = z1 z2)
assert abs(b_iv[1,"d1"]-_b[d1]) < 1e-8

quietly xhdfe y x1 x2, noabsorb gpubackend(cpu) numthreads(1) quietdisplay(off)
matrix reference_table = r(table)
local ref_s "`s(level)' `s(k)' `s(result)'"
quietly xhdfe y x1 x2, noabsorb gpubackend(cpu) numthreads(1) quietdisplay(on)
matrix candidate_table = r(table)
local fit_s "`s(level)' `s(k)' `s(result)'"
assert mreldif(reference_table,candidate_table) == 0 & "`ref_s'" == "`fit_s'"
capture xhdfe y x1, noabsorb reducedpcg(invalid)
assert _rc == 198 & "`e(cmd)'" == ""
capture confirm matrix e(opt_diagnostics)
assert _rc != 0

clear
set seed 811
set obs 1000
generate long grp = ceil(_n/2)
generate int person = 1 + mod(grp + 3*mod(_n,2),40)
bysort grp: generate double x = rnormal() if _n == 1
quietly by grp: replace x = x[1]
by grp: generate double y = .8*x + rnormal() if _n == 1
quietly by grp: replace y = y[1]
quietly xhdfe y x, absorb(person) group(grp) individual(person) aggregation(sum) ///
    gpubackend(cpu) numthreads(1)
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"group_individual_direct"),6] == 1 & e(converged) == 1
display "OPTIMISATION_DIAGNOSTICS_PASS cpu"

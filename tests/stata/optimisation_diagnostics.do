* Run in an isolated Stata session on synthetic data. The optional argument
* selects cpu, decline, decline_sparse, decline_sparse_cuda, retry, joint_retry, cuda, resident, split, runs or
* device. The decline arms use the existing XHDFE_TEST_REDUCED_PCG_DECLINE=certificate fault injection, and
* joint_retry XHDFE_TEST_REDUCED_PCG_JOINT=force,memory_after_build.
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
        * 15dec2026: the split served the search products, so no row names the full operator (6) as what ran in its
        * place. Before this correction the row of the runs did.
        local r = rownumb(D,"reduced_pcg_runs")
        assert strpos(" `e(opt_diagnostic_detail)' ", " reduced_pcg_runs=joint ") > 0
        assert D[`r',1] == 1 & D[`r',6] == 0 & D[`r',8] == 3 & D[`r',9] == 0
        matrix b_split = e(b)
        quietly regress y x1-x4 i.worker i.firm i.year
        assert abs(b_split[1,"x1"]-_b[x1]) < 1e-8
        * The same with the joint factor allowed: its rows, when its probe closed without a factor.
        local options : subinstr local options "reducedpcgjoint(off)" "reducedpcgjoint(on)"
        quietly xhdfe y x1-x4, `options' gpubackend(cpu) reducedpcgsplit(on)
        matrix D = e(opt_diagnostics)
        local split_used = D[rownumb(D,"reduced_pcg_split"),6] == 1
        display "SPLIT_WITH_JOINT split_used=`split_used' joint_used=" D[rownumb(D,"reduced_pcg_joint"),6] ///
            " joint_fallback=" D[rownumb(D,"reduced_pcg_joint"),9] " runs_fallback=" D[`r',9]
        assert D[`r',9] == cond(`split_used', 0, 6)
        if (`split_used') {
            foreach row in reduced_pcg_joint joint_probe_team joint_pattern_team joint_values_team {
                assert D[rownumb(D,"`row'"),9] != 6
            }
        }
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
        * 29dec2026: with no setting an eligible fit chooses both (source 4). With three regressors the controller is not
        * eligible, and nothing is attempted.
        quietly xhdfe y x1-x4, `options' gpubackend(cuda)
        matrix D = e(opt_diagnostics)
        local r = rownumb(D,"reduced_pcg_device")
        assert D[`r',2] == 4 & D[`r',6] == `expect_device'
        assert D[rownumb(D,"tiled_normal"),1] == 1 & D[rownumb(D,"tiled_normal"),2] == 4 & D[rownumb(D,"tiled_normal"),6] == 1
        assert mreldif(b_device,e(b)) == 0 & mreldif(V_device,e(V)) == 0
        quietly xhdfe y x1-x3, `options' gpubackend(cuda)
        matrix D = e(opt_diagnostics)
        assert D[`r',1] == 0 & D[`r',2] == 4 & D[`r',3] == 0 & D[`r',4] == 0 & D[`r',5] == 0 & D[`r',6] == 0
        assert D[`r',8] == 3 & D[`r',9] == 7 & "`e(performance_alerts)'" == ""
    }
    display "OPTIMISATION_DIAGNOSTICS_PASS `mode'"
    exit
}

if ("`mode'" == "runs") {
    * reducedpcgruns() (15dec2026) on the periodic grid of tests/reduced_pcg_runs_unit.cpp: 128 x 24 firms, 256
    * months and two workers per initial firm, each at two firms; the joint factor's probe closes with "budget".
    * They are on by default. The launcher sets XHDFE_REDUCED_PCG_RUNS=0 in the environment, which changes nothing:
    * only the command, optsettings() and the Stata global switch them off.
    local ambient : environment XHDFE_REDUCED_PCG_RUNS
    assert "`ambient'" == "0"
    set seed 20261215
    set obs 6144
    generate long worker = _n - 1
    generate byte j = mod(worker,2)
    generate int f0 = floor(worker/2)
    generate int f1 = cond(j == 1, floor(f0/24), mod(floor(f0/24)+1,128))*24 + ///
        cond(j == 0, mod(f0,24), mod(mod(f0,24)+1,24))
    expand 256
    bysort worker: generate int month = _n - 1
    generate int firm = cond(month < 128, f0, f1)
    generate double x1 = cond(mod(mod(firm,24)+month,2) == 0, 1, -1) + ///
        cond(j == 0, cond(firm < 1536, 1, -1)*cond(month < 128, 1, -1), 0)
    forvalues k = 2/8 {
        generate double x`k' = rnormal()
    }
    generate double y = .5*x1 - .3*x2 + .2*x3 + rnormal()
    generate double wt = 1 + mod(_n,5)
    sort worker month
    local options vce(cluster worker) numthreads(4) gpubackend(cpu)
    local model y x1-x5, absorb(worker firm month) `options'

    * Off by each route; the source tells them apart.
    global XHDFE_REDUCED_PCG_RUNS 0
    foreach request in "" "optsettings(reduced_pcg_runs(off))" "reducedpcgruns(off)" {
        quietly xhdfe `model' `request'
        matrix D = e(opt_diagnostics)
        local r = rownumb(D,"reduced_pcg_runs")
        assert `r' == 94 & D[`r',1] == 0 & D[`r',2] == cond("`request'" == "", 2, 1) & D[`r',4] == 0
        assert D[`r',6] == 0 & D[`r',8] == 2
        if ("`request'" == "") {
            matrix b_off = e(b)
            matrix V_off = e(V)
        }
        assert mreldif(b_off,e(b)) == 0 & mreldif(V_off,e(V)) == 0
    }
    * On by default, whatever the environment holds, and by each route.
    macro drop XHDFE_REDUCED_PCG_RUNS
    foreach request in "" "optsettings(compatibility(environment))" "optsettings(reduced_pcg_runs(on))" ///
        "reducedpcgruns(on)" {
        quietly xhdfe `model' `request'
        matrix D = e(opt_diagnostics)
        assert D[`r',1] == 1 & D[`r',2] == (strpos("`request'", "runs") > 0) & D[`r',3] == 1 & D[`r',4] == 1
        assert D[`r',5] == 0 & D[`r',6] == 1 & D[`r',7] > 0 & D[`r',8] == 0
        assert strpos(" `e(opt_used)' ", " reduced_pcg_runs ") > 0
        if ("`request'" == "") {
            matrix b_runs = e(b)
            matrix V_runs = e(V)
        }
        assert mreldif(b_runs,e(b)) == 0 & mreldif(V_runs,e(V)) == 0
        if (strpos("`request'", "settings(reduced")) assert "`e(opt_setting_outcomes)'" == "reduced_pcg_runs=used"
    }
    mata: V_off = st_matrix("V_off")
    mata: assert(max(abs(st_matrix("b_runs") - st_matrix("b_off"))) <= 1e-9)
    mata: assert(max(abs(st_matrix("V_runs") - V_off) :/ sqrt(diagonal(V_off)*diagonal(V_off)')) <= 1e-8)
    foreach bad in "reducedpcgruns(invalid)" "optsettings(reduced_pcg_runs(invalid))" {
        capture xhdfe `model' `bad'
        assert _rc == 198 & "`e(cmd)'" == ""
    }

    * Since 23dec2026 the tier serves saved effects too: the runs act, with the bits of the fit without them.
    quietly xhdfe y x1-x5, absorb(worker firm month, savefe) `options'
    matrix D = e(opt_diagnostics)
    assert D[`r',1] == 1 & D[`r',4] == 1 & D[`r',6] == 1 & D[`r',7] > 0 & D[`r',8] == 0
    assert mreldif(b_runs,e(b)) == 0 & mreldif(V_runs,e(V)) == 0
    drop __hdfe*

    * Where the runs cannot act the row says why, and the fit is the one with them off.
    quietly keep if worker < 600
    tempfile cache
    foreach case in "fe_count|y x1-x5, absorb(worker firm)" "columns|y x1-x8, absorb(worker firm month)" ///
        "split|y x1-x5, absorb(worker firm month) reducedpcgsplit(on)" ///
        "joint|y x1-x5, absorb(worker firm month) reducedpcgjoint(off)" ///
        "weights|y x1-x5 [aw=wt], absorb(worker firm month)" ///
        "tier_off|y x1-x5, absorb(worker firm month) reducedpcg(off)" ///
        "absorption_cache|y x1-x5, absorb(worker firm month) absorptioncache(`cache')" {
        gettoken why command : case, parse("|")
        gettoken bar command : command, parse("|")
        quietly xhdfe `command' `options'
        matrix D = e(opt_diagnostics)
        assert D[`r',1] == 1 & D[`r',3] == 0 & D[`r',4] == 0 & D[`r',6] == 0 & D[`r',8] == 3
        assert strpos(" `e(opt_diagnostic_detail)' ", " reduced_pcg_runs=`why' ") > 0
        assert strpos(" `e(opt_outcomes)' ", " reduced_pcg_runs=0/0/3/") > 0
        * 256 months are outside the split's range: asked for, it does not act, and the full operator ran.
        if ("`why'" == "split") assert D[rownumb(D,"reduced_pcg_split"),6] == 0 & ///
            D[`r',9] == cond(D[rownumb(D,"reduced_pcg"),6] == 1, 6, 0)
        matrix b_case = e(b)
        matrix V_case = e(V)
        quietly xhdfe `command' `options' reducedpcgruns(off)
        assert mreldif(b_case,e(b)) == 0 & mreldif(V_case,e(V)) == 0
    }
    display "OPTIMISATION_DIAGNOSTICS_PASS runs"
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

if (inlist("`mode'", "decline_sparse", "decline_sparse_cuda")) {
    * Package E (E5, 15dec2026): a tier attempt that takes the sparse-rank index for its codes
    * (tier_codes: ids spread over more than 2n values in all three effects, and within the
    * index's budget of 12 bytes per 64 values against 8 bytes per row) and then
    * declines at the certificate (the runner sets XHDFE_TEST_REDUCED_PCG_DECLINE=certificate)
    * leaves nothing of its own in the record: against the same fit without the tier, the
    * sparse_rank row has the tier's attempts once more, as many more rejections (one per
    * acceptance withdrawn), and the same use and effective value; the estimates are the
    * chain's. Before package E the declined attempt's acceptances stayed.
    * Volta 2 (Astra's round 14): at four threads the chain takes the index too, so the use
    * is 1 with or without the withdrawal; at one thread (CPU leg) the chain's indexers run in
    * series and the tier's codes still take the index, so the withdrawal itself must restore
    * the use (0) and the effective value.
    clear
    set seed 20261215
    set obs 49152
    generate long worker = 401 * floor((_n-1)/24) + 11
    generate long firm = 6007 * floor(83*runiform()) + 5
    generate long year = 100003 * floor(13*runiform()) + 1
    generate double x1 = rnormal()
    generate double x2 = rnormal() + mod(firm,7)/10
    generate double y = .5*x1 - .25*x2 + sin(worker) + cos(firm) + mod(year,13)/10 + rnormal()
    if ("`mode'" == "decline_sparse") {
        local tier "reducedpcg(on) gpubackend(cpu)"
        local notier "reducedpcg(off) gpubackend(cpu)"
    }
    else {
        local tier "gpubackend(cuda) reducedpcgcuda(on)"
        local notier "gpubackend(cuda) reducedpcgcuda(off)"
    }
    local teams 4
    if ("`mode'" == "decline_sparse") local teams 4 1
    foreach nt of local teams {
        local common absorb(worker firm year) vce(cluster worker) numthreads(`nt') abscachemode(off)
        quietly xhdfe y x1 x2, `common' `tier'
        matrix A = e(opt_diagnostics)
        matrix b_tier = e(b)
        matrix V_tier = e(V)
        local r = rownumb(A,"reduced_pcg`=cond("`mode'" == "decline_sparse", "", "_cuda")'")
        assert A[`r',4] == 1 & A[`r',5] == 1 & A[`r',6] == 0 & A[`r',8] == 5
        assert strpos("`e(opt_diagnostic_detail)'", "=forced") > 0
        if ("`mode'" == "decline_sparse_cuda") assert e(gpu_used) == 1
        quietly xhdfe y x1 x2, `common' `notier'
        matrix B = e(opt_diagnostics)
        if ("`mode'" == "decline_sparse") {
            assert mreldif(b_tier,e(b)) == 0 & mreldif(V_tier,e(V)) == 0
        }
        else {
            assert e(gpu_used) == 1
            assert mreldif(b_tier,e(b)) <= 1e-9 & mreldif(V_tier,e(V)) <= 1e-8
        }
        local s = rownumb(A,"sparse_rank")
        local t = A[`s',4] - B[`s',4]
        display "DECLINE_SPARSE `mode' threads=`nt' tier_attempts=`t' rejected_with=" A[`s',5] ///
            " rejected_without=" B[`s',5] " used_with=" A[`s',6] " used_without=" B[`s',6] ///
            " effective_with=" A[`s',7] " effective_without=" B[`s',7]
        * The positive control: the tier took the index for its codes (one acceptance per effect).
        assert `t' >= 1
        assert A[`s',5] - B[`s',5] == `t'
        assert A[`s',6] == B[`s',6]
        assert A[`s',7] == B[`s',7] | (missing(A[`s',7]) & missing(B[`s',7]))
        * One thread: the chain leaves the index unused, so its use is 0 only through the withdrawal.
        if (`nt' == 1) assert B[`s',6] == 0 & A[`s',6] == 0
    }
    display "OPTIMISATION_DIAGNOSTICS_PASS `mode'"
    exit
}

if ("`mode'" == "retry") {
    * Package G (G2, 15dec2026): the CPU primary absorption that the cold MLSMR retry replaces (Astra's pair of round
    * 15: 64 x 64 x 4, every gate opened). The gate's Jacobi-PCG probe gave the primary projection, so krylov_probe
    * is used without the retry and leaves the record, one rejection, when the retry is published (before package G it
    * stayed). The retry that fails is proved on the C++ log (tests/optimisation_retry_log_contract.py).
    clear
    set seed 20261215
    set obs 16384
    generate int a = mod(_n-1,64)
    generate int b = mod(floor((_n-1)/64),64)
    generate byte c = floor((_n-1)/4096)
    generate double x1 = rnormal()
    generate double x2 = rnormal() + .1*b
    generate double y = x1 - .5*x2 + sin(a) + cos(b) + c + rnormal()
    foreach retry in off on {
        quietly xhdfe y x1 x2, absorb(a b c) numthreads(1) gpubackend(cpu) reducedpcg(off) abscachemode(off) ///
            optsettings(auto_mlsmr_default_max_fes(1) schwarz_nmin(1) schwarz_mswitch(0) gate_krylov(on) ///
            auto_routing_retry(`retry'))
        matrix D = e(opt_diagnostics)
        local k = rownumb(D,"krylov_probe")
        local r = rownumb(D,"auto_retry")
        display "RETRY `retry' krylov_probe attempts=" D[`k',4] " rejected=" D[`k',5] " used=" D[`k',6] ///
            " effective=" D[`k',7] " fallback=" D[`k',9] " auto_retry used=" D[`r',6] " method=" e(absorption_method_used)
        assert D[`k',4] == 1
        if ("`retry'" == "off") assert D[`k',5] == 0 & D[`k',6] == 1 & D[`r',6] == 0
        else {
            assert D[`r',6] == 1 & D[`k',5] == 1 & D[`k',6] == 0 & missing(D[`k',7]) & D[`k',9] == 9
            assert strpos("`e(opt_diagnostic_detail)'", "krylov_probe=auto_retry") > 0
        }
    }
    display "OPTIMISATION_DIAGNOSTICS_PASS retry"
    exit
}

if ("`mode'" == "joint_retry") {
    * Package G (G3, 15dec2026): the CPU tier's attempt with the joint factor, discarded after the factor exists (the
    * runner sets XHDFE_TEST_REDUCED_PCG_JOINT=force,memory_after_build) and repeated without it. The tier's codes
    * take the sparse index (the design of decline_sparse, with ten regressors): against the fit without the factor,
    * the same bits, the same use and effective value of sparse_rank, the discarded attempt's attempts once more and
    * as many more rejections, one per acceptance withdrawn (before package G those acceptances stayed).
    clear
    set seed 20261215
    set obs 49152
    generate long worker = 401 * floor((_n-1)/24) + 11
    generate long firm = 6007 * floor(83*runiform()) + 5
    generate long year = 100003 * floor(13*runiform()) + 1
    generate double y = sin(worker) + cos(firm) + mod(year,13)/10 + rnormal()
    forvalues j = 1/10 {
        generate double x`j' = rnormal() + mod(`j',3)*mod(firm,7)/10
        quietly replace y = y + cond(mod(`j',2), .5, -.25)*x`j'
    }
    foreach nt in 4 1 {
        local common absorb(worker firm year) vce(cluster worker) numthreads(`nt') gpubackend(cpu) ///
            abscachemode(off) reducedpcg(on)
        quietly xhdfe y x1-x10, `common' reducedpcgjoint(on)
        matrix A = e(opt_diagnostics)
        matrix b_joint = e(b)
        matrix V_joint = e(V)
        local detail "`e(opt_diagnostic_detail)'"
        quietly xhdfe y x1-x10, `common' reducedpcgjoint(off)
        matrix B = e(opt_diagnostics)
        assert mreldif(b_joint,e(b)) == 0 & mreldif(V_joint,e(V)) == 0
        local j = rownumb(A,"reduced_pcg_joint")
        local s = rownumb(A,"sparse_rank")
        local t = A[`s',4] - B[`s',4]
        display "JOINT_RETRY threads=`nt' attempt_took=`t' rejected_with=" A[`s',5] " rejected_without=" B[`s',5] ///
            " used_with=" A[`s',6] " used_without=" B[`s',6] " joint rejected=" A[`j',5] " used=" A[`j',6]
        assert A[rownumb(A,"reduced_pcg"),6] == 1 & A[`j',4] == 1 & A[`j',5] == 1 & A[`j',6] == 0
        assert strpos("`detail'", "reduced_pcg_joint=memory") > 0
        assert `t' >= 1
        assert A[`s',5] - B[`s',5] == `t'
        assert A[`s',6] == 1 & B[`s',6] == 1 & A[`s',7] == B[`s',7]
        assert strpos("`detail'", "sparse_rank=memory") > 0
    }
    display "OPTIMISATION_DIAGNOSTICS_PASS joint_retry"
    exit
}

if ("`mode'" == "resident") {
    quietly xhdfeupload y x1 x2 worker
    quietly xhdfe y x1 x2, absorb(worker) rgpu optsettings(mlsmr_ac_seed(23) reduced_pcg_joint_cuda(on))
    assert e(opt_diag_version) == 3 & e(gpu_used) == 1 & e(reduced_pcg_joint_cpu_used) == 0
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
    assert e(opt_diag_version) == 3 & e(gpu_used) == 1 & "`e(gpu_backend)'" == "cuda"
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
assert e(opt_diag_version) == 3 & e(converged) == 1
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
assert e(opt_diag_version) == 3 & e(sample)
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

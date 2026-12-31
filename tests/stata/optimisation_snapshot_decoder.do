* Exercise the Mata publication stage with a synthetic SPI payload and resident state.
version 18
clear all
set more off
quietly set obs 1
local package : environment XHDFE_STATA_ADOPATH
quietly run "`package'/xhdfe.ado"
quietly run "`package'/_xhdfe_optsettings.ado"
quietly run "`package'/xhdfe_rgpu.ado"
quietly run "`package'/xhdfe_estat.ado"

mata:
void snapshot_decoder_payload(| real scalar schema)
{
    string rowvector names, payload
    real colvector split
    if (args() == 0) schema = 1
    names = _xhdfe_optimisation_rows()
    // Schema 2 appended the CUDA joint row to the 85 of schema 1, and schema 3 the runs row.
    names = names[1..(84 + schema)]
    payload = names :+ " 1 0 1 1 0 1 1 0 0 none"
    split = selectindex(names' :== "reduced_pcg_split")
    payload[split[1]] = "reduced_pcg_split 1 0 -1 0 0 -1 . 6 11 cached_provenance"
    if (schema >= 2) payload[86] = "reduced_pcg_joint_cuda 1 1 1 2 1 1 9 5 4 accepted_continuation"
    if (schema == 3) payload[87] = "reduced_pcg_runs 1 1 1 1 0 1 157 0 0 none"
    st_local("xhdfe_opt_data", invtokens((strofreal(schema), strofreal(length(names)), payload)))
}

void snapshot_decoder_expect(string scalar matrix_name, string scalar rowname, real rowvector expected)
{
    string matrix stripes
    real colvector found
    real matrix values
    stripes = st_matrixrowstripe(matrix_name)
    found = selectindex(stripes[.,2] :== rowname)
    assert(length(found) == 1)
    values = st_matrix(matrix_name)
    assert(all(values[found[1], .] :== expected))
}
end

mata: snapshot_decoder_payload()
local xhdfe_opt_tuning "1 2 max_iter 100 0 REDUCED_PCG_JOINT_PATTERN_PARALLEL 1 3"
local xhdfe_opt_globals "reduced_pcg"
local xhdfe_opt_argline "numthreads maxiter"
local xhdfe_opt_eligible 1
local xhdfe_opt_quiet 1
local runner _xhdfe_estimate
local force_sort 0
local explicit_rgpu 0
local upload_active 0
mata: assert(length(st_numscalar("e(rgpu)")) == 0)
mata: _xhdfe_optimisation_snapshot("D", "T", 0)
assert rowsof(D) == 92 & colsof(D) == 9
assert "`xhdfe_opt_diag_schema'" == "1" & "`xhdfe_opt_joint_cpu_used'" == "0"
mata: snapshot_decoder_expect("D", "quiet_display", (1,0,1,1,0,1,1,0,0))
assert strpos("`xhdfe_opt_detail'","quiet_display=none") > 0
mata: snapshot_decoder_expect("D", "sort_preserve", (0,0,1,0,0,0,0,0,0))
mata: snapshot_decoder_expect("D", "compatibility", (0,0,0,0,0,0,.,2,0))
mata: snapshot_decoder_expect("D", "resident_route", (0,0,-1,0,0,0,0,2,0))
mata: snapshot_decoder_expect("D", "omit_sample_marker", (0,0,1,0,0,0,0,2,0))
mata: snapshot_decoder_expect("D", "threads", (1,1,1,1,0,1,1,0,0))
mata: snapshot_decoder_expect("D", "reduced_pcg", (1,2,1,1,0,1,1,0,0))
assert strpos("`xhdfe_opt_outcomes'","reduced_pcg_split=-1/-1/6/11") > 0
mata: assert(!any(tokens(st_local("xhdfe_opt_used")) :== "reduced_pcg_split"))
mata: assert(any(tokens(st_local("xhdfe_opt_used")) :== "threads"))
mata: snapshot_decoder_expect("T", "max_iter", (100,1))
mata: snapshot_decoder_expect("T", substr("REDUCED_PCG_JOINT_PATTERN_PARALLEL",1,32), (1,3))
assert strpos("`xhdfe_opt_tuning_keys'","=XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL") > 0

* An extended payload must keep every value and name in the legacy prefix.
matrix D_v1 = D
local rt_origins "reduced_pcg_joint_cuda=1"
local xhdfe_opt_config_outcomes "reduced_pcg_joint_cuda=consulted"
mata: snapshot_decoder_payload(2)
mata: _xhdfe_optimisation_snapshot("D", "T", 0)
assert rowsof(D) == 93 & colsof(D) == 9 & rownumb(D,"reduced_pcg_joint_cuda") == 93
assert "`xhdfe_opt_diag_schema'" == "2" & "`xhdfe_opt_joint_cpu_used'" == "1"
assert "`xhdfe_opt_setting_outcomes'" == "reduced_pcg_joint_cuda=used"
assert strpos("`xhdfe_opt_outcomes'","reduced_pcg_joint_cuda=1/1/5/4") > 0
assert strpos("`xhdfe_opt_used'","reduced_pcg_joint_cuda") > 0
mata: snapshot_decoder_expect("D", "reduced_pcg_joint_cuda", (1,1,1,2,1,1,9,5,4))
mata:
    extended = st_matrix("D")
    stripes = st_matrixrowstripe("D")
    assert(all(extended[1..92,.] :== st_matrix("D_v1")))
    assert(all(stripes[1..92,.] :== st_matrixrowstripe("D_v1")))
end
matrix D_v2 = D
local rt_origins "reduced_pcg_runs=1"
local xhdfe_opt_config_outcomes "reduced_pcg_runs=consulted"
mata: snapshot_decoder_payload(3)
mata: _xhdfe_optimisation_snapshot("D", "T", 0)
assert rowsof(D) == 94 & colsof(D) == 9 & rownumb(D,"reduced_pcg_runs") == 94
assert "`xhdfe_opt_diag_schema'" == "3" & "`xhdfe_opt_joint_cpu_used'" == "1"
assert "`xhdfe_opt_setting_outcomes'" == "reduced_pcg_runs=used"
assert strpos("`xhdfe_opt_outcomes'","reduced_pcg_runs=1/1/0/0") > 0
mata: snapshot_decoder_expect("D", "reduced_pcg_runs", (1,1,1,1,0,1,157,0,0))
mata:
    extended = st_matrix("D")
    stripes = st_matrixrowstripe("D")
    assert(all(extended[1..93,.] :== st_matrix("D_v2")))
    assert(all(stripes[1..93,.] :== st_matrixrowstripe("D_v2")))
end
local rt_origins
local xhdfe_opt_config_outcomes
mata: snapshot_decoder_payload()

local xhdfe_opt_quiet_request off
local xhdfe_opt_eligible 0
local xhdfe_opt_quiet 0
local force_sort 1
local force_sort_source 3
local runner _xhdfe_estimate_sortpreserve
local xhdfe_opt_compat "technique(map)"
local xhdfe_opt_nosample nosample
mata: _xhdfe_optimisation_snapshot("D", "T", 0)
mata: snapshot_decoder_expect("D", "quiet_display", (0,1,0,0,0,0,0,2,1))
assert strpos("`xhdfe_opt_detail'","quiet_display=off") > 0
mata: snapshot_decoder_expect("D", "sort_preserve", (1,3,1,1,0,1,1,0,0))
mata: snapshot_decoder_expect("D", "compatibility", (1,1,0,0,0,0,.,9,0))
mata: snapshot_decoder_expect("D", "omit_sample_marker", (1,1,1,1,0,1,1,0,0))
assert strpos("`xhdfe_opt_detail'","sort_preserve=forced") > 0

local xhdfe_opt_quiet_request on
local xhdfe_opt_eligible 1
local upload_active 1
local rgpu_fallback weights
local force_sort 0
local force_sort_source 0
mata: _xhdfe_optimisation_snapshot("D", "T", 0)
mata: snapshot_decoder_expect("D", "quiet_display", (1,1,1,1,1,0,0,5,1))
assert strpos("`xhdfe_opt_detail'","quiet_display=display_domain") > 0
mata: snapshot_decoder_expect("D", "sort_preserve", (0,0,1,1,0,1,1,0,0))
mata: snapshot_decoder_expect("D", "resident_route", (1,4,0,0,0,0,0,3,2))
assert strpos("`xhdfe_opt_detail'","resident_route=weights") > 0

local xhdfe_opt_eligible 0
mata: _xhdfe_optimisation_snapshot("D", "T", 0)
mata: snapshot_decoder_expect("D", "quiet_display", (1,1,0,0,0,0,0,3,1))
assert strpos("`xhdfe_opt_detail'","quiet_display=display_scope") > 0

local xhdfe_opt_data "1 85"
capture mata: _xhdfe_optimisation_snapshot("D", "T", 0)
assert _rc == 498

program define snapshot_decoder_resident, eclass
    args method configured hit readers bytes
    ereturn post
    ereturn local rgpu_absorption_method "`method'"
    ereturn scalar rgpu = 1
    ereturn scalar rgpu_geometry_configured = `configured'
    ereturn scalar rgpu_geometry_cache_hit = `hit'
    ereturn scalar rgpu_sample_compare_readers = `readers'
    ereturn scalar rgpu_sample_compare_limit = 512
    ereturn scalar rgpu_sample_store_bytes = `bytes'
    ereturn scalar rgpu_tolerance = 1e-8
    ereturn scalar rgpu_max_iter = 100
end

* A scalar from an earlier result does not override the conventional branch.
snapshot_decoder_resident rgpu-identity 1 1 8 200
assert e(rgpu) == 1
mata: snapshot_decoder_payload()
mata: _xhdfe_optimisation_snapshot("D", "T", 0)
mata: snapshot_decoder_expect("D", "resident_route", (1,4,0,0,0,0,0,3,2))

local xhdfe_opt_data
local explicit_rgpu 1
local upload_active 0
local rgpu_fallback
local rgpu_backend_source 1
local rgpu_optline "tolerance maxiter"
local rt_origins "reduced_pcg_joint_cuda=2"
local rt_reduced_pcg_joint_cuda 1
local rt_src_reduced_pcg_joint_cuda 2
snapshot_decoder_resident rgpu-group-projection 1 0 1 200
mata: _xhdfe_optimisation_snapshot("D", "T", 1)
assert rowsof(D) == 94 & colsof(D) == 9 & rownumb(D,"reduced_pcg_joint_cuda") == 93
assert "`xhdfe_opt_diag_schema'" == "3" & "`xhdfe_opt_joint_cpu_used'" == "0"
mata: snapshot_decoder_expect("D", "reduced_pcg_joint_cuda", (1,2,0,0,0,0,.,3,0))
mata: snapshot_decoder_expect("D", "reduced_pcg_runs", (.,.,0,0,0,0,.,3,0))
assert "`xhdfe_opt_setting_outcomes'" == "reduced_pcg_joint_cuda=ineligible/resident_scope"
mata: snapshot_decoder_expect("D", "absorption_method", (.,4,1,1,0,1,1,0,0))
mata: snapshot_decoder_expect("D", "resident_geometry_cache", (1,4,1,1,1,0,0,5,10))
mata: snapshot_decoder_expect("D", "resident_sample_read", (512,4,1,1,0,0,1,4,12))
assert strpos("`xhdfe_opt_detail'","resident_sample_read=serial") > 0
mata: snapshot_decoder_expect("D", "resident_route", (1,1,1,1,0,1,1,0,0))
mata: snapshot_decoder_expect("T", "tolerance", (1e-8,1))
mata: snapshot_decoder_expect("T", "max_iter", (100,1))

local explicit_rgpu 0
local upload_active 1
local rgpu_backend_source 4
local rgpu_optline
snapshot_decoder_resident rgpu-identity 1 1 8 200
mata: _xhdfe_optimisation_snapshot("D", "T", 1)
mata: snapshot_decoder_expect("D", "absorption_method", (.,4,1,1,0,1,0,0,0))
mata: snapshot_decoder_expect("D", "resident_geometry_cache", (1,4,1,1,0,1,1,0,0))
mata: snapshot_decoder_expect("D", "resident_sample_read", (512,4,1,1,0,1,8,0,0))
mata: snapshot_decoder_expect("D", "resident_route", (1,4,1,1,0,1,1,0,0))
assert strpos("`xhdfe_opt_outcomes'","resident_route=1/1/0/0") > 0
mata: assert(any(tokens(st_local("xhdfe_opt_used")) :== "resident_route"))

snapshot_decoder_resident rgpu-schur-pcg 0 0 0 0
mata: _xhdfe_optimisation_snapshot("D", "T", 1)
mata: snapshot_decoder_expect("D", "absorption_method", (.,4,1,1,0,1,2,0,0))
mata: snapshot_decoder_expect("D", "resident_geometry_cache", (0,4,0,0,0,0,0,2,0))
mata: snapshot_decoder_expect("D", "resident_sample_read", (512,4,0,0,0,0,0,4,0))
mata: snapshot_decoder_expect("D", "omit_sample_marker", (1,1,1,1,0,1,1,0,0))
assert strpos("`xhdfe_opt_detail'","resident_sample_read=sample_not_compared") > 0

* One configured key has no reader on the resident path. The native outcomes
* local is absent there, even when the session supplied settings.
local rt_origins "auto_team_registry_dir=2 gpu_backend=1"
local xhdfe_opt_config_outcomes
_xhdfe_rgpu_backend 1 cuda cpu 1
mata: _xhdfe_optimisation_snapshot("D", "T", 1)
mata: snapshot_decoder_expect("D", "gpu_backend", (1,1,1,1,0,1,1,0,0))
assert "`xhdfe_opt_setting_outcomes'" == "auto_team_registry_dir=not_read gpu_backend=overridden"
_xhdfe_rgpu_backend 1 "" cuda 2
local rt_origins "auto_team_registry_dir=2 gpu_backend=2"
mata: _xhdfe_optimisation_snapshot("D", "T", 1)
mata: snapshot_decoder_expect("D", "gpu_backend", (1,2,1,1,0,1,1,0,0))
assert "`xhdfe_opt_setting_outcomes'" == "auto_team_registry_dir=not_read gpu_backend=used"
local rt_origins "mlsmr_ac_seed=1 auto_team_registry_dir=2"
local xhdfe_opt_config_outcomes "auto_team_registry_dir=consulted"
mata: snapshot_decoder_payload()
mata: _xhdfe_optimisation_snapshot("D", "T", 0)
assert "`xhdfe_opt_setting_outcomes'" == "mlsmr_ac_seed=not_read auto_team_registry_dir=consulted"

* Exercise the actual resident dispatch, stopping before Python or the solver.
program define _xhdfe_rgpu_load
    exit 459
end
generate double y = 0
generate double x = 0
generate double z = 0
generate byte touse = 1
capture xhdfe y x, rgpu noabsorb optsettings(gpu_backend(cpu))
assert _rc == 198
assert "`e(cmd)'" == "" & "`e(opt_setting_outcomes)'" == ""
capture _xhdfe_rgpu_fit :xhdfeupload: y x, noabsorb optsettings(gpu_backend(cpu))
assert _rc == 0
assert "`rgpu_fallback'" == "backend-request"
capture _xhdfe_rgpu_fit :xhdfeupload: y x, noabsorb gpubackend(cuda) optsettings(gpu_backend(cpu))
assert _rc == 459
program drop xhdfe_rgpu
program define xhdfe_rgpu, eclass
    exit 459
end

* Reconstruct the IV snapshot from the same material that would have been
* seen at estimation time. An environment value of zero was a valid alias.
local rt_mode environment
local rt_keys reduced_pcg reduced_pcg_apply_fine
local rt_payload
local runtime_key REDUCED_PCG_APPLY_FINE
local runtime_value 0
mata: _xhdfe_runtime_import()
local runtime_key ABSORPTION_CACHE
local runtime_value "/synthetic/unused cache"
mata: _xhdfe_runtime_import()
mata: _xhdfe_runtime_views()
local source_snapshot : copy local rt_firststage
assert "`rt_src_reduced_pcg_apply_fine'" == "3" & "`rt_reduced_pcg_apply_fine'" == "0"
assert strpos(`"`source_snapshot'"', "absorption_cache") == 0
global XHDFE_OPTSETTINGS "gpu_backend(cuda) reduced_pcg(off)"
global XHDFE_REDUCED_PCG "0"
_xhdfe_optsettings `"`source_snapshot'"' firststage
assert "`rt_mode'" == "environment" & "`rt_reduced_pcg_apply_fine'" == "1"
assert "`rt_origins'" == "reduced_pcg_apply_fine=3" & "`rt_reduced_pcg'" == ""
assert "`rt_gpu_backend'" == ""

* The fit-only hybrid request is typed, keeps its origin and cannot derive
* from the process environment or propagate to an auxiliary IV estimation.
_xhdfe_optsettings "reduced_pcg_joint_cuda(on) compatibility(environment)"
assert "`rt_reduced_pcg_joint_cuda'" == "1" & strpos("`rt_origins'","reduced_pcg_joint_cuda=1") > 0
assert strpos(`"`rt_firststage'"', "reduced_pcg_joint_cuda(") == 0
local fit_settings "compatibility(environment)"
mata: _xhdfe_runtime_prepare()
mata: assert(!any(tokens(st_local("rt_environment_keys")) :== "REDUCED_PCG_JOINT_CUDA"))
* Nor can the request of the runs, which the auxiliary IV estimations keep.
mata: assert(!any(tokens(st_local("rt_environment_keys")) :== "REDUCED_PCG_RUNS"))
_xhdfe_optsettings "reduced_pcg_runs(on) compatibility(environment)"
assert "`rt_reduced_pcg_runs'" == "1" & "`rt_src_reduced_pcg_runs'" == "1"
assert strpos(`"`rt_firststage'"', "reduced_pcg_runs(") > 0
capture _xhdfe_optsettings "reduced_pcg_joint_cuda(invalid)"
assert _rc == 198
capture _xhdfe_optsettings "reduced_pcg_runs(invalid)"
assert _rc == 198

* A synthetic eclass stub stands in for the two auxiliary regressions. Use
* the actual xhdfe/estat dispatch and require the IV result to be restored.
program define snapshot_iv_result, eclass
    args snapshot
    tempname b V
    tempvar smpl
    matrix `b' = (42)
    matrix `V' = (1)
    matrix colnames `b' = x
    matrix colnames `V' = x
    matrix rownames `V' = x
    quietly generate byte `smpl' = touse
    ereturn post `b' `V', esample(`smpl')
    ereturn local cmd xhdfe
    ereturn local endogenous y
    ereturn local exogenous x
    ereturn local instruments z
    ereturn local firststage_options "gpubackend(cpu)"
    ereturn local opt_firststage_settings `"`snapshot'"'
    ereturn local opt_diagnostic_scope conventional
    ereturn local opt_setting_outcomes "witness=consulted"
    ereturn local vce unadjusted
end

program drop _xhdfe_estimate
program define _xhdfe_estimate, eclass
    local snapshot = (strpos(strtrim(`"`0'"'), ":xhdfe_firststage:") == 1)
    if (`snapshot') gettoken prefix 0 : 0
    syntax varlist [if], GPUBACKEND(string) [OPTSETTINGS(string asis)]
    assert "`gpubackend'" == "cpu"
    if (`snapshot') {
        _xhdfe_optsettings `"`optsettings'"' firststage
        if ("`rt_mode'" == "environment") {
            assert "`rt_origins'" == "reduced_pcg_apply_fine=3" & "`rt_reduced_pcg_apply_fine'" == "1"
        }
        else {
            assert inlist("`rt_origins'", "", "sortpreserve=1")
        }
        assert "`rt_reduced_pcg'" == "" & "$XHDFE_REDUCED_PCG" == "0"
    }
    else {
        assert `"`optsettings'"' == ""
    }
    matrix snapshot_firststage[1,1] = snapshot_firststage[1,1] + 1
    matrix snapshot_firststage[1,2] = snapshot_firststage[1,2] + `snapshot'
    marksample smpl, novarlist
    tempname b V
    matrix `b' = (1)
    matrix `V' = (1)
    matrix colnames `b' = x
    matrix colnames `V' = x
    matrix rownames `V' = x
    ereturn post `b' `V', esample(`smpl')
    ereturn local cmd xhdfe
    ereturn scalar gpu_used = 0
    ereturn scalar rss = cond(strpos(" `varlist' ", " z "), 1, 2)
    mata: snapshot_decoder_payload()
    c_local xhdfe_opt_data "`xhdfe_opt_data'"
    c_local xhdfe_opt_tuning "1 1 max_iter 100 0"
    c_local xhdfe_opt_eligible 0
    c_local xhdfe_opt_quiet 0
end

program drop xhdfe_display
program define xhdfe_display, rclass
    version 16
end

matrix snapshot_firststage = (0, 0)
global XHDFE_UPLOAD_ACTIVE "1"
snapshot_iv_result `"`source_snapshot'"'
program define snapshot_firststage_marker, eclass
    ereturn local _firststage_sample touse
    xhdfe_estat firststage
    ereturn local _firststage_sample ""
end
snapshot_firststage_marker
assert snapshot_firststage[1,1] == 2 & snapshot_firststage[1,2] == 2
matrix snapshot_firststage_r = r(first)
assert snapshot_firststage_r[1,1] == .5 & _b[x] == 42
assert "`e(opt_setting_outcomes)'" == "witness=consulted" & e(sample) == touse
estimates store snapshot_iv
snapshot_iv_result
estimates restore snapshot_iv
xhdfe_estat firststage, first
assert snapshot_firststage[1,1] == 4 & snapshot_firststage[1,2] == 4
assert _b[x] == 42 & `"`e(opt_firststage_settings)'"' == `"`source_snapshot'"'
assert "`e(opt_setting_outcomes)'" == "witness=consulted"
quietly xhdfe :xhdfe_firststage: y x, gpubackend(cpu) optsettings(snapshot(stata))
assert "`e(opt_settings_mode)'" == "stata" & "`e(opt_setting_origins)'" == ""
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"sort_preserve"),6] == 0
quietly xhdfe :xhdfe_firststage: y x, gpubackend(cpu) optsettings(snapshot(stata) sortpreserve("1|1"))
matrix D = e(opt_diagnostics)
assert D[rownumb(D,"sort_preserve"),6] == 1
assert "`e(opt_setting_outcomes)'" == "sortpreserve=used"
assert snapshot_firststage[1,1] == 6 & snapshot_firststage[1,2] == 6
assert "$XHDFE_UPLOAD_ACTIVE" == "1"
global XHDFE_UPLOAD_ACTIVE ""
snapshot_iv_result
assert `"`e(opt_firststage_settings)'"' == ""
xhdfe_estat firststage, first
assert snapshot_firststage[1,1] == 8 & snapshot_firststage[1,2] == 6
assert _b[x] == 42 & e(sample) == touse
display "OPTIMISATION_DIAGNOSTICS_PASS decoder"

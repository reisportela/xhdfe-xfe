* Run through route_settings_wave5.py. No observation or estimate leaves memory.
version 16.0
clear all
set more off
set linesize 255
args package device
assert inlist("`device'", "cpu", "cuda")
adopath ++ "`package'"
quietly findfile xhdfe.ado
assert "`r(fn)'" == "`package'/xhdfe.ado"
quietly run "`package'/_xhdfe_optsettings.ado"
global XHDFE_OPTSETTINGS ""

* Exercise the import list and the replay filter without setting process variables.
local keys reduced_pcg_full_diagonal reduced_pcg_rhs_groups certificate_compact singleton_rank
local fit_settings "compatibility(environment)"
local session_settings ""
mata: _xhdfe_runtime_prepare()
mata: assert(any(tokens(st_local("rt_environment_keys")) :== "FUSED_PASSES"))
local snapshot "snapshot(environment) fused_passes(3|0)"
foreach key of local keys {
    mata: assert(!any(tokens(st_local("rt_environment_keys")) :== strupper(st_local("key"))))
    capture _xhdfe_optsettings "`key'(maybe)"
    assert _rc == 198
    local snapshot "`snapshot' `key'(3|0)"
}
quietly _xhdfe_optsettings "`snapshot'" firststage
assert "`rt_mode'" == "environment" & "`rt_origins'" == "fused_passes=3"
mata: assert(st_local("rt_payload") == "XHDFE_FUSED_PASSES|3|0" + char(10))
foreach origin in 1 2 {
    foreach key of local keys {
        quietly _xhdfe_optsettings "snapshot(stata) `key'(`origin'|1)" firststage
        assert "`rt_origins'" == "`key'=`origin'"
        mata: assert(st_local("rt_payload") == "XHDFE_" + strupper(st_local("key")) + "|" + st_local("origin") + "|1" + char(10))
    }
}
display "WAVE5 PARSER PASS"

mata:
string rowvector wave5_words()
{
    string rowvector out, names
    real scalar i
    out = (strofreal(st_matrix("e(b)"), "%21x"), vec(strofreal(st_matrix("e(V)"), "%21x"))')
    names = tokens("N N_full num_singletons N_clust sumweights rank df_m df_a df_a_levels df_a_exact " +
        "df_a_nested df_r df_r_unadj rss tss tss_within r2 r2_within r2_a sigma2 rmse " +
        "abs_residual abs_residual_rel iterations absorption_method_used converged precision_certified " +
        "threads_requested threads_effective threads_used parallel_workers_active gpu_used gpu_status_code " +
        "reduced_pcg_status reduced_pcg_discarded_iterations reduced_pcg_fine_used reduced_pcg_fine_parts " +
        "reduced_pcg_ssor_used reduced_pcg_ssor_products auto_retry_fired auto_retry_iterations " +
        "slope_block_checked slope_block_residual_rel slope_accuracy_retry_iterations")
    if (st_local("tag") == "savefe") {
        names = names, tokens("fe_recovery_converged fe_recovery_iterations fe_recovery_max_delta")
    }
    for (i = 1; i <= cols(names); ++i) {
        out = out, strofreal(st_numscalar("e(" + names[i] + ")"), "%21x")
    }
    if (st_local("tag") == "iv") {
        out = out, vec(strofreal(st_matrix("e(first)"), "%21x"))', vec(strofreal(st_matrix("e(first_gpu_used)"), "%21x"))'
    }
    return(out)
}
end

* Each word gives the required outcome with the switch on, in the order
* diagonal, grouped RHS, compact certificate, singleton scan. A dash omits
* that key. Off must be consulted unless the fit excludes the setting.
program define wave5_case
    args tag command states stored
    local keys reduced_pcg_full_diagonal reduced_pcg_rhs_groups certificate_compact singleton_rank
    local arms off on
    if "`tag'" == "ssor" local arms off diagonal rhs on default session
    if inlist("`tag'", "compact", "bitmap", "iv") local arms off on default session
    local backend cpu
    if inlist("`tag'", "device", "redirect") local backend cuda
    local cache off
    if "`tag'" == "cache" local cache read
    local mobility off
    if "`tag'" == "mobility" local mobility read
    tempname words outputs first
    tempvar sample
    foreach arm of local arms {
        local settings "profile_cpu(on) reduced_pcg_trace(1) absorption_cache_mode(`cache') fe_structure_mode(off) mobility_mode(`mobility')"
        if "`tag'" == "sparseoff" local settings "`settings' sparse_rank(off)"
        local session
        if "`arm'" == "default" local settings "`settings' session(ignore)"
        local i 0
        foreach key of local keys {
            local ++i
            local state : word `i' of `states'
            if "`state'" == "-" continue
            local bit = inlist("`arm'", "on", "session", "default") | ///
                ("`arm'" == "diagonal" & `i' == 1) | ("`arm'" == "rhs" & `i' == 2)
            if "`arm'" == "session" local session "`session' `key'(on)"
            else {
                local opposite = cond(`bit', "off", "on")
                local session "`session' `key'(`opposite')"
                if "`arm'" != "default" local settings "`settings' `key'(`bit')"
            }
        }
        global XHDFE_OPTSETTINGS "`session'"
        noisily display "WAVE5 FIT `tag' `arm'"
        quietly `command' numthreads(24) gpubackend(`backend') optsettings(`settings')
        noisily display "WAVE5 TEAM `tag' `arm' workers=" e(parallel_workers_active)
        assert e(converged) == 1 & e(precision_certified) == 1
        assert e(threads_requested) == 24 & e(threads_effective) == 24 & e(threads_used) == 24
        assert inrange(e(parallel_workers_active),2,24)
        assert e(thread_capacity) == 48 & e(reduced_pcg_cache_hit) == 0
        assert e(sample) == expected
        if "`tag'" == "collapsed" assert e(N) == _N/2
        else {
            quietly count if expected
            assert e(N) == r(N) & e(num_singletons) == e(N_full)-r(N)
            if "`tag'" == "partial" assert e(N_full) == _N-1
            else assert e(N_full) == _N
        }
        if "`tag'" == "device" {
            assert e(gpu_used) == 1 & "`e(gpu_backend)'" == "cuda" & "`e(gpu_status)'" == "used"
        }
        else if "`tag'" == "redirect" {
            assert e(gpu_used) == 0 & "`e(gpu_backend_requested)'" == "cuda" & "`e(gpu_backend)'" == "cpu"
            assert e(gpu_status_code) == 7 & "`e(gpu_status)'" == "weighted_cpu_route"
        }
        else assert e(gpu_attempted) == 0 & e(gpu_used) == 0 & "`e(gpu_backend)'" == "cpu"
        if inlist("`tag'", "ssor", "partial", "iv", "groupvar", "collapsed", "compact", "shape", "nosaving") {
            assert e(absorption_method_used) == 8 & e(reduced_pcg_status) == 1 & "`e(reduced_pcg_reason)'" == "none"
            assert e(reduced_pcg_discarded_iterations) == 0 & e(reduced_pcg_fine_retry) == 0
            assert e(abs_residual_rel) <= 1e-11
        }
        if "`tag'" == "ssor" {
            assert e(reduced_pcg_ssor_requested) == 0 & "`e(reduced_pcg_ssor_status)'" == "auto_used"
            assert e(reduced_pcg_ssor_used) == 1 & inrange(e(reduced_pcg_ssor_products),1,.)
        }
        if "`tag'" == "savefe" assert e(fe_recovery_converged) == 1
        if "`tag'" == "iv" {
            assert rowsof(e(first)) == 5 & colsof(e(first)) == 1
            assert rowsof(e(first_gpu_used)) == 2 & colsof(e(first_gpu_used)) == 1
            mata: assert(!hasmissing(st_matrix("e(first)")) & all(st_matrix("e(first_gpu_used)") :== 0))
            quietly _xhdfe_optsettings `"`e(opt_firststage_settings)'"' firststage
        }
        local i 0
        foreach key of local keys {
            local ++i
            local state : word `i' of `states'
            if "`state'" == "-" | "`arm'" == "default" {
                assert !strpos(" `e(opt_setting_origins)' ", " `key'=")
                assert !strpos(" `e(opt_setting_outcomes)' ", " `key'=")
                mata: assert(!strpos(st_global("e(opt_settings)"), st_local("key")+"("))
                if "`tag'" == "iv" assert !strpos(" `rt_origins' ", " `key'=")
                continue
            }
            local bit = inlist("`arm'", "on", "session") | ///
                ("`arm'" == "diagonal" & `i' == 1) | ("`arm'" == "rhs" & `i' == 2)
            local origin = cond("`arm'" == "session", 2, 1)
            if !`bit' & "`state'" != "not_read" local state consulted
            assert strpos(" `e(opt_setting_origins)' ", " `key'=`origin' ")
            assert strpos(" `e(opt_setting_outcomes)' ", " `key'=`state' ")
            mata: assert(strpos(st_global("e(opt_settings)"), st_local("key")+"("+char(34)+st_local("bit")+char(34)+")") > 0)
            if "`tag'" == "iv" {
                assert strpos(" `rt_origins' ", " `key'=`origin' ")
                mata: assert(strpos(st_local("rt_payload"), "XHDFE_"+strupper(st_local("key"))+"|"+st_local("origin")+"|"+st_local("bit")+char(10)) > 0)
            }
            noisily display "WAVE5 SET `tag' `arm' `key' `origin' `bit' `state'"
        }
        if "`tag'" == "iv" {
            * Force two refits with an opposing session. The cached result alone
            * cannot establish that the snapshot reached either first stage.
            local opposite = cond("`arm'" == "off", "on", "off")
            global XHDFE_OPTSETTINGS "reduced_pcg_full_diagonal(`opposite') singleton_rank(`opposite')"
            matrix `first' = e(first)
            quietly estat firststage, first
            mata: assert(strofreal(st_matrix("`first'"), "%21x") == strofreal(st_matrix("r(first)"), "%21x"))
            mata: assert(strofreal(st_matrix("e(first_gpu_used)"), "%21x") == strofreal(st_matrix("r(first_gpu_used)"), "%21x"))
            assert e(sample) == expected
        }
        if "`arm'" == "off" {
            local names : colfullnames e(b)
            mata: `words' = wave5_words()
            quietly generate byte `sample' = e(sample)
        }
        else {
            assert "`names'" == "`: colfullnames e(b)'"
            mata: assert(`words' == wave5_words())
            assert `sample' == e(sample)
        }
        if "`stored'" != "" {
            foreach v of local stored {
                assert !missing(`v') if e(sample)
            }
            if "`arm'" == "off" {
                mata: `outputs' = strofreal(st_data(.,tokens(st_local("stored"))), "%21x")
            }
            else mata: assert(`outputs' == strofreal(st_data(.,tokens(st_local("stored"))), "%21x"))
            drop `stored'
        }
        noisily display "WAVE5 OK `tag' `arm' differences=0"
    }
    global XHDFE_OPTSETTINGS ""
end

* The four cohorts in route_settings_contract.do. Keep the six alternative
* tier switches unspecified. The last worker loses a period in the second fit.
quietly set obs 262144
generate long worker = floor((_n-1)/8)
generate byte yr = mod(_n-1,8)
generate long firm = mod(floor(worker/2),4096)
generate byte cohort = floor(worker/8192)
quietly replace firm = mod(firm+1+533*(cohort==1)+1361*(cohort==2),4096) if cohort<3 & yr>=2+cohort
generate double x1 = sin(_n*.117)+mod(worker,7)
generate double x2 = cos(_n*.033)+mod(firm,5)
generate double x3 = sin(_n*.051)+yr
generate double x4 = cos(_n*.021)
generate double y = x1*.3-x2*.2+mod(firm,17)*.25+mod(worker,7)+sin(_n*.015)
generate byte expected = 1
local fit "xhdfe y x1 x2 x3 x4, absorb(worker firm yr) vce(cluster worker)"
wave5_case ssor "`fit'" "used used - -"
quietly replace expected = 0 in L
wave5_case partial "xhdfe y x1 x2 x3 x4 if expected, absorb(worker yr firm) vce(cluster worker)" "used - - -"
quietly replace expected = 1 in L
wave5_case groupvar "`fit' groupvar(gv)" "used - - -" gv

* A sparse relabelling keeps the same geometry and supplies a positive
* singleton control for IV and a negative one after group collapse.
generate long firm_id = 512*firm
generate double z1 = sin(_n*.093)
generate double z2 = cos(_n*.047)
generate double d = z1+.5*z2+x4
wave5_case iv "xhdfe y x1 x2 x3 d, absorb(worker firm_id yr) vce(cluster worker) endogenous(d) instruments(z1 z2) ffirst" ///
    "used - - used"
generate long group_id = _n
quietly expand 2
* The plugin marks the first representative of each retained group.
sort group_id
quietly replace expected = mod(_n,2)==1
wave5_case collapsed "xhdfe y x1 x2 x3 x4, absorb(worker firm_id yr) vce(cluster worker) group(group_id)" ///
    "used - - not_read"

* For the certificate the worker is contiguous and the firm is interleaved.
* The 48 blocks contain at most 5,462 rows each. A full table of levels
* for the first two repeats guarantees that every firm is present.
clear
set seed 51714
quietly set obs 262144
generate byte expected = 1
generate long worker = floor((_n-1)/8)
generate double x1 = rnormal()
generate double x2 = rnormal()
generate double x3 = rnormal()
generate double x4 = rnormal()
generate double y = x1-.5*x2+sin(worker)+rnormal()
generate long firm = .
foreach tag in compact shape nosaving {
    local levels = cond("`tag'" == "compact", 8192, cond("`tag'" == "shape", 4096, 5500))
    quietly replace firm = cond(_n<=2*`levels', mod(_n-1,`levels'), floor(`levels'*runiform()))
    local state = cond("`tag'" == "compact", "used", "consulted")
    wave5_case `tag' "xhdfe y x1 x2 x3 x4, absorb(worker firm) vce(cluster worker) reducedpcgruns(off)" ///
        "not_read - `state' -"
}

* An intact panel followed by disjoint components of eight edges each.
* One isolated edge occurs in both queues. The other seven edges form a
* chain with two leaves. All and only the trailing components must disappear.
program define wave5_chain
    args rows core step
    clear
    set seed 51732
    quietly set obs `rows'
    local firms = floor(`core'/56)
    generate byte expected = _n<=`core'
    generate long worker = floor((_n-1)/8)
    generate long firm = cond(_n<=2*`firms',mod(_n-1,`firms'),floor(`firms'*runiform()))
    generate long component = floor((_n-`core'-1)/8)
    generate byte edge = mod(_n-`core'-1,8)
    quietly replace worker = `core'/8+5*component+floor((edge+1)/2) if !expected
    quietly replace firm = `firms'+5*component+cond(edge==0,0,1+floor(edge/2)) if !expected
    local highest = `firms'+5*((`rows'-`core')/8)-1
    generate long firm_id = `step'*(`highest'-firm)
    generate double x1 = rnormal()
    generate double x2 = rnormal()
    generate double z = rnormal()
    generate double w = .5+runiform()
    generate double y = x1-.5*x2+sin(worker)+cos(firm)+rnormal()
end

wave5_chain 65536 57344 128
local fit "xhdfe y x1 x2, absorb(worker firm_id) vce(cluster worker)"
wave5_case bitmap "`fit'" "- - - used"
wave5_case sparseoff "`fit'" "- - - consulted"
wave5_case slopes "xhdfe y x1 x2, absorb(worker firm_id##c.z) vce(cluster worker)" "not_read - not_read used"
wave5_case weights "xhdfe y x1 x2 [aw=w], absorb(worker firm_id) vce(cluster worker)" "not_read - not_read used"
generate byte freq = 1
wave5_case frequency "xhdfe y x1 x2 [fw=freq], absorb(worker firm_id) vce(cluster worker)" "not_read - not_read not_read"
wave5_case savefe "xhdfe y x1 x2, absorb(worker firm_id, savefe) vce(cluster worker)" ///
    "not_read - not_read used" "__hdfe1__ __hdfe2__"
wave5_case fast "`fit' tolerancemode(xhdfe-fast)" "not_read - not_read not_read"
wave5_case cache "`fit'" "not_read - not_read not_read"
wave5_case mobility "`fit'" "not_read - not_read not_read"
quietly replace expected = 1
wave5_case keep "`fit' keepsingletons" "- - - not_read"
quietly replace expected = (_n<=57344)
if "`device'" == "cuda" {
    wave5_case device "`fit'" "not_read - not_read not_read"
    wave5_case redirect "xhdfe y x1 x2 [aw=w], absorb(worker firm_id) vce(cluster worker) weightedcpuroute(on)" ///
        "not_read - not_read not_read"
}
quietly replace firm_id = firm_id*12
wave5_case radix "`fit'" "- - - used"
sort firm_id
wave5_case ordered "`fit'" "- - - used"
wave5_chain 8192 7168 1536
wave5_case budget "`fit'" "- - - consulted"
wave5_chain 15000 13000 128
quietly replace firm_id = 639999 if firm == 0
quietly summarize firm_id, meanonly
assert r(min) == 0 & r(max) == 639999
wave5_case prefix "`fit'" "- - - consulted"

quietly xhdfegpu, status
assert "`r(xhdfe_cputarget)'" == "native" & r(xhdfe_openmp) == 1
assert strpos("`r(xhdfe_compiler)'", "GCC 11.5.0") == 1
assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "`package'/xhdfe.plugin"
display "WAVE5 PLUGIN $XHDFE_PLUGIN_PATH_INTERNAL"
display "WAVE5 PASS"

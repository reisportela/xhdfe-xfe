* Run through route_settings_entry.py in a fresh Stata/MP session.
* Synthetic observations, estimates and all row comparisons stay in memory.
version 16.0
clear all
set more off
set linesize 255
set processors 16
args package
adopath ++ "`package'"
foreach file in xhdfe.ado _xhdfe_optsettings.ado xhdfe_estat.ado xhdfegpu.ado xhdfe.plugin {
    quietly findfile `file'
    local found "`r(fn)'"
    assert "`found'" == "`package'/`file'"
    display "ENTRY FILE `found'"
}
quietly run "`package'/_xhdfe_optsettings.ado"
global XHDFE_OPTSETTINGS ""
global ENTRY_KEYS parallel_read_dynamic wide_id_code_in_read fe_read_facts cluster_view ///
    singleton_counts_fused singleton_waves_team retained_fe_codes filter_runs

* Test the import list and the IV replay filter without importing process values.
local fit_settings "compatibility(environment)"
local session_settings ""
mata: _xhdfe_runtime_prepare()
mata: assert(any(tokens(st_local("rt_environment_keys")) :== "FUSED_PASSES"))
mata: assert(!any(tokens(st_local("rt_environment_keys")) :== "WRITEBACK_GAPS"))
capture _xhdfe_optsettings "writeback_gaps(on)"
assert _rc == 198
local snapshot "snapshot(environment) fused_passes(3|0)"
foreach key of global ENTRY_KEYS {
    mata: assert(!any(tokens(st_local("rt_environment_keys")) :== strupper(st_local("key"))))
    capture _xhdfe_optsettings "`key'(maybe)"
    assert _rc == 198
    local mode = inlist("`key'", "fe_read_facts", "retained_fe_codes")
    local value = cond(`mode', "verify", "1")
    local snapshot "`snapshot' `key'(3|`value')"
    foreach origin in 1 2 {
        quietly _xhdfe_optsettings "snapshot(stata) `key'(`origin'|`value')" firststage
        assert "`rt_origins'" == "`key'=`origin'"
        mata: assert(st_local("rt_payload") == "XHDFE_"+strupper(st_local("key"))+"|"+st_local("origin")+"|"+st_local("value")+char(10))
    }
}
quietly _xhdfe_optsettings "`snapshot'" firststage
assert "`rt_mode'" == "environment" & "`rt_origins'" == "fused_passes=3"
mata: assert(st_local("rt_payload") == "XHDFE_FUSED_PASSES|3|0" + char(10))
display "ENTRY PARSER PASS"

mata:
string rowvector entry_words()
{
    string rowvector names, matrices, out
    real scalar i
    names = tokens("N N_full num_singletons N_clust N_clustervars N_clust1 sumweights rank df_m df_a df_a_levels " +
        "df_a_exact df_a_nested df_r df_r_unadj rss tss tss_within r2 r2_within sigma2 rmse " +
        "abs_residual abs_residual_rel iterations absorption_method_used converged precision_certified " +
        "threads_requested threads_effective threads_used gpu_attempted gpu_used gpu_status_code " +
        "reduced_pcg_status reduced_pcg_discarded_iterations reduced_pcg_fine_retry reduced_pcg_ssor_used " +
        "reduced_pcg_ssor_products auto_retry_fired auto_retry_iterations slope_block_checked slope_block_residual_rel")
    matrices = tokens("b V cluster_diag dof_table")
    if (st_local("tag") == "double") names = names, "N_clust2"
    if (st_local("tag") == "savefe") {
        names = names, tokens("fe_recovery_converged fe_recovery_iterations fe_recovery_max_delta")
    }
    if (st_local("tag") == "iv") matrices = matrices, tokens("first first_gpu_used")
    out = (st_global("e(gpu_backend)"), st_global("e(gpu_status)"), st_global("e(reduced_pcg_reason)"))
    for (i = 1; i <= cols(names); ++i) {
        out = out, strofreal(st_numscalar("e(" + names[i] + ")"), "%21x")
    }
    for (i = 1; i <= cols(matrices); ++i) {
        out = out, vec(strofreal(st_matrix("e(" + matrices[i] + ")"), "%21x"))'
    }
    return(out)
}
end

* In ENTRY_KEYS order, u = used, v = used with verification, c = consulted,
* n = not read. Off is consulted whenever the fit reaches the switch.
program define entry_case
    args tag command states clusters stored
    local threads = cond("`tag'" == "shuffle", 48, 24)
    local arms off on
    if "`tag'" == "ssor" local arms off on default session
    tempname words outputs first
    tempvar sample
    foreach arm of local arms {
        local settings "profile_cpu(on) reduced_pcg_trace(1) absorption_cache_mode(off) fe_structure_mode(off) mobility_mode(off)"
        if "`arm'" == "default" local settings "`settings' session(ignore)"
        local session
        local i 0
        foreach key of global ENTRY_KEYS {
            local ++i
            local state : word `i' of `states'
            assert inlist("`state'", "u", "v", "c", "n")
            local value = cond("`arm'" == "off", "off", cond("`state'" == "v", "verify", "on"))
            local global_only = "`arm'" == "session" | ("`tag'" == "iv" & "`arm'" == "on" & ///
                inlist("`key'", "wide_id_code_in_read", "cluster_view", "singleton_counts_fused", "retained_fe_codes"))
            local other = cond("`arm'" == "off", "on", "off")
            if `global_only' local other "`value'"
            local session "`session' `key'(`other')"
            if !`global_only' & "`arm'" != "default" local settings "`settings' `key'(`value')"
            local origin`i' = 1 + `global_only'
            local payload`i' = cond(inlist("`key'", "fe_read_facts", "retained_fe_codes"), "`value'", cond("`value'"=="on","1","0"))
        }
        global XHDFE_OPTSETTINGS "`session'"
        display "ENTRY FIT `tag' `arm'"
        quietly `command' numthreads(`threads') gpubackend(cpu) optsettings(`settings')
        assert e(converged)==1 & e(precision_certified)==1 & e(read_sample_retry)==0
        assert e(gpu_used)==0 & e(gpu_attempted)==0 & "`e(gpu_backend)'"=="cpu"
        assert e(thread_capacity)==48 & e(threads_requested)==`threads' & e(threads_effective)==`threads'
        assert inrange(e(parallel_workers_active),1,e(threads_used)) & e(threads_used)<=`threads'
        if !inlist("`tag'", "group", "individual") assert e(threads_used)==`threads' & e(parallel_workers_active)>1
        assert e(sample)==expected
        quietly count if expected
        assert e(N)==r(N) & e(num_singletons)==e(N_full)-e(N)
        if "`tag'"=="windows" assert e(N_full)==6291456 & e(num_singletons)==2097153
        else if inlist("`tag'", "group", "individual") assert e(N_full)==_N/3
        else assert e(N_full)==_N
        assert e(N_clust)==`clusters' & e(N_clustervars)==1+("`tag'"=="double")
        if "`tag'"=="double" assert e(N_clust1)==14336 & e(N_clust2)==997
        else assert e(N_clust1)==`clusters'
        assert e(report_constant)==1 & colnumb(e(b),"_cons")==colsof(e(b))
        assert rowsof(e(V))==colsof(e(b)) & colsof(e(V))==colsof(e(b))
        if "`tag'"=="zero" assert e(rank)==0 & colsof(e(b))==1
        if "`tag'"=="four" assert e(rank)==10
        if inlist("`tag'", "ssor", "iv", "savefe") {
            assert e(absorption_method_used)==8 & e(reduced_pcg_status)==1 & "`e(reduced_pcg_reason)'"=="none"
            assert e(reduced_pcg_discarded_iterations)==0 & e(reduced_pcg_cache_hit)==0 & e(abs_residual_rel)<=1e-11
        }
        if "`tag'"=="ssor" {
            assert e(reduced_pcg_ssor_requested)==0 & "`e(reduced_pcg_ssor_status)'"=="auto_used"
            assert e(reduced_pcg_ssor_used)==1 & inrange(e(reduced_pcg_ssor_products),1,.)
        }
        if "`tag'"=="savefe" assert e(fe_recovery_converged)==1
        if "`tag'"=="iv" {
            assert rowsof(e(first))==5 & colsof(e(first))==1
            assert rowsof(e(first_gpu_used))==2 & colsof(e(first_gpu_used))==1
            mata: assert(!hasmissing(st_matrix("e(first)")) & all(st_matrix("e(first_gpu_used)") :== 0))
            quietly _xhdfe_optsettings `"`e(opt_firststage_settings)'"' firststage
        }
        local i 0
        foreach key of global ENTRY_KEYS {
            local ++i
            if "`arm'"=="default" {
                assert !strpos(" `e(opt_setting_origins)' ", " `key'=")
                assert !strpos(" `e(opt_setting_outcomes)' ", " `key'=")
                mata: assert(!strpos(st_global("e(opt_settings)"), st_local("key")+"("))
                continue
            }
            local origin `origin`i''
            local value `payload`i''
            local state : word `i' of `states'
            local outcome = cond("`state'"=="n", "not_read", cond("`state'"=="c" | "`arm'"=="off", "consulted", "used"))
            display "ENTRY CHECK `tag' `arm' `key' `origin' `value' `outcome'"
            assert strpos(" `e(opt_setting_origins)' ", " `key'=`origin' ")
            assert strpos(" `e(opt_setting_outcomes)' ", " `key'=`outcome' ")
            mata: assert(strpos(st_global("e(opt_settings)"),st_local("key")+"("+char(34)+st_local("value")+char(34)+")")>0)
            if "`tag'"=="iv" {
                assert strpos(" `rt_origins' ", " `key'=`origin' ")
                mata: assert(strpos(st_local("rt_payload"),"XHDFE_"+strupper(st_local("key"))+"|"+st_local("origin")+"|"+st_local("value")+char(10))>0)
            }
        }
        if "`tag'"=="iv" {
            * Force both stages to run again under an opposing session setting.
            local opposite = cond("`arm'"=="off","on","off")
            global XHDFE_OPTSETTINGS "cluster_view(`opposite') retained_fe_codes(`opposite') singleton_waves_team(`opposite')"
            matrix `first' = e(first)
            quietly estat firststage, first
            mata: assert(strofreal(st_matrix("`first'"), "%21x") == strofreal(st_matrix("r(first)"), "%21x"))
            mata: assert(strofreal(st_matrix("e(first_gpu_used)"), "%21x") == strofreal(st_matrix("r(first_gpu_used)"), "%21x"))
            assert e(sample)==expected
        }
        if "`arm'"=="off" {
            local names : colfullnames e(b)
            mata: `words' = entry_words()
            quietly generate byte `sample' = e(sample)
        }
        else {
            assert "`names'" == "`: colfullnames e(b)'"
            mata: assert(`words' == entry_words())
            assert `sample'==e(sample)
        }
        if "`stored'"!="" {
            foreach v of local stored {
                assert missing(`v')==!expected
            }
            if "`arm'"=="off" {
                mata: `outputs' = strofreal(st_data(.,tokens(st_local("stored"))), "%21x")
            }
            else mata: assert(`outputs' == strofreal(st_data(.,tokens(st_local("stored"))), "%21x"))
            drop `stored'
        }
        display "ENTRY OK `tag' `arm' differences=0"
    }
    global XHDFE_OPTSETTINGS ""
end

* The automatic SSOR cohorts from route_settings_contract.do. No explicit
* tier selection. Rank a wide ordered effect, then a separate wide cluster.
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
generate double wide = 2^36+worker
generate double outside = 2^36+floor(worker/4)
entry_case ssor "xhdfe y x1 x2 x3 x4, absorb(wide firm yr) vce(cluster wide)" "c u u u u u u n" 32768
entry_case external "xhdfe y x1 x2 x3 x4, absorb(worker firm yr) vce(cluster outside)" "c u v n u u v n" 8192

* Append isolated workers. Retained codes are direct for worker, declined
* for a sparse firm and tabulated for a period with gaps.
generate long sparse = 512*firm
generate byte period = 2*yr
generate double z1 = sin(_n*.093)
generate double z2 = cos(_n*.047)
generate double d = z1+.5*z2+x4
quietly expand 2 if _n<=8192
quietly replace expected = 0 in 262145/L
quietly replace worker = _n-262145+32768 if !expected
entry_case iv "xhdfe y x1 x2 x3 d, absorb(worker sparse period) vce(cluster sparse) endogenous(d) instruments(z1 z2) ffirst" ///
    "c c v u u u v u" 4096

* One exit in sixteen, then alternate exits. The other effects retain
* all levels. Exercise the filtered cluster in three different positions.
clear
set seed 51734
quietly set obs 114688
generate byte expected = mod(_n,16)!=0
generate long worker = floor((_n-1)/8)
generate long kept = cond(expected,2*worker,2*worker+1)
* Give each firm two odd rows before drawing the remaining affiliations.
generate int firm = cond(_n<=3988,mod(floor((_n-1)/2),997),floor(997*runiform()))
generate byte period = mod(_n,17)
generate byte area = mod(floor((_n-1)/3),23)
generate double w = .5+runiform()
generate double z = rnormal()
forvalues j=1/10 {
    generate double x`j' = rnormal()
}
generate double y = x1-.5*x2+sin(worker)+cos(firm)+rnormal()
entry_case four "xhdfe y x1-x10 [aw=w], absorb(kept firm period area) vce(cluster period)" "n n n u u u v u" 17
entry_case savefe "xhdfe y x1 x2, absorb(kept firm, savefe) vce(cluster firm) residuals(u)" ///
    "n n n u u u v u" 997 "__hdfe1__ __hdfe2__ u"
entry_case slope "xhdfe y x1 x2, absorb(kept firm##c.z) vce(cluster kept)" "n n n u u u n u" 14336
entry_case zero "xhdfe y, absorb(kept) vce(cluster kept)" "n n n u u u n u" 14336
quietly replace expected = mod(_n,2)==1
quietly replace kept = cond(expected,worker,14336+_n/2)
entry_case double "xhdfe y x1 x2, absorb(kept firm) vce(cluster kept firm)" "n n n n u u v c" 997

* A cluster on a group-constant effect must survive both group paths.
clear
quietly set obs 24000
generate long patent = ceil(_n/3)
generate byte expected = mod(_n,3)==1
generate int inventor = 1+mod(patent*5+mod(_n-1,3)*17,197)
generate int period = 2000+mod(patent,9)
generate double x = sin(patent*.13)
generate double y = x+.1*period+cos(patent*.37)
entry_case group "xhdfe y x, absorb(period) group(patent) vce(cluster period)" "n n n n n n n n" 9
entry_case individual "xhdfe y x, absorb(period inventor) group(patent) individual(inventor) vce(cluster period)" ///
    "n n n n n n n n" 9

* Unordered wide IDs require the separate read. All 48 blocks are full.
clear
quietly set obs 786432
generate byte expected = 1
generate double wide = 2^36+mod(65537*(_n-1),98304)
generate double x = sin(.117*_n)
generate double y = x+cos(.053*_n)
entry_case shuffle "xhdfe y x, absorb(wide) vce(cluster wide)" "c c v u u u n n" 98304

* Each of 1,024 blocks loses one row to if, and in trims both ends.
* Exactly 384 selected blocks of 16,384. Singleton exclusions exceed the
* write-back buffer limit by one, including the final selected row.
clear
quietly set obs 6292482
generate byte marked = mod(_n-2,6145)!=6144
generate long pos = _n-2-floor((_n-2)/6145)
generate byte expected = marked & inrange(_n,2,6292481) & inrange(pos,2097152,6291454)
generate long effect = cond(expected,mod(pos,4096),4096+pos)
generate byte w = 1+mod(_n,5)
generate double x = mod(_n,7919)/7919
generate double y = x*.5+mod(_n,119)/119+mod(effect,23)
entry_case windows "xhdfe y x if marked in 2/6292481 [aw=w], absorb(effect) vce(cluster effect)" "u c v u u u n u" 4096

quietly xhdfegpu, status
assert "`r(xhdfe_cputarget)'"=="native" & r(xhdfe_openmp)==1
assert strpos("`r(xhdfe_compiler)'", "GCC 11.5.0")==1
assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "`package'/xhdfe.plugin"
display "ENTRY PLUGIN $XHDFE_PLUGIN_PATH_INTERNAL"
display "ENTRY PASS"

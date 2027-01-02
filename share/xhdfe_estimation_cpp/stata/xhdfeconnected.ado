*! version 1.4.3  02jan2027
*! Leave-one-out connected set (KSS / LeaveOutTwoWay semantics) as a
*! standalone sample-preparation utility on the xhdfe backend: largest
*! connected component (firm count), iterative removal of articulation
*! workers from the mover-firm bipartite graph, drop of single-observation
*! workers. Same computation as the sample step of xhdfeakm.

program define xhdfeconnected, rclass
    version 14.0
    // Record the caller's columns before sortpreserve creates its own index.
    _xhdfeconnected_run `=c(k)' `0'
    return add
end

program define _xhdfeconnected_run, rclass sortpreserve
    version 14.0
    gettoken caller_vars 0 : 0
    syntax varlist(min=2 max=2 numeric) [if] [in] [fweight], ///
        GENerate(name) [REPLACE THREADS(integer 0) GPU VERBose COMPATibility(string)]

    // The XHDFE_* variables of the process act only on request (package I, 2.43.0), as in xfepout.
    local compatibility = lower(strtrim("`compatibility'"))
    if ("`compatibility'" == "") local compatibility "stata"
    if (!inlist("`compatibility'", "stata", "environment")) {
        di as err "option compatibility() must be stata or environment"
        exit 198
    }
    local runtime_environment = "`compatibility'" == "environment"

    tokenize `varlist'
    local worker `1'
    local firm `2'
    if (`threads' < 0) {
        di as err "threads() must be nonnegative"
        exit 198
    }
    // Read the weight expression once, while caller results are still available.
    // Let mark validate the stored weights and exclude zeros and missings.
    local has_fweight = ("`weight'" != "")
    if (`has_fweight') {
        tempvar selected fwvar touse
        mark `selected' `if' `in'
        quietly gen double `fwvar' `exp' if `selected'
        mark `touse' if `selected' [`weight'=`fwvar']
        drop `selected'
    }
    else marksample touse
    markout `touse' `worker' `firm'
    quietly count if `touse'
    if (r(N) == 0) {
        error 2000
    }

    // Only nonnegative int32 codes pass through. Group all other labels
    // by exact value to preserve the worker-firm graph.
    local worker_use "`worker'"
    local firm_use "`firm'"
    local id_recoded 0
    foreach part in worker firm {
        local src "`worker'"
        if ("`part'" == "firm") local src "`firm'"
        quietly summarize `src' if `touse', meanonly
        local need = (r(N) > 0 & (r(min) < 0 | r(max) > 2147483647))
        if (!`need') {
            quietly count if `touse' & `src' != floor(`src')
            local need = (r(N) > 0)
        }
        if (`need') {
            tempvar idc_`part'
            quietly egen long `idc_`part'' = group(`src') if `touse'
            local `part'_use "`idc_`part''"
            local id_recoded 1
        }
    }
    if (`id_recoded') {
        di as txt "note: negative, non-integer or out-of-range worker/firm ids recoded by exact value"
    }


    capture confirm new variable `generate'
    if (_rc & "`replace'" == "") {
        di as err "variable `generate' already exists (use replace)"
        exit 110
    }

    if ("`replace'" != "") {
        local timevar : char _dta[_TStvar]
        if ("`timevar'" == "") local timevar : char _dta[tis]
        local panelvar : char _dta[_TSpanel]
        if ("`panelvar'" == "") local panelvar : char _dta[iis]
        local inputs `varlist' `worker' `firm' `timevar' `panelvar'
        // Resolve abbreviated variable names in if and weight expressions.
        // Skip quoted text, result references, scalar names and function names.
        local terms = ustrregexra(`"`if' `exp'"', `""[^"]*""', " ")
        // Extended missings are constants, unlike the suffix of L.a.
        local terms = ustrregexra(`"`terms'"', "(?<![\p{L}\p{N}_.\)])\.[a-z](?![\p{L}\p{N}_])", " ")
        local terms = ustrregexra(`"`terms'"', "(?<![\p{L}\p{N}_])(_b|_se)\s*\[[^\[\]]*\]", " ")
        local terms = ustrregexra(`"`terms'"', "(?i)\b(r|e|s|c|scalar)\s*\([^()]*\)", " ")
        local terms = ustrregexra(`"`terms'"', "[\p{L}_][\p{L}\p{N}_]*\s*\(", " (")
        local terms = ustrregexra(`"`terms'"', "[^\p{L}\p{N}_]+", " ")
        foreach term of local terms {
            capture unab source : `term', max(1)
            if (!_rc) local inputs `inputs' `source'
        }
        if (`: list generate in inputs') {
            di as err "generate() output `generate' is an input variable"
            exit 198
        }
        capture confirm variable `generate', exact
        if (!_rc) {
            mata: st_local("target_index", strofreal(st_varindex(st_local("generate"))))
            if (`target_index' > `caller_vars') {
                di as err "generate() output `generate' conflicts with a temporary variable"
                exit 198
            }
            local oldname `generate'
            tempvar backup
        }
    }

    // Bind the plugin next to the active xhdfe.ado before preparing the flag.
    quietly findfile xhdfe.ado
    local plugin_path "`r(fn)'"
    local plugin_path = substr("`plugin_path'", 1, length("`plugin_path'") - length("xhdfe.ado")) + "xhdfe.plugin"
    // `program ... , plugin using()' does not expand a leading ~ the way
    // `confirm file' does, so a tilde'd PLUS dir (the Unix default ~/ado/plus)
    // makes the load fail with r(601). Expand it here so the confirm, the
    // stale-path guard, and the load all see one absolute path.
    if (substr(`"`plugin_path'"', 1, 1) == "~") {
        local __plugin_home : env HOME
        if (`"`__plugin_home'"' != "") {
            local plugin_path : subinstr local plugin_path "~" `"`__plugin_home'"'
        }
    }
    capture confirm file "`plugin_path'"
    if (_rc) {
        di as err "xhdfe.plugin not found next to xhdfe.ado; rebuild the plugin in `plugin_path'"
        exit _rc
    }
    local plugin_prog "__xhdfe_plugin_dispatch"
    if ("$XHDFE_PLUGIN_PATH_INTERNAL" != "" & "$XHDFE_PLUGIN_PATH_INTERNAL" != "`plugin_path'") {
        di as err "xhdfeconnected: the active session is still bound to an older xhdfe.plugin path"
        di as err "xhdfeconnected: restart Stata to use the current one (discard does not unload the plugin)"
        exit 498
    }
    capture program `plugin_prog', plugin using("`plugin_path'")
    local plugin_bind_rc = _rc
    if (`plugin_bind_rc' & `plugin_bind_rc' != 110) {
        di as err "xhdfe.plugin could not be loaded from `plugin_path'"
        exit `plugin_bind_rc'
    }
    global XHDFE_PLUGIN_PATH_INTERNAL "`plugin_path'"
    // A plugin of an earlier version ignores compatibility() and reads the process environment in every call.
    // A session keeps the plugin it loaded first, even after the file is replaced and discard.
    if (!`plugin_bind_rc' | `"$XHDFE_AUX_COMPAT_PLUGIN_INTERNAL"' != `"`plugin_path'"') {
        local xhdfe_buildinfo_aux_compat
        capture plugin call `plugin_prog', "task=buildinfo"
        if (_rc | "`xhdfe_buildinfo_aux_compat'" != "1") {
            di as err "xhdfeconnected: the plugin loaded in this session does not support compatibility()"
            di as err "xhdfeconnected: restart Stata to load the plugin installed with this ado (discard does not unload the plugin)"
            exit 498
        }
        global XHDFE_AUX_COMPAT_PLUGIN_INTERNAL `"`plugin_path'"'
    }
    // The ado and its plugin go together: a plugin of an earlier revision can return numbers that this ado would report as
    // its own. A session keeps the plugin it loaded first, even after the file is replaced and discard.
    if (!`plugin_bind_rc' | `"$XHDFE_PLUGIN_REVISION_INTERNAL"' != `"20270102 `plugin_path'"') {
        local xhdfe_buildinfo_revision
        capture plugin call `plugin_prog', "task=buildinfo"
        if (_rc | "`xhdfe_buildinfo_revision'" != "20270102") {
            di as err "xhdfeconnected: xhdfe.plugin and xhdfeconnected.ado are not of the same revision"
            di as err "xhdfeconnected: restart Stata; if this message returns, install xhdfe again or rebuild the plugin"
            exit 498
        }
        global XHDFE_PLUGIN_REVISION_INTERNAL `"20270102 `plugin_path'"'
    }

    tempvar keepvar
    if (inlist("`generate'", "`keepvar'", "`selected'")) {
        di as err "generate() output `generate' conflicts with a temporary variable"
        exit 198
    }
    quietly gen byte `keepvar' = . if `touse'

    local cfg "cfg=task=akm_leave_out_set;has_fweight=`has_fweight';"
    local cfg "`cfg'num_threads=`threads';use_gpu=`=("`gpu'"!="")';verbose=`=("`verbose'"!="")';"
    local cfg "`cfg'runtime_environment=`runtime_environment';"

    local fw_var ""
    if (`has_fweight') {
        local fw_var "`fwvar'"
    }
    local smap n_obs n_obs_input n_obs_connected n_workers n_firms ///
        n_matches n_movers n_stayers prune_iterations threads_requested ///
        threads_effective threads_used thread_capacity openmp_enabled ///
        thread_limit_code gpu_used gpu_status_code
    local plugin_scalars `smap' workers_active
    // The plugin writes fixed scalar names. Protect even string scalars and
    // restore them on failure or Break as well as on success.
    foreach name of local plugin_scalars {
        capture confirm scalar __xakm_`name'
        if (!_rc) {
            tempname saved_`name'
            if ("`generate'" == "`saved_`name''") {
                di as err "generate() output `generate' conflicts with a temporary name"
                exit 198
            }
            scalar `saved_`name'' = scalar(__xakm_`name')
        }
    }
    nobreak {
        capture noisily break {
            plugin call `plugin_prog' `worker_use' `firm_use' `fw_var' `keepvar' ///
                if `touse', "`cfg'"
            foreach name of local smap {
                return scalar `name' = scalar(__xakm_`name')
            }
            return scalar parallel_workers_active = scalar(__xakm_workers_active)
        }
        local rc = _rc
        foreach name of local plugin_scalars {
            if ("`saved_`name''" != "") scalar __xakm_`name' = scalar(`saved_`name'')
            else capture scalar drop __xakm_`name'
        }
    }
    if (`rc') {
        return clear
        exit `rc'
    }
    // A reporting or publication error must not leave partial results in r().
    local output = cond(c(noisily), "noisily", "quietly")
    capture `output' {
        return local thread_limit_reason "`xakm_thread_limit_reason'"
        return scalar gpu_requested = ("`gpu'" != "")
        local gpu_status "not_requested"
        if (return(gpu_status_code) == 1) local gpu_status "used"
        else if (return(gpu_status_code) == 2) local gpu_status "unavailable"
        else if (return(gpu_status_code) == 4) local gpu_status "failed"
        else if (return(gpu_status_code) == 6) local gpu_status "not_beneficial"
        local gpu_backend = cond(return(gpu_used) == 1, "cuda", "cpu")
        return local gpu_backend "`gpu_backend'"
        return local gpu_status "`gpu_status'"
        return local compatibility "`compatibility'"
        return local cmd "xhdfeconnected"

        di as txt ""
        di as txt "Leave-one-out connected set" as res "  (KSS / LeaveOutTwoWay semantics)"
        di as txt "  input obs:      " as res %12.0fc return(n_obs_input)
        di as txt "  connected obs:  " as res %12.0fc return(n_obs_connected)
        di as txt "  leave-out obs:  " as res %12.0fc return(n_obs)
        di as txt "  workers: " as res %10.0fc return(n_workers) ///
            as txt "  (movers " as res %10.0fc return(n_movers) ///
            as txt ", stayers " as res %10.0fc return(n_stayers) as txt ")"
        di as txt "  firms:   " as res %10.0fc return(n_firms) ///
            as txt "   matches " as res %10.0fc return(n_matches)
        di as txt "  flag saved in " as res "`generate'"
        if ("`gpu'" != "") {
            di as txt "  GPU backend: " as res "`gpu_backend'" ///
                as txt " (" as res "`gpu_status'" as txt ")"
        }
        // Publish the completed flag only after the backend and reporting succeed.
        label variable `keepvar' "leave-one-out connected sample flag"
        if ("`oldname'" == "") quietly rename `keepvar' `generate'
        else quietly rename (`oldname' `keepvar') (`backup' `generate')
    }
    local rc = _rc
    if (`rc') {
        return clear
        exit `rc'
    }
end

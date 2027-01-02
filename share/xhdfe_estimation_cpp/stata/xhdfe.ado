*! version 2.48.0 02jan2027
program define xhdfe, eclass
    version 16.0

    local settings_command = strlower(strtrim(`"`0'"'))
    // Private upload protocol. The usual estimation entry point owns e();
    // preparation enters the parser directly and leaves previous results live.
    if (strpos(`"`0'"', ":ram_prepare:") == 1) {
        _xhdfe_estimate `0'
        exit
    }
    if (regexm(`"`settings_command'"', "^,[ ]*listoptsettings$")) {
        _xhdfe_optsettings "" catalogue
        exit
    }
    if (regexm(`"`settings_command'"', "^,[ ]*(optsettings|resetoptsettings)$")) {
        if (strpos(`"`settings_command'"', "resetoptsettings")) global XHDFE_OPTSETTINGS ""
        _xhdfe_optsettings
        di as txt "xhdfe settings (`rt_mode')"
        if (`"`rt_requested'"' != "") di as res `"`rt_requested'"'
        exit
    }

    if (`"`0'"' == ", _xhdfegpu_buildinfo") {
        _xhdfe_plugin_buildinfo
        foreach key in protocol role cpu cuda sms openmp compiler version cfg_macro {
            c_local xhdfe_buildinfo_`key' `"`xhdfe_buildinfo_`key''"'
        }
        exit
    }

    capture syntax, version
    if (!_rc) {
        quietly _xhdfe_package_version
        local version "`r(package_version)'"
        ereturn clear
        di as txt "`version'"
        ereturn local version "`version'"
        exit
    }

    if replay() {
        if ("`e(cmd)'" != "xhdfe") {
            error 301
        }
        xhdfe_display `0'
        exit
    }

    // A new estimation attempt owns a fresh e() lifecycle: a call that fails, for
    // any reason and also after Break, leaves e() empty. Replay and version
    // queries above intentionally preserve their historical behavior.
    // The condition of the call may read the earlier results: if e(sample),
    // if y > e(rmse), if y > _b[x]*x, has_eprop(). They then stay until
    // _xhdfe_estimate has marked the sample. Every other call drops them here:
    // dropping the earlier e(sample) once the new marker exists makes Stata
    // move every observation (0.26 s on 20 million rows). In doubt they stay:
    // that costs time, while dropping them wrongly changes the sample.
    local output = cond(c(noisily), "noisily", "quietly")
    nobreak {
        local reads_results 1
        capture mata: st_local("reads_results", strofreal(_xhdfe_reads_results(st_local("0"))))
        // Within break too: when the caller is sortpreserve, its index comes after
        // the earlier e(sample), dropping that moves every observation, and
        // nobreak loses a Break pressed meanwhile.
        capture `output' break {
            if (!`reads_results') ereturn clear
            _xhdfe_fit `0'
        }
        local rc = _rc
        if (`rc') ereturn clear
    }
    if (`rc') exit `rc'
end

// One estimation call: the settings, the resident route when it applies and the
// conventional estimator. xhdfe clears e() when it fails.
program define _xhdfe_fit, eclass
    version 16.0
    local output = cond(c(noisily), "noisily", "quietly")
    local xhdfe_opt_data
    local xhdfe_opt_tuning
    local xhdfe_opt_argline
    local xhdfe_opt_globals
    local xhdfe_opt_compat
    local rt_mode stata
    local rt_requested
    local rt_origins
    local rt_sortpreserve
    local rt_src_sortpreserve
    local firststage_prefix
    local runtime_query
    if (strpos(strtrim(`"`0'"'), ":xhdfe_firststage:") == 1) {
        gettoken firststage_prefix 0 : 0
        local runtime_query firststage
    }
    if ("`runtime_query'" != "" | `"$XHDFE_OPTSETTINGS"' != "" | strpos(strlower(`"`0'"'), "optset")) {
        _parse comma runtime_model runtime_options : 0
        local full_command : copy local 0
        local 0 : copy local runtime_options
        capture syntax [, OPTSETTINGS(string asis) *]
        local runtime_rc = _rc
        local 0 : copy local full_command
        if (`runtime_rc') exit `runtime_rc'
        mata: _xhdfe_unquote("", "optsettings")
        _xhdfe_optsettings `"`optsettings'"' "`runtime_query'"
    }
    local explicit_rcpu 0
    if (strpos(strlower(`"`0'"'), "rcpu")) {
        _parse comma cpu_prefix cpu_options : 0
        local original : copy local 0
        local 0 : copy local cpu_options
        syntax [, RCPU RGPU *]
        local explicit_rcpu = ("`rcpu'"!="")
        if (`explicit_rcpu' & "`rgpu'"!="") {
            di as err "rcpu and rgpu cannot be combined"
            exit 198
        }
        local 0 : copy local original
    }
    if (!`explicit_rcpu' & ("`rt_src_rcpu_structure'"=="1" | "`rt_src_rcpu_projection'"=="1" | ///
        "`rt_src_rcpu_subsets'"=="1")) {
        di as err "rcpu_structure(), rcpu_projection() and rcpu_subsets() require rcpu"
        exit 198
    }
    if (strpos(`"`0'"', "rgpu")) {
        _parse comma rgpu_prefix rgpu_options : 0
        local command : copy local 0
        local 0 : copy local rgpu_options
        capture syntax [, RGPU *]
        local explicit_rgpu = (!_rc & "`rgpu'" != "")
        local 0 : copy local command
    }
    else local explicit_rgpu 0

    // The session flag is set only after xhdfeupload publishes its snapshot.
    local upload_active = ("$XHDFE_UPLOAD_ACTIVE" == "1")
    if (!`explicit_rcpu' & "`firststage_prefix'" == "" & (`explicit_rgpu' | `upload_active')) {
        local route
        if (!`explicit_rgpu') local route ":xhdfeupload:"
        capture `output' xhdfe_rgpu `route' `0'
        local rc = _rc
        if (!`rc' & "`rgpu_fallback'" == "") {
            quietly _xhdfe_package_version
            ereturn local version "`r(package_version)'"
            capture `output' xhdfe_display `rgpu_display' ereturndisplay
            local rc = _rc
            if (!`rc' & !missing(e(rgpu_geometry_configured), e(rgpu_tolerance), e(rgpu_max_iter)) ///
                & "`rgpu_backend_source'" != "") {
                tempname opt_diagnostics opt_tuning
                capture noisily mata: _xhdfe_optimisation_snapshot("`opt_diagnostics'", "`opt_tuning'", 1)
                local rc = _rc
                if (!`rc') {
                    ereturn matrix opt_diagnostics = `opt_diagnostics'
                    ereturn matrix opt_tuning = `opt_tuning'
                    ereturn local opt_diagnostic_detail "`xhdfe_opt_detail'"
                    ereturn local opt_tuning_keys "`xhdfe_opt_tuning_keys'"
                    ereturn local opt_used "`xhdfe_opt_used'"
                    ereturn local opt_outcomes "`xhdfe_opt_outcomes'"
                    ereturn local opt_settings_mode "`rt_mode'"
                    ereturn local opt_settings `"`rt_requested'"'
                    ereturn local opt_setting_origins "`rt_origins'"
                    ereturn local opt_setting_outcomes "`xhdfe_opt_setting_outcomes'"
                    ereturn local opt_diagnostic_scope resident
                    ereturn scalar opt_diag_version = `xhdfe_opt_diag_schema'
                    ereturn scalar reduced_pcg_joint_cpu_used = `xhdfe_opt_joint_cpu_used'
                    ereturn local performance_alerts "`xhdfe_perf_alerts'"
                    ereturn scalar performance_alert_count = `xhdfe_perf_alert_count'
                    ereturn local performance_decisions "`xhdfe_perf_decisions'"
                    ereturn scalar performance_decision_count = `xhdfe_perf_decision_count'
                    if ("`output'" == "noisily" & "`xhdfe_perf_visible'" != "") di as txt "(xhdfe performance: `xhdfe_perf_visible')"
                }
            }
        }
        if (!`rc' & "`rgpu_fallback'" == "" & e(rgpu_projection_enabled) == 1) {
            python: import xhdfe_rgpu_bridge; xhdfe_rgpu_bridge.commit_projection()
        }
        if (`rc') ereturn clear
        if (`rc' | "`rgpu_fallback'" == "") exit `rc'
        di as txt "(xhdfeupload | `rgpu_fallback_detail'. Using the conventional estimator.)"
    }
    // sortpreserve builds an index of every observation on each call, and an
    // estimation never reorders the data: egen restores its own sort, string
    // identifiers are sorted in a separate frame (_xhdfe_string_group), and
    // time-series operators stop with r(5) instead of sorting. The index is
    // needed only when the data are sorted by an automatic output that this
    // call may refill (__hdfe#__, _reghdfe_resid): Stata then re-sorts on exit
    // so that the marker stays true. optsettings(sortpreserve(on)) forces that path.
    local runner "_xhdfe_estimate"
    local sort_key : sortedby
    foreach key_var of local sort_key {
        if ("`key_var'" == "_reghdfe_resid" | substr("`key_var'", 1, 6) == "__hdfe") {
            local runner "_xhdfe_estimate_sortpreserve"
        }
    }
    local force_sort = ("`rt_sortpreserve'" == "1")
    local force_sort_source "`rt_src_sortpreserve'"
    if (`force_sort') {
        local runner "_xhdfe_estimate_sortpreserve"
    }
    // A failure after the estimation started, implicit or a Break included, leaves no
    // output variable of this call: _xhdfe_estimate lists in xhdfe_created_vars each
    // name it creates or empties (residuals, groupvar(), __hdfe#__ and their slopes,
    // savefes(), the names given in absorb()), and the names are dropped one by one,
    // by their exact names, with e() cleared and the original return code kept.
    // Break is recognised only inside the body (break); the cleanup always runs.
    local xhdfe_created_vars
    local xhdfe_obsolete_fe
    nobreak {
        capture `output' break {
            `runner' `firststage_prefix' `0'
            if ("`rgpu_fallback'" != "") {
                ereturn local upload_route conventional
                ereturn local upload_reason "`rgpu_fallback'"
                if ("`e(gpu_backend)'" == "" & e(gpu_used) == 0) ereturn local gpu_backend cpu
            }
            if ("`xhdfe_opt_data'" != "") {
                tempname opt_diagnostics opt_tuning
                capture noisily mata: _xhdfe_optimisation_snapshot("`opt_diagnostics'", "`opt_tuning'", 0)
                if (_rc) exit _rc
                ereturn matrix opt_diagnostics = `opt_diagnostics'
                ereturn matrix opt_tuning = `opt_tuning'
                ereturn local opt_diagnostic_detail "`xhdfe_opt_detail'"
                ereturn local opt_tuning_keys "`xhdfe_opt_tuning_keys'"
                ereturn local opt_used "`xhdfe_opt_used'"
                ereturn local opt_outcomes "`xhdfe_opt_outcomes'"
                ereturn local opt_settings_mode "`rt_mode'"
                ereturn local opt_settings `"`rt_requested'"'
                ereturn local opt_setting_origins "`rt_origins'"
                ereturn local opt_setting_outcomes "`xhdfe_opt_setting_outcomes'"
                if ("`xhdfe_opt_pairs'" != "") ereturn local opt_mlsmr_skipped_pairs "`xhdfe_opt_pairs'"
                ereturn local opt_diagnostic_scope conventional
                ereturn local opt_compat_ignored `"`xhdfe_opt_compat'"'
                ereturn scalar opt_diag_version = `xhdfe_opt_diag_schema'
                ereturn scalar reduced_pcg_joint_cpu_used = `xhdfe_opt_joint_cpu_used'
                ereturn local performance_alerts "`xhdfe_perf_alerts'"
                ereturn scalar performance_alert_count = `xhdfe_perf_alert_count'
                ereturn local performance_decisions "`xhdfe_perf_decisions'"
                ereturn scalar performance_decision_count = `xhdfe_perf_decision_count'
                if ("`output'" == "noisily" & "`xhdfe_perf_visible'" != "") di as txt "(xhdfe performance: `xhdfe_perf_visible')"
            }
            else {
                ereturn local performance_alerts "diagnostics=unavailable"
                ereturn scalar performance_alert_count = 1
                ereturn local performance_decisions ""
                ereturn scalar performance_decision_count = 0
                if ("`output'" == "noisily") di as txt "(xhdfe performance: diagnostics unavailable)"
            }
        }
        local rc = _rc
        if (`explicit_rcpu') {
            if (!`rc') {
                capture noisily plugin call __xhdfe_plugin_dispatch, "task=ram_commit;ticket=`=e(rcpu_ticket)';"
                local rc = _rc
            }
            if (`rc') capture plugin call __xhdfe_plugin_dispatch, "task=ram_abort"
        }
        if (`rc') {
            ereturn clear
            foreach created of local xhdfe_created_vars {
                capture confirm variable `created', exact
                if (!_rc) drop `created'
            }
        }
        else if ("`xhdfe_obsolete_fe'" != "") {
            // Only after the fit, display, diagnostics and sort restoration.
            local obsolete : list xhdfe_obsolete_fe - sort_key
            if ("`obsolete'" != "") {
                // drop returns r(k_drop); keep the coefficient table instead.
                tempname displayed
                _return hold `displayed'
                capture noisily drop `obsolete'
                local rc = _rc
                _return restore `displayed'
            }
        }
    }
    if (`rc') exit `rc'
end

// quiet_ok in the caller: 1 when the quiet display may replace ereturn
// display at all (see xhdfe_display): output suppressed; Stata keeping the
// results of its coefficient tables (set coeftabresults off leaves r() empty
// after a suppressed ereturn display); not under Stata's collect machinery,
// whose ereturn display also hands the confidence level to the collection:
// c(prefix) holds collect under the collect prefix and CollectTable under
// table's command(), for every command those run and the programs they call,
// whatever an earlier command did to s(); and on a Stata build where
// tests/stata/quiet_display_contract.sh showed the results identical.
program define _xhdfe_quiet_ok
    version 16.0
    c_local quiet_ok = (!c(noisily) & c(stata_version) == 19.5 & "`c(born_date)'" == "04 Nov 2026" ///
        & "`c(coeftabresults)'" == "on" & !strpos(lower("`c(prefix)'"), "collect"))
end

program define _xhdfe_estimate_sortpreserve, eclass sortpreserve
    version 16.0
    // The names the estimation created reach xhdfe on a failure too (see xhdfe).
    local output = cond(c(noisily), "noisily", "quietly")
    local xhdfe_created_vars
    nobreak {
        capture `output' break _xhdfe_estimate `0'
        local rc = _rc
        c_local xhdfe_created_vars `"`xhdfe_created_vars'"'
    }
    if (`rc') exit `rc'
    c_local xhdfe_obsolete_fe "`xhdfe_obsolete_fe'"
    foreach field in data tuning pairs argline globals compat quiet eligible quiet_request nosample slope_source config_outcomes config_overrides {
        c_local xhdfe_opt_`field' `"`xhdfe_opt_`field''"'
    }
end

program define _xhdfe_plugin_buildinfo
    plugin call __xhdfe_plugin_dispatch, "task=buildinfo"
    foreach key in protocol role cpu cuda sms openmp compiler version cfg_macro {
        c_local xhdfe_buildinfo_`key' `"`xhdfe_buildinfo_`key''"'
    }
end

program define _xhdfe_package_version, rclass
    version 16.0
    return local package_version "2.48.0 02jan2027"
end

program define _xhdfe_estimate, eclass
    version 16.0
    local ram_prepare
    if (strpos(`"`0'"', ":ram_prepare:") == 1) {
        gettoken operation 0 : 0
        gettoken ram_prepare 0 : 0
        if (!regexm("`ram_prepare'", "^[0-9]+$")) exit 198
    }
    local runtime_query
    local inherit_globals = (strpos(strtrim(`"`0'"'), ":xhdfe_firststage:") != 1)
    if (!`inherit_globals') {
        gettoken firststage_prefix 0 : 0
        local runtime_query firststage
    }
    // Stata's collect machinery runs the command with s(command) set, which
    // the syntax below clears: tell xhdfe_display now.
    mata: st_local("collect_prefix", st_global("s(command)") != "" ? "ereturndisplay" : "")

    local cmdline : copy local 0
    // Normalize aliases only after the first unbound comma.
    _parse comma cmdprefix optline : 0
    mata: st_local("optline", _xhdfe_aliases(st_local("optline"), 0))
    // Let Stata recognise its own abbreviations. Passthru preserves explicit
    // settings equal to a numerical default.
    local 0 : copy local optline
    capture syntax [, ABSORPTIONMethod(passthru) NUMThreads(passthru) ///
        DEFAULTThreads(passthru) MAXThreads(passthru) MINPARRows(passthru) TARGETRPT(passthru) ///
        CONVERGENCE(passthru) TOLERANCEMode(passthru) TOLerance(passthru) ///
        FETOLerance(passthru) MAXITer(passthru) FERECOVERYMethod(passthru) ///
        accel_start(passthru) accel_freq(passthru) ///
        VERSion(passthru) REGHDFECOMPAT ///
        JACOBIRelaxation(passthru) SYMmetricsweep WEIGHTEDCPUROUTE(passthru) ///
        SLOPESOLVER(passthru) ABSORPTIONCache(passthru) ABSCACHEMode(passthru) ///
        FESTructurecache FESCache(passthru) FECACHEMODE(passthru) ///
        MOBilityprofile MOBfile(passthru) RESiduals(passthru) RESiduals2 *]
    local opt_source_rc = _rc
    local xhdfe_opt_argline
    local start_given = (`"`accel_start'"' != "")
    local freq_given = (`"`accel_freq'"' != "")
    local version_given = (`"`version'"' != "")
    if (!`opt_source_rc') {
        foreach opt in absorptionmethod numthreads defaultthreads maxthreads minparrows targetrpt ///
            convergence tolerancemode tolerance fetolerance maxiter ferecoverymethod ///
            jacobirelaxation symmetricsweep weightedcpuroute slopesolver ///
            absorptioncache abscachemode festructurecache fescache fecachemode ///
            mobilityprofile mobfile residuals residuals2 {
            if (`"``opt''"' != "") local xhdfe_opt_argline "`xhdfe_opt_argline' `opt'"
        }
    }
    // Stata gives w and its longer prefixes to the first weight type. Read
    // the original model and qualifiers with the native order to distinguish
    // a change of convention from an explicit fweight. No sample is marked.
    local weight_types aw fw pw iw
    local native_weight
    if (!`opt_source_rc' & "`reghdfecompat'" != "") {
        local weight_types fw aw pw iw
        local 0 : copy local cmdprefix
        quietly syntax [anything] [if] [in] [aw fw pw iw]
        local native_weight "`weight'"
    }
    local 0 `"`cmdprefix' `optline'"'

    // The abbreviations are those of reghdfe and of Stata's _get_diopts, and
    // the shorter ones this command already took (noh, noemp, nolstr). A no form
    // stands before its positive form: syntax gives an option to the first name
    // that takes it, and constant alone would take nocon as its own negation.
    syntax varlist(min=1 fv ts numeric) [if] [in] [`weight_types'], ///
        [ ///
        ABSorb(string asis) ///
        RCPU ///
        NOAbsorb2 ///
        VCE(string asis) ///
        CLuster(string asis) ///
        ROBust ///
        NOHeader NOHEader2 HEader ///
        noTABle ///
        noFOOTnote ///
        NOOMITted OMITted ///
        NOEMPty ///
        NOCI ///
        NOPValues ///
        NOALLBASElevels NOBASElevels ///
        BASElevels ///
        ALLBASElevels ///
        CFORMAT(string asis) ///
        PFORMAT(string asis) ///
        SFORMAT(string asis) ///
        FVWrap(integer 0) ///
        FVWON(string asis) ///
        VSQUISH ///
        NOLSTRetch LSTRETCH ///
        NOFVLABel FVLABel ///
        NOEMPTYCells EMPTYcells ///
        COEFLegend ///
        SELEGEND ///
        NOABBREV ABBREV ///
        NOCNSReport CNSReport FULLCNSReport ///
        CODING VERSUS COMPARE MARKDOWN CITYPE(passthru) ///
        QUIETDISPLAY(string) ///
        OPTSETTINGS(string asis) ///
        NOConstant ///
        CONstant ///
        TOLerance(passthru) ///
        CONVERGENCE(string) ///
        FETOLerance(real 1e-6) ///
        TOLERANCEMode(string) ///
        FERECOVERYMethod(string) ///
        MAXITer(integer 100000) ///
        NUMThreads(integer 0) ///
        DEFAULTThreads(integer 0) ///
        MAXThreads(integer 0) ///
        MINPARRows(integer 20000) ///
        TARGETRPT(integer 0) ///
        NOSAMPle ///
        TIMEit ///
        VErbose(integer -1) ///
        TEChnique(string asis) ///
        ACCELeration(string asis) ///
        accel_start(integer 0) accel_freq(integer 1) ///
        abort(integer 1) miniter(integer 0) min_ok(integer 1) ///
        TRAnsform(string asis) ///
        PREConditioner(string asis) ///
        PRUNE ///
        FASTRegress ///
        POOLsize(integer 0) ///
        COMPact ///
        VERSion(integer 0) ///
        NOWARN WARN ///
        NOREGHDFECOMPAT REGHDFECOMPAT ///
        NOREGress REGress NOPARTIALout PARTIALout ///
        PARAllel(string asis) ///
        GPUBACKEND(string) ///
        MOBilityprofile ///
        MOBfile(string) ///
        ABSORPTIONCache(string) ///
        ABSCACHEMode(string) ///
        FESTructurecache ///
        FESCache(string) ///
        FECACHEMODE(string) ///
        SYMmetricsweep ///
        ABSORPTIONMethod(string) ///
        REDUCEDPCG(string) ///
        REDUCEDPCGCUDA(string) ///
        REDUCEDPCGFINE(string) ///
        REDUCEDPCGJOINT(string) ///
        REDUCEDPCGSPLIT(string) ///
        REDUCEDPCGSSOR(string) ///
        CHECKEDREAD(string) ///
        REDUCEDPCGRUNS(string) ///
        REDUCEDPCGDEVICE(string) ///
        TILEDNORMAL(string) ///
        SLOPECGACCEPT(string) ///
        SLOPESOLVER(passthru) ///
        SLOPESCORES(passthru) ///
        SLOPECSROWNER(passthru) ///
        READPRETOUCH(string) ///
        WEIGHTEDCPUROUTE(string) ///
        JACOBIRelaxation(real 0) ///
        LEvel(real `c(level)') ///
        KEEPsingletons ///
        DOFAdjustments(string asis) ///
        SSC(string asis) ///
        STATStyle(string) ///
        GRoup(varname) ///
        GROUP_id(varname) ///
        INdividual(varname) ///
        INDIVIDUAL_id(varname) ///
        I(varname) ///
        AGGregation(string) ///
        ENDOGenous(varlist numeric) ///
        INSTRuments(varlist numeric) ///
        FIRST FFIRST ///
        RESiduals(name) ///
        RESiduals2 ///
        GROUPVar(name) ///
        SAVEFEs(string) ///
        ]

    // A value in quotes is the value, as in reghdfe: absorb("id f"), vce(cluster "f"). Before any of them is read: with
    // the quotes inside, "`absorb'" != "" is false and the option was ignored.
    mata: _xhdfe_unquote("absorb vce cluster dofadjustments technique transform acceleration preconditioner " + ///
        "cformat pformat sformat fvwon", "optsettings parallel ssc")
    if (strtrim(`"`dofadjustments'"') == "") local dofadjustments
    if (`"`tolerance'"' == "" & strpos(`"`optline'"', "tol")) _xhdfe_tolerance omitted `optline'
    else _xhdfe_tolerance `inherit_globals' `tolerance'

    if ("`noregress'`nopartialout'" != "") {
        di as err "noregress and nopartialout require the reghdfe Mata interface"
        exit 198
    }
    if ("`noreghdfecompat'" != "") {
        di as err "use reghdfecompat or omit the option"
        exit 198
    }
    if ("`reghdfecompat'" != "" & `version_given') {
        di as err "reghdfecompat cannot be combined with version()"
        exit 198
    }
    local reghdfe_changes
    if ("`native_weight'" == "aweight" & "`weight'" == "fweight") local reghdfe_changes weight_frequency
    opts_exclusive "`nowarn' `warn'"
    if (`abort' != 1 | `miniter' != 0 | `min_ok' != 1) {
        di as err "xhdfe requires convergence and its own stopping rule: only abort(1), miniter(0) and min_ok(1) are allowed"
        exit 198
    }
    if (`accel_freq' <= 0) {
        di as err "accel_freq() requires a positive integer"
        exit 198
    }
    // The integer default alone cannot distinguish version(0) from omission.
    if (`version_given' & !inlist(`version', 3, 5)) {
        di as err "version() accepts only 3 or 5"
        exit 198
    }

    // The names used from here on. The positive table and footnote ask for the
    // default and leave nothing; noabsorb2 is reghdfe's noabsorb.
    local notable "`table'"
    local nofootnote "`footnote'"
    local noabsorb = cond("`noabsorb2'" == "", "", "noabsorb")
    // noheader may be cut to noh, shorter than header allows, so the two are
    // separate names, and noheader2 is where a second noheader falls.
    if ("`noheader2'" != "") {
        di as err "noheader may be given only once"
        exit 198
    }
    // group_id() and individual_id(), the names of these options in reghdfe. The
    // locals group_id and individual_id are used again below: leave them empty.
    foreach opt in group individual {
        if ("``opt'_id'" != "") {
            if ("``opt''" != "") {
                di as err "specify either `opt'() or `opt'_id(), not both"
                exit 198
            }
            local `opt' "``opt'_id'"
            local `opt'_id
        }
    }
    // A display option and its no form together are an error, as in reghdfe.
    foreach opt in header omitted emptycells fvlabel lstretch {
        local against "`no`opt''"
        if ("`opt'" == "emptycells" & "`noempty'" != "") local against noempty
        if ("``opt''" != "" & "`against'" != "") {
            di as err "`opt' and `against' may not be combined"
            exit 198
        }
    }

    local rt_payload
    local rt_bytes 0
    local rt_firststage
    if (!`inherit_globals' | `"`optsettings'$XHDFE_OPTSETTINGS"' != "") {
        _xhdfe_optsettings `"`optsettings'"' "`runtime_query'"
    }
    local xhdfe_runtime_payload : copy local rt_payload
    if ("`rcpu'"!="") {
        local ram_structure = ("`rt_rcpu_structure'"!="0")
        local ram_subsets = ("`rt_rcpu_subsets'"=="1" | "`ram_prepare'"!="")
        local ram_projection = ("`rt_rcpu_projection'"=="1" | `ram_subsets')
        if ("`ram_prepare'"!="" & ("`rt_rcpu_subsets'"=="0" | "`residuals'`residuals2'`savefes'"!="")) {
            di as err "xhdfeupload: preparation requires rcpu_subsets(on) and no saved outputs"
            exit 198
        }
        if (`ram_subsets' & (!`ram_structure' | "`rt_rcpu_projection'"=="0")) {
            di as err "rcpu_subsets(on) requires rcpu_structure(on) and rcpu_projection(on)"
            exit 198
        }
        if (`ram_projection' & !`ram_structure') {
            di as err "rcpu_projection(on) requires rcpu_structure(on)"
            exit 198
        }
        if ("`weight'`group'`individual'`nosample'`fescache'`festructurecache'`mobfile'`mobilityprofile'`absorptioncache'"!="" | ///
            !inlist(lower("`abscachemode'"),"","off") | "`absorb'"=="" | ///
            strpos("`absorb'", "#") | strpos("`absorb'", "=") | strpos("`absorb'", ",") | ///
            strpos("`varlist'",".") | strpos("`varlist'","#")) {
            di as err "rcpu requires unweighted OLS, numeric additive effects, e(sample) and no file caches"
            exit 198
        }
    }
    local runtime_bytes `rt_bytes'
    local __xhdfe_profile = ("`rt_profile_cpu'" != "" & substr("`rt_profile_cpu'", 1, 1) != "0")
    local grouping_profile = cond(`__xhdfe_profile', "profile", "")
    if (`__xhdfe_profile') {
        timer clear 99
        timer on 99
    }

    // Fit-local choices. No process or global fallback for either request.
    local checkedread = lower(strtrim(`"`checkedread'"'))
    if ("`checkedread'" == "") local checkedread auto
    if (!inlist("`checkedread'", "auto", "on", "off")) {
        di as err "checkedread() must be auto, on or off"
        exit 198
    }
    local ssor_option = lower(strtrim(`"`reducedpcgssor'"'))
    if (!inlist("`ssor_option'", "", "on", "off")) {
        di as err "reducedpcgssor() must be on or off"
        exit 198
    }
    if ("`ssor_option'" == "on") {
        foreach choice in reducedpcg reducedpcgsplit reducedpcgjoint reducedpcgruns {
            local required = cond(inlist("`choice'", "reducedpcg", "reducedpcgsplit"), "on", "off")
            if (!inlist(lower(strtrim(`"``choice''"')), "", "`required'")) {
                di as err "reducedpcgssor(on) requires `choice'(`required')"
                exit 198
            }
            local `choice' "`required'"
        }
    }
    // The reduced-system tier for this fit: reducedpcg(on|off), else the Stata
    // global XHDFE_REDUCED_PCG (0 off, 1 on). Undecided leaves the plugin's
    // process default (the environment variable XHDFE_REDUCED_PCG, else on).
    // Validated here, before anything creates or resets an output variable.
    local reduced_pcg_request ""
    if (`"`reducedpcg'"' != "") {
        local reduced_pcg_request = lower(strtrim(`"`reducedpcg'"'))
        if (!inlist(`"`reduced_pcg_request'"', "on", "off")) {
            di as err "reducedpcg() must be on or off"
            exit 198
        }
    }
    else if (`inherit_globals' & !inlist("`rt_src_reduced_pcg'", "1", "2")) {
        if (`"$XHDFE_REDUCED_PCG"' == "0") local reduced_pcg_request "off"
        else if (`"$XHDFE_REDUCED_PCG"' == "1") local reduced_pcg_request "on"
    }
    // The experimental CUDA variant of the tier for this fit, which acts only
    // on a fit on CUDA: reducedpcgcuda(on|off), else the Stata global
    // XHDFE_REDUCED_PCG_CUDA (0 off, 1 on). Undecided leaves the plugin's
    // process default (the environment variable XHDFE_REDUCED_PCG_CUDA, else
    // on since 2.37.0). Validated here, like reducedpcg().
    local reduced_pcg_cuda_request ""
    if (`"`reducedpcgcuda'"' != "") {
        local reduced_pcg_cuda_request = lower(strtrim(`"`reducedpcgcuda'"'))
        if (!inlist(`"`reduced_pcg_cuda_request'"', "on", "off")) {
            di as err "reducedpcgcuda() must be on or off"
            exit 198
        }
    }
    else if (`inherit_globals' & !inlist("`rt_src_reduced_pcg_cuda'", "1", "2")) {
        if (`"${XHDFE_REDUCED_PCG_CUDA}"' == "0") local reduced_pcg_cuda_request "off"
        else if (`"${XHDFE_REDUCED_PCG_CUDA}"' == "1") local reduced_pcg_cuda_request "on"
    }
    // The joint factor of the CPU tier for this fit (30nov2026): reducedpcgjoint(on|off),
    // else the Stata global XHDFE_REDUCED_PCG_JOINT (0 off, 1 on). Undecided leaves the
    // plugin's process value (the environment variable XHDFE_REDUCED_PCG_JOINT, else on).
    // Validated here, like reducedpcg().
    local reduced_pcg_joint_request ""
    if (`"`reducedpcgjoint'"' != "") {
        local reduced_pcg_joint_request = lower(strtrim(`"`reducedpcgjoint'"'))
        if (!inlist(`"`reduced_pcg_joint_request'"', "on", "off")) {
            di as err "reducedpcgjoint() must be on or off"
            exit 198
        }
    }
    else if (`inherit_globals' & !inlist("`rt_src_reduced_pcg_joint'", "1", "2")) {
        if (`"${XHDFE_REDUCED_PCG_JOINT}"' == "0") local reduced_pcg_joint_request "off"
        else if (`"${XHDFE_REDUCED_PCG_JOINT}"' == "1") local reduced_pcg_joint_request "on"
    }
    // The short effect apart from the cells in the CPU tier for this fit
    // (experimental, 30nov2026): reducedpcgsplit(on|off), else the Stata global
    // XHDFE_REDUCED_PCG_SPLIT (0 off, 1 on). Undecided leaves the plugin's
    // process default (the environment variable XHDFE_REDUCED_PCG_SPLIT, else
    // off). Validated here, like reducedpcg().
    local reduced_pcg_split_request ""
    if (`"`reducedpcgsplit'"' != "") {
        local reduced_pcg_split_request = lower(strtrim(`"`reducedpcgsplit'"'))
        if (!inlist(`"`reduced_pcg_split_request'"', "on", "off")) {
            di as err "reducedpcgsplit() must be on or off"
            exit 198
        }
    }
    else if (`inherit_globals' & !inlist("`rt_src_reduced_pcg_split'", "1", "2")) {
        if (`"${XHDFE_REDUCED_PCG_SPLIT}"' == "0") local reduced_pcg_split_request "off"
        else if (`"${XHDFE_REDUCED_PCG_SPLIT}"' == "1") local reduced_pcg_split_request "on"
    }
    // The CPU tier's operator by runs of consecutive periods for this fit
    // (15dec2026): reducedpcgruns(on|off), else optsettings(reduced_pcg_runs()),
    // which the plugin reads, else the Stata global XHDFE_REDUCED_PCG_RUNS (0
    // off, 1 on), else the plugin's built-in value (on). No environment variable
    // takes part. Validated here, like reducedpcg().
    local reduced_pcg_runs_request ""
    if (`"`reducedpcgruns'"' != "") {
        local reduced_pcg_runs_request = lower(strtrim(`"`reducedpcgruns'"'))
        if (!inlist(`"`reduced_pcg_runs_request'"', "on", "off")) {
            di as err "reducedpcgruns() must be on or off"
            exit 198
        }
    }
    else if (`inherit_globals' & !inlist("`rt_src_reduced_pcg_runs'", "1", "2")) {
        if (`"${XHDFE_REDUCED_PCG_RUNS}"' == "0") local reduced_pcg_runs_request "off"
        else if (`"${XHDFE_REDUCED_PCG_RUNS}"' == "1") local reduced_pcg_runs_request "on"
    }
    // The device PCG controller of the CUDA tier for this fit (2.37.1): reducedpcgdevice(on|off),
    // else the Stata global XHDFE_READY_RESIDENT_TEST (device or 1 on, off or 0 off). Undecided
    // leaves the plugin's process value (the environment variable XHDFE_READY_RESIDENT_TEST) and, without
    // it, the choice to the plugin, which uses the controller where the problem is eligible.
    local reduced_pcg_device_request ""
    if (`"`reducedpcgdevice'"' != "") {
        local reduced_pcg_device_request = lower(strtrim(`"`reducedpcgdevice'"'))
        if (!inlist(`"`reduced_pcg_device_request'"', "on", "off")) {
            di as err "reducedpcgdevice() must be on or off"
            exit 198
        }
    }
    else if (`inherit_globals' & !inlist("`rt_src_ready_resident_test'", "1", "2")) {
        if (inlist(`"${XHDFE_READY_RESIDENT_TEST}"', "device", "1")) local reduced_pcg_device_request "on"
        else if (inlist(`"${XHDFE_READY_RESIDENT_TEST}"', "off", "0")) local reduced_pcg_device_request "off"
    }
    // The tiled normal equations of the OLS moments for this fit (2.37.1): tilednormal(on|off),
    // else the Stata global XHDFE_ORIGINAL_NORMAL_TILED (1 on, 0 off). Undecided leaves the
    // plugin's process value (the environment variable XHDFE_ORIGINAL_NORMAL_TILED, else on).
    local tiled_normal_request ""
    if (`"`tilednormal'"' != "") {
        local tiled_normal_request = lower(strtrim(`"`tilednormal'"'))
        if (!inlist(`"`tiled_normal_request'"', "on", "off")) {
            di as err "tilednormal() must be on or off"
            exit 198
        }
    }
    else if (`inherit_globals' & !inlist("`rt_src_original_normal_tiled'", "1", "2")) {
        if (`"${XHDFE_ORIGINAL_NORMAL_TILED}"' == "1") local tiled_normal_request "on"
        else if (`"${XHDFE_ORIGINAL_NORMAL_TILED}"' == "0") local tiled_normal_request "off"
    }
    // The acceptance of a stalled CG stage's iterate in the CUDA heterogeneous-slope continuation for
    // this fit (2.38.1): slopecgaccept(on|off), else the Stata global XHDFE_SLOPE_CG_ACCEPT (1 or on,
    // 0 or off). Undecided leaves the plugin's process value (the environment variable
    // XHDFE_CUDA_SLOPE_CG_ACCEPT, 0 off, else on).
    local slope_cg_accept_request ""
    if (`"`slopecgaccept'"' != "") {
        local slope_cg_accept_request = lower(strtrim(`"`slopecgaccept'"'))
        if (!inlist(`"`slope_cg_accept_request'"', "on", "off")) {
            di as err "slopecgaccept() must be on or off"
            exit 198
        }
    }
    else if (`inherit_globals' & !inlist("`rt_src_cuda_slope_cg_accept'", "1", "2")) {
        if (inlist(`"${XHDFE_SLOPE_CG_ACCEPT}"', "1", "on")) local slope_cg_accept_request "on"
        else if (inlist(`"${XHDFE_SLOPE_CG_ACCEPT}"', "0", "off")) local slope_cg_accept_request "off"
    }
    // The finer blocks of the tier's segment pass for this fit:
    // reducedpcgfine(auto|#), # from 1 to 8 (1: the blocks of 2.34.2), else the
    // Stata global XHDFE_REDUCED_PCG_APPLY_FINE (auto or 1 to 8; anything else
    // is no request). Undecided leaves the plugin's process value (the
    // environment variable XHDFE_REDUCED_PCG_APPLY_FINE, else the built-in
    // value). Validated here, like reducedpcg().
    local reduced_pcg_fine_request ""
    local reduced_pcg_fine_from ""
    if (`"`reducedpcgfine'"' != "") {
        local reduced_pcg_fine_request = lower(strtrim(`"`reducedpcgfine'"'))
        if (!regexm(`"`reduced_pcg_fine_request'"', "^(auto|[1-8])$")) {
            di as err "reducedpcgfine() must be auto or an integer from 1 to 8"
            exit 198
        }
        local reduced_pcg_fine_from "option"
    }
    else if (`inherit_globals' & !inlist("`rt_src_reduced_pcg_apply_fine'", "1", "2") & ///
        regexm(`"${XHDFE_REDUCED_PCG_APPLY_FINE}"', "^(auto|[1-8])$")) {
        local reduced_pcg_fine_request `"${XHDFE_REDUCED_PCG_APPLY_FINE}"'
        local reduced_pcg_fine_from "global"
    }
    // Retain the distinction between an omitted option and an empty argument.
    foreach opt in slopesolver slopescores slopecsrowner {
        local `opt'_request ""
        if (`"``opt''"' == "") continue
        local value = substr(`"``opt''"', strlen("`opt'") + 2, ///
            strlen(`"``opt''"') - strlen("`opt'") - 2)
        local value = strtrim(`"`value'"')
        if (substr(`"`value'"', 1, 1) == char(34) & substr(`"`value'"', -1, 1) == char(34)) {
            local value = substr(`"`value'"', 2, strlen(`"`value'"') - 2)
        }
        local value = lower(strtrim(`"`value'"'))
        local choices "on|off"
        if ("`opt'" == "slopesolver") local choices "off|schur|network|direct|auto"
        if (!regexm(`"`value'"', "^(`choices')$")) {
            di as err "`opt'() must be `choices'"
            exit 198
        }
        local `opt'_request "`value'"
    }
    local slope_solver_global 0
    local xhdfe_opt_slope_source
    if ("`slopesolver_request'" == "" & inlist("`rt_src_slope_solver'", "1", "2")) {
        local slopesolver_request "`rt_slope_solver'"
        local slope_solver_global = ("`rt_src_slope_solver'" == "2")
        local xhdfe_opt_slope_source "`rt_src_slope_solver'"
    }
    if (`inherit_globals' & "`slopesolver_request'" == "" & regexm(`"${XHDFE_SLOPE_SOLVER}"', "^(off|schur|network|direct|auto)$")) {
        local slopesolver_request `"${XHDFE_SLOPE_SOLVER}"'
        local slope_solver_global 1
    }
    if ("`slopesolver_request'" == "" & "`rt_src_slope_solver'" == "3" & ///
        regexm("`rt_slope_solver'", "^(off|schur|network|direct|auto)$")) {
        local slopesolver_request "`rt_slope_solver'"
        local xhdfe_opt_slope_source 3
    }
    // The factory value (2.40.0): slopesolver(auto) when neither the option, the global nor an
    // XHDFE_EXPERIMENT_SLOPE_* switch of the environment (which the plugin reads only when no mode is passed)
    // requests a mode; such a fit reports e(slope_solver_source) builtin.
    local slope_solver_builtin 0
    if ("`slopesolver_request'" == "") {
        local slope_solver_builtin 1
        foreach switch in direct network schur {
            if ("`rt_experiment_slope_`switch''" == "1") local slope_solver_builtin 0
        }
        if (`slope_solver_builtin') {
            local slopesolver_request "auto"
            local xhdfe_opt_slope_source 0
        }
    }
    // Who touches first the pages the parallel read writes: readpretouch(on)
    // the calling thread, before the parallel pass (2.34.2); readpretouch(off)
    // the readers. Else the Stata global XHDFE_PARALLEL_READ_PRETOUCH (1 on, 0
    // off); undecided leaves the plugin's process value (the environment
    // variable XHDFE_PARALLEL_READ_PRETOUCH, else the built-in value).
    local read_pretouch_request ""
    local read_pretouch_from ""
    if (`"`readpretouch'"' != "") {
        local read_pretouch_request = lower(strtrim(`"`readpretouch'"'))
        if (!inlist(`"`read_pretouch_request'"', "on", "off")) {
            di as err "readpretouch() must be on or off"
            exit 198
        }
        local read_pretouch_from "option"
    }
    else if (`inherit_globals' & !inlist("`rt_src_parallel_read_pretouch'", "1", "2") & ///
        `"${XHDFE_PARALLEL_READ_PRETOUCH}"' == "1") {
        local read_pretouch_request "on"
        local read_pretouch_from "global"
    }
    else if (`inherit_globals' & !inlist("`rt_src_parallel_read_pretouch'", "1", "2") & ///
        `"${XHDFE_PARALLEL_READ_PRETOUCH}"' == "0") {
        local read_pretouch_request "off"
        local read_pretouch_from "global"
    }

    local weightedcpuroute = lower(strtrim(`"`weightedcpuroute'"'))
    if ("`weightedcpuroute'" != "" & !inlist("`weightedcpuroute'", "on", "off")) {
        di as err "weightedcpuroute() must be on or off"
        exit 198
    }
    // The display of a fit with its output suppressed (xhdfe_display):
    // quietdisplay(on), the default, computes the results that ereturn display
    // would leave; quietdisplay(off) runs ereturn display. Validated here, like
    // reducedpcg().
    local quietdisplay = lower(strtrim(`"`quietdisplay'"'))
    if (!inlist(`"`quietdisplay'"', "", "on", "off")) {
        di as err "quietdisplay() must be on or off"
        exit 198
    }
    // level() is read as a real number (default c(level)) and its text is handed
    // to the cilevel options of xhdfe_display and estat firststage, which
    // accept at most two decimals: hand over the shortest text of the number
    // typed (99.9, not the 99.90000000000001 that syntax can leave), so that
    // cilevel judges that number as Stata's estimation commands do.
    local level = strtrim(string(`level', "%15.0g"))
    // Validate display options before any previous result column can be emptied.
    _xhdfe_table_options, level(`level') `notable' `citype' `abbrev' `noabbrev' `cnsreport' `nocnsreport' ///
        `fullcnsreport' `allbaselevels' `noallbaselevels' `baselevels' `nobaselevels' `noci' `nopvalues' ///
        `coeflegend' `selegend' `coding' `versus' `compare'

    // Validate formats before estimating or displaying any fit statistics.
    if (`fvwrap' < 0) {
        di as err "fvwrap() must be a nonnegative integer"
        exit 198
    }
    if ("`constant'" != "" & "`noconstant'" != "") {
        di as err "constant and noconstant may not be combined"
        exit 198
    }
    foreach fmt in cformat pformat sformat {
        if ("``fmt''" != "") confirm numeric format ``fmt''
    }

    local unsupported_het_slopes_msg ///
        "continuous interactions are supported as absorbed heterogeneous slopes only; use absorb(fe#c.x) or absorb(fe##c.x)"

    // Options of reghdfe that change nothing here take the values that reghdfe
    // takes, in any case: the words of technique(), the names of the others from
    // their first letter, and the short words cg, sd and off.
    local technique_words map lsmr lsqr
    local transform_names cimmino kaczmarz symmetric_kaczmarz rand_kaczmarz
    local acceleration_names conjugate_gradient steepest_descent aitken none
    local acceleration_words cg sd off
    local preconditioner_names none diagonal block_diagonal
    local preconditioner_words off
    foreach opt in technique transform acceleration preconditioner {
        gettoken value rest : `opt'
        local value = lower(`"`value'"')
        local known : list value in `opt'_words
        foreach name of local `opt'_names {
            if (substr("`name'", 1, strlen(`"`value'"')) == `"`value'"') local known 1
        }
        if (strtrim(`"`value'`rest'"') != "" & (!`known' | strtrim(`"`rest'"') != "")) {
            di as err `"`opt'(``opt'') is not valid: it takes ``opt'_names' ``opt'_words'"'
            exit 198
        }
    }
    if (!inlist(lower(strtrim(`"`aggregation'"')), "", "mean", "sum", "average", "avg")) {
        di as err `"aggregation(`aggregation') is not valid: it takes mean (average, avg) or sum"'
        exit 198
    }

    local compat_ignored
    if ("`noabsorb'" != "" & "`absorb'" != "") {
        // As in reghdfe: absorb() decides, and noabsorb adds nothing.
        local compat_ignored noabsorb
        local noabsorb
    }
    if ("`timeit'" != "") local compat_ignored "`compat_ignored' timeit"
    if (`verbose' >= 0) local compat_ignored "`compat_ignored' verbose(`verbose')"
    if ("`technique'" != "") local compat_ignored `"`compat_ignored' technique(`technique')"'
    if ("`acceleration'" != "") local compat_ignored `"`compat_ignored' acceleration(`acceleration')"'
    if (`start_given') local compat_ignored "`compat_ignored' accel_start(`accel_start')"
    if (`freq_given') local compat_ignored "`compat_ignored' accel_freq(`accel_freq')"
    if ("`transform'" != "") local compat_ignored `"`compat_ignored' transform(`transform')"'
    if ("`preconditioner'" != "") local compat_ignored `"`compat_ignored' preconditioner(`preconditioner')"'
    if ("`prune'" != "") local compat_ignored "`compat_ignored' prune"
    if ("`fastregress'" != "") local compat_ignored "`compat_ignored' fastregress"
    if (`poolsize' > 0) local compat_ignored "`compat_ignored' poolsize(`poolsize')"
    if ("`compact'" != "") local compat_ignored "`compat_ignored' compact"
    if (`version' > 0) local compat_ignored "`compat_ignored' version(`version')"
    // As typed: parallel("2", cores(2)) and parallel(2, tmp_path("a path")) keep their inner quotes.
    mata: st_local("parallel", strtrim(st_local("parallel")))
    if (`"`parallel'"' != "") local compat_ignored `"`compat_ignored' parallel(`parallel')"'

    // i() is an alias of individual() (reghdfe-style shorthand).
    if ("`i'" != "") {
        if ("`individual'" != "") {
            di as err "specify either i() or individual(), not both"
            exit 198
        }
        local individual "`i'"
    }

    // Parse y and X.
    gettoken depvar indepvars_raw : varlist

    // Parse absorb() allowing reghdfe-style suboptions (e.g., absorb(..., savefe)).
    local absorb_list
    local absorb_ordered            // the term, as in e(absvars): id, a#b, id##c.x, id#c.x, id#2.v
    local absorb_labels             // its alias, or the term
    local absorb_aliases            // the alias, or .
    local absorb_kinds              // cat or slope
    local absorb_carriers           // the identifier or interaction whose cells it has: id, a#b
    local absorb_slopes             // c.x, c.L.x, 2.v, or .
    local absorb_slopevars          // the variable that holds the slope, or .
    local absorb_slopeintercepts    // 1 when the slope comes with the intercepts of its cells, 0 without, .
    local absorb_shares             // 1 when an earlier slope of the same fe##c.(x z) has the intercepts
    local absorb_effectids          // the effect as written, common to the slopes of fe##c.(x z)
    local absorb_slopenumbers       // the order of the slope in that effect
    local absorb_effects 0
    local report_carriers           // one per declared block, before the individual is moved
    local grouped_absorb 0
    local joined_slopes 0
    local absorb_markvars
    // Components whose categorical levels (and hence main effects) are absorbed.
    // Sample marking also needs the group of a slope-only term and its slope.
    local absorb_omitvars
    local absorb_subopts
    // Temporaries read as slopes: those of L.x and of the indicator 2.v.
    local absorb_temp_terms
    local absorb_temp_vars
    local firststage_absorb
    local savefe_absorb 0
    local cluster_raw
    local cluster_ordered
    local cluster_markvars
    local cluster_display
    local cluster_list
    if ("`absorb'" != "") {
        local absorb_raw = strtrim("`absorb'")
        local absorb_vars "`absorb_raw'"
        local absorb_opts ""
        if (strpos("`absorb_raw'", ",") > 0) {
            gettoken absorb_vars absorb_opts : absorb_raw, parse(",")
            local absorb_vars = strtrim("`absorb_vars'")
            local absorb_opts : subinstr local absorb_opts "," "", all
            local absorb_opts = strtrim("`absorb_opts'")
        }
        if ("`absorb_vars'" != "") {
            // Spaces around the = of name=term do not separate terms.
            while (strpos("`absorb_vars'", " =") | strpos("`absorb_vars'", "= ")) {
                local absorb_vars : subinstr local absorb_vars " =" "=", all
                local absorb_vars : subinstr local absorb_vars "= " "=", all
            }
            // One pass per term as written, with its parentheses bound: fe##c.(x z) is one term with two slopes. The
            // lists absorb_* have one entry per absorbed dimension: an identifier, an interaction, or one slope
            // variable of a term, the first slope with the intercepts of the term when it has them.
            local absorb_pending "`absorb_vars'"
            while ("`absorb_pending'" != "") {
                gettoken tok absorb_pending : absorb_pending, bind
                local tok = strtrim("`tok'")
                if ("`tok'" == "") continue

                local alias ""
                local body "`tok'"
                if (strpos("`tok'", "=") > 0) {
                    gettoken alias body : tok, parse("=")
                    local alias = strtrim("`alias'")
                    local body : subinstr local body "=" "", all
                    local body = strtrim("`body'")
                    if ("`alias'" == "" | "`body'" == "") {
                        di as err "invalid absorb() alias specification: `tok'"
                        exit 198
                    }
                    capture confirm name `alias'
                    if (_rc) {
                        di as err "absorb() alias `alias' is not a valid name"
                        exit 198
                    }
                }

                // g#c.z is a group-specific slope and g##c.z a joint group intercept plus group-specific slope;
                // a#b and a##b are one effect per cell, and a#b#c.z and a#b##c.z slopes over those cells.
                _xhdfe_absorb_term "`body'" "`reghdfecompat'"
                local absorb_markvars : list absorb_markvars | term_vars
                if ("`term_slopes'" == "" | `term_intercept') local absorb_omitvars : list absorb_omitvars | term_vars
                local carriers "`term_vars'"
                if (`term_interacts') local carriers : subinstr local carriers " " "#", all
                if ("`reghdfecompat'" != "") {
                    if (`term_grouped' | `term_joined') {
                        // One quoted entry per block, even with spaces inside it.
                        local report_carriers `"`report_carriers' "`body'""'
                        if (`term_grouped') local grouped_absorb 1
                        if (`term_joined') local joined_slopes 1
                    }
                    else {
                        if (`term_interacts') local report_vars : subinstr local report_vars " " "#", all
                        local report_carriers `"`report_carriers' `report_vars'"'
                    }
                }
                // Replay the expanded terms before materialising time-series or
                // indicator slopes. Keep slopes together to share their intercepts.
                if ("`endogenous'" != "") {
                    local replay_term "`carriers'"
                    if ("`term_slopes'" != "") {
                        local replay_slopes : list retokenize term_slopes
                        if (wordcount("`replay_slopes'") > 1) local replay_slopes "(`replay_slopes')"
                        local join = cond(`term_intercept', "##", "#")
                        local replay_term "`carriers'`join'`replay_slopes'"
                    }
                    local firststage_absorb "`firststage_absorb' `replay_term'"
                }
                local carrier_count : word count `carriers'
                if ("`alias'" != "" & `carrier_count' > 1) {
                    di as err "absorb() alias `alias' would name `carrier_count' fixed effects: `body'"
                    exit 198
                }
                if ("`term_slopes'" == "") local term_slopes "."

                foreach carrier of local carriers {
                    local ++absorb_effects
                    local slope_number 0
                    foreach slope of local term_slopes {
                        local ++slope_number
                        local kind cat
                        local slope_var "."
                        local has_intercept "."
                        local entry "`carrier'"
                        if ("`slope'" != ".") {
                            local kind slope
                            local has_intercept = `term_intercept' & `slope_number' == 1
                            local entry = "`carrier'" + cond(`has_intercept', "##", "#") + "`slope'"
                            // The variable to read: x for c.x, a temporary for c.L.x and for the indicator 2.v.
                            local pos : list posof "`slope'" in absorb_temp_terms
                            if (`pos') local slope_var : word `pos' of `absorb_temp_vars'
                            else if (regexm("`slope'", "^c[.]([^.]+)$")) local slope_var = regexs(1)
                            else {
                                if (substr("`slope'", 1, 2) == "c.") {
                                    quietly tsrevar `=substr("`slope'", 3, .)'
                                    local slope_var "`r(varlist)'"
                                }
                                else {
                                    gettoken slope_level slope_levels_of : slope, parse(".")
                                    local slope_levels_of = substr("`slope_levels_of'", 2, .)
                                    tempvar slope_var
                                    quietly generate byte `slope_var' = (`slope_levels_of' == `slope_level') if !missing(`slope_levels_of')
                                }
                                local absorb_temp_terms "`absorb_temp_terms' `slope'"
                                local absorb_temp_vars "`absorb_temp_vars' `slope_var'"
                            }
                            local absorb_markvars : list absorb_markvars | slope_var
                        }

                        local label "`entry'"
                        if ("`alias'" != "" & `slope_number' == 1) local label "`alias'"
                        if ("`has_intercept'" == "1") local slope_owner_`absorb_effects' "`entry'"
                        local pos : list posof "`entry'" in absorb_ordered
                        if (`pos') {
                            local existing_label : word `pos' of `absorb_labels'
                            if ("`alias'" != "" & "`existing_label'" != "`label'") {
                                di as err "absorb() alias `alias' conflicts with existing alias `existing_label'"
                                exit 198
                            }
                            continue
                        }
                        local absorb_ordered "`absorb_ordered' `entry'"
                        local absorb_labels "`absorb_labels' `label'"
                        local absorb_aliases = "`absorb_aliases' " + cond("`alias'" != "", "`alias'", ".")
                        local absorb_kinds "`absorb_kinds' `kind'"
                        local absorb_carriers "`absorb_carriers' `carrier'"
                        local absorb_slopes "`absorb_slopes' `slope'"
                        local absorb_slopevars "`absorb_slopevars' `slope_var'"
                        local absorb_slopeintercepts "`absorb_slopeintercepts' `has_intercept'"
                        local absorb_effectids "`absorb_effectids' `absorb_effects'"
                        local absorb_slopenumbers "`absorb_slopenumbers' `slope_number'"
                        local absorb_shares = "`absorb_shares' " + string(`term_intercept' & `slope_number' > 1)
                    }
                }
            }
        }
        local absorb_subopts "`absorb_opts'"
    }
    local absorb_replace 0
    if ("`absorb_subopts'" != "") {
        local absorb_subopts_clean : subinstr local absorb_subopts "," " " , all
        local absorb_subopts_clean = strtrim("`absorb_subopts_clean'")
        foreach tok of local absorb_subopts_clean {
            local tok_l = lower("`tok'")
            local tok_n = strlen("`tok_l'")
            if (inlist("`tok_l'", "save", "savef", "savefe", substr("generate", 1, `tok_n'))) {
                local savefe_absorb 1
            }
            else if ("`tok_l'" == "replace") local absorb_replace 1
            else if (`tok_n' < 3 | "`tok_l'" != substr("noisily", 1, `tok_n')) {
                di as err "unsupported absorb() suboption: `tok'"
                exit 198
            }
        }
    }
    if (`savefe_absorb' & "`absorb_ordered'" == "") {
        di as err "absorb(..., savefe) requires at least one fixed effect variable"
        exit 198
    }

    // Keep a declared individual in the sample checks, even when the
    // compatibility mode uses only the explicitly absorbed effects.
    local unabsorbed_individual 0
    if ("`individual'" != "") {
        if ("`group'" == "") {
            di as err "option individual() requires option group()"
            exit 198
        }
        local individual_pos : list posof "`individual'" in absorb_ordered
        if (!`individual_pos' & "`reghdfecompat'" != "") local unabsorbed_individual 1
        else if (!`individual_pos') {
            local ++absorb_effects
            local absorb_ordered "`absorb_ordered' `individual'"
            if ("`reghdfecompat'" != "") local report_carriers `"`report_carriers' `individual'"'
            local individual_pos : word count `absorb_ordered'
            local absorb_labels "`absorb_labels' `individual'"
            local absorb_aliases "`absorb_aliases' ."
            local absorb_kinds "`absorb_kinds' cat"
            local absorb_carriers "`absorb_carriers' `individual'"
            local absorb_slopes "`absorb_slopes' ."
            local absorb_slopevars "`absorb_slopevars' ."
            local absorb_slopeintercepts "`absorb_slopeintercepts' ."
            local absorb_effectids "`absorb_effectids' `absorb_effects'"
            local absorb_slopenumbers "`absorb_slopenumbers' 1"
            local absorb_shares "`absorb_shares' 0"
            local absorb_markvars : list absorb_markvars | individual
            local absorb_omitvars : list absorb_omitvars | individual
        }
        if (`individual_pos') {
            foreach field in ordered labels aliases kinds carriers slopes slopevars slopeintercepts effectids slopenumbers shares {
                local idx 0
                local kept ""
                foreach item of local absorb_`field' {
                    local ++idx
                    if (`idx' == `individual_pos') local moved "`item'"
                    else local kept "`kept' `item'"
                }
                local absorb_`field' "`kept' `moved'"
            }
        }
    }

    // Default aggregation for group() mode.
    if ("`aggregation'" == "") {
        local aggregation "mean"
    }

    // IV / instruments.
    local ninst : word count `instruments'
    local nendog : word count `endogenous'
    if ("`first'`ffirst'" != "" & `nendog' == 0) {
        di as err "first and ffirst require endogenous() and instruments()"
        exit 198
    }
    if (`ninst' > 0 | `nendog' > 0) {
        local has_fv = (strpos("`indepvars_raw'", ".") > 0) | (strpos("`indepvars_raw'", "#") > 0)
        if (`has_fv') {
            di as err "factor-variable operators (i., c., #) are not supported with IV/instruments yet"
            exit 198
        }
        if (`ninst' == 0 | `nendog' == 0) {
            di as err "options endogenous() and instruments() must be specified together"
            exit 198
        }
        if ("`group'" != "") {
            di as err "group()/individual() mode does not support IV/instruments"
            exit 198
        }
        local endogenous_idx
        foreach v of varlist `endogenous' {
            local pos : list posof "`v'" in indepvars_raw
            if (`pos' == 0) {
                di as err "endogenous variable `v' must be among regressors"
                exit 198
            }
            local idx0 = `pos' - 1
            if ("`endogenous_idx'" == "") local endogenous_idx "`idx0'"
            else local endogenous_idx "`endogenous_idx',`idx0'"
        }

        // Included exogenous regressors already enter the native instrument
        // matrix. Do not absorb them a second time as excluded instruments:
        // independently rounded CUDA columns can create a spurious direction.
        local exogenous : list indepvars_raw - endogenous
        local instruments : list instruments - exogenous
        local ninst : word count `instruments'
        if (`ninst' == 0) {
            di as err "IV model requires at least one excluded instrument"
            exit 198
        }
    }

    // Determine SE type.
    local vce_given 0
    local se_type "unadjusted"
    local dkraay_bw -1
    local dkraay_timevar
    if ("`vce'" != "") {
        local vce_given 1
        if ("`robust'" != "" | "`cluster'" != "") {
            di as err "specify either vce() or robust/cluster(), not both"
            exit 198
        }
        local vce_clean = strtrim("`vce'")
        gettoken vce_key vce_rest : vce_clean
        local vce_key = lower("`vce_key'")
        local vce_width = strlen("`vce_key'")
        if (inlist("`vce_key'", "hc1", substr("robust", 1, `vce_width'))) {
            local se_type "robust"
        }
        else if (inlist("`vce_key'", "ols", "homoskedastic", "classical", "conventional") | ///
            (`vce_width' > 1 & "`vce_key'" == substr("unadjusted", 1, `vce_width'))) {
            local se_type "unadjusted"
        }
        else if (inlist("`vce_key'", "dk", "dkr", "dkra", "dkraa", "dkraay")) {
            local se_type "cluster"
            local dkraay_bw 0
            local vce_rest = strtrim("`vce_rest'")
            if ("`vce_rest'" != "") {
                capture confirm integer number `vce_rest'
                if (_rc) {
                    di as err "vce(dkraay #): bandwidth must be a positive integer"
                    exit 198
                }
                if (`vce_rest' < 1 | `vce_rest' > 2147483647) {
                    di as err "vce(dkraay #): bandwidth must be between 1 and 2147483647"
                    exit 198
                }
                local dkraay_bw `vce_rest'
            }
            local dkraay_timevar "`_dta[_TStvar]'"
            if ("`dkraay_timevar'" == "") {
                di as err "vce(dkraay) requires tsset or xtset with a time variable"
                exit 198
            }
            confirm numeric variable `dkraay_timevar', exact
            local cluster_raw "`dkraay_timevar'"
        }
        else if (inlist("`vce_key'", "cl", "clu", "clus", "clust", "cluste", "cluster", "clustered")) {
            local se_type "cluster"
            local vce_rest = strtrim("`vce_rest'")
            if ("`vce_rest'" == "") {
                di as err "vce(cluster ...) requires one or more cluster variables"
                exit 198
            }
            local cluster_raw "`vce_rest'"
        }
        else {
            di as err "unsupported vce(): `vce'"
            exit 198
        }
    }
    else {
        // Backwards-compatible robust/cluster options; default is unadjusted.
        if ("`robust'" != "") {
            local se_type "robust"
        }
        if ("`cluster'" != "") {
            local se_type "cluster"
            local cluster_raw "`cluster'"
        }
    }

    // Parse cluster variables, allowing interactions like var1#var2.
    local joint_margins
    if ("`cluster_raw'" != "") {
        local cluster_vars = strtrim("`cluster_raw'")
        // A plain blank: the regular expressions of Stata 17 and earlier have no [:space:].
        if (regexm("`cluster_vars'", "(^| )([cC][.]|[iI][.]([(]|[cC][.]))")) {
            _xhdfe_cluster_terms `="`reghdfecompat'" != ""' `cluster_vars'
        }
        foreach tok of local cluster_vars {
            local tok = strtrim("`tok'")
            if ("`tok'" == "") continue

            local include_main 0
            if (strpos("`tok'", "##") > 0) local include_main 1
            local joint = `include_main' & "`reghdfecompat'" != ""
            local tok_clean : subinstr local tok "##" "#", all
            if (strpos("`tok_clean'", "#") > 0) {
                local parts
                local rest "`tok_clean'"
                local label
                local separator
                if (`joint') local rest "`tok'"
                while ("`rest'" != "") {
                    gettoken part rest : rest, parse("#")
                    if ("`part'" == "#") {
                        local separator "`separator'#"
                        continue
                    }
                    local clean "`part'"
                    if (substr("`clean'", 1, 2) == "c.") {
                        di as err "`unsupported_het_slopes_msg'"
                        exit 198
                    }
                    _xhdfe_fv_identifier clean "`clean'"
                    unab clean_list : `clean'
                    local clean_count : word count `clean_list'
                    if (`clean_count' != 1) {
                        di as err "cluster() interaction component `clean' is ambiguous"
                        exit 198
                    }
                    local clean : word 1 of `clean_list'
                    local parts "`parts' `clean'"
                    local label "`label'`separator'`clean'"
                    local separator
                }
                local nparts : word count `parts'
                if (`nparts' < 2) {
                    di as err "cluster() interactions must have at least two components"
                    exit 198
                }
                if (`include_main' & !`joint' & `nparts' > 2) {
                    di as err "cluster() ## interactions with more than two components are not supported; list the cluster dimensions explicitly"
                    exit 198
                }

                foreach component of local parts {
                    local pos : list posof "`component'" in cluster_markvars
                    if (`pos' == 0) local cluster_markvars "`cluster_markvars' `component'"
                    if (`include_main' & !`joint') {
                        local pos : list posof "`component'" in cluster_ordered
                        if (`pos' == 0) {
                            local cluster_ordered "`cluster_ordered' `component'"
                            local cluster_display "`cluster_display' `component'"
                        }
                    }
                }

                local parts = strtrim("`parts'")
                local inter_token : subinstr local parts " " "#", all
                // Use the physical name for grouping, deduplication and IV
                // refits. Keep the first spelling in the published names.
                if (`joint') local joint_margins : list joint_margins | parts
                else local label "`inter_token'"
                local pos : list posof "`inter_token'" in cluster_ordered
                if (`pos' == 0) {
                    local cluster_ordered "`cluster_ordered' `inter_token'"
                    local cluster_display "`cluster_display' `label'"
                }
            }
            else {
                local clean "`tok'"
                _xhdfe_fv_identifier clean "`clean'"
                // id* is one cluster dimension per variable.
                unab clean_list : `clean'
                foreach clean of local clean_list {
                    local pos : list posof "`clean'" in cluster_ordered
                    if (`pos' == 0) {
                        local cluster_ordered "`cluster_ordered' `clean'"
                        local cluster_display "`cluster_display' `clean'"
                    }
                    local pos : list posof "`clean'" in cluster_markvars
                    if (`pos' == 0) local cluster_markvars "`cluster_markvars' `clean'"
                }
            }
        }
    }
    if ("`cluster_ordered'" == "" & "`cluster_markvars'" != "") {
        local cluster_ordered "`cluster_markvars'"
    }
    if ("`cluster_display'" == "" & "`cluster_ordered'" != "") {
        local cluster_display "`cluster_ordered'"
    }
    if ("`joint_margins'" != "") {
        local suppressed : list joint_margins - cluster_ordered
        if ("`suppressed'" != "") local reghdfe_changes `reghdfe_changes' cluster_interaction
    }
    if (`grouped_absorb') local reghdfe_changes `reghdfe_changes' absorb_parentheses
    if (`joined_slopes') local reghdfe_changes `reghdfe_changes' absorb_slopes

    // Weights.
    local has_weight 0
    local wvar
    if ("`weight'" != "") {
        local has_weight 1
        local wvar : subinstr local exp "=" "", all
        // The weight variable by its full name before any list of inputs is built: an
        // abbreviation (with varabbrev on) would escape the protection of the outputs.
        // A weight that is not one variable keeps its text and fails as before.
        capture unab wvar_full : `wvar', max(1)
        if (!_rc) local wvar "`wvar_full'"
        if (!inlist("`weight'", "aweight", "fweight", "pweight", "iweight")) {
            di as err "unsupported weight type: `weight'"
            exit 198
        }
        // For pweights, Stata typically uses robust inference.
        if ("`weight'" == "pweight" & "`cluster_raw'" == "" & `vce_given' == 0) {
            local se_type "robust"
        }
        if ("`weight'" == "pweight" & `vce_given' & "`se_type'" == "unadjusted") {
            di as err "pweights are not allowed with vce(unadjusted)"
            exit 198
        }
    }

    // 1 = whole frame, 2 = select by a native if/in marker. Do not defer
    // missing-value checks for any path that needs a clean sample earlier.
    // Weights, instruments and stored results do not: mark refuses an invalid
    // weight here, before an output is touched, and the plugin checks every
    // value it reads and asks for the markers before it estimates or writes.
    local checked_path 0
    local restricted = (`"`if'`in'"' != "")
    local checked_scope_reason "scope"
    if ("`checkedread'" == "off") local checked_scope_reason "off"
    else if (`numthreads' == 1) local checked_scope_reason "numthreads_one"
    else if (_N < 250000) local checked_scope_reason "min_rows"
    else if (`restricted' & "`checkedread'" != "on") local checked_scope_reason "sample_restriction"
    else if ("`weight'" == "iweight" | (`has_weight' & "`wvar_full'" == "")) local checked_scope_reason "weights"
    else if ("`group'`individual'" != "") local checked_scope_reason "group_individual"
    else if (`dkraay_bw' >= 0) local checked_scope_reason "dkraay"
    else if (strpos("`varlist' `endogenous' `instruments'", ".") | strpos("`varlist'", "#") | ///
        strpos("`absorb_ordered'`cluster_ordered'", "#") | ///
        strpos("`absorb_kinds'", "slope")) local checked_scope_reason "expanded_or_slope_variables"
    if ("`checked_scope_reason'" == "scope") {
        local read_inputs "`varlist' `absorb_markvars' `cluster_markvars' `wvar' `endogenous' `instruments'"
        local read_inputs : list uniq read_inputs
        local read_count : word count `read_inputs'
        if (_N * `read_count' >= 2000000) {
            local checked_path = 1 + `restricted'
            local checked_scope_reason "candidate"
        }
        else local checked_scope_reason "min_values"
        foreach v in `absorb_markvars' `cluster_markvars' {
            local read_type : type `v'
            if (substr("`read_type'",1,3)=="str") {
                local checked_path 0
                local checked_scope_reason "string_identifier"
            }
        }
    }
    if (`checked_path' == 1) {
        tempvar touse
        if (`has_weight') mark `touse' [`weight'=`wvar']
        // The unweighted sample marker follows the idiom in Leo Liu's fixreg.
        else marksample touse, novarlist
    }
    else if (`checked_path' == 2) marksample touse, novarlist
    else marksample touse, strok
    // The condition has been evaluated: the earlier results that it could read
    // (see xhdfe) go now.
    if ("`ram_prepare'"=="") ereturn clear
    // The plugin reads variables; retain the public FV/TS response expression
    // for e(depvar) and materialise only its numeric input.
    local responsevar "`depvar'"
    if (strpos("`depvar'", ".") | strpos("`depvar'", "#")) {
        quietly fvrevar `depvar' if `touse'
        local responsevar "`r(varlist)'"
        local response_count : word count `responsevar'
        if (`response_count' != 1) {
            di as err "the dependent variable must expand to one variable"
            exit 198
        }
    }
    local markvars_raw "`absorb_markvars' `cluster_markvars' `wvar' `group' `individual' `endogenous' `instruments'"
    local markvars
    foreach v of local markvars_raw {
        local pos : list posof "`v'" in markvars
        if (`pos' == 0) local markvars "`markvars' `v'"
    }
    // Keep string absorb()/cluster()/group()/individual() variables in sample marking.
    if (!`checked_path') markout `touse' `markvars', strok
    if ("`weight'" == "iweight") {
        quietly count if `touse' & `wvar' < 0
        if (r(N) > 0) {
            di as err "negative importance weights are not supported"
            exit 198
        }
    }
    if (`has_weight' & !`checked_path') {
        quietly replace `touse' = 0 if `wvar' <= 0 | missing(`wvar')
    }
    tempname iw_sum_full
    scalar `iw_sum_full' = .
    if ("`group'" == "" & "`weight'" == "iweight" & "`se_type'" == "unadjusted") {
        quietly summarize `wvar' if `touse', meanonly
        if (r(N) == 1) error 2001
        scalar `iw_sum_full' = r(sum)
    }
    if (`__xhdfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=sample_marking ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }

    // Build interaction fixed effects after the estimation sample is defined: one identifier per interaction, common to
    // its level effect and its slopes.
    local absorb_display ""
    local absorb_list ""
    local cell_terms ""
    local cell_ids ""
    local idx = 0
    foreach entry of local absorb_ordered {
        local ++idx
        local label : word `idx' of `absorb_labels'
        local alias_name : word `idx' of `absorb_aliases'
        local kind : word `idx' of `absorb_kinds'
        local carrier : word `idx' of `absorb_carriers'
        if (`savefe_absorb' & "`alias_name'" == "`entry'") {
            di as err "variable `alias_name' already defined"
            exit 110
        }
        if ("`kind'" == "cat" & !inlist("`alias_name'", ".", "`entry'") & !`absorb_replace') confirm new variable `alias_name'
        local cells "`carrier'"
        if (strpos("`carrier'", "#")) {
            local pos : list posof "`carrier'" in cell_terms
            if (`pos') local cells : word `pos' of `cell_ids'
            else {
                local components : subinstr local carrier "#" " ", all
                tempvar cells
                local has_string 0
                foreach component of local components {
                    local component_type : type `component'
                    if (substr("`component_type'", 1, 3) == "str") local has_string 1
                }
                if (`has_string') _xhdfe_string_group `cells' `touse' `components', `grouping_profile'
                else quietly egen long `cells' = group(`components') if `touse'
                local cell_terms "`cell_terms' `carrier'"
                local cell_ids "`cell_ids' `cells'"
            }
        }
        local absorb_list "`absorb_list' `cells'"
        local absorb_display "`absorb_display' `label'"
    }

    // Build interaction cluster variables after the estimation sample is defined.
    local cluster_list ""
    if ("`cluster_ordered'" != "") {
        foreach entry of local cluster_ordered {
            if (strpos("`entry'", "#") > 0) {
                local components : subinstr local entry "#" " ", all
                tempvar clint
                local has_string 0
                foreach component of local components {
                    local component_type : type `component'
                    if (substr("`component_type'", 1, 3) == "str") local has_string 1
                }
                if (`has_string') _xhdfe_string_group `clint' `touse' `components', `grouping_profile'
                else quietly egen long `clint' = group(`components') if `touse'
                local cluster_list "`cluster_list' `clint'"
            }
            else {
                local cluster_list "`cluster_list' `entry'"
            }
        }
    }

    // Encode absorb() and cluster() IDs if needed (string / float / double).
    local nfe 0
    local fe_ids
    local fe_orig
    local fe_raw
    local individual_fe_pos 0
    local individual_id
    local nslope 0
    local slope_absorb_vars
    local slope_fe_map
    local slope_owners
    local has_shared 0
    local slope_intercepts
    local mobility_intercepts 0

    if ("`absorb_list'" != "") {
        local fe_idx = 0
        foreach v of varlist `absorb_list' {
            local ++nfe
            local ++fe_idx
            local fe_label "`v'"
            if ("`absorb_labels'" != "") {
                local fe_label : word `fe_idx' of `absorb_labels'
                if ("`fe_label'" == "") local fe_label "`v'"
            }
            local fe_orig "`fe_orig' `fe_label'"
            local t : type `v'
            local feid "`v'"
            if (substr("`t'", 1, 3) == "str") {
                tempvar feid_tmp
                _xhdfe_string_group `feid_tmp' `touse' `v', `grouping_profile'
                local feid "`feid_tmp'"
            }
            local fe_raw "`fe_raw' `v'"
            local fe_ids "`fe_ids' `feid'"
            local kind : word `fe_idx' of `absorb_kinds'
            local slopeintercept : word `fe_idx' of `absorb_slopeintercepts'
            if ("`kind'" == "cat" | "`slopeintercept'" == "1") local ++mobility_intercepts
            if ("`kind'" == "slope") {
                local slopevar : word `fe_idx' of `absorb_slopevars'
                // 0 the slope alone, 1 with the intercepts of its cells, 2 when an earlier slope of the term has them.
                local shares : word `fe_idx' of `absorb_shares'
                local owner -1
                if (`shares') {
                    local slopeintercept 2
                    local has_shared 1
                    local effect : word `fe_idx' of `absorb_effectids'
                    local key "`slope_owner_`effect''"
                    local pos : list posof "`key'" in absorb_ordered
                    if (`pos' < 1 | `pos' >= `fe_idx') error 498
                    local owner = `pos' - 1
                }
                if (`nslope' == 0) local slope_owners "`owner'"
                else local slope_owners "`slope_owners',`owner'"
                local ++nslope
                local slope_absorb_vars "`slope_absorb_vars' `slopevar'"
                local slope_idx0 = `nfe' - 1
                if ("`slope_fe_map'" == "") local slope_fe_map "`slope_idx0'"
                else local slope_fe_map "`slope_fe_map',`slope_idx0'"
                if ("`slope_intercepts'" == "") local slope_intercepts "`slopeintercept'"
                else local slope_intercepts "`slope_intercepts',`slopeintercept'"
            }
            if ("`individual'" != "" & "`v'" == "`individual'") {
                local individual_id "`feid'"
                local individual_fe_pos `nfe'
            }
        }
    }

    // Map duplicate absorb() id variables (e.g. two slope terms on the same
    // FE) so the plugin reads/dense-codes each distinct variable only once.
    local fe_dup_map
    local fe_has_dup 0
    if (`nfe' > 0) {
        local fe_seen
        foreach f of local fe_ids {
            local dpos : list posof "`f'" in fe_seen
            local dpos0 = `dpos' - 1
            if (`dpos0' >= 0) local fe_has_dup 1
            local fe_dup_map "`fe_dup_map' `dpos0'"
            local fe_seen "`fe_seen' `f'"
        }
    }

    local nclust 0
    local clust_ids
    local cluster_fe_map
    if ("`cluster_list'" != "") {
        foreach v of varlist `cluster_list' {
            local ++nclust
            local clid "`v'"
            local cluster_fe_pos -1

            // Reuse absorb() encodings when the same variable appears in absorb() and cluster().
            local pos : list posof "`v'" in fe_raw
            if (`dkraay_bw' >= 0) {
                // Preserve chronological order, including negative dates. FE
                // encodings may use an order unrelated to the time variable.
                tempvar dkraay_id
                quietly egen long `dkraay_id' = group(`v') if `touse'
                local clid "`dkraay_id'"
            }
            else if (`pos' > 0) {
                local clid : word `pos' of `fe_ids'
                local cluster_fe_pos = `pos' - 1
            }
            else {
                local t : type `v'
                if (substr("`t'", 1, 3) == "str") {
                    tempvar clid_tmp
                    _xhdfe_string_group `clid_tmp' `touse' `v', `grouping_profile'
                    local clid "`clid_tmp'"
                }
            }

            local clust_ids "`clust_ids' `clid'"
            local cluster_fe_map "`cluster_fe_map' `cluster_fe_pos'"
        }
    }
    if (`__xhdfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=fe_cluster_ids ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }

    local group_mode 0
    local has_individual 0
    local group_id
    if ("`group'" != "") {
        local group_mode 1
        local t : type `group'
        tempvar gid
        if (substr("`t'", 1, 3) == "str") {
            _xhdfe_string_group `gid' `touse' `group', `grouping_profile'
        }
        else if (inlist("`t'", "float", "double")) {
            quietly egen long `gid' = group(`group') if `touse'
        }
        else {
            quietly gen long `gid' = `group' if `touse'
        }
        local group_id "`gid'"
    }
    if ("`individual'" != "" & !`unabsorbed_individual') {
        local has_individual 1
        if (`individual_fe_pos' == 0) {
            di as err "internal error: individual() must be present in absorb() list"
            exit 198
        }
    }
    if ("`individual'" != "" & `nslope' > 0) {
        di as err "group()/individual() mode does not support heterogeneous slopes"
        exit 198
    }
    if (`unabsorbed_individual') {
        // The group-only plugin path does not read the individual column.
        // Check the eligible pairs before any output is prepared.
        mata: st_local("pair_error", _xhdfe_pair_error("`group_id'", "`individual'", "`touse'"))
        if ("`pair_error'" != "") {
            di as err "`pair_error'"
            exit 198
        }
    }

    // Option values are validated here, before any output variable is created
    // or reset: an invalid request then leaves the outputs of an earlier fit
    // (residuals, groupvar, saved effects) as they were, as for reducedpcg().

    local convergence = lower(strtrim("`convergence'"))
    if ("`convergence'" == "") local convergence "auto"
    if (inlist("`convergence'", "norm", "norm_change", "current", "xhdfe")) {
        local convergence "normchange"
    }
    if (inlist("`convergence'", "vector", "vectors", "reghdfe-style", "reghdfe_style")) {
        local convergence "reghdfe"
    }
    if (!inlist("`convergence'", "auto", "normchange", "reghdfe", "both")) {
        di as err "convergence() must be auto, normchange, reghdfe, or both"
        exit 198
    }

    // Some Stata versions leave long option defaults empty; enforce defaults here.
    if ("`minparrows'" == "") local minparrows 20000
    if ("`targetrpt'" == "") local targetrpt 0
    if (`numthreads' < 0) {
        di as err "numthreads() must be >= 0"
        exit 198
    }
    if (`defaultthreads' < 0) {
        di as err "defaultthreads() must be >= 0"
        exit 198
    }
    if (`maxthreads' < 0) {
        di as err "maxthreads() must be >= 0"
        exit 198
    }
    if (`minparrows' <= 0) {
        di as err "minparallelrows() must be positive"
        exit 198
    }
    if (`targetrpt' < 0) {
        di as err "targetrowsperthread() must be >= 0"
        exit 198
    }

    local statstyle = lower(strtrim("`statstyle'"))
    if ("`statstyle'" == "") local statstyle "reghdfe"
    if (inlist("`statstyle'", "current", "xhdfe")) local statstyle "legacy"
    if (!inlist("`statstyle'", "reghdfe", "legacy")) {
        di as err "statstyle() must be reghdfe or legacy"
        exit 198
    }

    // SSC (fixest-style) small-sample adjustments: the values for the plugin,
    // empty when not given.
    foreach key in k_adj k_fixef k_exact g_adj g_df t_df {
        local ssc_`key'
    }
    if (`"`ssc'"' != "") _xhdfe_ssc `ssc'

    // The words of dofadjustments() may be shortened as in reghdfe: firstpair
    // from first, pairwise from pair, clusters from cl, continuous from cont.
    // all, none and exact are whole words; the plugin refuses any other.
    local dof_requested
    if ("`dofadjustments'" != "") {
        local dof_words = lower(strtrim("`dofadjustments'"))
        local dof_words : subinstr local dof_words "," " ", all
        foreach word of local dof_words {
            foreach full in firstpair pairwise clusters continuous {
                local shortest = cond("`full'" == "firstpair", 5, cond("`full'" == "clusters", 2, 4))
                if (strlen("`word'") >= `shortest' & strpos("`full'", "`word'") == 1) local word `full'
            }
            local dof_requested `dof_requested' `word'
        }
    }
    // groupvar() holds the mobility groups that firstpair and pairwise count.
    // When dofadjustments() asks for neither there are none to store: as in
    // reghdfe the fit goes on without the variable, here with a note.
    local dof_without_groups none clusters continuous
    if ("`groupvar'" != "" & "`dof_requested'" != "" & "`: list dof_requested - dof_without_groups'" == "") {
        di as txt "(note: groupvar(`groupvar') not created: dofadjustments(`dof_requested') counts no mobility groups)"
        local groupvar
    }
    // Only the standard intercepts form pairs. A shared intercept counts once.
    if ("`groupvar'" != "" & `mobility_intercepts' - `has_individual' < 2) {
        di as txt "(note: groupvar(`groupvar') not created: fewer than two absorbed intercepts)"
        local groupvar
    }

    local tolerance_mode = lower(strtrim("`tolerancemode'"))
    if ("`tolerance_mode'" == "") local tolerance_mode "reghdfe-comparable"
    local tolerance_mode : subinstr local tolerance_mode "_" "-", all
    if (inlist("`tolerance_mode'", "xhdfe", "fast", "current")) local tolerance_mode "xhdfe-fast"
    if (inlist("`tolerance_mode'", "reghdfe", "comparable")) local tolerance_mode "reghdfe-comparable"
    if (inlist("`tolerance_mode'", "strict", "residual-certificate")) local tolerance_mode "strict-residual"
    if (!inlist("`tolerance_mode'", "xhdfe-fast", "reghdfe-comparable", "strict-residual")) {
        di as err "tolerancemode() must be xhdfe-fast, reghdfe-comparable, or strict-residual"
        exit 198
    }

    local gpu_backend ""
    local gpu_backend_source 1
    if ("`gpubackend'" != "") {
        local gpu_backend = lower(strtrim("`gpubackend'"))
        if (!inlist("`gpu_backend'", "cpu", "cuda", "metal")) {
            di as err "gpubackend() must be one of cpu, cuda, or metal"
            exit 198
        }
    }
    else if (inlist("`rt_src_gpu_backend'", "1", "2") & inlist("`rt_gpu_backend'", "cpu", "cuda", "metal")) {
        local gpu_backend "`rt_gpu_backend'"
        local gpu_backend_source "`rt_src_gpu_backend'"
    }
    else if (`inherit_globals' & inlist(strlower(strtrim("${XHDFE_GPU_BACKEND}")), "cpu", "cuda", "metal")) {
        local gpu_backend = strlower(strtrim("${XHDFE_GPU_BACKEND}"))
        local gpu_backend_source 2
    }

    if ("`rcpu'"!="") {
        if (!inlist("`gpu_backend'","","cpu") | ("`rt_src_gpu_backend'"=="1" & "`rt_gpu_backend'"!="cpu")) {
            di as err "rcpu requires gpubackend(cpu)"
            exit 198
        }
        local gpu_backend cpu
        local gpu_backend_source 1
    }
    local mobility_profile ""
    local mobility_profile_mode ""
    if ("`mobfile'" != "") {
        local mobility_profile = strtrim("`mobfile'")
        local mobility_profile_mode "auto"
    }
    if ("`mobilityprofile'" != "") {
        if ("`mobility_profile'" == "") {
            local mobility_profile "xhdfe_mobility_profile.txt"
        }
        local mobility_profile_mode "write"
    }
    if ("`mobility_profile'" != "") {
        // Strip surrounding quotes to avoid passing literal quotes to the plugin.
        if (substr("`mobility_profile'", 1, 1) == `"""' & ///
            substr("`mobility_profile'", strlen("`mobility_profile'"), 1) == `"""') {
            local mobility_profile = substr("`mobility_profile'", 2, ///
                strlen("`mobility_profile'") - 2)
        }
        // The plug-in opens the file with the C library, which does not expand ~.
        if (`"`mobility_profile'"' == "~" | substr(`"`mobility_profile'"', 1, 2) == "~/") {
            local __path_home : env HOME
            if (`"`__path_home'"' != "") local mobility_profile = `"`__path_home'"' + substr(`"`mobility_profile'"', 2, .)
        }
        if (strpos("`mobility_profile'", ";") > 0) {
            di as err "mobilityprofile path cannot contain ';'"
            exit 198
        }
    }

    local absorption_cache ""
    local absorption_cache_mode ""
    if ("`abscachemode'" != "") {
        local absorption_cache_mode = lower(strtrim("`abscachemode'"))
        if (!inlist("`absorption_cache_mode'", "off", "auto", "read", "write")) {
            di as err "absorptioncachemode() must be off, auto, read, or write"
            exit 198
        }
    }
    if ("`absorptioncache'" != "") {
        local absorption_cache = strtrim("`absorptioncache'")
        if ("`absorption_cache_mode'" == "") {
            local absorption_cache_mode "auto"
        }
    }
    if ("`absorption_cache'" != "") {
        // Strip surrounding quotes to avoid passing literal quotes to the plugin.
        if (substr("`absorption_cache'", 1, 1) == `"""' & ///
            substr("`absorption_cache'", strlen("`absorption_cache'"), 1) == `"""') {
            local absorption_cache = substr("`absorption_cache'", 2, ///
                strlen("`absorption_cache'") - 2)
        }
        // The plug-in opens the file with the C library, which does not expand ~.
        if (`"`absorption_cache'"' == "~" | substr(`"`absorption_cache'"', 1, 2) == "~/") {
            local __path_home : env HOME
            if (`"`__path_home'"' != "") local absorption_cache = `"`__path_home'"' + substr(`"`absorption_cache'"', 2, .)
        }
        if (strpos("`absorption_cache'", ";") > 0) {
            di as err "absorptioncache path cannot contain ';'"
            exit 198
        }
    }

    local fe_structure_cache ""
    local fe_structure_cache_mode ""
    if ("`fecachemode'" != "") {
        local fe_structure_cache_mode = lower(strtrim("`fecachemode'"))
        if (!inlist("`fe_structure_cache_mode'", "off", "auto", "read", "write")) {
            di as err "fescachemode() must be off, auto, read, or write"
            exit 198
        }
    }
    if ("`fescache'" != "") {
        local fe_structure_cache = strtrim("`fescache'")
        if ("`fe_structure_cache_mode'" == "") {
            local fe_structure_cache_mode "auto"
        }
    }
    if ("`festructurecache'" != "") {
        if ("`fe_structure_cache'" != "") {
            di as err "festructurecache cannot be combined with fescache()"
            exit 198
        }
        local ado_path ""
        capture findfile xhdfe.ado
        if (!_rc) local ado_path "`r(fn)'"
        local cache_dir ""
        if ("`ado_path'" != "") {
            local cache_dir = substr("`ado_path'", 1, strlen("`ado_path'") - strlen("xhdfe.ado"))
        }
        if ("`cache_dir'" == "") {
            local cache_dir "`c(pwd)'/"
        }
        local fe_structure_cache "`cache_dir'xhdfe_fe_structure_cache.bin"
        if ("`fe_structure_cache_mode'" == "") {
            local fe_structure_cache_mode "auto"
        }
    }
    if ("`fe_structure_cache_mode'" != "" & "`fe_structure_cache'" == "") {
        di as err "fescachemode() requires fescache() or festructurecache"
        exit 198
    }
    if ("`fe_structure_cache'" != "") {
        if (substr("`fe_structure_cache'", 1, 1) == `"""' & ///
            substr("`fe_structure_cache'", strlen("`fe_structure_cache'"), 1) == `"""') {
            local fe_structure_cache = substr("`fe_structure_cache'", 2, ///
                strlen("`fe_structure_cache'") - 2)
        }
        // The plug-in opens the file with the C library, which does not expand ~.
        if (`"`fe_structure_cache'"' == "~" | substr(`"`fe_structure_cache'"', 1, 2) == "~/") {
            local __path_home : env HOME
            if (`"`__path_home'"' != "") local fe_structure_cache = `"`__path_home'"' + substr(`"`fe_structure_cache'"', 2, .)
        }
        if (strpos("`fe_structure_cache'", ";") > 0) {
            di as err "festructurecache path cannot contain ';'"
            exit 198
        }
    }

    // Output variables.
    local store_resid 0
    local resid_var
    if ("`residuals2'" != "" & "`residuals'" != "") {
        di as err "only one of residuals and residuals() may be specified"
        exit 198
    }
    // A slope fit can fail in the solver before it returns the sample size.
    // The unadjusted iweight summary has already checked its row count.
    // Leave unsupported methods, grouped fits and invalid frequencies to the plugin.
    if (`nslope' & !`group_mode' & missing(scalar(`iw_sum_full')) & `maxiter' > 0 & ///
        "`tolerance_mode'" != "strict-residual" & ///
        regexm(lower("`absorptionmethod'"), "^(|auto|gs|gauss[-_]seidel|sym|symmetric|symgs|symmetric[-_]gauss[-_]seidel|jacobi)$")) {
        mata: st_local("one_row", strofreal(_xhdfe_one_row("`touse'")))
        if (`one_row') {
            if ("`weight'" == "fweight") {
                quietly summarize `wvar' if `touse', meanonly
                if (r(max) >= 2^63) {
                    di as err "Frequency weights must be positive integers representable as int64"
                    exit 198
                }
            }
            error 2001
        }
    }
    // The plugin is found, loaded and compared with this ado before the first output variable is dropped or created:
    // a refusal here leaves the data as they were.
    // Bind the plugin to the same directory as the active xhdfe.ado so we do not
    // silently pick up a stale CPU-only plugin from another adopath entry.
    quietly findfile xhdfe.ado
    local plugin_path "`r(fn)'"
    local plugin_path = substr("`plugin_path'", 1, length("`plugin_path'") - length("xhdfe.ado")) + "xhdfe.plugin"
    // `program ... , plugin using()' does not expand a leading ~ the way
    // `confirm file' does, so a tilde'd PLUS dir (the Unix default ~/ado/plus)
    // makes the load fail with r(601). Expand it here so the confirm, the
    // stale-path guard, and the load all see one absolute path. Only "~" or "~/..."
    // (the user's home); "~other" is left as it is.
    if (`"`plugin_path'"' == "~" | substr(`"`plugin_path'"', 1, 2) == "~/") {
        local __plugin_home : env HOME
        if (`"`__plugin_home'"' != "") {
            local plugin_path = `"`__plugin_home'"' + substr(`"`plugin_path'"', 2, .)
        }
    }
    capture confirm file "`plugin_path'"
    if (_rc) {
        di as err "xhdfe.plugin not found next to xhdfe.ado; rebuild the plugin in `plugin_path'"
        exit _rc
    }
    local plugin_prog "__xhdfe_plugin_dispatch"
    if ("$XHDFE_PLUGIN_PATH_INTERNAL" != "" & "$XHDFE_PLUGIN_PATH_INTERNAL" != "`plugin_path'") {
        di as err "xhdfe: the active session is still bound to an older xhdfe.plugin path"
        di as err "xhdfe: restart Stata to use the current one (discard does not unload the plugin)"
        exit 498
    }
    capture program `plugin_prog', plugin using("`plugin_path'")
    local plugin_bind_rc = _rc
    if (`plugin_bind_rc' & `plugin_bind_rc' != 110) {
        di as err "xhdfe.plugin could not be loaded from `plugin_path'"
        exit `plugin_bind_rc'
    }
    global XHDFE_PLUGIN_PATH_INTERNAL "`plugin_path'"
    // The ado and its plugin go together: a plugin of an earlier revision can return numbers that this ado would report as
    // its own. A session keeps the plugin it loaded first, even after the file is replaced and discard.
    if (!`plugin_bind_rc' | `"$XHDFE_PLUGIN_REVISION_INTERNAL"' != `"20270102 `plugin_path'"') {
        local xhdfe_buildinfo_revision
        capture plugin call `plugin_prog', "task=buildinfo"
        if (_rc | "`xhdfe_buildinfo_revision'" != "20270102") {
            di as err "xhdfe: xhdfe.plugin and xhdfe.ado are not of the same revision"
            di as err "xhdfe: restart Stata; if this message returns, install xhdfe again or rebuild the plugin"
            exit 498
        }
        global XHDFE_PLUGIN_REVISION_INTERNAL `"20270102 `plugin_path'"'
    }

    // Each output name enters xhdfe_created_vars (see xhdfe) once it is known to be
    // new, or an output of xhdfe, and before it is created or emptied: a failure from
    // there on, a Break included, drops it; a listed name never created is skipped.
    local xhdfe_created
    // The variables behind the slopes L.x and 2.v of absorb() are inputs too: their
    // temporaries stand in the lists above, so their base names join the texts that
    // protect _reghdfe_resid, __hdfe#__ and the names given in absorb() below.
    local absorb_temp_bases
    if ("`absorb_temp_terms'" != "") {
        quietly fvrevar `absorb_temp_terms', list
        local absorb_temp_bases "`r(varlist)'"
    }
    local fe_inputvars "`varlist' `markvars' `absorb_list' `slope_absorb_vars' `absorb_temp_bases'"
    local qualifier_inputs
    if (`savefe_absorb' & strpos(`"`if'"', "_")) {
        // The qualifier can also use an abbreviated automatic name. Resolve
        // its possible variable names before creating any new columns.
        local words = ustrregexra(`"`if'"', "[^A-Za-z0-9_]+", " ")
        foreach word of local words {
            if (substr("`word'", 1, 1) != "_") continue
            capture unab input : `word', max(1)
            if (!_rc) local qualifier_inputs "`qualifier_inputs' `input'"
        }
    }
    if ("`residuals2'" != "") {
        // reghdfe's convention: an earlier _reghdfe_resid is destroyed when the command
        // starts, by its exact name (never an abbreviation of another variable), and the
        // command is refused first when the model uses that variable.
        if (regexm("`fe_inputvars'", "(^|[^a-zA-Z0-9_])_reghdfe_resid([^a-zA-Z0-9_]|$)")) {
            di as err "residuals: _reghdfe_resid is a variable of the model; rename it or specify residuals(newvar)"
            exit 198
        }
        // Nor when it is the time or the panel variable of the data, with or without
        // time-series operators in the command: tsset and xtset write _dta[_TStvar] and
        // _dta[_TSpanel]; the older iis and tis write only _dta[iis] and _dta[tis], read
        // where the newer characteristic is empty.
        local resid_ts_time : char _dta[_TStvar]
        if ("`resid_ts_time'" == "") local resid_ts_time : char _dta[tis]
        local resid_ts_panel : char _dta[_TSpanel]
        if ("`resid_ts_panel'" == "") local resid_ts_panel : char _dta[iis]
        local resid_ts_role
        if ("`resid_ts_time'" == "_reghdfe_resid") local resid_ts_role "time"
        else if ("`resid_ts_panel'" == "_reghdfe_resid") local resid_ts_role "panel"
        if ("`resid_ts_role'" != "") {
            di as err "residuals: _reghdfe_resid is the `resid_ts_role' variable of the data (tsset, xtset, iis or tis); rename it or specify residuals(newvar)"
            exit 198
        }
        capture confirm variable _reghdfe_resid, exact
        if (!_rc) drop _reghdfe_resid
        local residuals "_reghdfe_resid"
    }
    if ("`residuals'" != "") {
        confirm new variable `residuals'
        local xhdfe_created `xhdfe_created' `residuals'
        c_local xhdfe_created_vars `xhdfe_created'
        gen double `residuals' = .
        local resid_var "`residuals'"
        local store_resid 1
    }

    local store_groupvar 0
    local groupvar_var
    if ("`groupvar'" != "") {
        confirm new variable `groupvar'
        local xhdfe_created `xhdfe_created' `groupvar'
        c_local xhdfe_created_vars `xhdfe_created'
        gen long `groupvar' = .
        local groupvar_var "`groupvar'"
        local store_groupvar 1
    }

    local store_fes 0
    local retain_fes 0
    local fe_out_vars
    local fe_out_count 0
    local savefe_alias 0
    local fe_alias_out
    if ("`absorb_ordered'" != "") {
        local idx = 0
        foreach entry of local absorb_ordered {
            local ++idx
            local alias_name : word `idx' of `absorb_aliases'
            // Keep "." as the placeholder for unnamed terms: an empty token
            // would collapse out of the space-separated list and shift every
            // later alias onto the wrong absorb dimension (e.g. in
            // absorb(year wfe=w_id ffe=f_id) wfe would capture the year FE).
            if ("`alias_name'" == "") local alias_name "."
            if ("`alias_name'" == "`entry'") local alias_name "."
            if ("`alias_name'" != ".") local savefe_alias 1
            local fe_alias_out "`fe_alias_out' `alias_name'"
        }
    }
    if (`savefe_absorb' & "`savefes'" != "") {
        di as err "absorb(..., savefe) cannot be combined with savefes()"
        exit 198
    }
    // Guard before generating any FE output variable: saving fixed-effect
    // contributions is not supported when both group() and individual() are
    // specified. Reject early so a failed command never mutates the dataset.
    if (`group_mode' & "`individual'" != "" & (`savefe_absorb' | "`savefes'" != "" | `savefe_alias')) {
        di as err "savefe/savefes are not supported when both group() and individual() are specified"
        exit 198
    }
    if (`savefe_absorb' | (`savefe_alias' & "`savefes'" == "")) {
        local store_fes 1
        local retain_fes 1
        // The plugin writes one column for the intercepts of a term and one for
        // each of its slopes. A column has the name given in absorb(); without one
        // it is __hdfe#__ under savefe, where # counts every effect as written, the
        // named ones too, as in reghdfe. A slope adds Slope#. Without savefe only
        // the named columns are kept (reghdfe semantics): the others are temporary
        // variables, so nothing leaks into the dataset and a re-run cannot collide.
        // First pass: all the names are known and checked before any variable is
        // created, emptied or dropped.
        local fe_out_sources
        local fe_out_terms
        local taken "`xhdfe_created'"
        local savefe_block 0
        local k 0
        local j 0
        foreach entry of local absorb_ordered {
            local ++k
            local kind : word `k' of `absorb_kinds'
            local slopeintercept : word `k' of `absorb_slopeintercepts'
            local slope_number : word `k' of `absorb_slopenumbers'
            // The slopes of one fe##c.(x z) share the number of their effect.
            local effect : word `k' of `absorb_effectids'
            if ("`savefe_block_`effect''" == "") {
                local ++savefe_block
                local savefe_block_`effect' `savefe_block'
            }
            local vname : word `k' of `fe_alias_out'
            local source named
            if ("`vname'" == ".") {
                local source = cond(`savefe_absorb', "automatic", "temporary")
                local vname "__hdfe`savefe_block_`effect''__"
            }
            local columns
            if ("`kind'" == "cat" | "`slopeintercept'" == "1") local columns "`vname'"
            if ("`kind'" == "slope") local columns "`columns' `vname'Slope`slope_number'"
            foreach column of local columns {
                local ++j
                local term "`entry'"
                if ("`column'" != "`vname'") local term "`:word `k' of `absorb_carriers''#`:word `k' of `absorb_slopes''"
                if ("`source'" == "temporary") {
                    tempvar fe_unnamed_`j'
                    local column "`fe_unnamed_`j''"
                }
                else {
                    if (ustrlen("`column'") > c(namelenchar)) {
                        di as err "absorb() alias `vname' is too long to save heterogeneous slope variables"
                        exit 198
                    }
                    if (`: list column in taken') {
                        di as err "two outputs of this call would have the name `column'"
                        exit 110
                    }
                    local taken "`taken' `column'"
                }
                if ("`source'" == "automatic") _xhdfe_auto_fe_variable `column' "`fe_inputvars'" check
                if ("`source'" == "named") {
                    // absorb(..., replace): the names given in absorb() take the place of variables that the command does not use.
                    if (!`absorb_replace') confirm new variable `column'
                    capture confirm variable `column', exact
                    if (!_rc & regexm("`fe_inputvars'", "(^|[^a-zA-Z0-9_])`column'([^a-zA-Z0-9_]|$)")) {
                        di as err "absorb() output `column' is also an input variable"
                        exit 198
                    }
                }
                local fe_out_vars "`fe_out_vars' `column'"
                local fe_out_sources "`fe_out_sources' `source'"
                local fe_out_terms "`fe_out_terms' `term'"
            }
        }
        if (`savefe_absorb') {
            // Keep the list separate from the outputs of this call. On error
            // the earlier columns must survive, even after a late refusal.
            local protected "`fe_inputvars' `qualifier_inputs' `_dta[_TStvar]' `_dta[_TSpanel]' `_dta[tis]' `_dta[iis]'"
            capture unab previous : __hdfe*
            if (!_rc) {
                local previous : list previous - fe_out_vars
                foreach column of local previous {
                    if (!regexm("`column'", "^__hdfe[1-9][0-9]*__(Slope[1-9][0-9]*)?$")) continue
                    if (regexm("`protected'", "(^|[^a-zA-Z0-9_])`column'([^a-zA-Z0-9_]|$)")) continue
                    local owner : char `column'[xhdfe_auto_fe]
                    local original : char `column'[xhdfe_auto_fe_name]
                    local type : type `column'
                    if ("`type'" == "double" & `"`owner'"' == "1" & `"`original'"' == "`column'") {
                        local obsolete_fe "`obsolete_fe' `column'"
                    }
                }
            }
            c_local xhdfe_obsolete_fe "`obsolete_fe'"
        }
        // Second pass: the variables, in the order of the plugin's columns.
        local silent = cond(`savefe_absorb', "quietly", "")
        local j 0
        foreach column of local fe_out_vars {
            local ++j
            local source : word `j' of `fe_out_sources'
            local term : word `j' of `fe_out_terms'
            if ("`source'" == "automatic") {
                // The helper checks the name (new, or an xhdfe output) before it creates or
                // empties it; listing it right after, without a Break in between, keeps the
                // order above.
                nobreak {
                    _xhdfe_auto_fe_variable `column' "`fe_inputvars'"
                    local xhdfe_created `xhdfe_created' `column'
                    c_local xhdfe_created_vars `xhdfe_created'
                }
            }
            else {
                if ("`source'" == "named") {
                    if (`absorb_replace') {
                        capture confirm variable `column', exact
                        if (!_rc) drop `column'
                    }
                    local xhdfe_created `xhdfe_created' `column'
                    c_local xhdfe_created_vars `xhdfe_created'
                }
                `silent' gen double `column' = .
            }
            label variable `column' "[FE] 1.`term'"
        }
    }
    else if ("`savefes'" != "") {
        local store_fes 1
        local retain_fes 1
        local prefix "`savefes'"
        if (substr("`prefix'", -1, 1) != "_") {
            local prefix "`prefix'_"
        }
        local k 0
        foreach fe of local fe_orig {
            local ++k
            local kind : word `k' of `absorb_kinds'
            local slopeintercept : word `k' of `absorb_slopeintercepts'
            local fe_slope_label "`:word `k' of `absorb_carriers''#`:word `k' of `absorb_slopes''"
            local reserve_suffix 0
            if ("`kind'" == "slope") local reserve_suffix 6
            local max_base = 32 - `reserve_suffix'
            local fe_safe "`fe'"
            local fe_safe : subinstr local fe_safe "#" "_" , all
            local fe_safe : subinstr local fe_safe "." "_" , all
            local vname "`prefix'`fe_safe'"
            if (strlen("`vname'") > `max_base') {
                local vname "`prefix'fe`k'"
            }
            if (strlen("`vname'") > `max_base') {
                local vname "xfe`k'"
            }
            capture confirm new variable `vname'
            if (_rc) {
                local vname "`prefix'fe`k'"
                if (strlen("`vname'") > `max_base') {
                    local vname "xfe`k'"
                }
                confirm new variable `vname'
            }
            if ("`kind'" == "slope" & "`slopeintercept'" == "0") {
                local slope_vname "`vname'Slope1"
                confirm new variable `slope_vname'
                local xhdfe_created `xhdfe_created' `slope_vname'
                c_local xhdfe_created_vars `xhdfe_created'
                gen double `slope_vname' = .
                label variable `slope_vname' "[FE] 1.`fe_slope_label'"
                local fe_out_vars "`fe_out_vars' `slope_vname'"
            }
            else {
                local xhdfe_created `xhdfe_created' `vname'
                c_local xhdfe_created_vars `xhdfe_created'
                gen double `vname' = .
                label variable `vname' "[FE] 1.`fe'"
                local fe_out_vars "`fe_out_vars' `vname'"
                if ("`kind'" == "slope" & "`slopeintercept'" == "1") {
                    local slope_vname "`vname'Slope1"
                    confirm new variable `slope_vname'
                    local xhdfe_created `xhdfe_created' `slope_vname'
                    c_local xhdfe_created_vars `xhdfe_created'
                    gen double `slope_vname' = .
                    label variable `slope_vname' "[FE] 1.`fe_slope_label'"
                    local fe_out_vars "`fe_out_vars' `slope_vname'"
                }
            }
        }
    }
    if (`store_fes') {
        local fe_out_count : word count `fe_out_vars'
    }

    // e(sample) marker. group()/individual() fill a separate marker that starts
    // at 0. Other fits post touse itself, prefilled with the candidate sample:
    // the plugin reads the sample before it writes anything, then clears only
    // the observations it dropped, which leaves touse equal to the copy that
    // used to be made here. Without the copy the posted marker is this
    // program's first temporary variable, so Stata does not compact the data
    // when the program exits.
    if (`group_mode') {
        tempvar esample
        gen byte `esample' = 0
    }
    else {
        local esample "`touse'"
    }
    if (`__xhdfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=outputs_esample ms=" %12.3f (1000 * r(t99))
        di as txt "ado_profile label=esample_marker same_as_touse=" ("`esample'" == "`touse'")
        timer clear 99
        timer on 99
    }

    // drop_singletons handling
    local drop_singletons 1
    if ("`keepsingletons'" != "") {
        local drop_singletons 0
        if ("`nowarn'" == "") {
            di as err "WARNING: Singleton observations not dropped; statistical significance is biased (http://scorreia.com/reghdfe/nested_within_cluster.pdf)"
        }
    }

    // constant / intercept handling
    // With no absorbed effects reghdfe fits an intercept even when
    // noconstant suppresses its publication. The first stage inherits
    // the same fit and display, but only the main fit announces it.
    local hidden_constant = ("`reghdfecompat'" != "" & "`noconstant'" != "" & !`nfe')
    if (`hidden_constant' & `inherit_globals') local reghdfe_changes `reghdfe_changes' hidden_constant
    if (`unabsorbed_individual') local reghdfe_changes `reghdfe_changes' individual_not_absorbed
    local fit_intercept 1
    if ("`noconstant'" != "" & !`hidden_constant') {
        local fit_intercept 0
    }

    // Whether the fitted model contains an intercept anywhere: as a regressor
    // (no absorb), or absorbed through at least one FE level dimension.
    // Slope-only absorption (absorb(fe#c.z)) has no intercept: reghdfe reports
    // no _cons there and uses noconstant-style fit statistics.
    local nkinds : word count `absorb_kinds'
    local any_level 0
    if (`nkinds' > 0) {
        forvalues d = 1/`nkinds' {
            local kind : word `d' of `absorb_kinds'
            local sint : word `d' of `absorb_slopeintercepts'
            if ("`kind'" != "slope") local any_level 1
            else if ("`sint'" == "1") local any_level 1
        }
    }
    if (`nkinds' > 0 & !`any_level') local fit_intercept 0
    local model_has_cons = cond(`nkinds' > 0, `any_level', `fit_intercept')

    // absorption method default
    if ("`absorptionmethod'" == "") {
        local absorptionmethod "auto"
    }

    // symmetric sweep flag
    local symmetric_sweep 0
    if ("`symmetricsweep'" != "") local symmetric_sweep 1

    // ssc() was read above; the default of K.fixef follows statstyle().
    if ("`ssc_k_fixef'" == "") {
        if ("`statstyle'" == "legacy") {
            local ssc_k_fixef "nonnested"
        }
        else {
            local ssc_k_fixef "full"
        }
    }

    // The factor variables of the results are those of the estimation sample, as in reghdfe. Its rows are known only after
    // the plugin has dropped the singletons, or the groups in group() mode. A level that leaves with them usually takes its
    // own columns away and nothing else. When it was a base, other columns become the base or stop being omitted, and the
    // model is fitted a second time on the rows that remain. The body of the loop, down to the plugin call, keeps its
    // indentation.
    local fv_sample "`touse'"
    local fv_refit 0
    tempname first_N_full first_singletons first_absorption_cache first_fe_structure_cache first_mobility_profile
    while (1) {

    // Expand factor variables (including interactions) into concrete regressors for the plugin,
    // while preserving Stata-style coefficient names (e.g., 1.var, 2.var, 1.var#c.z).
    local indepvars "`indepvars_raw'"
    local plugin_indepvars
    local coef_indepvars
    local omit_priority_list
    local factors
    local factor_list
    local fv_created 0
    local fv_terms
    if ("`indepvars'" != "") {
        local has_fv = (strpos("`indepvars'", ".") > 0) | (strpos("`indepvars'", "#") > 0)
        local raw_x "`indepvars'"
        if (`has_fv') {
            quietly fvexpand `indepvars' if `fv_sample'
            local fv_terms "`r(varlist)'"
            // Stata owns these temporary variables and drops them on every exit,
            // including errors or Break partway through factor expansion.
            quietly fvrevar `indepvars' if `fv_sample'
            local raw_x "`r(varlist)'"
            local fv_created 1
        }

        local fv_i 0
        foreach v of local raw_x {
            local ++fv_i
            local term : char `v'[fvrevar]
            if (`has_fv') {
                local canonical : word `fv_i' of `fv_terms'
                if ("`canonical'" != "") local term "`canonical'"
            }
            if ("`term'" == "") local term "`v'"

            // fvexpand, not a marker substring, decides identification. A
            // base-bearing cell in a single-# interaction is identified unless
            // every categorical component is the joint base. In ## expansions
            // Stata marks the structurally redundant cells with an o marker.
            if (regexm("`term'", "(^|#)[^#.]*o([LFDS][0-9LFDS]*)?\.")) continue
            if (strpos("`term'", "#") == 0 & regexm("`term'", "^[0-9]+b([LFDS][0-9LFDS]*)?\.")) continue
            if (strpos("`term'", "#") > 0) {
                local fv_parts : subinstr local term "#" " ", all
                local all_base 1
                foreach part of local fv_parts {
                    if (!regexm("`part'", "^[0-9]+b([LFDS][0-9LFDS]*)?\.")) local all_base 0
                }
                if (`all_base') continue
            }

            // Match Stata naming conventions for continuous main effects.
            if (substr("`term'", 1, 2) == "c." & strpos("`term'", "#") == 0) {
                local term = substr("`term'", 3, .)
            }

            // Drop exact duplicates (e.g., specifying tenure and i.x##c.tenure together).
            local already : list posof "`term'" in coef_indepvars
            if (`already' > 0) continue

            local priority 0
            if (regexm("`term'", "^[0-9]+([LFDS][0-9LFDS]*)?\.")) local priority 1
            local plugin_indepvars "`plugin_indepvars' `v'"
            local coef_indepvars "`coef_indepvars' `term'"
            local omit_priority_list "`omit_priority_list' `priority'"

            // The number of the factor of a plain indicator, as in 2.h or 2L.h, and 0 for any other column.
            if (`has_individual') {
                local factor_number 0
                if (regexm("`term'", "^[0-9]+[bno]*(([LFDS][0-9LFDS]*)?[.][^#.]+)$")) {
                    local factor = regexs(1)
                    local factors : list factors | factor
                    local factor_number : list posof "`factor'" in factors
                }
                local factor_list "`factor_list' `factor_number'"
            }
        }
    }

    local p : word count `plugin_indepvars'
    tempname omit_priority
    if (`p' > 0) {
        matrix `omit_priority' = J(`p', 1, 0)
        local pi = 0
        foreach val of local omit_priority_list {
            local ++pi
            matrix `omit_priority'[`pi',1] = `val'
        }
    }
    // With individual() the constant can lie in the span of the regressors alone, as with ibn.h: the plugin checks the
    // indicators of each factor.
    tempname factor_indicators
    if ("`factors'" != "") {
        matrix `factor_indicators' = J(`p', 1, 0)
        local pi 0
        foreach val of local factor_list {
            local ++pi
            matrix `factor_indicators'[`pi',1] = `val'
        }
    }

    // Build the plugin varlist in the exact order expected by the plugin.
    local plugin_varlist "`responsevar' `plugin_indepvars' `fe_ids' `slope_absorb_vars' `clust_ids'"
    if ("`rcpu'"!="") {
        if (`nslope' | `ninst' | `group_mode' | `retain_fes' | `store_groupvar' | `nclust'>1 | ///
            `dkraay_bw'>=0 | "`tolerance_mode'"!="reghdfe-comparable") {
            di as err "rcpu supports comparable OLS with additive effects and at most one cluster"
            exit 198
        }
        local ram_columns
        foreach v of local plugin_varlist {
            local type : type `v'
            local ram_columns "`ram_columns' `v':`type'"
        }
    }
    if (`has_weight') {
        local plugin_varlist "`plugin_varlist' `wvar'"
    }
    if (`group_mode') {
        local plugin_varlist "`plugin_varlist' `group_id'"
    }
    if (`has_individual') {
        local plugin_varlist "`plugin_varlist' `individual_id'"
    }
    if (`ninst' > 0) {
        local plugin_varlist "`plugin_varlist' `instruments'"
    }
    if (`store_resid') {
        local plugin_varlist "`plugin_varlist' `resid_var'"
    }
    if (`store_groupvar') {
        local plugin_varlist "`plugin_varlist' `groupvar_var'"
    }
    if (`store_fes') {
        local plugin_varlist "`plugin_varlist' `fe_out_vars'"
    }
    local plugin_varlist "`plugin_varlist' `esample'"
    // An alias variable (Stata 18+, fralias) resolves through another frame;
    // the plugin keeps its serial reader when it receives one.
    local alias_vars 0
    if (c(stata_version) >= 18) {
        foreach v of local plugin_varlist {
            local is_alias : isalias `v'
            if (`is_alias') local alias_vars 1
        }
    }
    // The estimation-sample marker goes last and sample_marker gives its
    // position: the parallel reader selects the rows whose marker is not zero,
    // the serial readers keep the if condition and ignore it. Outside
    // group()/individual() the e(sample) marker just before it is the same
    // variable (touse).
    local plugin_varlist "`plugin_varlist' `touse'"
    local sample_marker : word count `plugin_varlist'
    if (`checked_path') {
        local unread : list read_inputs - plugin_varlist
        if (`alias_vars' | `"`unread'"' != "" | `nslope' | `group_mode') {
            markout `touse' `varlist' `markvars', strok
            local checked_path 0
            local checked_scope_reason = cond(`alias_vars', "alias_variables", cond(`"`unread'"' != "", "unread_variables", "slope_or_group"))
        }
    }
    // Facts for the plugin's table of hosts qualified for the parallel read.
    local host_edition
    if (c(stata_version) >= 17) {
        local host_edition "`c(edition_real)'"
    }
    local host_machine "`c(machine_type)'"
    local host_machine : subinstr local host_machine ";" "", all

    // Matrices and scalars to receive results.
    tempname b V
    local k = `p' + `fit_intercept'
    local empty_parameter_model = (`k' == 0)
    // Stata matrices cannot have zero columns. A private transport placeholder
    // is not posted as a coefficient when the model contains only absorbed
    // slopes and no constant or regressors.
    if (`empty_parameter_model') local k 1
    matrix `b' = J(1, `k', .)
    matrix `V' = J(`k', `k', .)
    if (`empty_parameter_model') {
        matrix `b' = J(1, 1, 0)
        matrix `V' = J(1, 1, 0)
    }
    tempname omit_reason
    if (`k' > 0) {
        matrix `omit_reason' = J(`k', 1, `empty_parameter_model')
    }

    // Name columns/rows to match Stata conventions.
    local coefnames "`coef_indepvars'"
    if (`fit_intercept') local coefnames "`coefnames' _cons"
    if (`empty_parameter_model') local coefnames "_cons"
    matrix colnames `b' = `coefnames'
    matrix colnames `V' = `coefnames'
    matrix rownames `V' = `coefnames'
    if (`k' > 0) {
        matrix rownames `omit_reason' = `coefnames'
        matrix colnames `omit_reason' = reason
    }

    // Cluster diagnostics matrix (counts for each cluster combination).
    local cluster_diag_mat ""
    if (`nclust' > 0) {
        local ncomb = 2^`nclust' - 1
        tempname cluster_diag
        matrix `cluster_diag' = J(`ncomb', 1, .)
        local rownames ""
        forvalues mask = 1/`ncomb' {
            local name ""
            forvalues j = 1/`nclust' {
                local bit = 2^(`j' - 1)
                if (mod(floor(`mask'/`bit'), 2)) {
                    // A matrix stripe needs #; the published macro can use ##.
                    local cname : word `j' of `cluster_ordered'
                    if ("`name'" == "") local name "`cname'"
                    else local name "`name'#`cname'"
                }
            }
            local rownames "`rownames' `name'"
        }
        matrix rownames `cluster_diag' = `rownames'
        local cluster_diag_mat "`cluster_diag'"
    }

    tempname sHasCons sTssCentred
    scalar `sTssCentred' = .
    tempname sN sNfull sNsng sDFr sDFRUnadj sDFm sDFa sDFaLevels sDFaExact sDFaNested ///
        sR2 sR2w sSig2 sRss sTss sTssw sSat sIter sConv sAbsRes sAbsResRel sPrecCert ///
        sKryTol sKryBack sKryCond sKryCondBack ///
        sAutoRetryPolicy sAutoRetryEligible sAutoRetryFired sAutoRetryStatus ///
        sAutoRetryPrimaryMethod sAutoRetryPrimaryIter sAutoRetryPrimaryRel ///
        sAutoRetryIter sAutoRetryRel sAutoRetrySeconds ///
        sSlopeBlockChecked sSlopeBlockRel sSlopeBlockFrob sSlopeBlockRms sSlopeBlockMax sSlopeBlockSkipped ///
        sSlopeWorstFe sSlopeWorstMoment sSlopeRetryStages sSlopeRetryIter sSlopeInternalTol ///
        sThr sThrReq sThrEff sThrActive sThrCap sOmpEnabled sThrLimitCode ///
        sGpuUsed sGpuStatus sCudaTail ///
        sGpuAttempted sGpuAbsConv sGpuAbsIter sMeth sNclust sClustScale sVcvFix ///
        sFeRecConv sFeRecIter sFeRecMaxDelta sRpcgStatus sRpcgDisc ///
        sRpcgFineUsed sRpcgFineParts sRpcgHinted sRpcgFineAllocFail sRpcgFineRetry ///
        sRpcgFineRetryFactor sRpcgFineRetryParts sRpcgFineRetryIter sRpcgCacheHit ///
        sReadParallel sReadFallback sReadPretouch sSlopeSolverDiscard sSlopeSolverScores sSlopeSolverCsr ///
        sSlopeSolverNetIter sSlopeSolverTrigPhase sSlopeSolverTrigIter sSlopeSolverTrigPhaseIter
    scalar `sGpuUsed' = 0
    scalar `sGpuStatus' = 0
    scalar `sSat' = 0
    local xhdfe_saturation_basis ""
    scalar `sGpuAttempted' = 0
    scalar `sCudaTail' = 0
    scalar `sGpuAbsConv' = .
    scalar `sGpuAbsIter' = .
    scalar `sVcvFix' = 0
    scalar `sFeRecConv' = .
    scalar `sFeRecIter' = .
    scalar `sFeRecMaxDelta' = .
    scalar `sAutoRetryPolicy' = 0
    scalar `sAutoRetryEligible' = 0
    scalar `sAutoRetryFired' = 0
    scalar `sAutoRetryStatus' = 0
    scalar `sAutoRetryPrimaryMethod' = -1
    scalar `sAutoRetryPrimaryIter' = 0
    scalar `sAutoRetryPrimaryRel' = 0
    scalar `sAutoRetryIter' = 0
    scalar `sAutoRetryRel' = 0
    scalar `sAutoRetrySeconds' = 0
    // Reduced-system tier diagnostics; the plugin writes the reason into
    // local xhdfe_rpcg_reason. Missing/empty means the plugin did not report.
    scalar `sRpcgStatus' = .
    scalar `sRpcgDisc' = .
    local xhdfe_rpcg_reason ""
    // Package G (G4): the plugin sets to 1 the one of each file it was asked to write and could not.
    tempname fail_fe_structure_cache fail_absorption_cache fail_mobility_profile
    scalar `fail_fe_structure_cache' = 0
    scalar `fail_absorption_cache' = 0
    scalar `fail_mobility_profile' = 0
    // The finer blocks and the read (package D); missing/empty means the
    // plugin did not report (a plugin older than this ado).
    foreach s in sRpcgFineUsed sRpcgFineParts sRpcgHinted sRpcgFineAllocFail sRpcgFineRetry ///
        sRpcgFineRetryFactor sRpcgFineRetryParts sRpcgFineRetryIter sRpcgCacheHit ///
        sReadParallel sReadFallback sReadPretouch sSlopeSolverDiscard sSlopeSolverScores sSlopeSolverCsr ///
        sSlopeSolverNetIter sSlopeSolverTrigPhase sSlopeSolverTrigIter sSlopeSolverTrigPhaseIter {
        scalar ``s'' = .
    }
    foreach field in request source used status reason tried {
        local xhdfe_slope_solver_`field' ""
    }
    local xhdfe_rpcg_fine_request ""
    local xhdfe_rpcg_fine_source ""
    local xhdfe_read_pretouch_source ""
    local xhdfe_read_parallel_reason ""
    local xhdfe_read_final_reason ""
    local xhdfe_read_limit_reason ""
    local xhdfe_selection_reason ""
    local xhdfe_read_sample_retry_reason ""
    local xhdfe_read_sample_retry_stats ""
    local xhdfe_opt_data ""
    local xhdfe_opt_tuning ""
    local xhdfe_opt_pairs ""
    local xhdfe_opt_config_outcomes
    local xhdfe_opt_config_overrides

    local have_dof_table 0
    tempname dof_table
    if (`nfe' > 0) {
        // Columns 6-7 receive base-level counts and base-intercept
        // redundancies for the heterogeneous-slope display.
        matrix `dof_table' = J(`nfe', 7, .)
        local have_dof_table 1
    }

    // Assemble the packed configuration; its transport is selected after binding the plugin.
    local cfg "cfg=b=`b';V=`V';p=`p';nfe=`nfe';nslope=`nslope';nclust=`nclust';ninst=`ninst';"
    local cfg "`cfg'm_optimisation=xhdfe_opt_data;m_optimisation_tuning=xhdfe_opt_tuning;m_optimisation_pairs=xhdfe_opt_pairs;"
    local cfg "`cfg'm_runtime_outcomes=xhdfe_opt_config_outcomes;"
    local cfg "`cfg'runtime_config=1;runtime_environment=0;runtime_bytes=`runtime_bytes';"
    // An auxiliary first-stage fit does not take the joint factor inside CUDA (_xhdfe_optsettings).
    if ("`runtime_query'" == "") local cfg "`cfg'primary_fit=1;"
    local cfg "`cfg'has_weight=`has_weight';group_mode=`group_mode';has_individual=`has_individual';"
    if (`has_weight') {
        local cfg "`cfg'weight_type=`weight';"
    }
    local cfg "`cfg'store_resid=`store_resid';store_groupvar=`store_groupvar';store_fes=`store_fes';savefe_out_count=`fe_out_count';"
    local cfg "`cfg'se_type=`se_type';tol=`tolerance';convergence=`convergence';fetol=`fetolerance';max_iter=`maxiter';fit_intercept=`fit_intercept';"
    if (`dkraay_bw' >= 0) local cfg "`cfg'dkraay_bandwidth=`dkraay_bw';"
    local cfg "`cfg'num_threads=`numthreads';default_threads=`defaultthreads';max_threads=`maxthreads';"
    local cfg "`cfg'min_parallel_rows=`minparrows';target_rows_per_thread=`targetrpt';"
    local cfg "`cfg'sample_marker=`sample_marker';alias_vars=`alias_vars';"
    local cfg "`cfg'host_os=`c(os)';host_machine=`host_machine';host_edition=`host_edition';"
    local cfg "`cfg'host_stata_version=`c(stata_version)';"
    local cfg "`cfg'drop_singletons=`drop_singletons';retain_fes=`retain_fes';symmetric_sweep=`symmetric_sweep';"
    local cfg "`cfg'tolerance_mode=`tolerance_mode';"
    if (!`group_mode') {
        local cfg "`cfg'esample_prefilled=1;"
    }
    local cfg "`cfg'absorption_method=`absorptionmethod';jacobi_relaxation=`jacobirelaxation';level=`level';"
    if ("`reduced_pcg_request'" != "") local cfg "`cfg'reduced_pcg=`reduced_pcg_request';"
    if ("`reduced_pcg_cuda_request'" != "") local cfg "`cfg'reduced_pcg_cuda=`reduced_pcg_cuda_request';"
    if ("`reduced_pcg_joint_request'" != "") local cfg "`cfg'reduced_pcg_joint=`reduced_pcg_joint_request';"
    if ("`reduced_pcg_split_request'" != "") local cfg "`cfg'reduced_pcg_split=`reduced_pcg_split_request';"
    if ("`reduced_pcg_runs_request'" != "") local cfg "`cfg'reduced_pcg_runs=`reduced_pcg_runs_request';"
    local xhdfe_ssor_products "0"
    local xhdfe_ssor_status off
    if ("`ssor_option'" != "") local cfg "`cfg'reduced_pcg_ssor=`ssor_option';"
    if ("`ssor_option'" == "on") local cfg "`cfg'm_ssor_products=xhdfe_ssor_products;m_ssor_status=xhdfe_ssor_status;"
    if ("`reduced_pcg_device_request'" != "") local cfg "`cfg'reduced_pcg_device=`reduced_pcg_device_request';"
    if ("`tiled_normal_request'" != "") local cfg "`cfg'tiled_normal=`tiled_normal_request';"
    if ("`slope_cg_accept_request'" != "") local cfg "`cfg'slope_cg_accept=`slope_cg_accept_request';"
    if ("`reduced_pcg_fine_request'" != "") local cfg "`cfg'reduced_pcg_fine=`reduced_pcg_fine_request';"
    if ("`slopesolver_request'" != "") local cfg "`cfg'slope_solver=`slopesolver_request';"
    if (`slope_solver_global') local cfg "`cfg'slope_solver_from_global=1;"
    if ("`slopescores_request'" != "") local cfg "`cfg'slope_scores=`slopescores_request';"
    if ("`slopecsrowner_request'" != "") local cfg "`cfg'slope_csr_owner=`slopecsrowner_request';"
    if ("`read_pretouch_request'" != "") local cfg "`cfg'read_pretouch=`read_pretouch_request';"
    if ("`weightedcpuroute'" == "on") local cfg "`cfg'weighted_cpu_route=1;"
    local cfg "`cfg's_N=`sN';s_N_full=`sNfull';s_num_singletons=`sNsng';s_df_r=`sDFr';"
    local cfg "`cfg's_df_r_unadj=`sDFRUnadj';s_df_m=`sDFm';s_df_a=`sDFa';"
    local cfg "`cfg's_df_a_levels=`sDFaLevels';s_df_a_exact=`sDFaExact';s_df_a_nested=`sDFaNested';"
    local cfg "`cfg's_model_has_constant=`sHasCons';"
    local cfg "`cfg's_r2=`sR2';s_r2_within=`sR2w';s_sigma2=`sSig2';s_rss=`sRss';"
    local cfg "`cfg's_tss=`sTss';s_tss_within=`sTssw';s_saturated=`sSat';"
    local cfg "`cfg'm_saturation_basis=xhdfe_saturation_basis;"
    local cfg "`cfg's_iterations=`sIter';s_converged=`sConv';"
    local cfg "`cfg's_abs_residual=`sAbsRes';s_abs_residual_rel=`sAbsResRel';s_precision_certified=`sPrecCert';"
    local cfg "`cfg's_krylov_internal_tolerance=`sKryTol';s_krylov_max_final_backward_error=`sKryBack';"
    local cfg "`cfg's_krylov_max_condition=`sKryCond';s_krylov_max_condition_times_backward_error=`sKryCondBack';"
    local cfg "`cfg's_auto_routing_retry_policy_enabled=`sAutoRetryPolicy';s_auto_routing_retry_eligible=`sAutoRetryEligible';"
    local cfg "`cfg's_auto_routing_retry_fired=`sAutoRetryFired';s_auto_routing_retry_status=`sAutoRetryStatus';"
    local cfg "`cfg's_auto_routing_retry_primary_method=`sAutoRetryPrimaryMethod';s_auto_routing_retry_primary_iterations=`sAutoRetryPrimaryIter';"
    local cfg "`cfg's_auto_routing_retry_primary_abs_residual_rel=`sAutoRetryPrimaryRel';s_auto_routing_retry_iterations=`sAutoRetryIter';"
    local cfg "`cfg's_auto_routing_retry_abs_residual_rel=`sAutoRetryRel';s_auto_routing_retry_elapsed_seconds=`sAutoRetrySeconds';"
    local cfg "`cfg's_slope_block_checked=`sSlopeBlockChecked';"
    local cfg "`cfg's_slope_block_residual_rel=`sSlopeBlockRel';s_slope_block_frobenius_rel=`sSlopeBlockFrob';"
    local cfg "`cfg's_slope_block_rms_rel=`sSlopeBlockRms';s_slope_block_max_rel=`sSlopeBlockMax';"
    local cfg "`cfg's_slope_block_skipped_max_rel=`sSlopeBlockSkipped';s_slope_certificate_worst_fe=`sSlopeWorstFe';"
    local cfg "`cfg's_slope_certificate_worst_moment=`sSlopeWorstMoment';s_slope_accuracy_retry_stages=`sSlopeRetryStages';"
    local cfg "`cfg's_slope_accuracy_retry_iterations=`sSlopeRetryIter';s_slope_internal_tolerance=`sSlopeInternalTol';"
    local cfg "`cfg's_fe_recovery_converged=`sFeRecConv';s_fe_recovery_iterations=`sFeRecIter';s_fe_recovery_max_delta=`sFeRecMaxDelta';"
    local cfg "`cfg's_threads_used=`sThr';s_threads_requested=`sThrReq';s_threads_effective=`sThrEff';"
    local cfg "`cfg's_parallel_workers_active=`sThrActive';s_thread_capacity=`sThrCap';"
    local cfg "`cfg's_openmp_enabled=`sOmpEnabled';s_thread_limit_code=`sThrLimitCode';"
    local cfg "`cfg's_gpu_used=`sGpuUsed';s_method_used=`sMeth';"
    local cfg "`cfg's_reduced_pcg_status=`sRpcgStatus';m_reduced_pcg_reason=xhdfe_rpcg_reason;"
    local cfg "`cfg's_write_failed_structure=`fail_fe_structure_cache';"
    local cfg "`cfg's_write_failed_absorption=`fail_absorption_cache';s_write_failed_profile=`fail_mobility_profile';"
    local cfg "`cfg's_reduced_pcg_discarded_iterations=`sRpcgDisc';"
    local cfg "`cfg's_reduced_pcg_fine_used=`sRpcgFineUsed';s_reduced_pcg_fine_parts=`sRpcgFineParts';"
    local cfg "`cfg's_reduced_pcg_hinted_applies=`sRpcgHinted';s_reduced_pcg_fine_alloc_failed=`sRpcgFineAllocFail';"
    local cfg "`cfg's_reduced_pcg_fine_retry=`sRpcgFineRetry';s_reduced_pcg_fine_retry_factor=`sRpcgFineRetryFactor';"
    local cfg "`cfg's_reduced_pcg_fine_retry_parts=`sRpcgFineRetryParts';s_reduced_pcg_fine_retry_iterations=`sRpcgFineRetryIter';"
    local cfg "`cfg's_reduced_pcg_cache_hit=`sRpcgCacheHit';"
    local cfg "`cfg'm_reduced_pcg_fine_request=xhdfe_rpcg_fine_request;m_reduced_pcg_fine_source=xhdfe_rpcg_fine_source;"
    foreach field in request source used status reason tried {
        local cfg "`cfg'm_slope_solver_`field'=xhdfe_slope_solver_`field';"
    }
    local cfg "`cfg's_slope_solver_discarded_iters=`sSlopeSolverDiscard';s_slope_solver_scores_used=`sSlopeSolverScores';"
    local cfg "`cfg's_slope_solver_csr_owner_used=`sSlopeSolverCsr';s_slope_solver_network_iters=`sSlopeSolverNetIter';"
    local cfg "`cfg's_slope_solver_trigger_phase=`sSlopeSolverTrigPhase';s_slope_solver_trigger_iter=`sSlopeSolverTrigIter';"
    local cfg "`cfg's_slope_solver_trigger_phase_iter=`sSlopeSolverTrigPhaseIter';"
    local cfg "`cfg's_read_parallel=`sReadParallel';s_read_fallback=`sReadFallback';s_read_pretouch=`sReadPretouch';"
    local cfg "`cfg'm_read_pretouch_source=xhdfe_read_pretouch_source;m_read_parallel_reason=xhdfe_read_parallel_reason;"
    local cfg "`cfg's_gpu_status_code=`sGpuStatus';s_gpu_attempted=`sGpuAttempted';"
    local cfg "`cfg's_gpu_absorption_converged=`sGpuAbsConv';s_gpu_absorption_iterations=`sGpuAbsIter';"
    local cfg "`cfg's_cuda_tail_code=`sCudaTail';"
    local cfg "`cfg's_num_clusters=`sNclust';s_cluster_scale=`sClustScale';"
    local cfg "`cfg's_vcv_psd_fixed=`sVcvFix';"

    if (`ninst' > 0) {
        local cfg "`cfg'endogenous_idx=`endogenous_idx';"
    }
    if (`has_individual') {
        local cfg "`cfg'aggregation=`aggregation';individual_fe_pos=`individual_fe_pos';"
        local cfg "`cfg's_tss_centred=`sTssCentred';"
        if ("`factors'" != "") local cfg "`cfg'factor_indicators=`factor_indicators';"
    }
    if ("`dof_requested'" != "") {
        local dofadjustments_clean : subinstr local dof_requested " " "," , all
        local cfg "`cfg'dofadjustments=`dofadjustments_clean';"
    }
    if ("`cluster_diag_mat'" != "") {
        local cfg "`cfg'cluster_diag=`cluster_diag_mat';"
    }
    if ("`cluster_fe_map'" != "") {
        local cluster_fe_map : list retokenize cluster_fe_map
        local cluster_fe_map_cfg : subinstr local cluster_fe_map " " "," , all
        local cfg "`cfg'cluster_fe_map=`cluster_fe_map_cfg';"
    }
    if (`fe_has_dup') {
        local fe_dup_map : list retokenize fe_dup_map
        local fe_dup_map_cfg : subinstr local fe_dup_map " " "," , all
        local cfg "`cfg'fe_dup_map=`fe_dup_map_cfg';"
    }
    if (`nslope' > 0) {
        local cfg "`cfg'slope_fe_map=`slope_fe_map';slope_intercepts=`slope_intercepts';"
        if (`retain_fes' & `has_shared') local cfg "`cfg'slope_owners=`slope_owners';"
    }
    if (`have_dof_table') {
        local cfg "`cfg'dof_table=`dof_table';"
    }
    if (`k' > 0) {
        local cfg "`cfg'omit_reason=`omit_reason';"
    }
    if (`p' > 0) {
        local cfg "`cfg'omit_priority=`omit_priority';"
    }
    if ("`ssc_k_adj'" != "") local cfg "`cfg'ssc_k_adj=`ssc_k_adj';"
    if ("`ssc_k_fixef'" != "") local cfg "`cfg'ssc_k_fixef=`ssc_k_fixef';"
    if ("`ssc_k_exact'" != "") local cfg "`cfg'ssc_k_exact=`ssc_k_exact';"
    if ("`ssc_g_adj'" != "") local cfg "`cfg'ssc_g_adj=`ssc_g_adj';"
    if ("`ssc_g_df'" != "") local cfg "`cfg'ssc_g_df=`ssc_g_df';"
    if ("`ssc_t_df'" != "" & "`ssc_t_df'" != "min" & "`ssc_t_df'" != "conventional") {
        local cfg "`cfg'ssc_t_df=`ssc_t_df';"
    }
    if ("`statstyle'" != "") local cfg "`cfg'statstyle=`statstyle';"
    if ("`ferecoverymethod'" != "") {
        local cfg "`cfg'fe_recovery_method=`ferecoverymethod';"
    }
    if ("`gpu_backend'" != "") {
        local cfg "`cfg'gpu_backend=`gpu_backend';gpu_backend_source=`gpu_backend_source';"
    }
    if ("`mobility_profile'" != "") {
        local cfg "`cfg'mobility_profile=`mobility_profile';"
    }
    if ("`mobility_profile_mode'" != "") {
        local cfg "`cfg'mobility_profile_mode=`mobility_profile_mode';"
    }
    if ("`absorption_cache'" != "") {
        local cfg "`cfg'absorption_cache=`absorption_cache';"
    }
    if ("`absorption_cache_mode'" != "") {
        local cfg "`cfg'absorption_cache_mode=`absorption_cache_mode';"
    }
    if ("`fe_structure_cache'" != "") {
        local cfg "`cfg'fe_structure_cache=`fe_structure_cache';"
    }
    if ("`fe_structure_cache_mode'" != "") {
        local cfg "`cfg'fe_structure_cache_mode=`fe_structure_cache_mode';"
    }
    if ("`rt_origins'" != "") {
        local conflicts reduced_pcg:reducedpcg:reduced_pcg_request ///
            reduced_pcg_cuda:reducedpcgcuda:reduced_pcg_cuda_request ///
            reduced_pcg_joint:reducedpcgjoint:reduced_pcg_joint_request ///
            reduced_pcg_split:reducedpcgsplit:reduced_pcg_split_request ///
            reduced_pcg_runs:reducedpcgruns:reduced_pcg_runs_request ///
            ready_resident_test:reducedpcgdevice:reduced_pcg_device_request ///
            reduced_pcg_apply_fine:reducedpcgfine:reduced_pcg_fine_request ///
            original_normal_tiled:tilednormal:tiled_normal_request ///
            cuda_slope_cg_accept:slopecgaccept:slope_cg_accept_request ///
            slope_solver:slopesolver:slopesolver_request ///
            experiment_network_scores:slopescores:slopescores_request ///
            experiment_network_csr_owner:slopecsrowner:slopecsrowner_request ///
            parallel_read_pretouch:readpretouch:read_pretouch_request ///
            gpu_backend:gpubackend:gpu_backend ///
            mobility_profile:mobility_profile:mobility_profile ///
            mobility_mode:mobility_profile_mode:mobility_profile_mode ///
            absorption_cache:absorption_cache:absorption_cache ///
            absorption_cache_mode:absorption_cache_mode:absorption_cache_mode ///
            fe_structure_cache:fe_structure_cache:fe_structure_cache ///
            fe_structure_mode:fe_structure_cache_mode:fe_structure_cache_mode
        foreach conflict of local conflicts {
            local fields : subinstr local conflict ":" " ", all
            tokenize "`fields'"
            local supplied = (`"``2''"' != "")
            local env_superseded = (strpos(" `rt_origins' ", " `1'=3 ") & `"``3''"' != "")
            if ("`1'" == "slope_solver" & "`xhdfe_opt_slope_source'" == "3") local env_superseded 0
            if (`supplied' | `env_superseded') local xhdfe_opt_config_overrides "`xhdfe_opt_config_overrides' `1'"
        }
    }

    local joint_cuda_setting = ("`rt_reduced_pcg_joint_cuda'" != "")
    if (`checked_path' | "`ssor_option'" != "" | !`plugin_bind_rc' | `"$XHDFE_SETTINGS_PLUGIN_INTERNAL"' != `"`plugin_path'"' | ///
        "$XHDFE_SSOR_AUTO_INTERNAL" == "" | "$XHDFE_CFG_MACRO_INTERNAL" == "" | ///
        (`joint_cuda_setting' & "$XHDFE_OPT_DIAG_SCHEMA_INTERNAL" == "")) {
        local xhdfe_buildinfo_optsettings
        local xhdfe_buildinfo_joint_cuda
        local xhdfe_buildinfo_opt_schema
        local xhdfe_buildinfo_ssor
        local xhdfe_buildinfo_ssor_auto
        local xhdfe_buildinfo_checked
        local xhdfe_buildinfo_cfg_macro
        capture plugin call `plugin_prog', "task=buildinfo"
        if (_rc | "`xhdfe_buildinfo_optsettings'" != "1") {
            di as err "xhdfe: load the plugin that supports this ado's optsettings() protocol"
            exit 498
        }
        if ("`ssor_option'" != "" & "`xhdfe_buildinfo_ssor'" != "2") {
            di as err "reducedpcgssor() requires the matching xhdfe plugin in a fresh session"
            exit 498
        }
        if (`checked_path' & "`xhdfe_buildinfo_checked'" != "1") {
            if ("`checkedread'"=="on") {
                di as err "checkedread(on) requires the matching xhdfe plugin in a fresh session"
                exit 498
            }
            markout `touse' `varlist' `markvars', strok
            local checked_path 0
            local checked_scope_reason "plugin_protocol"
        }
        global XHDFE_SETTINGS_PLUGIN_INTERNAL `"`plugin_path'"'
        global XHDFE_SSOR_AUTO_INTERNAL = ("`xhdfe_buildinfo_ssor_auto'" == "1")
        global XHDFE_CFG_MACRO_INTERNAL = ("`xhdfe_buildinfo_cfg_macro'" == "1")
        global XHDFE_OPT_DIAG_SCHEMA_INTERNAL = cond("`xhdfe_buildinfo_opt_schema'" == "3", 3, ///
            cond("`xhdfe_buildinfo_joint_cuda'" == "2", 2, 1))
    }
    if ("`ssor_option'" == "" & "$XHDFE_SSOR_AUTO_INTERNAL" == "1") {
        local cfg "`cfg'reduced_pcg_ssor_auto=1;m_ssor_products=xhdfe_ssor_products;m_ssor_status=xhdfe_ssor_status;"
        local xhdfe_ssor_status auto_ineligible
    }
    if (inlist("$XHDFE_OPT_DIAG_SCHEMA_INTERNAL", "2", "3")) {
        local cfg "`cfg'opt_diagnostics_schema=$XHDFE_OPT_DIAG_SCHEMA_INTERNAL;"
    }
    else if (`joint_cuda_setting') {
        di as err "xhdfe: reduced_pcg_joint_cuda requires a matching plugin"
        exit 498
    }
    // An older plugin would ignore the request without a word. A session keeps
    // the plugin it loaded first, even after the file is replaced and discard.
    if ("`reduced_pcg_runs_request'`rt_reduced_pcg_runs'" != "" & "$XHDFE_OPT_DIAG_SCHEMA_INTERNAL" != "3") {
        di as err "xhdfe: reducedpcgruns() requires a matching plugin; restart Stata if the package was updated in this session"
        exit 498
    }
    if ("$XHDFE_CFG_MACRO_INTERNAL" == "1") {
        local cfg "`cfg'm_read_final_reason=xhdfe_read_final_reason;m_read_limit_reason=xhdfe_read_limit_reason;"
        local cfg "`cfg'm_selection_reason=xhdfe_selection_reason;m_read_sample_retry_reason=xhdfe_read_sample_retry_reason;"
        local cfg "`cfg'm_read_sample_retry_stats=xhdfe_read_sample_retry_stats;"
    }

    if (`__xhdfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=pre_plugin ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }

    // Run plugin.
    local xhdfe_runtime_schema
    local xhdfe_read_retry 0
    if ("`rcpu'"!="") {
        local ram_readers 1
        if (c(os)=="Unix" & c(machine_type)=="PC (64-bit x86-64)" & c(stata_version)==19.5 & ///
            c(born_date)=="04 Nov 2026" & "`rt_parallel_read'"!="0") local ram_readers = c(processors)
        if (`numthreads'>0) local ram_readers = min(`ram_readers',`numthreads')
        local cfg "`cfg'ram_columns=`ram_columns';ram_frame=`c(frame)';ram_readers=`ram_readers';"
        local cfg "`cfg'ram_structure=`ram_structure';ram_projection=`ram_projection';"
        if (`ram_subsets') local cfg "`cfg'ram_subsets=1;"
        if ("`ram_prepare'"!="") local cfg "`cfg'ram_prepare=`ram_prepare';"
    }
    if (`checked_path') {
        local restriction
        if (`checked_path'==2) local restriction "if `touse'"
        local plugin_cfg_arg `"`cfg'checked_read=`checked_path';"'
        if ("$XHDFE_CFG_MACRO_INTERNAL" == "1") {
            local xhdfe_cfg_payload : copy local plugin_cfg_arg
            mata: st_local("xhdfe_cfg_bytes", strtrim(strofreal(strlen(st_local("xhdfe_cfg_payload")), "%21.0f")))
            local plugin_cfg_arg "cfg_macro_v1_bytes=`xhdfe_cfg_bytes'"
        }
        capture noisily plugin call `plugin_prog' `plugin_varlist' `restriction', "`plugin_cfg_arg'"
        local rc = _rc
        if (!`rc' & `xhdfe_read_retry') {
            markout `touse' `varlist' `markvars', strok
            local checked_path 0
            local checked_scope_reason "markout_retry"
        }
    }
    if (!`checked_path') {
        local plugin_cfg_arg : copy local cfg
        if ("$XHDFE_CFG_MACRO_INTERNAL" == "1") {
            local xhdfe_cfg_payload : copy local cfg
            mata: st_local("xhdfe_cfg_bytes", strtrim(strofreal(strlen(st_local("xhdfe_cfg_payload")), "%21.0f")))
            local plugin_cfg_arg "cfg_macro_v1_bytes=`xhdfe_cfg_bytes'"
        }
        capture noisily plugin call `plugin_prog' `plugin_varlist' if `touse', "`plugin_cfg_arg'"
        local rc = _rc
    }
    if (`__xhdfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=plugin_call ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }

    if (`rc' | !`fv_created' | `fv_refit') continue, break
    quietly fvexpand `indepvars' if `esample'
    local fv_left "`r(varlist)'"
    if ("`fv_left'" == "`fv_terms'") continue, break
    local fv_moved : list fv_left - fv_terms
    if ("`fv_moved'" == "") {
        // Every remaining term was already there with the same base and omission marks: the fit stands without the
        // columns of the levels that left, which are zero in the estimation sample.
        local fv_gone : list fv_terms - fv_left
        local coef_indepvars : list coef_indepvars - fv_gone
        local fv_terms "`fv_left'"
        continue, break
    }
    local fv_refit 1
    local fv_sample "`esample'"
    scalar `first_N_full' = scalar(`sNfull')
    scalar `first_singletons' = scalar(`sNsng')
    // The caches and the profile describe the sample of the command: the second fit neither reads nor writes them.
    foreach wfile in absorption_cache fe_structure_cache mobility_profile {
        scalar `first_`wfile'' = scalar(`fail_`wfile'')
        local `wfile'_mode "off"
    }
    }
    // The second fit starts without the singletons; the counts and the notes are those of the first.
    if (`fv_refit' & !`rc') {
        scalar `sNfull' = scalar(`first_N_full')
        scalar `sNsng' = scalar(`first_singletons')
        foreach wfile in absorption_cache fe_structure_cache mobility_profile {
            scalar `fail_`wfile'' = scalar(`first_`wfile'')
        }
    }
    if (`rc') {
        if (`rc' == 2000) {
            quietly count if `touse'
            if (r(N) == 0) {
                di as err "xhdfe: no observations after applying if/in and removing missing values"
            }
            else {
                di as err "xhdfe: no observations left for estimation (all observations may have been dropped as singletons)"
            }
        }
        else if (`rc' == 2001) {
            // The engine's refusal of an empty sample: every row pruned as a singleton.
            di as err "xhdfe: no observations left for estimation (all observations may have been dropped as singletons)"
        }
        exit `rc'
    }

    if ("`xhdfe_runtime_schema'" != "1") {
        di as err "xhdfe: this plugin does not support the installed optsettings() protocol"
        exit 498
    }
    if ("`ram_prepare'"!="") exit
    local gpu_status_code = scalar(`sGpuStatus')
    local gpu_status "not_requested"
    if (`gpu_status_code' == 1) local gpu_status "used"
    else if (`gpu_status_code' == 2) local gpu_status "backend_unavailable"
    else if (`gpu_status_code' == 3) local gpu_status "gpu_absorption_not_converged"
    else if (`gpu_status_code' == 4) local gpu_status "gpu_backend_failed"
    else if (`gpu_status_code' == 5) local gpu_status "cpu_cache_or_profile_result"
    else if (`gpu_status_code' == 7) local gpu_status "weighted_cpu_route"
    else if (`gpu_status_code' == 9) local gpu_status "cpu_restart_after_cuda"

    local thread_limit_reason "none"
    if (scalar(`sThrLimitCode') == 1) local thread_limit_reason "runtime_capacity"
    else if (scalar(`sThrLimitCode') == 2) local thread_limit_reason "auto_policy"
    else if (scalar(`sThrLimitCode') == 3) local thread_limit_reason "auto_max_threads"
    else if (scalar(`sThrLimitCode') == 4) local thread_limit_reason "openmp_unavailable"
    else if (scalar(`sThrLimitCode') == 5) local thread_limit_reason "active_openmp_region"
    else if (scalar(`sThrLimitCode') == 6) local thread_limit_reason "auto_team_coordination"

    // When the user explicitly requests a GPU backend, do not accept CPU
    // fallback results. GPU failures and non-convergence must be surfaced as
    // errors with diagnostics. Codes 7 and 9 explicitly report a CPU route
    // returned by the solver under its own acceptance rules.
    local reject_cpu_gpu = ("`gpu_backend'" != "" & "`gpu_backend'" != "cpu" & scalar(`sGpuUsed') < 0.5 ///
        & !inlist(`gpu_status_code', 7, 9))
    if (`reject_cpu_gpu') {
        local gpu_backend_disp = upper("`gpu_backend'")
        if ("`gpu_status'" == "backend_unavailable") {
            di as err "xhdfe: requested gpubackend(`gpu_backend'), but `gpu_backend_disp' was not available at runtime"
            di as err "xhdfe: check the GPU device/runtime and that xhdfe.plugin was built with `gpu_backend' support"
            di as err "xhdfe: if you rebuilt or switched plugins in this session, restart Stata (discard does not unload the plugin)"
            if ("`gpu_backend'" == "cuda" & "`c(os)'" == "Unix") {
                di as err "xhdfe: the net-install plugin is CPU-only; on a machine with an NVIDIA GPU run {bf:xhdfegpu} once to build and install a CUDA plugin for this hardware"
            }
        }
        else if ("`gpu_status'" == "gpu_absorption_not_converged") {
            di as err "xhdfe: requested gpubackend(`gpu_backend'), but `gpu_backend_disp' absorption did not converge"
            if (scalar(`sGpuAbsIter') < .) {
                di as err "xhdfe: `gpu_backend_disp' absorption reached " %9.0g scalar(`sGpuAbsIter') " iterations without convergence"
            }
            if (scalar(`sConv') == 0 & scalar(`sIter') < .) {
                di as err "xhdfe: CPU fallback is disabled for explicit GPU requests"
            }
            else {
                di as err "xhdfe: CPU fallback is disabled for explicit GPU requests"
            }
        }
        else if ("`gpu_status'" == "gpu_backend_failed") {
            di as err "xhdfe: requested gpubackend(`gpu_backend'), but `gpu_backend_disp' absorption failed before producing a converged result"
            di as err "xhdfe: CPU fallback was rejected because a GPU backend was explicitly requested"
        }
        else if ("`gpu_status'" == "cpu_cache_or_profile_result") {
            di as err "xhdfe: requested gpubackend(`gpu_backend'), but the effective absorption result came from CPU cache/profile state"
            di as err "xhdfe: rerun with matching GPU cache/profile state, disable absorption cache, or clear stale mobility/profile files"
        }
        else {
            di as err "xhdfe: requested gpubackend(`gpu_backend') but the effective backend was CPU"
            di as err "xhdfe: rebuild the plugin with `gpu_backend' support and ensure the requested backend is available at runtime"
            di as err "xhdfe: if you rebuilt or switched plugins in this session, restart Stata (discard does not unload the plugin)"
        }
        exit 498
    }

    if (scalar(`sConv') != 1 | scalar(`sPrecCert') != 1) {
        di as err "xhdfe: HDFE absorption did not pass convergence and precision checks"
        if (scalar(`sIter') < .) {
            di as err "xhdfe: absorption reached " %9.0g scalar(`sIter') " iterations without convergence"
        }
        di as err "xhdfe: requested tolerance = " %12.4e `tolerance'
        di as err "xhdfe: relative residual = " %12.4e scalar(`sAbsResRel')
        di as err "xhdfe: no estimates returned; check scaling, identification and the iteration limit"
        exit 498
    }

    // Refuse to write fixed-effect contributions recovered from a non-converged
    // recovery loop. The estimation coefficients can converge while the FE
    // recovery sweep does not; saving those FEs would silently violate the
    // requested tolerance. Drop the (already-written) FE output variables so a
    // failed command leaves no imprecise output behind.
    if (`store_fes' & scalar(`sFeRecConv') == 0) {
        foreach v of local fe_out_vars {
            capture drop `v'
        }
        di as err "xhdfe: fixed-effect recovery did not converge"
        if (scalar(`sFeRecIter') < .) {
            di as err "xhdfe: FE recovery reached " %9.0g scalar(`sFeRecIter') " iterations without convergence"
        }
        if (scalar(`sFeRecMaxDelta') < .) {
            di as err "xhdfe: final FE recovery max change = " %12.4e scalar(`sFeRecMaxDelta')
        }
        di as err "xhdfe: no estimates or fixed effects returned; check scaling and the iteration limit"
        exit 498
    }

    // Package G (G4, 15dec2026): a cache or profile that was asked for (mode write, or a path given) and could not
    // be written: one note for each, with the path when an option gave it. The estimates and r(0) stay.
    foreach wfile in fe_structure_cache absorption_cache mobility_profile {
        if (scalar(`fail_`wfile'') == 1) {
            local what = cond("`wfile'" == "fe_structure_cache", "FE-structure cache", subinstr("`wfile'", "_", " ", .))
            if (`"``wfile''"' == "") di as txt "Note: the `what' could not be written; the estimates are not affected."
            else di as txt "Note: the `what' could not be written to " as res `"``wfile''"' as txt "; the estimates are not affected."
        }
    }

    // Stata postestimation (e.g., test/lincom) fails if e(V) has missing values.
    // The plugin uses missing for the intercept variance when it is not identified.
    mata: _xhdfe_fix_v("`V'")

    local dof_labels ""
    if (!`have_dof_table' & `nfe' == 0 & `fit_intercept' & "`statstyle'" == "reghdfe") {
        matrix `dof_table' = (1, 0, 1, 0, 0)
        matrix rownames `dof_table' = _cons
        matrix colnames `dof_table' = Categories Redundant "Num Coefs" "Inexact?" "Nested?"
        local dof_labels "_cons"
        local have_dof_table 1
    }
    else if (`have_dof_table') {
        local dof_display_rows 0
        forvalues i = 1/`nfe' {
            local kind : word `i' of `absorb_kinds'
            local slopeintercept : word `i' of `absorb_slopeintercepts'
            if ("`kind'" == "slope" & "`slopeintercept'" == "1") {
                local dof_display_rows = `dof_display_rows' + 2
            }
            else {
                local ++dof_display_rows
            }
        }

        tempname dof_display_table
        matrix `dof_display_table' = J(`dof_display_rows', 5, .)
        local dof_rowstripe ""
        local dof_new_i 0

        forvalues dof_i = 1/`nfe' {
            local entry : word `dof_i' of `absorb_ordered'
            local label : word `dof_i' of `absorb_display'
            if ("`label'" == "") local label "`entry'"
            local kind : word `dof_i' of `absorb_kinds'
            local slopeintercept : word `dof_i' of `absorb_slopeintercepts'

            if ("`kind'" == "slope") {
                local group_label : word `dof_i' of `absorb_carriers'
                local slope_label "`group_label'#`:word `dof_i' of `absorb_slopes''"

                // Prefer the plugin-provided count of distinct FE levels in
                // e(sample) (dof_table col 6); the egen-tag recount below is
                // a fallback only (it costs a full-dataset sort per slope
                // term, ~84s on 56M rows).
                local base_levels = `dof_table'[`dof_i',6]
                if (missing(`base_levels')) {
                    local feid : word `dof_i' of `fe_ids'
                    tempvar dof_tag
                    quietly egen byte `dof_tag' = tag(`feid') if `esample'
                    quietly count if `dof_tag'
                    local base_levels = r(N)
                    capture drop `dof_tag'
                }

                local total_levels = `dof_table'[`dof_i',1]
                local total_redundant = `dof_table'[`dof_i',2]
                local inexact = `dof_table'[`dof_i',4]
                local nested = `dof_table'[`dof_i',5]

                if ("`slopeintercept'" == "1") {
                    local base_redundant = `dof_table'[`dof_i',7]
                    if (missing(`base_redundant')) local base_redundant 0
                    local base_redundant = min(max(`base_redundant', 0), `base_levels')
                    local slope_redundant = min(max(`total_redundant' - `base_redundant', 0), `base_levels')
                    local base_coefs = `base_levels' - `base_redundant'
                    local slope_coefs = `base_levels' - `slope_redundant'

                    local ++dof_new_i
                    matrix `dof_display_table'[`dof_new_i',1] = `base_levels'
                    matrix `dof_display_table'[`dof_new_i',2] = `base_redundant'
                    matrix `dof_display_table'[`dof_new_i',3] = `base_coefs'
                    matrix `dof_display_table'[`dof_new_i',4] = `inexact'
                    matrix `dof_display_table'[`dof_new_i',5] = `nested'
                    local dof_labels "`dof_labels' `group_label'"
                    local rn "`group_label'"
                    local rn : subinstr local rn "##" "_X_" , all
                    local rn : subinstr local rn "#" "_X_" , all
                    local rn : subinstr local rn "." "_" , all
                    if (strlen("`rn'") > 28) local rn "FE`dof_new_i'"
                    capture confirm name `rn'
                    if (_rc) local rn "FE`dof_new_i'"
                    local dof_rowstripe "`dof_rowstripe' 1.`rn'"

                    local ++dof_new_i
                    matrix `dof_display_table'[`dof_new_i',1] = `base_levels'
                    matrix `dof_display_table'[`dof_new_i',2] = `slope_redundant'
                    matrix `dof_display_table'[`dof_new_i',3] = `slope_coefs'
                    matrix `dof_display_table'[`dof_new_i',4] = 1
                    matrix `dof_display_table'[`dof_new_i',5] = 0
                    local dof_labels "`dof_labels' `slope_label'"
                    local rn "`slope_label'"
                    local rn : subinstr local rn "##" "_X_" , all
                    local rn : subinstr local rn "#" "_X_" , all
                    local rn : subinstr local rn "." "_" , all
                    if (strlen("`rn'") > 28) local rn "FE`dof_new_i'"
                    capture confirm name `rn'
                    if (_rc) local rn "FE`dof_new_i'"
                    local dof_rowstripe "`dof_rowstripe' 1.`rn'"
                }
                else {
                    local slope_coefs = `dof_table'[`dof_i',3]
                    local slope_redundant = max(`base_levels' - `slope_coefs', 0)

                    local ++dof_new_i
                    matrix `dof_display_table'[`dof_new_i',1] = `base_levels'
                    matrix `dof_display_table'[`dof_new_i',2] = `slope_redundant'
                    matrix `dof_display_table'[`dof_new_i',3] = `slope_coefs'
                    matrix `dof_display_table'[`dof_new_i',4] = 1
                    matrix `dof_display_table'[`dof_new_i',5] = 0
                    local dof_labels "`dof_labels' `slope_label'"
                    local rn "`slope_label'"
                    local rn : subinstr local rn "##" "_X_" , all
                    local rn : subinstr local rn "#" "_X_" , all
                    local rn : subinstr local rn "." "_" , all
                    if (strlen("`rn'") > 28) local rn "FE`dof_new_i'"
                    capture confirm name `rn'
                    if (_rc) local rn "FE`dof_new_i'"
                    local dof_rowstripe "`dof_rowstripe' 1.`rn'"
                }
            }
            else {
                local ++dof_new_i
                forvalues c = 1/5 {
                    matrix `dof_display_table'[`dof_new_i',`c'] = `dof_table'[`dof_i',`c']
                }
                local dof_labels "`dof_labels' `label'"
                local rn "`label'"
                local rn : subinstr local rn "##" "_X_" , all
                local rn : subinstr local rn "#" "_X_" , all
                local rn : subinstr local rn "." "_" , all
                if (strlen("`rn'") > 28) local rn "FE`dof_new_i'"
                capture confirm name `rn'
                if (_rc) local rn "FE`dof_new_i'"
                local dof_rowstripe "`dof_rowstripe' 1.`rn'"
            }
        }

        matrix `dof_table' = `dof_display_table'
        matrix rownames `dof_table' = `dof_rowstripe'
        matrix colnames `dof_table' = Categories Redundant "Num Coefs" "Inexact?" "Nested?"
    }

    // Count surviving rows, one per group in group() mode. With weights,
    // the reported N can be a frequency total or a sum of importance weights.
    tempname sumweights
    scalar `sumweights' = .
    if (`has_weight') {
        quietly summarize `wvar' if `esample', meanonly
        scalar `sumweights' = r(sum)
        if (r(N) == 1) error 2001
    }
    else {
        scalar `sumweights' = scalar(`sN')
        if (scalar(`sN') == 1) error 2001
    }

    // The shared C++ core applies the iweight statistics convention.
    tempname iw_N
    scalar `iw_N' = .
    if ("`weight'" == "iweight" & "`se_type'" == "unadjusted") {
        scalar `iw_N' = scalar(`sN')
    }

    // Force-omit regressors spanned by absorbed categorical levels. A slope-only
    // term does not absorb its group's main effect. A regressor that is also a
    // slope variable is left to the plugin, as any other regressor.
    local forced_omit 0
    if (`k' > 0 & "`absorb_omitvars'" != "") {
        local cn : colnames `b'
        local kk = colsof(`b')
        forvalues j = 1/`kk' {
            local name : word `j' of `cn'
            if ("`name'" == "_cons") continue
            if (strpos("`name'", "#") > 0) continue
            if (substr("`name'", 1, 2) == "o.") continue
            local base "`name'"
            if (regexm("`name'", "^[0-9]+[bno]*\.(.+)$")) {
                local base = regexs(1)
            }
            local pos : list posof "`base'" in absorb_omitvars
            if (`pos' == 0) continue

            matrix `b'[1,`j'] = 0
            forvalues jj = 1/`kk' {
                matrix `V'[`j',`jj'] = 0
                matrix `V'[`jj',`j'] = 0
            }
            matrix `omit_reason'[`j',1] = 1
            local forced_omit 1
        }
    }

    // Mark collinear regressors as omitted (Stata-style).
    _ms_findomitted `b' `V'

    // Recompute _cons after forced omissions and IV projection so it matches
    // the reported coefficients on the original (not first-stage fitted) X.
    // On the CPU, with an effect that has intercepts, the plugin's _cons with
    // instruments is already that one: the means of the original columns. The
    // two differ in the last bit, and xhdfe-fast keeps the bits of 2.43.0.
    local plugin_cons = "`tolerance_mode'" != "xhdfe-fast" & `: list posof "cat" in absorb_kinds' > 0 & scalar(`sGpuUsed') < 0.5
    if ((`forced_omit' | (`nendog' > 0 & !`plugin_cons')) & `fit_intercept') {
        local wgt ""
        if (`has_weight') local wgt " [`weight'=`wvar']"
        if ("`weight'" == "pweight") local wgt " [aweight=`wvar']"
        tempname xbarb
        scalar `xbarb' = 0
        local idx = 0
        foreach v of local plugin_indepvars {
            local ++idx
            local bval = `b'[1,`idx']
            if (`bval' != 0 & `bval' < .) {
                quietly summarize `v' `wgt' if `esample', meanonly
                scalar `xbarb' = scalar(`xbarb') + r(mean) * `bval'
            }
        }
        quietly summarize `responsevar' `wgt' if `esample', meanonly
        matrix `b'[1,`k'] = r(mean) - scalar(`xbarb')
    }

    // The plugin reports whether the fitted model contains a constant, explicit
    // or spanned by the absorbed effects. group()/individual() with
    // aggregation(sum) and no ordinary FE level spans it only when the ones
    // vector lies in the span of the membership columns (uniform team size, or
    // a data-dependent combination); otherwise the fit has no intercept and is
    // reported as one: no _cons, uncentered e(tss), noconstant-style e(r2_a).
    if (scalar(`sHasCons') == 0) local model_has_cons 0

    // reghdfe parity: a slope-only absorb() fit has no intercept anywhere, and
    // reghdfe reports no _cons row for it. Drop the recovered constant column
    // (the estimator itself never included it; df_r/df_m are unchanged).
    local report_cons = `fit_intercept'
    if (`fit_intercept' & !`model_has_cons' & `nendog' == 0) {
        if (`p' > 0) {
            matrix `b' = `b'[1, 1..`p']
            matrix `V' = `V'[1..`p', 1..`p']
            matrix `omit_reason' = `omit_reason'[1..`p', 1]
            local k = `p'
        }
        // Without regressors no parameter is left, as in a fit of absorbed slopes alone.
        else local empty_parameter_model 1
        local report_cons 0
    }

    // reghdfe/Stata parity for factor variables: re-insert base and omitted
    // levels as structural-zero columns with canonical stripe names, so e(b)
    // carries e.g. "1b.cat" (base) and "2.cat" keeps its real coefficient
    // instead of being re-marked as the base level by ereturn post.
    if (`fv_created') {
        // fv_terms is the expansion on the estimation sample, coefnames the terms sent to the plugin.
        mata: _xhdfe_expand_fv_base("`b'", "`V'", "`omit_reason'", "`fv_terms'", "`coefnames'")
    }

    // Remove only the published intercept, after restoring the FV stripe.
    // Keep the fitted intercept for the statistics and saved residuals.
    if (`hidden_constant') {
        local report_cons 0
        local k = colsof(`b') - 1
        local empty_parameter_model = (`k' == 0)
        if (`k' > 0) {
            matrix `b' = `b'[1, 1..`k']
            matrix `V' = `V'[1..`k', 1..`k']
            matrix `omit_reason' = `omit_reason'[1..`k', 1]
        }
    }

    local absorb_ordered = strtrim("`absorb_ordered'")
    local absorb_display = strtrim("`absorb_display'")
    local cluster_display = strtrim("`cluster_display'")
    local cluster_list = strtrim("`cluster_list'")

    // Effective model degrees of freedom (exclude omitted coefficients).
    local cn : colnames `b'
    local kk = colsof(`b')
    local df_m_eff 0
    forvalues j = 1/`kk' {
        local name : word `j' of `cn'
        if ("`name'" == "_cons") continue
        // Prefer explicit omission tracking from C++/forced omission pass.
        if (`omit_reason'[`j',1] > 0) continue
        local ++df_m_eff
    }

    // Post results. ereturn post's dof() option requires a nonnegative value
    // and silently converts negatives to missing. When the model is saturated
    // (df_r <= 0), omit dof() here and set e(df_r) via ereturn scalar so
    // reghdfe-style negative residual df is reported as-is.
    local dof_raw = scalar(`sDFr')
    local dof_arg ""
    if (!missing(`dof_raw') & `dof_raw' >= 0) {
        local dof_arg "dof(`dof_raw')"
    }
    local esample_postopt "esample(`esample')"
    if ("`nosample'" != "") local esample_postopt ""
    if (`empty_parameter_model') {
        ereturn post, `esample_postopt' obs(`=scalar(`sN')') `dof_arg' depname(`depvar')
    }
    else {
        ereturn post `b' `V', `esample_postopt' obs(`=scalar(`sN')') `dof_arg' depname(`depvar') buildfvinfo
    }
    // obs() can leave e(N) missing for large frequency totals.
    if ("`weight'" == "fweight") ereturn scalar N = scalar(`sN')
    if (!missing(`dof_raw') & `dof_raw' < 0) {
        ereturn scalar df_r = `dof_raw'
    }
    ereturn local cmd "xhdfe"
    ereturn local cmdline `"xhdfe `cmdline'"'
    ereturn local title "HDFE Linear regression"
    ereturn local depvar "`depvar'"
    local reported_indepvars "`coef_indepvars'"
    local reported_absvars "`absorb_ordered'"
    local reported_absorb "`absorb_display'"
    local reported_extended
    local n_hdfe_report = `nfe'
    if (`nfe' == 0 & `have_dof_table') local n_hdfe_report 1
    if ("`reghdfecompat'" != "") {
        mata: _xhdfe_compat_names()
        ereturn scalar reghdfecompat = 1
        ereturn local reghdfe_reference "6.14.1"
        ereturn local reghdfe_changes "`reghdfe_changes'"
    }
    ereturn local indepvars "`reported_indepvars'"
    ereturn local absorb "`reported_absorb'"
    // Canonical absorbed-variable names (reghdfe-compatible): underlying variables, not aliases.
    ereturn local absvars "`reported_absvars'"
    // One word per row of e(dof_table): the intercepts and each slope of a term apart.
    local extended_absvars
    forvalues i = 1/`nfe' {
        local carrier : word `i' of `absorb_carriers'
        local slope : word `i' of `absorb_slopes'
        local slopeintercept : word `i' of `absorb_slopeintercepts'
        if ("`slopeintercept'" != "0") local extended_absvars "`extended_absvars' `carrier'"
        if ("`slope'" != ".") local extended_absvars "`extended_absvars' `carrier'#`slope'"
    }
    if ("`reghdfecompat'" != "" & !`nfe') local extended_absvars "_cons"
    if ("`reported_extended'" != "") local extended_absvars "`reported_extended'"
    ereturn local extended_absvars = strtrim("`extended_absvars'")
    // Keep alias/display labels available for UI/reporting.
    ereturn local absorb_labels "`reported_absorb'"
    local title_count = `nfe'
    if ("`reghdfecompat'" != "") local title_count = `n_hdfe_report'
    if (`title_count' > 0) {
        local title2 "Absorbing `title_count' HDFE group"
        if (`title_count' != 1) local title2 "Absorbing `title_count' HDFE groups"
        ereturn local title2 "`title2'"
    }
    local dofmethod "pairwise clusters continuous"
    if ("`dofadjustments'" != "") {
        foreach word in all none firstpair pairwise clusters continuous {
            local dof_`word' : list word in dof_requested
        }
        local dofmethod ""
        if (`dof_all') local dofmethod "pairwise clusters continuous"
        else if (!`dof_none') {
            if (`dof_firstpair') local dofmethod "firstpair"
            else if (`dof_pairwise') local dofmethod "pairwise"
            if (`dof_clusters') local dofmethod "`dofmethod' clusters"
            if (`dof_continuous') local dofmethod "`dofmethod' continuous"
        }
    }
    local dofmethod : list retokenize dofmethod
    ereturn local dofmethod "`dofmethod'"
    if ("`dof_labels'" != "") {
        ereturn local dof_labels "`dof_labels'"
    }
    ereturn local predict "xhdfe_p"
    ereturn local marginsnotok "Residuals SCore"
    ereturn local footnote "xhdfe__footnote"
    ereturn local estat_cmd "xhdfe_estat"
    ereturn local model "ols"
    if (`has_weight') {
        ereturn local wtype "`weight'"
        ereturn local wexp "`exp'"
    }
    quietly _xhdfe_package_version
    ereturn local version "`r(package_version)'"
    if ("`nowarn'" != "") {
        ereturn local nowarn "nowarn"
    }
    if (`store_resid') {
        ereturn local resid "`resid_var'"
    }
    if ("`group'" != "") {
        ereturn local group "`group'"
    }
    if (`has_individual') {
        ereturn local individual "`individual'"
        ereturn local aggregation "`aggregation'"
    }
    if ("`cluster_list'" != "") {
        ereturn local clustvar "`cluster_display'"
        forvalues j = 1/`nclust' {
            ereturn local clustvar`j' : word `j' of `cluster_display'
        }
        ereturn local title3 "Statistics robust to heteroskedasticity"
        if (`dkraay_bw' >= 0) ereturn local title4 "and autocorrelation (Driscoll-Kraay)"
        if ("`cluster_diag_mat'" != "") {
            ereturn scalar N_clustervars = `nclust'
            forvalues j = 1/`nclust' {
                tempname clust_count
                local mask = 2^(`j' - 1)
                scalar `clust_count' = `cluster_diag_mat'[`mask',1]
                ereturn scalar N_clust`j' = `clust_count'
            }
        }
    }
    if ("`se_type'" == "cluster") {
        ereturn local vce "cluster"
        ereturn local vcetype "Robust"
        if (`dkraay_bw' >= 0) {
            local dkraay_T = scalar(`sNclust')
            local dkraay_used = `dkraay_bw'
            if (`dkraay_used' == 0) local dkraay_used = floor(4 * (`dkraay_T'/100)^(2/9)) + 1
            local dkraay_used = min(`dkraay_used', `dkraay_T')
            ereturn local vce "dkraay"
            if ("`reghdfecompat'" == "") ereturn local vcetype "Driscoll-Kraay"
            ereturn local dkraay_timevar "`dkraay_timevar'"
            ereturn scalar dkraay_bw = `dkraay_used'
            ereturn scalar dkraay_lags = `dkraay_used' - 1
            if (`dkraay_bw' > `dkraay_T') {
                di as txt "note: Driscoll-Kraay bandwidth reduced to `dkraay_T' observed time periods"
            }
        }
    }
    else if ("`se_type'" == "robust") {
        ereturn local vce "robust"
        ereturn local vcetype "Robust"
    }
    else {
        ereturn local vce "ols"
    }
    ereturn scalar N_full = scalar(`sNfull')
    if ("`weight'" == "iweight" & "`se_type'" == "unadjusted") {
        ereturn scalar N = scalar(`iw_N')
        // For group() the plugin has already counted one weight per group.
        if (!`group_mode') {
            ereturn scalar N_full = floor(scalar(`iw_sum_full'))
        }
    }
    ereturn scalar num_singletons = scalar(`sNsng')
    ereturn scalar sumweights = scalar(`sumweights')
    ereturn scalar drop_singletons = `drop_singletons'
    ereturn scalar df_r_unadj = scalar(`sDFRUnadj')
    ereturn scalar df_a = scalar(`sDFa')
    ereturn scalar df_a_levels = scalar(`sDFaLevels')
    ereturn scalar df_a_exact = scalar(`sDFaExact')
    ereturn scalar df_a_nested = scalar(`sDFaNested')
    if (missing(e(df_a_nested))) ereturn scalar df_a_nested = 0
    ereturn scalar df_a_initial = e(df_a_levels)
    ereturn scalar df_a_redundant = e(df_a_initial) - e(df_a)
    if (e(df_a_redundant) < 0) ereturn scalar df_a_redundant = 0
    ereturn scalar N_hdfe = `n_hdfe_report'
    if (`have_dof_table') ereturn scalar N_hdfe_extended = rowsof(`dof_table')
    else ereturn scalar N_hdfe_extended = `n_hdfe_report'
    if (`have_dof_table') {
        ereturn matrix dof_table = `dof_table'
    }
    if (`k' > 0) {
        if (!`empty_parameter_model') ereturn matrix omit_reason = `omit_reason'
    }
    ereturn scalar r2 = scalar(`sR2')
    ereturn scalar r2_within = scalar(`sR2w')
    ereturn scalar sigma2 = scalar(`sSig2')
    ereturn scalar rss = scalar(`sRss')
    ereturn scalar tss = scalar(`sTss')
    // group()/individual() with aggregation(sum): the regressors can contain a constant that the effects do not, as a
    // column of ones or every indicator of a factor (ibn.h). The total sum of squares is then about the mean, as in
    // reghdfe and regress. The tests below on the total of the fit stay on scalar(`sTss').
    local centred_total = scalar(`sTssCentred') < .
    if (`centred_total' & scalar(`sTssCentred') != scalar(`sTss')) {
        ereturn scalar tss = scalar(`sTssCentred')
        ereturn scalar r2 = cond(e(tss) > 0, 1 - e(rss)/e(tss), .)
    }
    ereturn scalar tss_within = scalar(`sTssw')
    ereturn scalar saturated = scalar(`sSat')
    ereturn local saturation_basis "`xhdfe_saturation_basis'"
    if (`nfe' == 0) {
        ereturn scalar r2_within = e(r2)
        ereturn scalar tss_within = e(tss)
    }
    ereturn scalar rmse = sqrt(e(sigma2))
    ereturn scalar iterations = scalar(`sIter')
    if ("`rcpu'"!="") {
        if ("`ram_ticket'"=="") {
            di as err "rcpu requires the matching RAM plugin in a fresh session"
            exit 498
        }
        ereturn local rcpu_route = cond(`ram_projection',"projection",cond(`ram_structure',"structure","columns"))
        ereturn scalar rcpu_subsets = `ram_subsets'
        ereturn local rcpu_reason "`ram_reason'"
        foreach k in ticket generation structure_hit projection_hit prepared_hit borrowed origin_iterations origin_certified ///
            readers workers checked_bytes copy_bytes structure_bytes projection_bytes projection_cols verify_s ///
            materialise_s prepare_s absorb_s inference_s sample_s {
            ereturn scalar rcpu_`k' = `ram_`k''
        }
        if (`ram_projection_hit') local xhdfe_ssor_status rcpu_projection
    }
    ereturn scalar ic = scalar(`sIter')
    ereturn scalar converged = scalar(`sConv')
    ereturn scalar abs_residual = scalar(`sAbsRes')
    ereturn scalar abs_residual_rel = scalar(`sAbsResRel')
    ereturn scalar krylov_internal_tolerance = scalar(`sKryTol')
    ereturn scalar krylov_max_final_backward_error = scalar(`sKryBack')
    ereturn scalar krylov_max_condition = scalar(`sKryCond')
    ereturn scalar krylov_max_cond_backerr = scalar(`sKryCondBack')
    ereturn scalar auto_retry_policy_enabled = scalar(`sAutoRetryPolicy')
    ereturn scalar auto_retry_eligible = scalar(`sAutoRetryEligible')
    ereturn scalar auto_retry_fired = scalar(`sAutoRetryFired')
    ereturn scalar auto_retry_status_code = scalar(`sAutoRetryStatus')
    ereturn scalar auto_retry_primary_method = scalar(`sAutoRetryPrimaryMethod')
    ereturn scalar auto_retry_primary_iterations = scalar(`sAutoRetryPrimaryIter')
    ereturn scalar auto_retry_primary_abs_res_rel = scalar(`sAutoRetryPrimaryRel')
    ereturn scalar auto_retry_iterations = scalar(`sAutoRetryIter')
    ereturn scalar auto_retry_abs_res_rel = scalar(`sAutoRetryRel')
    ereturn scalar auto_retry_elapsed_seconds = scalar(`sAutoRetrySeconds')
    local auto_retry_status "ineligible"
    if (scalar(`sAutoRetryStatus') == 1) local auto_retry_status "below_trigger"
    else if (scalar(`sAutoRetryStatus') == 2) local auto_retry_status "used"
    else if (scalar(`sAutoRetryStatus') == 3) local auto_retry_status "failed"
    else if (scalar(`sAutoRetryStatus') == 4) local auto_retry_status "left_early"
    ereturn local auto_retry_status "`auto_retry_status'"
    ereturn scalar slope_block_checked = scalar(`sSlopeBlockChecked')
    ereturn scalar slope_block_residual_rel = scalar(`sSlopeBlockRel')
    ereturn scalar slope_block_frobenius_rel = scalar(`sSlopeBlockFrob')
    ereturn scalar slope_block_rms_rel = scalar(`sSlopeBlockRms')
    ereturn scalar slope_block_max_rel = scalar(`sSlopeBlockMax')
    ereturn scalar slope_block_skipped_max_rel = scalar(`sSlopeBlockSkipped')
    ereturn scalar slope_certificate_worst_fe = scalar(`sSlopeWorstFe')
    ereturn scalar slope_certificate_worst_moment = scalar(`sSlopeWorstMoment')
    ereturn scalar slope_accuracy_retry_stages = scalar(`sSlopeRetryStages')
    ereturn scalar slope_accuracy_retry_iterations = scalar(`sSlopeRetryIter')
    ereturn scalar slope_internal_tolerance = scalar(`sSlopeInternalTol')
    ereturn scalar precision_certified = scalar(`sPrecCert')
    if (`store_fes') {
        ereturn scalar fe_recovery_converged = scalar(`sFeRecConv')
        ereturn scalar fe_recovery_iterations = scalar(`sFeRecIter')
        ereturn scalar fe_recovery_max_delta = scalar(`sFeRecMaxDelta')
    }
    ereturn scalar report_constant = `report_cons'
    ereturn scalar threads_used = scalar(`sThr')
    ereturn scalar threads_requested = scalar(`sThrReq')
    ereturn scalar threads_effective = scalar(`sThrEff')
    ereturn scalar parallel_workers_active = scalar(`sThrActive')
    ereturn scalar thread_capacity = scalar(`sThrCap')
    ereturn scalar openmp_enabled = scalar(`sOmpEnabled')
    ereturn scalar thread_limit_code = scalar(`sThrLimitCode')
    ereturn local thread_limit_reason "`thread_limit_reason'"
    ereturn scalar gpu_used = scalar(`sGpuUsed')
    ereturn scalar gpu_status_code = scalar(`sGpuStatus')
    ereturn scalar gpu_attempted = scalar(`sGpuAttempted')
    ereturn scalar gpu_absorption_converged = scalar(`sGpuAbsConv')
    ereturn scalar gpu_absorption_iterations = scalar(`sGpuAbsIter')
    ereturn scalar cuda_tail_code = scalar(`sCudaTail')
    local cuda_tail "none"
    if (scalar(`sCudaTail') == 1) local cuda_tail "device-lsmr"
    else if (scalar(`sCudaTail') == 2) local cuda_tail "host-mlsmr"
    else if (scalar(`sCudaTail') == 3) local cuda_tail "host-mlsmr-restart"
    ereturn local cuda_tail "`cuda_tail'"
    if ("`cuda_tail'" == "host-mlsmr") ereturn local cuda_tail_source cuda_sweeps
    else if ("`cuda_tail'" == "host-mlsmr-restart") ereturn local cuda_tail_source original_data
    ereturn local gpu_status "`gpu_status'"
    ereturn local tolerance_mode "`tolerance_mode'"
    if ("`gpu_backend'" != "") {
        ereturn local gpu_backend_requested "`gpu_backend'"
        if (e(gpu_used) > 0.5) ereturn local gpu_backend "`gpu_backend'"
        else ereturn local gpu_backend "cpu"
    }
    else if (e(gpu_used) > 0.5) {
        // GPU was used but selected via the XHDFE_GPU_BACKEND environment
        // variable rather than the gpubackend() option; surface the backend
        // macros so diagnostics are consistent across both selection paths.
        local gpu_env_backend "`rt_gpu_backend'"
        if (inlist("`gpu_env_backend'", "cuda", "metal")) {
            ereturn local gpu_backend_requested "`gpu_env_backend'"
            ereturn local gpu_backend "`gpu_env_backend'"
        }
        else {
            ereturn local gpu_backend "cuda"
        }
    }
    else if (inlist(e(gpu_status_code), 7, 9)) {
        // A documented CPU result of a CUDA request selected by the
        // environment or the build's default backend.
        ereturn local gpu_backend_requested "cuda"
        ereturn local gpu_backend "cpu"
    }
    if (e(gpu_status_code) == 7) {
        di as txt "note: weighted fit absorbed on the CPU (e(gpu_status) = weighted_cpu_route); see {help xhdfe##gpu_weighted_cpu_route:weighted fits on CUDA}"
    }
    ereturn scalar absorption_method_used = scalar(`sMeth')
    ereturn scalar reduced_pcg_status = scalar(`sRpcgStatus')
    ereturn local reduced_pcg_reason "`xhdfe_rpcg_reason'"
    ereturn scalar reduced_pcg_discarded_iterations = scalar(`sRpcgDisc')
    // The finer blocks of the tier's segment pass and the read (package D).
    // The source of a request the plugin received is the option or the global.
    if ("`xhdfe_rpcg_fine_source'" == "request") local xhdfe_rpcg_fine_source "`reduced_pcg_fine_from'"
    if ("`xhdfe_read_pretouch_source'" == "request") local xhdfe_read_pretouch_source "`read_pretouch_from'"
    ereturn local reduced_pcg_fine_request "`xhdfe_rpcg_fine_request'"
    ereturn local reduced_pcg_fine_source "`xhdfe_rpcg_fine_source'"
    ereturn scalar reduced_pcg_fine_used = scalar(`sRpcgFineUsed')
    ereturn scalar reduced_pcg_fine_parts = scalar(`sRpcgFineParts')
    ereturn scalar reduced_pcg_hinted_applies = scalar(`sRpcgHinted')
    ereturn scalar reduced_pcg_fine_alloc_failed = scalar(`sRpcgFineAllocFail')
    ereturn scalar reduced_pcg_fine_retry = scalar(`sRpcgFineRetry')
    ereturn scalar reduced_pcg_fine_retry_factor = scalar(`sRpcgFineRetryFactor')
    ereturn scalar reduced_pcg_fine_retry_parts = scalar(`sRpcgFineRetryParts')
    ereturn scalar reduced_pcg_fine_retry_iters = scalar(`sRpcgFineRetryIter')
    ereturn scalar reduced_pcg_cache_hit = scalar(`sRpcgCacheHit')
    ereturn scalar reduced_pcg_ssor_requested = ("`ssor_option'" == "on")
    ereturn scalar reduced_pcg_ssor_used = (`xhdfe_ssor_products' > 0)
    ereturn scalar reduced_pcg_ssor_products = `xhdfe_ssor_products'
    ereturn local reduced_pcg_ssor_status "`xhdfe_ssor_status'"
    ereturn local checked_read_request "`checkedread'"
    ereturn scalar checked_read = `checked_path'
    if (`checked_path') local checked_scope_reason "completed"
    ereturn local checked_read_scope_reason "`checked_scope_reason'"
    ereturn scalar read_sample_retry = `xhdfe_read_retry'
    ereturn local read_sample_retry_reason "`xhdfe_read_sample_retry_reason'"
    ereturn local read_sample_retry_stats "`xhdfe_read_sample_retry_stats'"
    ereturn scalar ssor_checked_read = (`checked_path' > 0)
    ereturn scalar ssor_sample_retry = `xhdfe_read_retry'
    if (`slope_solver_builtin') local xhdfe_slope_solver_source "builtin"
    if ("`xhdfe_opt_slope_source'" == "3") local xhdfe_slope_solver_source "environment"
    foreach field in request source used status reason tried {
        ereturn local slope_solver_`field' "`xhdfe_slope_solver_`field''"
    }
    ereturn scalar slope_solver_discarded_iters = scalar(`sSlopeSolverDiscard')
    ereturn scalar slope_solver_scores_used = scalar(`sSlopeSolverScores')
    ereturn scalar slope_solver_csr_owner_used = scalar(`sSlopeSolverCsr')
    ereturn scalar slope_solver_network_iters = scalar(`sSlopeSolverNetIter')
    ereturn scalar slope_solver_trigger_phase = scalar(`sSlopeSolverTrigPhase')
    ereturn scalar slope_solver_trigger_iter = scalar(`sSlopeSolverTrigIter')
    ereturn scalar slope_solver_trigger_phase_iter = scalar(`sSlopeSolverTrigPhaseIter')
    ereturn scalar read_parallel = scalar(`sReadParallel')
    ereturn scalar read_fallback = scalar(`sReadFallback')
    ereturn scalar read_pretouch = scalar(`sReadPretouch')
    ereturn local read_pretouch_source "`xhdfe_read_pretouch_source'"
    ereturn local read_parallel_reason "`xhdfe_read_parallel_reason'"
    ereturn local read_parallel_final_reason "`xhdfe_read_final_reason'"
    ereturn local read_parallel_limit_reason "`xhdfe_read_limit_reason'"
    ereturn local selection_parallel_reason "`xhdfe_selection_reason'"
    // Only a clustered fit posts e(N_clust). The plugin reports zero when no
    // cluster variable was given, and posting that made `!missing(e(N_clust))`
    // — the usual way to detect clustering — answer yes for every fit.
    // regress and reghdfe leave the scalar unset instead.
    if (scalar(`sNclust') < . & "`cluster_list'" != "") {
        ereturn scalar N_clust = scalar(`sNclust')
    }
    if (scalar(`sClustScale') < .) ereturn scalar cluster_scale = scalar(`sClustScale')
    ereturn scalar vcv_psd_fixed = cond(scalar(`sVcvFix') < ., scalar(`sVcvFix'), 0)
    if ("`cluster_diag_mat'" != "") {
        ereturn matrix cluster_diag = `cluster_diag_mat'
    }

    if ("`cluster_list'" != "" & (missing(e(N_clust)) | e(N_clust) <= 0)) {
        local derived_nclust .
        local have_derived 0
        foreach cl of varlist `cluster_list' {
            quietly levelsof `cl' if e(sample), local(_xhdfe_cluster_levels)
            local cluster_count : word count `_xhdfe_cluster_levels'
            if (!`have_derived' | `cluster_count' < `derived_nclust') {
                local derived_nclust `cluster_count'
                local have_derived 1
            }
        }
        if (`have_derived') {
            ereturn scalar N_clust = `derived_nclust'
        }
    }

    // Optional t df override (fixest-style). The plugin returns a number asked
    // for in t.df, inf included, and it stands: the rule for clusters of
    // statstyle(reghdfe) below is for a call that asks for none, as zero and
    // negative numbers do.
    local t_df_asked = inlist("`ssc_t_df'", "inf", "infinity") | (real("`ssc_t_df'") > 0 & real("`ssc_t_df'") < .)
    // A saturated fit keeps the degrees of freedom returned by the plugin.
    if (e(saturated) & inlist("`ssc_t_df'", "min", "conventional")) local t_df_asked 1
    if (!e(saturated) & "`ssc_t_df'" == "min" & !missing(e(N_clust))) {
        ereturn scalar df_r = e(N_clust) - 1
    }
    else if (!e(saturated) & "`ssc_t_df'" == "conventional" & !missing(e(df_r_unadj))) {
        ereturn scalar df_r = e(df_r_unadj)
    }
    else if (!`t_df_asked' & "`cluster_list'" != "" & "`statstyle'" == "reghdfe" & !missing(e(N_clust)) & e(N_clust) > 0) {
        local df_r_base = e(df_r)
        if (!missing(e(df_r_unadj))) local df_r_base = e(df_r_unadj)
        ereturn scalar df_r = min(`df_r_base', e(N_clust) - 1)
    }

    local used_df_r = e(df_r_unadj)
    if ("`statstyle'" == "reghdfe") {
        local df_a_nested = e(df_a_nested)
        if (missing(`df_a_nested')) local df_a_nested 0
        local used_df_r = `used_df_r' - `df_a_nested'
    }
    local derived_df_positive = !missing(`used_df_r') & `used_df_r' > 0

    ereturn scalar df_m = `df_m_eff'
    ereturn scalar rank = cond(!missing(scalar(`sTss')) & scalar(`sTss') == 0, 0, `df_m_eff')
    // Guard: treat missing e(df_r) as invalid (Stata orders missing as +infinity,
    // so the raw comparison e(df_r) > 0 would be true for missing).
    if (`df_m_eff' > 0 & !missing(e(df_r)) & e(df_r) > 0 & ///
        ("`statstyle'" != "reghdfe" | `derived_df_positive')) {
        local keep_cols
        local idx = 0
        foreach name of local cn {
            local ++idx
            if ("`name'" == "_cons") continue
            if (e(omit_reason)[`idx',1] > 0) continue
            local keep_cols "`keep_cols' `idx'"
        }

        tempname b1 V1 Vinv W Fstat
        matrix `b1' = J(1, `df_m_eff', .)
        matrix `V1' = J(`df_m_eff', `df_m_eff', .)

        local ii = 0
        foreach c of local keep_cols {
            local ++ii
            matrix `b1'[1,`ii'] = e(b)[1,`c']

            local jj = 0
            foreach c2 of local keep_cols {
                local ++jj
                matrix `V1'[`ii',`jj'] = e(V)[`c',`c2']
            }
        }

        matrix `Vinv' = syminv(`V1')
        local wald_df = rowsof(`Vinv') - diag0cnt(`Vinv')
        scalar `Fstat' = .
        if (`wald_df' > 0) {
            matrix `W' = `b1' * `Vinv' * `b1''
            scalar `Fstat' = `W'[1,1] / `wald_df'
        }
        if (`wald_df' > 0 & !missing(`Fstat') & ///
            ("`statstyle'" != "reghdfe" | `wald_df' == `df_m_eff')) {
            ereturn scalar F = `Fstat'
            ereturn scalar p = Ftail(`wald_df', e(df_r), `Fstat')
        }
    }
    // An F that cannot be computed is published as missing, as in reghdfe.
    if (missing(e(F))) ereturn scalar F = .

    ereturn scalar mss = .
    if (!missing(e(rss)) & !missing(e(tss))) {
        ereturn scalar mss = e(tss) - e(rss)
    }
    ereturn scalar ll = .
    ereturn scalar ll_0 = .
    if (!missing(e(rss)) & e(rss) > 0 & !missing(e(tss_within)) & e(tss_within) > 0) {
        ereturn scalar ll   = -0.5 * (e(N)*ln(2*_pi) + e(N)*ln(e(rss)/e(N)) + e(N))
        ereturn scalar ll_0 = -0.5 * (e(N)*ln(2*_pi) + e(N)*ln(e(tss_within)/e(N)) + e(N))
    }

    if (!missing(`used_df_r') & `used_df_r' > 0 & !missing(e(rss)) & e(rss) >= 0) {
        ereturn scalar rmse = sqrt( e(rss) / `used_df_r' )
    }
    else if ("`statstyle'" == "reghdfe" & !missing(`used_df_r') & ///
             `used_df_r' == 0 & !missing(e(rss)) & e(rss) >= 0) {
        ereturn scalar rmse = sqrt( e(rss) )
    }
    if (!missing(`used_df_r') & `used_df_r' > 0 & !missing(scalar(`sTss')) & scalar(`sTss') > 0) {
        if (e(tss) > 0) ereturn scalar r2_a = 1 - (e(rss)/`used_df_r') / ( e(tss) / (e(N)-(`model_has_cons' | `centred_total')) )
        if (!missing(e(tss_within)) & e(tss_within) > 0) {
            ereturn scalar r2_a_within = 1 - (e(rss)/`used_df_r') / ( e(tss_within) / (`used_df_r'+e(df_m)) )
        }
    }
    else if ("`statstyle'" == "reghdfe" & !`has_individual' & ///
             !missing(`used_df_r') & `used_df_r' <= 0) {
        // Residual mean square, and therefore adjusted R-squared, is undefined.
        ereturn scalar r2_a = .
        ereturn scalar r2_a_within = .
    }
    else if (("`statstyle'" == "legacy" | `has_individual') & ///
             !missing(`used_df_r') & `used_df_r' <= 0 & ///
             !missing(e(df_r)) & e(df_r) <= 0 & ///
             !missing(e(rss)) & !missing(scalar(`sTss')) & scalar(`sTss') > 0 & ///
             e(rss) <= 1e-8 * scalar(`sTss')) {
        // Preserve legacy and group/individual saturated-fit display conventions.
        if (e(tss) > 0) ereturn scalar r2_a = 1
        if (!missing(e(tss_within)) & e(tss_within) > 0) {
            ereturn scalar r2_a_within = 1
        }
    }

    // The saved residuals carry the identifier of their fit, which predict
    // compares with that of the estimates in use.
    if (`store_resid') {
        mata: st_local("fit_id", _xhdfe_fit_id("`resid_var'", "`responsevar'"))
        char `resid_var'[xhdfe_resid_id] "`fit_id'"
        ereturn hidden local resid_id "`fit_id'"
    }

    mata: st_local("compat_ignored", strtrim(st_local("compat_ignored")))
    if (`"`compat_ignored'"' != "" & "`nowarn'" == "") {
        di as txt `"(note: ignored reghdfe-compat options: `compat_ignored')"'
    }

    if (`__xhdfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=post_plugin ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }

    local display_opts
    foreach opt in noheader notable nofootnote noomitted noempty noci nopvalues ///
        baselevels allbaselevels vsquish nolstretch nofvlabel noemptycells coeflegend selegend ///
        omitted emptycells fvlabel lstretch abbrev noabbrev cnsreport nocnsreport fullcnsreport ///
        noallbaselevels nobaselevels coding versus compare markdown {
        if ("``opt''" != "") local display_opts "`display_opts' `opt'"
    }
    if ("`citype'" != "") local display_opts `"`display_opts' `citype'"'
    if ("`cformat'" != "") local display_opts `"`display_opts' cformat(`cformat')"'
    if ("`pformat'" != "") local display_opts `"`display_opts' pformat(`pformat')"'
    if ("`sformat'" != "") local display_opts `"`display_opts' sformat(`sformat')"'
    if (`fvwrap' > 0) local display_opts "`display_opts' fvwrap(`fvwrap')"
    if ("`quietdisplay'" == "off") local display_opts "`display_opts' quietdisplay(off)"
    // ereturn display in supported Stata versions accepts fvwrap() but not
    // fvwrapon(); parse fvwrapon() for compatibility and leave display stable.

    if (`nendog' > 0) {
        // Retain expanded variable names and estimation settings for on-demand
        // first stages. Do not carry generated FE IDs, savefe/residual targets,
        // or disk-cache paths into the auxiliary regressions.
        local exogenous : list indepvars_raw - endogenous
        local excluded : list instruments - exogenous
        local excluded : list uniq excluded
        ereturn local endogenous "`endogenous'"
        ereturn local exogenous "`exogenous'"
        ereturn local instruments "`excluded'"
        // Check the original inputs by exact name before any later refit.
        local fsinputs : list absorb_markvars - absorb_temp_vars
        local fsinputs "`fsinputs' `absorb_temp_bases' `cluster_markvars' `exogenous' `excluded' `endogenous' `wvar_full'"
        local fsinputs : list uniq fsinputs
        ereturn local firststage_inputs "`fsinputs'"
        if ("`wvar_full'" != "") ereturn local firststage_wvar "`wvar_full'"
        // Temporal slopes depend on the full declaration. Driscoll-Kraay
        // groups observations by the time variable alone.
        if (regexm("`absorb_slopes'", "(^| )c[.][LlFfDdSs][0-9LlFfDdSs]*[.]")) {
            local fs_panel : char _dta[_TSpanel]
            local fs_time : char _dta[_TStvar]
            local fs_delta : char _dta[_TSdelta]
            if ("`fs_panel'" == "") local fs_panel : char _dta[iis]
            if ("`fs_time'" == "") local fs_time : char _dta[tis]
            ereturn local firststage_ts "`fs_panel'|`fs_time'|`fs_delta'"
        }
        else if (`dkraay_bw' >= 0) ereturn local firststage_ts "`dkraay_timevar'"
        local fsopts "tolerance(`tolerance') tolerancemode(`tolerance_mode') maxiter(`maxiter')"
        local fsopts "`fsopts' absorptionmethod(`absorptionmethod') convergence(`convergence')"
        local fsopts "`fsopts' numthreads(`numthreads') defaultthreads(`defaultthreads') maxthreads(`maxthreads')"
        local fsopts "`fsopts' minparallelrows(`minparrows') targetrowsperthread(`targetrpt')"
        local fsopts "`fsopts' statstyle(`statstyle') jacobirelaxation(`jacobirelaxation')"
        local fsopts "`fsopts' `keepsingletons' `noconstant' `constant' `noabsorb' `symmetricsweep' `nowarn'"
        // Re-parse the same terms without save destinations or temporaries.
        if ("`firststage_absorb'" != "") local fsopts "`fsopts' absorb(`firststage_absorb')"
        if (`dkraay_bw' > 0) local fsopts "`fsopts' vce(dkraay `dkraay_bw')"
        else if (`dkraay_bw' == 0) local fsopts "`fsopts' vce(dkraay)"
        else if ("`se_type'" == "cluster") local fsopts "`fsopts' vce(cluster `cluster_ordered')"
        else local fsopts "`fsopts' vce(`se_type')"
        if (`"`ssc'"' != "") local fsopts `"`fsopts' ssc(`ssc')"'
        if (`"`dofadjustments'"' != "") local fsopts `"`fsopts' dofadjustments(`dofadjustments')"'
        local fsbackend "`gpu_backend'"
        if ("`fsbackend'" == "") local fsbackend "`rt_gpu_backend'"
        if ("`fsbackend'" == "") local fsbackend "cpu"
        local fsopts "`fsopts' gpubackend(`fsbackend')"
        if ("`weightedcpuroute'" == "on") local fsopts "`fsopts' weightedcpuroute(on)"
        if ("`reduced_pcg_request'" != "") local fsopts "`fsopts' reducedpcg(`reduced_pcg_request')"
        if ("`reduced_pcg_cuda_request'" != "") local fsopts "`fsopts' reducedpcgcuda(`reduced_pcg_cuda_request')"
        if ("`reduced_pcg_joint_request'" != "") local fsopts "`fsopts' reducedpcgjoint(`reduced_pcg_joint_request')"
        if ("`reduced_pcg_split_request'" != "") local fsopts "`fsopts' reducedpcgsplit(`reduced_pcg_split_request')"
        if ("`reduced_pcg_runs_request'" != "") local fsopts "`fsopts' reducedpcgruns(`reduced_pcg_runs_request')"
        if ("`reduced_pcg_device_request'" != "") local fsopts "`fsopts' reducedpcgdevice(`reduced_pcg_device_request')"
        if ("`reduced_pcg_fine_request'" != "") local fsopts "`fsopts' reducedpcgfine(`reduced_pcg_fine_request')"
        if ("`tiled_normal_request'" != "") local fsopts "`fsopts' tilednormal(`tiled_normal_request')"
        if ("`read_pretouch_request'" != "") local fsopts "`fsopts' readpretouch(`read_pretouch_request')"
        if ("`slopesolver_request'" != "" & !`slope_solver_builtin') local fsopts "`fsopts' slopesolver(`slopesolver_request')"
        if ("`slope_cg_accept_request'" != "") local fsopts "`fsopts' slopecgaccept(`slope_cg_accept_request')"
        if ("`slopescores_request'" != "") local fsopts "`fsopts' slopescores(`slopescores_request')"
        if ("`slopecsrowner_request'" != "") local fsopts "`fsopts' slopecsrowner(`slopecsrowner_request')"
        if ("`reghdfecompat'" != "") local fsopts "`fsopts' reghdfecompat"
        ereturn local firststage_options `"`fsopts'"'
        if (`"`rt_firststage'"' == "") local rt_firststage "snapshot(stata)"
        ereturn local opt_firststage_settings `"`rt_firststage'"'
        if ("`first'`ffirst'" != "") {
            // ereturn post consumes esample when it installs e(sample).
            // With nosample the final plugin sample is still a local variable.
            if ("`nosample'" != "") ereturn local _firststage_sample "`esample'"
            xhdfe_estat firststage, `first' level(`level')
            if ("`nosample'" != "") ereturn local _firststage_sample ""
            tempname fsresult fsgpu
            matrix `fsresult' = r(first)
            matrix `fsgpu' = r(first_gpu_used)
            ereturn matrix first = `fsresult'
            ereturn matrix first_gpu_used = `fsgpu'
        }
    }

    xhdfe_display, level(`level') `display_opts' `collect_prefix'
    if ("`xhdfe_opt_data'" != "") {
        local xhdfe_opt_globals
        if ("`reducedpcg'" == "" & "`reduced_pcg_request'" != "") local xhdfe_opt_globals "`xhdfe_opt_globals' reduced_pcg"
        if ("`reducedpcgcuda'" == "" & "`reduced_pcg_cuda_request'" != "") local xhdfe_opt_globals "`xhdfe_opt_globals' reduced_pcg_cuda"
        if ("`reducedpcgjoint'" == "" & "`reduced_pcg_joint_request'" != "") local xhdfe_opt_globals "`xhdfe_opt_globals' reduced_pcg_joint"
        if ("`reducedpcgsplit'" == "" & "`reduced_pcg_split_request'" != "") local xhdfe_opt_globals "`xhdfe_opt_globals' reduced_pcg_split"
        if ("`reducedpcgruns'" == "" & "`reduced_pcg_runs_request'" != "") local xhdfe_opt_globals "`xhdfe_opt_globals' reduced_pcg_runs"
        if ("`reducedpcgdevice'" == "" & "`reduced_pcg_device_request'" != "") local xhdfe_opt_globals "`xhdfe_opt_globals' reduced_pcg_device"
        if ("`tilednormal'" == "" & "`tiled_normal_request'" != "") local xhdfe_opt_globals "`xhdfe_opt_globals' tiled_normal"
        if ("`slopecgaccept'" == "" & "`slope_cg_accept_request'" != "") local xhdfe_opt_globals "`xhdfe_opt_globals' slope_cg_accept"
        if ("`reduced_pcg_fine_from'" == "global") local xhdfe_opt_globals "`xhdfe_opt_globals' reduced_pcg_fine"
        if ("`read_pretouch_from'" == "global") local xhdfe_opt_globals "`xhdfe_opt_globals' read_pretouch"
        if ("`fvwon'" != "") local compat_ignored `"`compat_ignored' fvwrapon(`fvwon')"'
        mata: st_local("xhdfe_opt_compat", strtrim(st_local("compat_ignored")))
        local xhdfe_opt_quiet_request : copy local quietdisplay
        local xhdfe_opt_nosample : copy local nosample
        foreach field in data tuning pairs argline globals compat quiet eligible quiet_request nosample slope_source config_outcomes config_overrides {
            c_local xhdfe_opt_`field' `"`xhdfe_opt_`field''"'
        }
    }
    if (`__xhdfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=display ms=" %12.3f (1000 * r(t99))
        timer clear 99
    }
end

// Keep Stata's existing real-option conversion for bare numbers. Arithmetic
// needs all 17 significant digits for a round trip through the plug-in, the
// resident bridge and the stored first-stage options.
program define _xhdfe_tolerance
    version 16.0
    gettoken initial 0 : 0
    // passthru loses the empty argument of tol(). Keep the original error.
    if ("`initial'" == "omitted") {
        syntax [, *]
        while (`"`options'"' != "") {
            gettoken token options : options, bind quotes
            if (regexm(`"`token'"', "^tol(erance|eranc|eran|era|er|e)?[(][)]$")) {
                di as err "option tolerance() incorrectly specified"
                exit 198
            }
        }
        local 0
    }
    if (strtrim(`"`0'"') == "") {
        // Preserve the text of the default in the first-stage options.
        syntax [, TOLerance(real 1e-8)]
        c_local tolerance `tolerance'
        exit
    }
    // Screen the text before any numeric conversion. In particular, Stata
    // can join digits across spaces and can evaluate names in an expression.
    local 0 `", `0'"'
    syntax [, TOLerance(string asis)]
    mata: _xhdfe_unquote("", "tolerance")
    mata: st_local("argument", strtrim(st_local("tolerance")))
    if (!regexm(`"`argument'"', "^[0-9eEdD.*/^()+ -]+$") | regexm(`"`argument'"', "(^|[^0-9.])[eEdD]") | ///
        regexm(`"`argument'"', "[0-9.] +[0-9.eEdD]|[eEdD][+-]? +[0-9.+-]")) {
        di as err "tolerance() requires a number or a numerical expression"
        exit 198
    }

    // Keep this conversion in step with _xhdfe_rgpu_tolerance.
    local 0 ", tolerance(`argument')"
    capture syntax [, TOLerance(real 1e-8)]
    if (!_rc) {
        // The first stage receives a number already normalised by the fit.
        if (!`initial') local tolerance : copy local argument
        c_local tolerance `tolerance'
        exit
    }
    capture local value : display %24.16e (`argument')
    if (_rc) {
        di as err "tolerance() requires a number or a numerical expression"
        exit 198
    }
    local tolerance = strtrim("`value'")
    if (missing(real("`tolerance'")) | real("`tolerance'") <= 0) {
        di as err "tolerance() must evaluate to a positive number"
        exit 198
    }
    c_local tolerance `tolerance'
end

// Let Stata expand c.(a b) and reject c.i.a before stripping factor prefixes.
// Keep other terms intact, including the native a##b cluster convention.
program define _xhdfe_cluster_terms
    version 16.0
    gettoken compat pending : 0
    local terms
    while ("`pending'" != "") {
        gettoken term pending : pending, bind
        if (regexm("`term'", "^([cC][.]|[iI][.]([(]|[cC][.]))")) {
            local 0 "`term'"
            // Inside a list Stata would expand ## into separate margins.
            // Use a distinct categorical placeholder for each join, as in ms_fvunab.
            local joins 0
            if (`compat' & strpos("`term'", "(") & strpos("`term'", "##")) {
                local 0 : subinstr local 0 "##" "##", all count(local joins)
                forvalues j = 1/`joins' {
                    tempvar join`j'
                    quietly generate byte `join`j'' = 0
                    local 0 : subinstr local 0 "##" "#i.`join`j''#"
                }
            }
            syntax varlist(fv)
            local term "`varlist'"
            forvalues j = 1/`joins' {
                local term : subinstr local term "#i.`join`j''#" "##"
            }
        }
        local terms "`terms' `term'"
    }
    c_local cluster_vars "`terms'"
end

// The identifier in i.v, I.v, ibn.v, bn.v, ib3.v, b3.v, ib(last).v or v: the base level has no bearing on an effect.
program define _xhdfe_fv_identifier
    version 16.0
    args target text
    if (regexm("`text'", "^[iI](bn|b[0-9]+|b\([^)]*\))?[.](.+)$")) local text = regexs(2)
    else if (regexm("`text'", "^b(n|[0-9]+)[.](.+)$")) local text = regexs(2)
    c_local `target' "`text'"
end

// The slope variables in one component of an absorb() term: c.x, c.(x z), cL.x, the indicators 2.v, i2.v and
// i(2 3).v of levels of v, and several of these in parentheses. Leaves part_slopes in the caller, as c.x or 2.v,
// empty when the component is an identifier.
program define _xhdfe_absorb_slopes
    version 16.0
    args part
    local slopes
    if (regexm("`part'", "^\((.*)\)$")) {
        local pending = regexs(1)
        while ("`pending'" != "") {
            gettoken item pending : pending, bind
            local item = strtrim("`item'")
            if ("`item'" == "") continue
            _xhdfe_absorb_slopes "`item'"
            if ("`part_slopes'" == "") {
                di as err "absorb() parentheses hold slope variables, as in fe##c.(x z); `item' is not one"
                exit 198
            }
            local slopes "`slopes' `part_slopes'"
        }
    }
    else if (regexm("`part'", "^c(([LlFfDdSs][0-9LlFfDdSs]*)?)[.](.+)$")) {
        // Group 1 is empty for c.x, never absent: in a do-file under version 17 or earlier, regexs() of an absent
        // group writes a message.
        local operator = regexs(1)
        local variables = regexs(3)
        if ("`operator'" != "") local variables "`operator'.`variables'"
        else if (regexm("`variables'", "^\((.*)\)$")) local variables = regexs(1)
        tsunab variables : `variables'
        foreach variable of local variables {
            local slopes "`slopes' c.`variable'"
        }
    }
    else if (regexm("`part'", "^i?(\(([0-9 /]+)\)|[0-9]+)[.](.+)$")) {
        local levels = regexs(1)
        local variable = regexs(3)
        local levels = subinstr(subinstr("`levels'", "(", "", 1), ")", "", 1)
        unab variable : `variable', max(1)
        numlist "`levels'", integer range(>=0)
        foreach level in `r(numlist)' {
            local slopes "`slopes' `level'.`variable'"
        }
    }
    foreach slope of local slopes {
        local variable = substr("`slope'", strrpos("`slope'", ".") + 1, .)
        confirm numeric variable `variable', exact
    }
    local slopes : list uniq slopes
    c_local part_slopes "`slopes'"
end

// One term of absorb(), without its alias. Leaves in the caller the identifiers (term_vars), whether they form one
// effect, a#b, or one each, id1-id3 (term_interacts), the slope variables of its cells (term_slopes, empty for a
// term without slopes) and whether those cells have intercepts as well (term_intercept).
program define _xhdfe_absorb_term
    version 16.0
    args term report
    local report_vars
    local grouped 0
    // In compatibility mode a parenthesised list of identifiers is one
    // effect. Limit the translation to the supported positions and keep
    // lists of slopes and other expressions on their usual path.
    if ("`report'" != "" & regexm("`term'", "^([^()]*)[(]([^#()]*)[)]([^()]*)$")) {
        local leading = regexs(1)
        local members = regexs(2)
        local trailing = regexs(3)
        local members : list retokenize members
        local width : word count `members'
        local identifiers
        if ("`trailing'" == "") {
            if ("`leading'" == "" & `width' >= 1) local identifiers "`members'"
            else if (lower("`leading'") == "i." & `width' >= 2) local identifiers "`members'"
            else if (regexm("`leading'", "^([^#]+)(##?|#[iI][.])$")) {
                local first = regexs(1)
                local link = regexs(2)
                if ("`link'" == "#" & `width' >= 2) {
                    if (`width' == 2 & lower(substr("`first'", 1, 2)) == "i.") local first = substr("`first'", 3, .)
                    local identifiers "`first' `members'"
                }
                else if (`width' == 2) local identifiers "`first' `members'"
            }
        }
        else if ("`leading'" == "" & `width' == 2 & regexm("`trailing'", "^(##?)([^#]+)$")) {
            local link = regexs(1)
            local last = regexs(2)
            // The single-hash form (a b)#c is reported as a#c#b.
            if ("`link'" == "#") local identifiers "`:word 1 of `members'' `last' `:word 2 of `members''"
            else local identifiers "`members' `last'"
        }
        local grouped = "`identifiers'" != ""
        foreach identifier of local identifiers {
            capture confirm name `identifier'
            if (_rc) local grouped 0
        }
        if (`grouped') local term : subinstr local identifiers " " "#", all
    }
    local n 0
    local hashes 0
    local joins
    local malformed 0
    local pending "`term'"
    while ("`pending'" != "") {
        gettoken part pending : pending, parse("#") bind
        if ("`part'" == "#") {
            local ++hashes
            continue
        }
        if (`n') local joins "`joins'`hashes'"
        local malformed = `malformed' | cond(`n', !inlist(`hashes', 1, 2), `hashes' > 0)
        local hashes 0
        local ++n
        local part`n' "`part'"
    }
    if (`malformed' | `hashes') {
        di as err "absorb() interactions must have at least two components, joined by # or ##: `term'"
        exit 198
    }

    // A chain of single hashes can specify several plain continuous
    // variables. Preserve the order within each list, and apply the existing
    // slope parser to the resulting interaction and one list of slopes.
    local joined 0
    if ("`report'" != "" & `n' >= 3 & !strpos("`joins'", "2")) {
        local categories
        local continuous
        local plain 1
        forvalues k = 1/`n' {
            local name "`part`k''"
            local is_slope = substr("`name'", 1, 2) == "c."
            if (`is_slope' | lower(substr("`name'", 1, 2)) == "i.") local name = substr("`name'", 3, .)
            capture confirm name `name'
            if (_rc) {
                local plain 0
                continue, break
            }
            if (`is_slope') local continuous "`continuous' `name'"
            else local categories "`categories' `part`k''"
        }
        if (`plain' & "`categories'" != "" & wordcount("`continuous'") >= 2) {
            local resolved
            foreach name of local continuous {
                unab full_name : `name', max(1)
                if (`: list full_name in resolved') {
                    di as err "absorb() repeats the continuous variable `full_name' in `term'"
                    exit 198
                }
                local resolved "`resolved' `full_name'"
            }
            local n 0
            foreach category of local categories {
                local ++n
                local part`n' "`category'"
            }
            local joins = substr("`joins'", 1, `n')
            local ++n
            local resolved : list retokenize resolved
            local part`n' "c.(`resolved')"
            local joined 1
        }
    }

    local vars
    local slopes
    local slope_at 0
    forvalues i = 1/`n' {
        _xhdfe_absorb_slopes "`part`i''"
        if ("`part_slopes'" != "") {
            if (`slope_at' | `n' == 1) {
                di as err "absorb() heterogeneous slope terms must have one continuous and at least one categorical component: `term'"
                di as err "use absorb(fe#c.x) or absorb(fe##c.x)"
                exit 198
            }
            local slope_at `i'
            local slopes "`part_slopes'"
            continue
        }
        _xhdfe_fv_identifier part "`part`i''"
        // i.(a b) is a b in Stata and a#b in reghdfe: neither is guessed.
        if (strpos("`part'", "(")) {
            di as err "absorb() parentheses hold slope variables, as in fe##c.(x z); write a b or a#b for `part'"
            exit 198
        }
        unab found : `part'
        local width : word count `found'
        if (`n' > 1 & `width' != 1) {
            di as err "absorb() interaction component `part' is ambiguous"
            exit 198
        }
        local vars "`vars' `found'"
        if ("`report'" != "") {
            // Retain an explicit i. for the block label, using the full name.
            local prefix = cond(lower(substr("`part`i''", 1, 2)) == "i.", "i.", "")
            foreach variable of local found {
                local report_vars "`report_vars' `prefix'`variable'"
            }
        }
    }

    // The intercepts of a slope term. fe##c.x spans fe and fe#c.x; with several identifiers a#b##c.x and a##b##c.x
    // span the cells of a#b and their slopes, and a#b#c.x the slopes alone. Other mixtures of # and ## have no
    // reading that Stata's factor variables and reghdfe share.
    // joins has one digit, 1 or 2, between each two components.
    local double = strpos("`joins'", "2") > 0
    if (`slope_at' & `double' & strpos("`joins'", "1")) {
        if (!(`slope_at' == 1 & regexm("`joins'", "^21+$")) & !(`slope_at' == `n' & regexm("`joins'", "^1+2$"))) {
            di as err "absorb() term `term' mixes # and ##: write a#b#c.x for slopes only, a#b##c.x for intercepts and slopes"
            exit 198
        }
    }
    local vars = strtrim("`vars'")
    c_local term_vars "`vars'"
    if ("`report'" != "") {
        c_local report_vars = strtrim("`report_vars'")
        c_local term_grouped `grouped'
        c_local term_joined `joined'
    }
    c_local term_slopes "`slopes'"
    if (`n' > 1) c_local term_interacts 1
    else c_local term_interacts 0
    if (`slope_at' & `double') c_local term_intercept 1
    else c_local term_intercept 0
end

// The text of ssc(): the yes/no keys K.adj, K.exact and G.adj, and the keys K.fixef, G.df and t.df, in any case, each
// written key=value or key(value), a yes/no key also alone (yes), with blanks or commas between them. Parentheses
// around whole entries, (K.adj=0 G.adj=0), only group them. Leaves in the caller ssc_k_adj, ssc_k_fixef, ssc_k_exact,
// ssc_g_adj, ssc_g_df and ssc_t_df with the words that the plugin takes. Anything else is an error that names it: an
// unknown or repeated key, a wrong value, a value without its key, a parenthesis that is empty or has no pair.
program define _xhdfe_ssc
    version 16.0
    gettoken text rest : 0
    if (strtrim(`"`rest'"') != "") local text : copy local 0
    local given
    local open 0            // groups of entries that are still open
    local empty 0           // 1 when the last of them has no entry yet
    local unpaired "ssc(): a parenthesis is empty or has no pair"
    while (`"`text'"' != "") {
        gettoken key text : text, parse(" ,=()")
        if (inlist(`"`key'"', "", ",")) continue
        if (`"`key'"' == "(") {
            local ++open
            local empty 1
            continue
        }
        if (`"`key'"' == ")") {
            if (`empty' | !`open') {
                di as err "`unpaired'"
                exit 198
            }
            local --open
            continue
        }
        local empty 0
        // The parenthesis after a key holds its value, K.adj(0), or opens a
        // group of further entries, K.adj (G.adj=0), when it begins with a key.
        gettoken mark after : text, parse(" ,=()")
        local inside
        if (`"`mark'"' == "(") gettoken inside after : after, parse(" ,=()")
        local group = inlist(`"`inside'"', "(", ",")
        local slot
        foreach known in k_adj k_fixef k_exact g_adj g_df t_df {
            local spelt = subinstr("`known'", "_", ".", 1)
            local plain = subinstr("`known'", "_", "", 1)
            if (inlist(lower(`"`key'"'), "`spelt'", "`plain'")) local slot `known'
            if (inlist(lower(`"`inside'"'), "`spelt'", "`plain'")) local group 1
        }
        if ("`slot'" == "") {
            di as err `"ssc(): `key' is not one of its keys: K.adj, K.fixef, K.exact, G.adj, G.df, t.df"'
            exit 198
        }
        if (`: list slot in given') {
            di as err "ssc(): `key' is given more than once"
            exit 198
        }
        local given `given' `slot'
        local yes_no = inlist("`slot'", "k_adj", "k_exact", "g_adj")
        local value = cond(`yes_no', "1", "")
        if (`"`mark'"' == "=") gettoken value text : after, parse(" ,=()")
        else if (`"`mark'"' == "(" & !`group') {
            local value : copy local inside
            gettoken mark text : after, parse(" ,=()")
            if (`"`mark'"' == "" & `"`value'"' != ")") {
                di as err "`unpaired'"
                exit 198
            }
            // Two words between the parentheses are not a value.
            if (`"`value'"' != ")" & `"`mark'"' != ")") local value `"`value' `mark'"'
        }
        local shown = cond(inlist(`"`value'"', "", ",", "=", "(", ")"), "no value", `"value `value'"')
        local value = lower(`"`value'"')
        local valid 1
        if (`yes_no') {
            local takes "1 (true, yes) or 0 (false, no)"
            if (inlist(`"`value'"', "1", "true", "t", "yes", "y")) local value 1
            else if (inlist(`"`value'"', "0", "false", "f", "no", "n")) local value 0
            else local valid 0
        }
        else if ("`slot'" == "k_fixef") {
            local takes "full (true, yes), none (false, no) or nonnested"
            if (inlist(`"`value'"', "true", "yes")) local value full
            else if (inlist(`"`value'"', "false", "no")) local value none
            else if (!inlist(`"`value'"', "full", "none", "nonnested", "non-nested", "non_nested")) local valid 0
        }
        else if ("`slot'" == "g_df") {
            local takes "min or conventional"
            if (!inlist(`"`value'"', "min", "conventional", "conv")) local valid 0
        }
        else {
            local takes "a number, min or conventional"
            capture confirm number `value'
            if (_rc & !inlist(`"`value'"', "min", "conventional", "inf", "infinity")) local valid 0
        }
        if (!`valid') {
            di as err `"ssc(): `key' with `shown' is not valid: it takes `takes', as `key'=value or `key'(value)"'
            exit 198
        }
        c_local ssc_`slot' "`value'"
    }
    if (`open') {
        di as err "`unpaired'"
        exit 198
    }
end

program define _xhdfe_auto_fe_variable
    version 16
    args target inputs check
    capture confirm new variable `target'
    local exists = (_rc != 0)
    if (`exists') {
        // Reuse only output owned by xhdfe, never a source regressor or a
        // user-created variable occupying the reserved output name.
        if (regexm("`inputs'", "(^|[^a-zA-Z0-9_])`target'([^a-zA-Z0-9_]|$)")) {
            di as err "savefe output `target' is also an input variable"
            exit 198
        }
        local owner : char `target'[xhdfe_auto_fe]
        local original : char `target'[xhdfe_auto_fe_name]
        local type : type `target'
        // Earlier versions marked ownership only. A copy or a renamed output
        // with a different recorded name is never an automatic destination.
        if (`"`owner'"' != "1" | "`type'" != "double" | !inlist(`"`original'"', "", "`target'")) {
            di as err "variable `target' already defined and is not an xhdfe automatic FE output"
            exit 110
        }
    }
    if ("`check'" != "") exit
    if (`exists') quietly replace `target' = .
    else quietly gen double `target' = .
    char `target'[xhdfe_auto_fe] "1"
    char `target'[xhdfe_auto_fe_name] "`target'"
end

// What `egen long target = group(varlist) if touse' returns (_ggroup.ado,
// GroupFromSort) for a list with at least one string variable, without
// sorting the data in memory. The observations of touse with no missing value
// in the list (an empty string is missing: marksample, strok) get codes 1..K
// in the sort order of the list, the others missing; _ggroup never samples a
// list with a string. Only the listed variables of those observations are
// copied into a temporary frame and sorted there, and the codes come back by
// position, so the order of the data and their sortedby marker are untouched.
// The type is long, double only past the long range (where egen's replace
// would promote it), and the variable label is egen's. If anything fails on
// the way, other than Break (rc 1), the helper cleans up and runs that egen
// command instead, so that it never turns a call that works with egen into an
// error; global XHDFE_STRING_GROUP_STRICT = 1 lets the failure stop the
// command (tests). Under XHDFE_PROFILE_CPU the fallback prints one line; the
// helper prints nothing else, and its callers do not wrap it in quietly, so
// that line follows the command's own output setting.
program define _xhdfe_string_group
    version 16.0
    gettoken target 0 : 0
    gettoken touse 0 : 0
    syntax varlist [, PROFILE]
    confirm new variable `target'
    local origin = c(frame)
    tempvar sel idx first code
    tempname fr
    // Break is recognised only inside the body (break). Stata ignores, and does
    // not defer, a Break pressed in the rest of the nobreak block, so the
    // cleanup always runs to its end.
    nobreak {
        capture break {
            mark `sel' if `touse'
            markout `sel' `varlist', strok
            quietly count if `sel'
            local n = r(N)
            local K 0
            if (`n' > 0) {
                local keys : list uniq varlist
                local itype = cond(`n' > 2147483620, "double", "long")
                frame put `keys' if `sel', into(`fr')
                frame `fr' {
                    quietly generate `itype' `idx' = _n
                    sort `keys'
                    quietly by `keys': generate byte `first' = (_n == 1)
                    quietly generate `itype' `code' = sum(`first')
                    local K = `code'[_N]
                    drop `keys' `first'
                }
            }
            local ttype = cond(`K' > 2147483620, "double", "long")
            quietly generate `ttype' `target' = .
            if (`n' > 0) {
                mata: _xhdfe_group_scatter("`fr'", "`idx'", "`code'", "`target'", "`sel'")
            }
            if (udstrlen("group(`varlist')") > 80) {
                note `target' : group(`varlist')
                label variable `target' "see notes"
            }
            else {
                label variable `target' "group(`varlist')"
            }
        }
        local rc = _rc
        if ("`c(frame)'" != "`origin'") frame change `origin'
        capture frame drop `fr'
        if (`rc') capture drop `target'
    }
    if (`rc' == 0) exit
    if (`rc' == 1 | "$XHDFE_STRING_GROUP_STRICT" == "1") exit `rc'
    if ("`profile'" != "") {
        display as txt "ado_profile label=string_group_fallback rc=`rc'"
    }
    quietly egen long `target' = group(`varlist') if `touse'
end

program define xhdfe__footnote
    version 16.0
    args table
    if (!missing(e(drop_singletons)) & e(drop_singletons) == 0 & !missing(e(num_singletons)) & e(num_singletons) > 0 & "`e(nowarn)'" == "") {
        di as err "WARNING: Singleton observations not dropped: statistical significance is biased (http://scorreia.com/reghdfe/nested_within_cluster.pdf)"
    }
    // xhdfe_display passes notable when the output is suppressed: the warning
    // above shows even under quietly, the table below would not.
    if ("`table'" == "notable") exit 0
    capture confirm matrix e(dof_table)
    if (!_rc) {
        xhdfe_footnote
    }
    exit 0
end

// The two hidden e() labels that ereturn display adds for t statistics.
program define _xhdfe_quiet_elabels, eclass
    version 16.0
    ereturn hidden local _r_z__CL "t"
    ereturn hidden local _r_z_abs__CL "|t|"
end

program define _xhdfe_table_options
    version 16
    syntax [, Level(cilevel) NOTABLE CITYPE(string) NOABBREV ABBREV NOCNSReport CNSReport FULLCNSReport ///
        NOALLBASElevels NOBASElevels BASElevels ALLBASElevels NOCI NOPValues COEFLegend SELEGEND CODING VERSUS COMPARE]
    opts_exclusive "`abbrev' `noabbrev'"
    opts_exclusive "`cnsreport' `nocnsreport' `fullcnsreport'"
    opts_exclusive "`allbaselevels' `noallbaselevels'"
    opts_exclusive "`allbaselevels' `nobaselevels'"
    opts_exclusive "`baselevels' `nobaselevels'"
    opts_exclusive "`noci' `nopvalues'"
    opts_exclusive "`coeflegend' `selegend'"
    opts_exclusive "`coding' `compare'"
    opts_exclusive "`versus' `compare'"
    // Stata's visible table refuses both, though the quiet table takes them.
    if ("`notable'" == "" & c(noisily)) opts_exclusive "`coding' `versus'"
    if ("`notable'" == "" & `"`citype'"' != "") mata: _xhdfe_check_citype(st_local("citype"))
end

program define xhdfe_display, rclass
    version 16.0
    mata: st_local("0", _xhdfe_aliases(st_local("0"), 1))
    // The same forms as in the estimation command (_xhdfe_estimate).
    syntax [, Level(cilevel) NOHeader NOHEader2 HEader noTABle noFOOTnote NOOMITted OMITted NOEMPty ///
        NOCI NOPValues NOALLBASElevels NOBASElevels BASElevels ALLBASElevels CFORMAT(string asis) ///
        PFORMAT(string asis) SFORMAT(string asis) FVWrap(integer 0) ///
        FVWON(string asis) VSQUISH NOLSTRetch LSTRETCH NOFVLABel FVLABel NOEMPTYCells EMPTYcells ///
        NOABBREV ABBREV NOCNSReport CNSReport FULLCNSReport ///
        CODING VERSUS COMPARE MARKDOWN CITYPE(passthru) ///
        COEFLegend SELEGEND FIRST FFIRST ERETURNDISPLAY QUIETDISPLAY(string)]
    mata: _xhdfe_unquote("cformat pformat sformat fvwon", "")
    if (`fvwrap' < 0) {
        di as err "fvwrap() must be a nonnegative integer"
        exit 198
    }
    local notable "`table'"
    local nofootnote "`footnote'"
    if ("`noheader2'" != "") {
        di as err "noheader may be given only once"
        exit 198
    }
    foreach opt in header omitted emptycells fvlabel lstretch {
        local against "`no`opt''"
        if ("`opt'" == "emptycells" & "`noempty'" != "") local against noempty
        if ("``opt''" != "" & "`against'" != "") {
            di as err "`opt' and `against' may not be combined"
            exit 198
        }
    }
    _xhdfe_table_options, level(`level') `notable' `citype' `abbrev' `noabbrev' `cnsreport' `nocnsreport' ///
        `fullcnsreport' `allbaselevels' `noallbaselevels' `baselevels' `nobaselevels' `noci' `nopvalues' ///
        `coeflegend' `selegend' `coding' `versus' `compare'
    local quietdisplay = lower(strtrim(`"`quietdisplay'"'))
    if (!inlist(`"`quietdisplay'"', "", "on", "off")) {
        di as err "quietdisplay() must be on or off"
        exit 198
    }

    if ("`first'`ffirst'" != "") {
        xhdfe_estat firststage, `first' level(`level')
    }

    local printed_preamble 0
    if (e(reghdfecompat) == 1 & "`e(reghdfe_changes)'" != "") {
        di as txt "(note: reghdfecompat changed `e(reghdfe_changes)')"
        local printed_preamble 1
    }
    if (!missing(e(drop_singletons)) & e(drop_singletons) == 1 & !missing(e(num_singletons)) & e(num_singletons) > 0) {
        local num_singletons : display %20.0fc e(num_singletons)
        local num_singletons = strtrim("`num_singletons'")
        di as txt "(dropped " as res "`num_singletons'" as txt " singleton observations)"
        local printed_preamble 1
    }
    if (!missing(e(iterations))) {
        local iterations : display %20.0fc e(iterations)
        local iterations = strtrim("`iterations'")
        if (!missing(e(converged)) & e(converged) == 1) {
            di as txt "(MWFE estimator converged in " as res "`iterations'" as txt " iterations)"
            local printed_preamble 1
        }
        else if (!missing(e(converged)) & e(converged) == 0) {
            di as txt "(MWFE estimator failed to converge in " as res "`iterations'" as txt " iterations)"
            local printed_preamble 1
        }
    }
    if (!missing(e(vcv_psd_fixed)) & e(vcv_psd_fixed) == 1) {
        di as txt "Warning: VCV matrix was non-positive semi-definite; adjustment from Cameron, Gelbach & Miller applied."
        local printed_preamble 1
    }
    if (!missing(e(precision_certified)) & e(precision_certified) == 0 & "`e(nowarn)'" == "") {
        di as err "WARNING: convergence did not pass the independent precision certificate; inspect e(abs_residual_rel) and consider tolerancemode(strict-residual)."
        local printed_preamble 1
    }
    if (e(gpu_status_code) == 9) {
        di as txt "Note: CPU MLSMR restarted absorption from the original data after the CUDA attempt."
        local printed_preamble 1
    }
    else if ("`e(cuda_tail_source)'" == "cuda_sweeps") {
        di as txt "Note: CUDA sweeps contributed to absorption. CPU MLSMR completed the projection."
        local printed_preamble 1
    }
    else if ("`e(cuda_tail)'" == "host-mlsmr") {
        di as txt "Note: CPU MLSMR completed absorption. The source of its input is unavailable in this stored result."
        local printed_preamble 1
    }
    local saturated_design = ("`e(saturation_basis)'" == "design_df" & e(saturated) == 1)
    if ("`e(saturation_basis)'" == "" & "`e(wtype)'" != "iweight" & !missing(e(df_r_unadj))) {
        // Older estimates stored a residual-size flag. Their uncapped DoF
        // still identifies the inference decision unless iweights changed it.
        local saturated_design = e(df_r_unadj) <= 0
    }
    if (`saturated_design') {
        di as txt "Note: the fitted design has no positive residual degrees of freedom. Standard errors are unavailable."
        local printed_preamble 1
    }

    capture confirm matrix e(omit_reason)
    if (!_rc) {
        tempname omit_reason
        matrix `omit_reason' = e(omit_reason)
        local cn : colnames e(b)
        local k = rowsof(`omit_reason')
        forvalues j = 1/`k' {
            local name : word `j' of `cn'
            if ("`name'" == "_cons") continue
            if (substr("`name'", 1, 2) == "o.") {
                local name = substr("`name'", 3, .)
            }
            local reason = `omit_reason'[`j',1]
            if (`reason' == 1) {
                di as txt "note: `name' is probably collinear with the fixed effects (all partialled-out values are close to zero; tol = 1.0e-09)"
                local printed_preamble 1
            }
            else if (`reason' == 2) {
                di as txt "note: `name' omitted because of collinearity"
                local printed_preamble 1
            }
        }
    }

    local title = cond("`e(title)'" != "", "`e(title)'", "HDFE Linear regression")

    local N = e(N)
    local df_m = e(df_m)
    local df_r = e(df_r)
    local Fstat = e(F)
    local pF = e(p)

    local nfe 0
    if ("`e(absorb)'" != "") {
        local nfe : word count `e(absorb)'
    }

    if (e(reghdfecompat) == 1) local nfe = e(N_hdfe)

    local vce_desc ""
    if ("`e(vce)'" == "dkraay") {
        local vce_desc "Driscoll-Kraay standard errors"
    }
    else if (inlist("`e(vce)'", "cluster", "robust")) {
        local vce_desc "Statistics robust to heteroskedasticity"
    }
    else {
        local vce_desc "Statistics based on homoskedasticity"
    }

    if ("`noheader'" == "") {
        if (`printed_preamble') di as txt ""
        di as txt "`title'" _col(50) "Number of obs" _col(67) "= " as res %10.0fc `N'

        // Show the F header whenever we have df_m and df_r available (even if df_r <= 0,
        // as in saturated models): in that case the F value itself is missing, matching
        // reghdfe's "F( df_m, df_r) = ." display.
        local have_F_header = (!missing(`df_m') & `df_m' > 0 & !missing(`df_r'))
        local show_F_value = (`have_F_header' & `df_r' > 0 & !missing(`Fstat'))
        // The degrees of freedom of the inference, whole or not: ssc(t.df=2.5).
        local df_r_format = cond(`df_r' == int(`df_r'), "%8.0f", "%8.0g")

        // As e(title2), which the resident route does not post.
        local absorbing = "Absorbing `nfe' HDFE group" + cond(`nfe' == 1, "", "s")
        if (e(reghdfecompat) == 1) local absorbing "`e(title2)'"
        if (`nfe' > 0 & `have_F_header') {
            if (`show_F_value') {
                di as txt "`absorbing'" _col(50) "F(" as res %4.0f `df_m' as txt "," as res `df_r_format' `df_r' as txt ")" ///
                    _col(67) "= " as res %10.2f `Fstat'
            }
            else {
                di as txt "`absorbing'" _col(50) "F(" as res %4.0f `df_m' as txt "," as res `df_r_format' `df_r' as txt ")" ///
                    _col(67) "= " as res %10.2f .
            }
        }
        else if (`nfe' > 0) {
            di as txt "`absorbing'"
        }
        else if (`have_F_header') {
            if (`show_F_value') {
                di as txt _col(50) "F(" as res %4.0f `df_m' as txt "," as res `df_r_format' `df_r' as txt ")" _col(67) "= " as res %10.2f `Fstat'
            }
            else {
                di as txt _col(50) "F(" as res %4.0f `df_m' as txt "," as res `df_r_format' `df_r' as txt ")" _col(67) "= " as res %10.2f .
            }
        }

        if ("`vce_desc'" != "") {
            if (`have_F_header') {
                if (`show_F_value') {
                    di as txt "`vce_desc'" _col(50) "Prob > F" _col(67) "= " as res %10.4f `pF'
                }
                else {
                    di as txt "`vce_desc'" _col(50) "Prob > F" _col(67) "= " as res %10.4f .
                }
            }
            else {
                di as txt "`vce_desc'"
            }
        }

        if (!missing(e(r2))) {
            di as txt _col(50) "R-squared" _col(67) "= " as res %10.4f e(r2)
        }
        if (!missing(e(r2_a))) {
            di as txt _col(50) "Adj R-squared" _col(67) "= " as res %10.4f e(r2_a)
        }
        if (!missing(e(r2_within))) {
            di as txt _col(50) "Within R-sq." _col(67) "= " as res %10.4f e(r2_within)
        }
        if (!missing(e(rmse))) {
            di as txt _col(50) "Root MSE" _col(67) "= " as res %10.4f e(rmse)
        }
        if ("`e(vce)'" == "dkraay") {
            di as txt "Time periods = " as res %9.0fc e(N_clust) as txt _col(50) "DK bandwidth" _col(67) "= " as res %10.0fc e(dkraay_bw)
        }
    }

    local display_opts
    foreach opt in notable noomitted noempty noci nopvalues baselevels allbaselevels ///
        vsquish nolstretch nofvlabel noemptycells coeflegend selegend omitted emptycells fvlabel lstretch ///
        noabbrev nocnsreport fullcnsreport noallbaselevels nobaselevels coding versus compare markdown {
        if ("``opt''" != "") local display_opts "`display_opts' `opt'"
    }
    if ("`citype'" != "") local display_opts `"`display_opts' `citype'"'
    if ("`cformat'" != "") local display_opts `"`display_opts' cformat(`cformat')"'
    if ("`pformat'" != "") local display_opts `"`display_opts' pformat(`pformat')"'
    if ("`sformat'" != "") local display_opts `"`display_opts' sformat(`sformat')"'
    if (`fvwrap' > 0) local display_opts "`display_opts' fvwrap(`fvwrap')"
    // ereturn display in supported Stata versions rejects fvwrapon().

    // Output suppressed (quietly, capture): ereturn display shows nothing,
    // and its first use in a Stata process costs tens of milliseconds. By
    // default, quietdisplay(on), on the Stata build where
    // tests/stata/quiet_display_contract.sh showed them identical
    // (_xhdfe_quiet_ok), the r(), e() and s() results it leaves are computed
    // directly (_xhdfe_quiet_table, which also confines the estimates to the
    // domain tested; s() at the end) and the absorbed-DoF table of the
    // footnote is not built;
    // display as error still runs, as it shows under quietly. Not under
    // Stata's collect machinery (the collect prefix, table's command()),
    // where ereturn display also hands the confidence level to the
    // collection: _xhdfe_quiet_ok reads c(prefix), and a command run with
    // s(command) set keeps ereturn display as well (the fit path reads
    // s(command) before its syntax clears it and passes ereturndisplay). Only
    // at level() = c(level): collect computes the interval of results
    // gathered without that hand-over at c(level). Nor on the GPU upload
    // route (xhdfe_rgpu, xhdfeupload), not tested. quietdisplay(off) runs
    // ereturn display in every case.
    local quiet 0
    _xhdfe_quiet_ok
    // Four more options of the list below: with them on its line, Stata stops with r(920), a line too long.
    if ("`omitted'`emptycells'`fvlabel'`lstretch'" != "") local quiet_ok 0
    if (`"`abbrev'`noabbrev'`cnsreport'`nocnsreport'`fullcnsreport'`noallbaselevels'`nobaselevels'`coding'`versus'`compare'`markdown'`citype'"' != "") local quiet_ok 0
    if (`quiet_ok' & `level' == c(level) & `"`first'`ffirst'`noomitted'`noempty'`noci'`nopvalues'`baselevels'`allbaselevels'`vsquish'`nolstretch'`nofvlabel'`noemptycells'`coeflegend'`selegend'`cformat'`pformat'`sformat'`fvwon'`ereturndisplay'"' == "" ///
        & "`quietdisplay'" != "off" & `fvwrap' == 0 & inlist("`e(footnote)'", "", "xhdfe__footnote") & "$XHDFE_UPLOAD_ACTIVE" != "1") {
        mata: st_local("quiet", strofreal(st_global("s(command)") == ""))
    }
    local quiet_table 0
    local quiet_eligible = `quiet'

    if ("`notable'" == "") {
        capture confirm matrix e(b)
        if (!_rc) {
            if ("`noheader'" == "") di as txt ""
            if (`quiet') {
                tempname table
                mata: st_local("quiet", strofreal(_xhdfe_quiet_table("`table'", "`level'")))
            }
            if (`quiet') {
                local quiet_table 1
                // In the order in which ereturn display leaves them.
                return hidden local _collect_prefix_get "ignore"
                if (`quiet' == 1) {
                    return hidden local _r_z__CL "t"
                    return hidden local _r_z_abs__CL "|t|"
                    _xhdfe_quiet_elabels
                }
                return hidden local citype "normal"
                return hidden scalar k_eform = 1
                return hidden scalar level = `level'
                return matrix table = `table'
            }
            else {
                // Stata abbreviates by default and rejects explicit abbrev on
                // a visible table. Only _coef_table takes the two non-default
                // constraint reports on both visible and suppressed tables.
                if ("`nocnsreport'`fullcnsreport'" != "") _coef_table, level(`level') `display_opts'
                else ereturn display, level(`level') `display_opts'
                return add
            }
        }
    }

    if ("`nofootnote'" == "") {
        if (`quiet') {
            // The branches below that can show anything under quietly: the
            // footnote program only when confirm program finds it.
            if ("`e(footnote)'" == "xhdfe__footnote") {
                capture confirm program xhdfe__footnote
                if (!_rc) xhdfe__footnote notable
            }
        }
        else if ("`e(footnote)'" != "") {
            capture confirm program `e(footnote)'
            if (!_rc) {
                `e(footnote)'
            }
            else {
                capture confirm matrix e(dof_table)
                if (!_rc) {
                    xhdfe_footnote
                }
            }
        }
        else {
            capture confirm matrix e(dof_table)
            if (!_rc) {
                xhdfe_footnote
            }
            else if (!missing(e(df_a))) {
                di as txt "Absorbed degrees of freedom:" _col(30) %10.0f e(df_a)
            }
        }
    }

    // The quiet display leaves in s() what ereturn display and the footnote
    // leave there (quietdisplay(off), measured on the build of _xhdfe_quiet_ok).
    // The table of absorbed degrees of freedom (xhdfe_footnote) clears s() and
    // leaves s(result) = "1", the width of its last column, the last value its
    // ._tab reads. Without that table, ereturn display clears s() and leaves
    // s(level) and s(k) = "0". With neither, s() is left as it was.
    if (`quiet') {
        local quiet_dof 0
        if ("`nofootnote'" == "" & `"`e(absvars)'"' != "_cons") {
            capture confirm matrix e(dof_table)
            local quiet_dof = !_rc
        }
        if (`quiet_dof') mata: st_sclear(); st_global("s(result)", "1")
        else if (`quiet_table') mata: st_sclear(); st_global("s(level)", "`level'"); st_global("s(k)", "0")
    }
    c_local xhdfe_opt_eligible `quiet_eligible'
    c_local xhdfe_opt_quiet `quiet'
end

program define xhdfe_footnote
    syntax [, width(int 13)]

    if (`"`e(absvars)'"' == "_cons") {
        exit
    }

    tempname table
    matrix `table' = e(dof_table)
    local vars "`e(dof_labels)'"
    local have_dof_labels = ("`vars'" != "")
    if ("`vars'" == "") {
        mata: st_local("vars", invtokens(st_matrixrowstripe("`table'")[., 2]'))
    }
    local var_width 0
    foreach v of local vars {
        local v_clean "`v'"
        if (!`have_dof_labels') {
            local v_clean = subinstr("`v_clean'", "1.", "", .)
            local v_clean = subinstr("`v_clean'", "#c.", "#", .)
        }
        local var_width = max(`var_width', strlen("`v_clean'"))
    }
    if (`var_width' + 2 > `width') local width = `var_width' + 2
    local rows = rowsof("`table'")

    di as text _n "Absorbed degrees of freedom:"
    // A1 (credit overhead, 20dec2026): the display statements that the ._tab
    // class issued for this table (col(5) lmargin(0), widths width | 12 12 14 1,
    // pads 0 1 1 1 0, %9.0g, number colours text text result), in the same order
    // and with the same colour changes; s() is left as the class left it. The
    // tempname is kept: it advances the tempname counter as before.
    // Each Mata call of the class (in new, after the titles, after each row and
    // in the destructor) made the log write {res}: display as result "" _c, and
    // the Mata statement at the end, write it at the same points (same SMCL).
    tempname mytab
    local w1 = max(`width' - 1, 1)
    local c2 = `width' + 1
    local c3 = `width' + 14
    local c4 = `width' + 26
    local c5 = `width' + 40
    di as result "" _c
    xhdfe_footnote_sep TT `width'

    local explain_exact 0
    local explain_nested 0

    di _col(1) _c
    di "{text}" _c
    di %`w1's `"Absorbed FE"' _c
    di _col(`c2') _c
    di "{c |}" _c
    di %11s `"Categories"' _c
    di _col(`c3') _c
    di %11s `" - Redundant"' _c
    di _col(`c4') _c
    di %13s `"  = Num. Coefs"' _c
    di
    di as result "" _c
    xhdfe_footnote_sep + `width'

    forval i = 1/`rows' {
        local var : word `i' of `vars'
        if (!`have_dof_labels') {
            local var = subinstr("`var'", "1.", "", .)
            local var = subinstr("`var'", "#c.", "#", .)
        }
        local note " "
        if (`=`table'[`i', 4]' == 1) {
            local note "?"
            local explain_exact 1
        }
        if (`=`table'[`i', 5]' == 1) {
            local note "*"
            local explain_nested 1
        }

        local v1 `=`table'[`i', 1]'
        local v2 `=`table'[`i', 2]'
        local v3 `=`table'[`i', 3]'
        local color
        if (`"`var'"' != "") {
            di _col(1) _c
            local color text
            di "{text}" _c
            di %`w1's `"`var'"' _c
        }
        di _col(`c2') _c
        if ("`color'" != "text") di "{text}" _c
        di "{c |}" _c
        di "{space 1}" _c
        di %9.0g `v1' _c
        di _col(`c3') _c
        di "{space 1}" _c
        di %9.0g `v2' _c
        di _col(`c4') _c
        di "{result}" _c
        di "{space 1}" _c
        di %9.0g `v3' _c
        if (`"`note'"' != "") {
            di _col(`c5') _c
            di "{text}" _c
            di %1s `"`note'"' _c
        }
        di
        di as result "" _c
    }

    xhdfe_footnote_sep BT `width'
    if (`explain_exact') di as text "? = number of redundant parameters may be higher"
    if (`explain_exact' & "`e(individual)'" != "") {
        di as text "Group/individual DoF are approximate; standard errors may be conservative."
        di as text "Use dofadjustments(exact) for a bounded calculation of the design rank."
    }
    if (`explain_nested') di as text `"* = FE nested within cluster; treated as redundant for DoF computation"'
    mata: st_sclear(); st_global("s(result)", "1")
end

// A1: one separator line of the absorbed degrees of freedom table, as ._tab's
// sep drew it (middle = TT, + or BT).
program define xhdfe_footnote_sep
    args middle width
    di _col(1) _c
    di "{text}" _c
    di "{hline `width'}" _c
    di "{c `middle'}" _c
    di "{hline 12}" _c
    di "{hline 12}" _c
    di "{hline 14}" _c
    di "{hline 1}" _c
    di
end

capture mata drop _xhdfe_reads_results()
mata:
// 1 when the text of an estimation call may read the results of the previous one: e(), has_eprop(), _b[], _se[], [eq].
// In doubt 1: any double quote, and any square bracket save those of a plain weight, [aw = w] or [aw = (w)]. The text
// comes from the macro itself, since on a command line its quotes would count and a long one would stop with r(920).
real scalar _xhdfe_reads_results(string scalar text)
{
    string scalar weight

    weight = "\[ *[a-zA-Z]+ *= *\(* *[a-zA-Z_][a-zA-Z0-9_]* *\)* *\]"
    return(strpos(text, char(34)) | strpos(text, "has_eprop") |
        regexm(text, "(^|[^a-zA-Z0-9_])e[^a-zA-Z0-9_]*\(") | strpos(regexr(text, weight, ""), "["))
}
end

capture mata drop _xhdfe_compat_names()
mata:
// Report the regressors that reached the fit, before collinearity omissions,
// and the absorbed blocks that survived deduplication. The fit's stripes and
// the expanded dimensions of the degrees-of-freedom table stay intact.
void _xhdfe_compat_names()
{
    string rowvector names, ids, carriers, slopes, intercepts, blocks
    string scalar pattern, term, join, slope_list, table
    string matrix rowstripe, colstripe
    real colvector permutation
    real scalar i, first, last

    names = tokens(st_local("coef_indepvars"))
    pattern = "(^|#)([0-9]+)b?([.LFSD])"
    for (i = 1; i <= cols(names); i++) {
        while (regexm(names[i], pattern)) {
            names[i] = regexr(names[i], pattern, regexs(1) + regexs(2) + "bn" + regexs(3))
        }
    }
    if (strtoreal(st_local("report_cons"))) names = names, "_cons"
    st_local("reported_indepvars", invtokens(names))

    ids = tokens(st_local("absorb_effectids"))
    carriers = tokens(st_local("report_carriers"))
    // The solver takes the individual last. Here there is one row per
    // effect. Restore the declared order only in the published results.
    if (st_local("has_individual") == "1" & strtoreal(st_local("individual_pos")) < cols(ids)) {
        permutation = order(strtoreal(ids'), 1)
        ids = ids[permutation']
        st_local("reported_absorb", invtokens(tokens(st_local("absorb_display"))[permutation']))
        st_local("reported_extended", invtokens(tokens(st_local("absorb_carriers"))[permutation']))
        if (st_local("have_dof_table") == "1") {
            table = st_local("dof_table")
            rowstripe = st_matrixrowstripe(table)
            colstripe = st_matrixcolstripe(table)
            st_matrix(table, st_matrix(table)[permutation,.])
            st_matrixrowstripe(table, rowstripe[permutation,.])
            st_matrixcolstripe(table, colstripe)
            st_local("dof_labels", invtokens(tokens(st_local("dof_labels"))[permutation']))
        }
    }
    slopes = tokens(st_local("absorb_slopes"))
    intercepts = tokens(st_local("absorb_slopeintercepts"))
    blocks = J(1, 0, "")
    for (first = 1; first <= cols(ids); first = last + 1) {
        last = first
        while (last < cols(ids)) {
            if (ids[last + 1] != ids[first]) break
            last++
        }
        term = carriers[strtoreal(ids[first])]
        // A joined term already contains the slopes in the original spelling.
        if (slopes[first] != "." & !strpos(term, "#c.")) {
            join = intercepts[first] == "1" ? "##" : "#"
            slope_list = invtokens(slopes[first..last])
            if (last > first) {
                if (all(substr(slopes[first..last], 1, 2) :== "c.")) {
                    slope_list = "c.(" + invtokens(substr(slopes[first..last], 3, .)) + ")"
                }
                else slope_list = "(" + slope_list + ")"
            }
            term = term + join + slope_list
        }
        blocks = blocks, term
    }
    if (!cols(blocks)) blocks = "_cons"
    st_local("reported_absvars", invtokens(blocks))
    st_local("n_hdfe_report", strofreal(cols(blocks)))
}
end

capture mata drop _xhdfe_aliases()
mata:
// Only option names at depth zero are eligible. Copy the bytes between replacements verbatim,
// including the arguments of other options, which can themselves contain quoted options.
string scalar _xhdfe_aliases(string scalar text, real scalar replay)
{
    string matrix aliases
    string scalar ch, name, replacement, result, separators
    real scalar pos, start, stop, copied, depth, simple, compound, size, dot, closing, nowarn, nocnsreport
    real colvector found

    if (replay) aliases = ("fvwrapon", "fvwon")
    else aliases = (
        "g", "group" \
        "group_id", "group" \
        "i", "individual" \
        "ind", "individual" \
        "individual_id", "individual" \
        "ag", "aggregation" \
        "a", "absorb" \
        "ab", "absorb" \
        "abs", "absorb" \
        "cl", "cluster" \
        "dof", "dofadjustments" \
        "iter", "maxiter" \
        "iterate", "maxiter" \
        "iterations", "maxiter" \
        "maxiter", "maxiter" \
        "tech", "technique" \
        "transf", "transform" \
        "prec", "preconditioner" \
        "par", "parallel" \
        "v", "verbose" \
        "l", "level" \
        "res", "residuals" \
        "mobilityprofilefile", "mobfile" \
        "mobilityfile", "mobfile" \
        "absorptioncachemode", "abscachemode" \
        "fescachemode", "fecachemode" \
        "festructurecachefile", "fescache" \
        "festructurecache", "fescache" \
        "festructurecachemode", "fecachemode" \
        "fvwrapon", "fvwon" \
        "minparallelrows", "minparrows" \
        "targetrowsperthread", "targetrpt")

    size = strlen(text)
    separators = " ,()" + char(9) + char(34) + char(96)
    depth = simple = compound = 0
    nowarn = nocnsreport = 0
    copied = 1
    result = ""
    for (pos = 1; pos <= size; pos++) {
        ch = substr(text, pos, 1)
        if (simple) {
            if (ch == char(34)) simple = 0
            continue
        }
        if (ch == char(96) & substr(text, pos + 1, 1) == char(34)) {
            compound++
            pos++
            continue
        }
        if (compound) {
            if (ch == char(34) & substr(text, pos + 1, 1) == char(39)) {
                compound--
                pos++
            }
            continue
        }
        if (ch == char(34)) simple = 1
        else if (ch == "(") depth++
        else if (ch == ")" & depth) depth--
        else if (!depth & !strpos(separators, ch)) {
            start = pos
            while (pos <= size & !strpos(separators, substr(text, pos, 1))) pos++
            name = substr(text, start, pos - start)
            // Stata syntax can consume a second no form as the negation
            // of the first one. Only inspect complete, top-level names.
            name = strlower(name)
            if (name == "nowarn") nowarn++
            if (substr(name, 1, 6) == "nocnsr") nocnsreport++
            if (regexm(name, "^nono(reg|partial|warn|cnsr)") | nowarn > 1 | nocnsreport > 1) {
                errprintf("option %s not allowed\n", substr(text, start, pos - start))
                exit(198)
            }
            stop = pos
            while (pos <= size & (substr(text, pos, 1) == " " | substr(text, pos, 1) == char(9))) pos++
            if (substr(text, pos, 1) == "(") {
                found = selectindex(aliases[.,1] :== name)
                if (length(found)) {
                    replacement = aliases[found[1],2]
                    result = result + substr(text, copied, start - copied) + replacement
                    copied = stop
                    // A lone dot asks for the largest solver budget. Replace
                    // just the dot, retaining the spaces around it.
                    if (replacement == "maxiter") {
                        dot = pos + 1
                        while (substr(text, dot, 1) == " " | substr(text, dot, 1) == char(9)) dot++
                        if (substr(text, dot, 1) == ".") {
                            closing = dot + 1
                            while (substr(text, closing, 1) == " " | substr(text, closing, 1) == char(9)) closing++
                            if (substr(text, closing, 1) == ")") {
                                result = result + substr(text, copied, dot - copied) + "1000000000"
                                copied = dot + 1
                            }
                        }
                    }
                }
            }
            pos--
        }
    }
    if (copied == 1) return(text)
    return(result + substr(text, copied, .))
}
end

capture mata drop _xhdfe_check_citype()
mata:
// Use the validator of Stata's coefficient table, without posting estimates.
void _xhdfe_check_citype(string scalar citype)
{
    class _b_stat scalar table
    table.set_citype(citype)
}
end

capture mata drop _xhdfe_pair_error()
mata:
// Use the encoded group and the original member ID as separate keys.
// The string reader also accepts strL. Neither path sorts the data.
string scalar _xhdfe_pair_error(string scalar group, string scalar individual, string scalar sample)
{
    transmorphic scalar seen
    real matrix ids
    real colvector groups
    string colvector members
    string rowvector pair
    real scalar i

    if (st_isnumvar(individual)) {
        st_view(ids, ., (group, individual), sample)
        seen = asarray_create("real", 2)
        for (i = 1; i <= rows(ids); i++) {
            if (ids[i,2] < 0) return("individual identifier must be nonnegative")
            if (ids[i,2] != floor(ids[i,2])) return("individual identifier must be integer-valued")
            if (ids[i,2] > 2^53) return("individual identifier exceeds the exact integer range of a double")
            if (asarray_contains(seen, ids[i,.])) return("group and individual do not uniquely identify the observations")
            asarray(seen, ids[i,.], 1)
        }
    }
    else {
        st_view(groups, ., group, sample)
        members = st_sdata(., individual, sample)
        seen = asarray_create("string", 2)
        for (i = 1; i <= rows(groups); i++) {
            pair = (strofreal(groups[i], "%21x"), members[i])
            if (asarray_contains(seen, pair)) return("group and individual do not uniquely identify the observations")
            asarray(seen, pair, 1)
        }
    }
    return("")
}
end

capture mata drop _xhdfe_one_row()
mata:
// 1 when the marker selects a single row. The first block with a second one decides, so that the usual sample costs
// nothing; one that starts late in the data is counted a block at a time, never a row at a time.
real scalar _xhdfe_one_row(string scalar marker)
{
    real colvector sample
    real scalar first, last, selected

    selected = 0
    for (first = 1; first <= st_nobs() & selected < 2; first = last + 1) {
        last = min((first + 65535, st_nobs()))
        st_view(sample, (first, last), marker)
        selected = selected + sum(sample)
    }
    return(selected == 1)
}
end

capture mata drop _xhdfe_fit_id()
mata:
// The identifier of a fit and of its saved residuals: the command, the response, the sample sizes, degrees of freedom,
// sums of squares and coefficients in e(), and the residuals and response of 16 observations of the sample, or of all
// when they are fewer. Two identical fits share it. A change in the data that leaves all of this equal is not seen.
// There is no pass over the data: up to 65536 observations are read, and in larger data that many fixed positions at
// most, spread by the golden ratio, which finds the sample also when it is one block or one row in many. A sample of a
// few rows in millions can give fewer than 16, or none: what e() holds then stands alone.
string scalar _xhdfe_fit_id(string scalar residuals, string scalar response)
{
    string rowvector names
    real rowvector results
    real matrix value, cells
    real colvector rows, kept
    real scalar i, n, probes, limit

    names = tokens("N N_full num_singletons df_m df_a df_r rss tss tss_within")
    results = J(1, cols(names), .)
    for (i = 1; i <= cols(names); i++) {
        value = st_numscalar("e(" + names[i] + ")")
        if (rows(value)) results[i] = value
    }
    n = st_nobs()
    limit = min((n, 65536))
    for (probes = (n > limit ? 4096 : limit); 1; probes = limit) {
        rows = 1::probes
        if (n > limit) rows = 1 :+ floor(n :* mod(rows :* 0.6180339887498949, 1))
        cells = st_data(rows, (residuals, response))
        kept = selectindex(cells[.,1] :< .)
        if (length(kept) >= 16 | probes == limit) break
    }
    if (length(kept) > 16) kept = kept[1 :+ floor((0::15) :* (length(kept) - 1) :/ 15)]
    cells = (length(kept) ? cells[kept,.] : J(0, 2, .))
    return(invtokens(strofreal((hash1(st_global("e(cmdline)")), hash1(st_global("e(depvar)")), hash1(results),
        hash1(st_matrix("e(b)")), hash1(st_matrixcolstripe("e(b)")), hash1(cells)), "%21x")))
}
end

capture mata drop _xhdfe_unquote()
mata:
// The options of the caller named in words, declared asis, without the quotes around their words: "id f", "id" "f" and
// id "f" are id f, what Stata leaves of an option of type string, the type of reghdfe's. A mark inside a word, as in
// "id"#"f", is an error, as there. Those named in whole lose only quotes around the entire text, for what reads them
// takes the inner ones: absorption_cache("a path"). Text without quotes stays as typed.
void _xhdfe_unquote(string scalar words, string scalar whole)
{
    string rowvector names, parts
    string scalar text
    real scalar i, n

    n = cols(tokens(words))
    names = tokens(words), tokens(whole)
    for (i = 1; i <= cols(names); i++) {
        text = st_local(names[i])
        if (!strpos(text, char(34))) continue
        parts = tokens(text)
        if (i > n) {
            if (cols(parts) == 1) st_local(names[i], parts)
            continue
        }
        // Again for a second layer, a quoted text that holds quotes.
        text = invtokens(tokens(invtokens(parts)))
        if (strpos(text, char(34))) {
            errprintf("%s() has a quotation mark inside a word\n", names[i])
            exit(198)
        }
        st_local(names[i], text)
    }
}
end

capture mata drop _xhdfe_fix_v()
mata:
void _xhdfe_fix_v(string scalar Vname)
{
    real matrix V
    string matrix rowstripe
    string matrix colstripe
    real scalar r, c, i, j, found
    real scalar eps

    V = st_matrix(Vname)
    rowstripe = st_matrixrowstripe(Vname)
    colstripe = st_matrixcolstripe(Vname)
    r = rows(V)
    c = cols(V)
    found = 0
    eps = 1e-12
    for (i = 1; i <= r; i++) {
        for (j = 1; j <= c; j++) {
            if (!(V[i, j] < .)) {
                V[i, j] = 0
                found = 1
            }
        }
    }
    if (r == c & r > 0) {
        V = 0.5 * (V + V')
        for (i = 1; i <= r; i++) {
            if (V[i, i] < 0 & V[i, i] > -eps) {
                V[i, i] = 0
            }
        }
        found = 1
    }
    if (found) {
        st_matrix(Vname, V)
        st_matrixrowstripe(Vname, rowstripe)
        st_matrixcolstripe(Vname, colstripe)
    }
}
end

capture mata drop _xhdfe_quiet_table()
mata:
// r(table) of a suppressed ereturn display, level(level), computed from e(b),
// e(V) and e(df_r) and stored in matrix name: returns 1 (t statistics) or 2
// (z statistics). Returns 0 and stores nothing outside the domain where the
// expressions were compared bit for bit with ereturn display: one equation,
// plain names (no factor-variable or time-series operator, so no base, empty
// or o.-omitted cell), every coefficient nonzero (a zero one with a zero
// variance is labelled omitted), every variance zero or positive, e(df_r)
// absent (z) or nonmissing (t), and no first-stage results (first, ffirst).
// A zero variance gives a missing standard error, as there.
real scalar _xhdfe_quiet_table(string scalar name, string scalar level)
{
    real rowvector b, v, se, st, p
    string matrix stripe
    real scalar k, df, tdist, crit, a

    if (rows(st_matrix("e(first)")) > 0) return(0)
    b = st_matrix("e(b)")
    stripe = st_matrixcolstripe("e(b)")
    k = cols(b)
    if (rows(b) != 1 | k == 0) return(0)
    if (any(stripe[., 1] :!= "") | any(strpos(stripe[., 2], ".")) | any(strpos(stripe[., 2], "#"))) {
        return(0)
    }
    if (hasmissing(b) | any(b :== 0)) return(0)
    v = diagonal(st_matrix("e(V)"))'
    if (cols(v) != k | hasmissing(v) | any(v :< 0)) return(0)
    df = st_numscalar("e(df_r)")
    tdist = (rows(df) > 0)
    if (tdist) {
        if (df >= .) return(0)
    }
    se = sqrt(v) :/ (v :> 0)
    st = b :/ se
    a = (100 - strtoreal(level)) / 200
    if (tdist) {
        p = 2 * ttail(df, abs(st))
        crit = invttail(df, a)
    }
    else {
        df = .
        p = 2 * normal(-abs(st))
        crit = -invnormal(a)
    }
    st_matrix(name, (b \ se \ st \ p \ (b - crit :* se) \ (b + crit :* se) \
        J(1, k, df) \ J(1, k, crit) \ J(1, k, 0)))
    st_matrixrowstripe(name, (J(9, 1, ""),
        ("b", "se", (tdist ? "t" : "z"), "pvalue", "ll", "ul", "df", "crit", "eform")'))
    st_matrixcolstripe(name, stripe)
    return(tdist ? 1 : 2)
}
end

capture mata drop _xhdfe_fv_cleanname()
capture mata drop _xhdfe_fv_normname()
capture mata drop _xhdfe_expand_fv_base()
mata:
// Drop "b"/"n" factor markers from a term name but keep omit markers, so
// matrix-colnames artifacts like "2bn.cat" -> "2.cat" and "2bno.race" ->
// "2o.race" once the true base column is re-inserted (reghdfe stripe).
string scalar _xhdfe_fv_cleanname(string scalar s, | string scalar canonical)
{
    string rowvector parts, reference
    string scalar out, p, pre, post, digits, markers, base
    real scalar i, dot, j

    // In a time-series term, retain genuine b/bn markers from fvexpand,
    // distinguishing them from the bn markers added by matrix colnames.
    reference = J(1, 0, "")
    if (args() == 2) {
        if (regexm(canonical, "(^|#)([0-9]+[bno]*|co?|o)?[LFDS][0-9LFDS]*[.]")) {
            reference = tokens(subinstr(canonical, "#", " # "))
        }
    }
    parts = tokens(subinstr(s, "#", " # "))
    out = ""
    for (i = 1; i <= cols(parts); i++) {
        p = parts[i]
        if (p != "#") {
            dot = strpos(p, ".")
            if (dot > 1) {
                pre = substr(p, 1, dot - 1)
                post = substr(p, dot, .)
                j = 1
                while (j <= strlen(pre) & strpos("0123456789", substr(pre, j, 1)) > 0) {
                    j++
                }
                if (j > 1) {
                    digits = substr(pre, 1, j - 1)
                    markers = substr(pre, j, .)
                    base = ""
                    if (i <= cols(reference)) {
                        if (regexm(reference[i], "^[0-9]+(bn?)[LFDS0-9]*[.]")) base = regexs(1)
                    }
                    // Keep the entire operator (e.g. 2bnoL2.g -> 2oL2.g).
                    while (j <= strlen(pre) & strpos("bno", substr(pre, j, 1)) > 0) {
                        j++
                    }
                    p = digits + base + (strpos(markers, "o") ? "o" : "") + substr(pre, j, .) + post
                }
            }
        }
        out = out + p
    }
    return(out)
}
// Strip factor-variable base/omit markers from a term name so that e.g.
// "4o.cat", "1b.cat", and "4.cat" all normalize to "4.cat" (interaction
// parts are normalized independently).
string scalar _xhdfe_fv_normname(string scalar s)
{
    string rowvector parts
    string scalar out, p, pre, post, digits
    real scalar i, dot, j

    parts = tokens(subinstr(s, "#", " # "))
    out = ""
    for (i = 1; i <= cols(parts); i++) {
        p = parts[i]
        if (p != "#") {
            if (substr(p, 1, 2) == "o.") {
                p = substr(p, 3, .)
            }
            else if (regexm(p, "^o[LFDS][0-9LFDS]*[.]")) {
                p = substr(p, 2, .)
            }
            // co.x and coL.x are c.x and cL.x with the omission mark.
            if (substr(p, 1, 2) == "co" & strpos(".LFDS", substr(p, 3, 1)) > 0) {
                p = "c" + substr(p, 3, .)
            }
            dot = strpos(p, ".")
            if (dot > 1) {
                pre = substr(p, 1, dot - 1)
                post = substr(p, dot, .)
                j = 1
                while (j <= strlen(pre) & strpos("0123456789", substr(pre, j, 1)) > 0) {
                    j++
                }
                if (j > 1) {
                    // Only the factor markers are interchangeable. 2.g,
                    // 2L.g and 2L2.g are distinct columns.
                    digits = substr(pre, 1, j - 1)
                    while (j <= strlen(pre) & strpos("bno", substr(pre, j, 1)) > 0) {
                        j++
                    }
                    p = digits + substr(pre, j, .) + post
                }
            }
        }
        out = out + p
    }
    return(out)
}

// Re-insert base/omitted factor-variable levels into b/V/omit_reason as
// structural-zero columns with canonical names (reghdfe/Stata stripe parity).
// canon holds the fvexpand expansion of the regressor list on the estimation
// sample; existing columns are matched by marker-normalized name and keep
// their (possibly o.-marked) names and values. sent holds the terms of the
// fitted columns, in their order.
void _xhdfe_expand_fv_base(string scalar bname, string scalar Vname,
                           string scalar omitname, string scalar canon,
                           string scalar sent)
{
    real matrix b, V, om, bn, Vn, omn
    string matrix stripe
    string colvector names, norm_names, target
    string rowvector want, keys, fitted
    string scalar t, nt, nm
    real colvector src, used, own
    real scalar i, j, kx, kn, pos, have_cons, same

    b = st_matrix(bname)
    V = st_matrix(Vname)
    om = st_matrix(omitname)
    stripe = st_matrixcolstripe(bname)
    names = stripe[., 2]
    kx = cols(b)
    if (kx <= 0) {
        return
    }
    have_cons = (names[kx] == "_cons")

    norm_names = J(kx, 1, "")
    for (i = 1; i <= kx; i++) {
        norm_names[i] = _xhdfe_fv_normname(names[i])
    }

    want = tokens(canon)
    target = J(0, 1, "")
    src = J(0, 1, .)
    used = J(kx, 1, 0)
    keys = J(1, cols(want), "")
    for (i = 1; i <= cols(want); i++) {
        keys[i] = _xhdfe_fv_normname(want[i])
    }
    // An omitted term written before another one with the same normalized name
    // (o.x x, or o.coLx cLx) must not take its column: a column belongs first
    // to the term that was sent to the plugin.
    own = J(cols(want), 1, 0)
    if (rows(uniqrows(keys')) < cols(want)) {
        fitted = tokens(sent)
        for (i = 1; i <= cols(want); i++) {
            for (j = 1; j <= min((kx, cols(fitted))); j++) {
                if (!used[j] & fitted[j] == want[i]) {
                    own[i] = j
                    used[j] = 1
                    break
                }
            }
        }
    }
    for (i = 1; i <= cols(want); i++) {
        t = want[i]
        nt = keys[i]
        pos = own[i]
        for (j = 1; j <= kx & pos == 0; j++) {
            if (!used[j] & norm_names[j] == nt) {
                pos = j
            }
        }
        if (pos > 0) {
            used[pos] = 1
            // matrix colnames canonicalizes a base-less factor set with "bn"
            // markers (2.cat -> 2bn.cat); strip them now that the true base
            // column is being re-inserted. Omit markers survive (2bno.cat ->
            // 2o.cat), matching the reghdfe stripe.
            target = target \ (om[pos, 1] > 0 ?
                               _xhdfe_fv_cleanname(names[pos], t) : t)
            src = src \ pos
        }
        else {
            // Structural zero column (base level or user-omitted term). Mark
            // continuous parts of base interactions as omitted ("#co.") the
            // way Stata/reghdfe stripe them.
            nm = t
            // A continuous term can come twice, written as x x or from a
            // temporal ## expansion. Its first occurrence used the fitted
            // column; mark the extra structural zero as o.x or oL.x, as
            // regress does.
            if (regexm(t, "^([LFDS][0-9LFDS]*[.])?[^.#]+$")) {
                if (sum(norm_names :== nt)) nm = (strpos(t, ".") ? "o" : "o.") + t
            }
            if (strpos(nm, "b.") > 0 & strpos(nm, "#") > 0) {
                nm = subinstr(nm, "#c.", "#co.")
            }
            target = target \ nm
            src = src \ 0
        }
    }
    // Keep any leftover estimated columns (defensive; preserves order). An
    // omitted one belongs to a level that left with the singletons.
    for (j = 1; j <= kx; j++) {
        if (!used[j] & names[j] != "_cons" & om[j, 1] == 0) {
            target = target \ _xhdfe_fv_cleanname(names[j])
            src = src \ j
            used[j] = 1
        }
    }
    if (have_cons) {
        target = target \ "_cons"
        src = src \ kx
    }

    kn = rows(target)
    if (kn == kx) {
        // Nothing to insert; keep the plugin stripe untouched.
        same = 1
        for (i = 1; i <= kn; i++) {
            if (src[i] != i) {
                same = 0
                break
            }
        }
        if (same) {
            return
        }
    }

    bn = J(1, kn, 0)
    Vn = J(kn, kn, 0)
    omn = J(kn, 1, 0)
    for (i = 1; i <= kn; i++) {
        if (src[i] > 0) {
            bn[1, i] = b[1, src[i]]
            omn[i, 1] = om[src[i], 1]
            for (j = 1; j <= kn; j++) {
                if (src[j] > 0) {
                    Vn[i, j] = V[src[i], src[j]]
                }
            }
        }
        else {
            // Structural base/user-omitted term inserted only for the stripe.
            omn[i, 1] = 2
        }
    }

    st_matrix(bname, bn)
    st_matrixcolstripe(bname, (J(kn, 1, ""), target))
    st_matrix(Vname, Vn)
    st_matrixcolstripe(Vname, (J(kn, 1, ""), target))
    st_matrixrowstripe(Vname, (J(kn, 1, ""), target))
    st_matrix(omitname, omn)
    st_matrixrowstripe(omitname, (J(kn, 1, ""), target))
    st_matrixcolstripe(omitname, (J(1, 1, ""), J(1, 1, "reason")))
}
end

capture mata: mata drop _xhdfe_group_scatter()
mata:
// The codes of _xhdfe_string_group back into the order of the observations:
// row r of the sorted frame holds the code of the selected observation at
// position idx[r]. The frame is read in fixed blocks of rows while it is the
// current frame, so that Mata holds the output vector and one block; the codes
// are then stored into target at the observations of selvar in the caller's
// frame.
void _xhdfe_group_scatter(string scalar frame, string scalar idxvar,
                          string scalar codevar, string scalar target,
                          string scalar selvar)
{
    string scalar origin
    real colvector out
    real scalar n, a, b, step

    origin = st_framecurrent()
    st_framecurrent(frame)
    n = st_nobs()
    out = J(n, 1, .)
    step = 1048576
    for (a = 1; a <= n; a = a + step) {
        b = min((a + step - 1, n))
        out[st_data((a, b), idxvar)] = st_data((a, b), codevar)
    }
    st_framecurrent(origin)
    st_store(., target, selvar, out)
}
end

capture mata: mata drop _xhdfe_optimisation_source()
capture mata: mata drop _xhdfe_optimisation_rows()
capture mata: mata drop _xhdfe_optimisation_snapshot()
capture mata: mata drop _xhdfe_opt_key_outcomes()
capture mata: mata drop _xhdfe_opt_conventional()
capture mata: mata drop _xhdfe_opt_resident()
capture mata: mata drop _xhdfe_opt_publish()
capture mata: mata drop _xhdfe_perf_add()
capture mata: mata drop _xhdfe_perf_tuning()
capture mata: mata drop _xhdfe_perf_benign()
capture mata: mata drop _xhdfe_perf_scalar()
capture mata: mata drop _xhdfe_perf_summary()
mata:
string rowvector _xhdfe_optimisation_rows()
{
    return(tokens("absorption_method auto_method auto_retry early_routing preconditioner " +
        "acceleration symmetric_sweep jacobi_relaxation reduced_pcg reduced_pcg_cuda reduced_pcg_fine " +
        "reduced_pcg_joint reduced_pcg_split reduced_pcg_device reduced_pcg_chat_stop reduced_pcg_cuda_residual " +
        "tiled_normal slope_solver slope_scores slope_csr_owner slope_cg_accept slope_fuse " +
        "gpu_backend weighted_cpu_route cuda_tail cuda_exact_tree cuda_weighted_completion " +
        "threads auto_team fused_read parallel_read read_pretouch wide_id_read huge_pages " +
        "absorption_cache fe_structure_cache mobility_profile fe_recovery savefe_projection stored_residuals " +
        "group_individual_direct group_cuda_reference packed_layout cluster_fusion cluster_shared_passes " +
        "fit_stats_chunked collinearity_fixed dof_observed_prefix absorption_input_copy sparse_rank " +
        "exact_cpu_projection weighted_cell_projection mlsmr_rhs precision_continuation cg_restart " +
        "joint_probe_team joint_pattern_team joint_values_team slope_team_indexers multiway_input_copies " +
        "multiway_score_copies tls_column_blocks mlsmr_domains mlsmr_block_elimination " +
        "mlsmr_csr_domains mlsmr_parallel_schur mlsmr_ac_arena mlsmr_ac_buckets " +
        "mlsmr_ac_dedup mlsmr_factor_products mlsmr_parallel_apply mlsmr_disjoint_apply " +
        "packed_fused packed_polish cg_handoff cuda_adaptive_cg group_fused_operator " +
        "auto_two_fe_shape auto_mlsmr_full_probe mlsmr_skip_pairs cuda_accuracy_retry " +
        "cuda_forward_probe reduced_pcg_companion krylov_probe mlsmr_difficulty_gate reduced_pcg_joint_cuda " +
        "reduced_pcg_runs"))
}

void _xhdfe_optimisation_source(real matrix values, string rowvector rows,
                                string rowvector options, string scalar rowname,
                                string scalar fullname)
{
    real colvector found
    found = selectindex(rows' :== rowname)
    if (length(found) & any(options :== fullname)) values[found[1], 2] = 1
}

void _xhdfe_opt_conventional(string rowvector expected,
                             real matrix values, real matrix settings,
                             string rowvector names, string rowvector details,
                             string rowvector setting_names)
{
    real scalar i, j, count, asked, source, status, quiet, eligible, reason, schema
    real colvector found
    string scalar why
    string rowvector data, options, globals
    string colvector column

    data = tokens(st_local("xhdfe_opt_data"))
    if (length(data) < 2) _error(498)
    // Schemas 1 and 2 stop before the last rows: reduced_pcg_joint_cuda came with 2, reduced_pcg_runs with 3.
    schema = strtoreal(data[1])
    if (!anyof((1, 2, 3), schema)) _error(498)
    expected = expected[1..(length(expected) - 3 + schema)]
    count = length(expected)
    if (length(data) != 2 + count * 11) _error(498)
    if (strtoreal(data[2]) != count) _error(498)
    values = J(count, 9, .)
    names = details = J(1, count, "")
    for (i = 1; i <= count; i++) {
        j = (i - 1) * 11 + 3
        names[i] = data[j]
        values[i, .] = strtoreal(data[(j+1)..(j+9)])
        details[i] = data[j+10]
    }
    if (any(names :!= expected) | any(values[,2] :>= .) | any(values[,8] :>= .)) _error(498)
    globals = tokens(st_local("xhdfe_opt_globals"))
    // names stays fixed until the ado rows are appended below: transpose it once.
    column = names'
    for (i = 1; i <= length(globals); i++) {
        found = selectindex(column :== globals[i])
        if (length(found)) values[found[1], 2] = 2
    }
    options = tokens(st_local("xhdfe_opt_argline"))
    _xhdfe_optimisation_source(values, names, options, "absorption_method", "absorptionmethod")
    _xhdfe_optimisation_source(values, names, options, "auto_method", "absorptionmethod")
    _xhdfe_optimisation_source(values, names, options, "threads", "numthreads")
    _xhdfe_optimisation_source(values, names, options, "symmetric_sweep", "symmetricsweep")
    _xhdfe_optimisation_source(values, names, options, "jacobi_relaxation", "jacobirelaxation")
    _xhdfe_optimisation_source(values, names, options, "fe_recovery", "ferecoverymethod")
    _xhdfe_optimisation_source(values, names, options, "weighted_cpu_route", "weightedcpuroute")
    _xhdfe_optimisation_source(values, names, options, "absorption_cache", "absorptioncache")
    _xhdfe_optimisation_source(values, names, options, "absorption_cache", "abscachemode")
    _xhdfe_optimisation_source(values, names, options, "fe_structure_cache", "festructurecache")
    _xhdfe_optimisation_source(values, names, options, "fe_structure_cache", "fescache")
    _xhdfe_optimisation_source(values, names, options, "fe_structure_cache", "fecachemode")
    _xhdfe_optimisation_source(values, names, options, "mobility_profile", "mobilityprofile")
    _xhdfe_optimisation_source(values, names, options, "mobility_profile", "mobfile")
    _xhdfe_optimisation_source(values, names, options, "stored_residuals", "residuals")
    _xhdfe_optimisation_source(values, names, options, "stored_residuals", "residuals2")
    found = selectindex(column :== "slope_solver")
    source = strtoreal(st_local("xhdfe_opt_slope_source"))
    if (!missing(source)) values[found[1], 2] = source
    data = tokens(st_local("xhdfe_opt_tuning"))
    if (length(data) < 2) _error(498)
    count = strtoreal(data[2])
    if (data[1] != "1" | count < 1 | length(data) != 2 + count * 3) _error(498)
    settings = J(count, 2, .)
    setting_names = J(1, count, "")
    for (i = 1; i <= count; i++) {
        j = (i - 1) * 3 + 3
        setting_names[i] = data[j]
        settings[i, .] = strtoreal(data[(j+1)..(j+2)])
    }
    _xhdfe_optimisation_source(settings, setting_names, options, "default_threads", "defaultthreads")
    _xhdfe_optimisation_source(settings, setting_names, options, "max_threads", "maxthreads")
    _xhdfe_optimisation_source(settings, setting_names, options, "min_parallel_rows", "minparrows")
    _xhdfe_optimisation_source(settings, setting_names, options, "target_rows_per_thread", "targetrpt")
    _xhdfe_optimisation_source(settings, setting_names, options, "max_iter", "maxiter")
    _xhdfe_optimisation_source(settings, setting_names, options, "tolerance", "tolerance")
    _xhdfe_optimisation_source(settings, setting_names, options, "fe_tolerance", "fetolerance")
    _xhdfe_optimisation_source(settings, setting_names, options, "convergence", "convergence")
    _xhdfe_optimisation_source(settings, setting_names, options, "tolerance_mode", "tolerancemode")
    _xhdfe_optimisation_source(settings, setting_names, options, "abs_cache_path_configured", "absorptioncache")
    _xhdfe_optimisation_source(settings, setting_names, options, "fe_cache_path_configured", "fescache")
    _xhdfe_optimisation_source(settings, setting_names, options, "fe_cache_path_configured", "festructurecache")
    asked = st_local("xhdfe_opt_quiet_request") != ""
    status = st_local("xhdfe_opt_quiet_request") != "off"
    eligible = strtoreal(st_local("xhdfe_opt_eligible"))
    quiet = strtoreal(st_local("xhdfe_opt_quiet"))
    if (!status) {
        reason = 2
        why = "off"
    }
    else if (quiet) {
        reason = 0
        why = "none"
    }
    else if (eligible) {
        reason = 5
        why = "display_domain"
    }
    else {
        reason = 3
        why = "display_scope"
    }
    names = names, "quiet_display", "sort_preserve", "compatibility"
    // Row joins bind tighter than conditional expressions in Mata.
    values = values \ (status, asked, eligible, eligible, eligible & !quiet, quiet != 0, quiet, reason, (quiet ? 0 : 1))
    details = details, why
    asked = strtoreal(st_local("force_sort"))
    status = st_local("runner") == "_xhdfe_estimate_sortpreserve"
    source = strtoreal(st_local("force_sort_source"))
    if (missing(source)) source = 0
    values = values \ (asked, source, 1, status, 0, status, status, 0, 0)
    details = details, (status ? (asked ? "forced" : "sort_key") : "no_sort_key")
    count = strtrim(st_local("xhdfe_opt_compat")) != ""
    values = values \ (count, count, 0, 0, 0, 0, ., (count ? 9 : 2), 0)
    details = details, (count ? "compatibility_only" : "off")
    names = names, "resident_geometry_cache", "resident_sample_read"
    details = details, "conventional_scope", "conventional_scope"
    values = values \ (J(2, 1, 1) * (., ., 0, 0, 0, 0, ., 3, 0))
}

void _xhdfe_opt_resident(string rowvector expected,
                         real matrix values, real matrix settings,
                         string rowvector names, string rowvector details,
                         string rowvector setting_names)
{
    real scalar count, status, readers, configured, hit, joint_request, joint_source
    real colvector found
    string scalar route
    string rowvector options

    route = st_global("e(rgpu_absorption_method)")
    status = 2
    if (route == "rgpu-identity") status = 0
    else if (route == "rgpu-group-projection") status = 1
    readers = st_numscalar("e(rgpu_sample_compare_readers)")
    configured = st_numscalar("e(rgpu_geometry_configured)")
    hit = st_numscalar("e(rgpu_geometry_cache_hit)")
    names = (expected, "quiet_display", "sort_preserve", "compatibility",
             "resident_geometry_cache", "resident_sample_read")
    count = length(names)
    details = J(1, count, "resident_scope")
    values = J(count, 1, 1) * (., ., 0, 0, 0, 0, ., 3, 0)
    found = selectindex(names' :== "gpu_backend")
    values[found[1], .] = (1, strtoreal(st_local("rgpu_backend_source")), 1, 1, 0, 1, 1, 0, 0)
    details[found[1]] = "none"
    found = selectindex(names' :== "absorption_method")
    values[found[1], .] = (., 4, 1, 1, 0, 1, status, 0, 0)
    details[found[1]] = route
    joint_request = st_local("rt_reduced_pcg_joint_cuda") == "1"
    joint_source = strtoreal(st_local("rt_src_reduced_pcg_joint_cuda"))
    if (missing(joint_source)) joint_source = 0
    found = selectindex(names' :== "reduced_pcg_joint_cuda")
    values[found[1], .] = (joint_request, joint_source, 0, 0, 0, 0, ., (joint_request ? 3 : 2), 0)
    details[found[1]] = joint_request ? "resident_scope" : "off"
    values[count-1, .] = (configured, 4, configured, configured, configured & !hit, hit, hit,
                          (hit ? 0 : (configured ? 5 : 2)), (configured & !hit ? 10 : 0))
    details[count-1] = configured ? (hit ? "none" : "absent_or_signature") : "off"
    values[count, .] = (st_numscalar("e(rgpu_sample_compare_limit)"), 4, readers > 0, readers > 0, 0,
                       readers > 1, readers, (readers > 1 ? 0 : 4), (readers == 1 ? 12 : 0))
    details[count] = readers > 1 ? "none" : (readers == 0 ? "sample_not_compared" : "serial")
    setting_names = ("tolerance", "max_iter")
    settings = (st_numscalar("e(rgpu_tolerance)"), 0) \ (st_numscalar("e(rgpu_max_iter)"), 0)
    options = tokens(st_local("rgpu_optline"))
    _xhdfe_optimisation_source(settings, setting_names, options, "tolerance", "tolerance")
    _xhdfe_optimisation_source(settings, setting_names, options, "max_iter", "maxiter")
}

void _xhdfe_opt_publish(string scalar diagnostics, string scalar tuning,
                        real scalar resident, real matrix values, real matrix settings,
                        string rowvector names, string rowvector details,
                        string rowvector setting_names)
{
    real scalar i, asked, source, joint_used, schema
    real colvector found, positions
    string scalar name, why
    string rowvector setting_keys, appended
    string colvector column

    asked = st_local("explicit_rgpu") == "1" | st_local("upload_active") == "1"
    source = st_local("explicit_rgpu") == "1" ? 1 : (asked ? 4 : 0)
    why = st_local("rgpu_fallback")
    if (why == "") why = resident ? "none" : "off"
    names = names, "resident_route"
    details = details, why
    values = values \ (asked, source, (asked ? resident : -1), resident, 0, resident, resident,
                        (resident ? 0 : (asked ? 3 : 2)), (asked & !resident ? 2 : 0))
    asked = resident ? st_numscalar("e(rgpu_sample_store_bytes)") == 0 : st_local("xhdfe_opt_nosample") != ""
    names = names, "omit_sample_marker"
    details = details, (asked ? "nosample" : "sample_posted")
    values = values \ (asked, asked, 1, asked, 0, asked, asked, (asked ? 0 : 2), 0)
    // Keep the entire version-1 public order, including the seven ado rows; the
    // rows that versions 2 and 3 appended follow it, in that order.
    joint_used = 0
    schema = 1
    appended = ("reduced_pcg_joint_cuda", "reduced_pcg_runs")
    for (i = 1; i <= length(appended); i++) {
        column = names'
        found = selectindex(column :== appended[i])
        if (!length(found)) continue
        schema = i + 1
        if (i == 1) joint_used = values[found[1],6] == 1
        positions = selectindex(column :!= appended[i]) \ found
        names = names[positions']
        details = details[positions']
        values = values[positions,.]
    }
    st_local("xhdfe_opt_diag_schema", strofreal(schema))
    st_local("xhdfe_opt_joint_cpu_used", strofreal(joint_used))
    st_matrix(diagnostics, values)
    st_matrixrowstripe(diagnostics, (J(length(names), 1, ""), names'))
    st_matrixcolstripe(diagnostics, (J(9, 1, ""), tokens("request source eligible attempts rejected used effective reason fallback")'))
    setting_keys = setting_names
    for (i = 1; i <= length(setting_names); i++) {
        name = setting_names[i]
        if (name == strupper(name)) setting_keys[i] = "XHDFE_" + name
        setting_names[i] = substr(name, 1, 32)
    }
    if (rows(uniqrows(setting_names')) != length(setting_names)) _error(498)
    st_matrix(tuning, settings)
    st_matrixrowstripe(tuning, (J(length(setting_names), 1, ""), setting_names'))
    st_matrixcolstripe(tuning, (J(2, 1, ""), ("value" \ "source")))
    st_local("xhdfe_opt_detail", invtokens(names :+ "=" :+ details))
    st_local("xhdfe_opt_tuning_keys", invtokens(setting_names :+ "=" :+ setting_keys))
    st_local("xhdfe_opt_used", invtokens(select(names, values[.,6]' :== 1)))
    st_local("xhdfe_opt_outcomes", invtokens(names :+ "=" :+ strofreal(values[.,3]') :+
        "/" :+ strofreal(values[.,6]') :+ "/" :+ strofreal(values[.,8]') :+ "/" :+ strofreal(values[.,9]')))
    _xhdfe_opt_key_outcomes(names, values, details, resident)
    _xhdfe_perf_summary(values, settings, names, details, setting_keys, resident)
}

void _xhdfe_perf_add(string rowvector entries, string scalar key, string scalar why)
{
    if (!length(entries)) entries = key + "=" + why
    else if (!any(strpos(entries, key + "=") :== 1)) entries = entries, key + "=" + why
}

real scalar _xhdfe_perf_tuning(real matrix settings, string rowvector keys, string scalar key)
{
    real colvector found
    if (!length(keys)) return(.)
    found = selectindex(keys' :== key)
    if (!length(found)) return(.)
    return(settings[found[1],1])
}

real scalar _xhdfe_perf_scalar(string scalar name)
{
    real matrix x
    x = st_numscalar(name)
    if (!length(x)) return(.)
    return(x[1,1])
}

real scalar _xhdfe_perf_benign(string scalar why)
{
    return(any(tokens("unproved_connectivity shape cost levels groups segments columns maxiter reserve budget " +
        "no_eligible_blocks other_projection unused_application unused_in_final_covariance " +
        "probe_iteration_limit display_scope display_domain min_values min_rows numthreads_one " +
        "one_block auto_policy auto_max_threads auto_reader_cap block_cap checked_scope " +
        "sample_restriction off switch_off not_triggered unused") :== why))
}

// Every optimisation row keeps its original diagnostic. Summarise actual
// refusals and unavailable active requests without treating ordinary automatic
// admission tests as failures. Configured settings have their own outcomes.
void _xhdfe_perf_summary(real matrix values, real matrix settings, string rowvector names,
                         string rowvector details, string rowvector keys, real scalar resident)
{
    string rowvector alerts, decisions, visible, outcomes, mappings, skipped, trivial, settled
    string colvector outcome_column, mapping_column
    string scalar key, why, detail, reason, limit, counts, raw, line, val, state, mapped
    real scalar i, requested, effective, observed, workers, planned, read_request, work, minimum, positive_request, stop, split, source, late
    real rowvector stops
    real colvector found
    alerts = decisions = visible = J(1, 0, "")
    requested = .

    if (!resident) {
        requested = _xhdfe_perf_scalar("e(threads_requested)")
        effective = _xhdfe_perf_scalar("e(threads_effective)")
        observed = _xhdfe_perf_tuning(settings, keys, "fit_team_observed")
        workers = _xhdfe_perf_tuning(settings, keys, "fit_workers_observed")
        counts = "(resolved=" + strofreal(effective) + ",team=" + strofreal(observed) + ",workers=" + strofreal(workers) + ")"
        if (requested < . & requested > 1 & effective < requested) {
            why = st_global("e(thread_limit_reason)")
            if (why == "" | why == "none") why = "runtime_capacity"
            _xhdfe_perf_add(alerts, "threads", why + "(requested=" + strofreal(requested) + ")" + counts)
        }
        else if (effective < . & effective > 1 & ((observed < . & observed < effective) | (workers < . & workers < effective)))
            _xhdfe_perf_add(alerts, "threads", "below_resolved_team" + counts)
        else if (_xhdfe_perf_scalar("e(thread_limit_code)") == 6)
            _xhdfe_perf_add(alerts, "threads", "auto_team_coordination" + counts)
        else if (requested == 0 & _xhdfe_perf_scalar("e(openmp_enabled)") == 0 & _xhdfe_perf_scalar("e(N)") >= 100000)
            _xhdfe_perf_add(alerts, "threads", "openmp_unavailable")

        found = selectindex(names' :== "parallel_read")
        read_request = length(found) ? values[found[1],1] : .
        work = _xhdfe_perf_tuning(settings, keys, "read_values_observed")
        minimum = _xhdfe_perf_tuning(settings, keys, "parallel_read_min_values")
        planned = _xhdfe_perf_tuning(settings, keys, "read_team_planned")
        observed = _xhdfe_perf_tuning(settings, keys, "fused_read_team_observed")
        workers = _xhdfe_perf_tuning(settings, keys, "read_workers_observed")
        counts = "(planned=" + strofreal(planned) + ",team=" + strofreal(observed) + ",workers=" + strofreal(workers) + ")"
        reason = st_global("e(read_parallel_final_reason)")
        limit = st_global("e(read_parallel_limit_reason)")
        if (reason == "" & read_request != 0 & requested != 1 & _xhdfe_perf_scalar("e(read_parallel)") == 1)
            _xhdfe_perf_add(alerts, "parallel_read", "reader_usage_unverified")
        if (read_request != 0 & requested != 1 & reason != "") {
            if (any(tokens("read_difference read_anomaly read_alloc read_exception runtime_team_limited workers_limited runtime_capacity thread_resolution") :== reason))
                _xhdfe_perf_add(alerts, "parallel_read", reason + counts)
            else if (limit == "runtime_capacity") _xhdfe_perf_add(alerts, "parallel_read", limit + counts)
            else if (reason != "parallel_completed" & reason != "switch_off") {
                _xhdfe_perf_add(decisions, "parallel_read", reason)
                if (read_request == 1 | (!_xhdfe_perf_benign(reason) & work < . & minimum < . & work >= minimum))
                    _xhdfe_perf_add(alerts, "parallel_read", reason + counts)
            }
            else if (limit != "" & limit != "none") _xhdfe_perf_add(decisions, "parallel_read", limit + counts)
        }
        reason = st_global("e(selection_parallel_reason)")
        if (any(tokens("read_difference selection_anomaly selection_exception runtime_team_limited workers_limited") :== reason)) {
            planned = _xhdfe_perf_tuning(settings, keys, "selection_team_planned")
            counts = "(planned=" + strofreal(planned) + ",count=" +
                strofreal(_xhdfe_perf_tuning(settings, keys, "selection_count_workers")) + ",fill=" +
                strofreal(_xhdfe_perf_tuning(settings, keys, "selection_fill_workers")) + ")"
            _xhdfe_perf_add(alerts, "sample_selection", reason + counts)
        }
        if (_xhdfe_perf_scalar("e(read_sample_retry)") == 1) {
            why = st_global("e(read_sample_retry_reason)")
            if (why == "") why = "markout_retry"
            _xhdfe_perf_add(decisions, "checked_read", why)
            if (!_xhdfe_perf_benign(why) & why != "host_not_qualified")
                _xhdfe_perf_add(alerts, "checked_read", why + "(planned/team/workers=" + st_global("e(read_sample_retry_stats)") + ")")
        }
        else if (st_global("e(checked_read_request)") == "on" & _xhdfe_perf_scalar("e(checked_read)") == 0) {
            why = st_global("e(checked_read_scope_reason)")
            if (why == "") why = "not_eligible"
            _xhdfe_perf_add(decisions, "checked_read", why)
            if (requested != 1) _xhdfe_perf_add(alerts, "checked_read", why)
        }
        reason = st_global("e(reduced_pcg_ssor_status)")
        if ((_xhdfe_perf_scalar("e(reduced_pcg_ssor_requested)") == 1 & _xhdfe_perf_scalar("e(reduced_pcg_ssor_used)") == 0) |
            any(tokens("auto_fallback auto_discarded fallback discarded") :== reason))
            _xhdfe_perf_add(alerts, "reduced_pcg_ssor", reason)
        for (i = 1; i <= length(keys); i++) {
            if (strpos(keys[i], "_requires_explicit") & settings[i,1] == 1)
                _xhdfe_perf_add(alerts, subinstr(keys[i], "_requires_explicit", ""), "requires_explicit_threads")
        }
        observed = _xhdfe_perf_tuning(settings, keys, "interval2_rejected_products")
        if (observed > 0 & observed < .) _xhdfe_perf_add(alerts, "reduced_pcg_runs", "partial_numeric_fallback(" + strofreal(observed) + ")")
    }

    // Constant lists, built once per call rather than once per row or line.
    skipped = tokens("threads parallel_read compatibility")
    stops = (3, 4, 5, 7, 8, 9)
    for (i = 1; i <= length(names); i++) {
        key = names[i]
        why = details[i]
        stop = values[i,8]
        source = values[i,2]
        positive_request = source >= 1 & source <= 3 & values[i,1] > 0 & values[i,1] < .
        if (key == "compatibility" & stop == 9) _xhdfe_perf_add(alerts, key, "ignored_reghdfe_options")
        if (any(skipped :== key) | stop == 2 | values[i,1] == 0) continue
        // & binds tighter than |: the term the two tests below share.
        late = positive_request & anyof(stops, stop)
        if ((values[i,4] > 0 & stop != 0 & stop < .) | late |
            (key == "dof_observed_prefix" & why == "connected_extended" &
             stop == 0 & values[i,5] == 0 & values[i,6] == 1) |
            (key == "quiet_display" & st_local("output") == "quietly" & stop == 3))
            _xhdfe_perf_add(decisions, key, why)
        if ((late & key != "quiet_display") |
            (stop == 5 & values[i,5] > 0 & !_xhdfe_perf_benign(why)) |
            (anyof((7,8), stop) & values[i,1] > 0 & values[i,1] < . & key != "auto_team"))
            _xhdfe_perf_add(alerts, key, why)
        if (key == "resident_route" & values[i,1] == 1 & values[i,6] == 0 & why != "off")
            _xhdfe_perf_add(alerts, key, why)
    }

    outcomes = tokens(st_local("xhdfe_opt_setting_outcomes"))
    mappings = tokens(st_local("xhdfe_opt_setting_rows"))
    raw = st_local("rt_payload")
    // The lists every payload line is checked against, built once; an empty payload (the usual case)
    // builds nothing.
    if (raw != "") {
        outcome_column = outcomes'
        mapping_column = mappings'
        trivial = tokens("0 off false no cpu auto automatic default none")
        settled = tokens("used consulted")
        while (raw != "") {
            stop = strpos(raw, char(10))
            if (stop) {
                line = substr(raw, 1, stop-1)
                raw = substr(raw, stop+1, .)
            }
            else {
                line = raw
                raw = ""
            }
            split = strpos(line, "|")
            if (split < 7) continue
            key = strlower(substr(line, 7, split-7))
            val = strlower(strtrim(substr(line, split+3, .)))
            if (val == "" | any(trivial :== val)) continue
            state = "unverified"
            if (length(outcomes)) {
                found = selectindex(strpos(outcome_column, key + "=") :== 1)
                if (length(found)) state = substr(outcomes[found[1]], strlen(key)+2, .)
            }
            if (any(settled :== state)) continue
            mapped = key
            if (length(mappings)) {
                found = selectindex(strpos(mapping_column, key + "=") :== 1)
                if (length(found)) mapped = substr(mappings[found[1]], strlen(key)+2, .)
            }
            why = strpos(state, "/") ? substr(state, strpos(state, "/")+1, .) : state
            _xhdfe_perf_add(decisions, key, state)
            if (mapped == "parallel_read" & requested == 1) continue
            if (state != "overridden" & length(alerts)) {
                if (any(strpos(alerts, mapped + "=") :== 1)) continue
            }
            _xhdfe_perf_add(alerts, key, state)
        }
    }
    for (i = 1; i <= length(alerts); i++) {
        key = substr(alerts[i], 1, strpos(alerts[i], "=")-1)
        // These already have their own Stata notes.
        if (key == "compatibility" | key == "resident_route" |
            (key == "gpu_backend" & _xhdfe_perf_scalar("e(gpu_status_code)") == 7)) continue
        visible = visible, alerts[i]
    }
    st_local("xhdfe_perf_alerts", invtokens(alerts))
    st_local("xhdfe_perf_alert_count", strofreal(length(alerts)))
    st_local("xhdfe_perf_decisions", invtokens(decisions))
    st_local("xhdfe_perf_decision_count", strofreal(length(decisions)))
    st_local("xhdfe_perf_visible", length(visible) <= 3 ? invtokens(visible) :
             invtokens(visible[1..3]) + " and " + strofreal(length(visible)-3) + " more, see e(performance_alerts)")
}

void _xhdfe_optimisation_snapshot(string scalar diagnostics, string scalar tuning, real scalar resident)
{
    real matrix values, settings
    string rowvector expected, names, details, setting_names

    expected = _xhdfe_optimisation_rows()
    values = settings = J(0, 0, .)
    names = details = setting_names = J(1, 0, "")
    if (!resident) _xhdfe_opt_conventional(expected, values, settings, names, details, setting_names)
    else _xhdfe_opt_resident(expected, values, settings, names, details, setting_names)
    _xhdfe_opt_publish(diagnostics, tuning, resident, values, settings, names, details, setting_names)
}

void _xhdfe_opt_key_outcomes(string rowvector names, real matrix values,
                            string rowvector details, real scalar resident)
{
    string rowvector requested, native, superseded, always
    string matrix direct
    string colvector direct_keys, native_column, name_column
    string scalar key, state, report, mapped, mappings
    real scalar i
    real colvector found, entry

    st_local("xhdfe_opt_setting_outcomes", "")
    st_local("xhdfe_opt_setting_rows", "")
    requested = tokens(st_local("rt_origins"))
    if (!length(requested)) return
    native = tokens(st_local("xhdfe_opt_config_outcomes"))
    superseded = tokens(st_local("xhdfe_opt_config_overrides"))
    direct = ("gpu_backend", "gpu_backend" \ "sortpreserve", "sort_preserve" \
        "parallel_read", "parallel_read" \ "parallel_read_pretouch", "read_pretouch" \
        "reduced_pcg", "reduced_pcg" \ "reduced_pcg_cuda", "reduced_pcg_cuda" \
        "reduced_pcg_joint", "reduced_pcg_joint" \ "reduced_pcg_split", "reduced_pcg_split" \
        "reduced_pcg_runs", "reduced_pcg_runs" \ "reduced_pcg_joint_cuda", "reduced_pcg_joint_cuda" \
        "reduced_pcg_apply_fine", "reduced_pcg_fine" \ "ready_resident_test", "reduced_pcg_device" \
        "original_normal_tiled", "tiled_normal" \ "mlsmr_ac_bucket_ordering", "mlsmr_ac_buckets" \
        "mlsmr_ac_dedup_degree_updates", "mlsmr_ac_dedup" \
        "slope_solver", "slope_solver" \ "cuda_slope_cg_accept", "slope_cg_accept" \
        "mlsmr_parallel_apply", "mlsmr_parallel_apply" \ "mlsmr_disjoint_direct_apply", "mlsmr_disjoint_apply")
    direct = direct \ ("absorb_input_copy", "absorption_input_copy" \
        "auto_2fe_shape", "auto_two_fe_shape" \ "auto_early_routing", "early_routing" \
        "auto_mlsmr_full_probe", "auto_mlsmr_full_probe" \ "auto_routing_retry", "auto_retry" \
        "auto_team_coordination", "auto_team" \ "cluster_shared_passes", "cluster_shared_passes" \
        "collinearity_fixed", "collinearity_fixed" \ "cuda_exact_tree", "cuda_exact_tree" \
        "cuda_forward_probe", "cuda_forward_probe" \ "cuda_tail_handover", "cuda_tail" \
        "dof_observed_prefix", "dof_observed_prefix" \ "experiment_network_csr_owner", "slope_csr_owner" \
        "experiment_network_scores", "slope_scores" \ "fit_stats_chunked", "fit_stats_chunked" \
        "fused_read", "fused_read" \ "gate_krylov", "krylov_probe")
    direct = direct \ ("gi_cuda_reference", "group_cuda_reference" \
        "gi_direct", "group_individual_direct" \ "gi_fuse_operator_regions", "group_fused_operator" \
        "gpu_cg_auto", "cuda_adaptive_cg" \ "huge_pages", "huge_pages" \
        "mixed_fuse_slopes", "slope_fuse" \ "mlsmr_ac_arena", "mlsmr_ac_arena" \
        "mlsmr_block_elim", "mlsmr_block_elimination" \ "mlsmr_csr_domain", "mlsmr_csr_domains" \
        "mlsmr_factor_products", "mlsmr_factor_products" \ "mlsmr_parallel_schur", "mlsmr_parallel_schur" \
        "mlsmr_skip_pair_dims", "mlsmr_skip_pairs" \ "multiway_input_copy", "multiway_input_copies" \
        "multiway_scores_copy", "multiway_score_copies" \ "ols_fused_cluster", "cluster_fusion")
    direct = direct \ ("p8_cuda_weighted_completion", "cuda_weighted_completion" \
        "packed", "packed_layout" \ "packed_fused", "packed_fused" \ "packed_polish", "packed_polish" \
        "reduced_pcg_chat_stop", "reduced_pcg_chat_stop" \ "reduced_pcg_companion", "reduced_pcg_companion" \
        "reduced_pcg_cuda_replacement", "reduced_pcg_cuda_residual" \
        "reduced_pcg_joint_pattern_parallel", "joint_pattern_team" \
        "reduced_pcg_joint_probe_parallel", "joint_probe_team" \
        "reduced_pcg_joint_values_parallel", "joint_values_team" \
        "savefe_accurate_projection", "savefe_projection" \ "slope_team_indexers", "slope_team_indexers" \
        "sparse_rank", "sparse_rank" \ "tls_column_blocks", "tls_column_blocks" \ "wide_id_read", "wide_id_read")
    if (resident) direct[selectindex(direct[.,1] :== "parallel_read"),2] = "resident_sample_read"

    // Fixed for the whole loop: the direct keys, the transposed lists and the keys always read.
    direct_keys = direct[.,1]
    native_column = native'
    name_column = names'
    always = tokens("gpu_backend sortpreserve slope_solver")
    report = mappings = ""
    for (i = 1; i <= length(requested); i++) {
        key = substr(requested[i], 1, strpos(requested[i], "=") - 1)
        // One lookup per key serves the mapping and the outcome below.
        entry = selectindex(direct_keys :== key)
        mapped = length(entry) ? direct[entry[1],2] : key
        mappings = mappings + " " + key + "=" + mapped
        state = "not_read"
        if (length(native)) {
            found = selectindex(strpos(native_column, key + "=") :== 1)
            if (length(found)) state = substr(native[found[1]], strlen(key) + 2, .)
        }
        if (key == "rcpu_structure" | key == "rcpu_projection" | key == "rcpu_subsets") {
            state = st_global("e(rcpu_route)") == "" ? "not_read" : "used"
        }
        else if (resident & key == "gpu_backend") {
            state = st_local("rgpu_backend_setting")
            if (state == "") state = "not_read"
        }
        else if (resident & key == "rgpu_project_once") {
            state = (st_numscalar("e(rgpu_project_once_used)") == 1 ? "used" : "consulted")
        }
        else if (resident & key == "rgpu_projection_cache") {
            state = (st_numscalar("e(rgpu_projection_enabled)") == 1 ? "used" : "consulted")
        }
        else if (any(superseded :== key)) state = "overridden"
        else {
            if (length(entry)) {
                found = selectindex(name_column :== direct[entry[1],2])
                if (length(found)) {
                if (values[found[1],6] == 1 & (state != "not_read" | (resident & key == "parallel_read") |
                        any(always :== key))) state = "used"
                else if (key == "reduced_pcg_joint_cuda" & values[found[1],8] == 2) state = "consulted"
                else if (values[found[1],6] < 0) state = "indeterminate/" + details[found[1]]
                else if (values[found[1],3] == 0) state = "ineligible/" + details[found[1]]
                else if (values[found[1],5] > 0) state = "declined/" + details[found[1]]
                }
            }
        }
        report = report + " " + key + "=" + state
    }
    st_local("xhdfe_opt_setting_outcomes", strtrim(report))
    st_local("xhdfe_opt_setting_rows", strtrim(mappings))
}
end

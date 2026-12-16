*! version 2.43.0 17dec2026
program define xhdfe, eclass
    version 16.0

    local settings_command = strlower(strtrim(`"`0'"'))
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
        foreach key in protocol role cpu cuda sms openmp compiler version {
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

    // A new estimation attempt owns a fresh e() lifecycle. Replay and
    // version queries above intentionally preserve their historical behavior.
    ereturn clear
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
        _xhdfe_optsettings `"`optsettings'"' "`runtime_query'"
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
    if ("`firststage_prefix'" == "" & (`explicit_rgpu' | `upload_active')) {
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
                }
            }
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
            }
        }
        local rc = _rc
        if (`rc') {
            ereturn clear
            foreach created of local xhdfe_created_vars {
                capture confirm variable `created', exact
                if (!_rc) drop `created'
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
    foreach field in data tuning pairs argline globals compat quiet eligible quiet_request nosample slope_source config_outcomes config_overrides {
        c_local xhdfe_opt_`field' `"`xhdfe_opt_`field''"'
    }
end

program define _xhdfe_plugin_buildinfo
    plugin call __xhdfe_plugin_dispatch, "task=buildinfo"
    foreach key in protocol role cpu cuda sms openmp compiler version {
        c_local xhdfe_buildinfo_`key' `"`xhdfe_buildinfo_`key''"'
    }
end

program define _xhdfe_package_version, rclass
    version 16.0
    return local package_version "2.43.0 17dec2026"
end

program define _xhdfe_estimate, eclass
    version 16.0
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
    local optline : subinstr local optline ",g(" ", group(", all
    local optline : subinstr local optline ", g(" ", group(", all
    local optline : subinstr local optline " g(" " group(", all
    local optline : subinstr local optline ",group_id(" ", group(", all
    local optline : subinstr local optline ", group_id(" ", group(", all
    local optline : subinstr local optline " group_id(" " group(", all
    local optline : subinstr local optline ",i(" ", individual(", all
    local optline : subinstr local optline ", i(" ", individual(", all
    local optline : subinstr local optline " i(" " individual(", all
    local optline : subinstr local optline ",ind(" ", individual(", all
    local optline : subinstr local optline ", ind(" ", individual(", all
    local optline : subinstr local optline " ind(" " individual(", all
    local optline : subinstr local optline ",individual_id(" ", individual(", all
    local optline : subinstr local optline ", individual_id(" ", individual(", all
    local optline : subinstr local optline " individual_id(" " individual(", all
    local optline : subinstr local optline ",ag(" ", aggregation(", all
    local optline : subinstr local optline ", ag(" ", aggregation(", all
    local optline : subinstr local optline " ag(" " aggregation(", all
    local optline : subinstr local optline ",a(" ", absorb(", all
    local optline : subinstr local optline ", a(" ", absorb(", all
    local optline : subinstr local optline " a(" " absorb(", all
    local optline : subinstr local optline ",ab(" ", absorb(", all
    local optline : subinstr local optline ", ab(" ", absorb(", all
    local optline : subinstr local optline " ab(" " absorb(", all
    local optline : subinstr local optline ",abs(" ", absorb(", all
    local optline : subinstr local optline ", abs(" ", absorb(", all
    local optline : subinstr local optline " abs(" " absorb(", all
    local optline : subinstr local optline ",cl(" ", cluster(", all
    local optline : subinstr local optline ", cl(" ", cluster(", all
    local optline : subinstr local optline " cl(" " cluster(", all
    local optline : subinstr local optline ",dof(" ", dofadjustments(", all
    local optline : subinstr local optline ", dof(" ", dofadjustments(", all
    local optline : subinstr local optline " dof(" " dofadjustments(", all
    local optline : subinstr local optline ",iter(" ", maxiter(", all
    local optline : subinstr local optline ", iter(" ", maxiter(", all
    local optline : subinstr local optline " iter(" " maxiter(", all
    local optline : subinstr local optline ",iterate(" ", maxiter(", all
    local optline : subinstr local optline ", iterate(" ", maxiter(", all
    local optline : subinstr local optline " iterate(" " maxiter(", all
    local optline : subinstr local optline ",iterations(" ", maxiter(", all
    local optline : subinstr local optline ", iterations(" ", maxiter(", all
    local optline : subinstr local optline " iterations(" " maxiter(", all
    local optline : subinstr local optline ",tech(" ", technique(", all
    local optline : subinstr local optline ", tech(" ", technique(", all
    local optline : subinstr local optline " tech(" " technique(", all
    local optline : subinstr local optline ",transf(" ", transform(", all
    local optline : subinstr local optline ", transf(" ", transform(", all
    local optline : subinstr local optline " transf(" " transform(", all
    local optline : subinstr local optline ",prec(" ", preconditioner(", all
    local optline : subinstr local optline ", prec(" ", preconditioner(", all
    local optline : subinstr local optline " prec(" " preconditioner(", all
    local optline : subinstr local optline ",par(" ", parallel(", all
    local optline : subinstr local optline ", par(" ", parallel(", all
    local optline : subinstr local optline " par(" " parallel(", all
    local optline : subinstr local optline ",v(" ", verbose(", all
    local optline : subinstr local optline ", v(" ", verbose(", all
    local optline : subinstr local optline " v(" " verbose(", all
    local optline : subinstr local optline ",l(" ", level(", all
    local optline : subinstr local optline ", l(" ", level(", all
    local optline : subinstr local optline " l(" " level(", all
    local optline : subinstr local optline ",res(" ", residuals(", all
    local optline : subinstr local optline ", res(" ", residuals(", all
    local optline : subinstr local optline " res(" " residuals(", all
    // Alias mobility*file() to mobfile() to avoid option-name ambiguity in Stata parsing.
    local optline : subinstr local optline ",mobilityprofilefile(" ", mobfile(", all
    local optline : subinstr local optline ", mobilityprofilefile(" ", mobfile(", all
    local optline : subinstr local optline " mobilityprofilefile(" " mobfile(", all
    local optline : subinstr local optline ",mobilityfile(" ", mobfile(", all
    local optline : subinstr local optline ", mobilityfile(" ", mobfile(", all
    local optline : subinstr local optline " mobilityfile(" " mobfile(", all
    // Alias absorptioncachemode() to abscachemode() to avoid option-name ambiguity in Stata parsing.
    local optline : subinstr local optline ",absorptioncachemode(" ", abscachemode(", all
    local optline : subinstr local optline ", absorptioncachemode(" ", abscachemode(", all
    local optline : subinstr local optline " absorptioncachemode(" " abscachemode(", all
    // Alias fescachemode() to fecachemode() to avoid option-name ambiguity in Stata parsing.
    local optline : subinstr local optline ",fescachemode(" ", fecachemode(", all
    local optline : subinstr local optline ", fescachemode(" ", fecachemode(", all
    local optline : subinstr local optline " fescachemode(" " fecachemode(", all
    // Alias festructurecache*file() to fescache() to avoid option-name ambiguity in Stata parsing.
    local optline : subinstr local optline ",festructurecachefile(" ", fescache(", all
    local optline : subinstr local optline ", festructurecachefile(" ", fescache(", all
    local optline : subinstr local optline " festructurecachefile(" " fescache(", all
    local optline : subinstr local optline ",festructurecache(" ", fescache(", all
    local optline : subinstr local optline ", festructurecache(" ", fescache(", all
    local optline : subinstr local optline " festructurecache(" " fescache(", all
    local optline : subinstr local optline ",festructurecachemode(" ", fecachemode(", all
    local optline : subinstr local optline ", festructurecachemode(" ", fecachemode(", all
    local optline : subinstr local optline " festructurecachemode(" " fecachemode(", all
    // fvwrapon() shares the fvwrap prefix; route it to a parser-safe internal name.
    local optline : subinstr local optline ",fvwrapon(" ", fvwon(", all
    local optline : subinstr local optline ", fvwrapon(" ", fvwon(", all
    local optline : subinstr local optline " fvwrapon(" " fvwon(", all
    // Alias long threading controls to short internal names; Stata's
    // syntax abbreviation parser can reject the documented full names here.
    local optline : subinstr local optline ",minparallelrows(" ", minparrows(", all
    local optline : subinstr local optline ", minparallelrows(" ", minparrows(", all
    local optline : subinstr local optline " minparallelrows(" " minparrows(", all
    local optline : subinstr local optline ",targetrowsperthread(" ", targetrpt(", all
    local optline : subinstr local optline ", targetrowsperthread(" ", targetrpt(", all
    local optline : subinstr local optline " targetrowsperthread(" " targetrpt(", all
    // Let Stata recognise its own abbreviations. Passthru preserves explicit
    // settings equal to a numerical default.
    local 0 : copy local optline
    capture syntax [, ABSORPTIONMethod(passthru) NUMThreads(passthru) ///
        DEFAULTThreads(passthru) MAXThreads(passthru) MINPARRows(passthru) TARGETRPT(passthru) ///
        CONVERGENCE(passthru) TOLERANCEMode(passthru) TOLerance(passthru) ///
        FETOLerance(passthru) MAXITer(passthru) FERECOVERYMethod(passthru) ///
        JACOBIRelaxation(passthru) SYMmetricsweep WEIGHTEDCPUROUTE(passthru) ///
        SLOPESOLVER(passthru) ABSORPTIONCache(passthru) ABSCACHEMode(passthru) ///
        FESTructurecache FESCache(passthru) FECACHEMODE(passthru) ///
        MOBilityprofile MOBfile(passthru) RESiduals(passthru) RESiduals2 *]
    local opt_source_rc = _rc
    local xhdfe_opt_argline
    if (!`opt_source_rc') {
        foreach opt in absorptionmethod numthreads defaultthreads maxthreads minparrows targetrpt ///
            convergence tolerancemode tolerance fetolerance maxiter ferecoverymethod ///
            jacobirelaxation symmetricsweep weightedcpuroute slopesolver ///
            absorptioncache abscachemode festructurecache fescache fecachemode ///
            mobilityprofile mobfile residuals residuals2 {
            if (`"``opt''"' != "") local xhdfe_opt_argline "`xhdfe_opt_argline' `opt'"
        }
    }
    local 0 `"`cmdprefix' `optline'"'

    syntax varlist(min=1 fv ts numeric) [if] [in] [aw fw pw iw], ///
        [ ///
        ABSorb(string asis) ///
        NOAbsorb ///
        VCE(string asis) ///
        CLuster(string asis) ///
        ROBust ///
        NOHeader ///
        NOTABle ///
        NOFOOTnote ///
        NOOMITTED ///
        NOEMPty ///
        NOCI ///
        NOPVALUES ///
        BASElevels ///
        ALLBASElevels ///
        CFORMAT(string asis) ///
        PFORMAT(string asis) ///
        SFORMAT(string asis) ///
        FVWrap(integer 0) ///
        FVWON(string asis) ///
        VSQUISH ///
        NOLSTRetch ///
        NOFVLABEL ///
        QUIETDISPLAY(string) ///
        OPTSETTINGS(string asis) ///
        NOConstant ///
        CONStant ///
        TOLerance(real 1e-8) ///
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
        VERBose(integer -1) ///
        TECHnique(string asis) ///
        ACCELeration(string asis) ///
        TRANSform(string asis) ///
        PREConditioner(string asis) ///
        PRUNE ///
        FASTRegress ///
        POOLsize(integer 0) ///
        COMPact ///
        VERSion(integer 0) ///
        NOWARN ///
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
        LEVEL(real 95) ///
        KEEPsingletons ///
        DOFAdjustments(string asis) ///
        SSC(string asis) ///
        STATStyle(string) ///
        GRoup(varname) ///
        INdividual(varname) ///
        I(varname) ///
        AGGregation(string) ///
        ENDOGenous(varlist numeric) ///
        INSTRuments(varlist numeric) ///
        FIRST FFIRST ///
        RESiduals(name) ///
        RESiduals2 ///
        GROUPVAR(name) ///
        SAVEFEs(string) ///
        ]

    local rt_payload
    local rt_bytes 0
    local rt_firststage
    if (!`inherit_globals' | `"`optsettings'$XHDFE_OPTSETTINGS"' != "") {
        _xhdfe_optsettings `"`optsettings'"' "`runtime_query'"
    }
    local xhdfe_runtime_payload : copy local rt_payload
    local runtime_bytes `rt_bytes'
    local __xhdfe_profile = ("`rt_profile_cpu'" != "" & substr("`rt_profile_cpu'", 1, 1) != "0")
    local grouping_profile = cond(`__xhdfe_profile', "profile", "")
    if (`__xhdfe_profile') {
        timer clear 99
        timer on 99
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
    // leaves the plugin's process value (the environment variable XHDFE_READY_RESIDENT_TEST, else off).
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
    // plugin's process value (the environment variable XHDFE_ORIGINAL_NORMAL_TILED, else off).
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
    // level() is read as a real number (default 95) and its text is handed
    // to the cilevel options of xhdfe_display and estat firststage, which
    // accept at most two decimals: hand over the shortest text of the number
    // typed (99.9, not the 99.90000000000001 that syntax can leave), so that
    // cilevel judges that number as Stata's estimation commands do.
    local level = strtrim(string(`level', "%15.0g"))

    // Validate formats before estimating or displaying any fit statistics.
    if ("`noabsorb'" != "" & "`absorb'" != "") {
        di as err "noabsorb and absorb() may not be combined"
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

    local compat_ignored
    if ("`timeit'" != "") local compat_ignored "`compat_ignored' timeit"
    if (`verbose' >= 0) local compat_ignored "`compat_ignored' verbose(`verbose')"
    if ("`technique'" != "") local compat_ignored `"`compat_ignored' technique(`technique')"'
    if ("`acceleration'" != "") local compat_ignored `"`compat_ignored' acceleration(`acceleration')"'
    if ("`transform'" != "") local compat_ignored `"`compat_ignored' transform(`transform')"'
    if ("`preconditioner'" != "") local compat_ignored `"`compat_ignored' preconditioner(`preconditioner')"'
    if ("`prune'" != "") local compat_ignored "`compat_ignored' prune"
    if ("`fastregress'" != "") local compat_ignored "`compat_ignored' fastregress"
    if (`poolsize' > 0) local compat_ignored "`compat_ignored' poolsize(`poolsize')"
    if ("`compact'" != "") local compat_ignored "`compat_ignored' compact"
    if (`version' > 0) local compat_ignored "`compat_ignored' version(`version')"
    if ("`parallel'" != "") local compat_ignored `"`compat_ignored' parallel(`parallel')"'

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
    local absorb_ordered
    local absorb_labels
    local absorb_aliases
    local absorb_kinds
    local absorb_slopevars
    local absorb_slopeintercepts
    local absorb_markvars
    local absorb_subopts
    local grouped_savefe_tokens
    local grouped_savefe_bundles
    local grouped_savefe_slopes
    local grouped_bundle_count 0
    local absorb_ts_terms
    local absorb_ts_vars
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
            // Bind parenthesized varlists before the ordinary token parser,
            // then expand reghdfe's fe##c.(x z) shorthand.  Only the first
            // expanded slope carries the absorbed intercept.
            local absorb_pending `"`absorb_vars'"'
            local absorb_expanded
            while (`"`absorb_pending'"' != "") {
                gettoken grouped_tok absorb_pending : absorb_pending, bind
                if (regexm(`"`grouped_tok'"', "^([^#= ]+)(##|#)c[.]\((.+)\)$")) {
                    local ++grouped_bundle_count
                    local grouped_carrier = regexs(1)
                    local grouped_operator = regexs(2)
                    local grouped_vars = regexs(3)
                    tsunab grouped_varlist : `grouped_vars'
                    local grouped_first 1
                    local grouped_slope 0
                    foreach grouped_var of local grouped_varlist {
                        local ++grouped_slope
                        local expanded_operator "#"
                        if (`grouped_first' & "`grouped_operator'" == "##") {
                            local expanded_operator "##"
                        }
                        local absorb_expanded `"`absorb_expanded' `grouped_carrier'`expanded_operator'c.`grouped_var'"'
                        local grouped_savefe_tokens `"`grouped_savefe_tokens' `grouped_carrier'`expanded_operator'c.`grouped_var'"'
                        local grouped_savefe_bundles "`grouped_savefe_bundles' `grouped_bundle_count'"
                        local grouped_savefe_slopes "`grouped_savefe_slopes' `grouped_slope'"
                        local grouped_first 0
                    }
                }
                else {
                    local absorb_expanded `"`absorb_expanded' `grouped_tok'"'
                }
            }
            local absorb_vars = strtrim(`"`absorb_expanded'"')
            foreach tok of local absorb_vars {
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

                // Auxiliary regressions inherit terms, never output aliases.
                // Preserve the original time-series text before materialisation.
                local firststage_absorb "`firststage_absorb' `body'"

                // In absorb(), g#c.z is a group-specific slope and g##c.z is
                // a joint group intercept plus group-specific slope.
                local include_slope_intercept 0
                if (strpos("`body'", "##") > 0) local include_slope_intercept 1
                local include_main 0
                local tok_clean : subinstr local body "##" "#", all
                if (strpos("`tok_clean'", "#") > 0) {
                    if (`include_main' & "`alias'" != "") {
                        di as err "absorb() aliases cannot be used with ##; alias each component separately"
                        exit 198
                    }
                    local parts
                    local part_labels
                    local part_is_cont
                    local rest "`tok_clean'"
                    while ("`rest'" != "") {
                        gettoken part rest : rest, parse("#")
                        if ("`part'" == "#") continue
                        local clean "`part'"
                        local is_cont 0
                        if (substr("`clean'", 1, 2) == "c.") {
                            local is_cont 1
                            local clean = substr("`clean'", 3, .)
                        }
                        else if (substr("`clean'", 1, 2) == "i.") {
                            local clean = substr("`clean'", 3, .)
                        }
                        else if (substr("`clean'", 1, 4) == "ibn.") {
                            local clean = substr("`clean'", 5, .)
                        }
                        else if (substr("`clean'", 1, 3) == "bn.") {
                            local clean = substr("`clean'", 4, .)
                        }
                        else if (regexm("`clean'", "^ib[0-9]+[.]")) {
                            local clean = regexr("`clean'", "^ib[0-9]+[.]", "")
                        }
                        else if (regexm("`clean'", "^b[0-9]+[.]")) {
                            local clean = regexr("`clean'", "^b[0-9]+[.]", "")
                        }
                        local part_label
                        if (`is_cont' & strpos("`clean'", ".")) {
                            tsunab clean_ts : `clean'
                            local part_label "`clean_ts'"
                            local ts_pos : list posof "`clean_ts'" in absorb_ts_terms
                            if (`ts_pos') {
                                local clean : word `ts_pos' of `absorb_ts_vars'
                            }
                            else {
                                quietly tsrevar `clean_ts'
                                local clean "`r(varlist)'"
                                local absorb_ts_terms "`absorb_ts_terms' `clean_ts'"
                                local absorb_ts_vars "`absorb_ts_vars' `clean'"
                            }
                        }
                        unab clean_list : `clean'
                        local clean_count : word count `clean_list'
                        if (`clean_count' != 1) {
                            di as err "absorb() interaction component `clean' is ambiguous"
                            exit 198
                        }
                        local clean : word 1 of `clean_list'
                        if ("`part_label'" == "") local part_label "`clean'"
                        local parts "`parts' `clean'"
                        local part_labels "`part_labels' `part_label'"
                        local part_is_cont "`part_is_cont' `is_cont'"
                    }
                    local nparts : word count `parts'
                    if (`nparts' < 2) {
                        di as err "absorb() interactions must have at least two components"
                        exit 198
                    }
                    local ncont 0
                    foreach is_cont of local part_is_cont {
                        local ncont = `ncont' + `is_cont'
                    }
                    if (`ncont' > 0 & `nparts' != 2) {
                        di as err "absorb() heterogeneous slope terms must have one categorical and one continuous component"
                        exit 198
                    }
                    local v1 : word 1 of `parts'
                    local v2 : word 2 of `parts'
                    local c1 : word 1 of `part_is_cont'
                    local c2 : word 2 of `part_is_cont'

                    if (`ncont' == 1) {
                        if (`c1') {
                            local slope_var "`v1'"
                            local slope_group "`v2'"
                            local slope_display : word 1 of `part_labels'
                        }
                        else {
                            local slope_group "`v1'"
                            local slope_var "`v2'"
                            local slope_display : word 2 of `part_labels'
                        }

                        local pos : list posof "`slope_group'" in absorb_markvars
                        if (`pos' == 0) local absorb_markvars "`absorb_markvars' `slope_group'"
                        local pos : list posof "`slope_var'" in absorb_markvars
                        if (`pos' == 0) local absorb_markvars "`absorb_markvars' `slope_var'"

                        local slope_token "`slope_group'#c.`slope_var'"
                        if (`include_slope_intercept') local slope_token "`slope_group'##c.`slope_var'"
                        local slope_label "`slope_group'#c.`slope_display'"
                        if (`include_slope_intercept') local slope_label "`slope_group'##c.`slope_display'"
                        if ("`alias'" != "") local slope_label "`alias'"
                        local pos : list posof "`slope_token'" in absorb_ordered
                        if (`pos' == 0) {
                            local absorb_ordered "`absorb_ordered' `slope_token'"
                            local absorb_labels "`absorb_labels' `slope_label'"
                            local alias_flag "."
                            if ("`alias'" != "") local alias_flag "`alias'"
                            local absorb_aliases "`absorb_aliases' `alias_flag'"
                            local absorb_kinds "`absorb_kinds' slope"
                            local absorb_slopevars "`absorb_slopevars' `slope_var'"
                            local absorb_slopeintercepts "`absorb_slopeintercepts' `include_slope_intercept'"
                        }
                        else if ("`alias'" != "") {
                            local existing_label : word `pos' of `absorb_labels'
                            if ("`existing_label'" != "`alias'") {
                                di as err "absorb() alias `alias' conflicts with existing alias `existing_label'"
                                exit 198
                            }
                        }
                        continue
                    }
                    else if (`ncont' > 1) {
                        di as err "absorb() heterogeneous slope terms must have one categorical and one continuous component"
                        exit 198
                    }

                    foreach component of local parts {
                        local pos : list posof "`component'" in absorb_markvars
                        if (`pos' == 0) local absorb_markvars "`absorb_markvars' `component'"
                        if (`include_main') {
                            local pos : list posof "`component'" in absorb_ordered
                            if (`pos' == 0) {
                                local absorb_ordered "`absorb_ordered' `component'"
                                local absorb_labels "`absorb_labels' `component'"
                                local absorb_aliases "`absorb_aliases' ."
                                local absorb_kinds "`absorb_kinds' cat"
                                local absorb_slopevars "`absorb_slopevars' ."
                                local absorb_slopeintercepts "`absorb_slopeintercepts' ."
                            }
                        }
                    }
                    local parts = strtrim("`parts'")
                    local inter_token : subinstr local parts " " "#", all
                    local inter_label "`inter_token'"
                    if ("`alias'" != "") local inter_label "`alias'"
                    local pos : list posof "`inter_token'" in absorb_ordered
                    if (`pos' == 0) {
                        local absorb_ordered "`absorb_ordered' `inter_token'"
                        local absorb_labels "`absorb_labels' `inter_label'"
                        local alias_flag "."
                        if ("`alias'" != "") local alias_flag "`alias'"
                        local absorb_aliases "`absorb_aliases' `alias_flag'"
                        local absorb_kinds "`absorb_kinds' cat"
                        local absorb_slopevars "`absorb_slopevars' ."
                        local absorb_slopeintercepts "`absorb_slopeintercepts' ."
                    }
                    else if ("`alias'" != "") {
                        local existing_label : word `pos' of `absorb_labels'
                        if ("`existing_label'" != "`alias'") {
                            di as err "absorb() alias `alias' conflicts with existing alias `existing_label'"
                            exit 198
                        }
                    }
                }
                else {
                    local clean "`body'"
                    if (substr("`clean'", 1, 2) == "c.") {
                        di as err "`unsupported_het_slopes_msg'"
                        exit 198
                    }
                    if (substr("`clean'", 1, 2) == "i.") {
                        local clean = substr("`clean'", 3, .)
                    }
                    else if (substr("`clean'", 1, 4) == "ibn.") {
                        local clean = substr("`clean'", 5, .)
                    }
                    else if (substr("`clean'", 1, 3) == "bn.") {
                        local clean = substr("`clean'", 4, .)
                    }
                    else if (regexm("`clean'", "^ib[0-9]+[.]")) {
                        local clean = regexr("`clean'", "^ib[0-9]+[.]", "")
                    }
                    else if (regexm("`clean'", "^b[0-9]+[.]")) {
                        local clean = regexr("`clean'", "^b[0-9]+[.]", "")
                    }
                    unab clean_list : `clean'
                    local clean_count : word count `clean_list'
                    if (`clean_count' != 1) {
                        di as err "absorb() variable `clean' is ambiguous"
                        exit 198
                    }
                    local clean : word 1 of `clean_list'
                    local label "`clean'"
                    if ("`alias'" != "") local label "`alias'"

                    local pos : list posof "`clean'" in absorb_ordered
                    if (`pos' == 0) {
                        local absorb_ordered "`absorb_ordered' `clean'"
                        local absorb_labels "`absorb_labels' `label'"
                        local alias_flag "."
                        if ("`alias'" != "") local alias_flag "`alias'"
                        local absorb_aliases "`absorb_aliases' `alias_flag'"
                        local absorb_kinds "`absorb_kinds' cat"
                        local absorb_slopevars "`absorb_slopevars' ."
                        local absorb_slopeintercepts "`absorb_slopeintercepts' ."
                    }
                    else if ("`alias'" != "") {
                        local existing_label : word `pos' of `absorb_labels'
                        if ("`existing_label'" != "`alias'") {
                            di as err "absorb() alias `alias' conflicts with existing alias `existing_label'"
                            exit 198
                        }
                    }
                    local pos : list posof "`clean'" in absorb_markvars
                    if (`pos' == 0) local absorb_markvars "`absorb_markvars' `clean'"
                }
            }
        }
        local absorb_subopts "`absorb_opts'"
    }
    if ("`absorb_subopts'" != "") {
        local absorb_subopts_clean : subinstr local absorb_subopts "," " " , all
        local absorb_subopts_clean = strtrim("`absorb_subopts_clean'")
        foreach tok of local absorb_subopts_clean {
            local tok_l = lower("`tok'")
            if (inlist("`tok_l'", "save", "savef", "savefe")) {
                local savefe_absorb 1
            }
            else {
                di as err "unsupported absorb() suboption: `tok'"
                exit 198
            }
        }
    }
    if (`savefe_absorb' & "`absorb_ordered'" == "") {
        di as err "absorb(..., savefe) requires at least one fixed effect variable"
        exit 198
    }

    if ("`absorb_ordered'" == "" & "`absorb_markvars'" != "") {
        local absorb_ordered "`absorb_markvars'"
        local absorb_aliases ""
        local absorb_kinds ""
        local absorb_slopevars ""
        local absorb_slopeintercepts ""
        foreach v of local absorb_ordered {
            local absorb_aliases "`absorb_aliases' ."
            local absorb_kinds "`absorb_kinds' cat"
            local absorb_slopevars "`absorb_slopevars' ."
            local absorb_slopeintercepts "`absorb_slopeintercepts' ."
        }
    }
    if ("`absorb_labels'" == "" & "`absorb_ordered'" != "") {
        local absorb_labels "`absorb_ordered'"
        if ("`absorb_aliases'" == "") {
            foreach v of local absorb_ordered {
                local absorb_aliases "`absorb_aliases' ."
            }
        }
        if ("`absorb_kinds'" == "") {
            foreach v of local absorb_ordered {
                local absorb_kinds "`absorb_kinds' cat"
                local absorb_slopevars "`absorb_slopevars' ."
                local absorb_slopeintercepts "`absorb_slopeintercepts' ."
            }
        }
    }

    // Fixed effects (absorb()) list; ensure individual() is last when present.
    if ("`individual'" != "") {
        if ("`group'" == "") {
            di as err "option individual() requires option group()"
            exit 198
        }
        local new_ordered ""
        local new_labels ""
        local new_aliases ""
        local new_kinds ""
        local new_slopevars ""
        local new_slopeintercepts ""
        local ind_label ""
        local ind_alias "."
        local ind_kind "cat"
        local ind_slopevar "."
        local ind_slopeintercept "."
        local idx = 0
        foreach entry of local absorb_ordered {
            local ++idx
            local label : word `idx' of `absorb_labels'
            local alias_name : word `idx' of `absorb_aliases'
            local kind : word `idx' of `absorb_kinds'
            local slopevar : word `idx' of `absorb_slopevars'
            local slopeintercept : word `idx' of `absorb_slopeintercepts'
            if ("`entry'" == "`individual'") {
                local ind_label "`label'"
                local ind_alias "`alias_name'"
                local ind_kind "`kind'"
                local ind_slopevar "`slopevar'"
                local ind_slopeintercept "`slopeintercept'"
                continue
            }
            local new_ordered "`new_ordered' `entry'"
            local new_labels "`new_labels' `label'"
            local new_aliases "`new_aliases' `alias_name'"
            local new_kinds "`new_kinds' `kind'"
            local new_slopevars "`new_slopevars' `slopevar'"
            local new_slopeintercepts "`new_slopeintercepts' `slopeintercept'"
        }
        local absorb_ordered "`new_ordered' `individual'"
        if ("`ind_label'" == "") local ind_label "`individual'"
        local absorb_labels "`new_labels' `ind_label'"
        local absorb_aliases "`new_aliases' `ind_alias'"
        local absorb_kinds "`new_kinds' `ind_kind'"
        local absorb_slopevars "`new_slopevars' `ind_slopevar'"
        local absorb_slopeintercepts "`new_slopeintercepts' `ind_slopeintercept'"
        local pos : list posof "`individual'" in absorb_markvars
        if (`pos' == 0) local absorb_markvars "`absorb_markvars' `individual'"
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
        if (inlist("`vce_key'", "robust", "hc1")) {
            local se_type "robust"
        }
        else if (inlist("`vce_key'", "ols", "unadjusted", "homoskedastic", "classical")) {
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
    if ("`cluster_raw'" != "") {
        local cluster_vars = strtrim("`cluster_raw'")
        foreach tok of local cluster_vars {
            local tok = strtrim("`tok'")
            if ("`tok'" == "") continue

            local include_main 0
            if (strpos("`tok'", "##") > 0) local include_main 1
            local tok_clean : subinstr local tok "##" "#", all
            if (strpos("`tok_clean'", "#") > 0) {
                local parts
                local rest "`tok_clean'"
                while ("`rest'" != "") {
                    gettoken part rest : rest, parse("#")
                    if ("`part'" == "#") continue
                    local clean "`part'"
                    if (substr("`clean'", 1, 2) == "c.") {
                        di as err "`unsupported_het_slopes_msg'"
                        exit 198
                    }
                    if (substr("`clean'", 1, 2) == "i.") {
                        local clean = substr("`clean'", 3, .)
                    }
                    else if (substr("`clean'", 1, 4) == "ibn.") {
                        local clean = substr("`clean'", 5, .)
                    }
                    else if (substr("`clean'", 1, 3) == "bn.") {
                        local clean = substr("`clean'", 4, .)
                    }
                    else if (regexm("`clean'", "^ib[0-9]+[.]")) {
                        local clean = regexr("`clean'", "^ib[0-9]+[.]", "")
                    }
                    else if (regexm("`clean'", "^b[0-9]+[.]")) {
                        local clean = regexr("`clean'", "^b[0-9]+[.]", "")
                    }
                    unab clean_list : `clean'
                    local clean_count : word count `clean_list'
                    if (`clean_count' != 1) {
                        di as err "cluster() interaction component `clean' is ambiguous"
                        exit 198
                    }
                    local clean : word 1 of `clean_list'
                    local parts "`parts' `clean'"
                }
                local nparts : word count `parts'
                if (`nparts' < 2) {
                    di as err "cluster() interactions must have at least two components"
                    exit 198
                }
                if (`include_main' & `nparts' > 2) {
                    di as err "cluster() ## interactions with more than two components are not supported; list the cluster dimensions explicitly"
                    exit 198
                }

                foreach component of local parts {
                    local pos : list posof "`component'" in cluster_markvars
                    if (`pos' == 0) local cluster_markvars "`cluster_markvars' `component'"
                    if (`include_main') {
                        local pos : list posof "`component'" in cluster_ordered
                        if (`pos' == 0) {
                            local cluster_ordered "`cluster_ordered' `component'"
                            local cluster_display "`cluster_display' `component'"
                        }
                    }
                }

                local parts = strtrim("`parts'")
                local inter_token : subinstr local parts " " "#", all
                local pos : list posof "`inter_token'" in cluster_ordered
                if (`pos' == 0) {
                    local cluster_ordered "`cluster_ordered' `inter_token'"
                    local cluster_display "`cluster_display' `inter_token'"
                }
            }
            else {
                local clean "`tok'"
                if (substr("`clean'", 1, 2) == "c.") {
                    di as err "`unsupported_het_slopes_msg'"
                    exit 198
                }
                if (substr("`clean'", 1, 2) == "i.") {
                    local clean = substr("`clean'", 3, .)
                }
                else if (substr("`clean'", 1, 4) == "ibn.") {
                    local clean = substr("`clean'", 5, .)
                }
                else if (substr("`clean'", 1, 3) == "bn.") {
                    local clean = substr("`clean'", 4, .)
                }
                else if (regexm("`clean'", "^ib[0-9]+[.]")) {
                    local clean = regexr("`clean'", "^ib[0-9]+[.]", "")
                }
                else if (regexm("`clean'", "^b[0-9]+[.]")) {
                    local clean = regexr("`clean'", "^b[0-9]+[.]", "")
                }
                unab clean_list : `clean'
                local clean_count : word count `clean_list'
                if (`clean_count' != 1) {
                    di as err "cluster() variable `clean' is ambiguous"
                    exit 198
                }
                local clean : word 1 of `clean_list'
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
    if ("`cluster_ordered'" == "" & "`cluster_markvars'" != "") {
        local cluster_ordered "`cluster_markvars'"
    }
    if ("`cluster_display'" == "" & "`cluster_ordered'" != "") {
        local cluster_display "`cluster_ordered'"
    }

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

    // Sample restriction and missing values.
    marksample touse, strok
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
    markout `touse' `markvars', strok
    if ("`weight'" == "iweight") {
        quietly count if `touse' & `wvar' < 0
        if (r(N) > 0) {
            di as err "negative importance weights are not supported"
            exit 198
        }
    }
    if (`has_weight') {
        quietly replace `touse' = 0 if `wvar' <= 0 | missing(`wvar')
    }
    tempname iw_sum_full
    scalar `iw_sum_full' = .
    if ("`weight'" == "iweight" & "`se_type'" == "unadjusted") {
        quietly summarize `wvar' if `touse', meanonly
        scalar `iw_sum_full' = r(sum)
    }
    if (`__xhdfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=sample_marking ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }

    // Build interaction fixed effects after the estimation sample is defined.
    local absorb_display ""
    local absorb_list ""
    if ("`absorb_ordered'" != "") {
        local idx = 0
        foreach entry of local absorb_ordered {
            local ++idx
            local label : word `idx' of `absorb_labels'
            if ("`label'" == "") local label "`entry'"
            local alias_name : word `idx' of `absorb_aliases'
            if ("`alias_name'" == ".") local alias_name ""
            local kind : word `idx' of `absorb_kinds'
            local slopevar : word `idx' of `absorb_slopevars'
            if ("`kind'" == "slope") {
                local pair "`entry'"
                local pair_clean : subinstr local pair "##" "#", all
                gettoken v1 rest : pair_clean, parse("#")
                gettoken hash v2 : rest, parse("#")
                if (substr("`v2'", 1, 2) == "c.") local v2 = substr("`v2'", 3, .)
                if ("`v1'" == "" | "`v2'" == "" | "`slopevar'" == "") {
                    di as err "internal error: invalid heterogeneous slope absorb term"
                    exit 198
                }
                local absorb_list "`absorb_list' `v1'"
                local absorb_display "`absorb_display' `label'"
            }
            else if (strpos("`entry'", "#") > 0) {
                local components : subinstr local entry "#" " ", all
                if ("`alias_name'" != "") confirm new variable `alias_name'
                tempvar feint
                local has_string 0
                foreach component of local components {
                    local component_type : type `component'
                    if (substr("`component_type'", 1, 3) == "str") local has_string 1
                }
                if (`has_string') _xhdfe_string_group `feint' `touse' `components', `grouping_profile'
                else quietly egen long `feint' = group(`components') if `touse'
                local absorb_list "`absorb_list' `feint'"
                local absorb_display "`absorb_display' `label'"
            }
            else {
                if ("`alias_name'" != "" & "`alias_name'" != "`entry'") confirm new variable `alias_name'
                local absorb_list "`absorb_list' `entry'"
                local absorb_display "`absorb_display' `label'"
            }
        }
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
    local slope_intercepts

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
            if ("`kind'" == "slope") {
                local slopevar : word `fe_idx' of `absorb_slopevars'
                local slopeintercept : word `fe_idx' of `absorb_slopeintercepts'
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
    if ("`individual'" != "") {
        local has_individual 1
        if (`individual_fe_pos' == 0) {
            di as err "internal error: individual() must be present in absorb() list"
            exit 198
        }
    }
    if (`group_mode' & `nslope' > 0) {
        di as err "group()/individual() mode does not support heterogeneous slopes"
        exit 198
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
    // Each output name enters xhdfe_created_vars (see xhdfe) once it is known to be
    // new, or an output of xhdfe, and before it is created or emptied: a failure from
    // there on, a Break included, drops it; a listed name never created is skipped.
    local xhdfe_created
    // The variables behind the time-series terms of absorb() (L.x, ...) are inputs too:
    // their temporaries stand in the lists above, so their base names join the texts
    // that protect _reghdfe_resid and __hdfe#__ below.
    local absorb_ts_bases
    if ("`absorb_ts_terms'" != "") {
        quietly tsrevar `absorb_ts_terms', list
        local absorb_ts_bases "`r(varlist)'"
    }
    if ("`residuals2'" != "") {
        // reghdfe's convention: an earlier _reghdfe_resid is destroyed when the command
        // starts, by its exact name (never an abbreviation of another variable), and the
        // command is refused first when the model uses that variable.
        if (regexm("`varlist' `markvars' `absorb_list' `slope_absorb_vars' `absorb_ts_bases'", ///
            "(^|[^a-zA-Z0-9_])_reghdfe_resid([^a-zA-Z0-9_]|$)")) {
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
    if (`group_mode' & `has_individual' & (`savefe_absorb' | "`savefes'" != "" | `savefe_alias')) {
        di as err "savefe/savefes are not supported when both group() and individual() are specified"
        exit 198
    }
    if (`savefe_absorb') {
        local store_fes 1
        local retain_fes 1
        local fe_inputvars "`varlist' `markvars' `absorb_list' `slope_absorb_vars' `absorb_ts_bases'"
        local k 0
        local savefe_block 0
        foreach fe of local fe_orig {
            local ++k
            local kind : word `k' of `absorb_kinds'
            local slopevar : word `k' of `absorb_slopevars'
            local slopeintercept : word `k' of `absorb_slopeintercepts'
            local fe_slope_label "`fe'"
            if ("`kind'" == "slope") {
                local fe_group_label "`fe'"
                local fe_group_label : subinstr local fe_group_label "##c.`slopevar'" "", all
                local fe_group_label : subinstr local fe_group_label "#c.`slopevar'" "", all
                local fe_slope_label "`fe_group_label'#c.`slopevar'"
            }
            local bundle_pos : list posof "`fe'" in grouped_savefe_tokens
            local slope_number 1
            if (`bundle_pos') {
                local bundle : word `bundle_pos' of `grouped_savefe_bundles'
                local slope_number : word `bundle_pos' of `grouped_savefe_slopes'
                if ("`savefe_bundle_`bundle''" == "") {
                    local ++savefe_block
                    local savefe_bundle_`bundle' `savefe_block'
                }
                local output_block `savefe_bundle_`bundle''
            }
            else {
                local ++savefe_block
                local output_block `savefe_block'
            }
            local vname "__hdfe`output_block'__"
            // The helper checks the name (new, or an xhdfe output) before it creates or
            // empties it; listing it right after, without a Break in between, keeps the
            // order above.
            if ("`kind'" == "slope" & "`slopeintercept'" == "0") {
                local slope_vname "`vname'Slope`slope_number'"
                nobreak {
                    _xhdfe_auto_fe_variable `slope_vname' "`fe_inputvars'"
                    local xhdfe_created `xhdfe_created' `slope_vname'
                    c_local xhdfe_created_vars `xhdfe_created'
                }
                label variable `slope_vname' "[FE] 1.`fe_slope_label'"
                local fe_out_vars "`fe_out_vars' `slope_vname'"
            }
            else {
                nobreak {
                    _xhdfe_auto_fe_variable `vname' "`fe_inputvars'"
                    local xhdfe_created `xhdfe_created' `vname'
                    c_local xhdfe_created_vars `xhdfe_created'
                }
                label variable `vname' "[FE] 1.`fe'"
                local fe_out_vars "`fe_out_vars' `vname'"
                if ("`kind'" == "slope" & "`slopeintercept'" == "1") {
                    local slope_vname "`vname'Slope`slope_number'"
                    nobreak {
                        _xhdfe_auto_fe_variable `slope_vname' "`fe_inputvars'"
                        local xhdfe_created `xhdfe_created' `slope_vname'
                        c_local xhdfe_created_vars `xhdfe_created'
                    }
                    label variable `slope_vname' "[FE] 1.`fe_slope_label'"
                    local fe_out_vars "`fe_out_vars' `slope_vname'"
                }
            }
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
            local slopevar : word `k' of `absorb_slopevars'
            local slopeintercept : word `k' of `absorb_slopeintercepts'
            local fe_slope_label "`fe'"
            if ("`kind'" == "slope") {
                local fe_group_label "`fe'"
                local fe_group_label : subinstr local fe_group_label "##c.`slopevar'" "", all
                local fe_group_label : subinstr local fe_group_label "#c.`slopevar'" "", all
                local fe_slope_label "`fe_group_label'#c.`slopevar'"
            }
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
    else if (`savefe_alias') {
        local store_fes 1
        local retain_fes 1
        local k 0
        foreach entry of local absorb_ordered {
            local ++k
            local kind : word `k' of `absorb_kinds'
            local slopevar : word `k' of `absorb_slopevars'
            local slopeintercept : word `k' of `absorb_slopeintercepts'
            local entry_slope_label "`entry'"
            if ("`kind'" == "slope") {
                local entry_group_label "`entry'"
                local entry_group_label : subinstr local entry_group_label "##c.`slopevar'" "", all
                local entry_group_label : subinstr local entry_group_label "#c.`slopevar'" "", all
                local entry_slope_label "`entry_group_label'#c.`slopevar'"
            }
            local alias_name : word `k' of `fe_alias_out'
            if ("`alias_name'" == ".") local alias_name ""
            local is_named = ("`alias_name'" != "")
            local vname "`alias_name'"
            if (!`is_named') {
                // Unnamed terms still need a receiving column (the plugin
                // writes one column per absorb dimension), but only the named
                // ones are kept: use a tempvar so nothing leaks into the
                // dataset and a re-run cannot collide (reghdfe semantics).
                tempvar fe_unnamed_`k'
                local vname "`fe_unnamed_`k''"
            }
            if ("`kind'" == "slope" & `is_named' & strlen("`vname'") > 26) {
                di as err "absorb() alias `vname' is too long to save heterogeneous slope variables"
                exit 198
            }
            if ("`kind'" == "slope" & "`slopeintercept'" == "0") {
                local slope_vname "`vname'Slope1"
                if (!`is_named') {
                    tempvar fes_unnamed_`k'
                    local slope_vname "`fes_unnamed_`k''"
                }
                confirm new variable `slope_vname'
                if (`is_named') {
                    local xhdfe_created `xhdfe_created' `slope_vname'
                    c_local xhdfe_created_vars `xhdfe_created'
                }
                gen double `slope_vname' = .
                label variable `slope_vname' "[FE] 1.`entry_slope_label'"
                local fe_out_vars "`fe_out_vars' `slope_vname'"
            }
            else {
                confirm new variable `vname'
                if (`is_named') {
                    local xhdfe_created `xhdfe_created' `vname'
                    c_local xhdfe_created_vars `xhdfe_created'
                }
                gen double `vname' = .
                label variable `vname' "[FE] 1.`entry'"
                local fe_out_vars "`fe_out_vars' `vname'"
                if ("`kind'" == "slope" & "`slopeintercept'" == "1") {
                    local slope_vname "`vname'Slope1"
                    if (!`is_named') {
                        tempvar fes_unnamed_`k'
                        local slope_vname "`fes_unnamed_`k''"
                    }
                    confirm new variable `slope_vname'
                    if (`is_named') {
                        local xhdfe_created `xhdfe_created' `slope_vname'
                        c_local xhdfe_created_vars `xhdfe_created'
                    }
                    gen double `slope_vname' = .
                    label variable `slope_vname' "[FE] 1.`entry_slope_label'"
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
    local fit_intercept 1
    if ("`noconstant'" != "") {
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

    // SSC (fixest-style) small-sample adjustments
    local ssc_k_adj ""
    local ssc_k_fixef ""
    local ssc_k_exact ""
    local ssc_g_adj ""
    local ssc_g_df ""
    local ssc_t_df ""
    if ("`ssc'" != "") {
        local ssc_clean : subinstr local ssc "," " " , all
        local ssc_clean : subinstr local ssc_clean "(" " " , all
        local ssc_clean : subinstr local ssc_clean ")" " " , all
        local ssc_clean = strtrim("`ssc_clean'")
        foreach tok of local ssc_clean {
            if ("`tok'" == "") continue
            gettoken key val : tok, parse("=")
            local key = lower(strtrim("`key'"))
            local val : subinstr local val "=" "", all
            local val = lower(strtrim("`val'"))
            if (inlist("`val'", "true", "t", "yes", "y")) local val "1"
            if (inlist("`val'", "false", "f", "no", "n")) local val "0"

            if (inlist("`key'", "k.adj", "kadj")) {
                if ("`val'" == "") local val "1"
                local ssc_k_adj "`val'"
                continue
            }
            if (inlist("`key'", "k.fixef", "kfixef")) {
                local ssc_k_fixef "`val'"
                continue
            }
            if (inlist("`key'", "k.exact", "kexact")) {
                if ("`val'" == "") local val "1"
                local ssc_k_exact "`val'"
                continue
            }
            if (inlist("`key'", "g.adj", "gadj")) {
                if ("`val'" == "") local val "1"
                local ssc_g_adj "`val'"
                continue
            }
            if (inlist("`key'", "g.df", "gdf")) {
                local ssc_g_df "`val'"
                continue
            }
            if (inlist("`key'", "t.df", "tdf")) {
                local ssc_t_df "`val'"
                continue
            }
        }
    }

    if ("`ssc_k_fixef'" == "") {
        if ("`statstyle'" == "legacy") {
            local ssc_k_fixef "nonnested"
        }
        else {
            local ssc_k_fixef "full"
        }
    }

    // Expand factor variables (including interactions) into concrete regressors for the plugin,
    // while preserving Stata-style coefficient names (e.g., 1.var, 2.var, 1.var#c.z).
    local indepvars "`indepvars_raw'"
    local plugin_indepvars
    local coef_indepvars
    local omit_priority_list
    local fv_stub "__xhdfe_"
    local fv_created 0
    local fv_created_vars
    local fv_terms
    if ("`indepvars'" != "") {
        local has_fv = (strpos("`indepvars'", ".") > 0) | (strpos("`indepvars'", "#") > 0)
        local raw_x "`indepvars'"
        if (`has_fv') {
            quietly fvexpand `indepvars' if `touse'
            local fv_terms "`r(varlist)'"
            unab fv_before : _all
            quietly fvrevar `indepvars' if `touse', stub(`fv_stub')
            local raw_x "`r(varlist)'"
            unab fv_after : _all
            local fv_created_vars : list fv_after - fv_before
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
            if (regexm("`term'", "(^|#)[^#.]*o\.")) continue
            if (strpos("`term'", "#") == 0 & regexm("`term'", "^[0-9]+b\.")) continue
            if (strpos("`term'", "#") > 0) {
                local fv_parts : subinstr local term "#" " ", all
                local all_base 1
                foreach part of local fv_parts {
                    if (!regexm("`part'", "^[0-9]+b\.")) local all_base 0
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
            if (regexm("`term'", "^[0-9]+\.")) local priority 1
            local plugin_indepvars "`plugin_indepvars' `v'"
            local coef_indepvars "`coef_indepvars' `term'"
            local omit_priority_list "`omit_priority_list' `priority'"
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

    // Build the plugin varlist in the exact order expected by the plugin.
    local plugin_varlist "`responsevar' `plugin_indepvars' `fe_ids' `slope_absorb_vars' `clust_ids'"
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
                    local cname : word `j' of `cluster_display'
                    if ("`name'" == "") local name "`cname'"
                    else local name "`name'#`cname'"
                }
            }
            local rownames "`rownames' `name'"
        }
        matrix rownames `cluster_diag' = `rownames'
        local cluster_diag_mat "`cluster_diag'"
    }

    tempname sHasCons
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

    // Assemble plugin args as a single packed token to avoid `plugin call` argument limits.
    local cfg "cfg=b=`b';V=`V';p=`p';nfe=`nfe';nslope=`nslope';nclust=`nclust';ninst=`ninst';"
    local cfg "`cfg'm_optimisation=xhdfe_opt_data;m_optimisation_tuning=xhdfe_opt_tuning;m_optimisation_pairs=xhdfe_opt_pairs;"
    local cfg "`cfg'm_runtime_outcomes=xhdfe_opt_config_outcomes;"
    local cfg "`cfg'runtime_config=1;runtime_environment=0;runtime_bytes=`runtime_bytes';"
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
    }
    if ("`dofadjustments'" != "") {
        local dofadjustments_clean : subinstr local dofadjustments " " "," , all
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

    // Bind the plugin to the same directory as the active xhdfe.ado so we do not
    // silently pick up a stale CPU-only plugin from another adopath entry.
    quietly findfile xhdfe.ado
    local plugin_path "`r(fn)'"
    local plugin_path : subinstr local plugin_path "xhdfe.ado" "xhdfe.plugin", all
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
    local joint_cuda_setting = ("`rt_reduced_pcg_joint_cuda'" != "")
    if (!`plugin_bind_rc' | `"$XHDFE_SETTINGS_PLUGIN_INTERNAL"' != `"`plugin_path'"' | ///
        (`joint_cuda_setting' & "$XHDFE_OPT_DIAG_SCHEMA_INTERNAL" == "")) {
        local xhdfe_buildinfo_optsettings
        local xhdfe_buildinfo_joint_cuda
        local xhdfe_buildinfo_opt_schema
        capture plugin call `plugin_prog', "task=buildinfo"
        if (_rc | "`xhdfe_buildinfo_optsettings'" != "1") {
            if (`fv_created') capture drop `fv_created_vars'
            di as err "xhdfe: load the plugin that supports this ado's optsettings() protocol"
            exit 498
        }
        global XHDFE_SETTINGS_PLUGIN_INTERNAL `"`plugin_path'"'
        global XHDFE_OPT_DIAG_SCHEMA_INTERNAL = cond("`xhdfe_buildinfo_opt_schema'" == "3", 3, ///
            cond("`xhdfe_buildinfo_joint_cuda'" == "2", 2, 1))
    }
    if (inlist("$XHDFE_OPT_DIAG_SCHEMA_INTERNAL", "2", "3")) {
        local cfg "`cfg'opt_diagnostics_schema=$XHDFE_OPT_DIAG_SCHEMA_INTERNAL;"
    }
    else if (`joint_cuda_setting') {
        if (`fv_created') capture drop `fv_created_vars'
        di as err "xhdfe: reduced_pcg_joint_cuda requires a matching plugin"
        exit 498
    }
    // An older plugin would ignore the request without a word. A session keeps
    // the plugin it loaded first, even after the file is replaced and discard.
    if ("`reduced_pcg_runs_request'`rt_reduced_pcg_runs'" != "" & "$XHDFE_OPT_DIAG_SCHEMA_INTERNAL" != "3") {
        if (`fv_created') capture drop `fv_created_vars'
        di as err "xhdfe: reducedpcgruns() requires a matching plugin; restart Stata if the package was updated in this session"
        exit 498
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
    capture noisily plugin call `plugin_prog' `plugin_varlist' if `touse', "`cfg'"
    local rc = _rc
    if (`__xhdfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=plugin_call ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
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
        if (`fv_created') {
            capture drop `fv_created_vars'
        }
        exit `rc'
    }

    if ("`xhdfe_runtime_schema'" != "1") {
        if (`fv_created') capture drop `fv_created_vars'
        di as err "xhdfe: this plugin does not support the installed optsettings() protocol"
        exit 498
    }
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
    else if (scalar(`sThrLimitCode') == 6) local thread_limit_reason "auto_team_coordination"

    // When the user explicitly requests a GPU backend, do not accept CPU
    // fallback results. GPU failures and non-convergence must be surfaced as
    // errors with diagnostics. Codes 7 and 9 explicitly report a CPU route
    // returned by the solver under its own acceptance rules.
    local reject_cpu_gpu = ("`gpu_backend'" != "" & "`gpu_backend'" != "cpu" & scalar(`sGpuUsed') < 0.5 ///
        & !inlist(`gpu_status_code', 7, 9))
    if (`reject_cpu_gpu') {
        if (`fv_created') {
            capture drop `fv_created_vars'
        }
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
        if (`fv_created') {
            capture drop `fv_created_vars'
        }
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
        if (`fv_created') {
            capture drop `fv_created_vars'
        }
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
            local slopevar : word `dof_i' of `absorb_slopevars'
            local slopeintercept : word `dof_i' of `absorb_slopeintercepts'

            if ("`kind'" == "slope") {
                local group_label "`entry'"
                local group_label : subinstr local group_label "##c.`slopevar'" "", all
                local group_label : subinstr local group_label "#c.`slopevar'" "", all
                local slope_label "`group_label'#c.`slopevar'"
                if (strpos("`label'", "#")) local slope_label : subinstr local label "##" "#", all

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

    // Sum of weights on the estimation sample.
    tempname sumweights
    scalar `sumweights' = .
    if (`has_weight') {
        quietly summarize `wvar' if `esample', meanonly
        scalar `sumweights' = r(sum)
    }
    else {
        scalar `sumweights' = scalar(`sN')
    }

    // The shared C++ core applies the iweight statistics convention.
    tempname iw_N
    scalar `iw_N' = .
    if ("`weight'" == "iweight" & "`se_type'" == "unadjusted") {
        scalar `iw_N' = scalar(`sN')
    }

    // Force-omit regressors that are main effects of absorbed FE variables (reghdfe-style).
    local forced_omit 0
    if (`k' > 0 & "`absorb_markvars'" != "") {
        local cn : colnames `b'
        local kk = colsof(`b')
        forvalues j = 1/`kk' {
            local name : word `j' of `cn'
            if ("`name'" == "_cons") continue
            if (strpos("`name'", "#") > 0) continue
            if (substr("`name'", 1, 2) == "o.") continue
            local base "`name'"
            if (regexm("`name'", "^[0-9]+[^.]*\.(.+)$")) {
                local base = regexs(1)
            }
            local pos : list posof "`base'" in absorb_markvars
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
    if ((`forced_omit' | `nendog' > 0) & `fit_intercept') {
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
    if (`fit_intercept' & !`model_has_cons' & `nendog' == 0 & `p' > 0) {
        matrix `b' = `b'[1, 1..`p']
        matrix `V' = `V'[1..`p', 1..`p']
        matrix `omit_reason' = `omit_reason'[1..`p', 1]
        local k = `p'
        local report_cons 0
    }

    // reghdfe/Stata parity for factor variables: re-insert base and omitted
    // levels as structural-zero columns with canonical stripe names, so e(b)
    // carries e.g. "1b.cat" (base) and "2.cat" keeps its real coefficient
    // instead of being re-marked as the base level by ereturn post.
    if (`fv_created') {
        quietly fvexpand `indepvars_raw' if `esample'
        local canon_terms "`r(varlist)'"
        mata: _xhdfe_expand_fv_base("`b'", "`V'", "`omit_reason'", "`canon_terms'")
    }

    if (`fv_created') {
        capture drop `fv_created_vars'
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
    ereturn local cmdline "`cmdline'"
    ereturn local title "HDFE Linear regression"
    ereturn local depvar "`depvar'"
    ereturn local indepvars "`coef_indepvars'"
    ereturn local absorb "`absorb_display'"
    // Canonical absorbed-variable names (reghdfe-compatible): underlying variables, not aliases.
    ereturn local absvars "`absorb_ordered'"
    ereturn local extended_absvars "`absorb_ordered'"
    // Keep alias/display labels available for UI/reporting.
    ereturn local absorb_labels "`absorb_display'"
    if (`nfe' > 0) {
        local title2 "Absorbing `nfe' HDFE group"
        if (`nfe' != 1) local title2 "Absorbing `nfe' HDFE groups"
        ereturn local title2 "`title2'"
    }
    local dofmethod "pairwise clusters continuous"
    if ("`dofadjustments'" != "") {
        local dof_requested = lower(strtrim("`dofadjustments'"))
        local dof_requested : subinstr local dof_requested "," " ", all
        local dof_requested : list retokenize dof_requested
        local dof_all 0
        local dof_none 0
        local dof_firstpair 0
        local dof_pairwise 0
        local dof_clusters 0
        local dof_continuous 0
        foreach tok of local dof_requested {
            if ("`tok'" == "all") local dof_all 1
            else if ("`tok'" == "none") local dof_none 1
            else if (inlist("`tok'", "first", "firstpair")) local dof_firstpair 1
            else if (inlist("`tok'", "pair", "pairwise")) local dof_pairwise 1
            else if (inlist("`tok'", "cluster", "clusters")) local dof_clusters 1
            else if (inlist("`tok'", "cont", "continuous")) local dof_continuous 1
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
    if ("`individual'" != "") {
        ereturn local individual "`individual'"
        ereturn local aggregation "`aggregation'"
    }
    if ("`cluster_list'" != "") {
        ereturn local clustvar "`cluster_display'"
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
            ereturn local vcetype "Driscoll-Kraay"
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
        ereturn scalar N_full = floor(scalar(`iw_sum_full'))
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
    local n_hdfe_report = `nfe'
    if (`nfe' == 0 & `have_dof_table') local n_hdfe_report 1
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
    ereturn scalar tss_within = scalar(`sTssw')
    ereturn scalar saturated = scalar(`sSat')
    ereturn local saturation_basis "`xhdfe_saturation_basis'"
    if (`nfe' == 0) {
        ereturn scalar r2_within = e(r2)
        ereturn scalar tss_within = e(tss)
    }
    ereturn scalar rmse = sqrt(e(sigma2))
    ereturn scalar iterations = scalar(`sIter')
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

    // Optional t df override (fixest-style).
    if ("`ssc_t_df'" == "min" & !missing(e(N_clust))) {
        ereturn scalar df_r = e(N_clust) - 1
    }
    else if ("`ssc_t_df'" == "conventional" & !missing(e(df_r_unadj))) {
        ereturn scalar df_r = e(df_r_unadj)
    }
    else if ("`cluster_list'" != "" & "`statstyle'" == "reghdfe" & !missing(e(N_clust)) & e(N_clust) > 0) {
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
    ereturn scalar rank = cond(!missing(e(tss)) & e(tss) == 0, 0, `df_m_eff')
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
    if (!missing(`used_df_r') & `used_df_r' > 0 & !missing(e(tss)) & e(tss) > 0) {
        ereturn scalar r2_a = 1 - (e(rss)/`used_df_r') / ( e(tss) / (e(N)-`model_has_cons') )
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
             !missing(e(rss)) & !missing(e(tss)) & e(tss) > 0 & ///
             e(rss) <= 1e-8 * e(tss)) {
        // Preserve legacy and group/individual saturated-fit display conventions.
        ereturn scalar r2_a = 1
        if (!missing(e(tss_within)) & e(tss_within) > 0) {
            ereturn scalar r2_a_within = 1
        }
    }

    if ("`compat_ignored'" != "" & "`nowarn'" == "") {
        local compat_ignored : list retokenize compat_ignored
        di as txt "(note: ignored reghdfe-compat options: `compat_ignored')"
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
        baselevels allbaselevels vsquish nolstretch nofvlabel {
        if ("``opt''" != "") local display_opts "`display_opts' `opt'"
    }
    if ("`cformat'" != "") local display_opts `"`display_opts' cformat(`cformat')"'
    if ("`pformat'" != "") local display_opts `"`display_opts' pformat(`pformat')"'
    if ("`sformat'" != "") local display_opts `"`display_opts' sformat(`sformat')"'
    if (`fvwrap' > 0) local display_opts "`display_opts' fvwrap(`fvwrap')"
    if ("`quietdisplay'" == "off") local display_opts "`display_opts' quietdisplay(off)"
    // ereturn display in supported Stata versions accepts fvwrap() but not
    // fvwrapon(); parse fvwrapon() for compatibility and leave display stable.

    if (`nendog' > 0) {
        // Retain original variable names and estimation settings for on-demand
        // first stages. Do not carry generated FE IDs, savefe/residual targets,
        // or disk-cache paths into the auxiliary regressions.
        local exogenous : list indepvars_raw - endogenous
        local excluded : list instruments - exogenous
        local excluded : list uniq excluded
        ereturn local endogenous "`endogenous'"
        ereturn local exogenous "`exogenous'"
        ereturn local instruments "`excluded'"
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
        ereturn local firststage_options `"`fsopts'"'
        if (`"`rt_firststage'"' == "") local rt_firststage "snapshot(stata)"
        ereturn local opt_firststage_settings `"`rt_firststage'"'
        if ("`first'`ffirst'" != "") {
            // ereturn post consumes esample when it installs e(sample).
            // With nosample the final plugin sample is still a local variable.
            local fs_sampleopt
            if ("`nosample'" != "") local fs_sampleopt "sample(`esample')"
            xhdfe_estat firststage, `fs_sampleopt' `first' level(`level')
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
        local xhdfe_opt_compat : copy local compat_ignored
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

program define _xhdfe_auto_fe_variable
    version 16
    args target inputs
    capture confirm new variable `target'
    if (_rc) {
        // Reuse only output owned by xhdfe, never a source regressor or a
        // user-created variable occupying the reserved output name.
        if (regexm("`inputs'", "(^|[^a-zA-Z0-9_])`target'([^a-zA-Z0-9_]|$)")) {
            di as err "savefe output `target' is also an input variable"
            exit 198
        }
        local owner : char `target'[xhdfe_auto_fe]
        local type : type `target'
        if ("`owner'" != "1" | "`type'" != "double") {
            di as err "variable `target' already defined and is not an xhdfe automatic FE output"
            exit 110
        }
        quietly replace `target' = .
    }
    else {
        quietly gen double `target' = .
    }
    char `target'[xhdfe_auto_fe] "1"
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

program define xhdfe_display, rclass
    version 16.0
    local optline `"`0'"'
    local optline : subinstr local optline ",fvwrapon(" ", fvwon(", all
    local optline : subinstr local optline ", fvwrapon(" ", fvwon(", all
    local optline : subinstr local optline " fvwrapon(" " fvwon(", all
    local 0 `"`optline'"'
    syntax [, Level(cilevel) NOHeader NOTABle NOFOOTnote NOOMITTED NOEMPty ///
        NOCI NOPVALUES BASElevels ALLBASElevels CFORMAT(string asis) ///
        PFORMAT(string asis) SFORMAT(string asis) FVWrap(integer 0) ///
        FVWON(string asis) VSQUISH NOLSTRetch NOFVLABEL FIRST FFIRST ERETURNDISPLAY ///
        QUIETDISPLAY(string)]
    local quietdisplay = lower(strtrim(`"`quietdisplay'"'))
    if (!inlist(`"`quietdisplay'"', "", "on", "off")) {
        di as err "quietdisplay() must be on or off"
        exit 198
    }

    if ("`first'`ffirst'" != "") {
        xhdfe_estat firststage, `first' level(`level')
    }

    local printed_preamble 0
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

        if (`nfe' > 0 & `have_F_header') {
            if (`show_F_value') {
                di as txt "Absorbing `nfe' HDFE group(s)" _col(50) "F(" as res %4.0f `df_m' as txt "," as res %8.0f `df_r' as txt ")" ///
                    _col(67) "= " as res %10.2f `Fstat'
            }
            else {
                di as txt "Absorbing `nfe' HDFE group(s)" _col(50) "F(" as res %4.0f `df_m' as txt "," as res %8.0f `df_r' as txt ")" ///
                    _col(67) "= " as res %10.2f .
            }
        }
        else if (`nfe' > 0) {
            di as txt "Absorbing `nfe' HDFE group(s)"
        }
        else if (`have_F_header') {
            if (`show_F_value') {
                di as txt _col(50) "F(" as res %4.0f `df_m' as txt "," as res %8.0f `df_r' as txt ")" _col(67) "= " as res %10.2f `Fstat'
            }
            else {
                di as txt _col(50) "F(" as res %4.0f `df_m' as txt "," as res %8.0f `df_r' as txt ")" _col(67) "= " as res %10.2f .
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
        vsquish nolstretch nofvlabel {
        if ("``opt''" != "") local display_opts "`display_opts' `opt'"
    }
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
    if (`quiet_ok' & `level' == c(level) & `"`first'`ffirst'`noomitted'`noempty'`noci'`nopvalues'`baselevels'`allbaselevels'`vsquish'`nolstretch'`nofvlabel'`cformat'`pformat'`sformat'`fvwon'`ereturndisplay'"' == "" ///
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
                ereturn display, level(`level') `display_opts'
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
    tempname mytab
    .`mytab' = ._tab.new, col(5) lmargin(0)
    .`mytab'.width `width'  | 12   12    14    1
    .`mytab'.pad   .        1     1     1     0
    .`mytab'.numfmt .       %9.0g %9.0g %9.0g .
    .`mytab'.numcolor .     text  text  result .
    .`mytab'.sep, top

    local explain_exact 0
    local explain_nested 0

    .`mytab'.titles "Absorbed FE" "Categories" " - Redundant" "  = Num. Coefs" ""
    .`mytab'.sep, middle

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

        .`mytab'.row "`var'" `=`table'[`i', 1]' `=`table'[`i', 2]' `=`table'[`i', 3]' "`note'"
    }

    .`mytab'.sep, bottom
    if (`explain_exact') di as text "? = number of redundant parameters may be higher"
    if (`explain_exact' & "`e(individual)'" != "") {
        di as text "Group/individual DoF are approximate; standard errors may be conservative."
        di as text "Use dofadjustments(exact) for a bounded calculation of the design rank."
    }
    if (`explain_nested') di as text `"* = FE nested within cluster; treated as redundant for DoF computation"'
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
string scalar _xhdfe_fv_cleanname(string scalar s)
{
    string rowvector parts
    string scalar out, p, pre, post, digits, markers
    real scalar i, dot, j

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
                    p = digits + (strpos(markers, "o") ? "o" : "") + post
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
    string scalar out, p, pre, post
    real scalar i, dot, j

    parts = tokens(subinstr(s, "#", " # "))
    out = ""
    for (i = 1; i <= cols(parts); i++) {
        p = parts[i]
        if (p != "#") {
            if (substr(p, 1, 2) == "o.") {
                p = substr(p, 3, .)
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
                    p = substr(pre, 1, j - 1) + post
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
// their (possibly o.-marked) names and values.
void _xhdfe_expand_fv_base(string scalar bname, string scalar Vname,
                           string scalar omitname, string scalar canon)
{
    real matrix b, V, om, bn, Vn, omn
    string matrix stripe
    string colvector names, norm_names, target
    string rowvector want
    string scalar t, nt, nm
    real colvector src, used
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
    for (i = 1; i <= cols(want); i++) {
        t = want[i]
        nt = _xhdfe_fv_normname(t)
        pos = 0
        for (j = 1; j <= kx; j++) {
            if (!used[j] & norm_names[j] == nt) {
                pos = j
                break
            }
        }
        if (pos > 0) {
            used[pos] = 1
            // matrix colnames canonicalizes a base-less factor set with "bn"
            // markers (2.cat -> 2bn.cat); strip them now that the true base
            // column is being re-inserted. Omit markers survive (2bno.cat ->
            // 2o.cat), matching the reghdfe stripe.
            target = target \ (om[pos, 1] == 1 ?
                               _xhdfe_fv_cleanname(names[pos]) : t)
            src = src \ pos
        }
        else {
            // Structural zero column (base level or user-omitted term). Mark
            // continuous parts of base interactions as omitted ("#co.") the
            // way Stata/reghdfe stripe them.
            nm = t
            if (strpos(nm, "b.") > 0 & strpos(nm, "#") > 0) {
                nm = subinstr(nm, "#c.", "#co.")
            }
            target = target \ nm
            src = src \ 0
        }
    }
    // Keep any leftover estimated columns (defensive; preserves order).
    for (j = 1; j <= kx; j++) {
        if (!used[j] & names[j] != "_cons") {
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
    for (i = 1; i <= length(globals); i++) {
        found = selectindex(names' :== globals[i])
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
    found = selectindex(names' :== "slope_solver")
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
        found = selectindex(names' :== appended[i])
        if (!length(found)) continue
        schema = i + 1
        if (i == 1) joint_used = values[found[1],6] == 1
        positions = selectindex(names' :!= appended[i]) \ found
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
    string rowvector requested, native, superseded
    string matrix direct
    string scalar key, state, report
    real scalar i
    real colvector found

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

    report = ""
    for (i = 1; i <= length(requested); i++) {
        key = substr(requested[i], 1, strpos(requested[i], "=") - 1)
        state = "not_read"
        if (length(native)) {
            found = selectindex(strpos(native', key + "=") :== 1)
            if (length(found)) state = substr(native[found[1]], strlen(key) + 2, .)
        }
        if (resident & key == "gpu_backend") {
            state = st_local("rgpu_backend_setting")
            if (state == "") state = "not_read"
        }
        else if (any(superseded :== key)) state = "overridden"
        else {
            found = selectindex(direct[.,1] :== key)
            if (length(found)) {
                found = selectindex(names' :== direct[found[1],2])
                if (values[found[1],6] == 1 & (state != "not_read" | (resident & key == "parallel_read") |
                        any(tokens("gpu_backend sortpreserve slope_solver") :== key))) state = "used"
                else if (key == "reduced_pcg_joint_cuda" & values[found[1],8] == 2) state = "consulted"
                else if (values[found[1],6] < 0) state = "indeterminate/" + details[found[1]]
                else if (values[found[1],3] == 0) state = "ineligible/" + details[found[1]]
                else if (values[found[1],5] > 0) state = "declined/" + details[found[1]]
            }
        }
        report = report + " " + key + "=" + state
    }
    st_local("xhdfe_opt_setting_outcomes", strtrim(report))
}
end
